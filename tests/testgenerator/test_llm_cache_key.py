"""Verify cache-key opt-in and reuse on resume."""

from contextlib import contextmanager
import json

import pytest

from stgem.testgenerator.gllmpro.clients.openai_env import LLMClientOpenAIEnv
from stgem.testsuitegenerator.gllmpro.llm_build_tsg import build_tsg
from stgem.testsuitegenerator.gllmpro.llm_loop import LLMLoop


OFFICIAL = "https://api.openai.com/v1"
PROXY = "http://cliproxy.example.invalid/v1"
# GLLMPro uses its run UUID to group cache lookups for requests in one run.
RUN_ID = "3b241101-e2bb-4255-8caf-4136c566a962"
CANDIDATE = {"input": {"x": [0.25]}, "est_r": 0.1, "lineage_step": 0, "reason": "offline"}
API_ROUTES = [
    ("chat_completions", "/v1/chat/completions"),
    ("responses", "/v1/responses"),
]


@contextmanager
def capture_requests(monkeypatch, openai_http_modules, *, reject_cache_key=False):
    openai, http = openai_http_modules
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append((request, payload))
        if reject_cache_key and "prompt_cache_key" in payload:
            return http.Response(422, json={"error": {"message": "Unexpected prompt_cache_key"}})
        content = json.dumps(CANDIDATE)
        if request.url.path == "/v1/responses":
            return http.Response(200, json={
                "output": [{"type": "message", "content": [{"type": "output_text", "text": content}]}],
            })
        return http.Response(200, json={"choices": [{"message": {"content": content}}]})

    sdk_constructor = openai.OpenAI
    with openai.DefaultHttpxClient(transport=http.MockTransport(respond)) as http_client:
        def constructor(**kwargs):
            return sdk_constructor(http_client=http_client, **kwargs)

        monkeypatch.setattr(openai, "OpenAI", constructor)
        yield requests


@pytest.mark.parametrize(("api_mode", "path"), API_ROUTES)
@pytest.mark.parametrize(("parameters", "environment", "endpoint", "expected_key"), [
    pytest.param({}, {}, OFFICIAL, None, id="official-default"),
    pytest.param({"enable_prompt_cache_key": True}, {}, OFFICIAL, RUN_ID, id="enable-via-official"),
    pytest.param({"env_base_url_var": "STGEM_TEST_BASE_URL"}, {"OPENAI_BASE_URL": PROXY},
                 PROXY, None, id="proxy-sdk-environment-fallback"),
    pytest.param({"enable_prompt_cache_key": True}, {"OPENAI_BASE_URL": PROXY},
                 PROXY, RUN_ID, id="enable-via-proxy"),
    pytest.param({"enable_prompt_cache_key": False}, {"OPENAI_BASE_URL": PROXY},
                 PROXY, None, id="disable-via-proxy"),
])
def test_cache_key_follows_explicit_config(
    tmp_path, monkeypatch, openai_http_modules, api_mode, path,
    parameters, environment, endpoint, expected_key,
):
    for name in ("OPENAI_BASE_URL", "STGEM_TEST_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with capture_requests(monkeypatch, openai_http_modules, reject_cache_key=expected_key is None) as requests:
        client = LLMClientOpenAIEnv(parameters={
            "api_key": "offline-test-key", "model": "gpt-6.2-sol", "api_mode": api_mode,
            "log_base_dir": str(tmp_path),
            "run_id": RUN_ID, **parameters,
        })
        client.setup()

        assert json.loads(client.send_request("offline prompt")) == CANDIDATE

    (request, payload), = requests
    assert str(request.url) == f"{endpoint.removesuffix('/v1')}{path}"
    if expected_key is None:
        assert "prompt_cache_key" not in payload
    else:
        assert payload["prompt_cache_key"] == expected_key


@pytest.mark.parametrize(("api_mode", "path"), API_ROUTES)
def test_new_run_resume_preserves_saved_api_mode_and_cache_key(
    tmp_path, monkeypatch, openai_http_modules, api_mode, path,
):
    api_key = "offline-test-key"
    _, tsg = build_tsg(
        "GENERIC-LLM", str(tmp_path), 10, 1, False,
        client_parameters={
            "model_type": "openai_env", "model": "offline-model", "base_url": PROXY,
            "api_key": api_key, "api_mode": api_mode, "enable_prompt_cache_key": True,
        },
    )
    original = tsg.llm_loop
    original.setup(input_features={})
    ledger_path = original.ledger.path
    header = json.loads(ledger_path.read_text().splitlines()[0])
    assert header["type"] == "header"
    assert header["parameters"]["client_parameters"]["api_mode"] == api_mode

    with capture_requests(monkeypatch, openai_http_modules) as requests:
        assert json.loads(original.generator.client.send_request("before resume")) == CANDIDATE

        # Omit the API mode so resume must restore it from the ledger.
        resumed = LLMLoop(parameters={"client_parameters": {"api_key": api_key}}, ledger_path=str(ledger_path))
        resumed.setup(input_features={})
        assert json.loads(resumed.generator.client.send_request("after resume")) == CANDIDATE

    assert len(requests) == 2
    for request, payload in requests:
        assert str(request.url) == f"{PROXY.removesuffix('/v1')}{path}"
        assert payload["prompt_cache_key"] == header["run_uuid"] == original.run_uuid


@pytest.mark.parametrize("value", [1, "false"])
def test_cache_key_flag_rejects_non_boolean_values_before_sdk_initialization(monkeypatch, value):
    client = LLMClientOpenAIEnv(parameters={"enable_prompt_cache_key": value})
    monkeypatch.setattr(client, "_get_client", lambda: pytest.fail("SDK should not be initialized"))

    with pytest.raises(ValueError, match="enable_prompt_cache_key must be a boolean"):
        client.send_request("offline prompt")
