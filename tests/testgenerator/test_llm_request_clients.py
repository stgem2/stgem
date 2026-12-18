"""One physical transport attempt and safe, typed request failures."""

import io
import json
import ssl
import sys
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from stgem.testgenerator.gllmpro.clients.adapters import OpenAIProviderAdapter, OllamaProviderAdapter
from stgem.testgenerator.gllmpro.clients.client_openai import LLMClientOpenAICompatible
from stgem.testgenerator.gllmpro.clients.errors import LLMRequestError, normalize_request_error
from stgem.testgenerator.gllmpro.clients.ollama_env import LLMClientOllamaEnv
from stgem.testgenerator.gllmpro.clients.openai_env import LLMClientOpenAIEnv


SECRET = "sk-FAKE-do-not-log-0123456789"
CANDIDATE = {"input": {"x": [0.25]}, "est_r": 0.1, "lineage_step": 0, "reason": "offline"}


class HTTPFailure(Exception):
    def __init__(self, status):
        super().__init__(SECRET)
        self.status_code = status
        self.body = {"error": {"message": SECRET}}
        self.response = SimpleNamespace(status_code=status, text=SECRET, headers={"Authorization": SECRET})


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503, 504, 400, 401, 403, 404])
def test_http_request_statuses_have_an_explicit_retry_policy(status):
    failure = normalize_request_error(HTTPFailure(status))

    assert failure.as_dict() == {
        "error_type": "HTTPFailure", "status_code": status,
        "retryable": status in {408, 409, 429, 500, 502, 503, 504},
    }
    assert SECRET not in str(failure)
    assert SECRET not in json.dumps(failure.as_dict())
    assert normalize_request_error(failure) is failure


def test_http_status_can_come_from_the_response():
    error = HTTPFailure(429)
    del error.status_code

    assert normalize_request_error(error).as_dict() == {
        "error_type": "HTTPFailure", "status_code": 429, "retryable": True,
    }


@pytest.mark.parametrize("error", [TimeoutError(SECRET), ConnectionError(SECRET), urllib.error.URLError(SECRET)])
def test_known_network_failures_are_retryable(error):
    failure = normalize_request_error(error)

    assert failure.as_dict() == {"error_type": type(error).__name__, "retryable": True}
    assert SECRET not in str(failure)


@pytest.mark.parametrize("name", ["APIConnectionError", "APITimeoutError"])
def test_optional_sdk_network_types_are_recognized_without_a_real_sdk(monkeypatch, name):
    error_class = type(name, (Exception,), {})
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(**{name: error_class}))

    assert normalize_request_error(error_class(SECRET)).as_dict() == {
        "error_type": name, "retryable": True,
    }


@pytest.mark.parametrize("error", [RuntimeError(SECRET), ValueError(SECRET), TypeError(SECRET)])
def test_local_and_programming_errors_are_not_request_failures(error):
    assert normalize_request_error(error) is None


def test_certificate_failure_in_a_native_connection_chain_is_permanent():
    certificate_error = ssl.SSLCertVerificationError(1, SECRET)
    error = RuntimeError("native connection failed")
    error.__cause__ = urllib.error.URLError(certificate_error)

    assert normalize_request_error(error).as_dict() == {
        "error_type": "SSLCertVerificationError", "retryable": False,
    }


@pytest.fixture
def sdk(monkeypatch):
    state = SimpleNamespace(constructors=[], requests=[], error=None)

    def create(**kwargs):
        state.requests.append(kwargs)
        if state.error is not None:
            raise state.error
        return SimpleNamespace(
            output_text=json.dumps(CANDIDATE),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(CANDIDATE)))],
            usage=None, model="offline-model",
        )

    def constructor(**kwargs):
        state.constructors.append(kwargs)
        return SimpleNamespace(responses=SimpleNamespace(create=create),
                               chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=constructor))
    return state


@pytest.mark.parametrize("client_class", [LLMClientOpenAICompatible, LLMClientOpenAIEnv])
@pytest.mark.parametrize("base_url", [None, "https://configured.example.invalid/v1"])
def test_all_sdk_constructors_disable_hidden_retries(sdk, client_class, base_url):
    client = client_class(parameters={"api_key": SECRET, "base_url": base_url})

    client._get_client()

    assert len(sdk.constructors) == 1
    assert sdk.constructors[0]["max_retries"] == 0


@pytest.mark.parametrize(("cap_parameters", "expected_cap"), [
    ({}, 512), ({"max_tokens": None}, None), ({"max_tokens": 128}, 128),
])
def test_single_responses_request_keeps_timeout_and_reasoning(sdk, cap_parameters, expected_cap):
    run_uuid = "860c9849-8581-469e-99d7-12b9fb28918e"
    client = LLMClientOpenAICompatible(parameters={
        "api_key": SECRET, **cap_parameters,
        "request_timeout": 17, "effort": "low",
        # Opt in to reusing the run UUID for cache routing in this Responses request.
        "enable_prompt_cache_key": True, "run_id": run_uuid,
    })

    assert json.loads(client.send_request("offline prompt")) == CANDIDATE

    assert len(sdk.requests) == 1
    assert sdk.requests[0]["model"] == "gpt-6.2-sol"
    assert sdk.requests[0]["input"] == "offline prompt"
    assert sdk.requests[0]["timeout"] == 17
    assert sdk.requests[0]["reasoning"] == {"effort": "low"}
    assert sdk.requests[0]["prompt_cache_key"] == run_uuid
    if expected_cap is None:
        assert "max_output_tokens" not in sdk.requests[0]
    else:
        assert sdk.requests[0]["max_output_tokens"] == expected_cap


@pytest.mark.parametrize("cap_parameters", [{}, {"max_tokens": 128}])
def test_chat_completions_only_sends_an_explicit_output_cap(sdk, cap_parameters):
    client = LLMClientOpenAIEnv(parameters={
        "api_key": SECRET, "api_mode": "chat_completions", **cap_parameters,
    })

    assert json.loads(client.send_request("offline prompt")) == CANDIDATE

    request, = sdk.requests
    assert request["messages"][-1] == {"role": "user", "content": "offline prompt"}
    if cap_parameters:
        assert request["max_tokens"] == cap_parameters["max_tokens"]
    else:
        assert "max_tokens" not in request


@pytest.mark.parametrize("api_mode", ["auto", "chat", None, ["responses"]])
def test_invalid_api_mode_fails_before_sdk_initialization(sdk, api_mode):
    client = LLMClientOpenAICompatible(parameters={"api_key": SECRET, "api_mode": api_mode})

    with pytest.raises(ValueError, match="api_mode"):
        client.send_request("offline prompt")

    assert not sdk.constructors
    assert not sdk.requests


@pytest.mark.parametrize("error", [TimeoutError(SECRET), HTTPFailure(429), HTTPFailure(401)])
def test_request_failures_execute_once_and_write_only_safe_error_metadata(tmp_path, sdk, error):
    client = LLMClientOpenAICompatible(parameters={
        "api_key": SECRET, "model": "gpt-5-example", "request_timeout": 17, "effort": "low",
        "log_base_dir": str(tmp_path),
    })
    client.setup()
    sdk.error = error

    with pytest.raises(LLMRequestError) as caught:
        client.send_request("offline prompt", context={
            "prompt_id": 3, "attempt": 1, "request_attempt": 2,
            "Authorization": SECRET, "provider_error": {"body": SECRET},
        })

    assert len(sdk.requests) == 1
    assert sdk.requests[0]["timeout"] == 17
    assert sdk.requests[0]["reasoning"] == {"effort": "low"}
    assert caught.value.__cause__ is error
    records = [json.loads(line) for path in tmp_path.rglob("*.jsonl") for line in path.read_text().splitlines()]
    assert len(records) == 1
    record = records[0]
    assert record["prompt_type"] == "generation_error"
    assert record["response"] == caught.value.as_dict()
    assert record["context"]["provider_error"] == caught.value.as_dict()
    assert record["context"]["prompt_id"] == 3
    assert record["context"]["request_attempt"] == 2
    assert SECRET not in json.dumps(records)


@pytest.mark.parametrize("stage", ["build", "configuration", "transport", "parse"])
def test_local_errors_propagate_without_another_transport_or_failure_log(tmp_path, sdk, monkeypatch, stage):
    client = LLMClientOpenAICompatible(parameters={"api_key": SECRET, "log_base_dir": str(tmp_path)})
    client.setup()
    adapter = OpenAIProviderAdapter()
    monkeypatch.setattr(client, "_make_provider_adapter", lambda: adapter)
    original_error = ValueError("local configuration or parser error")

    def fail(*args, **kwargs):
        raise original_error

    if stage == "build":
        monkeypatch.setattr(adapter, "build_primary_request", fail)
    elif stage == "configuration":
        monkeypatch.setattr(client, "_get_client", fail)
    elif stage == "transport":
        sdk.error = original_error
    else:
        monkeypatch.setattr(adapter, "parse_response", fail)

    with pytest.raises(ValueError) as caught:
        client.send_request("offline prompt")

    assert caught.value is original_error
    assert len(sdk.requests) == (1 if stage in {"transport", "parse"} else 0)
    assert not list(tmp_path.rglob("*.jsonl"))


@pytest.mark.parametrize("status,retryable", [(429, True), (401, False)])
def test_native_ollama_http_causes_are_classified_with_no_fallback(tmp_path, monkeypatch, status, retryable):
    calls = []
    original_error = urllib.error.HTTPError(
        "https://offline.example.invalid/api/chat", status, SECRET,
        {"Authorization": SECRET}, io.BytesIO(SECRET.encode()),
    )

    def urlopen(request, timeout=None):
        calls.append((request, timeout))
        raise original_error

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    client = LLMClientOllamaEnv(parameters={"request_timeout": 17, "log_base_dir": str(tmp_path)})
    client.setup()

    with pytest.raises(LLMRequestError) as caught:
        client.send_request("offline prompt")

    assert len(calls) == 1
    assert calls[0][1] == 17
    assert caught.value.as_dict() == {"error_type": "HTTPError", "status_code": status, "retryable": retryable}
    assert caught.value.__cause__.__cause__ is original_error
    assert all(SECRET not in path.read_text() for path in tmp_path.rglob("*.jsonl"))


@pytest.mark.parametrize("adapter_class", [OpenAIProviderAdapter, OllamaProviderAdapter])
def test_adapters_do_not_build_implicit_fallback_requests(adapter_class):
    adapter = adapter_class()
    request = adapter.build_primary_request("offline prompt", {"model": "gpt-5-example"})

    assert adapter.build_fallback_requests(request, TimeoutError(SECRET)) == []
