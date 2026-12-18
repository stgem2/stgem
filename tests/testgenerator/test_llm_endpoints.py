"""Endpoint configuration reaches both SDK clients and Ollama's native transport."""

import io
import json
import sys
from types import SimpleNamespace
import urllib.request

import pytest

from stgem.testgenerator.gllmpro.clients.factory import make_client


@pytest.fixture
def endpoint_environment(monkeypatch):
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OLLAMA_BASE_URL",
        "STGEM_TEST_API_KEY",
        "STGEM_TEST_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake_openai(monkeypatch):
    calls = []

    def create_client(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(configuration=kwargs)

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=create_client))
    return calls


@pytest.mark.parametrize(
    ("parameters", "environment", "expected_url"),
    [
        (
            {"base_url": "https://explicit.example.invalid/v1"},
            {"OPENAI_BASE_URL": "https://environment.example.invalid/v1"},
            "https://explicit.example.invalid/v1",
        ),
        (
            {},
            {"OPENAI_BASE_URL": "https://environment.example.invalid/v1"},
            "https://environment.example.invalid/v1",
        ),
        ({}, {}, None),
        (
            {"env_base_url_var": "STGEM_TEST_BASE_URL"},
            {
                "STGEM_TEST_BASE_URL": "https://custom.example.invalid/v1",
                "OPENAI_BASE_URL": "https://environment.example.invalid/v1",
            },
            "https://custom.example.invalid/v1",
        ),
    ],
    ids=["explicit", "environment", "sdk-default", "custom-environment-name"],
)
def test_openai_endpoint_precedence(
    parameters, environment, expected_url, endpoint_environment, fake_openai, monkeypatch
):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    client = make_client({"model_type": "openai_env", "api_key": "test-key", **parameters})

    client._get_client()

    assert len(fake_openai) == 1
    if expected_url is None:
        # Omitting the argument lets the SDK select the official default.
        assert "base_url" not in fake_openai[0]
    else:
        assert fake_openai[0]["base_url"] == expected_url


@pytest.mark.parametrize(
    ("parameters", "environment", "expected_key"),
    [
        (
            {"api_key": "explicit-test-key"},
            {"OPENAI_API_KEY": "environment-test-key"},
            "explicit-test-key",
        ),
        ({}, {"OPENAI_API_KEY": "environment-test-key"}, "environment-test-key"),
        (
            {"env_api_key_var": "STGEM_TEST_API_KEY"},
            {
                "STGEM_TEST_API_KEY": "custom-environment-test-key",
                "OPENAI_API_KEY": "environment-test-key",
            },
            "custom-environment-test-key",
        ),
    ],
    ids=["explicit", "environment", "custom-environment-name"],
)
def test_openai_credentials_precedence(
    parameters, environment, expected_key, endpoint_environment, fake_openai, monkeypatch
):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    client = make_client({"model_type": "openai_env", **parameters})

    client._get_client()

    assert len(fake_openai) == 1
    assert fake_openai[0]["api_key"] == expected_key


def test_custom_key_variable_does_not_fall_back_to_openai_key(
    endpoint_environment, fake_openai, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-test-key")
    client = make_client({
        "model_type": "openai_env",
        "env_api_key_var": "STGEM_TEST_API_KEY",
    })

    with pytest.raises(RuntimeError, match="STGEM_TEST_API_KEY"):
        client._get_client()

    assert not fake_openai


def test_openai_env_uses_chat_completions_on_the_ollama_host(monkeypatch, openai_http_modules):
    openai, http = openai_http_modules
    requests = []

    def respond(request):
        requests.append(request)
        return http.Response(200, json={"choices": [{"message": {"content": "[]"}}]})

    def unexpected_native_request(*args, **kwargs):
        pytest.fail("openai_env must use the OpenAI-compatible route")

    make_sdk_client = openai.OpenAI
    with openai.DefaultHttpxClient(transport=http.MockTransport(respond)) as http_client:
        def make_openai(**kwargs):
            return make_sdk_client(http_client=http_client, **kwargs)

        monkeypatch.setattr(urllib.request, "urlopen", unexpected_native_request)
        monkeypatch.setattr(openai, "OpenAI", make_openai)
        client = make_client({
            "model_type": "openai_env",
            "model": "gemma3:4b",
            "base_url": "http://localhost:11434/v1",
            "api_key": "ollama",
            "api_mode": "chat_completions",
            "provider": "ollama",
        })

        assert json.loads(client.send_request("Generate a candidate")) == []

    request, = requests
    assert str(request.url) == "http://localhost:11434/v1/chat/completions"
    assert request.method == "POST"
    assert json.loads(request.content)["model"] == "gemma3:4b"


@pytest.mark.parametrize(
    ("parameters", "environment", "native_url"),
    [
        (
            {"base_url": "http://explicit.example.invalid:11434/v1"},
            {"OLLAMA_BASE_URL": "http://environment.example.invalid:11434/v1"},
            "http://explicit.example.invalid:11434/api/chat",
        ),
        (
            {"base_url": "http://explicit.example.invalid:11434/v1/"},
            {"OLLAMA_BASE_URL": "http://environment.example.invalid:11434/v1"},
            "http://explicit.example.invalid:11434/api/chat",
        ),
        (
            {"base_url": "http://explicit.example.invalid:11434/"},
            {"OLLAMA_BASE_URL": "http://environment.example.invalid:11434/v1"},
            "http://explicit.example.invalid:11434/api/chat",
        ),
        (
            {},
            {"OLLAMA_BASE_URL": "http://environment.example.invalid:11434/v1/"},
            "http://environment.example.invalid:11434/api/chat",
        ),
        (
            {"env_base_url_var": "STGEM_TEST_BASE_URL"},
            {
                "STGEM_TEST_BASE_URL": "http://custom.example.invalid:11434/",
                "OLLAMA_BASE_URL": "http://environment.example.invalid:11434/v1",
            },
            "http://custom.example.invalid:11434/api/chat",
        ),
        ({}, {}, "http://localhost:11434/api/chat"),
    ],
    ids=[
        "explicit-v1",
        "explicit-v1-trailing-slash",
        "explicit-root",
        "environment",
        "custom-environment-name",
        "localhost-default",
    ],
)
def test_ollama_env_uses_the_configured_native_endpoint(
    parameters, environment, native_url,
    endpoint_environment, fake_openai, monkeypatch,
):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    captured = []

    def fake_urlopen(request, *, timeout):
        captured.append((request, timeout))
        return io.BytesIO(b'{"message": {"content": "[]"}}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = make_client({
        "model_type": "ollama_env",
        "model": "model-for-endpoint-test",
        "request_timeout": 7.25,
        **parameters,
    })

    assert json.loads(client.send_request("Generate a candidate")) == []

    assert not fake_openai
    assert len(captured) == 1
    sent_request, timeout = captured[0]
    assert sent_request.full_url == native_url
    assert sent_request.get_method() == "POST"
    assert json.loads(sent_request.data)["model"] == "model-for-endpoint-test"
    assert timeout == 7.25
