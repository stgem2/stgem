"""Preset selection and explicit configuration for live LLM backends."""

from copy import deepcopy

import pytest

from stgem.testgenerator.gllmpro.clients.client_mock import LLMClientMock
from stgem.testgenerator.gllmpro.clients.ollama_env import LLMClientOllamaEnv
from stgem.testgenerator.gllmpro.clients.openai_env import LLMClientOpenAIEnv
from stgem.testsuitegenerator.gllmpro.llm_build_tsg import build_tsg, llm_identifiers


@pytest.mark.parametrize("identifier,client_class,llm_weight", [
    ("MOCK-LLM", LLMClientMock, 1.0),
    ("STOCHASTIC-UNIFORM", LLMClientMock, 0.0),
    ("OPENAI-GPT-6.2-SOL", LLMClientOpenAIEnv, 1.0),
])
def test_retained_presets_keep_run_configuration(tmp_path, identifier, client_class, llm_weight):
    parameters, tsg = build_tsg(identifier, str(tmp_path), 37, 42, True)

    client = tsg.llm_loop.generator.client
    assert isinstance(client, client_class)
    assert parameters["execution_budget"] == tsg.parameters["execution_budget"] == 37
    assert parameters["seed"] == tsg.parameters["seed"] == 42
    assert parameters["interface_aliasing"]["enabled"] is True
    assert parameters["client_parameters"]["log_base_dir"] == str(tmp_path)
    assert parameters["scheduler"]["q_min"] == llm_weight
    assert parameters["initial_weights"] == {"LLM": llm_weight, "Stochastic": 1.0 - llm_weight}
    if identifier == "OPENAI-GPT-6.2-SOL":
        assert parameters["client_parameters"]["model"] == "gpt-6.2-sol"
        assert client.parameters["api_mode"] == "responses"
        assert parameters["client_parameters"]["max_tokens"] == 25000
        request = client._make_provider_adapter().build_primary_request("offline", client.parameters)
        assert request.endpoint == "responses"
        assert request.kwargs["reasoning"] == {"effort": "low"}
        assert request.kwargs["max_output_tokens"] == 25000


def test_llm_identifiers_include_only_live_selections():
    assert llm_identifiers == {"OPENAI-GPT-6.2-SOL", "GENERIC-LLM"}


def test_retired_preset_rejects_its_old_identifier(tmp_path):
    with pytest.raises(ValueError, match="Unsupported identifier: OPENAI-GPT-5-2025-08-07"):
        build_tsg("OPENAI-GPT-5-2025-08-07", str(tmp_path), 10, 1, False)


@pytest.mark.parametrize("model_type,client_class,mode_parameters", [
    (" OPENAI_ENV ", LLMClientOpenAIEnv, {"api_mode": "responses"}),
    ("openai_env", LLMClientOpenAIEnv, {"api_mode": "chat_completions"}),
    ("ollama_env", LLMClientOllamaEnv, {}),
])
def test_generic_selects_supported_live_client(tmp_path, model_type, client_class, mode_parameters):
    parameters, tsg = build_tsg(
        "GENERIC-LLM", str(tmp_path), 37, 42, True,
        client_parameters={"model_type": model_type, "model": "custom-model", **mode_parameters},
    )

    client = tsg.llm_loop.generator.client
    assert isinstance(client, client_class)
    request = client._make_provider_adapter().build_primary_request("offline", client.parameters)
    if mode_parameters:
        assert client.parameters["api_mode"] == mode_parameters["api_mode"]
        assert "reasoning" not in request.kwargs
    else:
        assert request.kwargs["payload"]["options"]["num_predict"] == 512
    assert parameters["client_parameters"]["model_type"] == model_type.strip().lower()
    assert parameters["client_parameters"]["model"] == "custom-model"
    assert parameters["execution_budget"] == 37
    assert parameters["seed"] == 42
    assert parameters["interface_aliasing"]["enabled"] is True
    assert parameters["client_parameters"]["log_base_dir"] == str(tmp_path)
    assert parameters["scheduler"]["q_min"] == 1.0
    assert parameters["initial_weights"] == {"LLM": 1.0, "Stochastic": 0.0}


def test_generic_preserves_custom_settings_and_copies_caller_configuration(tmp_path):
    supplied = {
        "model_type": "openai_env",
        "model": "custom-model",
        "api_mode": "responses",
        "base_url": "https://configured.example/v1",
        "env_api_key_var": "CUSTOM_LLM_API_KEY",
        "request_timeout": 17,
        "max_tokens": 2048,
        "effort": "medium",
        "default_headers": {"User-Agent": "custom-client"},
        "log_base_dir": str(tmp_path / "ignored-client-log-dir"),
    }
    original = deepcopy(supplied)

    parameters, tsg = build_tsg(
        "GENERIC-LLM", str(tmp_path), 37, 42, False, client_parameters=supplied,
    )

    client = tsg.llm_loop.generator.client
    expected = {**original, "log_base_dir": str(tmp_path)}
    for key, value in expected.items():
        assert parameters["client_parameters"][key] == value
        if key != "log_base_dir":
            assert client.parameters[key] == value
    assert tsg.llm_loop.run_dir.parent == tmp_path
    assert client.parameters["log_base_dir"] == str(tsg.llm_loop.run_dir)
    request = client._make_provider_adapter().build_primary_request("offline", client.parameters)
    assert request.endpoint == "responses"
    assert request.kwargs["reasoning"] == {"effort": "medium"}
    assert request.kwargs["max_output_tokens"] == 2048
    assert supplied == original
    parameters["client_parameters"]["default_headers"]["User-Agent"] = "changed"
    assert supplied == original


@pytest.mark.parametrize("client_parameters", [
    None,
    {},
    [],
    "openai_env",
    {"model": "custom-model"},
    {"model_type": "openai_env"},
    {"model_type": "", "model": "custom-model"},
    {"model_type": "  ", "model": "custom-model"},
    {"model_type": 1, "model": "custom-model"},
    {"model_type": "openai_env", "model": ""},
    {"model_type": "openai_env", "model": "  "},
    {"model_type": "openai_env", "model": None},
    {"model_type": "openai_env", "model": 1},
    {"model_type": " MOCK ", "model": "custom-model"},
    {"model_type": "openai_env", "model": " MOCK "},
])
def test_generic_requires_explicit_live_client_and_model(tmp_path, client_parameters):
    with pytest.raises((TypeError, ValueError)):
        build_tsg(
            "GENERIC-LLM", str(tmp_path), 10, 1, False,
            client_parameters=client_parameters,
        )


@pytest.mark.parametrize("mode_parameters", [{}, {"api_mode": "auto"}, {"api_mode": None}])
def test_generic_openai_requires_explicit_supported_api_mode(tmp_path, mode_parameters):
    with pytest.raises(ValueError, match="GENERIC-LLM requires an explicit api_mode"):
        build_tsg(
            "GENERIC-LLM", str(tmp_path), 10, 1, False,
            client_parameters={"model_type": "openai_env", "model": "custom-model", **mode_parameters},
        )


@pytest.mark.parametrize("model_type", [
    "unsupported_client", "openai", "ollama", "deepseek_ollama", "deepseek-r1-ollama",
])
def test_generic_rejects_unknown_client_type(tmp_path, model_type):
    with pytest.raises(ValueError, match="Unknown LLM model_type"):
        build_tsg(
            "GENERIC-LLM", str(tmp_path), 10, 1, False,
            client_parameters={"model_type": model_type, "model": "custom-model", "api_mode": "responses"},
        )


@pytest.mark.parametrize("identifier", [
    "MOCK-LLM", "STOCHASTIC-UNIFORM", "OPENAI-GPT-6.2-SOL",
])
@pytest.mark.parametrize("client_parameters", [{}, {"model": "override-model"}])
def test_named_presets_reject_client_overrides(tmp_path, identifier, client_parameters):
    with pytest.raises(ValueError):
        build_tsg(
            identifier, str(tmp_path), 10, 1, False,
            client_parameters=client_parameters,
        )
