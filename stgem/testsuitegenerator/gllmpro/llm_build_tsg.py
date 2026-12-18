"""Build the supported GLLMPro presets or an explicitly configured LLM."""

from copy import deepcopy

from stgem.testgenerator.gllmpro.clients.adapters import OPENAI_API_MODES
from stgem.testsuitegenerator.gllmpro import LLMTestSuiteGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters


# Real LLM selections used by the benchmark runners to label aliasing experiments.
llm_identifiers = {"OPENAI-GPT-6.2-SOL", "GENERIC-LLM"}
_SUPPORTED_IDENTIFIERS = llm_identifiers | {"MOCK-LLM", "STOCHASTIC-UNIFORM"}


def build_tsg(
    identifier, results_dir, execution_budget, seed, alpha_renaming, *, client_parameters=None
):
    """Initialize a supported model or baseline.

    ``GENERIC-LLM`` requires a ``client_parameters`` dictionary with an explicit
    ``model_type`` and ``model``. Use ``openai_env`` for an OpenAI-compatible
    API and set ``api_mode`` to ``responses`` or ``chat_completions``. Use
    ``ollama_env`` for Ollama's native API. See the README for connection
    settings and examples.
    """
    if identifier not in _SUPPORTED_IDENTIFIERS:
        raise ValueError(f"Unsupported identifier: {identifier}")
    if identifier != "GENERIC-LLM" and client_parameters is not None:
        raise ValueError("client_parameters overrides require the GENERIC-LLM identifier")

    tsg_parameters = get_LLM_parameters()
    tsg_parameters["execution_budget"] = execution_budget
    tsg_parameters["seed"] = seed
    tsg_parameters["interface_aliasing"]["enabled"] = alpha_renaming

    if identifier == "GENERIC-LLM":
        if not isinstance(client_parameters, dict):
            raise ValueError("GENERIC-LLM requires a client_parameters dictionary with model_type and model")
        configured = deepcopy(client_parameters)
        for name in ("model_type", "model"):
            value = configured.get(name)
            if not isinstance(value, str) or not value.strip() or value.strip().lower() == "mock":
                raise ValueError(f"GENERIC-LLM requires an explicit non-mock {name}")
            configured[name] = value.strip()
        configured["model_type"] = configured["model_type"].lower()
        if configured["model_type"] == "openai_env":
            if configured.get("api_mode") not in OPENAI_API_MODES:
                raise ValueError(
                    "GENERIC-LLM requires an explicit api_mode of 'responses' "
                    "or 'chat_completions' for OpenAI-compatible clients"
                )
        tsg_parameters["client_parameters"].update(configured)
    elif identifier == "OPENAI-GPT-6.2-SOL":
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "openai_env",
                "model": "gpt-6.2-sol",
                "api_mode": "responses",
                "effort": "low",
                "max_tokens": 25000,
            }
        )

    stochastic = identifier == "STOCHASTIC-UNIFORM"
    tsg_parameters["scheduler"]["q_min"] = 0.0 if stochastic else 1.0
    tsg_parameters["initial_weights"] = (
        {"LLM": 0.0, "Stochastic": 1.0} if stochastic else {"LLM": 1.0, "Stochastic": 0.0}
    )
    tsg_parameters["client_parameters"]["log_base_dir"] = results_dir
    tsg = LLMTestSuiteGenerator(parameters=tsg_parameters)
    return tsg_parameters, tsg
