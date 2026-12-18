"""Ollama client with an environment-configurable endpoint."""

from __future__ import annotations

from stgem.testgenerator.gllmpro.clients.adapters import OllamaProviderAdapter
from stgem.testgenerator.gllmpro.clients.client_openai import LLMClientOpenAICompatible


class LLMClientOllamaEnv(LLMClientOpenAICompatible):
    """Local or remote Ollama client variant for LLM generation."""

    default_parameters = {
        **LLMClientOpenAICompatible.default_parameters,
        "model_type": "ollama_env",
        "model": "deepseek-r1:1.5b",
        "max_tokens": 512,
        "env_base_url_var": "OLLAMA_BASE_URL",
    }

    def _make_provider_adapter(self) -> OllamaProviderAdapter:
        return OllamaProviderAdapter()


__all__ = ["LLMClientOllamaEnv"]
