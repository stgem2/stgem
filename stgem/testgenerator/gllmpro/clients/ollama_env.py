"""Ollama client with an environment-configurable endpoint."""

from __future__ import annotations

from stgem.testgenerator.gllmpro.clients.adapters import resolve_ollama_base_url
from stgem.testgenerator.gllmpro.clients.client_openai import LLMClientOpenAICompatible


class LLMClientOllamaEnv(LLMClientOpenAICompatible):
    """Local or remote Ollama client variant for LLM generation."""

    default_parameters = {
        **LLMClientOpenAICompatible.default_parameters,
        "model_type": "ollama_env",
        "provider": "ollama",
        "model": "deepseek-r1:1.5b",
        "env_base_url_var": "OLLAMA_BASE_URL",
        "base_url": None,
        # Ollama ignores API keys by default; keep a placeholder for OpenAI SDK compatibility.
        "api_key": "ollama",
    }

    def _get_client(self):  # pragma: no cover - network dependency
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("openai package is required for LLMClientOllamaEnv") from exc

        api_key = self.parameters.get("api_key") or "ollama"
        base_url = resolve_ollama_base_url(self.parameters)
        return openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=0)


__all__ = ["LLMClientOllamaEnv"]
