"""OpenAI client that pulls credentials from environment variables by default."""

from __future__ import annotations

import os
from typing import Any

from stgem.testgenerator.gllmpro.clients.client_openai import LLMClientOpenAICompatible


class LLMClientOpenAIEnv(LLMClientOpenAICompatible):
    """OpenAI client variant that defaults to environment-based credentials."""

    default_parameters = {
        **LLMClientOpenAICompatible.default_parameters,
        "model_type": "openai_env",
        "provider": "openai",
        "env_api_key_var": "OPENAI_API_KEY",
        "env_base_url_var": "OPENAI_BASE_URL",
    }

    def _get_client(self):  # pragma: no cover - network dependency
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("openai package is required for LLMClientOpenAIEnv") from exc

        env_api_key_var = self.parameters.get("env_api_key_var", "OPENAI_API_KEY")
        api_key = self.parameters.get("api_key") or os.getenv(env_api_key_var)
        if not api_key:
            raise RuntimeError(f"{env_api_key_var} must be set or an api_key provided in the client parameters")

        base_url = self.parameters.get("base_url") or os.getenv(self.parameters.get("env_base_url_var", "OPENAI_BASE_URL"))
        default_headers = self.parameters.get("default_headers")
        if base_url:
            return openai.OpenAI(api_key=api_key, base_url=base_url, default_headers=default_headers, max_retries=0)
        return openai.OpenAI(api_key=api_key, default_headers=default_headers, max_retries=0)


__all__ = ["LLMClientOpenAIEnv"]
