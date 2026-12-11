"""OpenAI-compatible client used for LLM generation."""

from __future__ import annotations

import json
from typing import Any

from stgem.testgenerator.gllmpro.clients.base import LLMClientBase
from stgem.testgenerator.gllmpro.clients.adapters import (
    OpenAIProviderAdapter,
    OllamaProviderAdapter,
    ProviderAdapter,
)
from stgem.testgenerator.gllmpro.clients.errors import normalize_request_error


class LLMClientOpenAICompatible(LLMClientBase):
    """Call an OpenAI-compatible endpoint and return parsed candidates list."""

    default_parameters = {
        "model_type": "openai",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "temperature": 0.3,
        "max_tokens": 512,
        "api_key": None,
        "base_url": None,
        "default_headers": None,
    }

    def _get_client(self):  # pragma: no cover - network dependency
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("openai package is required for LLMClientOpenAICompatible") from exc

        api_key = self.parameters.get("api_key")
        base_url = self.parameters.get("base_url")
        default_headers = self.parameters.get("default_headers")
        if base_url:
            client = openai.OpenAI(api_key=api_key, base_url=base_url, default_headers=default_headers, max_retries=0)
        else:
            client = openai.OpenAI(api_key=api_key, default_headers=default_headers, max_retries=0)
        return client

    def _is_ollama_like(self) -> bool:
        model_type = str(self.parameters.get("model_type", "")).lower()
        if model_type in {"ollama", "ollama_env", "deepseek_ollama", "deepseek-r1-ollama"}:
            return True
        base_url = str(self.parameters.get("base_url") or "").lower()
        return "localhost:11434" in base_url or "127.0.0.1:11434" in base_url

    def _make_provider_adapter(self) -> ProviderAdapter:
        provider = str(self.parameters.get("provider") or "").strip().lower()
        if provider == "ollama":
            return OllamaProviderAdapter()
        if provider == "openai":
            return OpenAIProviderAdapter()
        if self._is_ollama_like():
            return OllamaProviderAdapter()
        return OpenAIProviderAdapter()

    def send_request(self, prompt: str, context: dict[str, Any] | None = None) -> str:  # pragma: no cover - network dependency
        context = context or {}
        adapter = self._make_provider_adapter()
        request = adapter.build_primary_request(prompt, self.parameters, context=context)
        response_endpoint = request.endpoint
        executed_request = request
        # Configuration and SDK construction are local operations, not request
        # failures eligible for the proposal owner's transport retry policy.
        client = None if request.endpoint.startswith("ollama.native") else self._get_client()
        try:
            response = adapter.execute_request(client, request)
        except Exception as exc:
            failure = normalize_request_error(exc)
            if failure is None:
                raise
            error_context = {
                key: value for key, value in context.items()
                if key in {"prompt_id", "batch_size", "attempt", "request_attempt", "run_seed"} and type(value) is int
            }
            error_context.update(request_endpoint=response_endpoint, provider=adapter.name,
                                 provider_error=failure.as_dict())
            self._log_interaction("generation_error", prompt, failure.as_dict(), error_context)
            if failure is exc:
                raise
            raise failure from exc

        # Response decoding/adapter bugs must not trigger another transport.
        provider_result = adapter.parse_response(response_endpoint, response, self.parameters)
        if provider_result is None:
            raise RuntimeError("LLM provider returned no response result")

        response_text = provider_result.text
        usage_dict: dict[str, Any] = dict(provider_result.usage or {})
        response_model = provider_result.response_model
        response_effort = provider_result.response_effort
        extra_context = provider_result.extra_context or {}

        try:
            candidates = json.loads(self._sanitize_model_json(response_text))
        except Exception:
            # Leave raw text if parsing fails; caller will validate.
            candidates = response_text

        if usage_dict:
            context["usage"] = usage_dict
            cached = usage_dict.get("input_tokens_details", {}).get("cached_tokens")
            if cached is not None:
                context["cached_tokens"] = cached
        context["request_endpoint"] = response_endpoint
        context["provider"] = adapter.name
        sent_cache_key = executed_request.kwargs.get("prompt_cache_key") if executed_request else None
        if sent_cache_key is not None:
            context["prompt_cache_key"] = sent_cache_key
        if response_model:
            context["response_model"] = response_model
        if response_effort:
            context["response_effort"] = response_effort
        if extra_context:
            context["provider_debug"] = extra_context

        self._log_interaction("generation", prompt, candidates, context)
        if isinstance(candidates, str):
            return candidates
        return json.dumps(candidates, ensure_ascii=False)


__all__ = ["LLMClientOpenAICompatible"]
