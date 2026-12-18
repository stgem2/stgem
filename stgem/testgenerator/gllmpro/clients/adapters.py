"""Provider adapter layer for OpenAI-compatible clients."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


OPENAI_API_MODES = ("responses", "chat_completions")


def resolve_ollama_base_url(parameters: dict[str, Any]) -> str:
    """Prefer an explicit endpoint, then the configured environment variable."""
    return str(
        parameters.get("base_url")
        or os.getenv(parameters.get("env_base_url_var") or "OLLAMA_BASE_URL")
        or "http://localhost:11434/v1"
    )


@dataclass(frozen=True)
class AdapterRequest:
    """Concrete request to execute on a provider endpoint."""

    endpoint: str
    kwargs: dict[str, Any]


@dataclass(frozen=True)
class ProviderResult:
    """Normalized provider response payload consumed by the shared pipeline."""

    text: str
    usage: dict[str, Any]
    response_model: str | None = None
    response_effort: str | None = None
    extra_context: dict[str, Any] | None = None


class ProviderAdapter(ABC):
    """Interface for provider-specific request/response behavior."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name used for diagnostics."""

    @abstractmethod
    def build_primary_request(
        self,
        prompt: str,
        parameters: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> AdapterRequest:
        """Build the primary API call for this provider."""

    @abstractmethod
    def build_fallback_requests(self, request: AdapterRequest, error: Exception) -> list[AdapterRequest]:
        """Return fallback attempts derived from a failed request."""

    @abstractmethod
    def parse_response(self, endpoint: str, response: Any, parameters: dict[str, Any]) -> ProviderResult:
        """Normalize raw SDK response into shared ProviderResult."""

    def execute_request(self, client: Any, request: AdapterRequest) -> Any:
        """Execute an adapter request against the OpenAI-compatible SDK client."""

        if request.endpoint == "responses":
            return client.responses.create(**request.kwargs)
        if request.endpoint == "chat.completions":
            return client.chat.completions.create(**request.kwargs)
        raise ValueError(f"Unsupported endpoint '{request.endpoint}'")


class OpenAIProviderAdapter(ProviderAdapter):
    """Adapter for OpenAI endpoints (Responses + Chat Completions)."""

    @property
    def name(self) -> str:
        return "openai"

    @staticmethod
    def _usage_to_dict(usage: Any) -> dict[str, Any]:
        if usage is None:
            return {}
        if isinstance(usage, dict):
            return usage
        for attr in ("model_dump", "to_dict", "dict"):
            fn = getattr(usage, attr, None)
            if callable(fn):
                try:
                    data = fn()
                    if isinstance(data, dict):
                        return data
                except Exception:
                    pass
        try:
            return json.loads(json.dumps(usage, default=str))
        except Exception:
            return {}

    @staticmethod
    def _response_to_text(resp: Any) -> str:
        if resp is None:
            return ""
        for attr in ("output_text", "text"):
            val = getattr(resp, attr, None)
            if isinstance(val, str) and val.strip():
                return val
        try:
            output = getattr(resp, "output", None)
            if output:
                first = output[0]
                content = getattr(first, "content", None) or first.get("content")
                if content:
                    first_chunk = content[0]
                    text_val = getattr(first_chunk, "text", None) or (
                        first_chunk.get("text") if isinstance(first_chunk, dict) else None
                    )
                    if isinstance(text_val, str) and text_val.strip():
                        return text_val
                    if isinstance(text_val, list) and text_val:
                        inner = text_val[0]
                        if isinstance(inner, str) and inner.strip():
                            return inner
                        if isinstance(inner, dict) and isinstance(inner.get("text"), str):
                            if inner["text"].strip():
                                return inner["text"]
        except Exception:
            pass
        try:
            return json.dumps(resp.model_dump(), ensure_ascii=False)
        except Exception:
            try:
                return json.dumps(resp, default=str)
            except Exception:
                return ""

    def build_primary_request(
        self,
        prompt: str,
        parameters: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> AdapterRequest:
        del context
        api_mode = parameters.get("api_mode", "responses")
        if not isinstance(api_mode, str) or api_mode not in OPENAI_API_MODES:
            raise ValueError("api_mode must be 'responses' or 'chat_completions'")
        kwargs: dict[str, Any] = {"model": parameters.get("model")}
        timeout = parameters.get("request_timeout") or parameters.get("timeout")
        if timeout:
            kwargs["timeout"] = float(timeout)
        cache_key_enabled = parameters.get("enable_prompt_cache_key", False)
        if not isinstance(cache_key_enabled, bool):
            raise ValueError("enable_prompt_cache_key must be a boolean")
        # GLLMPro supplies its run UUID as run_id. Reuse it across the run's
        # OpenAI-compatible requests to help route prompts with shared prefixes.
        cache_key = parameters.get("run_id") if cache_key_enabled else None
        if cache_key:
            kwargs["prompt_cache_key"] = str(cache_key)

        if api_mode == "responses":
            kwargs["input"] = prompt
            max_tokens = parameters.get("max_tokens", 512)
            if isinstance(max_tokens, (int, float)):
                kwargs["max_output_tokens"] = int(max_tokens)
            effort = parameters.get("effort")
            if effort:
                kwargs["reasoning"] = {"effort": str(effort)}
            return AdapterRequest(endpoint="responses", kwargs=kwargs)

        kwargs["messages"] = [
            {"role": "system", "content": "You are a test generator emitting JSON only."},
            {"role": "user", "content": prompt},
        ]
        temperature = parameters.get("temperature")
        if temperature is not None:
            kwargs["temperature"] = temperature
        max_tokens = parameters.get("max_tokens")
        if isinstance(max_tokens, (int, float)):
            kwargs["max_tokens"] = int(max_tokens)
        return AdapterRequest(endpoint="chat.completions", kwargs=kwargs)

    def build_fallback_requests(self, request: AdapterRequest, error: Exception) -> list[AdapterRequest]:
        del request, error
        return []

    def parse_response(self, endpoint: str, response: Any, parameters: dict[str, Any]) -> ProviderResult:
        del parameters
        if endpoint == "responses":
            usage = self._usage_to_dict(getattr(response, "usage", None))
            model = getattr(response, "model", None)
            effort = None
            reasoning = getattr(response, "reasoning", None)
            if reasoning is not None:
                effort = getattr(reasoning, "effort", None)
            return ProviderResult(
                text=self._response_to_text(response),
                usage=usage,
                response_model=model,
                response_effort=str(effort) if effort else None,
            )

        usage = self._usage_to_dict(getattr(response, "usage", None))
        model = getattr(response, "model", None)
        text = response.choices[0].message.content or "[]"
        return ProviderResult(text=text, usage=usage, response_model=model)


class OllamaProviderAdapter(OpenAIProviderAdapter):
    """Adapter for Ollama's OpenAI-compatible chat-completions interface."""

    @property
    def name(self) -> str:
        return "ollama"

    @staticmethod
    def _build_native_format(parameters: dict[str, Any], requested_batch_size: int = 1) -> str | dict[str, Any]:
        mode = str(parameters.get("ollama_response_format") or "json_object").strip().lower()
        if mode != "json_schema":
            return "json"

        log_path = parameters.get("log_jsonl_path")
        if log_path:
            schema_path = Path(str(log_path)).parent / "llm_request_schema.json"
            if schema_path.exists():
                try:
                    schema = json.loads(schema_path.read_text(encoding="utf-8"))
                    if isinstance(schema, dict) and schema:
                        batch = max(1, int(requested_batch_size or 1))
                        if batch > 1:
                            # When multiple candidates are requested, force an array payload.
                            # Keep shared definitions at the document root so item $ref paths
                            # like "#/$defs/..." remain resolvable by Ollama.
                            item_schema = dict(schema)
                            defs = item_schema.pop("$defs", None)
                            definitions = item_schema.pop("definitions", None)

                            wrapped: dict[str, Any] = {
                                "type": "array",
                                "items": item_schema,
                                "minItems": 1,
                                "maxItems": batch,
                            }
                            if isinstance(defs, dict) and defs:
                                wrapped["$defs"] = defs
                            if isinstance(definitions, dict) and definitions:
                                wrapped["definitions"] = definitions
                            return wrapped
                        return schema
                except Exception:
                    pass
        return "json"

    @staticmethod
    def _extract_json_object_from_reasoning(reasoning: str) -> str | None:
        """Best-effort extraction of a JSON object from reasoning text.

        Some Ollama R1 responses place structured output in a reasoning field
        while assistant content is empty.
        """

        if not reasoning or not isinstance(reasoning, str):
            return None

        decoder = json.JSONDecoder()
        required = {"input", "est_r", "lineage_step", "reason"}
        best_obj: dict[str, Any] | None = None
        best_score = -1
        best_pos = -1

        for pos, ch in enumerate(reasoning):
            if ch != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(reasoning[pos:])
            except Exception:
                continue
            if not isinstance(candidate, dict):
                continue

            score = len(required.intersection(candidate.keys()))
            # Prefer objects matching more required keys; tie-break by later position.
            if score > best_score or (score == best_score and pos > best_pos):
                best_obj = candidate
                best_score = score
                best_pos = pos

        if best_obj is None:
            return None
        return json.dumps(best_obj, ensure_ascii=False)

    def build_primary_request(
        self,
        prompt: str,
        parameters: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> AdapterRequest:
        context = context or {}
        model_name = parameters.get("model")
        max_tokens = parameters.get("max_tokens")
        timeout = parameters.get("request_timeout") or parameters.get("timeout")
        requested_batch_size = int(context.get("batch_size", 1) or 1)
        kwargs: dict[str, Any] = {
            "base_url": resolve_ollama_base_url(parameters),
            "payload": {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": "You are a test generator emitting JSON only."},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "format": self._build_native_format(parameters, requested_batch_size=requested_batch_size),
                "think": bool(parameters.get("ollama_think", False)),
            },
            "timeout": float(timeout) if timeout else None,
        }

        options: dict[str, Any] = {}
        temperature = parameters.get("temperature")
        if temperature is not None:
            options["temperature"] = temperature
        top_p = parameters.get("top_p")
        if top_p is not None:
            options["top_p"] = top_p
        top_k = parameters.get("top_k")
        if top_k is not None:
            options["top_k"] = top_k
        repeat_penalty = parameters.get("repeat_penalty")
        if repeat_penalty is not None:
            options["repeat_penalty"] = repeat_penalty
        presence_penalty = parameters.get("presence_penalty")
        if presence_penalty is not None:
            options["presence_penalty"] = presence_penalty
        if isinstance(max_tokens, (int, float)):
            # In multi-candidate mode, treat max_tokens as a per-candidate budget.
            # Ollama's num_predict caps total completion tokens for the whole response.
            per_candidate = max(1, int(max_tokens))
            total_predict = per_candidate * max(1, int(requested_batch_size or 1))
            options["num_predict"] = total_predict
        if options:
            kwargs["payload"]["options"] = options

        return AdapterRequest(endpoint="ollama.native.chat", kwargs=kwargs)

    def execute_request(self, client: Any, request: AdapterRequest) -> Any:
        if request.endpoint != "ollama.native.chat":
            return super().execute_request(client, request)

        del client
        base_url = resolve_ollama_base_url(request.kwargs).rstrip("/")
        api_root = base_url[:-3] if base_url.endswith("/v1") else base_url
        url = f"{api_root}/api/chat"

        payload = request.kwargs.get("payload") or {}
        timeout = request.kwargs.get("timeout")
        encoded = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Ollama native chat failed (HTTP {exc.code})") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError("Ollama native chat connection failed") from exc

        try:
            return json.loads(body)
        except Exception as exc:
            raise RuntimeError("Ollama native chat returned a non-JSON payload") from exc

    def build_fallback_requests(self, request: AdapterRequest, error: Exception) -> list[AdapterRequest]:
        del request, error
        return []

    def parse_response(self, endpoint: str, response: Any, parameters: dict[str, Any]) -> ProviderResult:
        if endpoint != "ollama.native.chat":
            return super().parse_response(endpoint, response, parameters)

        if isinstance(response, dict):
            resp = response
        else:
            resp = {}

        usage = {
            "prompt_tokens": resp.get("prompt_eval_count"),
            "completion_tokens": resp.get("eval_count"),
            "total_tokens": (resp.get("prompt_eval_count") or 0) + (resp.get("eval_count") or 0),
            "prompt_eval_duration": resp.get("prompt_eval_duration"),
            "eval_duration": resp.get("eval_duration"),
            "total_duration": resp.get("total_duration"),
        }
        model = resp.get("model")

        text = "[]"
        debug_payload: dict[str, Any] | None = None
        debug_enabled = bool(parameters.get("ollama_debug_dump_raw_response", False))
        message = resp.get("message") if isinstance(resp.get("message"), dict) else None
        finish_reason = resp.get("done_reason")

        if message is not None:
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                text = content
                source = "content"
            else:
                reasoning = message.get("thinking")
                if isinstance(reasoning, str) and reasoning.strip():
                    extracted = self._extract_json_object_from_reasoning(reasoning)
                    if extracted:
                        text = extracted
                        source = "reasoning_extracted_json"
                    else:
                        source = "reasoning_no_extract"
                else:
                    source = "empty"

            if debug_enabled:
                debug_payload = {
                    "content": content,
                    "reasoning": message.get("thinking"),
                    "finish_reason": finish_reason,
                    "parsed_text_source": source,
                    "parsed_text": text,
                }
        elif debug_enabled:
            debug_payload = {
                "content": None,
                "reasoning": None,
                "finish_reason": None,
                "parsed_text_source": "no_message",
                "parsed_text": text,
            }

        return ProviderResult(text=text, usage=usage, response_model=model, extra_context=debug_payload)


__all__ = [
    "AdapterRequest",
    "ProviderAdapter",
    "ProviderResult",
    "OpenAIProviderAdapter",
    "OllamaProviderAdapter",
    "resolve_ollama_base_url",
]
