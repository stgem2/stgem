"""Client factory for the LLM generator stack."""

from __future__ import annotations

from typing import Any, Dict, Type

from stgem.testgenerator.gllmpro.clients.base import LLMClientBase
from stgem.testgenerator.gllmpro.clients.client_mock import LLMClientMock
from stgem.testgenerator.gllmpro.clients.openai_env import LLMClientOpenAIEnv
from stgem.testgenerator.gllmpro.clients.ollama_env import LLMClientOllamaEnv

_CLIENTS: Dict[str, Type[LLMClientBase]] = {
    "mock": LLMClientMock,
    "openai_env": LLMClientOpenAIEnv,
    "ollama_env": LLMClientOllamaEnv,
}


def make_client(parameters: Dict[str, Any] | None) -> LLMClientBase:
    """Instantiate an LLM client using ``model_type`` selection."""

    params = dict(parameters or {})
    model_type = (params.get("model_type") or "mock").lower()
    if model_type not in _CLIENTS:
        # Never fall back to the mock: its random answers would be logged and
        # reported as results of the requested model.
        raise ValueError(
            f"Unknown LLM model_type {params.get('model_type')!r}. "
            f"Supported: {', '.join(sorted(_CLIENTS))}.")
    return _CLIENTS[model_type](parameters=params)


__all__ = ["make_client"]
