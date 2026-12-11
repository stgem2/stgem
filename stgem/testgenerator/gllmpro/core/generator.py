"""LLM proposer implementing the REASON-stage contract."""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from numbers import Real
from typing import Any, Callable, Iterable, Tuple

from stgem.testgenerator import TestGenerator
from stgem.testgenerator.gllmpro.core.gating import (
    GATE_PASS,
    build_history_index,
    compute_batch_size,
    gate_candidate,
    stable_hash,
)
from stgem.testgenerator.gllmpro.core.prompt_builder import PromptBuilder
from stgem.testgenerator.gllmpro.clients.client_openai import LLMClientOpenAICompatible
from stgem.testgenerator.gllmpro.clients.errors import LLMRequestError, normalize_request_error
from stgem.testgenerator.gllmpro.clients.factory import make_client
from stgem.testgenerator.gllmpro.parsing.json_response import normalize_json_response
from stgem.testsuitegenerator.parameters import get_LLM_parameters


class LLMGenerator(TestGenerator):
    def __init__(
        self,
        generator_parameters: dict[str, Any] | None = None,
        client_parameters: dict[str, Any] | None = None,
        prompt_parameters: dict[str, Any] | None = None,
        ledger: Any | None = None,
    ) -> None:
        defaults = get_LLM_parameters()
        effective_parameters = dict(generator_parameters or defaults)
        super().__init__(models=None, parameters=effective_parameters)
        self.client_parameters = dict(client_parameters or defaults.get("client_parameters", {}))
        self.prompt_parameters = dict(prompt_parameters or defaults.get("prompt_parameters", {}))
        retry_delays = self.client_parameters.get(
            "request_retry_delays", defaults.get("client_parameters", {}).get("request_retry_delays", [1.0, 2.0, 4.0])
        )
        if not isinstance(retry_delays, (list, tuple)):
            raise ValueError("request_retry_delays must be a list or tuple of finite nonnegative numbers")
        validated_delays = []
        for delay in retry_delays:
            if isinstance(delay, bool) or not isinstance(delay, Real):
                raise ValueError("request_retry_delays must contain only finite nonnegative numbers")
            try:
                value = float(delay)
            except (OverflowError, ValueError) as exc:
                raise ValueError("request_retry_delays must contain only finite nonnegative numbers") from exc
            if not math.isfinite(value) or value < 0:
                raise ValueError("request_retry_delays must contain only finite nonnegative numbers")
            validated_delays.append(value)
        self._request_retry_delays = tuple(validated_delays)
        self.client_parameters["request_retry_delays"] = list(validated_delays)

        self.prompt_builder = PromptBuilder(parameters=self.prompt_parameters)
        self.client = make_client(self.client_parameters)
        self.ledger = ledger
        self.prompt_id = 0

        self.input_features: dict[str, Any] = {}
        self.canonical_input_features: dict[str, Any] = {}
        self.output_features: dict[str, Any] = {}
        self.interface_alias_map: dict[str, Any] = {}
        self.input_alias_to_original: dict[str, str] = {}

    def setup(
        self,
        input_features: dict[str, Any],
        output_features: dict[str, Any] | None = None,
        canonical_input_features: dict[str, Any] | None = None,
        interface_alias_map: dict[str, Any] | None = None,
    ) -> None:
        self.input_features = dict(input_features or {})
        self.canonical_input_features = dict(canonical_input_features or self.input_features)
        self.output_features = dict(output_features or {})
        self.interface_alias_map = dict(interface_alias_map or {})
        self.input_alias_to_original = dict(
            ((self.interface_alias_map.get("inputs", {}) or {}).get("alias_to_original", {}))
        )
        self.client.setup(
            prompt_builder=self.prompt_builder,
            input_features=self.input_features,
            output_features=self.output_features,
        )
        self.prompt_builder.set_feature_context(self.input_features, self.output_features)
        if hasattr(self.prompt_builder, "set_interface_alias_map"):
            self.prompt_builder.set_interface_alias_map(self.interface_alias_map)

    def _map_candidate_input_aliases(self, candidate: dict[str, Any]) -> dict[str, Any]:
        if not self.input_alias_to_original:
            return candidate
        if not isinstance(candidate, dict):
            return candidate
        raw_input = candidate.get("input")
        if not isinstance(raw_input, dict):
            return candidate

        mapped_input: dict[str, Any] = {}
        for key, value in raw_input.items():
            mapped_key = self.input_alias_to_original.get(str(key), str(key))
            mapped_input[mapped_key] = value

        mapped = dict(candidate)
        mapped["input"] = mapped_input
        return mapped

    def _parse_candidates(self, raw: Any) -> list[dict[str, Any]]:
        if raw is None:
            return []
        if isinstance(raw, dict):
            return [raw]
        if isinstance(raw, (list, tuple)):
            return [item for item in raw if isinstance(item, dict)]
        try:
            data = json.loads(normalize_json_response(raw) if isinstance(raw, str) else raw)
        except (TypeError, ValueError, RecursionError):
            return []
        if isinstance(data, dict):
            return [data]
        if isinstance(data, list):
            return [obj for obj in data if isinstance(obj, dict)]
        return []

    def _gate_batch(
        self,
        candidates: Iterable[dict[str, Any]],
        *,
        allow_lineage: list[int],
        allow_features: list[str],
        history_hashes: set[str],
        history_inputs: list[dict[str, Any]],
        novelty_tol: float,
    ) -> Tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        outcomes: list[dict[str, Any]] = []
        seen_batch: set[str] = set()

        for idx, cand in enumerate(candidates):
            cand = self._map_candidate_input_aliases(cand)
            normalized, outcome = gate_candidate(
                cand,
                input_features=self.canonical_input_features,
                allow_features=allow_features,
                allow_lineage=allow_lineage,
                history_hashes=history_hashes,
                history_inputs=history_inputs,
                seen_batch=seen_batch,
                proposer_label="LLM",
                tol=novelty_tol,
            )
            outcomes.append({"candidate": cand, "outcome": outcome})
            if normalized is None or outcome != GATE_PASS:
                rejected.append({"candidate": cand, "reason": outcome})
                continue

            normalized["proposal_idx"] = idx
            normalized["batch_id"] = self.prompt_id
            seen_batch.add(stable_hash(normalized.get("input")))
            accepted.append(normalized)
        return accepted, rejected, outcomes

    @staticmethod
    def _wait_for_request_retry(delay: float, should_stop: Callable[[], bool] | None) -> bool:
        """Wait in bounded slices, returning false when the caller must stop."""
        remaining = delay
        while True:
            if should_stop is not None and should_stop():
                return False
            if remaining <= 0:
                return True
            interval = min(remaining, 0.1)
            time.sleep(interval)
            remaining -= interval

    def _send_with_retries(
        self,
        prompt: str,
        context: dict[str, Any],
        llm_io: list[dict[str, Any]],
        should_stop: Callable[[], bool] | None,
    ) -> tuple[Any, dict[str, Any] | None, bool]:
        """Own transport retries independently of unusable-proposal attempts."""
        for request_index in range(len(self._request_retry_delays) + 1):
            if should_stop is not None and should_stop():
                return None, None, True
            request_context = deepcopy(context)
            request_context["request_attempt"] = request_index + 1
            try:
                raw = self.client.send_request(prompt, context=request_context)
            except Exception as exc:
                if isinstance(exc, LLMRequestError):
                    error = exc
                elif isinstance(self.client, LLMClientOpenAICompatible):
                    # These clients normalize failures only at the physical
                    # transport boundary. Bare errors came from configuration
                    # or response processing and must not resend a request.
                    raise
                else:
                    error = normalize_request_error(exc)
                if error is None:
                    raise
                error_data = error.as_dict()
                request_context["request_error"] = error_data
                llm_io.append({
                    "prompt": prompt, "raw": None, "attempt": context["attempt"],
                    "context": deepcopy(request_context),
                })
                if not error.retryable or request_index == len(self._request_retry_delays):
                    return None, {**error_data, "request_attempts": request_index + 1}, False
                if not self._wait_for_request_retry(self._request_retry_delays[request_index], should_stop):
                    return None, None, True
            else:
                llm_io.append({
                    "prompt": prompt, "raw": raw, "attempt": context["attempt"],
                    "context": deepcopy(request_context),
                })
                return raw, None, False

        raise AssertionError("Request retry loop ended without a result")

    def generate_candidates(
        self,
        *,
        history: Iterable[dict[str, Any]] | None = None,
        rejected: list[dict[str, Any]] | None = None,
        allow_features: list[str] | None = None,
        budget_remaining: int,
        max_candidates: int,
        retry_limit: int,
        run_seed: int,
        truncate_k: int,
        truncate_k_prime: int,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        history = list(history or [])
        rejected_all = list(rejected or [])
        allow_features = allow_features or list(self.input_features.keys())

        batch_size = compute_batch_size(
            len(history),
            budget_remaining,
            max_candidates,
            prompt_id=self.prompt_id,
        )
        history_hashes, history_inputs = build_history_index(history)
        novelty_tol = float(self.parameters.get("novelty_tol", 0.0))

        llm_io: list[dict[str, Any]] = []
        gate_outcomes: list[dict[str, Any]] = []
        allow_lineage: list[int] = []
        accepted: list[dict[str, Any]] = []
        request_failure = None
        request_stopped = False

        attempt = 0
        max_attempts = max(1, int(retry_limit))
        base_seed = run_seed
        while attempt < max_attempts and not accepted:
            if should_stop is not None and should_stop():
                request_stopped = True
                break
            prompt, allow_lineage = self.prompt_builder.build_prompt(
                history=history,
                rejected=[],
                batch_size=batch_size,
                attempt=attempt,
                run_seed=base_seed,
                truncate_k=truncate_k,
                truncate_k_prime=truncate_k_prime,
                total_budget=int(self.parameters.get("execution_budget", len(history) + budget_remaining)),
                budget_remaining=budget_remaining,
            )

            context = {
                "prompt_id": self.prompt_id,
                "batch_size": batch_size,
                "attempt": attempt,
                "allow_lineage": allow_lineage,
                "run_seed": base_seed,
            }

            raw, request_failure, request_stopped = self._send_with_retries(
                prompt, context, llm_io, should_stop
            )
            if request_failure is not None or request_stopped:
                break

            parsed = self._parse_candidates(raw)
            accepted_now, rejected_now, gate_now = self._gate_batch(
                parsed,
                allow_lineage=allow_lineage,
                allow_features=allow_features,
                history_hashes=history_hashes,
                history_inputs=history_inputs,
                novelty_tol=novelty_tol,
            )

            accepted.extend(accepted_now)
            rejected_all.extend(rejected_now)
            gate_outcomes.extend(gate_now)

            attempt += 1

        meta = {
            "prompt_id": self.prompt_id,
            "batch_size": batch_size,
            "allow_lineage": allow_lineage,
            "llm_io": llm_io,
            "gate_outcomes": gate_outcomes,
        }
        if request_failure is not None:
            meta["request_failure"] = request_failure
        if request_stopped:
            meta["request_stopped"] = True

        self.prompt_id += 1
        return accepted[:batch_size], rejected_all, meta


__all__ = ["LLMGenerator"]
