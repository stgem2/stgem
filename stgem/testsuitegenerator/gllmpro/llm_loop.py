"""Draft-compliant REASON–ACT–OBSERVE loop for LLM falsification."""

from __future__ import annotations

import json
import math
import platform
import random
import sys
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Iterable
from datetime import datetime, timezone

from stgem.testsuitegenerator.gllmpro.utils import Ledger, restore_redacted
from stgem.testsuitegenerator.parameters import get_LLM_parameters
from stgem.testgenerator.gllmpro.core.gating import (
    GATE_PASS,
    build_history_index,
    compute_batch_size,
    gate_candidate,
)
from stgem.testgenerator.gllmpro.core.generator import LLMGenerator
from stgem.testgenerator.gllmpro.clients.client_mock import LLMClientMock
from stgem.testgenerator.gllmpro.parsing.response_parser import CandidateResponseParser
from stgem.testsuitegenerator.gllmpro.scheduler import Scheduler

_LLM_CONSTANTS = get_LLM_parameters(include_constants=True)
STATUS_RUNNING = _LLM_CONSTANTS["STATUS_RUNNING"]
STATUS_FALSIFIED = _LLM_CONSTANTS["STATUS_FALSIFIED"]
STATUS_GOAL_REACHED = _LLM_CONSTANTS["STATUS_GOAL_REACHED"]
STATUS_BUDGET_EXHAUSTED = _LLM_CONSTANTS["STATUS_BUDGET_EXHAUSTED"]
STATUS_INTERACTION_FAILURE = _LLM_CONSTANTS["STATUS_INTERACTION_FAILURE"]


class LLMLoop:
    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        ledger_path: str | None = None,
    ) -> None:
        llm_constants = get_LLM_parameters(include_constants=True)
        self.parameters = dict(llm_constants["params"])
        self.parameters.update(parameters or {})
        self._restored_from_ledger = False
        self._restored_prompt_id = 0
        self._restored_runtime_state: dict[str, Any] = {}
        self._restore_client_state_pending = False
        self.restored_iterations: list[dict[str, Any]] = []
        self.restored_run_state: dict[str, Any] | None = None
        self.restored_run_context: dict[str, Any] | None = None
        self.restored_generated_tests = 0
        self._restored_input_features: dict[str, Any] = {}

        provided_label = self.parameters.get("run_id")
        self.run_label = str(provided_label) if provided_label else None
        self.run_uuid = str(self.parameters.get("run_uuid") or uuid.uuid4())
        resume_enabled = bool(self.parameters.get("resume", True))
        base_dir = Path(
            self.parameters.get("log_base_dir")
            or self.parameters.get("client_parameters", {}).get("log_base_dir")
            or "runs"
        )
        self.parameters["run_uuid"] = self.run_uuid
        self.parameters["run_label"] = self.run_label
        if provided_label is None:
            self.parameters["run_id"] = self.run_uuid

        selected_path = ledger_path or self.parameters.get("ledger_path")
        selected_path = Path(selected_path or base_dir / self.run_uuid / "llm_ledger.jsonl")
        self.ledger = Ledger(selected_path.expanduser().resolve())
        records = []
        if self.ledger.path.exists():
            if not resume_enabled:
                raise FileExistsError("Run ledger already exists; choose a new run_uuid or enable resume")
            records = self._read_ledger_records()
            self._restore_parameters(records)
        self.run_dir = self.ledger.path.parent
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.parameters["run_uuid"] = self.run_uuid
        self.parameters["run_label"] = self.run_label
        self.parameters["ledger_path"] = str(self.ledger.path)

        client_params = dict(self.parameters.get("client_parameters", {}))
        client_params.setdefault("interaction_log_filename", "llm_interactions.jsonl")
        if "seed" in self.parameters and "seed" not in client_params:
            client_params["seed"] = self.parameters["seed"]
        client_params.update(run_id=self.run_uuid, log_base_dir=str(self.run_dir), use_uuid_subdir=False)
        self.parameters["client_parameters"] = client_params
        self.generator = LLMGenerator(
            generator_parameters=self.parameters,
            client_parameters=client_params,
            prompt_parameters=self.parameters.get("prompt_parameters"),
            ledger=self.ledger,
        )

        self.history: list[dict[str, Any]] = []
        scheduler_cfg = self.parameters.get("scheduler", {})
        self.scheduler = Scheduler(
            initial_weights=self.parameters.get("initial_weights", {"LLM": 1.0, "Stochastic": 1.0}),
            q_min=scheduler_cfg.get("q_min", llm_constants["DEFAULT_SCHEDULER"].get("q_min", 0.1)),
            eta=scheduler_cfg.get("eta", 0.3),
        )
        self.weights = dict(self.scheduler.weights)
        self.q_l = float(self.scheduler.q_l)
        self.rng = random.Random(int(self.parameters.get("seed", 1234)))
        self.status = STATUS_RUNNING
        self.iteration = 1
        self._pending_reason: dict[str, Any] | None = None
        self.input_features: dict[str, Any] = {}
        self.output_features: dict[str, Any] = {}
        self._truncate_k = int(self.parameters.get("prompt_parameters", {}).get("truncate_k", 8))
        self._truncate_k_prime = int(self.parameters.get("prompt_parameters", {}).get("truncate_k_prime", 2))
        self._execution_budget = int(self.parameters.get("execution_budget", 1))
        self._lineage_emitted = False
        self._lineage_plot_rendered = False
        self._evidence_stats = {
            "schema_rejections": 0, "constraint_rejections": 0,
            "inbatch_rejections": 0, "history_rejections": 0,
            "llm_calls": 0, "iterations_logged": 0, "interaction_failures": 0,
            "falsified": 0, "goal_reached": 0, "budget_exhausted": 0,
            "total_unexecuted": 0,
        }
        # Runtime objects exist before any saved state is applied.
        if records:
            self._restore_from_ledger(records)

    def _read_ledger_records(self) -> list[dict[str, Any]]:
        """Read committed records once, retaining any incomplete tail for diagnosis."""
        text = self.ledger.path.read_text(encoding="utf-8")
        self.ledger._needs_separator = bool(text and not text.endswith("\n"))
        records = []
        for line in text.splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
        if text.strip() and not any(record.get("type") in {"header", "iteration"} for record in records):
            raise ValueError("Run ledger contains no readable header or iteration")
        return records

    def _restore_parameters(self, records: list[dict[str, Any]]) -> None:
        header = next((record for record in records if record.get("type") == "header"), None)
        if header is None:
            return
        self.run_uuid = header.get("run_uuid", self.run_uuid)
        self.run_label = header.get("run_label", self.run_label)
        current = restore_redacted(self.parameters, {})
        restored = restore_redacted(header.get("parameters") or {}, self.parameters)
        current.update({
            key: {**current.get(key, {}), **value}
            if isinstance(value, dict) and isinstance(current.get(key), dict) else value
            for key, value in restored.items()
        })
        self.parameters = current
        self.restored_run_context = header.get("run_context")
        self._restored_input_features = header.get("constraint_schema") or {}

    @staticmethod
    def _random_state(value):
        return tuple(LLMLoop._random_state(item) for item in value) if isinstance(value, list) else value

    def _restore_from_ledger(self, records: list[dict[str, Any]]) -> None:
        """Apply recorded state without rereading the ledger or resetting objects."""
        iterations = sorted(
            (record for record in records if record.get("type") == "iteration"),
            key=lambda record: int(record.get("iteration", 0)),
        )
        prompt_ids = []
        interaction_count = 0
        for record in records:
            if record.get("type") == "prompt":
                prompt_id = (record.get("context") or {}).get("prompt_id")
                if isinstance(prompt_id, int):
                    prompt_ids.append(prompt_id)
        for record in iterations:
            executed = record.get("executed") or []
            self.history.extend(deepcopy(executed))
            self.restored_generated_tests += int(record.get("generated_tests", len(executed)))
            self.restored_iterations.append({
                key: deepcopy(record[key]) for key in (
                    "iteration", "proposer", "accepted", "rejected", "executed",
                    "unexecuted_plan", "status", "generated_tests",
                ) if key in record
            })
            interactions = record.get("llm_io") or []
            interaction_count += len(interactions)
            for item in interactions:
                prompt_id = (item.get("context") or {}).get("prompt_id")
                if isinstance(prompt_id, int):
                    prompt_ids.append(prompt_id)
            for item in (record.get("accepted") or []) + executed:
                batch_id = item.get("batch_id")
                if isinstance(batch_id, int):
                    prompt_ids.append(batch_id)
            self._accumulate_evidence(
                record, executed, record.get("rejected") or [],
                record.get("unexecuted_plan") or [], record.get("status", STATUS_RUNNING),
            )
        if iterations:
            last = iterations[-1]
            q_after = last.get("q_l_after")
            if q_after is None:
                q_after = last.get("q_l")
            self._set_scheduler_state(last.get("weights"), q_after)
            self.iteration = int(last.get("iteration", 0)) + 1
            self.status = last.get("status", STATUS_RUNNING)
            state = last.get("runtime_state") or {}
            if state and state.get("version") != 1:
                raise ValueError("Unsupported LLM runtime state version")
            self._restored_runtime_state = state
            self.restored_run_state = deepcopy(state.get("run_state"))
            if state.get("rng_state") is not None:
                self.rng.setstate(self._random_state(state["rng_state"]))
        state = self._restored_runtime_state
        self._restored_prompt_id = int(state.get("next_prompt_id", max(prompt_ids, default=-1) + 1))
        self.generator.prompt_id = self._restored_prompt_id
        self._restored_interaction_id = int(state.get("interaction_id", interaction_count))
        self._restored_from_ledger = bool(
            iterations or any(record.get("type") == "header" for record in records)
        )
        self._restore_client_state_pending = self._restored_from_ledger

    def _runtime_state(self, run_state: dict[str, Any] | None = None) -> dict[str, Any]:
        state = {
            "version": 1,
            "rng_state": self.rng.getstate(),
            "next_prompt_id": self.generator.prompt_id,
            "interaction_id": self.generator.client._interaction_id,
        }
        if isinstance(self.generator.client, LLMClientMock):
            state["client_rng_state"] = self.generator.client.test_rng.getstate()
        if run_state is not None:
            state["run_state"] = run_state
        return state

    def setup(
        self,
        input_features: dict[str, Any],
        output_features: dict[str, Any] | None = None,
        llm_input_features: dict[str, Any] | None = None,
        llm_output_features: dict[str, Any] | None = None,
        interface_alias_map: dict[str, Any] | None = None,
        run_context: dict[str, Any] | None = None,
    ) -> None:
        if self._restored_input_features and self._restored_input_features != input_features:
            raise ValueError("Cannot resume ledger with a different input interface")
        if run_context is not None and self.restored_run_context is not None:
            current_context = json.loads(json.dumps(run_context))
            if current_context != self.restored_run_context:
                raise ValueError("Cannot resume ledger with a different goal, interface or limit")
        self.input_features = dict(input_features or {})
        self.output_features = dict(output_features or {})
        llm_inputs = dict(llm_input_features or self.input_features)
        llm_outputs = dict(llm_output_features or self.output_features)

        self.generator.setup(
            input_features=llm_inputs,
            output_features=llm_outputs,
            canonical_input_features=self.input_features,
            interface_alias_map=interface_alias_map,
        )
        # Client setup reseeds its RNG and resets its logging counter.
        if self._restore_client_state_pending:
            self.generator.prompt_id = self._restored_prompt_id
            self.generator.client._interaction_id = self._restored_interaction_id
            state = self._restored_runtime_state.get("client_rng_state")
            if state is not None:
                self.generator.client.test_rng.setstate(self._random_state(state))
            self._restore_client_state_pending = False

        if not self._restored_from_ledger:
            self.ledger.log_header(
                self.run_uuid,
                self.run_label,
                self.parameters,
                self.input_features,
                toolchain={"python": sys.version, "platform": platform.platform()},
                paths={
                    "run_dir": str(self.run_dir),
                    "ledger": str(self.ledger.path),
                    "projection": str(self.ledger.projection_path),
                    "lineage_graph": str(self.ledger.graph_path),
                },
                replay_hint={"model_type": "replay", "ledger_path": str(self.ledger.path)},
                run_context=run_context,
            )
            self._write_schemas()
            self._write_interface_alias_map(interface_alias_map)

    def _write_interface_alias_map(self, interface_alias_map: dict[str, Any] | None) -> None:
        if not interface_alias_map:
            return
        filename = str((self.parameters.get("interface_aliasing", {}) or {}).get("dump_filename") or "interface_alias_map.json")
        path = self.run_dir / filename
        try:
            path.write_text(json.dumps(interface_alias_map, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            return

    def _propose_stochastic(
        self,
        budget_remaining: int,
        *,
        allow_features: list[str],
        allow_lineage: list[int],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        gate_outcomes: list[dict[str, Any]] = []
        if not self.generator.input_features:
            return accepted, rejected, {"prompt_id": None, "batch_size": 1, "allow_lineage": [0], "llm_io": [], "gate_outcomes": []}

        inp: dict[str, list[float]] = {}
        for name, meta in self.generator.canonical_input_features.items():
            count = int(meta.get("control_point", 1))
            lo, hi = float(meta.get("min", -1.0)), float(meta.get("max", 1.0))
            inp[name] = [self.rng.uniform(lo, hi) for _ in range(count)]

        cand = {
            "input": inp,
            "est_r": 0.0,
            "reason": "Exploration chosen by scheduler",
            "lineage_step": 0,
            "metadata": {},
        }

        history_hashes, history_inputs = build_history_index(self.history)
        novelty_tol = float(self.parameters.get("novelty_tol", 0.0))
        normalized, outcome = gate_candidate(
            cand,
            input_features=self.generator.canonical_input_features,
            allow_features=allow_features,
            allow_lineage=allow_lineage,
            history_hashes=history_hashes,
            history_inputs=history_inputs,
            seen_batch=set(),
            proposer_label="Stochastic",
            tol=novelty_tol,
        )
        gate_outcomes.append({"candidate": cand, "outcome": outcome})

        if normalized and outcome == GATE_PASS:
            normalized.update({"proposal_idx": 0, "batch_id": None})
            accepted.append(normalized)
        else:
            rejected.append({"candidate": cand, "reason": outcome})

        return accepted, rejected, {"prompt_id": None, "batch_size": 1, "allow_lineage": allow_lineage or [0], "llm_io": [], "gate_outcomes": gate_outcomes}

    def _set_scheduler_state(self, weights: dict[str, Any] | None, q_val: Any | None) -> None:
        if weights:
            self.scheduler.weights = dict(weights)
        if q_val is not None:
            try:
                self.scheduler.q_l = float(q_val)
            except Exception:
                self.scheduler.q_l = float(self.scheduler.compute_q_l())
        else:
            self.scheduler.q_l = float(self.scheduler.compute_q_l())
        self.weights = dict(self.scheduler.weights)
        self.q_l = float(self.scheduler.q_l)

    def _reason(
        self, budget_remaining: int, *, should_stop: Callable[[], bool] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str, float]:
        allow_features = list(self.input_features.keys())
        proposer, draw = self.scheduler.choose(self.rng)

        if proposer == "LLM":
            accepted, rejected, meta = self.generator.generate_candidates(
                history=self.history,
                rejected=[],
                allow_features=allow_features,
                budget_remaining=budget_remaining,
                max_candidates=int(self.parameters.get("max_candidates", 1)),
                retry_limit=int(self.parameters.get("retry_limit", 1)),
                run_seed=int(self.parameters.get("seed", 1234)) + self.iteration,
                truncate_k=self._truncate_k,
                truncate_k_prime=self._truncate_k_prime,
                should_stop=should_stop,
            )
        else:
            accepted, rejected, meta = self._propose_stochastic(
                budget_remaining,
                allow_features=allow_features,
                allow_lineage=[0],
            )

        last_prompt_id = max(0, int(getattr(self.generator, "prompt_id", 1)) - 1)
        batch_size = (
            compute_batch_size(
                len(self.history),
                budget_remaining,
                int(self.parameters.get("max_candidates", 1)),
                prompt_id=last_prompt_id,
            )
            if proposer == "LLM"
            else 1
        )
        meta.setdefault("batch_size", batch_size)
        meta.setdefault("allow_lineage", [0])
        meta.setdefault("llm_io", [])
        meta.setdefault("gate_outcomes", [])

        return accepted, rejected, meta, proposer, draw

    def _observe(self, proposer: str, executed: list[dict[str, Any]]) -> float:
        if not executed:
            return 0.0
        reward = sum(1.0 - float(item.get("rho", 1.0)) for item in executed) / len(executed)
        self.scheduler.update(proposer, reward)
        self.weights = dict(self.scheduler.weights)
        self.q_l = float(self.scheduler.q_l)
        return reward

    def _emit_lineage_once(self) -> None:
        # Leave lineage plotting to downstream consumers (e.g., tests reading history.csv).
        self._lineage_emitted = True

    def _render_lineage_plot(self) -> str | None:
        # No DOT/PNG emission; history.csv is the source for external plotting.
        return None

    def _write_schemas(self) -> None:
        """Persist gate/request schemas in the run directory for audit/replay."""
        try:
            parser = CandidateResponseParser()
            candidate_model = parser.response_model("act", inputs=self.generator.input_features)
            schema = candidate_model.model_json_schema()
        except Exception:
            return

        out_dir = self.run_dir
        try:
            (out_dir / "llm_request_schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
            (out_dir / "gate_schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            return

    def _write_evidence_bundle(self, final_status: str, unexecuted_plan: list[dict[str, Any]] | None) -> None:
        bundle_path = self.run_dir / "evidence_bundle.json"
        def _rho_key(item: dict[str, Any]) -> float:
            try:
                return float(item.get("rho", float("inf")))
            except Exception:
                return float("inf")

        best = min(
            self.history,
            key=lambda item: (_rho_key(item), int(item.get("k", 0))),
            default=None,
        )
        try:
            best_rho = float(best.get("rho")) if best and best.get("rho") is not None else None
        except Exception:
            best_rho = None
        lineage_plot_path = self._render_lineage_plot()
        evidence = {
            "run_uuid": self.run_uuid,
            "run_label": self.run_label,
            "status": final_status,
            "total_executed": len(self.history),
            "best": {
                "k": best.get("k") if best else None,
                "rho": best_rho,
                "input": best.get("input") if best else None,
                "lineage_step": best.get("lineage_step") if best else None,
                "proposer": best.get("proposer") if best else None,
            },
            "weights": dict(self.weights),
            "q_l": self.q_l,
            "toolchain": {
                "python": sys.version,
                "platform": platform.platform(),
            },
            "paths": {
                "run_dir": str(self.run_dir),
                "ledger": str(self.ledger.path),
                "projection": str(self.ledger.projection_path),
                "lineage_graph": str(self.ledger.graph_path),
            },
            "unexecuted_plan": unexecuted_plan or [],
            "rejections": {
                "schema": self._evidence_stats.get("schema_rejections", 0),
                "constraint": self._evidence_stats.get("constraint_rejections", 0),
                "inbatch": self._evidence_stats.get("inbatch_rejections", 0),
                "history": self._evidence_stats.get("history_rejections", 0),
            },
            "llm_calls": self._evidence_stats.get("llm_calls", 0),
            "iterations_logged": self._evidence_stats.get("iterations_logged", 0),
            "total_unexecuted": self._evidence_stats.get("total_unexecuted", 0),
            "termination_counts": {
                "interaction_failures": self._evidence_stats.get("interaction_failures", 0),
                "falsified": self._evidence_stats.get("falsified", 0),
                "goal_reached": self._evidence_stats.get("goal_reached", 0),
                "budget_exhausted": self._evidence_stats.get("budget_exhausted", 0),
            },
        }
        if lineage_plot_path:
            evidence["paths"]["lineage_plot"] = lineage_plot_path
        try:
            bundle_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            return

    def _accumulate_evidence(
        self,
        meta: dict[str, Any],
        executed: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        unexecuted_plan: list[dict[str, Any]] | None,
        status: str,
    ) -> None:
        gate_outcomes = meta.get("gate_outcomes") or []
        for outcome in gate_outcomes:
            reason = (outcome.get("outcome") or "").lower()
            if "schema" in reason:
                self._evidence_stats["schema_rejections"] += 1
            elif "constraint" in reason:
                self._evidence_stats["constraint_rejections"] += 1
            elif "inbatch" in reason:
                self._evidence_stats["inbatch_rejections"] += 1
            elif "history" in reason:
                self._evidence_stats["history_rejections"] += 1
        self._evidence_stats["llm_calls"] += len(meta.get("llm_io") or [])
        self._evidence_stats["iterations_logged"] += 1
        self._evidence_stats["total_unexecuted"] += len(unexecuted_plan or [])
        if status == STATUS_INTERACTION_FAILURE:
            self._evidence_stats["interaction_failures"] += 1
        if status == STATUS_FALSIFIED:
            self._evidence_stats["falsified"] += 1
        if status == STATUS_GOAL_REACHED:
            self._evidence_stats["goal_reached"] += 1
        if status == STATUS_BUDGET_EXHAUSTED:
            self._evidence_stats["budget_exhausted"] += 1

    def _log_iteration(
        self,
        *,
        proposer: str,
        draw: float,
        q_before: float,
        q_after: float,
        accepted: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        executed: list[dict[str, Any]],
        unexecuted_plan: list[dict[str, Any]] | None,
        reward: float,
        meta: dict[str, Any],
        status: str,
        budget_remaining: int,
        generated_tests: int,
        run_state: dict[str, Any] | None,
    ) -> None:
        iteration_record = {
            "iteration": self.iteration,
            "proposer": proposer,
            "draw": draw,
            "q_l_before": q_before,
            "q_l_after": q_after,
            "accepted": accepted,
            "rejected": rejected,
            "executed": executed,
            "unexecuted_plan": unexecuted_plan or [],
            "reward": reward,
            "weights": dict(self.weights),
            "batch_size": meta.get("batch_size"),
            "allow_lineage": meta.get("allow_lineage"),
            "gate_outcomes": meta.get("gate_outcomes"),
            "llm_io": meta.get("llm_io"),
            "status": status,
            "budget_remaining": budget_remaining,
            "generated_tests": generated_tests,
            "runtime_state": self._runtime_state(run_state),
        }
        if "request_failure" in meta:
            iteration_record["request_failure"] = meta["request_failure"]
        if meta.get("request_stopped"):
            iteration_record["request_stopped"] = True
        self.ledger.log_iteration(iteration_record)
        self._write_llm_interactions_file(
            self.iteration,
            meta,
            executed=executed,
            rejected=rejected,
            unexecuted_plan=unexecuted_plan,
            status=status,
            reward=reward,
            q_before=q_before,
            q_after=q_after,
        )
        self._accumulate_evidence(meta, executed, rejected, unexecuted_plan, status)

        for item in executed:
            # Status is global at the iteration level, but history/projection rows should
            # reflect the outcome of each executed candidate. Otherwise a single falsified
            # candidate marks the whole batch as Falsified and mislabels the earlier
            # non-falsifying candidates. Compute a per-item status so history.csv remains
            # faithful to the individual robustness values.
            item_rho = item.get("rho")
            try:
                rho_val = float(item_rho) if item_rho is not None else float("inf")
            except Exception:
                rho_val = float("inf")

            item_status = status
            if rho_val <= 0.0:
                item_status = STATUS_FALSIFIED
            elif status == STATUS_FALSIFIED:
                item_status = STATUS_RUNNING
            elif status == STATUS_GOAL_REACHED:
                threshold = self.parameters.get("robustness_threshold", 0.0)
                item_status = STATUS_GOAL_REACHED if rho_val <= threshold else STATUS_RUNNING
            elif status == STATUS_BUDGET_EXHAUSTED:
                item_status = STATUS_BUDGET_EXHAUSTED
            elif status == STATUS_INTERACTION_FAILURE:
                item_status = STATUS_INTERACTION_FAILURE

            projection = {
                "k": item.get("k"),
                "batch_id": item.get("batch_id"),
                "prompt_id": meta.get("prompt_id"),
                "proposal_idx": item.get("proposal_idx"),
                "proposer": item.get("proposer"),
                "lineage_step": item.get("lineage_step"),
                "rho": item.get("rho"),
                "est_r": item.get("est_r"),
                "reason": item.get("reason"),
                "input": item.get("input"),
                "metadata": item.get("metadata"),
                "status": item_status,
            }
            self.ledger.log_projection_row(projection)

    def propose(
        self, budget_remaining: int, *, should_stop: Callable[[], bool] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str, float]:
        # This loop owns the ledger; committed runtime state stays in memory.
        q_before = self.q_l
        accepted, rejected, meta, proposer, draw = self._reason(budget_remaining, should_stop=should_stop)
        self._pending_reason = {
            "q_before": q_before,
            "draw": draw,
            "proposer": proposer,
            "meta": meta,
            "rejected": rejected,
        }
        return accepted, rejected, meta, proposer, draw

    def observe(
        self, proposer: str, batch_id: int | None, candidates: list[dict[str, Any]],
        rewards: list[float], status: str, *, robustnesses: list[float] | None = None,
        generated_tests: int | None = None, run_state: dict[str, Any] | None = None,
    ) -> None:
        if robustnesses is not None and len(robustnesses) != len(rewards):
            raise ValueError("Each executed reward must have a robustness value")
        info = self._pending_reason or {
            "q_before": self.q_l,
            "draw": 0.0,
            "proposer": proposer,
            "meta": {},
            "rejected": [],
        }

        executed: list[dict[str, Any]] = []
        unexecuted_plan: list[dict[str, Any]] = []
        for index, (cand, reward) in enumerate(zip(candidates, rewards)):
            # Reward conversion can erase small positive values or move a
            # threshold boundary. Preserve actual monitor values when supplied.
            rho = float(robustnesses[index]) if robustnesses is not None else 1.0 - float(reward)
            entry = {
                "k": len(self.history) + len(executed) + 1,
                "input": cand.get("input"),
                "rho": rho,
                "lineage_step": cand.get("lineage_step", 0),
                "reason": cand.get("reason", ""),
                "proposer": proposer,
                "metadata": cand.get("metadata", {}),
                "batch_id": batch_id,
                "proposal_idx": cand.get("proposal_idx"),
                "est_r": cand.get("est_r"),
            }
            executed.append(entry)

        if len(rewards) < len(candidates):
            unexecuted_plan = candidates[len(rewards) :]

        self.history.extend(executed)
        reward_val = self._observe(proposer, executed)
        self.status = status if status != STATUS_RUNNING else self.status

        self._log_iteration(
            proposer=proposer,
            draw=info.get("draw", 0.0),
            q_before=info.get("q_before", self.q_l),
            q_after=self.q_l,
            accepted=candidates,
            rejected=info.get("rejected", []),
            executed=executed,
            unexecuted_plan=unexecuted_plan,
            reward=reward_val,
            meta=info.get("meta", {}),
            status=self.status,
            budget_remaining=self._execution_budget - len(self.history),
            generated_tests=len(rewards) if generated_tests is None else generated_tests,
            run_state=run_state,
        )

        self.iteration += 1
        self._pending_reason = None

        if self.status != STATUS_RUNNING:
            self._emit_lineage_once()
            self._write_evidence_bundle(self.status, unexecuted_plan)

    def _write_llm_interactions_file(
        self,
        iteration: int,
        meta: dict[str, Any],
        *,
        executed: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        unexecuted_plan: list[dict[str, Any]] | None,
        status: str,
        reward: float,
        q_before: float,
        q_after: float,
    ) -> None:
        llm_io = meta.get("llm_io") if isinstance(meta, dict) else None
        if not llm_io:
            return

        out_dir = self.run_dir / "parsed" / "interactions"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"llm_interactions_step_{iteration:03d}.txt"

        now = datetime.now(timezone.utc)
        ts = now.timestamp()
        ts_iso = now.isoformat().replace("+00:00", "Z")
        client_params = self.parameters.get("client_parameters", {})

        lines: list[str] = []
        for idx, record in enumerate(llm_io):
            prompt = record.get("prompt", "")
            raw = record.get("raw", "")
            attempt_no = record.get("attempt", idx)
            context = dict(record.get("context") or {})
            context.update(
                {
                    "iteration": iteration,
                    "attempt": attempt_no,
                    "status": status,
                    "reward": reward,
                    "q_l_before": q_before,
                    "q_l_after": q_after,
                    "executed_count": len(executed),
                    "rejected_count": len(rejected),
                    "unexecuted_count": len(unexecuted_plan or []),
                }
            )

            # Prefer response-provided model/effort when available, fall back to configured defaults.
            model_logged = context.get("response_model") or client_params.get("model")
            effort_logged = (
                context.get("response_effort")
                or client_params.get("effort")
                or client_params.get("generating_reasoning", {}).get("effort")
            )

            fallback_id = f"{iteration}-{attempt_no}"
            if "request_attempt" in context:
                fallback_id += f"-{context['request_attempt']}"
            lines.append(f"file_path: {self.run_dir / 'llm_interactions.jsonl'}")
            lines.append(f"id: {context.get('id', fallback_id)}")
            lines.append(f"ts: {ts}")
            lines.append(f"ts_iso_utc: {ts_iso}")
            lines.append("jsonl_line: -")
            lines.append(f"run_id: {self.run_uuid}")
            lines.append(f"model_type: {client_params.get('model_type')}")
            lines.append(f"model: {model_logged}")
            lines.append(f"effort: {effort_logged if effort_logged is not None else '-'}")
            lines.append("prompt_type: generation")
            lines.append("prompt:")
            lines.append("---")
            lines.extend(prompt.splitlines())
            lines.append("response:")
            lines.append("---")
            if isinstance(raw, (dict, list)):
                try:
                    raw_text = json.dumps(raw, ensure_ascii=False, indent=2)
                except Exception:
                    raw_text = str(raw)
            else:
                raw_text = str(raw)
            lines.extend(str(raw_text).splitlines())
            lines.append("context:")
            lines.append("---")
            try:
                ctx_text = json.dumps(context, ensure_ascii=False, indent=2)
            except Exception:
                ctx_text = str(context)
            lines.extend(str(ctx_text).splitlines())
            lines.append("---")
            lines.append("")

        try:
            path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        except OSError:
            return
