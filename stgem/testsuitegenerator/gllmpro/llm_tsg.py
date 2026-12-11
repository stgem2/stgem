"""Test suite generator entrypoint for the LLM stack."""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from stgem.features import FeatureVector, PiecewiseConstantSignal, Real, Signal, SignalRepresentation
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.search import SearchSpace
from stgem.sut import SystemUnderTest
from stgem.testsuitegenerator import CheckpointMismatchError, StepResult, TestSuiteGenerator
from stgem.testsuitegenerator.gllmpro.llm_loop import LLMLoop
from stgem.testsuitegenerator.parameters import get_LLM_parameters

_LLM_CONSTANTS = get_LLM_parameters(include_constants=True)
STATUS_BUDGET_EXHAUSTED = _LLM_CONSTANTS["STATUS_BUDGET_EXHAUSTED"]
STATUS_FALSIFIED = _LLM_CONSTANTS["STATUS_FALSIFIED"]
STATUS_GOAL_REACHED = _LLM_CONSTANTS["STATUS_GOAL_REACHED"]
STATUS_INTERACTION_FAILURE = _LLM_CONSTANTS["STATUS_INTERACTION_FAILURE"]
STATUS_RUNNING = _LLM_CONSTANTS["STATUS_RUNNING"]


def _build_input_features(sut: SystemUnderTest) -> Dict[str, Dict[str, Any]]:
    inputs: Dict[str, Dict[str, Any]] = {}
    for feature in sut.new_ifv():
        if isinstance(feature, PiecewiseConstantSignal):
            inputs[feature.name] = {
                "type": feature.__class__.__name__,
                "min": float(feature._min_value),  # pylint: disable=protected-access
                "max": float(feature._max_value),  # pylint: disable=protected-access
                "control_point": feature._N_control_points,  # pylint: disable=protected-access
                "duration": sum(feature._piece_durations),  # pylint: disable=protected-access
                "piece_durations": list(feature._piece_durations),  # pylint: disable=protected-access
            }
        elif isinstance(feature, Real):
            min_value = feature._min_value  # pylint: disable=protected-access
            max_value = feature._max_value  # pylint: disable=protected-access
            inputs[feature.name] = {
                "type": feature.__class__.__name__,
                "min": float(min_value) if min_value is not None else None,
                "max": float(max_value) if max_value is not None else None,
                "control_point": 1,
            }
        else:
            # Unsupported feature types are skipped for now.
            continue
    return inputs


def _build_output_features(sut: SystemUnderTest) -> Dict[str, Dict[str, Any]]:
    """Describe supported outputs without requiring finite bounds."""

    def finite_bound(value: Any) -> float | None:
        if value is None:
            return None
        try:
            bound = float(value)
        except OverflowError:
            return None
        return bound if np.isfinite(bound) else None

    outputs: Dict[str, Dict[str, Any]] = {}
    try:
        features = sut.new_ofv()
    except Exception:
        return outputs

    for feature in features:
        if not isinstance(feature, (Real, Signal, PiecewiseConstantSignal)):
            continue
        metadata = {
            "type": feature.__class__.__name__,
            "min": finite_bound(feature._min_value),  # pylint: disable=protected-access
            "max": finite_bound(feature._max_value),  # pylint: disable=protected-access
        }
        if isinstance(feature, PiecewiseConstantSignal):
            metadata.update({
                "control_point": feature._N_control_points,  # pylint: disable=protected-access
                "duration": sum(feature._piece_durations),  # pylint: disable=protected-access
                "piece_durations": list(feature._piece_durations),  # pylint: disable=protected-access
            })
        outputs[feature.name] = metadata
    return outputs


def _build_interface_aliasing(
    input_features: Dict[str, Dict[str, Any]],
    output_features: Dict[str, Dict[str, Any]],
    *,
    enabled: bool,
) -> tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], dict[str, Any] | None]:
    if not enabled:
        return dict(input_features), dict(output_features), None

    input_original_to_alias = {
        name: f"IN_{idx}"
        for idx, name in enumerate(input_features.keys(), start=1)
    }
    output_original_to_alias = {
        name: f"OUT_{idx}"
        for idx, name in enumerate(output_features.keys(), start=1)
    }

    llm_input_features = {
        alias: dict(input_features[orig])
        for orig, alias in input_original_to_alias.items()
    }
    llm_output_features = {
        alias: dict(output_features[orig])
        for orig, alias in output_original_to_alias.items()
    }

    alias_bundle = {
        "enabled": True,
        "inputs": {
            "original_to_alias": input_original_to_alias,
            "alias_to_original": {v: k for k, v in input_original_to_alias.items()},
        },
        "outputs": {
            "original_to_alias": output_original_to_alias,
            "alias_to_original": {v: k for k, v in output_original_to_alias.items()},
        },
    }
    return llm_input_features, llm_output_features, alias_bundle


class LLMTestSuiteGenerator(TestSuiteGenerator):
    """Thin adapter that evaluates LLMLoop candidates on a SUT/goal."""

    default_parameters: dict[str, Any] = {}

    def __init__(
        self,
        *,
        sut: SystemUnderTest | None = None,
        goal: Monitor | None = None,
        limit: Limit | None = None,
        parameters: dict | None = None,
    ):
        self._explicit_ledger_selection = bool(
            parameters and (parameters.get("ledger_path") or parameters.get("run_uuid"))
        )
        if parameters is None:
            parameters = get_LLM_parameters()

        super().__init__(sut=sut, goal=goal, limit=limit, parameters=parameters)

        self.llm_loop = LLMLoop(parameters=self.parameters)
        # Propagate resolved parameters (including run_uuid, client log paths) back to the TSG view
        self.parameters = self.llm_loop.parameters
        self.input_features: Dict[str, Dict[str, Any]] = {}
        self.output_features: Dict[str, Dict[str, Any]] = {}
        self.internal_results: list[dict[str, Any]] = []
        self.trace_and_raw_robustness_records: list[dict[str, Any]] = []
        self.robustness_threshold = self.parameters.get("robustness_threshold", 0.0)
        self._resuming_public_run = self.llm_loop._restored_from_ledger
        self._restored_history = deepcopy(self.llm_loop.history)
        self._restored_iterations = deepcopy(getattr(self.llm_loop, "restored_iterations", []))
        self._restored_iteration = self.llm_loop.iteration
        self._restored_status = self.llm_loop.status
        self._restored_data_prepended = False

    def restore_checkpoint(self, restored_tsg, data):
        """Resume from the committed ledger without rewinding it to a pickle."""
        if not isinstance(restored_tsg, type(self)):
            raise CheckpointMismatchError("Checkpoint has a different test suite generator type")

        def canonical(value):
            return json.loads(json.dumps(value))

        if canonical(self._run_context()) != canonical(restored_tsg._run_context()):
            raise CheckpointMismatchError("Checkpoint has a different goal, interface, threshold or limit")

        saved_loop = restored_tsg.llm_loop
        saved_path = Path(saved_loop.ledger.path).expanduser().resolve()
        current_path = self.llm_loop.ledger.path
        if not self.parameters.get("resume", True):
            raise CheckpointMismatchError("Checkpoint resume requires resume=True")
        if self._explicit_ledger_selection and (
            current_path != saved_path or self.llm_loop.run_uuid != saved_loop.run_uuid
        ):
            raise CheckpointMismatchError("Checkpoint belongs to a different selected run ledger")
        if not saved_path.is_file():
            raise CheckpointMismatchError("Checkpoint's run ledger is missing")

        target = self
        if current_path != saved_path:
            # A caller using checkpoint_name alone gets a new automatic UUID.
            # Reopen the checkpoint's ledger with the current credentials and
            # task settings, rather than loading its serialized client/limits.
            parameters = deepcopy(self.parameters)
            parameters.update(ledger_path=str(saved_path), run_uuid=saved_loop.run_uuid)
            target = type(self)(sut=self.sut, goal=self.goal, limit=self.limit, parameters=parameters)
            target.setup(rng=self.rng)
            target.robustness_threshold = self.robustness_threshold

        loop = target.llm_loop
        if not loop._restored_from_ledger or loop.run_uuid != saved_loop.run_uuid:
            raise CheckpointMismatchError("Checkpoint does not match the committed run ledger")
        saved_history = canonical(saved_loop.history)
        if (
            saved_loop.iteration > loop.iteration
            or len(saved_history) > len(loop.history)
            or saved_history != canonical(loop.history[:len(saved_history)])
        ):
            raise CheckpointMismatchError("Checkpoint progress is newer than or diverges from its run ledger")
        if target is not self:
            try:
                target.initialize()
            except ValueError as error:
                raise CheckpointMismatchError(str(error)) from error
            self.__dict__.update(target.__dict__)

        # The ledger owns all completed results. finalize_run rebuilds that
        # prefix once, including commits newer than the checkpoint's data.
        return pd.DataFrame()

    def _limit_parts(self):
        if self.limit is None:
            return []
        return self.limit.get_limits() if hasattr(self.limit, "get_limits") else [self.limit]

    def _run_context(self):
        goal = {
            "type": f"{type(self.goal).__module__}.{type(self.goal).__qualname__}",
            "formula": str(self.goal),
        }
        for name in ("default_scale", "default_sampling_period", "default_strict_horizon_check"):
            if hasattr(self.goal, name):
                goal[name] = getattr(self.goal, name)
        # A supplied AST has no formula string. Preserve its defining scalar
        # fields and tree structure instead of comparing '<STL Tree>'.
        if goal["formula"] == "<STL Tree>":
            goal["tree"] = [
                {"type": type(node).__qualname__, "children": len(node.formulas),
                 "fields": {name: value.item() if isinstance(value, np.generic) else value
                            for name, value in vars(node).items()
                            if name in {"name", "val", "lower_time_bound", "upper_time_bound"}}}
                for node in self.goal.formula
            ]
        return {
            "version": 1, "goal": goal,
            "robustness_threshold": float(self.robustness_threshold),
            "inputs": self.input_features, "outputs": self.output_features,
            "limits": [
                {"type": type(limit).__qualname__,
                 "limits": {name: float(maximum) for name, maximum in limit.limits.items()
                            if math.isfinite(maximum)}}
                for limit in self._limit_parts()
            ],
        }

    def _run_state(self, generated_tests=0):
        parts = []
        for limit in self._limit_parts():
            quantities = {}
            for name, current in limit.quantities.items():
                value = limit.report[name](limit.quantities) if name in limit.report else current
                if name == "generated_tests":
                    value += generated_tests  # The runner credits this after step() returns.
                quantities[name] = value.item() if isinstance(value, np.generic) else value
            parts.append({"quantities": quantities})
        return {"version": 1, "limits": parts}

    def _restore_public_run(self):
        if not self._resuming_public_run:
            return
        parts = self._limit_parts()
        state = self.llm_loop.restored_run_state
        if state is None:
            time_quantities = ("wall_time", "execution_time", "generation_time", "training_time")
            if self._restored_iterations and any(math.isfinite(limit.limits.get(name, math.inf))
                                                 for limit in parts for name in time_quantities):
                raise ValueError("Cannot resume time limits from a legacy LLM ledger without elapsed run state")
            inferred = {
                "executed_tests": len(self._restored_history),
                "generated_tests": self.llm_loop.restored_generated_tests,
                "critical_test_count": sum(float(item["rho"]) <= self.robustness_threshold
                                           for item in self._restored_history),
            }
            saved_parts = [{"quantities": inferred} for _ in parts]
        else:
            if state.get("version") != 1 or len(state.get("limits", [])) != len(parts):
                raise ValueError("Invalid LLM ledger run state for the caller's limits")
            saved_parts = state["limits"]
        for limit, saved in zip(parts, saved_parts):
            for name, value in saved["quantities"].items():
                if name not in limit.quantities:
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid restored LLM limit quantity: {name}")
                if name == "wall_time":
                    # Resume committed active time; time between processes is
                    # not charged to the caller's wall-time allowance.
                    limit.initial_wall_time = time.perf_counter() - value
                else:
                    limit.add(name, max(0, value - limit.quantities[name]))
        for item in self._restored_history:
            robustness = float(item["rho"])
            self.search_space.record(self._candidate_to_ifv(item), float(np.clip(robustness, 0.0, 1.0)))
            self.min_robustness = min(self.min_robustness, robustness)
        if self.llm_loop.status == STATUS_INTERACTION_FAILURE:
            self.llm_loop.status = (
                STATUS_RUNNING if self._remaining_batch_budget() > 0 and not (self.limit and self.limit.finished())
                else self._limit_status(self.min_robustness)
            )

    def _prepend_restored_results(self, data):
        if self._restored_data_prepended or not self._restored_history:
            return
        prefix = pd.DataFrame()
        for iteration in self._restored_iterations:
            executed = iteration.get("executed") or []
            if not executed:
                continue
            accepted = iteration.get("accepted") or []
            results = [{"candidate": accepted[index] if index < len(accepted) else item,
                        "robustness": float(item["rho"])} for index, item in enumerate(executed)]
            step_result = {
                "proposer": iteration.get("proposer"), "status": iteration.get("status", STATUS_RUNNING),
                "accepted": accepted, "rejected": iteration.get("rejected") or [], "results": results,
                "robustness": min(item["robustness"] for item in results),
            }
            prefix = super()._append_data(prefix, step_result)
            self.finalize_step(prefix, step_result)
        combined = pd.concat([prefix, data], ignore_index=True)
        combined.index = np.arange(1, len(combined) + 1)
        combined["idx"] = combined.index
        # The runner retains this DataFrame object, so replace its contents in place.
        data.drop(index=data.index, columns=data.columns, inplace=True)
        for name in combined.columns:
            data[name] = combined[name]
        self._restored_data_prepended = True

    def _remaining_batch_budget(self):
        remaining = int(self.parameters["execution_budget"]) - len(self.llm_loop.history)
        for limit in self._limit_parts():
            for quantity in ("generated_tests", "executed_tests"):
                maximum = limit.limits.get(quantity, math.inf)
                if math.isfinite(maximum):
                    consumed = limit.report[quantity](limit.quantities)
                    remaining = min(remaining, math.ceil(maximum - consumed))
        return max(0, remaining)

    def _limit_status(self, robustness=None):
        if any(limit.goals_remaining() == 0 for limit in self._limit_parts()):
            return STATUS_FALSIFIED if robustness is not None and robustness <= 0.0 else STATUS_GOAL_REACHED
        return STATUS_BUDGET_EXHAUSTED

    def _step_result(self, proposer, accepted, rejected, results, status, generated_tests=0):
        result = StepResult(
            {
                "proposer": proposer,
                "status": status,
                "accepted": accepted,
                "rejected": rejected,
                "results": results,
                "robustness": min((item["robustness"] for item in results), default=float("inf")),
            },
            generated_tests=generated_tests,
            terminal=status != STATUS_RUNNING,
            record=bool(results),
        )
        self.internal_results.append(result)
        return result

    def initialize(self):
        if self.has_been_initialized:
            return

        if self.sut is None or self.goal is None:
            raise RuntimeError("sut and goal must be set before initialize().")

        self.input_features = _build_input_features(self.sut)
        self.output_features = _build_output_features(self.sut)
        alias_cfg = self.parameters.get("interface_aliasing", {}) or {}
        llm_input_features, llm_output_features, alias_bundle = _build_interface_aliasing(
            self.input_features,
            self.output_features,
            enabled=bool(alias_cfg.get("enabled", False)),
        )
        prompt_params = self.parameters.setdefault("prompt_parameters", {})
        self.parameters["robustness_threshold"] = self.robustness_threshold
        prompt_params.setdefault("goal_text", str(self.goal))
        # Align the already-constructed prompt builder with the resolved goal text.
        try:
            self.llm_loop.generator.prompt_parameters["goal_text"] = prompt_params["goal_text"]
            if getattr(self.llm_loop.generator, "prompt_builder", None):
                self.llm_loop.generator.prompt_builder.parameters["goal_text"] = prompt_params["goal_text"]
        except Exception:  # pylint: disable=broad-except
            pass
        self.llm_loop.setup(
            input_features=self.input_features,
            output_features=self.output_features,
            llm_input_features=llm_input_features,
            llm_output_features=llm_output_features,
            interface_alias_map=alias_bundle,
            run_context=self._run_context(),
        )
        self._restore_public_run()
        super().initialize()

    def _candidate_to_ifv(self, candidate: dict) -> FeatureVector:
        fv = self.search_space.new_ifv()
        for name, values in (candidate.get("input") or {}).items():
            try:
                feature = fv.feature(name)
                coerced = values
                if isinstance(values, list):
                    if len(values) == 1 and not isinstance(feature, PiecewiseConstantSignal):
                        coerced = values[0]
                    else:
                        coerced = list(values)
                elif isinstance(values, (tuple, set)):
                    coerced = list(values)
                feature.set(coerced)
            except Exception:
                continue
        return fv

    def record_trace_and_raw_robustness(self, input_fv, output_fv, robustness):
        def _to_list(arr):
            try:
                return np.asarray(arr).tolist()
            except Exception:
                return [arr]

        def _serialize_fv(fv: FeatureVector | None):
            if fv is None:
                return {}
            payload: dict[str, Any] = {}
            ranges = getattr(fv, "ranges", {}) or {}
            for name in getattr(fv, "names", []):
                try:
                    feature = fv.feature(name)
                    value = fv[name]
                    if isinstance(feature, Signal):
                        timestamps = value[0, :] if hasattr(value, "__getitem__") else value[0]
                        values = value[1, :] if hasattr(value, "__getitem__") else value[1]
                    elif isinstance(feature, SignalRepresentation):
                        timestamps, values = feature.synthesize_signal()
                    elif np.isscalar(value):
                        timestamps = [0]
                        values = [value]
                    else:
                        continue
                    payload[name] = {
                        "type": feature.__class__.__name__,
                        "timestamps": _to_list(timestamps),
                        "values": _to_list(values),
                        "range": ranges.get(name),
                    }
                except Exception:
                    continue
            return payload

        try:
            scalar = robustness
            record = {
                "k": len(self._restored_history) + len(self.trace_and_raw_robustness_records) + 1,
                "input": _serialize_fv(input_fv),
                "output": _serialize_fv(output_fv),
                "robustness_raw": scalar,
            }

            self.trace_and_raw_robustness_records.append(record)

            run_dir = getattr(self.llm_loop, "run_dir", None)
            if run_dir:
                out_path = Path(run_dir) / "trace_and_raw_robustness.jsonl"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.touch(exist_ok=True)
                with out_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
        except Exception:
            # Keep recording non-fatal.
            return

    def step(self):
        if not self.has_been_initialized:
            self.initialize()

        if self.llm_loop.status != STATUS_RUNNING:
            return self._step_result(None, [], [], [], self.llm_loop.status)

        budget_remaining = self._remaining_batch_budget()
        if budget_remaining <= 0 or (self.limit is not None and self.limit.finished()):
            self.llm_loop.status = self._limit_status()
            return self._step_result(None, [], [], [], self.llm_loop.status)

        accepted, rejected, meta, proposer, _ = self.llm_loop.propose(
            budget_remaining, should_stop=self.limit.finished if self.limit is not None else None,
        )
        if not accepted:
            status = (
                self._limit_status()
                if self.limit is not None and self.limit.finished()
                else STATUS_INTERACTION_FAILURE
            )
            self.llm_loop.observe(proposer, meta.get("prompt_id"), [], [], status,
                                  generated_tests=0, run_state=self._run_state())
            result = self._step_result(proposer, [], rejected, [], status)
            if "request_failure" in meta:
                result["request_failure"] = meta["request_failure"]
            return result

        rewards: list[float] = []
        exec_results: list[dict[str, Any]] = []
        generated_tests = 0
        status = STATUS_RUNNING
        stop_on_falsification = bool(self.parameters.get("stop_on_falsification", False))
        for cand in accepted:
            if generated_tests >= budget_remaining or (self.limit is not None and self.limit.finished()):
                status = self._limit_status()
                break
            input_fv = self._candidate_to_ifv(cand)
            generated_tests += 1
            if self.limit is not None and self.limit.finished():
                status = self._limit_status()
                break
            output_fv, execution_features = self.sut.execute_test_fv(input_fv)
            if self.limit is not None:
                self.limit.add("executed_tests")
                if execution_features and "execution_time" in execution_features:
                    self.limit.add("execution_time", execution_features["execution_time"])
            robustness = self.goal(input_fv | output_fv)
            if isinstance(robustness, (tuple, list)):
                robustness = robustness[0]
            robustness = float(robustness)
            if self.parameters.get("record_traces", False):
                self.record_trace_and_raw_robustness(input_fv, output_fv, robustness)

            rewards.append(1.0 - robustness)
            exec_results.append({"candidate": cand, "robustness": robustness})
            # The shared buffer requires [0, 1]; results and LLM history retain
            # the monitor's robustness, including unscaled counterexamples.
            self.search_space.record(input_fv, float(np.clip(robustness, 0.0, 1.0)))
            self.min_robustness = min(self.min_robustness, robustness)
            if self.limit is not None and robustness <= self.robustness_threshold:
                self.limit.add("critical_test_count")

            if stop_on_falsification and robustness <= 0.0:
                status = STATUS_FALSIFIED
            elif self.limit is not None and self.limit.finished():
                status = self._limit_status(robustness)
            elif generated_tests >= budget_remaining:
                status = STATUS_BUDGET_EXHAUSTED
            if status != STATUS_RUNNING:
                break

        # Preserve the accepted but unexecuted suffix in the ledger.
        self.llm_loop.observe(
            proposer, meta.get("prompt_id"), accepted, rewards, status,
            robustnesses=[item["robustness"] for item in exec_results],
            generated_tests=generated_tests, run_state=self._run_state(generated_tests),
        )
        return self._step_result(proposer, accepted, rejected, exec_results, status, generated_tests)

    def finalize_run(self, data):
        self._prepend_restored_results(data)
        status_changed = False
        if self.llm_loop.status == STATUS_RUNNING and self.limit is not None and self.limit.finished():
            self.llm_loop.status = self._limit_status(self.min_robustness)
            status_changed = True
        evidence_stale = self._resuming_public_run and (
            status_changed or (self.llm_loop.iteration == self._restored_iteration
                               and self.llm_loop.status != self._restored_status)
        )
        if self.llm_loop.status != STATUS_RUNNING and (
            evidence_stale or not (self.llm_loop.run_dir / "evidence_bundle.json").exists()
        ):
            unexecuted_plan = []
            if self.llm_loop.iteration == self._restored_iteration and self._restored_iterations:
                unexecuted_plan = self._restored_iterations[-1].get("unexecuted_plan") or []
            self.llm_loop._emit_lineage_once()
            self.llm_loop._write_evidence_bundle(self.llm_loop.status, unexecuted_plan)
        # Empty interactions are not tests; keep the task API's result schema.
        if "robustness" not in data:
            data["robustness"] = np.array([], dtype=float)

    def finalize_step(self, data, step_result):
        def result_status(result):
            robustness = float(result.get("robustness", float("inf")))
            if robustness <= 0.0:
                return STATUS_FALSIFIED
            if step_result["status"] in {STATUS_FALSIFIED, STATUS_GOAL_REACHED}:
                return STATUS_GOAL_REACHED if robustness <= self.robustness_threshold else STATUS_RUNNING
            return step_result["status"]

        # Expand the dataframe so each executed test is a distinct row with its own robustness/status.
        exec_results = step_result.get("results", []) or []
        if not exec_results:
            return

        # Ensure the row we just appended reflects the first executed result.
        base_idx = data.index.max()
        base_row_id = data.loc[base_idx, "idx"] if "idx" in data.columns else base_idx
        first = exec_results[0]
        data.loc[base_idx, "robustness"] = first.get("robustness")
        data.loc[base_idx, "result_status"] = result_status(first)

        # Duplicate the row structure for the remaining results, adjusting idx/robustness per result.
        for offset, res in enumerate(exec_results[1:], start=1):
            target_idx = base_idx + offset
            data.loc[target_idx] = data.loc[base_idx]
            if "idx" in data.columns:
                data.loc[target_idx, "idx"] = base_row_id + offset
            data.loc[target_idx, "robustness"] = res.get("robustness")
            data.loc[target_idx, "result_status"] = result_status(res)
