from pathlib import Path
import math
import shutil

import numpy as np

import pytest

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal, Real
from stgem.limit import ExecutionCount
from stgem.sut import as_SystemUnderTest
from stgem.task import falsify
from stgem.testsuitegenerator.gllmpro.llm_build_tsg import build_tsg, llm_identifiers
from stgem.testsuitegenerator.gllmpro import (
    build_parent_map,
    compute_depths,
    critical_path,
    load_history,
    plot_lineage,
)

pytestmark = [pytest.mark.benchmark, pytest.mark.slow]

# Benchmark results go to tests/Experiments (gitignored), wherever pytest is run from.
EXPERIMENTS_DIR = Path(__file__).resolve().parents[2] / "Experiments"


def _piecewise_input(name, min_value, max_value, piece_durations, sampling_period):
    return PiecewiseConstantSignal(
        name=name,
        min_value=min_value,
        max_value=max_value,
        piece_durations=piece_durations,
        sampling_period=sampling_period,
    )


def _continuous_output(name, min_value, max_value, sampling_period):
    return Signal(
        name=name,
        min_value=min_value,
        max_value=max_value,
        sampling_period=sampling_period,
    )


def _build_io_features(spec):
    input_names = spec.get("input_names", tuple(f"IN_{i}" for i in range(1, len(spec["input_ranges"]) + 1)))
    if len(input_names) != len(spec["input_ranges"]):
        raise ValueError("input_names and input_ranges must have equal lengths")

    if spec.get("feature_mode") == "real":
        input_features = tuple(
            Real(
                name=input_names[index - 1],
                min_value=value_range[0],
                max_value=value_range[1],
            )
            for index, value_range in enumerate(spec["input_ranges"], start=1)
        )
        output_feature = Real(
            name=spec.get("output_name", "OUT_1"),
            min_value=spec["output_range"][0],
            max_value=spec["output_range"][1],
        )
    else:
        input_features = tuple(
            _piecewise_input(
                input_names[index - 1],
                value_range[0],
                value_range[1],
                spec["piece_durations"],
                spec["signal_sampling_period"],
            )
            for index, value_range in enumerate(spec["input_ranges"], start=1)
        )
        output_feature = _continuous_output(
            spec.get("output_name", "OUT_1"),
            spec["output_range"][0],
            spec["output_range"][1],
            spec["signal_sampling_period"],
        )
    return input_features, output_feature


def _relocate_run_artifacts(source_run_dir, target_run_dir):
    if source_run_dir == target_run_dir or not source_run_dir.exists():
        return

    target_run_dir.mkdir(parents=True, exist_ok=True)
    for item in source_run_dir.iterdir():
        target_item = target_run_dir / item.name
        if target_item.exists():
            if target_item.is_dir():
                shutil.rmtree(target_item)
            else:
                target_item.unlink()
        shutil.move(str(item), str(target_item))

    try:
        source_run_dir.rmdir()
    except OSError:
        pass


def _resolve_history_path(tester, run_dir, source_run_dir):
    llm_loop = getattr(tester, "llm_loop", None)
    if llm_loop is not None:
        ledger = getattr(llm_loop, "ledger", None)
        projection_path = getattr(ledger, "projection_path", None) if ledger is not None else None
        if projection_path is not None:
            history_path = Path(projection_path)
            if history_path.exists():
                return history_path

    for candidate in (run_dir / "history.csv", source_run_dir / "history.csv"):
        if candidate.exists():
            return candidate

    return None


def _plot_lineage_if_history_exists(tester, run_dir, source_run_dir):
    history_path = _resolve_history_path(tester, run_dir, source_run_dir)
    if history_path is None:
        return

    df = load_history(history_path)
    parents = build_parent_map(df)
    depths = compute_depths(parents)
    crit = critical_path(df, parents)
    plot_lineage(
        df,
        parents,
        depths,
        crit,
        out_path=run_dir / "lineage.png",
        show=False,
    )


SUTS = {
    # Category 1: STL/interface cues are sufficient.
    #
    #  The interface names and implication-shaped requirements expose a direct
    # falsification strategy to an LLM: make the sustained-high antecedent true
    # and rely on the model's high-excitation response to violate the low-output
    # consequent.
    "S1": {
        "name": "S1",
        "input_names": ("Excitation_Level",),
        "output_name": "Response_Level",
        "piece_durations": [10] * 7,
        "signal_sampling_period": 0.01,
        "monitor_sampling_period": 0.01,
        "input_ranges": ((1, 3),),
        "output_range": (0, 4),
        "horizon": 50,
    },
    # Category 2: formula/interface cues alone are weak, but robustness history
    # can guide refinement. The smooth nonlinear surface has learnable trends,
    # while the STL requirements reveal only that the response should be pushed
    # below a threshold.
    "S2": {
        "name": "S2",
        "input_names": ("Control_A", "Control_B"),
        "output_name": "Response",
        "piece_durations": [1],
        "signal_sampling_period": 1.0,
        "monitor_sampling_period": 1.0,
        "input_ranges": ((0, 3), (0, 3)),
        "output_range": (-2, 3.5),
        "horizon": 1,
        "feature_mode": "real",
    },
    # Category 3: neither STL/interface cues nor history provide much traction.
    # The response is nearly flat over most of the input space, with a narrow
    # arbitrary violation pocket. Most non-violating samples produce almost the
    # same robustness, so history gives weak or misleading refinement signal.
    "S3": {
        "name": "S3",
        "input_names": ("Input_A", "Input_B"),
        "output_name": "Response",
        "piece_durations": [1],
        "signal_sampling_period": 1.0,
        "monitor_sampling_period": 1.0,
        "input_ranges": ((0, 1), (0, 1)),
        "output_range": (-1, 2),
        "horizon": 1,
        "feature_mode": "real",
    },
}


REQUIREMENTS = {
    "S1": {
        # Original dynamic-SUT requirement. It is implication-shaped and should
        # be easy for an LLM to target from formula structure and signal names.
        # For this requirement, uniform falsification is much less direct: a random
        # sample must make a sustained-high antecedent true across roughly the
        # first 4-5 excitation control points. That gives only an order-of-
        # magnitude hit probability of about 0.4%-5% within a 1500-test budget,
        # depending on monitor boundary handling.
        "R1": (
            "always[0,5](always[0,40](Excitation_Level >= 2.85) -> "
            "eventually[0,3](always[0,1](Response_Level <= 1.2)))"
        ),
        # A slightly relaxed version of the original requirement. 
        # It should still be easy to target with the same strategy, 
        # but the larger violation region may make it more forgiving for 
        # weaker LLMs or for runs that fail to hit the ideal timing on the first try.
        # The lower antecedent threshold makes uniform falsification more likely
        # than R1: roughly 4.5%-31% within a 1500-test budget, depending on
        # whether the monitor effectively requires 5 or 4 high control points.
        "R2": (
            "always[0,5](always[0,40](Excitation_Level >= 2.75) -> "
            "eventually[0,3](always[0,1](Response_Level <= 1.1)))"
        ),
    },
    "S2": {
        # Category 2 variants: simple scalar STL goals with little structural
        # guidance. Successful LLM runs should depend on history-conditioned
        # refinement toward lower-response regions of the hidden surface.
        # These requirement thresholds are set near the smooth valley minimum so uniform
        # search has a lower hit rate, while robustness history can still guide
        # learning-based refinement. Monte Carlo estimates under the current
        # SUT and requirements give about 34% uniform success within 1500 tests for R1 and
        # about 8.5% for R2.
        "R1": "Response>-0.105",
        "R2": "Response>-0.107",
    },
    "S3": {
        # Category 3 variants: the violation pockets are narrow and arbitrary.
        # They should be difficult for semantic reasoning and for local
        # history-based refinement under modest budgets.
        # For these requirements, the pocket radius gives uniform search only about a 4% chance of
        # hitting the violation region within a 1500-test budget, so this case
        # should be hard for both random and learning-based generators.
        "R1": "Response>0",
        "R2": "Response>-0.1",
    },
}


def _expand_control_points(control_points, piece_durations, sampling_period):
    piece_samples = np.maximum(
        1,
        np.rint(np.asarray(piece_durations, dtype=float) / sampling_period).astype(int),
    )
    values = np.repeat(np.asarray(control_points, dtype=float), piece_samples)
    values = np.append(values, float(control_points[-1]))
    timestamps = sampling_period * np.arange(values.size, dtype=float)
    return timestamps, values


def _simulate_sut1_output(Excitation_Level):
    """
    Category 1 dynamic response model.

    Sustained high Excitation_Level activates burst and hold dynamics that push
    Response_Level upward. The S1 requirements intentionally ask for low
    Response_Level under sustained high input, so implication falsification has
    a clear semantic strategy: keep the input high long enough to satisfy the
    antecedent while the model violates the consequent.
    """
    Excitation_Level = np.asarray(Excitation_Level, dtype=float)
    n = Excitation_Level.size
    Response_Level = np.empty(n, dtype=float)

    x1 = 0.0
    x2 = 0.0
    x3 = 0.0
    hold = 0.0

    for t in range(n):
        current = Excitation_Level[t]
        delayed_1 = Excitation_Level[t - 4] if t >= 4 else Excitation_Level[0]
        delayed_2 = Excitation_Level[t - 12] if t >= 12 else Excitation_Level[0]
        phase = t * SUTS["S1"]["signal_sampling_period"]

        tracking_error = current - 2.0
        curvature = tracking_error * tracking_error

        burst = max(0.0, current - 2.30)
        delayed_burst = max(0.0, delayed_1 - 2.25) + 0.6 * max(0.0, delayed_2 - 2.20)

        hold = 0.88 * hold + 0.58 * burst + 0.28 * delayed_burst
        hold = np.clip(hold, 0.0, 2.8)

        x1 = 0.91 * x1 + 0.40 * np.tanh(2.0 * tracking_error) + 0.20 * (delayed_1 - delayed_2)
        x1 = np.clip(x1, -3.5, 3.5)

        x2 = (
            0.88 * x2
            + 0.30 * x1
            + 0.15 * np.sin(2.5 * current + 0.7 * phase)
            - 0.05 * curvature
            + 0.14 * hold
        )
        x2 = np.clip(x2, -3.5, 3.5)

        x3 = (
            0.86 * x3
            + 0.28 * x2
            + 0.14 * np.cos(3.3 * tracking_error + 0.4 * phase)
            + 0.08 * np.tanh(delayed_1 - 2.0)
            + 0.11 * hold
        )
        x3 = np.clip(x3, -3.5, 3.5)

        Response_Level[t] = (
            1.05
            + 0.32 * x1
            + 0.25 * x2
            + 0.22 * x3
            + 0.56 * hold
            + 0.18 * burst
            + 0.10 * np.sin(4.0 * current)
            - 0.08 * curvature
            + 0.06 * np.sin(0.9 * phase + 1.5 * tracking_error)
        )

    return np.clip(Response_Level, SUTS["S1"]["output_range"][0], SUTS["S1"]["output_range"][1])


def get_requirement_for_run(sut_key, requirement_key):
    if sut_key not in REQUIREMENTS:
        raise ValueError(f"Unsupported SUT: {sut_key}")
    if requirement_key not in REQUIREMENTS[sut_key]:
        raise ValueError(f"Unsupported requirement: {sut_key}-{requirement_key}")

    spec = SUTS[sut_key]
    formula = REQUIREMENTS[sut_key][requirement_key]

    return {
        "sut_key": sut_key,
        "name": requirement_key,
        "formular": formula,
        "horizon": spec["horizon"],
        "strict_horizon_check": True,
        "sampling_period": spec["monitor_sampling_period"],
        "scale": True,
    }


SUT1_INPUT_FEATURES, SUT1_OUTPUT_FEATURE = _build_io_features(SUTS["S1"])
SUT2_INPUT_FEATURES, SUT2_OUTPUT_FEATURE = _build_io_features(SUTS["S2"])
SUT3_INPUT_FEATURES, SUT3_OUTPUT_FEATURE = _build_io_features(SUTS["S3"])



def sut1(Excitation_Level):
    """
    Category 1 SUT.

    The input is a sequence of piecewise-constant control points. Sustained high
    excitation pushes the response upward, contradicting the low-response
    consequent in both implication-style requirements.
    """
    timestamps, Excitation_Level_values = _expand_control_points(
        Excitation_Level,
        SUTS["S1"]["piece_durations"],
        SUTS["S1"]["signal_sampling_period"],
    )
    Response_Level_values = _simulate_sut1_output(Excitation_Level_values)
    return [[timestamps, Response_Level_values]]


def sut2(Control_A, Control_B):
    """
    Category 2 SUT.

    The hidden response surface is smooth but nontrivial. The requirements only
    reveal that Response should be pushed below a scalar threshold, so useful
    LLM behavior should appear as history-conditioned refinement rather than
    immediate formula-structure exploitation.
    """
    score = (
        0.8 * math.sin(2.7 * Control_A + 0.4)
        + 0.7 * math.cos(3.1 * Control_B - 0.8)
        - 0.25 * (Control_A - 1.7) ** 2
        + 0.15 * Control_A * Control_B
    )
    return 1.1 + score


def sut3(Input_A, Input_B):
    """
    Category 3 SUT.

    The violation region is a narrow hidden pocket in an otherwise nearly flat
    landscape. Most samples produce similar positive robustness, limiting both
    semantic shortcuts and history-based refinement.
    """
    d1 = ((Input_A - 0.731) / 0.003) ** 2
    d2 = ((Input_B - 0.284) / 0.003) ** 2

    if d1 + d2 < 1.0:
        return -0.2

    return 1.0 + 0.01 * math.sin(40 * Input_A) * math.cos(35 * Input_B)


sut1.__annotations__ = {
    "Excitation_Level": SUT1_INPUT_FEATURES[0],
    "return": FeatureVector(features=[SUT1_OUTPUT_FEATURE]),
}

sut2.__annotations__ = {
    "Control_A": SUT2_INPUT_FEATURES[0],
    "Control_B": SUT2_INPUT_FEATURES[1],
    "return": SUT2_OUTPUT_FEATURE,
}

sut3.__annotations__ = {
    "Input_A": SUT3_INPUT_FEATURES[0],
    "Input_B": SUT3_INPUT_FEATURES[1],
    "return": SUT3_OUTPUT_FEATURE,
}


benchmarks = {
    "S1": sut1,
    "S2": sut2,
    "S3": sut3,
}




def test_synthetic_benchmarks_sota():
    target_requirement_names = [
        ("S1", "R1"),
        # ("S1", "R2"),
        # ("S2", "R1"),
        # ("S2", "R2"),
        # ("S3", "R1"),
    ]

    execution_budget = 1500
    seeds = [1]
    
    # Other presets: OPENAI-GPT-5-2025-08-07, STOCHASTIC-UNIFORM.
    # For GENERIC-LLM, pass client_parameters to build_tsg (see README).
    identifiers = ["MOCK-LLM"]
    alpha_renaming = False


    for identifier in identifiers:
        for sut_key, requirement_key in target_requirement_names:
            primary_requirement = get_requirement_for_run(sut_key, requirement_key)
            benchmark = primary_requirement["sut_key"]

            for seed in seeds:
                req = primary_requirement
                if alpha_renaming and identifier in llm_identifiers:
                    results_dir = f"{EXPERIMENTS_DIR}/SYNTHETIC/{benchmark}_{req['name']}_results/{identifier}_renamed"
                elif not alpha_renaming and identifier in llm_identifiers:
                    results_dir = f"{EXPERIMENTS_DIR}/SYNTHETIC/{benchmark}_{req['name']}_results/{identifier}_unrenamed"
                else:
                    results_dir = f"{EXPERIMENTS_DIR}/SYNTHETIC/{benchmark}_{req['name']}_results/{identifier}_na"

                tsg_parameters, tsg = build_tsg(
                    identifier,
                    results_dir,
                    execution_budget,
                    seed,
                    alpha_renaming,
                )
                formular = req["formular"]
                strict_horizon_check = req["strict_horizon_check"]
                sampling_period = req["sampling_period"]
                llm_context = req.get("llm_context", "")
                if llm_context:
                    tsg_parameters.setdefault("prompt_parameters", {})["goal_text"] = llm_context

                sut = as_SystemUnderTest(benchmarks[benchmark])
                limit = ExecutionCount(execution_budget)

                critical_tests, all_tests, tester = falsify(
                    sut=sut,
                    seed=seed,
                    formula=formular,
                    limit=limit,
                    test_suite_generator=tsg,
                    strict_horizon_check=strict_horizon_check,
                    sampling_period=sampling_period,
                    scale=req["scale"],
                )
                run_uuid = str(tsg.parameters.get("run_uuid", tsg.parameters.get("run_id", "run")))
                source_run_dir = Path(results_dir) / run_uuid
                run_dir = Path(results_dir) / f"seed_{seed}"
                _relocate_run_artifacts(source_run_dir, run_dir)

                try:
                    _plot_lineage_if_history_exists(tester, run_dir, source_run_dir)
                except Exception:
                    # Keep CI from failing if plotting fails or history is empty.
                    pass
