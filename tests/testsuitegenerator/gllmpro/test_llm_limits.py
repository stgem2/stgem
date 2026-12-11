"""LLM batch limits, stopping policies and actual per-test counts."""

import csv
import itertools
import json

import pytest

import stgem.limit as limit_module
from stgem.features import Real
from stgem.limit import CriticalTestCount, ExecutionCount, TestCount, WallTime
from stgem.task import falsify, generate_critical_tests
from stgem.testsuitegenerator.gllmpro import LLMTestSuiteGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters


def make_run(tmp_path, monkeypatch, *, values=(), execution_budget=30,
             valid_requests=None, invalid_response="[]", on_request=None,
             on_execute=None, **options):
    parameters = get_LLM_parameters()
    parameters["execution_budget"] = execution_budget
    parameters["seed"] = 1
    parameters["scheduler"]["q_min"] = 1.0
    parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
    parameters["client_parameters"].update({
        "model_type": "mock", "log_base_dir": str(tmp_path),
    })
    parameters.update(options)
    tsg = LLMTestSuiteGenerator(parameters=parameters)
    proposed_values = itertools.chain(values, (0.1 + i / 1000 for i in itertools.count()))
    requests, executions = [], []

    def send_request(prompt, context=None):
        context = dict(context or {})
        requests.append(context)
        if on_request is not None:
            on_request(len(requests))
        if valid_requests is not None and len(requests) > valid_requests:
            return invalid_response
        return json.dumps([
            {
                "input": {"x": [next(proposed_values)]},
                "est_r": 0.5,
                "lineage_step": 0,
                "reason": "deterministic test proposal",
            }
            for _ in range(context["batch_size"])
        ])

    monkeypatch.setattr(tsg.llm_loop.generator.client, "send_request", send_request)

    def sut(x: Real(min_value=-1, max_value=1)) -> Real("y", min_value=-1, max_value=1):  # noqa: F821
        executions.append(float(x))
        if on_execute is not None:
            on_execute(len(executions))
        return x

    return tsg, sut, requests, executions


def quantity(tsg, name):
    limit = tsg.limit
    limits = limit.get_limits() if hasattr(limit, "get_limits") else [limit]
    return next(child.quantities[name] for child in limits if name in child.quantities)


def ledger_iterations(tsg):
    return [
        record for line in tsg.llm_loop.ledger.path.read_text().splitlines()
        if (record := json.loads(line))["type"] == "iteration"
    ]


@pytest.mark.parametrize("limit_factory", [ExecutionCount, TestCount], ids=["execution", "generated"])
def test_caller_limit_caps_the_last_proposed_batch(tmp_path, monkeypatch, limit_factory):
    tsg, sut, requests, executions = make_run(tmp_path, monkeypatch)

    critical, results, returned_tsg = falsify(
        sut=sut, formula="y > 0", limit=limit_factory(5),
        test_suite_generator=tsg, scale=False,
    )

    assert returned_tsg is tsg
    assert len(executions) == len(results) == 5
    assert critical.empty
    assert [request["batch_size"] for request in requests] == [1, 2, 2]
    assert quantity(tsg, "executed_tests") == 5
    assert quantity(tsg, "generated_tests") == 5
    assert quantity(tsg, "critical_test_count") == 0
    assert results["idx"].tolist() == [1, 2, 3, 4, 5]
    assert tsg.llm_loop.status == "BudgetExhausted"


@pytest.mark.parametrize(
    ("threshold", "values", "expected_executions", "expected_critical", "status"),
    [
        (0.5, [0.8, 0.7, 0.2], [0.8, 0.7, 0.2], 0.2, "GoalReached"),
        (-0.5, [0.8, -0.2, -0.8], [0.8, -0.2, -0.8], -0.8, "Falsified"),
    ],
    ids=["positive-threshold", "negative-threshold"],
)
def test_falsify_stops_at_the_callers_threshold(
    tmp_path, monkeypatch, threshold, values, expected_executions, expected_critical, status,
):
    tsg, sut, _, executions = make_run(tmp_path, monkeypatch, values=values)

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=ExecutionCount(10),
        robustness_threshold=threshold, test_suite_generator=tsg, scale=False,
    )

    assert executions == pytest.approx(expected_executions)
    assert results["robustness"].tolist() == pytest.approx(expected_executions)
    assert critical["robustness"].tolist() == pytest.approx([expected_critical])
    assert quantity(tsg, "executed_tests") == len(expected_executions)
    assert quantity(tsg, "generated_tests") == len(expected_executions)
    assert quantity(tsg, "critical_test_count") == 1
    assert tsg.llm_loop.status == status
    assert [
        item["rho"] for iteration in ledger_iterations(tsg) for item in iteration["executed"]
    ] == pytest.approx(expected_executions)
    if threshold > 0:
        assert results["result_status"].tolist() == ["Running", "Running", "GoalReached"]


@pytest.mark.parametrize(
    ("threshold", "values", "expected_executions", "status"),
    [
        (0.0, [-0.8, -0.4, -0.2], [-0.8, -0.4], "Falsified"),
        (0.0, [0.8, -0.2, -0.3], [0.8, -0.2, -0.3], "Falsified"),
        (0.5, [0.8, 0.2, 0.1], [0.8, 0.2, 0.1], "GoalReached"),
    ],
    ids=["starts-with-counterexample", "counterexamples-in-batch", "positive-critical-tests"],
)
def test_generate_critical_tests_honors_counts_greater_than_one(
    tmp_path, monkeypatch, threshold, values, expected_executions, status,
):
    tsg, sut, _, executions = make_run(tmp_path, monkeypatch, values=values)

    critical, results, _ = generate_critical_tests(
        sut=sut, formula="y > 0", limit=ExecutionCount(10) & CriticalTestCount(2),
        robustness_threshold=threshold, test_suite_generator=tsg, scale=False,
    )

    assert executions == pytest.approx(expected_executions)
    assert len(critical) == 2
    assert len(results) == len(expected_executions)
    assert quantity(tsg, "critical_test_count") == 2
    assert quantity(tsg, "executed_tests") == len(expected_executions)
    assert quantity(tsg, "generated_tests") == len(expected_executions)
    assert tsg.llm_loop.status == status


def test_explicit_stop_on_falsification_stops_before_a_lower_critical_threshold(tmp_path, monkeypatch):
    tsg, sut, _, executions = make_run(
        tmp_path, monkeypatch, values=[0.8, -0.2, -0.8], stop_on_falsification=True,
    )

    critical, results, _ = generate_critical_tests(
        sut=sut, formula="y > 0", limit=ExecutionCount(10) & CriticalTestCount(3),
        robustness_threshold=-0.5, test_suite_generator=tsg, scale=False,
    )

    assert executions == pytest.approx([0.8, -0.2])
    assert len(results) == 2
    assert critical.empty
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 2
    assert quantity(tsg, "critical_test_count") == 0
    assert tsg.llm_loop.status == "Falsified"
    final = ledger_iterations(tsg)[-1]
    assert len(final["accepted"]) == 2
    assert len(final["executed"]) == len(final["unexecuted_plan"]) == 1
    assert final["unexecuted_plan"] == final["accepted"][1:]


def test_explicit_stop_on_falsification_continues_past_positive_critical_tests(tmp_path, monkeypatch):
    tsg, sut, _, executions = make_run(
        tmp_path, monkeypatch, values=[0.8, 0.2, -0.2], stop_on_falsification=True,
    )

    critical, results, _ = generate_critical_tests(
        sut=sut, formula="y > 0", limit=ExecutionCount(10) & CriticalTestCount(3),
        robustness_threshold=0.5, test_suite_generator=tsg, scale=False,
    )

    assert executions == pytest.approx([0.8, 0.2, -0.2])
    assert len(critical) == 2
    assert len(results) == 3
    assert quantity(tsg, "critical_test_count") == 2
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 3
    assert tsg.llm_loop.status == "Falsified"


def test_internal_budget_returns_results_without_exhausting_the_callers_limits(tmp_path, monkeypatch):
    tsg, sut, requests, executions = make_run(tmp_path, monkeypatch, execution_budget=5)

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=ExecutionCount(20),
        test_suite_generator=tsg, scale=False,
    )

    assert len(executions) == len(results) == 5
    assert [request["batch_size"] for request in requests] == [1, 2, 2]
    assert critical.empty
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 5
    assert quantity(tsg, "critical_test_count") == 0
    assert not tsg.limit.finished()
    assert tsg.llm_loop.status == "BudgetExhausted"


@pytest.mark.parametrize("invalid_response", ["[]", "not valid JSON"], ids=["empty", "malformed"])
@pytest.mark.parametrize("valid_requests", [0, 2], ids=["first-round", "after-completed-rounds"])
def test_failed_round_preserves_completed_rows_and_truthful_counters(
    tmp_path, monkeypatch, invalid_response, valid_requests,
):
    tsg, sut, requests, executions = make_run(
        tmp_path, monkeypatch, valid_requests=valid_requests, invalid_response=invalid_response,
    )

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=ExecutionCount(10),
        test_suite_generator=tsg, scale=False,
    )

    expected_count = 0 if valid_requests == 0 else 3
    assert len(executions) == len(results) == expected_count
    assert critical.empty
    assert "robustness" in results.columns
    assert results["robustness"].tolist() == pytest.approx(executions)
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == expected_count
    assert quantity(tsg, "critical_test_count") == 0
    assert not tsg.limit.finished()
    assert tsg.llm_loop.status == "InteractionFailure"
    assert len(requests) == valid_requests + 5
    assert [request["attempt"] for request in requests[-5:]] == list(range(5))
    assert len(tsg.llm_loop.history) == expected_count
    final = ledger_iterations(tsg)[-1]
    assert final["status"] == "InteractionFailure"
    assert final["executed"] == []


@pytest.mark.parametrize("expire_during", ["proposal", "batch"])
def test_wall_time_expiration_does_not_execute_the_accepted_suffix(
    tmp_path, monkeypatch, expire_during,
):
    now = [0.0]
    monkeypatch.setattr(limit_module.time, "perf_counter", lambda: now[0])

    def on_request(number):
        if expire_during == "proposal" and number == 1:
            now[0] = 2.0

    def on_execute(number):
        if expire_during == "batch" and number == 2:
            now[0] = 2.0

    tsg, sut, requests, executions = make_run(
        tmp_path, monkeypatch, on_request=on_request, on_execute=on_execute,
    )

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=WallTime(1),
        test_suite_generator=tsg, scale=False,
    )

    expected_count = 0 if expire_during == "proposal" else 2
    assert len(executions) == len(results) == expected_count
    assert len(requests) == (1 if expire_during == "proposal" else 2)
    assert critical.empty
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == expected_count
    assert quantity(tsg, "critical_test_count") == 0
    assert tsg.llm_loop.status == "BudgetExhausted"
    final = ledger_iterations(tsg)[-1]
    assert len(final["unexecuted_plan"]) == 1
    assert final["unexecuted_plan"] == final["accepted"][len(final["executed"]):]
    assert len(final["executed"]) == (0 if expire_during == "proposal" else 1)


def test_wall_time_expiring_during_initialization_returns_an_empty_completed_run(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(limit_module.time, "perf_counter", lambda: now[0])
    tsg, sut, requests, executions = make_run(tmp_path, monkeypatch)
    initialize = tsg.initialize

    def initialize_after_deadline():
        initialize()
        now[0] = 2.0

    monkeypatch.setattr(tsg, "initialize", initialize_after_deadline)

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=WallTime(1),
        test_suite_generator=tsg, scale=False,
    )

    assert executions == requests == []
    assert results.empty and critical.empty
    assert "robustness" in results.columns
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 0
    assert quantity(tsg, "critical_test_count") == 0
    assert tsg.llm_loop.status == "BudgetExhausted"
    assert ledger_iterations(tsg) == []
    evidence = json.loads((tsg.llm_loop.run_dir / "evidence_bundle.json").read_text())
    assert evidence["status"] == "BudgetExhausted"
    assert evidence["total_executed"] == 0


def test_continued_counterexamples_keep_raw_results_and_projection_statuses(tmp_path, monkeypatch):
    search_spaces = []

    def capture_search_space(_):
        if not search_spaces:
            search_spaces.append(tsg.search_space)

    values = [-0.4, -0.2, 0.3]
    tsg, sut, _, executions = make_run(
        tmp_path, monkeypatch, values=values, on_request=capture_search_space,
    )

    critical, results, _ = generate_critical_tests(
        sut=sut, formula="y > 0", limit=ExecutionCount(3) & CriticalTestCount(3),
        test_suite_generator=tsg, scale=False,
    )

    assert executions == pytest.approx(values)
    assert results["robustness"].tolist() == pytest.approx(values)
    assert critical["robustness"].tolist() == pytest.approx(values[:2])
    assert quantity(tsg, "critical_test_count") == 2
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 3
    iterations = ledger_iterations(tsg)
    assert [iteration["status"] for iteration in iterations] == ["Running", "BudgetExhausted"]
    assert [item["rho"] for iteration in iterations for item in iteration["executed"]] == pytest.approx(values)
    with tsg.llm_loop.ledger.projection_path.open(newline="") as handle:
        projection = list(csv.DictReader(handle))
    assert [float(row["rho"]) for row in projection] == pytest.approx(values)
    assert [row["status"] for row in projection[:2]] == ["Falsified", "Falsified"]
    buffer = search_spaces[0].O
    assert buffer.shape[0] == 3
    assert buffer.min() >= 0 and buffer.max() <= 1


@pytest.mark.parametrize("value,threshold,status,critical_count", [
    (0.3, 0.3, "GoalReached", 1),
    (1e-20, 0.0, "BudgetExhausted", 0),
])
def test_ledger_preserves_exact_robustness_at_goal_boundaries(
    tmp_path, monkeypatch, value, threshold, status, critical_count,
):
    tsg, sut, _, _ = make_run(tmp_path, monkeypatch, values=[value])

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=ExecutionCount(1),
        robustness_threshold=threshold, test_suite_generator=tsg, scale=False,
    )

    assert results["robustness"].tolist() == [value]
    assert len(critical) == critical_count
    assert quantity(tsg, "critical_test_count") == critical_count
    assert tsg.llm_loop.history[0]["rho"] == value
    assert ledger_iterations(tsg)[0]["executed"][0]["rho"] == value
    with tsg.llm_loop.ledger.projection_path.open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["rho"]) == value
    assert row["status"] == results.iloc[0]["result_status"] == status
