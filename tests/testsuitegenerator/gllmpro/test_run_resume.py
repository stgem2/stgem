"""Public ledger resumes retain completed tests and the original stopping limits."""

from copy import deepcopy
import itertools
import json

import pytest

import stgem.limit as limit_module
from stgem.features import Real
from stgem.limit import CriticalTestCount, ExecutionCount, TestCount as GeneratedTestCount, WallTime
from stgem.monitor.stl import STLRobustness
import stgem.monitor.pystl.robustness as STL
from stgem.task import falsify, generate_critical_tests
from stgem.testgenerator.gllmpro.clients.errors import LLMRequestError
from stgem.testsuitegenerator.gllmpro import LLMTestSuiteGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters


OLD_KEY = "sk-old-fake-public-resume-key"
NEW_KEY = "sk-new-fake-public-resume-key"


def parameters(tmp_path, *, api_key=OLD_KEY, execution_budget=30):
    result = get_LLM_parameters()
    result.update(run_uuid="public-resume", execution_budget=execution_budget, seed=7)
    result["scheduler"]["q_min"] = 1.0
    result["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
    result["client_parameters"].update({
        "model_type": "mock", "log_base_dir": str(tmp_path), "request_retry_delays": [],
    })
    if api_key is not None:
        result["client_parameters"]["api_key"] = api_key
    return result


def scripted_client(monkeypatch, tsg, values=(), *, valid_rounds=None, on_request=None):
    values = itertools.chain(values, (0.9 + index / 10000 for index in itertools.count()))
    requests = []

    def send(prompt, context=None):
        requests.append(deepcopy(context))
        if on_request is not None:
            on_request(len(requests))
        if valid_rounds is not None and len(requests) > valid_rounds:
            raise LLMRequestError("ServiceUnavailable", status_code=503, retryable=False)
        return json.dumps([
            {"input": {"x": [next(values)]}, "est_r": 0.5,
             "lineage_step": 0, "reason": "public resume test"}
            for _ in range(context["batch_size"])
        ])

    monkeypatch.setattr(tsg.llm_loop.generator.client, "send_request", send)
    return requests


def system(executions, on_execute=None):
    def sut(x: Real(min_value=-1, max_value=1)) -> Real("y", min_value=-1, max_value=1):
        executions.append(float(x))
        if on_execute is not None:
            on_execute()
        return x

    return sut


def quantity(tsg, name):
    parts = tsg.limit.get_limits() if hasattr(tsg.limit, "get_limits") else [tsg.limit]
    return max(part.quantities[name] for part in parts if name in part.quantities)


def call(api, tsg, sut, limit, **options):
    return api(sut=sut, formula=options.pop("formula", "y > 0"), limit=limit,
               test_suite_generator=tsg, scale=options.pop("scale", False), **options)


@pytest.mark.parametrize("api", [falsify, generate_critical_tests])
@pytest.mark.parametrize("limit_factory", [ExecutionCount, GeneratedTestCount])
def test_public_resume_returns_prior_and_new_rows_once_and_restores_counts(
    tmp_path, monkeypatch, api, limit_factory,
):
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    scripted_client(monkeypatch, first, [0.8, 0.7, 0.6], valid_rounds=2)
    _, prior, _ = call(api, first, sut, limit_factory(5))
    assert first.llm_loop.status == "InteractionFailure"
    assert prior["robustness"].tolist() == [0.8, 0.7, 0.6]

    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path, api_key=NEW_KEY))
    requests = scripted_client(monkeypatch, resumed, [0.5, 0.4])
    restored = []
    initialize = resumed.initialize

    def inspect_restoration():
        initialize()
        restored.append((quantity(resumed, "executed_tests"), quantity(resumed, "generated_tests"),
                         resumed.min_robustness, resumed.search_space))

    monkeypatch.setattr(resumed, "initialize", inspect_restoration)
    critical, results, _ = call(api, resumed, sut, limit_factory(5))

    assert restored[0][:3] == (3, 3, 0.6)
    assert restored[0][3].recorded_inputs == 5
    assert len(requests) == 1 and requests[0]["batch_size"] == 2
    assert executions == results["robustness"].tolist() == [0.8, 0.7, 0.6, 0.5, 0.4]
    assert critical.empty
    assert results["idx"].tolist() == [1, 2, 3, 4, 5]
    assert results.index.tolist() == [1, 2, 3, 4, 5]
    assert {"accepted", "rejected", "results", "status", "result_status"} <= set(results.columns)
    assert quantity(resumed, "executed_tests") == quantity(resumed, "generated_tests") == 5
    assert resumed.llm_loop.status == "BudgetExhausted"
    assert resumed.llm_loop.generator.client.parameters["api_key"] == NEW_KEY
    ledger_text = resumed.llm_loop.ledger.path.read_text()
    assert OLD_KEY not in ledger_text and NEW_KEY not in ledger_text
    evidence = json.loads((resumed.llm_loop.run_dir / "evidence_bundle.json").read_text())
    assert evidence["total_executed"] == 5 and evidence["status"] == "BudgetExhausted"
    assert evidence["termination_counts"]["interaction_failures"] == 1

    # A completed ledger is a readable result, rather than a fresh allowance.
    completed = LLMTestSuiteGenerator(parameters=parameters(tmp_path, api_key=NEW_KEY))
    no_requests = scripted_client(monkeypatch, completed, valid_rounds=0)
    _, completed_results, _ = call(api, completed, sut, limit_factory(5))
    assert no_requests == []
    assert len(executions) == 5
    assert completed_results["robustness"].tolist() == results["robustness"].tolist()
    assert quantity(completed, "executed_tests") == quantity(completed, "generated_tests") == 5
    assert completed.llm_loop.ledger.path.read_text() == ledger_text
    completed.finalize_run(completed_results)
    assert len(completed_results) == 5


def test_prior_critical_tests_count_toward_the_resumed_goal(tmp_path, monkeypatch):
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    scripted_client(monkeypatch, first, [0.8, 0.2, 0.3], valid_rounds=2)
    critical_limit = CriticalTestCount(3)
    _, prior, _ = call(generate_critical_tests, first, sut,
                       ExecutionCount(10) & critical_limit, robustness_threshold=0.5)
    assert len(prior) == 3 and quantity(first, "critical_test_count") == 2

    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    requests = scripted_client(monkeypatch, resumed, [0.4])
    critical, results, _ = call(generate_critical_tests, resumed, sut,
                              ExecutionCount(10) & critical_limit, robustness_threshold=0.5)

    assert len(requests) == 1
    assert results["robustness"].tolist() == executions == [0.8, 0.2, 0.3, 0.4]
    assert critical["robustness"].tolist() == [0.2, 0.3, 0.4]
    assert quantity(resumed, "critical_test_count") == 3
    assert quantity(resumed, "executed_tests") == quantity(resumed, "generated_tests") == 4
    assert resumed.llm_loop.status == "GoalReached"


def test_reused_resource_limit_and_copied_parameters_do_not_double_restore(tmp_path, monkeypatch):
    executions = []
    sut = system(executions)
    resources = ExecutionCount(5)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    scripted_client(monkeypatch, first, [0.8, 0.7, 0.6], valid_rounds=2)
    call(falsify, first, sut, resources)
    resumed = LLMTestSuiteGenerator(parameters=deepcopy(first.parameters))
    requests = scripted_client(monkeypatch, resumed, [0.5, 0.4])

    _, results, _ = call(falsify, resumed, sut, resources)

    assert len(requests) == 1
    assert len(results) == len(executions) == 5
    assert quantity(resumed, "executed_tests") == quantity(resumed, "generated_tests") == 5
    assert resumed.llm_loop.ledger.path == first.llm_loop.ledger.path


@pytest.mark.parametrize("threshold,values,budget,status", [
    (0.0, [0.8, -0.2], 30, "Falsified"),
    (0.5, [0.8, 0.2], 30, "GoalReached"),
    (0.0, [0.8, 0.7], 2, "BudgetExhausted"),
])
@pytest.mark.parametrize("existing_evidence", [True, False], ids=["existing-bundle", "missing-bundle"])
def test_completed_terminal_ledgers_return_results_without_execution(
    tmp_path, monkeypatch, threshold, values, budget, status, existing_evidence,
):
    executions = []
    sut = system(executions)
    original_parameters = parameters(tmp_path, execution_budget=budget)
    first = LLMTestSuiteGenerator(parameters=original_parameters)
    scripted_client(monkeypatch, first, values)
    _, prior, _ = call(falsify, first, sut, ExecutionCount(10), robustness_threshold=threshold)
    assert first.llm_loop.status == status
    evidence_path = first.llm_loop.run_dir / "evidence_bundle.json"
    original_evidence = evidence_path.read_bytes()
    if not existing_evidence:
        evidence_path.unlink()

    resumed = LLMTestSuiteGenerator(parameters=original_parameters)
    requests = scripted_client(monkeypatch, resumed, valid_rounds=0)
    _, results, _ = call(falsify, resumed, sut, ExecutionCount(10), robustness_threshold=threshold)

    assert requests == []
    assert len(executions) == len(results) == len(prior) == 2
    assert results["robustness"].tolist() == prior["robustness"].tolist()
    assert resumed.llm_loop.status == status
    assert quantity(resumed, "executed_tests") == quantity(resumed, "generated_tests") == 2
    if existing_evidence:
        assert evidence_path.read_bytes() == original_evidence
    else:
        regenerated = json.loads(evidence_path.read_text())
        assert regenerated["unexecuted_plan"] == json.loads(original_evidence)["unexecuted_plan"]
        assert regenerated["status"] == status
        assert regenerated["total_executed"] == 2


@pytest.mark.parametrize("changed", [
    {"formula": "y > 0.1"}, {"scale": True}, {"robustness_threshold": 0.5},
    {"limit": 9}, {"strict_horizon_check": False},
    {"formula": STLRobustness("y > 0", default_sampling_period=0.05)},
])
def test_changed_public_run_context_is_rejected_before_client_setup(tmp_path, monkeypatch, changed):
    sut = system([])
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    scripted_client(monkeypatch, first, [0.8], valid_rounds=1)
    call(falsify, first, sut, ExecutionCount(10))
    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path))

    def unexpected_setup(**kwargs):
        raise AssertionError("Run identity must be validated before client setup")

    monkeypatch.setattr(resumed.llm_loop.generator.client, "setup", unexpected_setup)
    options = dict(changed)
    limit = ExecutionCount(options.pop("limit", 10))
    with pytest.raises(ValueError, match="different"):
        call(falsify, resumed, sut, limit, **options)


def test_ast_goal_identity_includes_tree_values(tmp_path, monkeypatch):
    sut = system([])
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    scripted_client(monkeypatch, first, [0.8], valid_rounds=1)
    original = STLRobustness(STL.Subtract(STL.Signal("y"), STL.Constant(0)))
    call(falsify, first, sut, ExecutionCount(10), formula=original)
    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    changed = STLRobustness(STL.Subtract(STL.Signal("y"), STL.Constant(0.1)))
    with pytest.raises(ValueError, match="different"):
        call(falsify, resumed, sut, ExecutionCount(10), formula=changed)


def test_rejected_context_does_not_skip_validation_on_a_subsequent_attempt(tmp_path, monkeypatch):
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    scripted_client(monkeypatch, first, [0.8], valid_rounds=1)
    call(falsify, first, sut, ExecutionCount(2))
    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    requests = scripted_client(monkeypatch, resumed, [0.7])

    with pytest.raises(ValueError, match="different"):
        call(falsify, resumed, sut, ExecutionCount(2), formula="y > 0.1")
    assert not resumed.has_been_initialized
    assert requests == []

    _, results, _ = call(falsify, resumed, sut, ExecutionCount(2))
    assert resumed.has_been_initialized
    assert len(requests) == 1
    assert results["robustness"].tolist() == executions == [0.8, 0.7]


def test_header_only_resume_has_no_committed_time_to_restore(tmp_path, monkeypatch):
    monkeypatch.setattr(limit_module.time, "perf_counter", lambda: 0.0)
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))

    def interrupt(prompt, context=None):
        raise KeyboardInterrupt("Stopped before a completed request")

    monkeypatch.setattr(first.llm_loop.generator.client, "send_request", interrupt)
    with pytest.raises(KeyboardInterrupt):
        call(falsify, first, sut, ExecutionCount(2) & WallTime(5))
    assert executions == first.llm_loop.history == []

    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    requests = scripted_client(monkeypatch, resumed, [0.8, 0.7])
    _, results, _ = call(falsify, resumed, sut, ExecutionCount(2) & WallTime(5))

    assert len(requests) == 2
    assert results["robustness"].tolist() == executions == [0.8, 0.7]
    assert quantity(resumed, "executed_tests") == quantity(resumed, "generated_tests") == 2


def test_resume_can_supply_a_key_when_the_original_header_had_no_key(tmp_path, monkeypatch):
    sut = system([])
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path, api_key=None))
    scripted_client(monkeypatch, first, [0.8], valid_rounds=1)
    call(falsify, first, sut, ExecutionCount(2))
    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path, api_key=NEW_KEY))
    scripted_client(monkeypatch, resumed, [0.7])
    _, results, _ = call(falsify, resumed, sut, ExecutionCount(2))
    assert len(results) == 2
    assert resumed.llm_loop.generator.client.parameters["api_key"] == NEW_KEY
    assert NEW_KEY not in resumed.llm_loop.ledger.path.read_text()


def test_time_resume_preserves_consumed_time_and_excludes_downtime(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(limit_module.time, "perf_counter", lambda: now[0])
    executions = []

    def execute():
        now[0] += 0.5

    def request(number):
        now[0] += 0.25

    sut = system(executions, on_execute=execute)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    scripted_client(monkeypatch, first, [0.8, 0.7, 0.6], valid_rounds=2, on_request=request)
    call(falsify, first, sut, ExecutionCount(5) & WallTime(5))
    assert now[0] == 2.25

    now[0] = 1000.0
    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    scripted_client(monkeypatch, resumed, [0.5, 0.4], on_request=request)
    initialized = []
    initialize = resumed.initialize

    def inspect_restoration():
        initialize()
        timed = next(limit for limit in resumed._limit_parts() if limit.limits.get("wall_time") == 5)
        initialized.append((timed.report["wall_time"](timed.quantities), timed.quantities["execution_time"]))

    monkeypatch.setattr(resumed, "initialize", inspect_restoration)
    _, results, _ = call(falsify, resumed, sut, ExecutionCount(5) & WallTime(5))

    assert initialized == [(2.25, 1.5)]
    assert len(results) == len(executions) == 5
    timed = next(limit for limit in resumed._limit_parts() if limit.limits.get("wall_time") == 5)
    assert timed.report["wall_time"](timed.quantities) == 3.5
    assert timed.quantities["execution_time"] == 2.5


@pytest.mark.parametrize("use_time_limit", [False, True])
def test_legacy_resume_infers_counts_but_refuses_unknown_consumed_time(
    tmp_path, monkeypatch, use_time_limit,
):
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    scripted_client(monkeypatch, first, [0.8, 0.7, 0.6], valid_rounds=2)
    call(falsify, first, sut, ExecutionCount(5))
    path = first.llm_loop.ledger.path
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        record.pop("run_context", None)
        record.pop("runtime_state", None)
        record.pop("generated_tests", None)
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    requests = scripted_client(monkeypatch, resumed, [0.5, 0.4])

    if use_time_limit:
        with pytest.raises(ValueError, match="legacy.*elapsed"):
            call(falsify, resumed, sut, WallTime(5))
        assert requests == [] and len(executions) == 3
    else:
        _, results, _ = call(falsify, resumed, sut, ExecutionCount(5))
        assert len(results) == len(executions) == 5
        assert quantity(resumed, "executed_tests") == quantity(resumed, "generated_tests") == 5
