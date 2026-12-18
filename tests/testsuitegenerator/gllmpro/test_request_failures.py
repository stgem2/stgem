"""Provider failures have one bounded retry policy and retain completed tests."""

import itertools
import json

import pytest

import stgem.limit as limit_module
import stgem.testgenerator.gllmpro.core.generator as generator_module
from stgem.features import Real
from stgem.limit import ExecutionCount, WallTime
from stgem.task import falsify
from stgem.testgenerator.gllmpro.clients.errors import LLMRequestError
from stgem.testsuitegenerator.gllmpro import LLMTestSuiteGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters


def make_run(tmp_path, monkeypatch, *, failures, valid_requests=0,
             retry_delays=(0, 0), on_failure=None):
    parameters = get_LLM_parameters()
    parameters.update(execution_budget=30, seed=1)
    parameters["scheduler"]["q_min"] = 1.0
    parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
    parameters["client_parameters"].update({
        "model_type": "mock",
        "log_base_dir": str(tmp_path),
        "request_retry_delays": list(retry_delays),
    })
    tsg = LLMTestSuiteGenerator(parameters=parameters)
    requests, executions = [], []
    failure_stream = iter(failures)
    values = (0.1 + i / 1000 for i in itertools.count())

    def send_request(prompt, context=None):
        context = dict(context or {})
        requests.append(context)
        if len(requests) > valid_requests:
            failure = next(failure_stream, None)
            if failure is not None:
                if on_failure is not None:
                    on_failure(len(requests))
                raise failure
        return json.dumps([
            {
                "input": {"x": [next(values)]}, "est_r": 0.5,
                "lineage_step": 0, "reason": "deterministic test proposal",
            }
            for _ in range(context["batch_size"])
        ])

    monkeypatch.setattr(tsg.llm_loop.generator.client, "send_request", send_request)

    def sut(x: Real(min_value=0, max_value=1)) -> Real("y", min_value=0, max_value=1):  # noqa: F821
        executions.append(float(x))
        return x

    return tsg, sut, requests, executions


def quantity(tsg, name):
    limit = tsg.limit
    limits = limit.get_limits() if hasattr(limit, "get_limits") else [limit]
    return next(child.quantities[name] for child in limits if name in child.quantities)


def iterations(tsg):
    return [
        record for line in tsg.llm_loop.ledger.path.read_text().splitlines()
        if (record := json.loads(line))["type"] == "iteration"
    ]


def assert_recorded_requests(tsg, requests):
    records = iterations(tsg)
    interactions = [item for record in records for item in record["llm_io"]]
    assert len(interactions) == len(requests)
    evidence = json.loads((tsg.llm_loop.run_dir / "evidence_bundle.json").read_text())
    assert evidence["llm_calls"] == len(requests)
    interaction_ids = [
        line.removeprefix("id: ")
        for path in (tsg.llm_loop.run_dir / "parsed" / "interactions").glob("*.txt")
        for line in path.read_text().splitlines()
        if line.startswith("id: ")
    ]
    assert len(interaction_ids) == len(requests)
    assert len(set(interaction_ids)) == len(interaction_ids)
    if "request_failure" in records[-1]:
        assert tsg.internal_results[-1]["request_failure"] == records[-1]["request_failure"]
    return records


def assert_failure_summary(record, *, error_type, status_code, retryable, attempts):
    failure = record["request_failure"]
    assert failure["error_type"] == error_type
    assert failure.get("status_code") == status_code
    assert failure["retryable"] is retryable
    assert failure["request_attempts"] == attempts
    failed_interactions = [item for item in record["llm_io"] if item["raw"] is None]
    assert len(failed_interactions) == attempts
    for interaction in failed_interactions:
        error = interaction["context"]["request_error"]
        assert error["error_type"] == error_type
        assert error.get("status_code") == status_code
        assert error["retryable"] is retryable


@pytest.fixture(autouse=True)
def no_real_backoff_sleep(monkeypatch):
    monkeypatch.setattr(generator_module.time, "sleep", lambda seconds: None)


@pytest.mark.parametrize(
    ("error_type", "status_code"),
    [("RateLimitError", 429), ("TimeoutError", None)],
    ids=["http-429", "timeout"],
)
def test_transient_failures_recover_within_the_same_proposal(
    tmp_path, monkeypatch, error_type, status_code,
):
    failures = [
        TimeoutError("private-transport-body-test-marker") if status_code is None
        else LLMRequestError(error_type, status_code=status_code, retryable=True)
        for _ in range(2)
    ]
    tsg, sut, requests, executions = make_run(tmp_path, monkeypatch, failures=failures)

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=ExecutionCount(3),
        test_suite_generator=tsg, scale=False,
    )

    assert len(executions) == len(results) == 3
    assert critical.empty
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 3
    assert quantity(tsg, "critical_test_count") == 0
    assert tsg.llm_loop.status == "BudgetExhausted"
    assert len(requests) == 4
    assert [context["request_attempt"] for context in requests] == [1, 2, 3, 1]
    assert [context["attempt"] for context in requests] == [0, 0, 0, 0]
    assert [context["prompt_id"] for context in requests] == [0, 0, 0, 1]
    records = assert_recorded_requests(tsg, requests)
    first = records[0]
    assert not first.get("request_failure")
    assert len(first["llm_io"]) == 3
    for interaction in first["llm_io"][:2]:
        assert interaction["raw"] is None
        assert interaction["context"]["request_error"]["error_type"] == error_type
        assert interaction["context"]["request_error"].get("status_code") == status_code
    assert first["llm_io"][2]["raw"] is not None
    assert "private-transport-body-test-marker" not in tsg.llm_loop.ledger.path.read_text()


@pytest.mark.parametrize("retry_delays", [[], [0], [0, 0]], ids=["disabled", "one-retry", "two-retries"])
def test_request_retry_exhaustion_does_not_repeat_the_proposal_retry_loop(tmp_path, monkeypatch, retry_delays):
    failure = LLMRequestError("RateLimitError", status_code=429, retryable=True)
    tsg, sut, requests, executions = make_run(
        tmp_path, monkeypatch, failures=itertools.repeat(failure), retry_delays=retry_delays,
    )

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=ExecutionCount(10),
        test_suite_generator=tsg, scale=False,
    )

    expected_attempts = len(retry_delays) + 1
    assert executions == []
    assert critical.empty and results.empty
    assert "robustness" in results.columns
    assert len(requests) == expected_attempts
    assert [context["request_attempt"] for context in requests] == list(range(1, expected_attempts + 1))
    assert {context["attempt"] for context in requests} == {0}
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 0
    assert quantity(tsg, "critical_test_count") == 0
    assert not tsg.limit.finished()
    assert tsg.llm_loop.status == "InteractionFailure"
    records = assert_recorded_requests(tsg, requests)
    assert len(records) == 1
    assert_failure_summary(
        records[0], error_type="RateLimitError", status_code=429,
        retryable=True, attempts=expected_attempts,
    )


def test_exhausted_transient_request_preserves_completed_batches(tmp_path, monkeypatch):
    failure = LLMRequestError("InternalServerError", status_code=503, retryable=True)
    tsg, sut, requests, executions = make_run(
        tmp_path, monkeypatch, failures=itertools.repeat(failure), valid_requests=2,
    )

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=ExecutionCount(10),
        test_suite_generator=tsg, scale=False,
    )

    assert len(executions) == len(results) == 3
    assert results["robustness"].tolist() == pytest.approx(executions)
    assert results["idx"].tolist() == [1, 2, 3]
    assert critical.empty
    assert len(requests) == 5
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 3
    assert quantity(tsg, "critical_test_count") == 0
    assert not tsg.limit.finished()
    assert tsg.llm_loop.status == "InteractionFailure"
    assert len(tsg.llm_loop.history) == 3
    records = assert_recorded_requests(tsg, requests)
    assert len(records) == 3
    assert records[-1]["executed"] == []
    assert_failure_summary(
        records[-1], error_type="InternalServerError", status_code=503,
        retryable=True, attempts=3,
    )


@pytest.mark.parametrize("status_code", [400, 401])
def test_permanent_provider_failure_is_not_retried_and_preserves_results(tmp_path, monkeypatch, status_code):
    failure = LLMRequestError("ProviderHTTPError", status_code=status_code, retryable=False)
    tsg, sut, requests, executions = make_run(
        tmp_path, monkeypatch, failures=itertools.repeat(failure), valid_requests=1,
    )

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=ExecutionCount(10),
        test_suite_generator=tsg, scale=False,
    )

    assert len(executions) == len(results) == 1
    assert critical.empty
    assert len(requests) == 2
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 1
    assert quantity(tsg, "critical_test_count") == 0
    assert not tsg.limit.finished()
    assert tsg.llm_loop.status == "InteractionFailure"
    records = assert_recorded_requests(tsg, requests)
    assert_failure_summary(
        records[-1], error_type="ProviderHTTPError", status_code=status_code,
        retryable=False, attempts=1,
    )


def test_programming_error_propagates_without_request_or_proposal_retries(tmp_path, monkeypatch):
    tsg, sut, requests, executions = make_run(
        tmp_path, monkeypatch, failures=itertools.repeat(RuntimeError("unexpected client bug")),
    )

    with pytest.raises(RuntimeError, match="unexpected client bug"):
        falsify(
            sut=sut, formula="y > 0", limit=ExecutionCount(10),
            test_suite_generator=tsg, scale=False,
        )

    assert len(requests) == 1
    assert executions == []
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 0
    assert quantity(tsg, "critical_test_count") == 0


@pytest.mark.parametrize("expire_during", ["failed-request", "backoff"])
def test_wall_time_expiration_stops_retrying_without_losing_completed_results(
    tmp_path, monkeypatch, expire_during,
):
    now, waits = [0.0], []
    monkeypatch.setattr(limit_module.time, "perf_counter", lambda: now[0])

    def fail_after_deadline(_):
        if expire_during == "failed-request":
            now[0] = 2.0

    def expire_while_waiting(seconds):
        waits.append(seconds)
        now[0] = 2.0

    monkeypatch.setattr(generator_module.time, "sleep", expire_while_waiting)
    failure = LLMRequestError("RateLimitError", status_code=429, retryable=True)
    tsg, sut, requests, executions = make_run(
        tmp_path, monkeypatch, failures=itertools.repeat(failure),
        valid_requests=1, retry_delays=(10, 10), on_failure=fail_after_deadline,
    )

    critical, results, _ = falsify(
        sut=sut, formula="y > 0", limit=WallTime(1),
        test_suite_generator=tsg, scale=False,
    )

    assert len(requests) == 2
    assert len(executions) == len(results) == 1
    assert results["robustness"].tolist() == pytest.approx(executions)
    assert critical.empty
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == 1
    assert quantity(tsg, "critical_test_count") == 0
    assert tsg.limit.finished()
    assert tsg.llm_loop.status == "BudgetExhausted"
    records = assert_recorded_requests(tsg, requests)
    assert records[-1]["status"] == "BudgetExhausted"
    assert records[-1]["executed"] == []
    assert len(records[-1]["llm_io"]) == 1
    assert records[-1]["llm_io"][0]["raw"] is None
    assert records[-1]["llm_io"][0]["context"]["request_error"]["status_code"] == 429
    if expire_during == "backoff":
        assert waits
    else:
        assert waits == []
