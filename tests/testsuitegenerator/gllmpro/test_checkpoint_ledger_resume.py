"""Whole-object checkpoints must never rewind GLLMPro's committed ledger."""

from contextlib import contextmanager
import json

import pytest

from stgem import logging
from stgem.features import Real
import stgem.limit as limit_module
from stgem.limit import ExecutionCount, WallTime
from stgem.task import falsify
from stgem.testgenerator.gllmpro.clients.client_mock import LLMClientMock
import stgem.testgenerator.gllmpro.core.generator as generator_module
import stgem.testsuitegenerator as runner
from stgem.testsuitegenerator import CheckpointMismatchError
from stgem.testsuitegenerator.gllmpro import LLMTestSuiteGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters


OLD_KEY = "sk-old-fake-checkpoint-key"
NEW_KEY = "sk-new-fake-checkpoint-key"


@pytest.fixture(autouse=True)
def offline_without_waits(monkeypatch):
    monkeypatch.setattr(logging, "level", logging.WARNING)

    def unexpected_sleep(delay):
        raise AssertionError("Checkpoint recovery must not require retry backoff")

    monkeypatch.setattr(generator_module.time, "sleep", unexpected_sleep)


def parameters(tmp_path, *, run_uuid="checkpoint-run", key=OLD_KEY, timeout=17):
    result = get_LLM_parameters()
    result.update(seed=7, execution_budget=30)
    if run_uuid is not None:
        result["run_uuid"] = run_uuid
    result["client_parameters"].update({
        "model_type": "mock", "log_base_dir": str(tmp_path), "api_key": key,
        "request_retry_delays": [], "request_timeout": timeout,
        "default_headers": {"Authorization": f"Bearer {key}", "User-Agent": "stored-agent"},
    })
    return result


def system(executions, on_execute=None):
    def sut(x: Real(min_value=0, max_value=1)) -> Real("y", min_value=0, max_value=1):
        executions.append(float(x))
        if on_execute is not None:
            on_execute()
        return x

    return sut


def call(tsg, sut, checkpoint, *, count=5, limit=None, **options):
    return falsify(sut=sut, formula="y > -1", limit=limit if limit is not None else ExecutionCount(count),
                   test_suite_generator=tsg, checkpoint_name=str(checkpoint),
                   scale=options.pop("scale", False), **options)


@contextmanager
def interrupt_checkpoint(monkeypatch, *, before_save=None, after_save=None):
    original = runner._CheckpointRecorder.record
    saves = []

    def record(recorder, data):
        saves.append(len(data))
        if len(saves) == before_save:
            raise KeyboardInterrupt("Checkpoint write interrupted after the ledger commit")
        original(recorder, data)
        if len(saves) == after_save:
            raise KeyboardInterrupt("Stopped after a complete checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(runner._CheckpointRecorder, "record", record)
        yield saves


def iterations(tsg):
    return [record for line in tsg.llm_loop.ledger.path.read_text().splitlines()
            if (record := json.loads(line)).get("type") == "iteration"]


def quantity(tsg, name):
    return max(part.quantities[name] for part in tsg._limit_parts() if name in part.quantities)


def assert_complete(tsg, results, executions, count):
    assert len(executions) == len(set(executions)) == len(results) == count
    assert results["robustness"].tolist() == pytest.approx([value + 1 for value in executions])
    assert results["idx"].tolist() == results.index.tolist() == list(range(1, count + 1))
    assert quantity(tsg, "executed_tests") == quantity(tsg, "generated_tests") == count
    assert quantity(tsg, "critical_test_count") == 0
    records = iterations(tsg)
    ids = [record["iteration"] for record in records]
    assert ids == sorted(set(ids))
    assert sum(len(record["executed"]) for record in records) == count
    assert len(tsg.llm_loop.history) == count


def test_newer_committed_ledger_wins_over_an_older_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "run.ckpt"
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    with pytest.raises(KeyboardInterrupt), interrupt_checkpoint(monkeypatch, before_save=2):
        call(first, sut, checkpoint)
    assert len(executions) == 3
    assert [record["iteration"] for record in iterations(first)] == [1, 2]

    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path, key=NEW_KEY))
    _, results, returned = call(resumed, sut, checkpoint)

    assert returned is resumed
    assert_complete(resumed, results, executions, 5)
    assert [record["iteration"] for record in iterations(resumed)] == [1, 2, 3]
    assert resumed.llm_loop.ledger.path == first.llm_loop.ledger.path
    assert not checkpoint.exists()


@pytest.mark.parametrize("fresh_uuid", [False, True], ids=["same-run", "automatic-new-run"])
def test_aligned_checkpoint_uses_current_credentials_and_stored_request_settings(
    tmp_path, monkeypatch, fresh_uuid,
):
    checkpoint = tmp_path / "run.ckpt"
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    with pytest.raises(KeyboardInterrupt), interrupt_checkpoint(monkeypatch, after_save=1):
        call(first, sut, checkpoint)
    assert len(executions) == 1

    observed = []
    send = LLMClientMock.send_request

    def record_request(client, prompt, context=None):
        observed.append((client.parameters["api_key"], client.parameters["default_headers"]["Authorization"],
                         client.parameters["request_timeout"]))
        return send(client, prompt, context=context)

    monkeypatch.setattr(LLMClientMock, "send_request", record_request)
    resumed = LLMTestSuiteGenerator(parameters=parameters(
        tmp_path, run_uuid=None if fresh_uuid else "checkpoint-run", key=NEW_KEY, timeout=99,
    ))
    _, results, _ = call(resumed, sut, checkpoint)

    assert_complete(resumed, results, executions, 5)
    assert observed and all(item == (NEW_KEY, f"Bearer {NEW_KEY}", 17) for item in observed)
    assert resumed.parameters["client_parameters"]["api_key"] == NEW_KEY
    assert resumed.llm_loop.generator.client.parameters["api_key"] == NEW_KEY
    assert resumed.llm_loop.ledger.path == first.llm_loop.ledger.path
    assert OLD_KEY not in resumed.llm_loop.ledger.path.read_text()
    assert NEW_KEY not in resumed.llm_loop.ledger.path.read_text()


@pytest.mark.parametrize("changed", [{"robustness_threshold": 0.5}, {"scale": True}])
def test_fresh_uuid_checkpoint_resume_validates_threshold_and_scale_before_execution(
    tmp_path, monkeypatch, changed,
):
    checkpoint = tmp_path / "run.ckpt"
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    with pytest.raises(KeyboardInterrupt), interrupt_checkpoint(monkeypatch, after_save=1):
        call(first, sut, checkpoint)
    original_ledger = first.llm_loop.ledger.path.read_bytes()
    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path, run_uuid=None, key=NEW_KEY))

    with pytest.raises(CheckpointMismatchError):
        call(resumed, sut, checkpoint, **changed)

    assert len(executions) == 1
    assert checkpoint.exists()
    assert first.llm_loop.ledger.path.read_bytes() == original_ledger


@pytest.mark.parametrize("fresh_uuid", [False, True], ids=["same-run", "automatic-new-run"])
def test_mixed_wall_time_limit_resumes_active_time_without_checkpoint_downtime(
    tmp_path, monkeypatch, fresh_uuid,
):
    now = [0.0]
    monkeypatch.setattr(limit_module.time, "perf_counter", lambda: now[0])

    def advance():
        now[0] += 1.0

    checkpoint = tmp_path / "run.ckpt"
    executions = []
    sut = system(executions, on_execute=advance)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    with pytest.raises(KeyboardInterrupt), interrupt_checkpoint(monkeypatch, after_save=1):
        call(first, sut, checkpoint, limit=ExecutionCount(5) & WallTime(10))
    assert now[0] == 1.0

    now[0] = 1000.0
    resumed = LLMTestSuiteGenerator(parameters=parameters(
        tmp_path, run_uuid=None if fresh_uuid else "checkpoint-run", key=NEW_KEY,
    ))
    _, results, _ = call(resumed, sut, checkpoint, limit=ExecutionCount(5) & WallTime(10))

    assert_complete(resumed, results, executions, 5)
    timed = next(limit for limit in resumed._limit_parts() if limit.limits.get("wall_time") == 10)
    assert timed.report["wall_time"](timed.quantities) == 5
    assert timed.quantities["execution_time"] == 5
    assert resumed.llm_loop.ledger.path == first.llm_loop.ledger.path


@pytest.mark.parametrize("second_stop", ["after-first-save", "before-second-save"])
def test_multiple_checkpoint_resumes_do_not_duplicate_the_restored_prefix(
    tmp_path, monkeypatch, second_stop,
):
    checkpoint = tmp_path / "run.ckpt"
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    with pytest.raises(KeyboardInterrupt), interrupt_checkpoint(monkeypatch, before_save=2):
        call(first, sut, checkpoint, count=9)
    assert len(executions) == 3

    middle = LLMTestSuiteGenerator(parameters=parameters(tmp_path, key=NEW_KEY))
    stop = {"after_save": 1} if second_stop == "after-first-save" else {"before_save": 2}
    with pytest.raises(KeyboardInterrupt), interrupt_checkpoint(monkeypatch, **stop) as saves:
        call(middle, sut, checkpoint, count=9)
    assert saves[0] == 4  # Checkpoint data has the new suffix; the ledger also holds the prior prefix.
    assert len(executions) == (7 if second_stop == "after-first-save" else 9)

    final = LLMTestSuiteGenerator(parameters=parameters(tmp_path, run_uuid=None, key=NEW_KEY))
    _, results, _ = call(final, sut, checkpoint, count=9)

    assert_complete(final, results, executions, 9)
    assert [record["iteration"] for record in iterations(final)] == [1, 2, 3, 4]
    assert not checkpoint.exists()


@pytest.mark.parametrize("selection", ["run_uuid", "ledger_path"])
def test_explicit_different_ledger_selection_is_not_replaced_by_a_checkpoint(
    tmp_path, monkeypatch, selection,
):
    checkpoint = tmp_path / "run.ckpt"
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    with pytest.raises(KeyboardInterrupt), interrupt_checkpoint(monkeypatch, after_save=1):
        call(first, sut, checkpoint)
    selected = parameters(tmp_path, run_uuid=None, key=NEW_KEY)
    selected[selection] = "different-run" if selection == "run_uuid" else str(tmp_path / "different.jsonl")
    resumed = LLMTestSuiteGenerator(parameters=selected)

    with pytest.raises(CheckpointMismatchError):
        call(resumed, sut, checkpoint)

    assert len(executions) == 1
    assert checkpoint.exists()


@pytest.mark.parametrize("damage", ["divergent-history", "checkpoint-ahead"])
def test_divergent_or_older_ledger_is_refused_before_execution(tmp_path, monkeypatch, damage):
    checkpoint = tmp_path / "run.ckpt"
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    with pytest.raises(KeyboardInterrupt), interrupt_checkpoint(monkeypatch, after_save=1):
        call(first, sut, checkpoint)
    path = first.llm_loop.ledger.path
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if damage == "divergent-history":
        record = next(record for record in records if record["type"] == "iteration")
        record["executed"][0]["input"]["x"][0] = 0.999
    else:
        records = [record for record in records if record["type"] == "header"]
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path, key=NEW_KEY))

    with pytest.raises(CheckpointMismatchError):
        call(resumed, sut, checkpoint)

    assert len(executions) == 1
    assert checkpoint.exists()


def test_checkpoint_cannot_replace_a_missing_original_ledger(tmp_path, monkeypatch):
    checkpoint = tmp_path / "run.ckpt"
    executions = []
    sut = system(executions)
    first = LLMTestSuiteGenerator(parameters=parameters(tmp_path))
    with pytest.raises(KeyboardInterrupt), interrupt_checkpoint(monkeypatch, after_save=1):
        call(first, sut, checkpoint)
    original_path = first.llm_loop.ledger.path
    original_path.unlink()
    resumed = LLMTestSuiteGenerator(parameters=parameters(tmp_path, run_uuid=None, key=NEW_KEY))

    with pytest.raises(CheckpointMismatchError, match="missing"):
        call(resumed, sut, checkpoint)

    assert len(executions) == 1
    assert not original_path.exists()
    assert checkpoint.exists()
