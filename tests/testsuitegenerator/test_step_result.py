"""The shared runner accepts batches and explicit termination without false limits."""

import pytest

import stgem.testsuitegenerator as tsg_module
from stgem.features import FeatureVector, Real
from stgem.limit import CriticalTestCount, TestCount as GeneratedTestCount
from stgem.testsuitegenerator import StepResult, TestSuiteGenerator, run


class ClosingSUT:
    def __init__(self):
        self.close_calls = 0

    def new_ifv(self):
        return FeatureVector(features=[Real("x", min_value=0, max_value=1)])

    def new_ofv(self):
        return FeatureVector(features=[Real("y", min_value=0, max_value=1)])

    def close(self):
        self.close_calls += 1


class ScriptedGenerator(TestSuiteGenerator):
    def __init__(self, results, *, sut, limit):
        self.results = list(results)
        self.step_calls = 0
        self.finalized_steps = []
        self.finalized_data = None
        super().__init__(sut=sut, limit=limit)

    def step(self):
        result = self.results[self.step_calls]
        self.step_calls += 1
        return result

    def finalize_step(self, data, step_result):
        self.finalized_steps.append({
            "row_count": len(data),
            "data": dict(step_result),
        })

    def finalize_run(self, data):
        self.finalized_data = data.copy()


class InterruptOnceGenerator(ScriptedGenerator):
    interrupt = False

    def step(self):
        if self.step_calls == 1 and type(self).interrupt:
            type(self).interrupt = False
            raise RuntimeError("interrupted between batches")
        return super().step()


@pytest.mark.parametrize("result_type", [dict, StepResult])
def test_default_steps_count_one_and_control_names_remain_data(result_type):
    sut = ClosingSUT()
    limit = GeneratedTestCount(2)
    results = [result_type({"generated_tests": 99, "terminal": True, "record": False})
               for _ in range(2)]
    tsg = ScriptedGenerator(results, sut=sut, limit=limit)

    data = run(tsg, quiet=True)

    assert tsg.step_calls == 2
    assert limit.quantities["generated_tests"] == 2
    assert list(data["generated_tests"]) == [99, 99]
    assert list(data["terminal"]) == [True, True]
    assert list(data["record"]) == [False, False]
    assert sut.close_calls == 1


def test_batch_count_is_added_once_per_generated_test():
    limit = GeneratedTestCount(5)
    tsg = ScriptedGenerator([
        StepResult({"sample": 1}, generated_tests=3),
        StepResult({"sample": 2}, generated_tests=2),
    ], sut=ClosingSUT(), limit=limit)

    data = run(tsg, quiet=True)

    assert tsg.step_calls == 2
    assert limit.quantities["generated_tests"] == 5
    assert limit.quantities["executed_tests"] == 0
    assert list(data["sample"]) == [1, 2]


def test_step_result_attributes_override_neither_data_nor_each_other():
    limit = GeneratedTestCount(10)
    result = StepResult({"generated_tests": 99, "terminal": False, "record": False},
                        generated_tests=2, terminal=True, record=True)
    tsg = ScriptedGenerator([result], sut=ClosingSUT(), limit=limit)

    data = run(tsg, quiet=True)

    assert tsg.step_calls == 1
    assert limit.quantities["generated_tests"] == 2
    assert data.iloc[0]["generated_tests"] == 99
    assert not data.iloc[0]["terminal"]
    assert not data.iloc[0]["record"]
    assert result.generated_tests == 2
    assert result.terminal is True
    assert result.record is True


def test_terminal_step_keeps_final_data_and_real_limit_progress(monkeypatch):
    class ProgressBar(tsg_module.logging.NullBar):
        def __init__(self):
            self.values = []

        def __call__(self, value):
            self.values.append(value)

    bar = ProgressBar()
    monkeypatch.setattr(tsg_module.logging, "info_bar", lambda **kwargs: bar)
    sut = ClosingSUT()
    resources = GeneratedTestCount(20)
    critical = CriticalTestCount(3)
    limit = resources & critical
    tsg = ScriptedGenerator([
        StepResult({"sample": 1}, generated_tests=2),
        StepResult({"sample": 2}, generated_tests=3, terminal=True),
    ], sut=sut, limit=limit)

    data = run(tsg)

    assert tsg.step_calls == 2
    assert list(data["sample"]) == [1, 2]
    assert [step["row_count"] for step in tsg.finalized_steps] == [1, 2]
    assert tsg.finalized_data.to_dict() == data.to_dict()
    assert resources.quantities["generated_tests"] == 5
    assert resources.quantities["executed_tests"] == 0
    assert critical.quantities["critical_test_count"] == 0
    assert not limit.finished()
    assert bar.values[-1] == pytest.approx(0.25)
    assert max(bar.values) < 1
    assert sut.close_calls == 1
    assert tsg.sut is None
    assert tsg.goal is None
    assert tsg.search_space is None


@pytest.mark.parametrize("has_completed_step", [False, True])
def test_zero_result_termination_adds_no_phantom_row(has_completed_step):
    sut = ClosingSUT()
    limit = GeneratedTestCount(10)
    results = [{"sample": 1}] if has_completed_step else []
    results.append(StepResult({}, generated_tests=0, terminal=True, record=False))
    tsg = ScriptedGenerator(results, sut=sut, limit=limit)

    data = run(tsg, quiet=True)

    expected_rows = int(has_completed_step)
    assert len(data) == expected_rows
    assert limit.quantities["generated_tests"] == expected_rows
    assert not limit.finished()
    assert tsg.step_calls == expected_rows + 1
    assert len(tsg.finalized_steps) == expected_rows + 1
    assert tsg.finalized_steps[-1] == {"row_count": expected_rows, "data": {}}
    assert tsg.finalized_data.to_dict() == data.to_dict()
    if not has_completed_step:
        assert list(data.columns) == []
    assert sut.close_calls == 1


def test_checkpoint_resumes_batches_and_records_terminal_step(tmp_path, monkeypatch):
    checkpoint = tmp_path / "batches.ckpt"
    results = [StepResult({"sample": 1}, generated_tests=2),
               StepResult({"sample": 2}, generated_tests=3, terminal=True)]
    records = []
    original_record = tsg_module._CheckpointRecorder.record

    def record(recorder, data):
        generator = recorder._tsg
        # Current results and finalization must be committed before saving.
        assert generator.finalized_steps[-1]["row_count"] == len(data)
        records.append((len(data), generator.limit.quantities["generated_tests"]))
        return original_record(recorder, data)

    monkeypatch.setattr(tsg_module._CheckpointRecorder, "record", record)
    monkeypatch.setattr(InterruptOnceGenerator, "interrupt", True)
    first_sut = ClosingSUT()
    first = InterruptOnceGenerator(results, sut=first_sut, limit=GeneratedTestCount(10))
    with pytest.raises(RuntimeError, match="interrupted between batches"):
        run(first, quiet=True, checkpoint_name=str(checkpoint))
    assert checkpoint.exists()
    assert first_sut.close_calls == 1

    resumed_sut = ClosingSUT()
    resumed = InterruptOnceGenerator(results, sut=resumed_sut, limit=GeneratedTestCount(10))
    data = run(resumed, quiet=True, checkpoint_name=str(checkpoint))

    assert resumed.step_calls == 2
    assert resumed.limit.quantities["generated_tests"] == 5
    assert list(data["sample"]) == [1, 2]
    assert resumed.finalized_data.to_dict() == data.to_dict()
    assert records == [(1, 2), (2, 5)]
    assert resumed_sut.close_calls == 1
    assert not checkpoint.exists()
