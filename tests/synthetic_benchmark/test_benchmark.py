"""Tests of the synthetic benchmark (benchmark/): every problem is well formed
and falsifiable, and the harness and the report work end to end."""

import json

import numpy as np
import pytest

from benchmark.problem import (LANDSCAPES, Parameter, PiecewiseConstant, PiecewiseLinear, SignalInput,
                               parametrization_from_dict)
from benchmark.problems import PROBLEMS, select
from benchmark import testsuitegenerator, report, run
from benchmark.stgem_sut import robustness, signal, stgem_function
from benchmark.testsuitegenerators.explore_exploit import explore_exploit
from stgem.monitor.stl import as_robustness_monitor
from stgem.sut import as_SystemUnderTest

IDS = list(PROBLEMS)


def test_problem_count():
    assert len(PROBLEMS) == 74
    assert {p.landscape for p in PROBLEMS.values()} == set(LANDSCAPES)
    # The analogues of the ARCH-COMP falsification benchmarks.
    assert len([p for p in PROBLEMS.values() if "archcomplike" in p.tags]) == 28


@pytest.mark.parametrize("pid", IDS)
def test_counterexample_falsifies(pid):
    # The counterexample proves that the problem is falsifiable. Its robustness
    # must be strictly negative, so it falsifies the requirement whatever the
    # convention for robustness exactly 0.
    problem = PROBLEMS[pid]
    assert robustness(problem, problem.counterexample) < 0


@pytest.mark.parametrize("pid", IDS)
def test_random_inputs_are_valid(pid):
    # Random inputs, including the corners of the input space, give outputs
    # within the declared ranges (stgem raises otherwise) and a scaled
    # robustness in [0, 1].
    problem = PROBLEMS[pid]
    sut = as_SystemUnderTest(stgem_function(problem))
    input_fv = sut.new_ifv()
    monitor = as_robustness_monitor(problem.requirement, input_fv=input_fv, scale=True)
    rng = np.random.default_rng(0)
    d = input_fv.dimension
    samples = [rng.uniform(-1, 1, d) for _ in range(5)] + [np.ones(d), -np.ones(d)]
    for x in samples:
        input_fv.set_packed(x)
        output_fv, _ = sut.execute_test_fv(input_fv)
        r = monitor(input_fv | output_fv)
        assert 0 <= r <= 1


DYNAMIC = [pid for pid in IDS if PROBLEMS[pid].system.dynamic]


@pytest.mark.parametrize("pid", IDS)
def test_description(pid):
    # The tool-independent description agrees with the stgem input features
    # built from it, and it can be exported as JSON.
    problem = PROBLEMS[pid]
    ifv = as_SystemUnderTest(stgem_function(problem)).new_ifv()
    assert list(ifv.names) == [i.name for i in problem.inputs]
    assert ifv.dimension == problem.input_dimension
    d = json.loads(json.dumps(problem.to_dict()))
    assert [i["name"] for i in d["system"]["inputs"]] == [i.name for i in problem.inputs]
    assert set(d["system"].get("parametrization", {})) == {i.name for i in problem.system.signal_inputs}
    assert set(problem.counterexample) == {i.name for i in problem.inputs}


@pytest.mark.parametrize("pid", DYNAMIC)
def test_execute_matches_stgem(pid):
    # The parametrizations sample signals exactly as stgem does, so a tool
    # that runs System.execute sees the same outputs as stgem.
    problem = PROBLEMS[pid]
    system = problem.system
    features = stgem_function(problem).__annotations__
    for i in system.signal_inputs:
        t, v = signal(features[i.name], problem.counterexample[i.name])
        assert np.array_equal(t, system.times())
        assert np.array_equal(v, system.parametrization[i.name].sample(problem.counterexample[i.name], t))
    outputs = system.execute(problem.counterexample)
    stgem_outputs = stgem_function(problem)(*[problem.counterexample[i.name] for i in problem.inputs])
    for o, (_, values) in zip(system.outputs, stgem_outputs):
        assert np.array_equal(outputs[o.name], values)


def test_other_parametrization():
    # Instance-1 style: the same problem with a finer, piecewise linear
    # throttle and the default brake.
    problem = PROBLEMS["car_speed"]
    p = {"throttle": {"type": "piecewise_linear", "pieces": 30}}
    assert problem.system.input_dimension(p) == 31 + 6
    sut = as_SystemUnderTest(stgem_function(problem, p))
    ifv = sut.new_ifv()
    assert ifv.dimension == 37
    for x in (np.ones(37), -np.ones(37), np.random.default_rng(1).uniform(-1, 1, 37)):
        ifv.set_packed(x)
        sut.execute_test_fv(ifv)
    assert robustness(problem, {"throttle": [100] * 31, "brake": [0] * 6}, parametrization=p) < 0
    # The default parametrization is unchanged.
    assert problem.input_dimension == 12


def test_parametrizations():
    times = np.arange(0, 10.01, 0.5)
    pc = PiecewiseConstant.uniform(5, 10)
    assert pc.control_points == 5 and pc.duration == 10
    # A time on a boundary belongs to the later piece; the last sample has the last value.
    assert list(pc.sample([0, 1, 2, 3, 4], times)[[0, 3, 4, 19, 20]]) == [0, 0, 1, 4, 4]
    pl = PiecewiseLinear.uniform(2, 10)
    assert pl.control_points == 3
    assert np.allclose(pl.sample([0, 10, 0], [0, 2.5, 5, 10]), [0, 5, 10, 0])
    assert parametrization_from_dict(pl.to_dict()) == pl
    assert parametrization_from_dict({"type": "piecewise_constant", "pieces": 5}, horizon=10) == pc
    with pytest.raises(ValueError):
        parametrization_from_dict({"type": "spline", "pieces": 5}, horizon=10)
    with pytest.raises(ValueError):
        pc.sample([0, 1], times)


def test_bad_parametrization():
    system = PROBLEMS["car_speed"].system
    with pytest.raises(ValueError):  # does not last the horizon
        system.resolve_parametrization({"throttle": PiecewiseConstant.uniform(6, 20)})
    with pytest.raises(ValueError):  # no such signal input
        system.resolve_parametrization({"speed": PiecewiseConstant.uniform(6, 30)})
    assert isinstance(PROBLEMS["sphere_d5"].inputs[0], Parameter)
    assert isinstance(system.inputs[0], SignalInput)


def instance1_factory(problem, budget):
    """A factory that chooses its own parametrization (used by test_harness_parametrization)."""
    return {"exploit_generator": "Random",
            "parametrization": {"throttle": {"type": "piecewise_constant", "pieces": 30}}}


def test_harness_parametrization(monkeypatch):
    monkeypatch.delenv("CICD", raising=False)
    record = run.run_one("car_speed", f"{__name__}:instance1_factory", {}, 10, 1)
    assert record["error"] is None, record.get("traceback")
    assert record["input_dimension"] == 36
    assert record["parametrization"] == {"throttle": {"type": "piecewise_constant", "durations": [1.0] * 30}}
    assert "parametrization" not in run.run_one("car_speed", "Random", {}, 10, 1)


def test_select():
    assert [p.id for p in select(["sphere_d2"])] == ["sphere_d2"]
    assert all(p.landscape == "plateau" for p in select(landscapes=["plateau"]))
    arch = select(tags=["archcomplike"])
    assert arch and all("archcomplike" in p.tags for p in arch)
    assert [p.id for p in select(["car_*"], tags=["archcomplike"])] == [p.id for p in arch if p.id.startswith("car_")]
    with pytest.raises(ValueError):
        select(["no_such_problem"])


def test_harness_and_report(tmp_path, capsys, monkeypatch):
    # CI sets CICD (faster stgem parameters), which the harness refuses.
    monkeypatch.delenv("CICD", raising=False)
    out = tmp_path / "random.jsonl"
    argv = ["--testsuitegenerator", "Random", "--budget", "20", "--seeds", "2", "--workers", "2",
            "--problems", "sphere_d2", "tank_low", "--out", str(out)]
    run.main(argv)
    records = run.load_records(out)
    assert len(records) == 4
    for r in records:
        assert r["error"] is None
        # Result files are published: no host name, only a machine description.
        assert "host" not in r and r["cpu_count"] and r["os"]
        assert r["factory"] == "benchmark.testsuitegenerators.random_search:random_search" and r["factory_sha256"]
        assert r["executed_tests"] <= 20
        assert r["falsified"] == (r["min_robustness"] <= 0)
        if r["falsified"]:
            assert r["tests_to_falsify"] == r["executed_tests"]

    # The same seed gives the same run.
    again = run.run_one("sphere_d2", "Random", {}, 20, 1)
    first = next(r for r in records if r["problem"] == "sphere_d2" and r["seed"] == 1)
    assert again["min_robustness"] == first["min_robustness"]

    # Runs already in the file are skipped.
    run.main(argv)
    assert len(run.load_records(out)) == 4

    capsys.readouterr()
    report.main([str(out)])
    assert "falsification rate" in capsys.readouterr().out
    report.main(["--compare", str(out), str(out)])
    assert "0 problem(s) worse" in capsys.readouterr().out
    # Identical results are no regression, so the gate passes.
    report.main(["--compare", str(out), str(out), "--fail-on-regression"])


def test_strip_paths():
    import os
    import sys
    from pathlib import Path
    text = (f'File "{run.REPO / "stgem" / "task.py"}"\n'
            f'File "{Path(sys.prefix) / "lib" / "x.py"}"\n'
            f'{Path.home() / "data" / "y"}')
    stripped = run.strip_paths(text)
    assert str(run.REPO) not in stripped and str(Path.home()) + os.sep not in stripped
    assert f'"{os.path.join("stgem", "task.py")}"' in stripped


def _records(problem, falsified, budget=100):
    """Synthetic result records: one per entry of falsified (True/False)."""
    return [{"problem": problem, "testsuitegenerator": "X", "options": {}, "budget": budget, "label": None,
             "seed": i, "falsified": f, "tests_to_falsify": 10 if f else None, "error": None}
            for i, f in enumerate(falsified)]


def test_permutation_test():
    # Identical samples: statistic 0 and no evidence of a drop.
    same = [[1, 0, 1, 0]] * 5
    stat, p = report.permutation_test(same, same, permutations=2000)
    assert stat == 0 and p > 0.5
    # A drop on every problem is detected; a rise is not.
    base, cand = [[1] * 10] * 5, [[0] * 10] * 5
    assert report.permutation_test(base, cand, permutations=2000)[1] < 0.001
    assert report.permutation_test(cand, base, permutations=2000)[1] == 1.0


def test_holm():
    assert np.allclose(report.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_compare_gate(capsys):
    pids = ["sphere_d2", "sphere_d5", "tank_low", "car_speed", "bucket"]
    base = [r for pid in pids for r in _records(pid, [True] * 8 + [False] * 2)]
    # A drop from 0.8 to 0.5 on every problem: too small to be significant on
    # any single problem with 10 runs after correction, but the overall
    # test catches it.
    cand = [r for pid in pids for r in _records(pid, [True] * 5 + [False] * 5)]
    result = report.compare(base, cand)
    assert result["regressed"] and result["p_rate"] < 0.05 and not result["worse_corrected"]
    # The same results are not a regression.
    assert not report.compare(base, base)["regressed"]
    capsys.readouterr()


def test_ogan_options_match_default():
    # The OGAN factory with options builds the same test suite generator as falsify's
    # default, so a tuning experiment differs from the baseline only in what
    # the options change.
    default = run.run_one("sines_d3", "OGAN", {}, 40, 3)
    rebuilt = run.run_one("sines_d3", "OGAN", {"model_parameters": {}}, 40, 3)
    generic = run.run_one("sines_d3", "ExploreExploit", {}, 40, 3)
    assert default["error"] is None and rebuilt["error"] is None and generic["error"] is None
    assert json.dumps(default["min_robustness"]) == json.dumps(rebuilt["min_robustness"])
    assert json.dumps(default["min_robustness"]) == json.dumps(generic["min_robustness"])


@pytest.mark.parametrize("name", sorted(testsuitegenerator.testsuitegenerators()))
@pytest.mark.parametrize("pid", ["sines_d3", "tank_low"])
def test_factories_build(name, pid):
    # Every preset builds its generator or suite generator, for a static and a
    # signal problem (dense and convolutional networks).
    kwargs = testsuitegenerator.get_factory(name)(PROBLEMS[pid], 50)
    assert set(kwargs) in ({"exploit_generator"}, {"test_suite_generator"})


@pytest.mark.parametrize("options", [
    {"generator": "WOGAN", "suite": "probabilistic", "exploration": 0.3},
    {"generator": "BO"},
    {"generator": "WOGAN", "generator_parameters": {}},
    {"generator": "OGAN", "model_parameters": {"train_settings": {"discriminator_epochs": 5}}},
])
def test_explore_exploit_options(options):
    kwargs = explore_exploit(PROBLEMS["tank_low"], 50, **options)
    assert set(kwargs) == {"test_suite_generator"}


@pytest.mark.parametrize("options", [{"generator": "GAN"}, {"suite": "other"}, {"unknown": 1},
                                     {"generator": "Random", "generator_parameters": {"x": 1}}])
def test_explore_exploit_rejects_bad_options(options):
    with pytest.raises(ValueError):
        explore_exploit(PROBLEMS["tank_low"], 50, **options)


def test_alpha_warning(monkeypatch):
    assert testsuitegenerator.alpha_warning("OGAN", {}) is None
    monkeypatch.setattr(testsuitegenerator, "_ALPHA", {"OGAN"})
    assert "alpha" in testsuitegenerator.alpha_warning("OGAN", {})


def test_factory_source():
    source = testsuitegenerator.factory_source("OGAN")
    assert source["factory"] == "benchmark.testsuitegenerators.ogan:ogan" and len(source["factory_sha256"]) == 12
    assert testsuitegenerator.factory_source("benchmark.testsuitegenerators.ogan:ogan") == source


def test_unknown_testsuitegenerator():
    with pytest.raises(ValueError, match="Known:"):
        testsuitegenerator.get_factory("NoSuchTestSuiteGenerator")


def test_registered_options_are_checked():
    # The registry rejects unknown options before the factory runs.
    with pytest.raises(ValueError):
        testsuitegenerator.get_factory("BO")(PROBLEMS["sines_d3"], 50, exploration=0.1)
