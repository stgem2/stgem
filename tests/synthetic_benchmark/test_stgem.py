"""Tests of the stgem harness for the Falsipy benchmark (benchmark/stgem/):
every problem is falsifiable and gives valid outputs as a stgem SUT, and the
harness and the report work end to end. Falsipy has its own tests; it is
installed with pip install -e ".[benchmark]"."""

import json

import numpy as np
import pytest

pytest.importorskip("falsipy", reason='the Falsipy benchmark is not installed (pip install -e ".[benchmark]")')

from falsipy import report
from falsipy.problems import PROBLEM_SHA256, PROBLEMS
from benchmark.stgem import calibrate, run, testsuitegenerator
from benchmark.stgem.sut import robustness, signal, stgem_function
from benchmark.stgem.testsuitegenerators.explore_exploit import explore_exploit
from stgem.monitor.stl import as_robustness_monitor
from stgem.sut import as_SystemUnderTest

IDS = list(PROBLEMS)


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
def test_stgem_features(pid):
    # The stgem input features built from the description agree with it.
    problem = PROBLEMS[pid]
    ifv = as_SystemUnderTest(stgem_function(problem)).new_ifv()
    assert list(ifv.names) == [i.name for i in problem.inputs]
    assert ifv.dimension == problem.input_dimension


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
        assert r["factory"] == "benchmark.stgem.testsuitegenerators.random_search:random_search" and r["factory_sha256"]
        # Which Falsipy: its version, and its commit from git or from pip's record of a git install.
        assert r["falsipy_version"] and len(r["falsipy_commit"].removesuffix("+dirty")) == 40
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
    assert {r["problem_sha256"] for r in records if r["problem"] == "tank_low"} == {PROBLEM_SHA256["tank_low"]}

    # A change to a problem file reruns only the problems of that file: make
    # the tank_low runs look as if made with an older tank.py. The old runs
    # stay in the file, and the report uses only the new ones.
    for r in records:
        if r["problem"] == "tank_low":
            r["problem_sha256"] = "000000000000"
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    run.main(argv)
    records = run.load_records(out)
    assert len(records) == 6
    assert [(r["problem"], r["problem_sha256"]) for r in records[4:]] == [("tank_low", PROBLEM_SHA256["tank_low"])] * 2
    assert len(report.current_runs(records)) == 4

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
    assert source["factory"] == "benchmark.stgem.testsuitegenerators.ogan:ogan" and len(source["factory_sha256"]) == 12
    assert testsuitegenerator.factory_source("benchmark.stgem.testsuitegenerators.ogan:ogan") == source


def test_unknown_testsuitegenerator():
    with pytest.raises(ValueError, match="Known:"):
        testsuitegenerator.get_factory("NoSuchTestSuiteGenerator")


def test_registered_options_are_checked():
    # The registry rejects unknown options before the factory runs.
    with pytest.raises(ValueError):
        testsuitegenerator.get_factory("BO")(PROBLEMS["sines_d3"], 50, exploration=0.1)


def test_calibration_not_into_installed_package(tmp_path):
    with pytest.raises(SystemExit):
        calibrate.main(["--problems", "sphere_d2", "--out", str(tmp_path / "site-packages" / "calibration.json")])
