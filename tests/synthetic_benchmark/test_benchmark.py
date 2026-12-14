"""Tests of the synthetic benchmark (benchmark/): every problem is well formed
and falsifiable, and the harness and the report work end to end."""

import json

import numpy as np
import pytest

from benchmark.problem import LANDSCAPES
from benchmark.problems import PROBLEMS, select
from benchmark import testsuitegenerator, report, run
from benchmark.testsuitegenerators.explore_exploit import explore_exploit
from stgem.monitor.stl import as_robustness_monitor
from stgem.sut import as_SystemUnderTest

IDS = list(PROBLEMS)


def test_fifty_problems():
    assert len(PROBLEMS) == 50
    assert {p.landscape for p in PROBLEMS.values()} == set(LANDSCAPES)


@pytest.mark.parametrize("pid", IDS)
def test_counterexample_falsifies(pid):
    # The counterexample proves that the problem is falsifiable. Its robustness
    # must be strictly negative, so it falsifies the requirement whatever the
    # convention for robustness exactly 0.
    problem = PROBLEMS[pid]
    assert problem.robustness(problem.counterexample) < 0


@pytest.mark.parametrize("pid", IDS)
def test_random_inputs_are_valid(pid):
    # Random inputs, including the corners of the input space, give outputs
    # within the declared ranges (stgem raises otherwise) and a scaled
    # robustness in [0, 1].
    problem = PROBLEMS[pid]
    sut = as_SystemUnderTest(problem.sut)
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


def test_select():
    assert [p.id for p in select(["sphere_d2"])] == ["sphere_d2"]
    assert all(p.landscape == "plateau" for p in select(landscapes=["plateau"]))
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
