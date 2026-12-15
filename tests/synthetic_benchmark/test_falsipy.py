"""Tests of Falsipy, the synthetic benchmark (benchmark/falsipy/):
the problem descriptions and the report. Nothing here needs stgem."""

import json
import subprocess
import sys

import numpy as np
import pytest

from benchmark.falsipy import report
from benchmark.falsipy.problem import (LANDSCAPES, Parameter, PiecewiseConstant, PiecewiseLinear, SignalInput,
                                       parametrization_from_dict)
from benchmark.falsipy.problems import MODULES, PROBLEM_SHA256, PROBLEMS, file_sha256, select

IDS = list(PROBLEMS)


def test_no_stgem():
    # Falsipy imports without stgem: block it and import every module.
    code = ("import sys; sys.modules['stgem'] = None\n"
            "import benchmark.falsipy.problems, benchmark.falsipy.report, benchmark.falsipy.problems_table\n")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("pid", IDS)
def test_description(pid):
    # The description can be exported as JSON, and the counterexample gives a
    # value to every input.
    problem = PROBLEMS[pid]
    d = json.loads(json.dumps(problem.to_dict()))
    assert [i["name"] for i in d["system"]["inputs"]] == [i.name for i in problem.inputs]
    assert set(d["system"].get("parametrization", {})) == {i.name for i in problem.system.signal_inputs}
    assert set(problem.counterexample) == {i.name for i in problem.inputs}


@pytest.mark.parametrize("pid", IDS)
def test_execute_within_bounds(pid):
    # System.execute on the counterexample and on the corners of the input
    # space gives every output, within its declared range.
    problem = PROBLEMS[pid]
    system = problem.system
    def corner(side):
        values = {}
        for i in problem.inputs:
            bound = i.min if side == "min" else i.max
            example = problem.counterexample[i.name]
            values[i.name] = bound if np.ndim(example) == 0 else [bound] * len(example)
        return values

    low, high = corner("min"), corner("max")
    for values in (problem.counterexample, low, high):
        outputs = system.execute(values)
        assert set(outputs) == {o.name for o in system.outputs}
        for o in system.outputs:
            v = np.asarray(outputs[o.name], dtype=float)
            assert np.all((o.min <= v) & (v <= o.max)), (o.name, v.min(), v.max())


def test_problem_count():
    assert len(PROBLEMS) == 74
    assert {p.landscape for p in PROBLEMS.values()} == set(LANDSCAPES)
    # The analogues of the ARCH-COMP falsification benchmarks.
    assert len([p for p in PROBLEMS.values() if "archcomplike" in p.tags]) == 28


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


def test_select():
    assert [p.id for p in select(["sphere_d2"])] == ["sphere_d2"]
    assert all(p.landscape == "plateau" for p in select(landscapes=["plateau"]))
    arch = select(tags=["archcomplike"])
    assert arch and all("archcomplike" in p.tags for p in arch)
    assert [p.id for p in select(["car_*"], tags=["archcomplike"])] == [p.id for p in arch if p.id.startswith("car_")]
    with pytest.raises(ValueError):
        select(["no_such_problem"])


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


def test_problem_sha256(tmp_path):
    # One hash per problem file: problems of one file share it.
    assert set(PROBLEM_SHA256) == set(PROBLEMS)
    assert PROBLEM_SHA256["car_speed"] == PROBLEM_SHA256["car_kickdown_fine"]
    assert len(set(PROBLEM_SHA256.values())) == len(MODULES)
    assert all(len(h) == 12 and int(h, 16) >= 0 for h in PROBLEM_SHA256.values())
    # Line endings do not matter.
    (tmp_path / "unix.py").write_bytes(b"x = 1\ny = 2\n")
    (tmp_path / "windows.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    assert file_sha256(tmp_path / "unix.py") == file_sha256(tmp_path / "windows.py")


def test_calibration_is_current():
    # Every problem is calibrated for its current file: after changing a
    # problem file, run python -m benchmark.stgem.calibrate --stale.
    from benchmark.falsipy import CALIBRATION_FILE
    calibration = json.loads(CALIBRATION_FILE.read_text())
    stale = [pid for pid in PROBLEMS if calibration.get(pid, {}).get("problem_sha256") != PROBLEM_SHA256[pid]]
    assert not stale


def test_current_runs(capsys):
    current = PROBLEM_SHA256["sphere_d2"]
    records = (_records("sphere_d2", [True] * 2) + _records("sphere_d2", [False] * 3)
               + _records("sphere_d5", [True] * 2) + _records("no_such_problem", [True]))
    for r in records[:2]:
        r["problem_sha256"] = current
    for r in records[2:5]:
        r["problem_sha256"] = "000000000000"
    kept = report.current_runs(records)
    # The stale runs of sphere_d2 and the unknown problem are left out; the
    # runs of sphere_d5, with no hash, are kept.
    assert [(r["problem"], r["falsified"]) for r in kept] == [("sphere_d2", True)] * 2 + [("sphere_d5", True)] * 2
    err = capsys.readouterr().err
    assert "3 runs were made with another version" in err and "no_such_problem" in err
    # Runs without a hash are left out once the problem has current runs.
    legacy = _records("sphere_d2", [False])
    assert len(report.current_runs(records[:2] + legacy)) == 2
    assert len(report.current_runs(records, any_version=True)) == 7
