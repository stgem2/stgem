from stgem import logging
from stgem.features import Real
from stgem.limit import ExecutionCount
from stgem.monitor.stl import as_robustness_monitor
from stgem.sut import as_SystemUnderTest
from stgem.testgenerator.random import RandomGenerator
from stgem.testsuitegenerator import ExploreExploitOneGoal, run


def f(x: Real(min_value=0, max_value=1)) -> Real("y", min_value=0, max_value=1):  # noqa: F821
    return x


def _tsg(sut, formula, n):
    sut = as_SystemUnderTest(sut)
    tsg = ExploreExploitOneGoal(explore_generator=RandomGenerator(), exploit_generator=None,
                                resources_for_exploration=1.0)
    tsg.setup(sut=sut, goal=as_robustness_monitor(formula, input_fv=sut.new_ifv()),
              limit=ExecutionCount(n), seed=1)
    return tsg


def test_run_quiet(capsys):
    data = run(_tsg(f, "y > -1", 5), seed=1, quiet=True)
    assert len(data) == 5
    assert capsys.readouterr().out == ""


def test_run_above_info_level():
    previous = logging.level
    logging.basicConfig(logging.WARNING)
    try:
        data = run(_tsg(f, "y > -1", 5), seed=1)
    finally:
        logging.basicConfig(previous)
    assert len(data) == 5


def test_null_bar_interface():
    with logging.NullBar() as bar:
        bar(0.5)
        bar.text("progress")
