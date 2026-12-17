import numpy as np
import pytest

from stgem.features import FeatureVector, Real
from stgem.limit import ExecutionCount, WallTime
from stgem.monitor.stl import STLRobustness
from stgem.sut import as_SystemUnderTest
from stgem.testgenerator.random import RandomGenerator
from stgem.testsuitegenerator import run, ExploreExploitOneGoal


class Exploit(RandomGenerator):
    """A random generator under another name, to tell the phases apart."""


def f(x: Real("x", 0, 1)) -> Real("y", 0, 2):
    return x + 1


def generators_used(exploration, limit, exploit=True):
    monitor = STLRobustness("y > 0")
    tsg = ExploreExploitOneGoal(
        sut=as_SystemUnderTest(f),
        goal=lambda obj: monitor(obj, scale=True),
        limit=limit,
        explore_generator=RandomGenerator(),
        exploit_generator=Exploit() if exploit else None,
        resources_for_exploration=exploration,
    )
    results = run(tsg, seed=1, quiet=True)
    return list(results["generator"])


def explored(generators):
    return generators.count("Random")


@pytest.mark.parametrize("count", [0, 1, 3, 10])
def test_int_is_a_number_of_tests(count):
    g = generators_used(count, ExecutionCount(10))
    assert g == ["Random"] * count + ["Exploit"] * (10 - count)


def test_int_does_not_depend_on_budget():
    assert explored(generators_used(3, ExecutionCount(10))) == 3
    assert explored(generators_used(3, ExecutionCount(40))) == 3


def test_int_larger_than_budget_explores_everything():
    assert explored(generators_used(50, ExecutionCount(10))) == 10


def test_float_is_a_proportion():
    assert explored(generators_used(0.3, ExecutionCount(10))) == 3
    assert explored(generators_used(0.3, ExecutionCount(40))) == 12
    assert explored(generators_used(0.0, ExecutionCount(10))) == 0


def test_one_and_one_point_zero_differ():
    assert explored(generators_used(1, ExecutionCount(10))) == 1
    assert explored(generators_used(1.0, ExecutionCount(10))) == 10


def test_numpy_numbers():
    assert explored(generators_used(np.int64(2), ExecutionCount(10))) == 2
    assert explored(generators_used(np.float64(0.5), ExecutionCount(10))) == 5


def test_test_count_with_a_wall_time_limit():
    g = generators_used(2, WallTime(0.5) & ExecutionCount(8))
    assert g[:2] == ["Random"] * 2 and set(g[2:]) <= {"Exploit"}


def test_without_exploit_generator_always_explore():
    assert explored(generators_used(1, ExecutionCount(5), exploit=False)) == 5


@pytest.mark.parametrize("value, error", [
    (1.5, ValueError), (2.0, ValueError), (-0.1, ValueError), (-1, ValueError),
    (True, TypeError), ("0.2", TypeError), (None, TypeError)])
def test_invalid_budgets(value, error):
    with pytest.raises(error):
        ExploreExploitOneGoal(explore_generator=RandomGenerator(), exploit_generator=Exploit(),
                              resources_for_exploration=value)


def test_float_with_integer_value_suggests_an_int():
    with pytest.raises(ValueError, match="give the int 5"):
        ExploreExploitOneGoal(explore_generator=RandomGenerator(), exploit_generator=Exploit(),
                              resources_for_exploration=5.0)
