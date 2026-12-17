"""run_n_replicas: every replica gets its own seed, also with several workers."""
import sys

from joblib.externals import cloudpickle

from stgem.features import Real
from stgem.limit import ExecutionCount
from stgem.monitor.stl import as_robustness_monitor
from stgem.sut import as_SystemUnderTest
from stgem.testgenerator.random import RandomGenerator
from stgem.testsuitegenerator import ExploreExploitOneGoal, run_n_replicas

# Worker processes cannot import this test module by name, so send its
# classes and functions to them by value.
cloudpickle.register_pickle_by_value(sys.modules[__name__])


def f(x: Real(min_value=0, max_value=1)) -> Real("y", min_value=0, max_value=1):  # noqa: F821
    return x


class TinyRandomSearch(ExploreExploitOneGoal):
    def __init__(self):
        super().__init__(explore_generator=RandomGenerator(), exploit_generator=None, resources_for_exploration=1.0)
        sut = as_SystemUnderTest(f)
        self.setup(sut=sut, goal=as_robustness_monitor("y > -1", input_fv=sut.new_ifv()), limit=ExecutionCount(3))


def first_inputs(results):
    """The first test input of each replica, by replica index."""
    return results.groupby("Replica").first()["x"].to_dict()


def test_parallel_replicas_get_distinct_seeds_and_match_sequential_runs():
    parallel, done = run_n_replicas(TinyRandomSearch, 4, n_workers=2)
    sequential, _ = run_n_replicas(TinyRandomSearch, 4, n_workers=1)

    seeds = parallel.groupby("Replica")["Seed"].first().to_dict()
    assert seeds == {0: 1, 1: 2, 2: 3, 3: 4}
    # Different seeds give different random tests...
    assert len(set(first_inputs(parallel).values())) == 4
    # ...and the same seed gives the same tests, in any number of workers.
    assert first_inputs(parallel) == first_inputs(sequential)
    assert sorted(done) == [0, 1, 2, 3]


def test_custom_seed_generator_is_called_once_per_replica_in_order():
    seeds = iter([10, 20, 30])
    results, _ = run_n_replicas(TinyRandomSearch, 3, seed_generator=lambda: next(seeds), n_workers=2)
    assert results.groupby("Replica")["Seed"].first().to_dict() == {0: 10, 1: 20, 2: 30}


def test_completed_replicas_are_skipped():
    done = [1]
    results, returned = run_n_replicas(TinyRandomSearch, 3, done=done)

    assert sorted(results["Replica"].unique()) == [0, 2]
    # Skipping does not shift the seeds of the other replicas.
    assert results.groupby("Replica")["Seed"].first().to_dict() == {0: 1, 2: 3}
    assert returned is done and sorted(done) == [0, 1, 2]
