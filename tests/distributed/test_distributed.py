"""Distributed test execution. Tests marked distributed start a local Ray instance."""
import pickle
import sys
import threading
import time


import numpy as np
import pytest

from stgem import SearchSpace, RandomNumberGenerator
from stgem.features import FeatureVector, Real
from stgem.limit import ExecutionCount, WallTime
from stgem.monitor.stl import as_robustness_monitor
from stgem.task import as_Generator, falsify
from stgem.testsuitegenerator import ExploreExploitOneGoal
from stgem.sut import as_SystemUnderTest, PythonFunctionSystemUnderTest
from stgem.testsuitegenerator.ogan import OGAN_TestSuiteGenerator
from stgem.testsuitegenerator.wogan import WOGAN_TestSuiteGenerator
from stgem.testsuitegenerator.parameters import get_OGAN_parameters, get_WOGAN_parameters
from stgem.testgenerator.random import RandomGenerator, Halton, LHS, Uniform
from stgem.distributed import (DistributedOptions, _Worker, _prepare_samplers, _share_search_space,
                               _stride_samplers, _worker_seed)

try:
    import ray
    # Workers cannot import this test module: send its functions (the SUTs) by value.
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
except ImportError:
    ray = None

needs_ray = pytest.mark.skipif(ray is None, reason='needs the distributed extra (pip install "stgem[distributed]")')


@pytest.fixture(scope="module")
def local_ray():
    if ray is None:
        pytest.skip("Ray is not installed")
    cloudpickle = ray.cloudpickle
    # Likewise for the conftest module that defines the f1 fixture's function.
    for name, module in list(sys.modules.items()):
        if name.rsplit(".", 1)[-1] == "conftest":
            cloudpickle.register_pickle_by_value(module)
    ray.init(num_cpus=3, include_dashboard=False)
    yield
    ray.shutdown()


def _search_space():
    fv = FeatureVector(features=[Real("x1", 0, 1), Real("x2", 0, 1), Real("x3", 0, 1)])
    ss = SearchSpace(input_vector=fv, rng=RandomNumberGenerator(seed=1))
    for _ in range(20):
        x = ss.get_rng("numpy").uniform(-1, 1, 3)
        ss.record_normalized(x, float(np.abs(x).sum() / 3))
    return ss


def test_options_validation():
    with pytest.raises(ValueError):
        DistributedOptions(num_workers=0).validate()
    with pytest.raises(ValueError):
        DistributedOptions(num_workers=2, batch_size=3).validate()
    DistributedOptions(num_workers=2, batch_size=4, tests_per_generator=2).validate()
    assert DistributedOptions(num_workers=3).effective_batch_size() == 3


def test_worker_seeds_differ():
    seeds = {_worker_seed(1, w, v) for w in range(4) for v in range(4)}
    assert len(seeds) == 16
    assert _worker_seed(1, 0, 0) == _worker_seed(1, 0, 0)


@needs_ray
@pytest.mark.slow
def test_trained_ogan_survives_pickling():
    cloudpickle = ray.cloudpickle  # What Ray uses to send generators to workers.
    g = as_Generator("OGAN")
    g.setup(search_space=_search_space())
    g.train_on_search_space()
    g2 = cloudpickle.loads(cloudpickle.dumps(g))
    _share_search_space(g2, 5)
    assert g2.models[0].search_space is g2.search_space
    assert g2.model_sampler.search_space is g2.search_space
    assert len(g2.search_space.known_inputs()) == 20
    a = g2.generate_next()[0].pack()
    _share_search_space(g2, 5)
    assert np.allclose(a, g2.generate_next()[0].pack())


@needs_ray
def test_gpu_trained_diffusion_runs_on_a_cpu_worker():
    from stgem.distributed import _load_generator  # pylint: disable=import-outside-toplevel
    g = as_Generator("Diffusion")
    g.setup(search_space=_search_space())
    g.train_on_search_space()
    # As if trained on a GPU: the models remember their device (CPU tensors are enough here).
    ddpm = g.models[0].modelDDPM
    ddpm.device = "cuda"
    ddpm.backward_model.device = "cuda"
    g2 = _load_generator(_dump(g))
    _share_search_space(g2, 5)
    _prepare_samplers(g2)
    g2.generate_next()  # Raises on a machine without CUDA unless the device is reset.
    assert g2.models[0].modelDDPM.device == "cpu"


@needs_ray
def test_halton_survives_pickling():
    cloudpickle = ray.cloudpickle
    h = RandomGenerator(models=Halton())
    h.setup(search_space=_search_space())
    h2 = cloudpickle.loads(cloudpickle.dumps(h))
    x = h2.generate_next()[0].pack()
    assert np.all(np.abs(x) <= 1)


def test_checkpoints_rejected(f1):
    with pytest.raises(ValueError):
        falsify(f1, "result > 0", limit=10, checkpoint_name="x.pkl",
                distributed=DistributedOptions(num_workers=2))


@pytest.mark.slow
@pytest.mark.distributed
def test_falsify_distributed(f1, local_ray):
    critical, results, _ = falsify(f1, "result > 0", limit=ExecutionCount(60), seed=3,
                                   distributed=DistributedOptions(num_workers=2))
    assert 1 <= len(results) <= 60
    assert set(results["worker"]) <= {0, 1}
    assert results["generator_version"].min() >= 1
    # A result comes from a version the driver had sent before it received that result.
    assert (results["generator_version"] <= results["batch"]).all()
    assert {"robustness", "x1", "result", "batch", "execution_time"} <= set(results.columns)
    # The run stops at the first critical test, as a sequential falsify would.
    assert len(critical) <= 1
    assert ray.is_initialized()  # Ray was started by the fixture, so it is left running.


@pytest.mark.slow
@pytest.mark.distributed
def test_async_batches(f1, local_ray):
    _, results, _ = falsify(f1, "result > -100", limit=ExecutionCount(30), seed=4,
                            distributed=DistributedOptions(num_workers=2, batch_size=0, tests_per_generator=3))
    assert len(results) == 30


def _broken(x1: Real(min_value=0, max_value=1)) -> Real("result", min_value=0, max_value=1):
    raise RuntimeError("simulator crashed")


@pytest.mark.distributed
def test_worker_errors_reach_the_driver(local_ray):  # pylint: disable=unused-argument
    with pytest.raises(RuntimeError, match="simulator crashed"):
        falsify(_broken, "result > 0", limit=ExecutionCount(10), seed=1,
                distributed=DistributedOptions(num_workers=2))


def _worker_tests(blob, worker, num_workers, n_tests, versions=1, rejected_per_test=0):
    """The tests one worker generates, as _Worker does, over ``versions`` generator copies.
    ``rejected_per_test`` extra draws per test stand for candidates a sampler rejects."""
    draws, tests = {}, []
    for version in range(versions):
        g = pickle.loads(blob)
        _share_search_space(g, _worker_seed(1, worker, version))
        _prepare_samplers(g)
        _stride_samplers(g, worker, num_workers, draws)
        for _ in range(n_tests // versions):
            for _ in range(rejected_per_test):
                tests.append(tuple(np.round(g.models[0].random_func(), 6)))
            tests.append(tuple(np.round(g.generate_next()[0].pack() if not rejected_per_test
                                        else g.models[0].random_func(), 6)))
    return tests


@pytest.mark.parametrize("model", [lambda: Halton(), lambda: LHS({"samples": 12})])
def test_workers_share_out_a_sequence(model):
    """Together, the workers use a Halton sequence or an LHS design as a sequential run would."""
    g = RandomGenerator(models=model())
    g.setup(search_space=_search_space())
    blob = pickle.dumps(g)
    sequential = _worker_tests(blob, 0, 1, 12)
    distributed = [t for w in range(3) for t in _worker_tests(blob, w, 3, 4, versions=2)]
    assert sorted(distributed) == sorted(sequential)


@pytest.mark.parametrize("model", [lambda: Halton(), lambda: LHS({"samples": 24})])
def test_rejected_draws_do_not_overlap(model):
    """Candidates rejected by a sampler use positions too; workers still never share one."""
    g = RandomGenerator(models=model())
    g.setup(search_space=_search_space())
    blob = pickle.dumps(g)
    sequential = _worker_tests(blob, 0, 1, 24)
    distributed = [t for w in range(3) for t in _worker_tests(blob, w, 3, 4, versions=2, rejected_per_test=1)]
    assert len(set(distributed)) == 24
    assert sorted(distributed) == sorted(sequential)


@pytest.mark.slow
def test_reseeding_reaches_cached_rngs():
    """WOGAN's analyzer keeps its own reference to a random number generator."""
    from stgem.distributed import _dump_generator, _load_generator  # pylint: disable=import-outside-toplevel
    g = as_Generator("WOGAN")
    g.setup(search_space=_search_space())
    blob = _dump_generator(g)
    states = []
    for seed in (5, 6):
        g2 = _load_generator(blob)
        _share_search_space(g2, seed)
        rng = g2.models[0].modelA.rng
        states.append(rng.get_rng("numpy").uniform())
        assert rng.seed != 1  # Not the driver's.
    assert states[0] != states[1]


def test_uniform_workers_get_different_tests():
    g = RandomGenerator(models=Uniform())
    g.setup(search_space=_search_space())
    blob = pickle.dumps(g)
    assert len({t for w in range(3) for t in _worker_tests(blob, w, 3, 4)}) == 12


class _FakeQueue:
    """Stands in for the Ray queue actor: queue.put.remote(item)."""

    def __init__(self):
        self.items = []
        self.put = self
        self.remote = self.items.append


@pytest.mark.distributed
def test_diffusion_runs_distributed(f1, local_ray):  # pylint: disable=unused-argument
    # The diffusion model holds a raw torch generator, which torch cannot pickle.
    _, results, _ = falsify(f1, "result > 0", limit=ExecutionCount(8), seed=3, exploit_generator="Diffusion",
                            distributed=DistributedOptions(num_workers=2))
    assert "Diffusion" in set(results["generator"])


def test_finished_updates_do_not_pile_up():
    """A stand-in for Ray, deterministic: results are already waiting when the driver asks."""
    from types import SimpleNamespace  # pylint: disable=import-outside-toplevel
    from stgem.distributed import _wait_for_batch  # pylint: disable=import-outside-toplevel

    class FakeRay:  # pylint: disable=too-few-public-methods
        exceptions = SimpleNamespace(RayActorError=type("RayActorError", (Exception,), {}),
                                     RayError=type("RayError", (Exception,), {}))

        @staticmethod
        def wait(refs, num_returns, timeout):  # pylint: disable=unused-argument
            return list(refs[:num_returns]), list(refs[num_returns:])  # Everything is finished.

        @staticmethod
        def get(ref):
            return [0, 1, 2] if ref == "batch" else True

    queue = SimpleNamespace(get=SimpleNamespace(remote=lambda n: "batch"))
    updates = [f"update {i}" for i in range(50)]
    assert _wait_for_batch(FakeRay, queue, 3, [], updates, ExecutionCount(100)) == [0, 1, 2]
    assert not updates


@pytest.mark.distributed
def test_sut_factory_may_return_a_function(f1, local_ray):  # pylint: disable=unused-argument
    # falsify accepts a plain function as the SUT, so a factory may return one too.
    _, results, _ = falsify(f1, "result > 0", limit=ExecutionCount(6), seed=3,
                            distributed=DistributedOptions(num_workers=2, sut_factory=lambda: f1))
    assert 1 <= len(results) <= 6


def _slow(x1: Real(min_value=0, max_value=1)) -> Real("result", min_value=0, max_value=1):
    time.sleep(2)
    return x1


def _worker(sut, queue, tests_per_generator=1):
    return _Worker(0, 1, sut, None, lambda trace: 1.0, queue, tests_per_generator, master_seed=1)


def _dump(generator):
    from stgem.distributed import _dump_generator  # pylint: disable=import-outside-toplevel
    return _dump_generator(generator)


def test_update_errors_reach_the_driver():
    queue = _FakeQueue()
    worker = _worker(None, queue)
    assert worker.update_generator(b"not a generator", 1, 1.0) is False
    assert "error" in queue.items[0]
    worker.stop(timeout=1)


def test_stop_does_not_close_a_busy_sut():
    queue = _FakeQueue()
    sut = as_SystemUnderTest(_slow)
    closed = threading.Event()
    sut.close = closed.set
    g = RandomGenerator(models=Uniform())
    g.setup(search_space=SearchSpace(input_vector=sut.new_ifv(), rng=RandomNumberGenerator(seed=1)))
    worker = _worker(sut, queue)
    worker.update_generator(_dump(g), 1, 1.0)
    time.sleep(0.5)  # The worker is now inside the 2 s test.
    assert worker.stop(timeout=0.1) is False
    assert not closed.is_set()
    assert worker.stop(timeout=5) is True  # The test has finished: now it is closed.
    assert closed.is_set()
    assert len(queue.items) == 1 and "error" not in queue.items[0]


def _closable(f):
    sut = as_SystemUnderTest(f)
    sut.closed = threading.Event()
    sut.close = sut.closed.set
    return sut


@pytest.mark.distributed
def test_setup_failure_closes_the_sut(local_ray, f1):  # pylint: disable=unused-argument
    sut = _closable(f1)
    with pytest.raises(ValueError, match="already initialized"):
        falsify(sut, "result > 0", limit=10, distributed=DistributedOptions(num_workers=2, address="auto"))
    assert sut.closed.is_set()


def _refuse_to_load():
    raise RuntimeError("cannot load this generator")


class _Unloadable(RandomGenerator):
    """A generator that pickles but cannot be unpickled (e.g. its class is not importable)."""

    def __reduce__(self):
        return _refuse_to_load, ()


@pytest.mark.distributed
def test_unloadable_generator_does_not_hang(local_ray, f1):  # pylint: disable=unused-argument
    tsg = ExploreExploitOneGoal(explore_generator=_Unloadable(models=Uniform()),
                                exploit_generator=_Unloadable(models=Uniform()))
    with pytest.raises(RuntimeError, match="cannot load this generator"):
        falsify(f1, "result > 0", limit=10, seed=1, test_suite_generator=tsg,
                distributed=DistributedOptions(num_workers=2))


@pytest.mark.distributed
def test_unplaceable_workers_do_not_hang(local_ray, f1):  # pylint: disable=unused-argument
    sut = _closable(f1)
    with pytest.raises(RuntimeError, match="did not start"):
        falsify(sut, "result > 0", limit=10, seed=1,
                distributed=DistributedOptions(num_workers=2, worker_resources={"no_such_resource": 1},
                                               start_timeout=3, sut_factory=lambda: as_SystemUnderTest(f1)))
    assert sut.closed.is_set()


def test_uniform_min_distance_sees_earlier_tests():
    ss = _search_space()
    g = RandomGenerator(models=Uniform({"min_distance": 0.1}))
    g.setup(search_space=ss)
    g2 = pickle.loads(pickle.dumps(g))
    _prepare_samplers(g2)
    assert len(g2.models[0].used_points) == len(ss.known_inputs())
    x = g2.generate_next()[0].pack()
    assert min(np.linalg.norm(x - p) for p in g2.search_space.known_inputs()) >= 0.1


def test_lhs_fresh_designs_differ_between_workers():
    g = RandomGenerator(models=LHS({"samples": 4}))
    g.setup(search_space=_search_space())
    blob = pickle.dumps(g)
    design = _worker_tests(blob, 0, 1, 4)
    w0, w1 = _worker_tests(blob, 0, 2, 4), _worker_tests(blob, 1, 2, 4)
    assert sorted(w0[:2] + w1[:2]) == sorted(design)  # Positions 0-3: the shared design.
    assert not set(w0[2:]) & set(w1[2:])  # Beyond it: each worker's own fresh designs.


# --- Test suite generators decide by recorded tests, so batches do not change their rules ---

def _simulate_batches(tsg, batch, calls):
    """Drive a test suite generator as run_distributed does: one select/train per batch."""
    selected = []
    for _ in range(calls):
        generator = tsg.select_generator()
        selected.append(generator)
        tsg.train_generator(generator)
        for _ in range(batch):
            tsg.limit.add("executed_tests")
            tsg.search_space.record_normalized(tsg.search_space.get_rng("numpy").uniform(-1, 1, 3), 0.5)
    return selected


def _set_up(tsg):
    sut = as_SystemUnderTest(_f3)
    tsg.setup(sut=sut, goal=as_robustness_monitor("y > 0", input_fv=sut.new_ifv()), limit=ExecutionCount(400), seed=1)
    tsg.initialize()
    return tsg


def _f3(x1: Real(min_value=0, max_value=1), x2: Real(min_value=0, max_value=1),
        x3: Real(min_value=0, max_value=1)) -> Real("y", min_value=0, max_value=1):
    return x1


@pytest.mark.parametrize("batch, trainings", [(1, 10), (4, 30)])
def test_ogan_trains_every_train_delay_tests(batch, trainings):
    params = get_OGAN_parameters("default", network_type="dense")
    params["train_delay"] = 3
    tsg = _set_up(OGAN_TestSuiteGenerator(parameters=params))
    count = []
    tsg.ogan_generator.train_on_search_space = lambda remaining: count.append(1) or {}
    tsg.random_search_limit = tsg.limit.remaining()  # Skip the random search phase.
    _simulate_batches(tsg, batch, 30)
    # 30 calls: one test each → train every 3rd call; 4 tests each → every call.
    assert len(count) == trainings


def test_wogan_trains_on_all_new_tests():
    params = get_WOGAN_parameters("default", network_type="dense")
    tsg = WOGAN_TestSuiteGenerator(parameters=params)
    _set_up(tsg)
    seen = []

    def train(I, O, remaining, latest=None):  # noqa: E741  pylint: disable=unused-argument
        seen.append(latest)
        return {}

    tsg.generator.train = train
    tsg.random_search_limit = tsg.limit.remaining()
    _simulate_batches(tsg, 5, 6)
    assert tsg.train_delay == 3
    assert [len(x) for x in seen] == [0, 5, 5, 5, 5, 5]  # First training: none are new.


# --- Workers ---

class _AsyncSUT(PythonFunctionSystemUnderTest):
    async def execute_test(self, test_input):
        return super().execute_test(test_input)


def test_async_sut_runs_on_a_worker():
    queue = _FakeQueue()
    sut = _AsyncSUT(_f3)
    g = RandomGenerator(models=Uniform())
    g.setup(search_space=SearchSpace(input_vector=sut.new_ifv(), rng=RandomNumberGenerator(seed=1)))
    worker = _Worker(0, 1, sut, None, lambda trace: 1.0, queue, 1, master_seed=1)
    worker.update_generator(_dump(g), 1, 1.0)
    for _ in range(50):
        if queue.items:
            break
        time.sleep(0.1)
    worker.stop(timeout=5)
    assert queue.items and "error" not in queue.items[0], queue.items


@needs_ray
@pytest.mark.distributed
def test_unpicklable_sut_releases_cpus(local_ray, f1):  # pylint: disable=unused-argument
    free = ray.available_resources().get("CPU")
    sut = as_SystemUnderTest(f1)
    sut.lock = threading.Lock()  # Cannot be pickled.
    with pytest.raises(Exception):
        falsify(sut, "result > 0", limit=10, seed=1, distributed=DistributedOptions(num_workers=2))
    for _ in range(50):
        if ray.available_resources().get("CPU") == free:
            break
        time.sleep(0.1)
    assert ray.available_resources().get("CPU") == free


def _very_slow(x1: Real(min_value=0, max_value=1)) -> Real("result", min_value=0, max_value=1):
    time.sleep(10)
    return x1


@pytest.mark.slow
@pytest.mark.distributed
def test_time_limit_is_not_overshot_by_a_batch(local_ray):  # pylint: disable=unused-argument
    t = time.perf_counter()
    critical, results, _ = falsify(_very_slow, "result > -1", limit=WallTime(2), seed=1,
                                   distributed=DistributedOptions(num_workers=2, stop_timeout=0.5))
    assert time.perf_counter() - t < 7  # Not the 10 s of a batch.
    assert len(results) == 0 and len(critical) == 0  # No test finished in time.


@pytest.mark.distributed
def test_startup_failure_is_reported_promptly(local_ray, f1):  # pylint: disable=unused-argument
    t = time.perf_counter()
    with pytest.raises(RuntimeError, match="did not start"):
        falsify(f1, "result > 0", limit=10, seed=1,
                distributed=DistributedOptions(num_workers=2, worker_resources={"no_such_resource": 1},
                                               start_timeout=2))
    assert time.perf_counter() - t < 15


# --- Failure injection: whatever fails, a run ends (with an error or its results) ---

_CALLS = {"n": 0}  # Per process: each worker has its own copy of this module's globals.


def _flaky(mode, x1):
    _CALLS["n"] += 1
    if _CALLS["n"] == 3:  # Each worker fails on its third test.
        if mode == "raise":
            raise RuntimeError("injected SUT failure")
        if mode == "exit":
            import os  # pylint: disable=import-outside-toplevel
            os._exit(1)  # The worker process dies.  pylint: disable=protected-access
    time.sleep(0.05)
    return x1


def _flaky_none(x1: Real(min_value=0, max_value=1), x2: Real(min_value=0, max_value=1)) \
        -> Real("result", min_value=0, max_value=2):
    return _flaky("none", x1) + x2


def _flaky_raise(x1: Real(min_value=0, max_value=1), x2: Real(min_value=0, max_value=1)) \
        -> Real("result", min_value=0, max_value=2):
    return _flaky("raise", x1) + x2


def _flaky_exit(x1: Real(min_value=0, max_value=1), x2: Real(min_value=0, max_value=1)) \
        -> Real("result", min_value=0, max_value=2):
    return _flaky("exit", x1) + x2


@pytest.mark.slow
@pytest.mark.distributed
@pytest.mark.parametrize("mode", ["none", "raise", "exit"])
@pytest.mark.parametrize("batch_size, tests_per_generator", [(None, 1), (0, 1), (4, 2), (1, 3)])
def test_failures_never_hang(local_ray, mode, batch_size, tests_per_generator):  # pylint: disable=unused-argument
    import signal  # pylint: disable=import-outside-toplevel

    def hang(signum, frame):
        raise TimeoutError("the distributed run hung")

    sut = {"none": _flaky_none, "raise": _flaky_raise, "exit": _flaky_exit}[mode]
    previous = signal.signal(signal.SIGALRM, hang)
    signal.alarm(90)
    try:
        options = DistributedOptions(num_workers=2, batch_size=batch_size, tests_per_generator=tests_per_generator)
        try:
            _, results, _ = falsify(sut, "result > -1", limit=ExecutionCount(40), seed=3, distributed=options)
        except RuntimeError as e:
            assert mode != "none", e
            assert "injected SUT failure" in str(e) or "died" in str(e) or "dead" in str(e)
        else:
            assert mode == "none", "the injected failure was not reported"
            assert len(results) == 40
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
