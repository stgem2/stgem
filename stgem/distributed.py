"""Distributed critical test generation with Ray.

One campaign, many test executions in parallel: the driver (the process that calls
:func:`stgem.task.falsify` or :func:`stgem.task.generate_critical_tests`) trains the test
generator, and worker processes, on the same machine or on other machines of a Ray cluster,
generate and execute tests with the latest generator they have received. Results flow back
through a shared queue; the driver retrains after each batch of results and sends the new
generator version to all workers. Workers keep testing with their current version while the
driver trains, up to ``tests_per_generator`` tests per version, so training and test execution
overlap.

This pays off when executing a test is slow compared with training the generator (simulators,
co-simulation, hardware in the loop). When the system under test is fast, run independent
campaigns in parallel instead (:func:`stgem.testsuitegenerator.run_n_replicas`).

Ported from the DistributedTestHeuristic branch of stgem (Ali Kaya).

Ray is an optional dependency: ``pip install "stgem[distributed]"``.

Usage::

    from stgem.distributed import DistributedOptions
    from stgem.task import falsify

    critical, results, tsg = falsify(sut, "result > 0", limit=300, seed=1,
                                     distributed=DistributedOptions(num_workers=8))

Runs are not reproducible test by test: the order in which results arrive depends on timing.
"""
import asyncio
import gc
import os
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stgem import logging
from stgem.rng import RandomNumberGenerator


@dataclass
class DistributedOptions:
    """How to distribute the test executions of one campaign.

    Attributes:
        num_workers (int): Number of worker processes executing tests. Each uses one CPU.
            The driver also needs a CPU for training, so on one machine use at most the
            number of cores minus one.
        batch_size (int | None): Minimum number of new results the driver waits for before
            it retrains the generator; it then takes all results that have arrived. None
            (default) means ``num_workers``; 0 means at least one (fully asynchronous).
        tests_per_generator (int): How many tests a worker may execute with one generator
            version before it waits for a newer one. Default 1. Larger values keep fast
            workers busy while the driver trains.
        worker_per_node (bool): Place each worker on a different machine (Ray node). Needs
            at least ``num_workers`` nodes. Default False: Ray places workers wherever
            CPUs are free.
        worker_resources (dict | None): Extra Ray resources each worker requests, to keep
            workers off some nodes, e.g. ``{"custom_worker_resource": 1}`` when worker
            nodes were started with ``ray start --resources='{"custom_worker_resource": n}'``.
        address (str | None): Ray cluster address, e.g. "auto" for the cluster started with
            ``ray start`` on this machine. None (default): the cluster in the environment
            variable RAY_ADDRESS if it is set, otherwise a new local Ray on this machine (never
            a cluster that happens to be running here).
        runtime_env (dict | None): Ray runtime environment, e.g.
            ``{"working_dir": "."}`` to ship your code to the workers of a multi-machine
            cluster.
        shutdown_ray (bool | None): Shut Ray down after the run. None (default): only if
            this run started Ray.
        sut_factory (Callable | None): Called on each worker to build its own system under
            test. Use it when the SUT cannot be pickled (e.g. it holds a MATLAB engine or a
            network connection). Default None: the driver's SUT object is sent to the workers.
        stop_timeout (float): At the end of the run, how long (s) to wait for tests still
            running on the workers before giving up on them. Default 300. A worker's SUT is
            closed only if its test has finished.
        start_timeout (float): How long (s) to wait for the workers to start. Default 120.

    The names in the DistributedTestHeuristic branch were ``distributed_processing_batch_size``
    (``batch_size``) and ``cycle_per_generator`` (``tests_per_generator``).
    """
    num_workers: int
    batch_size: int | None = None
    tests_per_generator: int = 1
    worker_per_node: bool = False
    worker_resources: dict | None = None
    address: str | None = None
    runtime_env: dict | None = None
    shutdown_ray: bool | None = None
    sut_factory: Callable | None = None
    stop_timeout: float = 300.0
    start_timeout: float = 120.0

    def validate(self):
        if self.num_workers < 1:
            raise ValueError("num_workers must be at least 1.")
        if self.tests_per_generator < 1:
            raise ValueError("tests_per_generator must be at least 1.")
        if self.batch_size is not None and self.batch_size < 0:
            raise ValueError("batch_size must be None, 0 or a positive integer.")
        if self.effective_batch_size() > self.num_workers * self.tests_per_generator:
            # The workers stop after tests_per_generator tests per version, so the driver
            # would wait forever for a batch they cannot fill.
            raise ValueError(
                f"batch_size {self.effective_batch_size()} is larger than num_workers x "
                f"tests_per_generator = {self.num_workers * self.tests_per_generator}: "
                "the generator would never be retrained.")

    def effective_batch_size(self) -> int:
        return self.num_workers if self.batch_size is None else self.batch_size


def _import_ray():
    try:
        import ray  # pylint: disable=import-outside-toplevel
    except ImportError as e:
        raise ImportError('Distributed runs need Ray: pip install "stgem[distributed]"') from e
    return ray


class _ResultQueue:
    """Results from all workers, handed to the driver in batches (a Ray actor)."""

    def __init__(self):
        self.items = []
        self.changed = asyncio.Condition()

    async def put(self, item):
        async with self.changed:
            self.items.append(item)
            self.changed.notify_all()

    async def get(self, batch_size: int):
        """Wait until at least ``batch_size`` results (at least one with 0) have arrived and
        return all of them, oldest first. Taking everything keeps the driver from falling
        behind when workers produce more than one batch per generator version."""
        needed = max(1, batch_size)
        async with self.changed:
            # An error is handed over at once: the batch may never fill once a worker has failed.
            await self.changed.wait_for(lambda: len(self.items) >= needed
                                        or any("error" in item for item in self.items))
            batch, self.items = self.items, []
            return batch


def _worker_seed(master_seed: int, worker_index: int, version: int) -> int:
    """A seed for one worker and generator version, derived from the campaign seed."""
    return int(np.random.SeedSequence([master_seed, worker_index, version]).generate_state(1)[0] % 2**31)


def _new_torch_generator():
    """A fresh CPU torch generator, standing in for one that could not be pickled. Its state
    does not matter: every worker reseeds all random number generators (_share_search_space)."""
    import torch  # pylint: disable=import-outside-toplevel
    return torch.Generator()


def _dump_generator(generator) -> bytes:
    """Serialize a generator for the workers. torch.save lets the workers load tensors on the
    CPU (map_location) even when the driver trained the generator on a GPU. Raw torch random
    generators (which torch cannot pickle; the diffusion model holds one) are sent as new CPU
    generators."""
    import io  # pylint: disable=import-outside-toplevel
    import types  # pylint: disable=import-outside-toplevel
    import torch  # pylint: disable=import-outside-toplevel
    try:
        from ray import cloudpickle as pickle_base  # pylint: disable=import-outside-toplevel
    except ImportError:  # Without Ray (unit tests): generators defined in importable modules only.
        import pickle as pickle_base  # pylint: disable=import-outside-toplevel

    class Pickler(pickle_base.Pickler):  # pylint: disable=too-few-public-methods
        def reducer_override(self, obj):
            if isinstance(obj, torch.Generator):
                return _new_torch_generator, ()
            return super().reducer_override(obj) if hasattr(super(), "reducer_override") else NotImplemented

    pickle_module = types.ModuleType("stgem_generator_pickle")  # torch.save uses its Pickler.
    pickle_module.Pickler = Pickler
    buffer = io.BytesIO()
    torch.save(generator, buffer, pickle_module=pickle_module)
    return buffer.getvalue()


def _load_generator(payload: bytes):
    import io  # pylint: disable=import-outside-toplevel
    import pickle  # pylint: disable=import-outside-toplevel
    import torch  # pylint: disable=import-outside-toplevel
    generator = torch.load(io.BytesIO(payload), map_location="cpu", pickle_module=pickle, weights_only=False)
    _use_cpu(generator)
    return generator


def _use_cpu(root):
    """Point the ``device`` attributes reachable from ``root`` at the CPU. map_location moves
    the tensors, but models that create tensors themselves (the diffusion model) keep the
    device they were trained on, e.g. "cuda", which a CPU-only worker cannot use."""
    import types  # pylint: disable=import-outside-toplevel
    import torch  # pylint: disable=import-outside-toplevel
    skip_types = (type, types.ModuleType, types.FunctionType, types.MethodType, types.BuiltinFunctionType)
    seen, stack = set(), [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen or obj is None or isinstance(obj, (str, bytes, int, float, bool, np.ndarray, torch.Tensor)):
            continue
        seen.add(id(obj))
        if isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set)):
            stack.extend(obj)
        elif hasattr(obj, "__dict__") and not isinstance(obj, skip_types):
            device = vars(obj).get("device")
            if isinstance(device, str) and device != "cpu":
                obj.device = "cpu"
            elif isinstance(device, torch.device) and device.type != "cpu":
                obj.device = torch.device("cpu")
            stack.extend(vars(obj).values())


def _share_search_space(generator, seed: int):
    """Reconnect an unpickled generator to a single search space and reseed it for a worker.

    Pickling can leave the generator, its models and its sampler with separate copies of the
    search space (OGAN's model deep-copies its state), and objects that cached a random number
    generator (WOGAN's analyzer, LHS, diffusion models) with copies of their own. Every copy
    holds the driver's state, the same on every worker, so all of them are reseeded.
    """
    search_space = generator.search_space
    for model in getattr(generator, "models", []):
        model.search_space = search_space
    sampler = getattr(generator, "model_sampler", None)
    if sampler is not None:
        sampler.search_space = search_space
    _reseed_all([search_space.rng, generator], seed)


def _reseed_all(roots, seed: int):
    """Reseed, in place, every random number generator reachable from ``roots`` (in a
    deterministic order): stgem RandomNumberGenerators and Python, NumPy and torch
    generators. The first one found gets ``seed``, the others seeds derived from it."""
    import random  # pylint: disable=import-outside-toplevel
    import types  # pylint: disable=import-outside-toplevel
    import torch  # pylint: disable=import-outside-toplevel
    seen, stack, count = set(), list(reversed(roots)), 0
    # Not followed: code, classes and modules (torch modules, which are callable, are followed).
    skip_types = (type, types.ModuleType, types.FunctionType, types.MethodType, types.BuiltinFunctionType)

    def next_seed():
        nonlocal count
        count += 1
        return seed if count == 1 else int(np.random.SeedSequence([seed, count]).generate_state(1)[0] % 2**31)

    while stack:
        obj = stack.pop()
        if id(obj) in seen or obj is None or isinstance(obj, (str, bytes, int, float, bool, np.ndarray, torch.Tensor)):
            continue
        seen.add(id(obj))
        if isinstance(obj, RandomNumberGenerator):
            s = next_seed()
            obj.seed = s
            obj.rng_python.seed(s)
            obj.rng_numpy.seed(s)
            obj.rng_torch.manual_seed(s)
            seen.update({id(obj.rng_python), id(obj.rng_numpy), id(obj.rng_torch)})
        elif isinstance(obj, (random.Random, np.random.RandomState)):
            obj.seed(next_seed())
        elif isinstance(obj, torch.Generator):
            obj.manual_seed(next_seed())
        elif isinstance(obj, dict):
            stack.extend(reversed(list(obj.values())))
        elif isinstance(obj, (list, tuple, set)):
            stack.extend(reversed(list(obj)))
        elif hasattr(obj, "__dict__") and not isinstance(obj, skip_types):
            stack.extend(reversed(list(vars(obj).values())))


def _prepare_samplers(generator):
    """Update samplers of a newly received generator copy that depend on the driver's state.

    LHS models must draw any later design from the worker's own RNG, not from the driver's
    copy, which is the same on every worker. Uniform models with a minimum distance get the
    tests executed so far: the driver never generates tests, so its list of used points is
    empty. (Workers running at the same time cannot see each other's newest tests.)
    """
    from stgem.testgenerator.random import LHS, Uniform  # pylint: disable=import-outside-toplevel
    for model in getattr(generator, "models", []):
        if isinstance(model, LHS) and model.random_tests is not None:
            model.rng = model.search_space.get_rng("numpy")
        elif isinstance(model, Uniform) and model.used_points is not None:
            model.used_points = list(model.search_space.known_inputs())


def _skip(model, steps: int):
    """Move a Halton or LHS model ``steps`` positions forward in its sequence or design."""
    from stgem.testgenerator.random import Halton  # pylint: disable=import-outside-toplevel
    if steps <= 0:
        return
    if isinstance(model, Halton):
        model.hal.fast_forward(steps)
    else:
        n = len(model.random_tests)
        position = model.current + 1 + steps
        if position >= n:
            # Beyond the design: continue in a fresh design of this worker's own.
            model.random_tests = 2 * (model.lhs(model.search_space.input_dimension, samples=model.samples) - 0.5)
            position %= n
        model.current = position - 1


def _stride_samplers(generator, index: int, num_workers: int, draws: dict):
    """Share out the sequences of Halton and LHS models between the workers.

    These models keep their own position in a sequence or design, and every worker receives
    them at the same position. Worker i of N uses positions i, i + N, i + 2N, ... for every
    draw, including candidates a sampler rejects, so no two workers ever draw the same point
    and together they walk through the sequence as one sequential run would. ``draws`` counts
    this worker's draws per model across generator versions. Models without sequence state
    are left alone.
    """
    from stgem.testgenerator.random import Halton, LHS  # pylint: disable=import-outside-toplevel
    for k, model in enumerate(getattr(generator, "models", [])):
        if isinstance(model, Halton) and getattr(model, "hal", None) is None:
            continue
        if isinstance(model, LHS) and model.random_tests is None:
            continue
        if not isinstance(model, (Halton, LHS)):
            continue
        key = (generator.__class__.__name__, k)
        _skip(model, index + draws.get(key, 0) * num_workers)
        draw = model.random_func

        def strided(model=model, draw=draw, key=key):
            x = draw()
            draws[key] = draws.get(key, 0) + 1
            _skip(model, num_workers - 1)
            return x

        model.random_func = strided


class _Worker:
    """Executes tests with the latest generator it has received (a Ray actor).

    A background thread generates a test, executes it, evaluates the goal and puts the result
    in the queue, while Ray delivers new generator versions to :meth:`update_generator`.
    """

    def __init__(self, index, num_workers, sut, sut_factory, goal, queue, tests_per_generator, master_seed):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self.index = index
        self.num_workers = num_workers
        self.draws = {}  # Halton/LHS draws per model, see _stride_samplers.
        if sut_factory is not None:
            from stgem.sut import as_SystemUnderTest  # pylint: disable=import-outside-toplevel
            # As the driver does with its SUT: a plain Python function becomes a SystemUnderTest.
            sut = as_SystemUnderTest(sut_factory())
        self.sut = sut
        self.goal = goal
        self.queue = queue
        self.tests_per_generator = tests_per_generator
        self.master_seed = master_seed
        self.lock = threading.Lock()
        self.new_generator = threading.Event()
        self.stopped = threading.Event()
        self.pending = None
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def update_generator(self, payload, version, remaining):
        try:
            generator = _load_generator(payload)
            _share_search_space(generator, _worker_seed(self.master_seed, self.index, version))
            _prepare_samplers(generator)
        except Exception:  # pylint: disable=broad-except
            # Report the failure: the driver discards the result of this call and would
            # otherwise wait forever for results from this worker.
            self.queue.put.remote({"worker": self.index, "error": traceback.format_exc()})
            return False
        with self.lock:
            self.pending = (generator, version, remaining)
        self.new_generator.set()
        return True

    def _loop(self):
        # SUTs with an async execute_test need an event loop, and this thread has none.
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            self._execute_tests()
        except Exception:  # pylint: disable=broad-except
            # Report the failure to the driver, which would otherwise wait for results forever.
            self.queue.put.remote({"worker": self.index, "error": traceback.format_exc()})
        finally:
            loop.close()

    def _execute_tests(self):
        generator, version, remaining, used = None, 0, 1.0, 0
        last = time.perf_counter()
        while not self.stopped.is_set():
            if generator is None or used >= self.tests_per_generator:
                # Wait (without spinning) for a newer generator version.
                self.new_generator.wait(timeout=0.5)
            with self.lock:
                if self.pending is not None:
                    generator, version, remaining = self.pending
                    self.pending = None
                    used = 0
                    # Here, in the test thread, so that the previous copy has stopped drawing.
                    _stride_samplers(generator, self.index, self.num_workers, self.draws)
                self.new_generator.clear()
            if generator is None or used >= self.tests_per_generator or self.stopped.is_set():
                continue

            t0 = time.perf_counter()
            input_fv, estimate, generation_performance = generator.generate_next(remaining=remaining)
            t1 = time.perf_counter()
            output_fv, output_features = self.sut.execute_test_fv(input_fv)
            t2 = time.perf_counter()
            robustness = self.goal(input_fv | output_fv)
            t3 = time.perf_counter()
            used += 1
            self.queue.put.remote({
                "worker": self.index,
                "generator": generator.__class__.__name__,
                "generator_version": version,
                "input_fv": input_fv,
                "output_fv": output_fv,
                "output_features": output_features,
                "robustness": robustness,
                "estimated_robustness": estimate,
                "generation_performance": generation_performance,
                "generation_time": t1 - t0,
                "execution_time": t2 - t1,
                "evaluation_time": t3 - t2,
                "idle_time": t0 - last,
            })
            last = t3

    def ping(self):
        return True

    def stop(self, timeout: float):
        """Stop after the current test (waiting at most ``timeout`` seconds for it). The SUT
        is closed only if no test is running on it any more. Returns True if it was."""
        self.stopped.set()
        self.new_generator.set()
        self.thread.join(timeout=timeout)
        if self.thread.is_alive():
            return False
        if hasattr(self.sut, "close"):
            self.sut.close()
        return True


def _connect(ray, options: DistributedOptions) -> bool:
    """Connect to or start Ray. Returns True if this call started it."""
    if ray.is_initialized():
        if options.address is not None or options.runtime_env:
            raise ValueError("Ray is already initialized in this process: address and runtime_env "
                             "would be ignored. Pass them to ray.init() instead, or call ray.shutdown() first.")
        return False
    kwargs = {"runtime_env": options.runtime_env} if options.runtime_env else {}
    if options.address is not None:
        ray.init(address=options.address, **kwargs)
    elif os.environ.get("RAY_ADDRESS"):
        ray.init(address=os.environ["RAY_ADDRESS"], **kwargs)
    else:
        # A new local Ray, never a cluster that happens to be running on this machine.
        ray.init(address="local", include_dashboard=False, **kwargs)
    return True


def _start_workers(ray, options, tsg, queue, master_seed):
    worker_class = ray.remote(num_cpus=1)(_Worker)
    resources = dict(options.worker_resources or {})
    total_cpus = ray.cluster_resources().get("CPU", 0)
    if options.num_workers > total_cpus:
        raise ValueError(f"num_workers {options.num_workers} exceeds the {int(total_cpus)} CPUs of the Ray cluster.")

    placement, group = {}, None
    if options.worker_per_node:
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy  # pylint: disable=import-outside-toplevel
        nodes = [n for n in ray.nodes() if n["Alive"]]
        if len(nodes) < options.num_workers:
            raise ValueError(f"worker_per_node needs {options.num_workers} Ray nodes, the cluster has {len(nodes)}.")
        group = ray.util.placement_group([{"CPU": 1, **resources}] * options.num_workers, strategy="STRICT_SPREAD")
        try:
            ray.get(group.ready(), timeout=options.start_timeout)
        except Exception as e:
            ray.util.remove_placement_group(group)
            if isinstance(e, ray.exceptions.GetTimeoutError):
                raise RuntimeError(f"Could not reserve one CPU on each of {options.num_workers} nodes "
                                   f"within {options.start_timeout} s.") from e
            raise
        placement = lambda i: {"scheduling_strategy": PlacementGroupSchedulingStrategy(group, placement_group_bundle_index=i)}  # noqa: E731
    workers = []
    try:
        for i in range(options.num_workers):
            opts = {"resources": resources} if resources else {}
            if placement:
                opts |= placement(i)
            sut = None if options.sut_factory is not None else tsg.sut
            # Raises here if the SUT or the goal cannot be pickled.
            workers.append(worker_class.options(**opts).remote(i, options.num_workers, sut, options.sut_factory,
                                                               tsg.goal, queue, options.tests_per_generator,
                                                               master_seed))
    except Exception:
        for worker in workers:
            ray.kill(worker)
        if group is not None:
            ray.util.remove_placement_group(group)
        raise
    return workers, group


def _restart_wall_time(limit):
    """Start wall-time limits now, so that starting Ray and the workers is not counted: a
    sequential run has no such start-up."""
    for part in getattr(limit, "resources", []) + getattr(limit, "goals", []) + [limit]:
        if getattr(part, "initial_wall_time", None) is not None:
            part.initial_wall_time = time.perf_counter()


def _wait_for_batch(ray, queue, batch_size, workers, updates, limit, check_every=10.0):
    """Wait for the next batch of results.

    Meanwhile, check the generator updates sent to the workers (a worker that cannot load a
    generator raises there, and would otherwise leave the driver waiting forever) and, now and
    then, that all workers are alive. ``updates`` is pruned of the updates that succeeded.
    Returns an empty batch if the limit is reached while waiting (a time limit).
    """
    def check_finished_updates():
        # All finished updates at once: otherwise the list grows by num_workers per version.
        if not updates:
            return
        finished, pending = ray.wait(updates, num_returns=len(updates), timeout=0)
        updates[:] = pending
        for ref in finished:
            try:
                ray.get(ref)
            except ray.exceptions.RayActorError as e:
                raise RuntimeError(f"A worker died: {e}") from e
            except ray.exceptions.RayError as e:
                raise RuntimeError(f"A worker could not load the generator: {e}") from e

    future = queue.get.remote(batch_size)
    last_check = time.monotonic()
    while True:
        check_finished_updates()
        ready, _ = ray.wait([future] + updates, num_returns=1, timeout=1.0)
        if future in ready:
            return ray.get(future)
        if limit.finished():
            return []
        if ready:
            continue  # Finished updates: checked at the top of the loop.
        if time.monotonic() - last_check < check_every:
            continue
        last_check = time.monotonic()
        try:
            ray.get([worker.ping.remote() for worker in workers], timeout=5)
        except ray.exceptions.RayActorError as e:
            raise RuntimeError(f"A worker died: {e}") from e
        except ray.exceptions.GetTimeoutError:
            # Busy, not dead (e.g. loading a large generator): keep waiting.
            pass


def run_distributed(tsg, options: DistributedOptions, seed: int | None = None, quiet: bool = False) -> pd.DataFrame:
    """Run a set-up test suite generator with distributed test execution.

    The test suite generator must provide ``select_generator()`` and ``train_generator()``
    (as :class:`stgem.testsuitegenerator.ExploreExploitOneGoal` and its subclasses do). The
    driver calls them once per generator version, which covers a batch of tests, so they
    must base their decisions on the number of tests recorded, not on the number of calls.

    Returns:
        pd.DataFrame: one row per executed test, with the columns of :func:`stgem.testsuitegenerator.run`
        plus ``worker``, ``generator_version``, ``batch`` and timing columns.
    """
    try:
        ray = _import_ray()
        options.validate()
        if not (hasattr(tsg, "select_generator") and hasattr(tsg, "train_generator")):
            raise TypeError(f"{tsg.__class__.__name__} cannot run distributed: it needs select_generator() and train_generator().")

        if seed is not None:
            tsg.setup(seed=seed)
        tsg.initialize()
        started = _connect(ray, options)
        shutdown = started if options.shutdown_ray is None else options.shutdown_ray
        try:
            data = _run(ray, tsg, options, quiet)
        finally:
            if shutdown:
                ray.shutdown()
        tsg.finalize_run(data)
        return data.infer_objects()
    finally:
        # Close the driver's SUT and drop references, as run() does, also when the run fails.
        try:
            if tsg.sut is not None and hasattr(tsg.sut, "close"):
                tsg.sut.close()
        except Exception as exc:  # pylint: disable=broad-except
            logging.warning(f"Error while closing SUT: {exc}")
        tsg.sut = None
        tsg.goal = None
        tsg.search_space = None
        gc.collect()


def _run(ray, tsg, options, quiet):
    """The driver loop of run_distributed, with Ray connected."""
    # Worker seeds derive from the campaign's seed (a random one if none was given).
    master_seed = tsg.search_space.rng.seed
    batch_size = options.effective_batch_size()
    queue = ray.remote(num_cpus=0)(_ResultQueue).remote()
    workers, group = [], None
    data = pd.DataFrame()
    failed, started = True, []  # started: the workers that have answered, and so have a SUT.
    try:
        workers, group = _start_workers(ray, options, tsg, queue, master_seed)
        # Fail now, not with a hang later, if a worker cannot be created (it cannot import the
        # module that defines the SUT, or sut_factory fails) or placed (no free CPUs, or no node
        # with the requested worker_resources).
        pings = {worker.ping.remote(): worker for worker in workers}
        ready, not_ready = ray.wait(list(pings), num_returns=len(pings), timeout=options.start_timeout)
        error = None
        for ref in ready:
            try:
                ray.get(ref)
                started.append(pings[ref])
            except ray.exceptions.RayError as e:
                error = error or e
        if error is not None:
            raise error
        if not_ready:
            raise RuntimeError(
                f"{len(not_ready)} of {len(workers)} workers did not start within {options.start_timeout} s. "
                f"Ray may have no free CPUs or no node with the resources {options.worker_resources}.")
        _restart_wall_time(tsg.limit)
        logging.info(f"Distributed run: {options.num_workers} workers, batch size {batch_size}, "
                     f"{options.tests_per_generator} test(s) per generator version, seed {master_seed}.")
        display = logging.info_bar(manual=True) if not quiet else logging.NullBar()
        version, batch_index, updates = 0, 0, []
        with display as bar:
            while not tsg.limit.finished():
                generator = tsg.select_generator()
                t0 = time.perf_counter()
                performance = tsg.train_generator(generator)
                training_time = time.perf_counter() - t0
                if "training_time" in performance:
                    tsg.limit.add("training_time", performance["training_time"])
                if tsg.limit.finished():
                    break  # A time limit ran out during training.
                version += 1
                generator_ref = ray.put(_dump_generator(generator))
                remaining = tsg.limit.remaining()
                updates += [worker.update_generator.remote(generator_ref, version, remaining) for worker in workers]

                batch = _wait_for_batch(ray, queue, batch_size, workers, updates, tsg.limit)
                batch_index += 1
                for item in batch:
                    # Before recording anything: an error later in the batch must not be lost
                    # when the limit is reached earlier in it.
                    if "error" in item:
                        raise RuntimeError(f"Worker {item['worker']} failed:\n{item['error']}")
                for k, item in enumerate(batch):
                    tsg.limit.add("generated_tests")
                    if "generation_time" in item["generation_performance"]:
                        tsg.limit.add("generation_time", item["generation_performance"]["generation_time"])
                    tsg.limit.add("executed_tests")
                    if "execution_time" in item["output_features"]:
                        tsg.limit.add("execution_time", item["output_features"]["execution_time"])
                    robustness = item["robustness"]
                    if robustness <= tsg.robustness_threshold:
                        tsg.limit.add("critical_test_count")
                    tsg.min_robustness = min(robustness, tsg.min_robustness)
                    tsg.search_space.record(item["input_fv"], robustness)

                    step_result = {
                        "generator": item["generator"],
                        "robustness": robustness,
                        "estimated_robustness": item["estimated_robustness"],
                        "worker": item["worker"],
                        "generator_version": item["generator_version"],
                        "batch": batch_index,
                        "training_time": training_time if k == 0 else np.nan,
                        "generation_time": item["generation_time"],
                        "execution_time": item["execution_time"],
                        "evaluation_time": item["evaluation_time"],
                        "idle_time": item["idle_time"],
                    } | item["input_fv"].to_dict() | item["output_fv"].to_dict()
                    data = tsg._append_data(data, step_result)  # pylint: disable=protected-access
                    tsg.finalize_step(data, step_result)
                    bar.text(f"{tsg.limit} O:{robustness:.3f} min:{tsg.min_robustness:.3f}")
                    bar(1 - tsg.limit.remaining())
                    if tsg.limit.finished():
                        break  # Results beyond the budget are discarded.
            bar.text(str(tsg.limit))
            bar(1)
        failed = False
    finally:
        if started:
            # After a failure, do not wait for long tests on the other workers before reporting it.
            stop_timeout = 5.0 if failed else options.stop_timeout
            try:
                closed = ray.get([worker.stop.remote(stop_timeout) for worker in started], timeout=stop_timeout + 30)
                if not all(closed):
                    logging.warning(f"{closed.count(False)} worker(s) were still running a test after "
                                    f"{stop_timeout} s; their SUTs were not closed.")
            except Exception as exc:  # pylint: disable=broad-except
                logging.warning(f"Error while stopping workers: {exc}")
        for worker in workers:
            ray.kill(worker)
        if group is not None:
            ray.util.remove_placement_group(group)
        ray.kill(queue)
    if data.empty:
        # A time limit can run out before any test finishes.
        data = pd.DataFrame(columns=["idx", "generator", "robustness", "estimated_robustness"])
    return data
