import copy
import gc
import math
import numbers
import os

import dill as pickle
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from stgem import merge_dictionary, RandomNumberGenerator, SearchSpace, logging
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.sut import SystemUnderTest
from stgem.testgenerator import TestGenerator


class CheckpointMismatchError(ValueError):
    """A checkpoint file exists but cannot be used to resume this run."""


_CHECKPOINT_FORMAT = "stgem-checkpoint"
_CHECKPOINT_VERSION = 1


def _limit_spec(limit) -> list:
    """The configured maxima of a limit (not its progress), e.g.
    [('critical_test_count', 1), ('executed_tests', 30)]."""

    if limit is None:
        return []
    if hasattr(limit, "resources") and hasattr(limit, "goals"):
        parts = list(limit.resources) + list(limit.goals)
    else:
        parts = [limit]
    spec = set()
    for part in parts:
        for quantity, value in part.limits.items():
            if value != math.inf:
                spec.add((quantity, value))
    return sorted(spec)


def _describe(obj) -> str | None:
    """A stable description of obj: its own __str__ if the class defines one
    (an STL goal gives its formula), otherwise its class name (the default
    str contains a memory address, which differs between runs)."""

    if obj is None:
        return None
    if type(obj).__str__ is not object.__str__:
        return str(obj)
    return type(obj).__qualname__


def _checkpoint_fingerprint(tsg) -> dict:
    """What a checkpoint must agree on with the run that resumes it."""

    sut = tsg.sut
    return {
        "test_suite_generator": type(tsg).__qualname__,
        "goal": _describe(tsg.goal),
        "limit": _limit_spec(tsg.limit),
        "inputs": str(sut.new_ifv()) if sut is not None else None,
        "outputs": str(sut.new_ofv()) if sut is not None else None,
    }


class _CheckpointRecorder:
    """Utility class for managing checkpoints.

    A checkpoint file holds a header with a fingerprint of the run (test suite
    generator type, goal, limit, SUT inputs and outputs), the data so far and
    the pickled test suite generator. A run resumes only from a checkpoint
    with the same fingerprint. Checkpoints are loaded with dill, which can
    execute code: load only checkpoint files you created yourself.
    """

    def __init__(self, filename: str, th):
        self._filename = filename
        self._tsg = th
        self._fingerprint = _checkpoint_fingerprint(th)

    def record(self, data):
        # Write to a temporary file and move it into place, so that a run
        # killed mid-write leaves the previous complete checkpoint.
        tmp_filename = f"{self._filename}.tmp"
        with open(tmp_filename, 'wb') as file:
            pickle.dump({"format": _CHECKPOINT_FORMAT,
                         "version": _CHECKPOINT_VERSION,
                         "fingerprint": self._fingerprint}, file)
            # save the data file
            pickle.dump(data, file)
            # save the generator
            try:
                # sut cannnot serialized
                sut = self._tsg.sut
                self._tsg.sut = None
                pickle.dump(self._tsg, file)
            finally:
                self._tsg.sut = sut
        os.replace(tmp_filename, self._filename)

    def resume(self):
        """Restore state of TestSuiteGenerator to a previous exeuction

        Raises:
            CheckpointMismatchError: If the file is not a readable checkpoint
                or was written by a different run (another goal, limit, SUT
                or test suite generator).
        """

        def unusable(reason):
            return CheckpointMismatchError(
                f"Cannot resume from checkpoint '{self._filename}': {reason} "
                f"Delete the file or use another checkpoint_name to start a new run."
            )

        # sut cannot be serialized
        sut = self._tsg.sut

        try:
            with open(self._filename, 'rb') as file:
                header = pickle.load(file)
                if not (isinstance(header, dict) and header.get("format") == _CHECKPOINT_FORMAT):
                    raise unusable("it was written by an older stgem version or is not a checkpoint.")
                if header.get("version") != _CHECKPOINT_VERSION:
                    raise unusable(f"unsupported checkpoint version {header.get('version')}.")
                differences = [
                    f"{key}: checkpoint has {header['fingerprint'].get(key)!r}, this run has {value!r}"
                    for key, value in self._fingerprint.items()
                    if header["fingerprint"].get(key) != value
                ]
                if differences:
                    raise unusable("it belongs to a different run (" + "; ".join(differences) + ").")
                data = pickle.load(file)
                new_tsg = pickle.load(file)
        except CheckpointMismatchError:
            raise
        except Exception as e:
            raise unusable(f"the file is damaged ({type(e).__name__}: {e}).") from e

        new_tsg.sut = sut
        # move everything to the existing TestSuiteGenerator
        self._tsg.__dict__.update(copy.copy(new_tsg.__dict__))

        return (self._tsg, data)

    def done(self):
        """Called when the run has completed: the checkpoint is no longer needed."""
        os.remove(self._filename)


class TestSuiteGenerator:
    """
    Abstract base class for test suite generators. Defines the basic interface and common functionality
    for a test suite generator with a limit on resources or test executions.
    Parameters:
        limit (Limit): The limit object defining the resource or execution limits.
    """
    __test__ = False # Prevent pytest from considering this class a test class

    default_parameters = {}

    def __init__(self,
                 *,
                 sut: SystemUnderTest | None = None,
                 goal: Monitor | None = None,
                 limit: Limit | None = None,
                 parameters: dict = None):
        self.parameters = parameters if parameters is not None else {}
        self.parameters = merge_dictionary(self.parameters, self.default_parameters)

        self.sut = None
        self.goal = None
        self.limit = None
        self.rng = None
        self.search_space = None
        self.has_been_initialized = False

        self.min_robustness = 1
        
        if sut is not None or limit is not None or goal is not None:
            self.setup(sut=sut, goal=goal, limit=limit)

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__.get(name)
        elif "parameters" in self.__dict__ and name in self.parameters:
            return self.parameters.get(name)
        else:
            raise AttributeError(name)

    def setup(self,
              sut: SystemUnderTest | None = None,
              goal: Monitor | None = None,
              limit: Limit | None = None,
              seed: int | None = None,
              rng: RandomNumberGenerator | None = None):
        """Set up the test suite generator for the creation of a new test
        suite. Only the provided arguments are actually updated."""
        
        if sut is not None:
            self.sut = sut
            self.search_space = SearchSpace(input_vector=self.sut.new_ifv(), rng=self.rng)
        if goal is not None:
            self.goal = goal
        if limit is not None:
            self.limit = limit
            # Start the limit tracking (in case of wall time etc.).
            self.limit.start()

        # Set up the random number generator. Either use the provided RNG or
        # create a new one using the given seed (if seed is None, then a random
        # seed will be used).
        if seed is not None and rng is not None:
            raise ValueError("Specify either a random seed or a random number generator but not both.")

        if rng is not None:
            self.rng = rng
            if self.search_space is not None:
                self.search_space.rng = self.rng
        elif seed is not None:
            self.rng = RandomNumberGenerator(seed=seed)
            if self.search_space is not None:
                self.search_space.rng = self.rng
    
    def initialize(self):
        """An abstract method to let the test suite generator initialize itself."""
        
        self.has_been_initialized = True

    def step(self) -> dict:
        """
        Abstract method to perform a single step of the heuristic.

        Returns:
            dict: The result of the step.

        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """

        raise NotImplementedError("TestSuiteGenerator step not implemented.")

    def finalize_step(self, data: pd.DataFrame, step_result: dict):
        pass

    def finalize_run(self, data: pd.DataFrame):
        pass

    def _append_data(self, data: pd.DataFrame, step_result: dict):
        """Appends the results of a step to the collected data.
        Parameters:
        data (pd.DataFrame): The dataframe containing all collected data.
        step_result (dict): The results of the current step.

        Returns:
        pd.DataFrame: Updated dataframe with the new step results.
        """

        i = data.shape[0] + 1
        new_data = pd.DataFrame(columns=["idx"] + list(step_result.keys()))
        new_data.loc[i, "idx"] = i
        # convert columns containing numpy arrays to object
        for k, v in step_result.items():
            if not np.isscalar(v):
                new_data[k].astype(object)
        for k in step_result:
            if np.isscalar(step_result[k]):
                new_data.loc[i, k] = step_result[k]
            else:
                # If we do not enclose step_result[k] in brackets and
                # step_result[k] is a Numpy array of length 1, it will be
                # converted to a scalar, and we do not want this.
                new_data.loc[i, k] = [step_result[k]]
        data = pd.concat([data, new_data])
        return data


def run(tsg: TestSuiteGenerator,
        seed=None,
        quiet=False,
        checkpoint_name: str | None = None):
    """
    Run the test heuristic by calling the method step repeatedly until
    the stopping condition defined by a Limit object is satisfied.

    Args:
        tsg: TestSuiteGenerator to run
        seed: Seed to run the test heuristic.
        quiet (bool, optional): If True, suppresses logging output. Defaults to False.
        checkpoint_name (str | None, optional): Name for checkpoint file,
            checkpoints not used if None. An existing file is resumed only if
            it comes from the same goal, limit, SUT and test suite generator
            (otherwise CheckpointMismatchError). Checkpoints are loaded with
            dill, which can execute code: use only your own.

    Returns:
        pd.DataFrame: Collected data as a dataframe.
    """

    assert tsg is not None

    data = pd.DataFrame()
    try:
        tsg.setup(seed=seed)
        tsg.initialize()

        checkpoints = None
        if checkpoint_name:
            exists = os.path.exists(checkpoint_name)
            checkpoints = _CheckpointRecorder(checkpoint_name, tsg)
            if exists:
                tsg, data = checkpoints.resume()

        def get_bar_text(limit, step_result):
            if step_result is None or "robustness" not in step_result:
                return str(limit)
            else:
                if "estimated_robustness" in step_result:
                    return f"{limit} O:{step_result['robustness']:.3f} ({step_result['estimated_robustness']:.3f})"
                else:
                    return f"{limit} O:{step_result['robustness']:.3f}"

        # This loops forever if the step method does not ensure that the
        # stopping condition is eventually satisfied.
        logging_display = logging.info_bar(manual=True) if not quiet else logging.NullBar()
        step_result = None
        with logging_display as bar:
            while not tsg.limit.finished():
                step_result = tsg.step()
                tsg.limit.add("generated_tests")
                data = tsg._append_data(data, step_result)
                tsg.finalize_step(data, step_result)
                bar.text(get_bar_text(tsg.limit, step_result))
                bar(1 - tsg.limit.remaining())

                if checkpoints:
                    checkpoints.record(data)

            bar.text(get_bar_text(tsg.limit, step_result))
            bar(1)

        if checkpoints:
            checkpoints.done()

        tsg.finalize_run(data)
        data = data.infer_objects()
        return data
    finally:
        try:
            sut = getattr(tsg, "sut", None)
            if sut is not None and hasattr(sut, "close"):
                sut.close()
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            logging.warning(f"Error while closing SUT: {exc}")

        # Drop strong references to help the Matlab engine (or similar) GC
        try:
            tsg.sut = None
            tsg.goal = None
            tsg.search_space = None
        except Exception:
            pass

        gc.collect()


def run_n_replicas(cls, n_replicas: int, seed_generator=None, done=None, n_workers=1):
    """
    Runs multiple replicas of the test heuristic in parallel.

    Parameters:
    cls: A TestSuiteGenerator class
    n_replicas (int): Number of replicas to run.
    seed_generator (callable, optional): A callable that returns the seed of
        the next replica; it is called once per replica, in replica order, in
        this process. Default is None: replica i gets seed i + 1.
    done (list, optional): Indices of replicas already completed; they are
        skipped, and the others are appended. Default is None.
    n_workers (int, optional): Number of parallel workers. Default is 1 (no multiprocessing).

    Returns:
    tuple: A tuple containing the results dataframe and the list of completed replicas.

    Raises:
        SystemExit: If the number of workers is less than 1.
    """
    if n_workers < 1:
        raise SystemExit("The number of workers must be positive.")
    if done is None:
        done = []

    # Draw every seed here, before any work is handed to worker processes.
    # A seed generator called inside the workers runs on a copy of its state
    # in each process, so every replica got the same seed. Seeds are drawn
    # for skipped replicas too, so that replica i always gets the same seed.
    if seed_generator is None:
        seeds = list(range(1, n_replicas + 1))
    else:
        seeds = [seed_generator() for _ in range(n_replicas)]
    todo = [(idx, seeds[idx]) for idx in range(n_replicas) if idx not in done]

    def run_one_replica(idx, seed):
        tsg = cls()
        tsg.setup(seed=seed)
        result = run(tsg)

        result.insert(0, "Replica", idx)
        result.insert(1, "Seed", seed)

        # Delete generator and force garbage collection. This is
        # especially important when using Matlab SUTs as several
        # Matlab instances take quite a lot of memory.
        del tsg
        gc.collect()

        return result

    if n_workers == 1:
        # Do not use multiprocessing.
        replicas = [run_one_replica(idx, seed) for idx, seed in todo]
    else:
        replicas = Parallel(n_jobs=n_workers)(delayed(run_one_replica)(idx, seed) for idx, seed in todo)

    results = pd.concat(replicas, ignore_index=True) if replicas else pd.DataFrame()
    done.extend(idx for idx, _ in todo)

    return results, done


class OfflineTestGeneration(TestSuiteGenerator):
    """
    Implements a test heuristic for offline test generation using a specified generator.

    Parameters:
        sut (SystemUnderTest): The system under test.
        generator (TestGenerator): The generator used for test generation.
        ss (SearchSpace, optional): The search space. Defaults to None.
    """

    def __init__(self,
                 generator: TestGenerator,
                 sut: SystemUnderTest | None = None,
                 goal: Monitor | None = None,
                 limit: Limit | None = None
                 ):
        """
        Initializes the OfflineTestGeneration with a system under test, generator, and limit.

        Args:
            generator (TestGenerator): The generator used for test generation.
        """

        super().__init__(sut=sut, goal=goal, limit=limit)
        self.generator = generator

    def initialize(self):
        if self.search_space is None:
            raise Exception("Search space not set up when initializing the test suite generator.")

        self.generator.setup(search_space=self.search_space)

    def step(self):
        """
        Performs a single step of offline test generation.

        Returns:
            dict: The generated input feature vector as a dictionary.
        """
        # This assumes that the user has set a limit to test generation.
        # Otherwise an infinite loop might be encountered.
        input_fv, _, _ = self.generator.generate_next(remaining=self.limit.remaining())
        return input_fv.to_dict()


class ExploreExploitOneGoal(TestSuiteGenerator):
    """
    Implements a test heuristic that explores and exploits to achieve a single goal.

    Parameters:
        explore_generator (TestGenerator): The generator used for exploration.
        exploit_generator (TestGenerator): The generator used for exploitation.
        resources_for_exploration (float | int): Exploration budget. A float
            in [0, 1] (including 1.0) is the proportion of resources used for
            exploration. An int (including 1) is the number of tests executed
            with the exploration generator before switching to exploitation.
        resources_for_training (float): Proportion of resources allocated for training.
        robustness_threshold (float): Threshold for robustness to be considered critical.
    """

    # Tests executed by this test suite generator, for an exploration budget
    # given as a number of tests. A class attribute so that subclasses that do
    # not call this __init__ (OGAN_TestSuiteGenerator, WOGAN_TestSuiteGenerator)
    # but use step() still have it.
    executed_tests = 0

    def __init__(self,
                 explore_generator: TestGenerator,
                 exploit_generator: TestGenerator,
                 resources_for_exploration: float | int = 0.2,
                 resources_for_training: float = 0.8,
                 robustness_threshold: float = 0.0,
                 sut: SystemUnderTest | None = None,
                 goal: Monitor | None = None,
                 limit: Limit | None = None
                 ):
        """
        Initializes the ExploreExploitOneGoal with system under test, generators, goal, and limits.

        Args:
            sut (SystemUnderTest): The system under test.
            explore_generator (TestGenerator): The generator used for exploration.
            exploit_generator (TestGenerator): The generator used for exploitation.
            goal (Monitor): The monitor defining the goal.
            limit (Limit): The limit object to define resource or execution limits.
            resources_for_exploration (float | int, optional): Exploration
                budget: a float in [0, 1] is a proportion of the resources,
                an int is a number of tests. Defaults to 0.2.
            resources_for_training (float, optional): Proportion of resources allocated for training. Defaults to 0.8.
            robustness_threshold (float, optional): Threshold for robustness to be considered critical. Defaults to 0.0.
        """
        super().__init__(sut=sut, goal=goal, limit=limit)

        self.explore_generator = explore_generator
        self.exploit_generator = exploit_generator

        self.resources_for_exploration = resources_for_exploration
        self.resources_for_training = resources_for_training

        self.executed_tests = 0

        self.min_robustness = 1.0
        self.robustness_threshold = robustness_threshold

    def __str__(self):
        return self.__class__.__name__ + "(" + str(self.explore_generator) + "," + str(self.exploit_generator) + ")"

    @property
    def resources_for_exploration(self) -> float | int:
        """The exploration budget: a float in [0, 1] is a proportion of the
        resources, an int is a number of tests."""
        return self._resources_for_exploration

    @resources_for_exploration.setter
    def resources_for_exploration(self, value: float | int):
        # bool is an int in Python, but True as "one test" is surely a mistake.
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"The exploration budget must be a float (a proportion) or an int (a number of tests), "
                            f"got {value!r}.")
        if isinstance(value, numbers.Integral):
            if value < 0:
                raise ValueError(f"The exploration budget cannot be a negative number of tests, got {value}.")
            value = int(value)
        else:
            if not 0 <= value <= 1:
                hint = f" For {int(value)} tests, give the int {int(value)}." if float(value).is_integer() else ""
                raise ValueError(f"An exploration budget given as a float is a proportion in [0, 1], got {value}.{hint}")
            value = float(value)
        self._resources_for_exploration = value

    @property
    def exploration_is_test_count(self) -> bool:
        """True if the exploration budget is a number of tests."""
        return isinstance(self._resources_for_exploration, int)

    def initialize(self):
        if self.has_been_initialized: return
        super().initialize()
        
        if self.search_space is None:
            raise Exception("Search space not set up when initializing the test suite generator.")

        # Set up the generators.
        self.explore_generator.setup(search_space=self.search_space)
        if self.exploit_generator:
            self.exploit_generator.setup(search_space=self.search_space)

    def select_generator(self):
        """Selects an appropriate generator based on the used resources.

        Returns:
            TestGenerator: The selected generator.
        """

        if not self.exploit_generator:
            # Nothing to exploit with: explore whatever the budget says.
            return self.explore_generator

        if self.exploration_is_test_count:
            use_explore_generator = self.executed_tests < self.resources_for_exploration
        else:
            resources_remaining = self.limit.resources_remaining()
            use_explore_generator = resources_remaining > 1 - self.resources_for_exploration

        if use_explore_generator:
            return self.explore_generator
        else:
            return self.exploit_generator

    def train_generator(self, generator):
        """Trains the given generator if training resources allow it."""

        resources_remaining = self.limit.resources_remaining()
        train_generator = resources_remaining > 1 - self.resources_for_training
        if train_generator:
            training_performance = generator.train_on_search_space(remaining=resources_remaining)
        else:
            training_performance = {}

        return training_performance

    def step(self):
        """
        Performs a single step of the explore-exploit heuristic.

        Returns:
            dict: The result of the step, including generator used, robustness, input and output feature vectors.
        """

        # Select the generator to be trained and which is to be used to
        # generate a test with.
        generator = self.select_generator()

        # Train the generator.
        training_performance = self.train_generator(generator)
        if "training_time" in training_performance:
            self.limit.add("training_time", training_performance["training_time"])

        # Generate a test.
        resources_remaining = self.limit.remaining()
        input_fv, robustness_estimate, generation_performance = generator.generate_next(remaining=resources_remaining)
        if "generation_time" in generation_performance:
            self.limit.add("generation_time", generation_performance["generation_time"])

        # Execute a test.
        output_fv, output_features = self.sut.execute_test_fv(input_fv)
        self.limit.add("executed_tests")
        self.executed_tests += 1
        if "execution_time" in output_features:
            self.limit.add("execution_time", output_features["execution_time"])

        # Find robustness for the system trace.
        robustness = self.goal(input_fv | output_fv)
        if robustness <= self.robustness_threshold:
            self.limit.add("critical_test_count")
        self.min_robustness = min(robustness, self.min_robustness)

        self.search_space.record(input_fv, robustness)

        r = {
            "generator": generator.__class__.__name__,
            "robustness": robustness,
            "estimated_robustness": robustness_estimate
        }
        r = r | input_fv.to_dict() | output_fv.to_dict()
        return r


class ProbabilisticExploreExploitOneGoal(ExploreExploitOneGoal):
    """
    Extends ExploreExploitOneGoal by introducing a probabilistic selection mechanism for the generator.
    """

    # step() calls select_generator and train_generator. (These used to be
    # combined in a select_and_train_generator method that nothing called, so
    # this class behaved exactly like ExploreExploitOneGoal.)

    def select_generator(self):
        """Explore with probability min_robustness + 0.05, otherwise exploit:
        mostly explore while no test has come close to falsifying the goal,
        and mostly exploit once one has. Ignores resources_for_exploration.

        Returns:
            TestGenerator: The selected generator (explore or exploit).
        """
        if self.exploit_generator is None or self.search_space.get_rng("numpy").rand() < self.min_robustness + 0.05:
            return self.explore_generator
        return self.exploit_generator

    def train_generator(self, generator):
        """Train the exploit generator every time it is selected. Ignores
        resources_for_training."""
        if generator is self.exploit_generator:
            return generator.train_on_search_space(remaining=self.limit.resources_remaining())
        return {}
