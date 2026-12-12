from stgem import config
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.rng import RandomNumberGenerator
from stgem.sut import SystemUnderTest
from stgem.testgenerator.random import RandomGenerator, Uniform, LHS
from stgem.testgenerator.wogan.generator import WOGAN
from stgem.testsuitegenerator import TestSuiteGenerator, ExploreExploitOneGoal
from stgem.testsuitegenerator.parameters import get_WOGAN_parameters as get_parameters
from stgem.features import PiecewiseConstantSignal

class WOGAN_TestSuiteGenerator(ExploreExploitOneGoal):
    """Implements the WOGAN test suite generator."""

    # The default parameters will be fetched via the function get_parameters.
    default_parameters = {}

    def __init__(self,
                 *,
                 sut: SystemUnderTest | None = None,
                 goal: Monitor | None = None,
                 limit: Limit | None = None,
                 parameters: dict = None):
        if parameters is None:
            has_signal_input = False
            if sut is not None:
                for feature in sut.new_ifv().flatten_to_list():
                    if isinstance(feature, PiecewiseConstantSignal):
                        has_signal_input = True
                        break
            
            network_type = "convolution" if has_signal_input else "dense"
            parameters = get_parameters("default", network_type=network_type)
        TestSuiteGenerator.__init__(self, sut=sut, goal=goal, limit=limit, parameters=parameters)  # pylint: disable=non-parent-init-called

        self.random_generator = None
        self.generator_class = WOGAN
        self.generator = None

        self.random_search_limit = None
        # Default; generate_critical_tests and falsify set the caller's threshold.
        self.robustness_threshold = 0.0

    def __str__(self):
        str1 = f"{self.random_search_proportion}"
        str2 = "reset training" if self.reset_each_training else ""
        return f"{self.__class__.__name__}({str1},{str2})"

    def setup(self,  # pylint: disable=too-many-positional-arguments,too-many-arguments
              sut: SystemUnderTest | None = None,
              goal: Monitor | None = None,
              limit: Limit | None = None,
              seed: int | None = None,
              rng: RandomNumberGenerator | None = None):
        # The inheritance is a bit complicated. We want to use the step method
        # from ExploreExploitGoal but its __init__ is quite different.
        TestSuiteGenerator.setup(self, sut=sut, goal=goal, limit=limit, seed=seed, rng=rng)

        if self.random_search_limit is None and self.limit is not None:
            self.random_search_limit = (1 - self.random_search_proportion)*self.limit.remaining()

    def initialize(self):
        if self.has_been_initialized: return
        TestSuiteGenerator.initialize(self)

        if self.search_space is None:
            raise RuntimeError("Search space not set up when initializing the test suite generator.")

        self._initialize_random_generator()
        self._initialize_generator()
        
        self.perform_generator_training = False
        self.never_trained = True
        self.not_trained_count = 0
        self.tests_at_last_training = None

    def _initialize_random_generator(self):
        if "random_search" not in self.parameters or self.random_search == "uniform":
            self.random_generator = RandomGenerator(Uniform())
        elif self.random_search == "lhs":
            # LHS needs the design size up front (as in the OGAN suite).
            self.random_generator = RandomGenerator(LHS({"samples": self.lhs_samples}))
        else:
            raise ValueError(f"Unknown random search '{self.random_search}'.")
        self.random_generator.setup(search_space=self.search_space)
    
    def _initialize_generator(self):
        generator_parameters = self.parameters["generator_parameters"] if "generator_parameters" in self.parameters else None
        model_parameters = self.parameters["model_parameters"] if "model_parameters" in self.parameters else None
        self.generator = self.generator_class(parameters=generator_parameters, model_parameters=model_parameters)
        self.generator.setup(search_space=self.search_space)
    
    def set_generator(self, random_generator=None, generator=None):
        """Allow to set either of the used generators to the given generators.
        This method can be used in place of the method initialize as the
        unspecified generators will be set up according to the test suite
        generator parameters. Calling initialize after this method does
        nothing."""

        if self.search_space is None:
            raise RuntimeError("Search space not set up when setting up generators.")
        
        TestSuiteGenerator.initialize(self)
        
        if random_generator is None:
            if self.random_generator is not None:
                self._initialize_random_generator()
        else:
            self.random_generator = random_generator
            self.random_generator.search_space = self.search_space
            self.random_generator.to_device(config.device)
        
        if generator is None:
            if self.generator is None:
                self._initialize_generator()
                self.perform_generator_training = False
                self.never_trained = True
                self.not_trained_count = 0
                self.tests_at_last_training = None
        else:
            self.generator = generator
            self.generator.search_space = self.search_space
            self.generator.to_device(config.device)
            self.perform_generator_training = False
            self.never_trained = True
            self.not_trained_count = 0
            self.tests_at_last_training = None

    def _due_for_training(self) -> bool:
        """Train when train_delay tests have been recorded since the last training. Counting
        recorded tests, not calls, keeps the rule the same when one call covers a batch of
        tests (distributed runs); in a sequential run each call records one test."""
        if self.never_trained:
            return True
        trained_at = getattr(self, "tests_at_last_training", None)
        if trained_at is None:
            # A checkpoint from an older version, which counted calls.
            return self.not_trained_count >= self.train_delay - 1
        return self.search_space.recorded_inputs - trained_at >= self.train_delay

    def select_generator(self):
        if self.limit.remaining() > self.random_search_limit:
            generator = self.random_generator
            self.perform_generator_training = False
        else:
            generator = self.generator
            self.perform_generator_training = self._due_for_training()

        return generator

    def train_generator(self, generator):
        if self.perform_generator_training:
            if self.reset_each_training:
                for model in generator.get_models():
                    model.reset()

            remaining = self.limit.remaining()

            recorded = self.search_space.recorded_inputs
            trained_at = getattr(self, "tests_at_last_training", None)
            if self.never_trained:
                latest = []
            else:
                # All tests recorded since the last training: train_delay of them in a
                # sequential run, possibly more when a batch arrives at once.
                new_tests = self.train_delay if trained_at is None else recorded - trained_at
                latest = [recorded - 1 - i for i in range(new_tests)]

            training_performance = generator.train(self.search_space.known_inputs(), self.search_space.known_outputs(), remaining, latest=latest)

            self.not_trained_count = 0
            self.tests_at_last_training = recorded
            self.perform_generator_training = False
            self.never_trained = False
        else:
            training_performance = {}
            self.not_trained_count += 1

        return training_performance


WOGANAlgorithm = WOGAN_TestSuiteGenerator
