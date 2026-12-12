from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.rng import RandomNumberGenerator
from stgem.sut import SystemUnderTest
from stgem.testgenerator.ogan.generator import OGAN
from stgem.testgenerator.random import RandomGenerator, Uniform, LHS
from stgem.testsuitegenerator import TestSuiteGenerator, ExploreExploitOneGoal
from stgem.testsuitegenerator.parameters import get_OGAN_parameters as get_parameters
from stgem.features import PiecewiseConstantSignal

class OGAN_TestSuiteGenerator(ExploreExploitOneGoal):
    """Implements the OGAN test suite generator as described in the paper

    J. Peltomäki, I. Porres: Requirement falsification for cyber-physical
    systems using generative models (2023), arXiv:2310.20493."""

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

        self.random_exploration = False
        self.random_generator = None
        self.explore_generator = None
        self.ogan_generator = None
        self.ogan_selected = 0

        # Default; generate_critical_tests and falsify set the caller's threshold.
        self.robustness_threshold = 0.0

    def __str__(self):
        str1 = f"OGAN {self.random_search}, {self.random_search_proportion}"
        str2 = "reset training" if self.reset_each_training else ""
        str3 = f",θ={self.random_exploration_probability}" if self.random_exploration else ""
        return f"{self.__class__.__name__}({str1},{str2}{str3})"

    def setup(self,  # pylint: disable=too-many-positional-arguments,too-many-arguments
              sut: SystemUnderTest | None = None,
              goal: Monitor | None = None,
              limit: Limit | None = None,
              seed: int | None = None,
              rng: RandomNumberGenerator | None = None):
        # The inheritance is a bit complicated. We want to use the step method
        # from ExploreExploitGoal but its __init__ is quite different.
        TestSuiteGenerator.setup(self, sut=sut, goal=goal, limit=limit, seed=seed, rng=rng)

    def initialize(self):
        if self.has_been_initialized: return
        TestSuiteGenerator.initialize(self)

        if self.search_space is None:
            raise RuntimeError("Search space not set up when initializing the test suite generator.")

        self.random_search_limit = (1 - self.random_search_proportion)*self.limit.remaining()
        match self.random_search.lower():
            case "uniform":
                random_model = Uniform()
            case "lhs":
                random_model = LHS({"samples": self.lhs_samples})
            case _:
                raise ValueError(f"Unknown random search type '{self.random_search}'.")
        self.random_generator = RandomGenerator(random_model)
        self.random_generator.setup(search_space=self.search_space)

        if "random_exploration_probability" in self.parameters and self.random_exploration_probability > 0.0:
            self.random_exploration = True
            self.explore_generator = RandomGenerator(Uniform())
            self.explore_generator.setup(search_space=self.search_space)
            if "exploration_warm_up" not in self.parameters:
                self.parameters["exploration_warm_up"] = 30

        generator_parameters = self.parameters["generator_parameters"] if "generator_parameters" in self.parameters else None
        model_parameters = self.parameters["model_parameters"] if "model_parameters" in self.parameters else None
        self.ogan_generator = OGAN(parameters=generator_parameters, model_parameters=model_parameters)
        self.ogan_generator.setup(search_space=self.search_space)

        self.perform_generator_training = False
        self.never_trained = True
        self.not_trained_count = 0
        self.tests_at_last_training = None
        self.ogan_phase_start = None

    def set_generator(self, random_generator=None, generator=None):
        raise NotImplementedError()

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

    def _warm_up_over(self, selected: int) -> bool:
        """True once more than exploration_warm_up tests have been recorded since the model
        phase began (``selected``: the model generator's selection count, for checkpoints
        from older versions and sequential equivalence)."""
        recorded = self.search_space.recorded_inputs
        if getattr(self, "ogan_phase_start", None) is None:
            self.ogan_phase_start = recorded - selected
        return recorded - self.ogan_phase_start > self.exploration_warm_up

    def select_generator(self):
        if self.limit.remaining() > self.random_search_limit:
            generator = self.random_generator
            self.perform_generator_training = False
        else:
            # If an exploration probability is specified, then the explore
            # generator (uniform random search) is used according to this
            # probability instead of the OGAN generator. During the warm-up
            # period only OGAN generator is selected.
            if (self.random_exploration and self._warm_up_over(self.ogan_selected) and
                    self.search_space.get_rng("numpy").uniform() <= self.random_exploration_probability):
                generator = self.explore_generator
                self.perform_generator_training = False
            else:
                generator = self.ogan_generator
                self.perform_generator_training = self._due_for_training()
                self.never_trained = False
                self.ogan_selected += 1

        return generator

    def train_generator(self, generator):
        if self.perform_generator_training:
            if self.reset_each_training:
                for model in generator.get_models():
                    model.reset()
            training_performance = generator.train_on_search_space(remaining=self.limit.remaining())
            self.not_trained_count = 0
            self.tests_at_last_training = self.search_space.recorded_inputs

            self.perform_generator_training = False
        else:
            training_performance = {}
            self.not_trained_count += 1

        return training_performance


OGANAlgorithm = OGAN_TestSuiteGenerator
