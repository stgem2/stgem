import os
from copy import deepcopy

from stgem import logging
from stgem.testsuitegenerator.ogan.ogan import OGAN_TestSuiteGenerator
from stgem.testgenerator.cfogan.generator import ContinousFalsification
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.sut import SystemUnderTest
from stgem.testsuitegenerator.parameters import get_parameters
from stgem.testgenerator.random import RandomGenerator, Uniform, LHS
from stgem.testsuitegenerator.cfogan.helpers import (
    apply_transfer_adaptation,
    pretrained_weight_paths,
    save_cfogan_weights,
)

from stgem.testsuitegenerator import TestSuiteGenerator

class ContinousFalsification_TestSuiteGenerator(OGAN_TestSuiteGenerator):
    """Implements the ContinousFalsification test suite generator with transfer learning capabilities."""

    default_parameters = {}

    def __init__(self,
                 # pylint: disable=too-many-arguments,too-many-positional-arguments,unused-argument
                 *,
                sut: SystemUnderTest | None = None,
                goal: Monitor | None = None,
                limit: Limit | None = None,
                parameters: dict = None,
                generator_parameters: dict = None,
                model_parameters: dict = None,
                freeze_except_last: bool = True,
                generator_pretrained: str = None,
                discriminator_pretrained: str = None,
                adaptation_mode: str = "both",
                random_search_proportion: float = None,
                shrink_factor: float = 0.85,
                pretrained_root: str = "pretrained_models",
                replica_idx: int = 0,
                formula_idx: int = 0,
                model_idx: int = 0,
                auto_transfer: bool = True,
                auto_save_weights: bool = True):
        
        # Only create default parameters if none are provided
        if parameters is None:
            logging.debug(
                "No parameters provided to ContinousFalsificationAlgorithm, using defaults"
            )
            parameters = get_parameters(identifier="cf", execution_budget=1000, network_type="convolution")
            if generator_parameters is not None:
                parameters["generator_parameters"] = generator_parameters
            if model_parameters is not None:
                parameters["model_parameters"] = model_parameters
            if random_search_proportion is not None:
                parameters["random_search_proportion"] = random_search_proportion
        else:
            logging.debug(
                "Using provided parameters with execution_budget: "
                f"{parameters.get('execution_budget', 'unknown')}"
            )
            if generator_parameters is not None:
                parameters["generator_parameters"] = generator_parameters
            if model_parameters is not None:
                parameters["model_parameters"] = model_parameters
            if random_search_proportion is not None:
                parameters["random_search_proportion"] = random_search_proportion


        # Initialize with parent constructor
        super().__init__(sut=sut, goal=goal, limit=limit, parameters=parameters)

        # Store ContinousFalsification-specific parameters
        self.freeze_except_last = freeze_except_last
        self.generator_pretrained = generator_pretrained
        self.discriminator_pretrained = discriminator_pretrained
        self.adaptation_mode = adaptation_mode
        self.shrink_factor = shrink_factor
        self.cfogan_selected = 0
        self.pretrained_root = pretrained_root
        self.replica_idx = replica_idx
        self.formula_idx = formula_idx
        self.model_idx = model_idx
        self.auto_transfer = auto_transfer
        self.auto_save_weights = auto_save_weights
        self._auto_generator_path = None
        self._auto_discriminator_path = None
        
    def initialize(self):
        if self.has_been_initialized: return

        TestSuiteGenerator.initialize(self)

        if self.search_space is None:
            raise RuntimeError("Search space not set up when initializing the test suite generator.")

        self.random_search_limit = (1 - self.random_search_proportion) * self.limit.remaining()
        random_search = self.random_search.lower()
        if random_search == "uniform":
            random_model = Uniform()
        elif random_search == "lhs":
            random_model = LHS({"samples": self.lhs_samples})
        else:
            raise ValueError(f"Unknown random search type '{random_search}'.")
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
        if generator_parameters is None:
            generator_parameters = {}
            self.parameters["generator_parameters"] = generator_parameters
        if model_parameters is None:
            model_parameters = {}
            self.parameters["model_parameters"] = model_parameters
        if isinstance(generator_parameters, dict):
            generator_parameters = generator_parameters.copy()
            self.parameters["generator_parameters"] = generator_parameters
        if isinstance(model_parameters, dict):
            model_parameters = deepcopy(model_parameters)
            self.parameters["model_parameters"] = model_parameters

        has_transfer_params = isinstance(generator_parameters, dict) and (
            "generator_pretrained" in generator_parameters
            or "discriminator_pretrained" in generator_parameters
        )

        if self.model_idx == 0:
            self.generator_pretrained = None
            self.discriminator_pretrained = None
            self.freeze_except_last = False

        if isinstance(generator_parameters, dict):
            if "generator_pretrained" in generator_parameters:
                if self.model_idx > 0:
                    self.generator_pretrained = generator_parameters.pop("generator_pretrained")
                else:
                    generator_parameters.pop("generator_pretrained")
            if "discriminator_pretrained" in generator_parameters:
                if self.model_idx > 0:
                    self.discriminator_pretrained = generator_parameters.pop("discriminator_pretrained")
                else:
                    generator_parameters.pop("discriminator_pretrained")

        transfer_available = False
        if self.model_idx > 0:
            if self.generator_pretrained and not os.path.exists(self.generator_pretrained):
                logging.warning(f"generator_pretrained not found: {self.generator_pretrained}")
                self.generator_pretrained = None
            if self.discriminator_pretrained and not os.path.exists(self.discriminator_pretrained):
                logging.warning(f"discriminator_pretrained not found: {self.discriminator_pretrained}")
                self.discriminator_pretrained = None
            transfer_available = self.generator_pretrained is not None or self.discriminator_pretrained is not None

        if self.auto_transfer and self.model_idx > 0 and not has_transfer_params:
            prev_gen, prev_disc = pretrained_weight_paths(
                pretrained_root=self.pretrained_root,
                replica_idx=self.replica_idx,
                formula_idx=self.formula_idx,
                model_idx=self.model_idx - 1,
            )
            if os.path.exists(prev_gen):
                self.generator_pretrained = prev_gen
            if os.path.exists(prev_disc):
                self.discriminator_pretrained = prev_disc
            transfer_available = self.generator_pretrained is not None or self.discriminator_pretrained is not None
            if not transfer_available:
                logging.warning("No pretrained weights found for transfer model_idx > 0.")

        if self.model_idx > 0 and not transfer_available:
            raise RuntimeError("CF-OGAN transfer requires pretrained weights for model_idx > 0.")

        if transfer_available:
            if not isinstance(model_parameters, dict):
                raise RuntimeError(
                    "CF-OGAN transfer requires model_parameters to apply adaptation layers."
                )
            apply_transfer_adaptation(
            model_parameters=model_parameters,
            model_idx=self.model_idx,
            shrink_factor=self.shrink_factor,
            adaptation_mode=self.adaptation_mode,
        )
            self.parameters["exploration_warm_up"] = 0

        if self.auto_save_weights:
            self._auto_generator_path, self._auto_discriminator_path = pretrained_weight_paths(
                pretrained_root=self.pretrained_root,
                replica_idx=self.replica_idx,
                formula_idx=self.formula_idx,
                model_idx=self.model_idx,
            )

        # Create ContinousFalsification generator with the specified parameters
        self.cfogan_generator = ContinousFalsification(
            parameters=generator_parameters,
            model_parameters=model_parameters,
            freeze_except_last=self.freeze_except_last, 
            generator_pretrained=self.generator_pretrained,
            discriminator_pretrained=self.discriminator_pretrained,
            adaptation_mode=self.adaptation_mode,
            shrink_factor=self.shrink_factor,
        )
        self.cfogan_generator.setup(search_space=self.search_space)

        self.perform_generator_training = False
        self.never_trained = True
        self.not_trained_count = 0
        self.tests_at_last_training = None
        self.ogan_phase_start = None

    def get_generator(self):
        """Returns the underlying ContinousFalsification generator."""
        return self.cfogan_generator

    def finalize_run(self, data):
        if self.auto_save_weights and self._auto_generator_path and self._auto_discriminator_path:
            save_cfogan_weights(
                tsg=self,
                generator_path=self._auto_generator_path,
                discriminator_path=self._auto_discriminator_path,
            )

    def select_generator(self):
        if self.limit.remaining() > self.random_search_limit:
            generator = self.random_generator
            self.perform_generator_training = False
        else:
            if (
                self.random_exploration
                and self._warm_up_over(self.cfogan_selected)
                and self.search_space.get_rng("numpy").uniform() <= self.random_exploration_probability
            ):
                generator = self.explore_generator
                self.perform_generator_training = False
            else:
                generator = self.cfogan_generator
                self.perform_generator_training = self._due_for_training()
                self.never_trained = False
                self.cfogan_selected += 1
    
        return generator

    def setup(self, *args, **kwargs):
        super().setup(*args, **kwargs)
        self._preflight_transfer()

    def _preflight_transfer(self):
        if self.model_idx <= 0 or not self.auto_transfer:
            return

        generator_parameters = self.parameters.get("generator_parameters", {})
        generator_pretrained = self.generator_pretrained
        discriminator_pretrained = self.discriminator_pretrained
        if isinstance(generator_parameters, dict):
            generator_pretrained = (
                generator_pretrained
                or generator_parameters.get("generator_pretrained")
            )
            discriminator_pretrained = (
                discriminator_pretrained
                or generator_parameters.get("discriminator_pretrained")
            )

        if generator_pretrained and not os.path.exists(generator_pretrained):
            logging.warning(f"generator_pretrained not found: {generator_pretrained}")
            raise RuntimeError("CF-OGAN transfer requires pretrained weights for model_idx > 0.")
        if discriminator_pretrained and not os.path.exists(discriminator_pretrained):
            logging.warning(f"discriminator_pretrained not found: {discriminator_pretrained}")
            raise RuntimeError("CF-OGAN transfer requires pretrained weights for model_idx > 0.")

        if generator_pretrained or discriminator_pretrained:
            return

        prev_gen, prev_disc = pretrained_weight_paths(
            pretrained_root=self.pretrained_root,
            replica_idx=self.replica_idx,
            formula_idx=self.formula_idx,
            model_idx=self.model_idx - 1,
        )
        if not (os.path.exists(prev_gen) or os.path.exists(prev_disc)):
            logging.warning("No pretrained weights found for transfer model_idx > 0.")
            raise RuntimeError("CF-OGAN transfer requires pretrained weights for model_idx > 0.")

ContinousFalsificationAlgorithm = ContinousFalsification_TestSuiteGenerator
