"""Falsification algorithms that the harness can run, by name.

An algorithm is a factory: factory(problem, budget, **options) returns the
keyword arguments for stgem.task.falsify that select the algorithm, that is
either {"exploit_generator": ...} or {"test_suite_generator": ...}. The
harness adds the SUT, the requirement, the limit and the seed.

The harness also accepts "module:function" for a factory defined elsewhere,
so new algorithms can be benchmarked without changing this file.

Options come from the command line (--options JSON). The OGAN factories accept
"model_parameters" and "generator_parameters" dictionaries, deep-merged into
the defaults, e.g. {"model_parameters": {"train_settings": {"discriminator_epochs": 150}}}.
"""

import copy
import importlib

from stgem.testsuitegenerator import ExploreExploitOneGoal
from stgem.testgenerator.random import RandomGenerator


def deep_merge(base: dict, override: dict) -> dict:
    """A copy of base with the values of override; nested dictionaries are
    merged, not replaced."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _network_type(problem):
    return "convolution" if problem.has_signal_input else "dense"


def _check_options(name, options, allowed):
    unknown = set(options) - set(allowed)
    if unknown:
        raise ValueError(f"Algorithm {name} does not accept the options {sorted(unknown)}.")


def random_search(problem, budget, **options):
    """Uniform random search: falsify(..., exploit_generator="Random")."""
    _check_options("Random", options, ())
    return {"exploit_generator": "Random"}


def ogan(problem, budget, **options):
    """What falsify() does by default: 20 % uniform random search, then OGAN
    trained after every test (ExploreExploitOneGoal), with OGAN's "default"
    parameters for a budget of 1500."""
    _check_options("OGAN", options, ("model_parameters", "generator_parameters", "resources_for_exploration"))
    from stgem.testsuitegenerator.ogan import OGAN, OGAN_Model, get_parameters  # pylint: disable=import-outside-toplevel

    if not options:
        return {"exploit_generator": "OGAN"}
    parameters = get_parameters("default", 1500, network_type=_network_type(problem))
    generator = OGAN(parameters=deep_merge(parameters["generator_parameters"], options.get("generator_parameters", {})),
                     models=OGAN_Model(deep_merge(parameters["model_parameters"], options.get("model_parameters", {}))))
    exploration = options.get("resources_for_exploration", 0.2)
    tsg = ExploreExploitOneGoal(explore_generator=RandomGenerator(), exploit_generator=generator,
                                resources_for_exploration=exploration, resources_for_training=1.0)
    return {"test_suite_generator": tsg}


def ogan_tsg(problem, budget, **options):
    """OGAN_TestSuiteGenerator, the algorithm of the OGAN paper, with the
    "default" preset for the given budget (25 % initial random search). Any
    other top-level parameter (e.g. "random_search_proportion") can also be
    overridden."""
    from stgem.testsuitegenerator.ogan import OGAN_TestSuiteGenerator, get_parameters  # pylint: disable=import-outside-toplevel

    parameters = get_parameters("default", budget, network_type=_network_type(problem))
    parameters = deep_merge(parameters, options)
    return {"test_suite_generator": OGAN_TestSuiteGenerator(parameters=parameters)}


def wogan(problem, budget, **options):
    """falsify(..., exploit_generator="WOGAN")."""
    _check_options("WOGAN", options, ())
    return {"exploit_generator": "WOGAN"}


def bayesian_optimization(problem, budget, **options):
    """falsify(..., exploit_generator="BO"). Slow beyond a few hundred tests."""
    _check_options("BO", options, ())
    return {"exploit_generator": "BO"}


def diffusion(problem, budget, **options):
    """falsify(..., exploit_generator="Diffusion")."""
    _check_options("Diffusion", options, ())
    return {"exploit_generator": "Diffusion"}


ALGORITHMS = {
    "Random": random_search,
    "OGAN": ogan,
    "OGAN_TSG": ogan_tsg,
    "WOGAN": wogan,
    "BO": bayesian_optimization,
    "Diffusion": diffusion,
}


def get_factory(name: str):
    """The factory for a registered name or for 'module:function'."""
    if name in ALGORITHMS:
        return ALGORITHMS[name]
    if ":" in name:
        module_name, function_name = name.split(":", 1)
        return getattr(importlib.import_module(module_name), function_name)
    raise ValueError(f"Unknown algorithm '{name}'. Known: {', '.join(ALGORITHMS)}, or give module:function.")
