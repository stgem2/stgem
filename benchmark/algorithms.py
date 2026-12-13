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

Test generators and test suite generators do not combine freely in stgem: only
ExploreExploitOneGoal and ProbabilisticExploreExploitOneGoal take any test
generator. "ExploreExploit" builds those from options; the *_TSG presets run
the suite generators that create their own generator (OGAN, WOGAN, Diffusion,
CFOGAN).
"""

import copy
import hashlib
import importlib
import inspect
from pathlib import Path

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


GENERATORS = ("Random", "OGAN", "WOGAN", "Diffusion", "BO")
SUITES = ("explore_exploit", "probabilistic")


def make_generator(problem, name, generator_parameters=None, model_parameters=None):
    """A stgem test generator built as falsify() builds it from its name
    (stgem.task.as_Generator), with the given parameters deep-merged into the
    defaults."""
    # pylint: disable=import-outside-toplevel
    generator_parameters = generator_parameters or {}
    model_parameters = model_parameters or {}
    if name == "Random":
        if generator_parameters or model_parameters:
            raise ValueError("The Random generator takes no parameters.")
        return RandomGenerator()
    if name == "BO":
        from stgem.testgenerator.bo import BayesianOptimization
        return BayesianOptimization(parameters=generator_parameters or None, model_parameters=model_parameters or None)
    if name == "OGAN":
        from stgem.testsuitegenerator.ogan import OGAN, OGAN_Model, get_parameters
        parameters, generator_class, model_class = get_parameters("default", 1500, network_type=_network_type(problem)), \
            OGAN, OGAN_Model
    elif name == "WOGAN":
        from stgem.testsuitegenerator.wogan import WOGAN, WOGAN_Model, get_parameters
        parameters, generator_class, model_class = get_parameters("default", network_type=_network_type(problem)), \
            WOGAN, WOGAN_Model
    elif name == "Diffusion":
        from stgem.testsuitegenerator.diffusion import Diffusion, Diffusion_Model, get_parameters
        # As in stgem.task.as_Generator, which does not pass the network type.
        parameters, generator_class, model_class = get_parameters("default", 1500), Diffusion, Diffusion_Model
    else:
        raise ValueError(f"Unknown generator '{name}'. Known: {', '.join(GENERATORS)}.")
    return generator_class(parameters=deep_merge(parameters["generator_parameters"], generator_parameters),
                           models=model_class(deep_merge(parameters["model_parameters"], model_parameters)))


def explore_exploit(problem, budget, **options):
    """Any test generator inside an explore-exploit suite generator. Options:

    generator: "Random", "OGAN" (default), "WOGAN", "Diffusion" (alpha, a
        draft) or "BO", the exploit generator; exploration is always uniform
        random search.
    generator_parameters, model_parameters: deep-merged into the generator's
        defaults (the ones falsify() uses).
    suite: "explore_exploit" (default; ExploreExploitOneGoal, what falsify()
        uses) or "probabilistic" (ProbabilisticExploreExploitOneGoal: explore
        with probability min robustness + 0.05, train at every exploit step).
    exploration: share of the budget for exploration, default 0.2 (ignored by
        "probabilistic").
    training: share of the budget during which the generator is trained,
        default 1.0 (ignored by "probabilistic").

    With no options this is falsify()'s default, the same as "OGAN"."""
    _check_options("ExploreExploit", options, ("generator", "generator_parameters", "model_parameters", "suite",
                                               "exploration", "training"))
    from stgem.testsuitegenerator import ProbabilisticExploreExploitOneGoal  # pylint: disable=import-outside-toplevel

    suite = options.get("suite", "explore_exploit")
    if suite not in SUITES:
        raise ValueError(f"Unknown suite '{suite}'. Known: {', '.join(SUITES)}.")
    generator = make_generator(problem, options.get("generator", "OGAN"), options.get("generator_parameters"),
                               options.get("model_parameters"))
    suite_class = ExploreExploitOneGoal if suite == "explore_exploit" else ProbabilisticExploreExploitOneGoal
    tsg = suite_class(explore_generator=RandomGenerator(), exploit_generator=generator,
                      resources_for_exploration=options.get("exploration", 0.2),
                      resources_for_training=options.get("training", 1.0))
    return {"test_suite_generator": tsg}


def wogan_tsg(problem, budget, **options):
    """WOGAN_TestSuiteGenerator with its "default" preset (the WOGAN paper's
    algorithm); options are deep-merged into the preset."""
    from stgem.testsuitegenerator.wogan import WOGAN_TestSuiteGenerator, get_parameters  # pylint: disable=import-outside-toplevel

    parameters = deep_merge(get_parameters("default", network_type=_network_type(problem)), options)
    return {"test_suite_generator": WOGAN_TestSuiteGenerator(parameters=parameters)}


def diffusion_tsg(problem, budget, **options):
    """Diffusion_TestSuiteGenerator with its "default" preset; options are
    deep-merged into the preset. Alpha: the Diffusion generator is a draft."""
    from stgem.testsuitegenerator.diffusion import Diffusion_TestSuiteGenerator, get_parameters  # pylint: disable=import-outside-toplevel

    parameters = deep_merge(get_parameters("default", network_type=_network_type(problem)), options)
    return {"test_suite_generator": Diffusion_TestSuiteGenerator(parameters=parameters)}


def cfogan_tsg(problem, budget, **options):
    """ContinousFalsification_TestSuiteGenerator with the "cf" preset for the
    budget. Transfer learning is off: it would load and save weights on disk
    and make runs depend on each other. Options are deep-merged into the
    preset."""
    # pylint: disable=import-outside-toplevel
    from stgem.testsuitegenerator.cfogan.cfogan import ContinousFalsification_TestSuiteGenerator
    from stgem.testsuitegenerator.parameters import get_parameters

    parameters = deep_merge(get_parameters("cf", budget, network_type=_network_type(problem)), options)
    tsg = ContinousFalsification_TestSuiteGenerator(parameters=parameters, auto_transfer=False,
                                                    auto_save_weights=False)
    return {"test_suite_generator": tsg}


def wogan(problem, budget, **options):
    """falsify(..., exploit_generator="WOGAN")."""
    _check_options("WOGAN", options, ())
    return {"exploit_generator": "WOGAN"}


def bayesian_optimization(problem, budget, **options):
    """falsify(..., exploit_generator="BO"). Slow beyond a few hundred tests."""
    _check_options("BO", options, ())
    return {"exploit_generator": "BO"}


def diffusion(problem, budget, **options):
    """falsify(..., exploit_generator="Diffusion"). Alpha: the Diffusion
    generator is a draft, so its results do not represent a finished algorithm."""
    _check_options("Diffusion", options, ())
    return {"exploit_generator": "Diffusion"}


ALGORITHMS = {
    "Random": random_search,
    "OGAN": ogan,
    "OGAN_TSG": ogan_tsg,
    "ExploreExploit": explore_exploit,
    "WOGAN_TSG": wogan_tsg,
    "Diffusion_TSG": diffusion_tsg,
    "CFOGAN_TSG": cfogan_tsg,
    "WOGAN": wogan,
    "BO": bayesian_optimization,
    "Diffusion": diffusion,
}


# Algorithms that are drafts in stgem: they run, but their results do not
# represent a finished algorithm.
ALPHA = {"Diffusion", "Diffusion_TSG"}


def alpha_warning(name: str, options: dict) -> str | None:
    """A warning if the configuration uses alpha (draft) code, else None."""
    if name in ALPHA or (name == "ExploreExploit" and options.get("generator") == "Diffusion"):
        return (f"{name} {options or ''} uses the Diffusion generator, which is alpha code (a draft): "
                "its results do not represent a finished algorithm.")
    return None


def get_factory(name: str):
    """The factory for a registered name or for 'module:function'."""
    if name in ALGORITHMS:
        return ALGORITHMS[name]
    if ":" in name:
        module_name, function_name = name.split(":", 1)
        return getattr(importlib.import_module(module_name), function_name)
    raise ValueError(f"Unknown algorithm '{name}'. Known: {', '.join(ALGORITHMS)}, or give module:function.")


def factory_source(name: str) -> dict:
    """Which code built the algorithm: the factory as module:function and a
    hash of the file that defines it. Stored with every run, so a change to a
    factory outside this repository (not covered by the stgem commit) is
    visible in the results."""
    factory = get_factory(name)
    path = inspect.getsourcefile(factory)
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12] if path else None
    return {"factory": f"{factory.__module__}:{factory.__qualname__}", "factory_sha256": digest}
