"""OGAN as falsify() runs it by default."""

from stgem.testgenerator.random import RandomGenerator
from stgem.testsuitegenerator import ExploreExploitOneGoal

from benchmark.stgem.testsuitegenerator import testsuitegenerator, deep_merge, generator, network_type


@generator("OGAN")
def ogan_generator(problem, generator_parameters, model_parameters):
    """The OGAN test generator with OGAN's "default" parameters for a budget of
    1500, as falsify() builds it."""
    from stgem.testsuitegenerator.ogan import OGAN, OGAN_Model, get_parameters  # pylint: disable=import-outside-toplevel

    parameters = get_parameters("default", 1500, network_type=network_type(problem))
    return OGAN(parameters=deep_merge(parameters["generator_parameters"], generator_parameters),
                models=OGAN_Model(deep_merge(parameters["model_parameters"], model_parameters)))


@testsuitegenerator("OGAN", options=("model_parameters", "generator_parameters", "resources_for_exploration"))
def ogan(problem, budget, **options):
    """What falsify() does by default: 20 % uniform random search, then OGAN
    trained after every test (ExploreExploitOneGoal), with OGAN's "default"
    parameters for a budget of 1500. "model_parameters" and
    "generator_parameters" are deep-merged into the defaults, e.g.
    {"model_parameters": {"train_settings": {"discriminator_epochs": 150}}}."""
    if not options:
        return {"exploit_generator": "OGAN"}
    tsg = ExploreExploitOneGoal(
        explore_generator=RandomGenerator(),
        exploit_generator=ogan_generator(problem, options.get("generator_parameters", {}),
                                         options.get("model_parameters", {})),
        resources_for_exploration=options.get("resources_for_exploration", 0.2),
        resources_for_training=1.0)
    return {"test_suite_generator": tsg}
