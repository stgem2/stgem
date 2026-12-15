"""Bayesian optimization after a short random exploration."""

from stgem.testgenerator.random import RandomGenerator
from stgem.testsuitegenerator import ExploreExploitOneGoal

from benchmark.stgem.testsuitegenerator import testsuitegenerator
from benchmark.stgem.testsuitegenerators.bo import bo_generator


@testsuitegenerator("BO_E5", options=("exploration", "generator_parameters", "model_parameters"))
def bayesian_optimization_short_exploration(problem, budget, **options):
    """What falsify(..., exploit_generator="BO") does (ExploreExploitOneGoal,
    uniform random exploration, BO trained after every test), but with 5 % of
    the budget for exploration instead of 20 %. Options:

    exploration: share of the budget for exploration, default 0.05.
    generator_parameters, model_parameters: passed to BayesianOptimization
        and its GP model (defaults otherwise)."""
    tsg = ExploreExploitOneGoal(
        explore_generator=RandomGenerator(),
        exploit_generator=bo_generator(problem, options.get("generator_parameters", {}),
                                       options.get("model_parameters", {})),
        resources_for_exploration=options.get("exploration", 0.05),
        resources_for_training=1.0)
    return {"test_suite_generator": tsg}
