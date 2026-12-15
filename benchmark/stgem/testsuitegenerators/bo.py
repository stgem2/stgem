"""Bayesian optimization as falsify() runs it."""

from benchmark.stgem.testsuitegenerator import testsuitegenerator, generator


@generator("BO")
def bo_generator(problem, generator_parameters, model_parameters):
    """stgem's BayesianOptimization generator with a GP model; empty
    parameters mean its defaults."""
    from stgem.testgenerator.bo import BayesianOptimization  # pylint: disable=import-outside-toplevel

    return BayesianOptimization(parameters=generator_parameters or None, model_parameters=model_parameters or None)


@testsuitegenerator("BO")
def bayesian_optimization(problem, budget):
    """falsify(..., exploit_generator="BO"): 20 % uniform random search, then
    BO. Slow beyond a few hundred tests."""
    return {"exploit_generator": "BO"}
