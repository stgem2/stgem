"""Uniform random search."""

from stgem.testgenerator.random import RandomGenerator

from benchmark.stgem.testsuitegenerator import testsuitegenerator, generator


@generator("Random")
def random_generator(problem, generator_parameters, model_parameters):
    if generator_parameters or model_parameters:
        raise ValueError("The Random generator takes no parameters.")
    return RandomGenerator()


@testsuitegenerator("Random")
def random_search(problem, budget):
    """falsify(..., exploit_generator="Random")."""
    return {"exploit_generator": "Random"}
