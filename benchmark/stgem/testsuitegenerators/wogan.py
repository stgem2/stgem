"""WOGAN as falsify() runs it."""

from benchmark.stgem.testsuitegenerator import testsuitegenerator, deep_merge, generator, network_type


@generator("WOGAN")
def wogan_generator(problem, generator_parameters, model_parameters):
    """The WOGAN test generator with WOGAN's "default" parameters, as falsify()
    builds it."""
    from stgem.testsuitegenerator.wogan import WOGAN, WOGAN_Model, get_parameters  # pylint: disable=import-outside-toplevel

    parameters = get_parameters("default", network_type=network_type(problem))
    return WOGAN(parameters=deep_merge(parameters["generator_parameters"], generator_parameters),
                 models=WOGAN_Model(deep_merge(parameters["model_parameters"], model_parameters)))


@testsuitegenerator("WOGAN")
def wogan(problem, budget):
    """falsify(..., exploit_generator="WOGAN")."""
    return {"exploit_generator": "WOGAN"}
