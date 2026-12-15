"""OGAN_TestSuiteGenerator, the test suite generator of the OGAN paper."""

from benchmark.stgem.testsuitegenerator import testsuitegenerator, deep_merge, network_type


@testsuitegenerator("OGAN_TSG", options=None)
def ogan_tsg(problem, budget, **options):
    """OGAN_TestSuiteGenerator with the "default" preset for the given budget
    (25 % initial random search). Options are deep-merged into the preset, so
    any top-level parameter (e.g. "random_search_proportion") can be
    overridden."""
    from stgem.testsuitegenerator.ogan import OGAN_TestSuiteGenerator, get_parameters  # pylint: disable=import-outside-toplevel

    parameters = deep_merge(get_parameters("default", budget, network_type=network_type(problem)), options)
    return {"test_suite_generator": OGAN_TestSuiteGenerator(parameters=parameters)}
