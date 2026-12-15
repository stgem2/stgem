"""WOGAN_TestSuiteGenerator, the test suite generator of the WOGAN paper."""

from benchmark.stgem.testsuitegenerator import testsuitegenerator, deep_merge, network_type


@testsuitegenerator("WOGAN_TSG", options=None)
def wogan_tsg(problem, budget, **options):
    """WOGAN_TestSuiteGenerator with its "default" preset; options are
    deep-merged into the preset."""
    from stgem.testsuitegenerator.wogan import WOGAN_TestSuiteGenerator, get_parameters  # pylint: disable=import-outside-toplevel

    parameters = deep_merge(get_parameters("default", network_type=network_type(problem)), options)
    return {"test_suite_generator": WOGAN_TestSuiteGenerator(parameters=parameters)}
