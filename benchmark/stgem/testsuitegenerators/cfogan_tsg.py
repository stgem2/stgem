"""ContinousFalsification_TestSuiteGenerator (CFOGAN)."""

from benchmark.stgem.testsuitegenerator import testsuitegenerator, deep_merge, network_type


@testsuitegenerator("CFOGAN_TSG", options=None)
def cfogan_tsg(problem, budget, **options):
    """ContinousFalsification_TestSuiteGenerator with the "cf" preset for the
    budget. Transfer learning is off: it would load and save weights on disk
    and make runs depend on each other. Options are deep-merged into the
    preset."""
    # pylint: disable=import-outside-toplevel
    from stgem.testsuitegenerator.cfogan.cfogan import ContinousFalsification_TestSuiteGenerator
    from stgem.testsuitegenerator.parameters import get_parameters

    parameters = deep_merge(get_parameters("cf", budget, network_type=network_type(problem)), options)
    tsg = ContinousFalsification_TestSuiteGenerator(parameters=parameters, auto_transfer=False,
                                                    auto_save_weights=False)
    return {"test_suite_generator": tsg}
