import copy

import numpy as np

from stgem.limit import ExecutionCount
from stgem.system.mo3d import MO3D
from stgem.task import falsify, generate_critical_tests
from stgem.testsuitegenerator.parameters import get_WOGAN_parameters
from stgem.testsuitegenerator.wogan import WOGAN_TestSuiteGenerator


def test_falsify_WOGAN():
    # Test falsify with a WOGAN generator.
    falsify(MO3D(), "y1 > 10", 30, exploit_generator="WOGAN")


def test_WOGAN():
    # Test falsify with the WOGAN test suite generator.
    falsify(
        sut=MO3D(),
        formula="y1 > 10",
        limit=ExecutionCount(30),
        test_suite_generator=WOGAN_TestSuiteGenerator()
    )

def test_WOGAN_constructed_with_sut_and_limit():
    # The constructor calls setup when given a SUT; setup must find WOGAN's own attributes.
    tsg = WOGAN_TestSuiteGenerator(sut=MO3D(), limit=ExecutionCount(30))
    assert tsg.random_search_limit == (1 - tsg.random_search_proportion) * tsg.limit.remaining()
    falsify(sut=MO3D(), formula="y1 > 10", limit=ExecutionCount(30), test_suite_generator=tsg)


def test_WOGAN_generator_transfer():
    # Test transfering a WOGAN generator to a new instance of WOGAN.
    sut = MO3D()
    formula = "y1 > 10"
    _, _, tester = generate_critical_tests(
        sut=sut,
        formula=formula,
        limit=ExecutionCount(30),
        test_suite_generator=WOGAN_TestSuiteGenerator()
    )

    generator = tester.generator
    tsg = WOGAN_TestSuiteGenerator()
    tsg.setup(sut=sut)
    tsg.set_generator(random_generator=generator)
    tsg.set_generator(generator=generator)
    generate_critical_tests(
        sut=sut,
        formula=formula,
        limit=ExecutionCount(30),
        test_suite_generator=tsg
    )

if __name__ == "__main__":
    test_WOGAN_generator_transfer()


def test_WOGAN_small_budget():
    # Regression: with a small budget the random phase can end after a single
    # test, and WOGAN training used to raise "needs at least two training
    # data samples", ending the run.
    _, all_tests, _ = generate_critical_tests(
        sut=MO3D(),
        formula="y1 > -100000",
        limit=ExecutionCount(5),
        test_suite_generator=WOGAN_TestSuiteGenerator()
    )
    assert len(all_tests) == 5


def test_WOGAN_lhs_preset():
    # Regression: the '_lhs' presets built LHS() without a sample count and
    # failed at setup.
    _, all_tests, _ = generate_critical_tests(
        sut=MO3D(),
        formula="y1 > -100000",
        limit=ExecutionCount(12),
        test_suite_generator=WOGAN_TestSuiteGenerator(parameters=get_WOGAN_parameters("default_lhs"))
    )
    assert len(all_tests) == 12


def test_WOGAN_classifier_analyzer():
    # Regression: Analyzer_NN_classifier called a missing method, passed
    # targets of the wrong shape to the loss, and returned estimates of the
    # wrong shape.
    parameters = copy.deepcopy(get_WOGAN_parameters("default", network_type="dense"))
    model_parameters = parameters["model_parameters"]
    model_parameters["analyzer"] = "Analyzer_NN_classifier"
    model_parameters["analyzer_parameters"].update({
        "classes": 10,
        "loss": "crossentropy",
        "analyzer_mlm": "AnalyzerNetwork_classifier",
        "analyzer_mlm_parameters": {"classes": 10, "hidden_neurons": [32, 32]},
    })
    _, all_tests, _ = generate_critical_tests(
        sut=MO3D(),
        formula="y1 > -100000",
        limit=ExecutionCount(20),
        test_suite_generator=WOGAN_TestSuiteGenerator(parameters=parameters)
    )
    assert (all_tests["generator"] == "WOGAN").sum() > 0
    # Estimates are class midpoints: (k + 0.5) / 10.
    estimates = all_tests.loc[all_tests["generator"] == "WOGAN", "estimated_robustness"]
    k = estimates.to_numpy() * 10 - 0.5
    assert np.allclose(k, np.round(k))
