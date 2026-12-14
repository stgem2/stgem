"""Definition of a benchmark problem and helpers for writing problem files.

A benchmark problem is a Python function (the system under test, SUT) and an
STL requirement on its inputs and outputs. The SUT is an ordinary stgem Python
function SUT: its inputs and outputs are declared with stgem features in the
annotations (see stgem.sut.PythonFunctionSystemUnderTest).

Every problem also carries a counterexample: an input for which the
requirement is violated (STL robustness < 0). The counterexample proves that
the problem can be falsified. The tests in tests/synthetic_benchmark check
every counterexample. The harness never gives the counterexample to the
test suite generator under test.
"""

import copy
import types
from dataclasses import dataclass, field

import numpy as np

from stgem.features import PiecewiseConstantSignal, PiecewiseLinearSignal
from stgem.monitor.stl import as_robustness_monitor
from stgem.sut import as_SystemUnderTest

# How much information the robustness of a problem gives about where the
# falsifying inputs are.
LANDSCAPES = {
    "smooth": "robustness decreases steadily towards the falsifying inputs",
    "multimodal": "many local minima; the gradient helps locally",
    "deceptive": "the broad trend of the robustness leads away from the falsifying inputs",
    "staircase": "robustness is piecewise constant: coarse, step-wise information",
    "plateau": "robustness is flat almost everywhere: little or no information",
}


@dataclass(frozen=True)
class Problem:
    """A falsification problem: an SUT and an STL requirement.

    Attributes:
        id: Unique name of the problem, e.g. "sphere_d2".
        sut: A Python function with stgem feature annotations.
        requirement: The STL requirement that the test suite generator tries to falsify.
        counterexample: Input values (by input name) that falsify the requirement.
            A Real input takes a number; a signal or vector input takes its
            list of control points.
        landscape: One of LANDSCAPES.
        description: What makes the problem easy or hard.
    """

    id: str
    sut: types.FunctionType
    requirement: str
    counterexample: dict
    landscape: str
    description: str = ""
    tags: tuple = field(default=())

    def __post_init__(self):
        if self.landscape not in LANDSCAPES:
            raise ValueError(f"Problem {self.id}: unknown landscape '{self.landscape}'.")

    @property
    def input_dimension(self) -> int:
        """Number of real values the test suite generator chooses (control points included)."""
        return as_SystemUnderTest(self.sut).new_ifv().dimension

    @property
    def has_signal_input(self) -> bool:
        sut = as_SystemUnderTest(self.sut)
        return any(isinstance(f, (PiecewiseConstantSignal, PiecewiseLinearSignal))
                   for f in sut.new_ifv().flatten_to_list())

    def robustness(self, inputs: dict, scale: bool = False) -> float:
        """Robustness of the requirement for the given input values (by name),
        computed the way stgem computes it during falsification. Unscaled by
        default: a negative value means that the requirement is violated."""

        sut = as_SystemUnderTest(self.sut)
        input_fv = sut.new_ifv()
        for name in input_fv.names:
            input_fv[name] = inputs[name]
        output_fv, _ = sut.execute_test_fv(input_fv)
        monitor = as_robustness_monitor(self.requirement, input_fv=input_fv, scale=scale)
        return float(monitor(input_fv | output_fv, scale=scale))


def signal(feature, control_points):
    """Synthesize the samples of a signal input from its control points, as
    stgem does when it evaluates STL. Returns (timestamps, values).

    A Python function SUT receives only the control points of a signal input,
    so a dynamic SUT calls this to get the input signal it simulates."""

    f = copy.copy(feature)
    f.set(np.asarray(control_points, dtype=float))
    t, v = f.synthesize_signal()
    return np.asarray(t, dtype=float), np.asarray(v, dtype=float)
