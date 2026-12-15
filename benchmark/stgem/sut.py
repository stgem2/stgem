"""stgem systems under test for the benchmark problems.

benchmark.falsipy.problem describes the problems without reference to stgem. This
module turns a problem, under its default parametrization or another one,
into a Python function with stgem feature annotations, which stgem wraps as a
PythonFunctionSystemUnderTest:

- a Parameter becomes a Real, or a RealVector if its dimension is > 1;
- a SignalInput becomes a PiecewiseConstantSignal or PiecewiseLinearSignal
  with the system's sampling period;
- an output becomes a Real (static system) or a Signal (dynamic system).
"""

import copy
import inspect

import numpy as np

from stgem.features import (FeatureVector, PiecewiseConstantSignal, PiecewiseLinearSignal, Real, RealVector,
                            Signal)
from stgem.monitor.stl import as_robustness_monitor
from stgem.sut import as_SystemUnderTest

from benchmark.falsipy.problem import Parameter, PiecewiseConstant, PiecewiseLinear, Problem, SignalInput, System

_SIGNAL_FEATURES = {PiecewiseConstant: PiecewiseConstantSignal, PiecewiseLinear: PiecewiseLinearSignal}


def signal(feature, control_points):
    """Synthesize the samples of a stgem signal feature from its control
    points, as stgem does when it evaluates STL. Returns (timestamps, values)."""
    f = copy.copy(feature)
    f.set(np.asarray(control_points, dtype=float))
    t, v = f.synthesize_signal()
    return np.asarray(t, dtype=float), np.asarray(v, dtype=float)


def input_feature(system: System, i, parametrization: dict):
    if isinstance(i, Parameter):
        if i.dimension == 1:
            return Real(min_value=i.min, max_value=i.max)
        return RealVector(i.dimension, min_value=i.min, max_value=i.max)
    if isinstance(i, SignalInput):
        p = parametrization[i.name]
        cls = _SIGNAL_FEATURES.get(type(p))
        if cls is None:
            raise ValueError(f"stgem has no signal feature for the parametrization {type(p).__name__}.")
        return cls(piece_durations=list(p.durations), sampling_period=system.sampling_period, min_value=i.min,
                   max_value=i.max)
    raise TypeError(f"Unknown input {i!r}.")


def stgem_function(problem_or_system, parametrization: dict | None = None):
    """A Python function with stgem feature annotations that runs the
    system under the parametrization (the default for the signal inputs it
    does not name). Pass it to stgem.task.falsify as the SUT."""

    system = problem_or_system.system if isinstance(problem_or_system, Problem) else problem_or_system
    params = system.resolve_parametrization(parametrization)
    features = [input_feature(system, i, params) for i in system.inputs]
    names = [i.name for i in system.inputs]
    if system.dynamic:
        returns = FeatureVector(features=[Signal(o.name, min_value=o.min, max_value=o.max) for o in system.outputs])
    elif len(system.outputs) == 1:
        o = system.outputs[0]
        returns = Real(o.name, min_value=o.min, max_value=o.max)
    else:
        returns = FeatureVector(features=[Real(o.name, min_value=o.min, max_value=o.max) for o in system.outputs])

    def sut(*values):
        args = {}
        t = system.times() if system.dynamic else None
        for i, feature, value in zip(system.inputs, features, values):
            if isinstance(i, SignalInput):
                t, args[i.name] = signal(feature, value)
            else:
                # Passed on unchanged: a number, or a sequence for a vector.
                args[i.name] = value
        out = system.function(**args)
        if system.dynamic:
            return [[t, np.asarray(out[o.name], dtype=float)] for o in system.outputs]
        if len(system.outputs) == 1:
            return out[system.outputs[0].name]
        return tuple(out[o.name] for o in system.outputs)

    sut.__name__ = sut.__qualname__ = system.name
    sut.__annotations__ = {**dict(zip(names, features)), "return": returns}
    sut.__signature__ = inspect.Signature(
        [inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in names])
    return sut


def robustness(problem: Problem, inputs: dict, scale: bool = False, parametrization: dict | None = None) -> float:
    """Robustness of the requirement for the given input values (by name;
    control points for signal inputs), computed the way stgem computes it
    during falsification. Unscaled by default: a negative value means that
    the requirement is violated."""

    sut = as_SystemUnderTest(stgem_function(problem, parametrization))
    input_fv = sut.new_ifv()
    for name in input_fv.names:
        input_fv[name] = inputs[name]
    output_fv, _ = sut.execute_test_fv(input_fv)
    monitor = as_robustness_monitor(problem.requirement, input_fv=input_fv, scale=scale)
    return float(monitor(input_fv | output_fv, scale=scale))
