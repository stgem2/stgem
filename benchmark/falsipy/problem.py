"""Definition of a benchmark problem, independent of any falsification tool.

A benchmark problem is a system and an STL requirement on its inputs and
outputs. The description has three parts, kept apart on purpose:

- The **system** (System): a plain Python function and the declaration of
  its inputs and outputs. An input is a constant parameter (Parameter),
  chosen once per test, or a signal (SignalInput), a function of time over
  the horizon of the system. Each input has a range. Each output has bounds
  that it never exceeds. Nothing here says how a test generator chooses a
  signal: this is the input space of an ARCH-COMP "instance 1" problem.
- The **parametrization** of the signal inputs (PiecewiseConstant,
  PiecewiseLinear): how a finite vector of control points becomes a signal.
  Every system has a default parametrization, which makes the problem an
  "instance 2" problem: all test generators search the same finite input
  space. A tool that chooses its own parametrization (instance 1) may pass
  another one; it must keep the values within the input ranges.
- The **requirement**: an STL formula over the input and output names.

Every problem also carries a counterexample: input values, under the default
parametrization, for which the requirement is violated (STL robustness < 0).
It proves that the problem can be falsified. The tests in
tests/synthetic_benchmark check every counterexample. The harness never gives
the counterexample to the test suite generator under test.

The function of a system receives its inputs as keyword arguments, by name:

- a Parameter as a number, or a sequence of numbers if its dimension is > 1;
- a SignalInput as a numpy array of the samples of the signal at the times
  System.times(): 0, sampling_period, 2 sampling_period, ... up to the
  horizon. (A dynamic system is simulated on this grid.)

It returns a dictionary from output names to values: numbers for a static
system (no horizon), arrays of samples at System.times() for a dynamic one.

This module does not depend on stgem: benchmark.stgem.sut builds stgem
systems under test from these descriptions.
"""

import types
from dataclasses import dataclass, field

import numpy as np

# How much information the robustness of a problem gives about where the
# falsifying inputs are.
LANDSCAPES = {
    "smooth": "robustness decreases steadily towards the falsifying inputs",
    "multimodal": "many local minima; the gradient helps locally",
    "deceptive": "the broad trend of the robustness leads away from the falsifying inputs",
    "staircase": "robustness is piecewise constant: coarse, step-wise information",
    "plateau": "robustness is flat almost everywhere: little or no information",
}

# Tolerance for comparing times that should be equal but differ by floating
# point error, as a fraction of the sampling period.
_TIME_TOLERANCE = 1e-9


# --- Inputs and outputs --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Parameter:
    """A constant input, chosen once per test: a number in [min, max], or a
    vector of `dimension` numbers, each in [min, max]."""

    name: str
    min: float
    max: float
    dimension: int = 1

    def to_dict(self) -> dict:
        d = {"name": self.name, "kind": "parameter", "min": self.min, "max": self.max}
        if self.dimension != 1:
            d["dimension"] = self.dimension
        return d


@dataclass(frozen=True)
class SignalInput:
    """A signal input: a function of time over the horizon of the system,
    with values in [min, max]."""

    name: str
    min: float
    max: float

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": "signal", "min": self.min, "max": self.max}


@dataclass(frozen=True)
class Output:
    """An output of the system. Its values never leave [min, max]: a tool
    may use the bounds to scale the robustness."""

    name: str
    min: float
    max: float

    def to_dict(self) -> dict:
        return {"name": self.name, "min": self.min, "max": self.max}


# --- Parametrizations of signal inputs -----------------------------------------------------------------------------


def sample_times(horizon: float, sampling_period: float) -> np.ndarray:
    """0, sampling_period, ... up to horizon inclusive. A horizon that is a
    multiple of the sampling period up to floating point error keeps its last
    sample."""
    n = int(np.floor(horizon / sampling_period + _TIME_TOLERANCE)) + 1
    return sampling_period * np.arange(n)


@dataclass(frozen=True)
class PiecewiseConstant:
    """A signal that is constant on consecutive pieces of the given
    durations, starting at time 0: one control point (the value) per piece.
    A time exactly on the boundary of two pieces belongs to the later one."""

    durations: tuple

    def __post_init__(self):
        object.__setattr__(self, "durations", tuple(float(d) for d in self.durations))

    @classmethod
    def uniform(cls, pieces: int, horizon: float):
        """`pieces` pieces of equal duration over [0, horizon]."""
        return cls((horizon / pieces,) * pieces)

    @property
    def control_points(self) -> int:
        return len(self.durations)

    @property
    def duration(self) -> float:
        return float(sum(self.durations))

    def sample(self, values, times) -> np.ndarray:
        """The signal with the given control points at the given times."""
        values = np.asarray(values, dtype=float)
        if len(values) != self.control_points:
            raise ValueError(f"Expected {self.control_points} control points instead of {len(values)}.")
        times = np.asarray(times, dtype=float)
        ends = np.cumsum(self.durations)
        tolerance = _TIME_TOLERANCE * (times[1] - times[0] if len(times) > 1 else 1.0)
        pieces = np.minimum(np.searchsorted(ends, times + tolerance, side="right"), len(values) - 1)
        pieces[-1] = len(values) - 1
        return values[pieces]

    def to_dict(self) -> dict:
        return {"type": "piecewise_constant", "durations": list(self.durations)}


@dataclass(frozen=True)
class PiecewiseLinear:
    """A continuous signal, linear between control points placed at time 0
    and at the ends of consecutive pieces of the given durations: one more
    control point than pieces."""

    durations: tuple

    def __post_init__(self):
        object.__setattr__(self, "durations", tuple(float(d) for d in self.durations))

    @classmethod
    def uniform(cls, pieces: int, horizon: float):
        """`pieces` pieces of equal duration over [0, horizon] (pieces + 1 control points)."""
        return cls((horizon / pieces,) * pieces)

    @property
    def control_points(self) -> int:
        return len(self.durations) + 1

    @property
    def duration(self) -> float:
        return float(sum(self.durations))

    def sample(self, values, times) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if len(values) != self.control_points:
            raise ValueError(f"Expected {self.control_points} control points instead of {len(values)}.")
        knots = np.concatenate(([0.0], np.cumsum(self.durations)))
        return np.interp(np.asarray(times, dtype=float), knots, values)

    def to_dict(self) -> dict:
        return {"type": "piecewise_linear", "durations": list(self.durations)}


PARAMETRIZATIONS = {"piecewise_constant": PiecewiseConstant, "piecewise_linear": PiecewiseLinear}


def parametrization_from_dict(d: dict, horizon: float | None = None):
    """A parametrization from its dictionary form: {"type": ..., "durations":
    [...]} or, given the horizon, {"type": ..., "pieces": n} for n pieces of
    equal duration."""
    if d.get("type") not in PARAMETRIZATIONS:
        raise ValueError(f"Unknown parametrization type {d.get('type')!r}; known: {', '.join(PARAMETRIZATIONS)}.")
    cls = PARAMETRIZATIONS[d["type"]]
    if "durations" in d:
        return cls(tuple(d["durations"]))
    if "pieces" in d:
        if horizon is None:
            raise ValueError("A parametrization given by its number of pieces needs the horizon.")
        return cls.uniform(int(d["pieces"]), horizon)
    raise ValueError("A parametrization needs 'durations' or 'pieces'.")


# --- Systems and problems ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class System:
    """A system under test, described without reference to any tool.

    Attributes:
        name: Name of the system, e.g. "car".
        function: The Python function that computes the outputs (see the
            module documentation for its arguments and result).
        inputs: Parameters and SignalInputs, in a fixed order.
        outputs: Outputs, in a fixed order.
        horizon: Duration of the signals; None for a static system (no
            signals, scalar outputs).
        sampling_period: Time between the samples at which the function
            receives the signal inputs and returns the outputs.
        parametrization: The default parametrization of every signal input,
            by name: the instance-2 input space.
    """

    name: str
    function: types.FunctionType
    inputs: tuple
    outputs: tuple
    horizon: float | None = None
    sampling_period: float | None = None
    parametrization: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        names = [i.name for i in self.inputs] + [o.name for o in self.outputs]
        if len(set(names)) != len(names):
            raise ValueError(f"System {self.name}: input and output names must be unique.")
        if self.signal_inputs and self.horizon is None:
            raise ValueError(f"System {self.name}: a system with signal inputs needs a horizon.")
        if self.dynamic and self.sampling_period is None:
            raise ValueError(f"System {self.name}: a dynamic system needs a sampling period.")
        self.check_parametrization(self.parametrization)

    @property
    def dynamic(self) -> bool:
        """True if the outputs are signals over the horizon."""
        return self.horizon is not None

    @property
    def signal_inputs(self) -> tuple:
        return tuple(i for i in self.inputs if isinstance(i, SignalInput))

    def times(self) -> np.ndarray:
        """The times at which the function receives the signal inputs and returns the outputs."""
        if not self.dynamic:
            raise ValueError(f"System {self.name} is static: it has no times.")
        return sample_times(self.horizon, self.sampling_period)

    def check_parametrization(self, parametrization: dict) -> None:
        """Raises ValueError unless the parametrization covers exactly the
        signal inputs, each over the whole horizon."""
        names = {i.name for i in self.signal_inputs}
        if set(parametrization) != names:
            raise ValueError(f"System {self.name}: the parametrization must cover exactly the signal inputs "
                             f"{sorted(names)}, not {sorted(parametrization)}.")
        for name, p in parametrization.items():
            if abs(p.duration - self.horizon) > _TIME_TOLERANCE * max(1.0, self.horizon):
                raise ValueError(f"System {self.name}: the parametrization of {name} lasts {p.duration}, "
                                 f"not the horizon {self.horizon}.")

    def resolve_parametrization(self, override: dict | None = None) -> dict:
        """The default parametrization with some or all signal inputs
        replaced. A replacement is a parametrization object or its dictionary
        form (see parametrization_from_dict)."""
        result = dict(self.parametrization)
        for name, p in (override or {}).items():
            if name not in result:
                raise ValueError(f"System {self.name} has no signal input '{name}'.")
            result[name] = parametrization_from_dict(p, self.horizon) if isinstance(p, dict) else p
        self.check_parametrization(result)
        return result

    def input_dimension(self, parametrization: dict | None = None) -> int:
        """Number of real values a test generator chooses under the
        parametrization (the default if None)."""
        p = self.resolve_parametrization(parametrization)
        return sum(p[i.name].control_points if isinstance(i, SignalInput) else i.dimension for i in self.inputs)

    def signals(self, values: dict, parametrization: dict | None = None) -> dict:
        """The function's arguments for the given input values: control
        points of signal inputs become samples at times()."""
        p = self.resolve_parametrization(parametrization)
        args = {}
        for i in self.inputs:
            if isinstance(i, SignalInput):
                args[i.name] = p[i.name].sample(values[i.name], self.times())
            else:
                args[i.name] = values[i.name]
        return args

    def execute(self, values: dict, parametrization: dict | None = None) -> dict:
        """Outputs for the given input values (control points for signal
        inputs), by name."""
        return self.function(**self.signals(values, parametrization))

    def to_dict(self) -> dict:
        d = {"name": self.name, "inputs": [i.to_dict() for i in self.inputs],
             "outputs": [o.to_dict() for o in self.outputs]}
        if self.dynamic:
            d["horizon"] = self.horizon
            d["sampling_period"] = self.sampling_period
        if self.parametrization:
            d["parametrization"] = {name: p.to_dict() for name, p in self.parametrization.items()}
        return d


@dataclass(frozen=True)
class Problem:
    """A falsification problem: a system and an STL requirement.

    Attributes:
        id: Unique name of the problem, e.g. "sphere_d2".
        system: The System under test.
        requirement: The STL requirement that the test suite generator tries to falsify.
        counterexample: Input values (by input name) that falsify the
            requirement, under the default parametrization. A parameter takes
            a number or a list; a signal input takes its list of control points.
        landscape: One of LANDSCAPES.
        description: What makes the problem easy or hard.
        tags: Free labels for selecting problems.
    """

    id: str
    system: System
    requirement: str
    counterexample: dict
    landscape: str
    description: str = ""
    tags: tuple = field(default=())

    def __post_init__(self):
        if self.landscape not in LANDSCAPES:
            raise ValueError(f"Problem {self.id}: unknown landscape '{self.landscape}'.")
        if not isinstance(self.system, System):
            raise TypeError(f"Problem {self.id}: system must be a System.")

    @property
    def inputs(self) -> tuple:
        """The input space: names and ranges, without any parametrization (instance 1)."""
        return self.system.inputs

    @property
    def outputs(self) -> tuple:
        return self.system.outputs

    @property
    def parametrization(self) -> dict:
        """The default parametrization of the signal inputs (instance 2)."""
        return self.system.parametrization

    @property
    def input_dimension(self) -> int:
        """Number of real values the test suite generator chooses under the
        default parametrization (control points included)."""
        return self.system.input_dimension()

    @property
    def has_signal_input(self) -> bool:
        return bool(self.system.signal_inputs)

    def to_dict(self) -> dict:
        """A JSON-serializable description of the problem, for any tool."""
        return {"id": self.id, "requirement": self.requirement, "landscape": self.landscape,
                "description": self.description, "tags": list(self.tags), "system": self.system.to_dict(),
                "counterexample": _jsonable(self.counterexample)}


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
