# Shaping input signals

A test generator searches a box: every input is packed into $[-1, 1]^d$ and every
point of that box is a valid test. Instead of rejecting tests after they have
been generated (a search-space constraint), you can often restrict the shape
of an input signal by choosing **how the signal is represented**. Every
generator (random, OGAN, WOGAN, BO, ...) then produces only signals of that
shape, nothing is rejected, and no constraint machinery is needed.

This note shows two ways to do it:

1. `BoundedPiecewiseConstantSignal`: a piecewise constant signal with a
   separate range for each piece.
2. Your own subclass of `SignalRepresentation` that maps a few search
   parameters to a signal. Use the `PerPointRanges` mixin to give each
   parameter its own range.

The examples use the valve command of a dosing system. The valve is constant on
each of 10 intervals of 10 s and lies between 0 and 100 %. The requirement is
checked from t = 22 s, and the system is suspected to fail after a large
drop in the valve opening.

## Per-piece ranges: `BoundedPiecewiseConstantSignal`

`min_value` and `max_value` are either scalars (same as
`PiecewiseConstantSignal`) or one value per piece. Each piece is packed
relative to its own range.

```python
from stgem.features import BoundedPiecewiseConstantSignal

# Any valve profile, as before.
valve = BoundedPiecewiseConstantSignal([10] * 10, sampling_period=0.1, name="VALVE",
                                       min_value=0, max_value=100)

# A drop at t = 20 s: piece 2 is high (60..100 %), piece 3 is low (0..10 %),
# the other pieces are free.
valve = BoundedPiecewiseConstantSignal([10] * 10, sampling_period=0.1, name="VALVE",
                                       min_value=[0, 60, 0] + [0] * 7,
                                       max_value=[100, 100, 10] + [100] * 7)
```

Other things a box per piece can express:

- **Fixed pieces**: `min == max` fixes a piece. It stays a search dimension
  (it packs to 0) but has no effect.
- **Envelopes that change in time**: a limit that tightens or loosens over
  the run, or a warm-up period with a small range.
- **A region of interest**: wide ranges where you expect trouble and narrow
  ones elsewhere.

`range`, `_min_value` and `_max_value` hold the **envelope**, the smallest
minimum and the largest maximum. Code that needs one range per signal (STL
robustness scaling, plotting, the GLLMPro interface description) uses the
envelope. The per-piece ranges are available as `min_values`, `max_values`
and `point_ranges`.

## Your own representation: subclass `SignalRepresentation`

A box per piece cannot express a relation between pieces, such as "a drop of
at least 50 % *somewhere* after 20 s". In the piecewise representation that
is a union of 8 boxes, one per boundary. With different search parameters it
is a single box. Subclass `SignalRepresentation`, choose the parameters, and
build the signal from them in `synthesize_signal`:

```python
import numpy as np
from stgem.features import PerPointRanges, SignalRepresentation


class StepSignal(PerPointRanges, SignalRepresentation):
    """A step from `before` to `after` at time `t_step`, snapped to a multiple
    of `grid`. Search parameters: [t_step, before, after]."""

    def __init__(self, duration, grid, t_step, before, after, sampling_period=1, name=""):
        super().__init__(N_control_points=3, sampling_period=sampling_period, name=name)
        self._set_per_point_ranges([t_step[0], before[0], after[0]],
                                   [t_step[1], before[1], after[1]])
        self._duration, self._grid = duration, grid

    def synthesize_signal(self):
        t_step, before, after = self._value
        t_step = self._grid * round(t_step / self._grid)
        n = int(round(self._duration / self._sampling_period)) + 1
        t = self._sampling_period * np.arange(n)
        return [t, np.where(t < t_step - 1e-9, before, after)]


# A drop from 60..100 % to 0..10 % at one of the boundaries 20, 30, ..., 90 s.
valve = StepSignal(100, 10, t_step=(20, 90), before=(60, 100), after=(0, 10),
                   sampling_period=0.1, name="VALVE")
```

A second example restricts how fast the signal can change. It searches a
first value and the change at each later piece, and bounding the changes
bounds the slew rate. It reuses `PiecewiseConstantSignal` to build the
signal:

```python
from stgem.features import PiecewiseConstantSignal


class IncrementSignal(PerPointRanges, SignalRepresentation):
    """Piecewise constant signal given by a first value and the change at each
    later piece, clipped to [lo, hi]."""

    def __init__(self, piece_durations, first, change, lo, hi, sampling_period=1, name=""):
        n = len(piece_durations)
        super().__init__(N_control_points=n, sampling_period=sampling_period, name=name)
        self._set_per_point_ranges([first[0]] + [change[0]] * (n - 1),
                                   [first[1]] + [change[1]] * (n - 1))
        self._pieces = PiecewiseConstantSignal(piece_durations, sampling_period=sampling_period,
                                               min_value=lo, max_value=hi)
        self._lo, self._hi = lo, hi

    def synthesize_signal(self):
        levels = np.clip(np.cumsum(self._value), self._lo, self._hi)
        self._pieces.set(levels)
        return self._pieces.synthesize_signal()


# Changes of at most 15 % per 10 s piece.
valve = IncrementSignal([10] * 10, first=(0, 100), change=(-15, 15), lo=0, hi=100,
                        sampling_period=0.1, name="VALVE")
```

Other representations follow the same pattern: a pulse (start, width,
height), a ramp (start, slope), a sum of a few sinusoids (amplitude,
frequency, phase), or a step between two pieces of a fixed schedule.

## Rules for representations

- **Produce only admissible inputs.** The representation, not the generator,
  guarantees that a test is valid. `StepSignal` snaps the step to the 10 s
  grid because the valve may only change at the start of an interval. A step
  at 23.7 s would be an input that the requirement does not cover.
- **Have the SUT read the synthesized signal.** In
  `from_ifv_to_testinput`, use `feature.synthesize_signal()`, not the
  control points: for a custom representation the control points are search
  parameters, not signal values. The STL monitor already synthesizes
  `SignalRepresentation` inputs.
- **Give every parameter a sensible range.** Without `PerPointRanges`, all
  parameters share one range, which rarely fits parameters of different kinds
  such as a time and a level.
- **Many parameter vectors may map to one signal** (the snapped step time, the
  clipping in `IncrementSignal`). That is harmless, but flat regions of the
  objective make the search slower: keep them small.
- **A restricted search says nothing about the inputs it excludes.** Use
  restrictions to find counterexamples faster. If a restricted search finds
  nothing, report that together with the restriction, never as "the
  requirement holds".

## Example results

BO falsifying the dosing requirement (`always[22,100] (|RATIO - 40| < 1.24)`)
with each valve representation; the pump frequency is free in 45..55 Hz.
Budget 150, 5 seeds; the default exploration is 20 % (30 random tests), so
the counts mainly reflect that phase. Give `resources_for_exploration` an int,
such as `5`, for a fixed number of random tests.

| Valve representation | Found | Simulations | Counterexamples |
|---|---|---|---|
| `PiecewiseConstantSignal` 0..100 | 5/5 | 31-34 | various profiles, 47-55 Hz |
| `BoundedPiecewiseConstantSignal`, drop at 20 s | 5/5 | 23-34 | the drop at 20 s, 52-55 Hz |
| `StepSignal`, drop after 20 s | 5/5 | 31 | 60 % → 0 % at 20 s or 90 s, 55 Hz |
| `IncrementSignal`, ±15 % per piece | 0/5 | 150 | none |

`StepSignal` gives the simplest explanation of the failure: the valve is
held at 60 % and drops to 0 % at 55 Hz. With slow valve changes
(`IncrementSignal`) no counterexample was found. That supports the "large
drop" hypothesis, but it does not prove that slow changes are safe.
