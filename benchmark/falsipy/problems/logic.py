"""Discrete, stateful systems: counters, a sequence detector, timers.

Their outputs change in steps or only when a condition holds, so the
robustness is a staircase or a plateau. Falsifying them needs the input to
follow a pattern in time. All inputs are piecewise constant signals with
pieces of 1 s, sampled every 0.1 s.
"""

import numpy as np

from benchmark.falsipy.problem import Output, PiecewiseConstant, Problem, SignalInput, System

DT = 0.1


def pulse_counter(u):
    """Counts the pulses of u: a pulse is u > 0.8 after u has been below 0.2
    (the counter starts armed)."""
    values = u
    count = np.empty(len(values))
    n, armed = 0, True
    for i, x in enumerate(values):
        if armed and x > 0.8:
            n += 1
            armed = False
        elif x < 0.2:
            armed = True
        count[i] = n
    return {"count": count}


def sequence_lock(u):
    """A lock that opens when u visits 7, 2, 5 and 8 (each within 0.15) in
    this order. Other values in between are ignored, but u above 9 resets it."""
    values = u
    targets = (7.0, 2.0, 5.0, 8.0)
    stage = np.empty(len(values))
    s = 0
    for i, x in enumerate(values):
        if x > 9:
            s = 0
        elif s < 4 and abs(x - targets[s]) < 0.15:
            s += 1
        stage[i] = s
    return {"stage": stage}


def debounce(u):
    """How long u has been above 0.9 without interruption (an alarm timer):
    0 at the first sample above 0.9, so at most the horizon."""
    values = u
    timer = np.empty(len(values))
    time_above = 0.0
    for i, x in enumerate(values):
        if x <= 0.9:
            time_above = 0.0
        elif i > 0 and values[i - 1] > 0.9:
            time_above += DT
        timer[i] = time_above
    return {"timer": timer}


def bucket(u):
    """A bucket that fills at rate u - 0.3 (never below 0) and empties at
    once when u drops below 0.1."""
    values = u
    level = np.empty(len(values))
    b = 0.0
    for i, x in enumerate(values):
        b = 0.0 if x < 0.1 else max(0.0, b + DT * (x - 0.3))
        level[i] = b
    return {"level": level}


def _system(function, output, maximum, horizon, u_max=1):
    """A system with one signal input u in [0, u_max], pieces of 1 s, and one output."""
    return System(function.__name__, function, [SignalInput("u", 0, u_max)], [Output(output, 0, maximum)],
                  horizon=horizon, sampling_period=DT,
                  parametrization={"u": PiecewiseConstant.uniform(horizon, horizon)})


PULSE_COUNTER = _system(pulse_counter, "count", 12, 12)
SEQUENCE_LOCK = _system(sequence_lock, "stage", 4, 15, u_max=10)
DEBOUNCE = _system(debounce, "timer", 12, 12)
BUCKET = _system(bucket, "level", 20, 20)


PROBLEMS = [
    Problem("pulse_counter", PULSE_COUNTER, "always[0,12] count < 4.5",
            counterexample={"u": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0]}, landscape="staircase",
            description="Five pulses, each followed by a low value, within 12 s."),
    Problem("sequence_lock", SEQUENCE_LOCK, "always[0,15] stage < 3.5",
            counterexample={"u": [7, 2, 5, 8] + [0] * 11}, landscape="staircase",
            description="Visit four levels in order. The robustness counts the stages reached so far."),
    Problem("debounce", DEBOUNCE, "always[0,12] timer < 3.5",
            counterexample={"u": [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]}, landscape="plateau",
            description="Keep u above 0.9 for 3.5 s: the timer is 0 unless u is already high."),
    Problem("bucket", BUCKET, "always[0,20] level < 8",
            counterexample={"u": [1] * 20}, landscape="deceptive",
            description="Fill the bucket: high inputs fill it, but any input below 0.1 empties it."),
]
