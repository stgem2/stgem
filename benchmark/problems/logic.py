"""Discrete, stateful systems: counters, a sequence detector, timers.

Their outputs change in steps or only when a condition holds, so the
robustness is a staircase or a plateau. Falsifying them needs the input to
follow a pattern in time. All inputs are piecewise constant signals with
pieces of 1 s, sampled every 0.1 s.
"""

import numpy as np

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal

from benchmark.problem import Problem, signal

DT = 0.1
U12 = PiecewiseConstantSignal(piece_durations=[1] * 12, sampling_period=DT, min_value=0, max_value=1)
U15 = PiecewiseConstantSignal(piece_durations=[1] * 15, sampling_period=DT, min_value=0, max_value=10)
U20 = PiecewiseConstantSignal(piece_durations=[1] * 20, sampling_period=DT, min_value=0, max_value=1)


def pulse_counter(u: U12) -> FeatureVector(features=[Signal("count", min_value=0, max_value=12)]):
    """Counts the pulses of u: a pulse is u > 0.8 after u has been below 0.2
    (the counter starts armed)."""
    t, values = signal(U12, u)
    count = np.empty(len(values))
    n, armed = 0, True
    for i, x in enumerate(values):
        if armed and x > 0.8:
            n += 1
            armed = False
        elif x < 0.2:
            armed = True
        count[i] = n
    return [[t, count]]


def sequence_lock(u: U15) -> FeatureVector(features=[Signal("stage", min_value=0, max_value=4)]):
    """A lock that opens when u visits 7, 2, 5 and 8 (each within 0.15) in
    this order. Other values in between are ignored, but u above 9 resets it."""
    t, values = signal(U15, u)
    targets = (7.0, 2.0, 5.0, 8.0)
    stage = np.empty(len(values))
    s = 0
    for i, x in enumerate(values):
        if x > 9:
            s = 0
        elif s < 4 and abs(x - targets[s]) < 0.15:
            s += 1
        stage[i] = s
    return [[t, stage]]


def debounce(u: U12) -> FeatureVector(features=[Signal("timer", min_value=0, max_value=12)]):
    """How long u has been above 0.9 without interruption (an alarm timer)."""
    t, values = signal(U12, u)
    timer = np.empty(len(values))
    time_above = 0.0
    for i, x in enumerate(values):
        time_above = time_above + DT if x > 0.9 else 0.0
        timer[i] = time_above
    return [[t, timer]]


def bucket(u: U20) -> FeatureVector(features=[Signal("level", min_value=0, max_value=20)]):
    """A bucket that fills at rate u - 0.3 (never below 0) and empties at
    once when u drops below 0.1."""
    t, values = signal(U20, u)
    level = np.empty(len(values))
    b = 0.0
    for i, x in enumerate(values):
        b = 0.0 if x < 0.1 else max(0.0, b + DT * (x - 0.3))
        level[i] = b
    return [[t, level]]


PROBLEMS = [
    Problem("pulse_counter", pulse_counter, "always[0,12] count < 4.5",
            counterexample={"u": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0]}, landscape="staircase",
            description="Five pulses, each followed by a low value, within 12 s."),
    Problem("sequence_lock", sequence_lock, "always[0,15] stage < 3.5",
            counterexample={"u": [7, 2, 5, 8] + [0] * 11}, landscape="staircase",
            description="Visit four levels in order. The robustness counts the stages reached so far."),
    Problem("debounce", debounce, "always[0,12] timer < 3.5",
            counterexample={"u": [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]}, landscape="plateau",
            description="Keep u above 0.9 for 3.5 s: the timer is 0 unless u is already high."),
    Problem("bucket", bucket, "always[0,20] level < 8",
            counterexample={"u": [1] * 20}, landscape="deceptive",
            description="Fill the bucket: high inputs fill it, but any input below 0.1 empties it."),
]
