"""Speed control of a DC motor by a PI controller with a saturated voltage.

Motor speed w (rad/s): dw/dt = 10 V - 1.1 w - 100 L, where V is the voltage
and L the load torque. The controller is V = 0.5 e + 2 int(e) with the error
e = r - w; V is limited to [-12, 12] V. The integrator has no anti-windup:
after a large step of the reference the integral winds up during the
saturation and the speed overshoots.

Inputs: reference r in [0, 100] rad/s and load L in [0, 0.05], piecewise
constant signals with 5 pieces of 2 s over 10 s (10 values). Outputs: speed
w and voltage V.
"""

import numpy as np

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal

from benchmark.problem import Problem, signal

DT = 0.05
REF = PiecewiseConstantSignal(piece_durations=[2] * 5, sampling_period=DT, min_value=0, max_value=100)
LOAD = PiecewiseConstantSignal(piece_durations=[2] * 5, sampling_period=DT, min_value=0, max_value=0.05)

KP, KI, V_MAX = 0.5, 2.0, 12.0


def simulate(ref, load, substeps=5):
    n = len(ref)
    speed = np.empty(n)
    voltage = np.empty(n)
    w, integral = 0.0, 0.0
    h = DT / substeps
    for i in range(n):
        speed[i] = w
        voltage[i] = min(V_MAX, max(-V_MAX, KP * (ref[i] - w) + KI * integral))
        for _ in range(substeps):
            e = ref[i] - w
            v = min(V_MAX, max(-V_MAX, KP * e + KI * integral))
            integral += h * e
            w += h * (10 * v - 1.1 * w - 100 * load[i])
    return speed, voltage


def motor(r: REF, load: LOAD) \
        -> FeatureVector(features=[Signal("w", min_value=-50, max_value=150),
                                   Signal("V", min_value=-12, max_value=12)]):
    t, ref_values = signal(REF, r)
    _, load_values = signal(LOAD, load)
    speed, voltage = simulate(ref_values, load_values)
    return [[t, speed], [t, voltage]]


PROBLEMS = [
    Problem("motor_overshoot", motor, "always[0,10] w < 108.8",
            counterexample={"r": [100] * 5, "load": [0.0] * 5}, landscape="smooth",
            description="Overshoot above 108.8 rad/s: needs the largest reference and no load for most of the time."),
    Problem("motor_reverse", motor, "always[0,10] w > -36",
            counterexample={"r": [32.1, 44.0, 88.7, 99.8, 0.1], "load": [0.01, 0.0189, 0.0256, 0.0013, 0.0121]},
            landscape="smooth",
            description="Make the motor run backwards: the integrator must wind up for long before a large "
                        "step down, which then overshoots below 0."),
    Problem("motor_settle", motor, "always[0,7] (|r - w| > 10 -> eventually[0,3] |r - w| < 10)",
            counterexample={"r": [100.0, 86.8, 88.0, 6.0, 99.9], "load": [0.0489, 0.0129, 0.0378, 0.0497, 0.0156]},
            landscape="multimodal",
            description="Keep the tracking error above 10 rad/s for 3 s after it first exceeds 10."),
]
