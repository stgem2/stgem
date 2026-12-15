"""A magnetic levitation system under a neural network controller, in the
spirit of the NN benchmark of ARCH-COMP.

A ball hangs below an electromagnet. Its distance y from the magnet follows

    y'' = 9.81 - 39.24 i^2 / y^2 - 0.5 y'

for a coil current i in [0, 2.5]: the magnet pulls harder the closer the
ball is, so the plant is unstable. The current follows its command with a lag
of 0.09 s (the inductance of the coil). The controller is a small neural
network (12 tanh units) trained to imitate a saturated PD law with
feedforward; every 0.02 s it gets the reference r, the distance y and the
speed y' and returns the current command. The lag of the coil, which the
network does not know about, makes some large reference steps settle slowly
or oscillate. The ball starts at rest at the first reference value; the
distance stays in [0.2, 6] (the ball is caught there).

Input: the reference r in [1, 3], a piecewise constant signal with 8 pieces
of 5 s over 40 s (8 values). Output: the distance y.
"""

import numpy as np

from benchmark.falsipy.problem import Output, PiecewiseConstant, Problem, SignalInput, System

DT = 0.02
HORIZON = 40
I_MAX = 2.5
COIL_TAU = 0.09
Y_MIN, Y_MAX = 0.2, 6.0

# The network: command = clip(W2 tanh(W1 [r - 2, y - 2, y' / 2] + B1) + B2, 0, I_MAX).
W1 = np.array([[0.4902, -0.7767, -0.3821], [0.8666, -0.3454, -0.1816], [-0.4695, 0.7591, 0.3194],
               [1.7223, -2.6104, -1.0541], [1.3634, -2.0527, -0.8225], [0.9018, -1.3934, -0.5854],
               [1.1677, -1.7996, -0.773], [2.7636, -4.1816, -1.6917], [-3.3795, 5.0914, 2.0413],
               [1.2252, -1.906, -0.7636], [0.0757, -0.1791, -0.1356], [-1.9355, 2.9381, 1.1943]])
B1 = np.array([0.269, -0.0207, -0.3604, -1.3989, -0.3332, 0.3046, 1.2662, 3.4756, 2.6979, 1.3758, -0.1574, -1.3095])
W2 = np.array([-0.3672, 0.0052, 0.2846, 0.5645, -1.1431, 0.7336, 0.4486, -0.4885, 0.354, 0.2287, 0.1084, 0.6933])
B2 = 1.2818


def controller(r, y, v):
    hidden = np.tanh(W1 @ np.array([r - 2, y - 2, v / 2]) + B1)
    return min(I_MAX, max(0.0, float(W2 @ hidden) + B2))


def simulate(ref, substeps=4):
    n = len(ref)
    position = np.empty(n)
    y, v = float(ref[0]), 0.0
    i = float(ref[0]) / 2
    h = DT / substeps
    for k in range(n):
        position[k] = y
        # The controller samples every DT (a digital controller); the coil
        # current follows its command with a lag.
        command = controller(ref[k], y, v)
        for _ in range(substeps):
            i += h * (command - i) / COIL_TAU
            a = 9.81 - 39.24 * i ** 2 / y ** 2 - 0.5 * v
            v += h * a
            y += h * v
            if y < Y_MIN or y > Y_MAX:
                y = min(Y_MAX, max(Y_MIN, y))
                v = 0.0
    return position


def maglev(r):
    return {"y": simulate(r)}


MAGLEV = System("maglev", maglev, [SignalInput("r", 1, 3)], [Output("y", 0, 6.5)], horizon=HORIZON, sampling_period=DT,
                parametrization={"r": PiecewiseConstant.uniform(8, HORIZON)})

# The tracking error is small: within 0.005 + 0.03 |r| of the reference.
CLOSE = "|y - r| <= 0.005 + 0.03 * |r|"

PROBLEMS = [
    Problem("maglev_settle", MAGLEV, f"always[1,37] (not ({CLOSE}) -> eventually[0,2] always[0,1] {CLOSE})",
            counterexample={"r": [1.5434, 1.6423, 2.8508, 1.003, 2.999, 2.2334, 1.3793, 1.2903]},
            landscape="multimodal", tags=("archcomplike",),
            description="Like ARCH-COMP NN: whenever the ball is off the reference, it must be back and stay "
                        "for 1 s within 2 s. Only some large steps excite the slow, oscillating settling caused "
                        "by the lag of the coil current."),
    Problem("maglev_overshoot", MAGLEV, "always[0,40] y < 3.36",
            counterexample={"r": [1.8533, 1.8266, 2.6761, 2.4603, 1.0641, 1.0105, 2.9999, 1.8919]},
            landscape="smooth", tags=("archcomplike",),
            description="Drop the ball below 3.36 when the reference is at most 3: a large step away from "
                        "the magnet overshoots, and how much depends on the state at the step."),
]
