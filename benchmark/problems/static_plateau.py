"""Static functions whose robustness gives little information.

On a plateau the robustness is the same for most inputs, so a learning
algorithm has nothing to learn from until it hits the falsifying region by
chance. On a staircase the robustness changes in coarse steps. These problems
check that an algorithm does not do much worse than random search when the
robustness does not help, and how well it uses coarse information.
"""

import numpy as np

from stgem.features import Real, RealVector

from benchmark.problem import Problem

T4 = np.array([0.23, 0.71, 0.58, 0.12])
LOCK = np.array([0.81, 0.27, 0.64, 0.12, 0.93, 0.46])


def needle_d4(x: RealVector(4, min_value=0, max_value=1)) -> Real("y", min_value=0, max_value=1):
    """1 minus a Gaussian bump of width 0.08 at T4."""
    d2 = np.sum((np.asarray(x) - T4) ** 2)
    return float(1 - np.exp(-d2 / (2 * 0.08 ** 2)))


def hole_d3(x1: Real(min_value=0, max_value=1),
            x2: Real(min_value=0, max_value=1),
            x3: Real(min_value=0, max_value=1)) \
        -> Real("y", min_value=-1, max_value=1):
    """y is 1 everywhere except in a cube of side 0.12 at (0.66, 0.29, 0.47),
    where it is -1. No algorithm can beat random search here."""
    inside = abs(x1 - 0.66) < 0.06 and abs(x2 - 0.29) < 0.06 and abs(x3 - 0.47) < 0.06
    return -1.0 if inside else 1.0


def staircase_d3(x1: Real(min_value=-1, max_value=1),
                 x2: Real(min_value=-1, max_value=1),
                 x3: Real(min_value=-1, max_value=1)) \
        -> Real("level", min_value=0, max_value=25):
    """The distance from (0.4, -0.3, 0.1) rounded up to the next multiple of
    0.1: the robustness changes in steps."""
    d = np.sqrt((x1 - 0.4) ** 2 + (x2 + 0.3) ** 2 + (x3 - 0.1) ** 2)
    return float(np.ceil(10 * d))


def lock_d6(x: RealVector(6, min_value=0, max_value=1)) -> Real("wrong", min_value=0, max_value=6):
    """A combination lock: the number of inputs farther than 0.15 from their
    target LOCK. Each input can be found separately, but the robustness only
    changes when one enters or leaves its window."""
    return float(np.sum(np.abs(np.asarray(x) - LOCK) > 0.15))


def gated_d5(x: RealVector(5, min_value=0, max_value=1)) -> Real("y", min_value=0, max_value=2):
    """A smooth bowl in the first two inputs, which only counts when the other
    three inputs are all above 0.6 (the gate). Outside the gate y is 2, and
    the gate gives no gradient."""
    x = np.asarray(x)
    if np.all(x[2:] > 0.6):
        return float(np.hypot(x[0] - 0.3, x[1] - 0.7))
    return 2.0


PROBLEMS = [
    Problem("needle_d4", needle_d4, "y > 0.5",
            counterexample={"x": T4.tolist()}, landscape="plateau",
            description="Narrow bump in 4-D."),
    Problem("hole_d3", hole_d3, "y > 0",
            counterexample={"x1": 0.66, "x2": 0.29, "x3": 0.47}, landscape="plateau",
            description="No information at all: the robustness is constant outside the falsifying cube."),
    Problem("staircase_d3", staircase_d3, "level > 1.5",
            counterexample={"x1": 0.4, "x2": -0.3, "x3": 0.1}, landscape="staircase",
            description="Distance to a target in steps of 0.1."),
    Problem("lock_d6", lock_d6, "wrong > 0.5",
            counterexample={"x": LOCK.tolist()}, landscape="staircase",
            description="Combination lock: 6 windows of width 0.3, robustness counts the wrong ones."),
    Problem("gated_d5", gated_d5, "y > 0.1",
            counterexample={"x": [0.3, 0.7, 0.8, 0.8, 0.8]}, landscape="plateau",
            description="Smooth in 2 inputs, but only inside a gate on the other 3 inputs that has no gradient."),
]
