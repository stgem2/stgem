"""Static functions with many local minima.

The robustness is informative locally, but a search that follows it can get
stuck in a local minimum that does not falsify the requirement.
"""

import math

import numpy as np

from stgem.features import Real, RealVector

from benchmark.problem import Problem

SHIFT6 = np.array([1.1, -0.7, 2.3, -1.9, 0.4, 3.2])


def sines_d3(x1: Real(min_value=0, max_value=2 * math.pi),
             x2: Real(min_value=0, max_value=2 * math.pi),
             x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real("result", min_value=-10, max_value=610):  # noqa: F821
    """The function of stgem's demo (demo/demo1.py). Its minimum -3 is where
    the three sines are all 1; the sines have 1, 2 and 3 periods."""
    return 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))


def wave_d1(x: Real(min_value=0, max_value=10)) -> Real("y", min_value=0, max_value=2.5):
    """A gentle bowl with ripples (local minima every 0.25) and a narrow
    funnel at x = 7.3, the only place where y is near 0."""
    d = x - 7.3
    return float(0.8 * (1 - math.exp(-d ** 2 / 0.0225)) + 0.15 * (1 - math.cos(25 * d)) + 0.02 * d ** 2)


def rastrigin_d2(x1: Real(min_value=-5.12, max_value=5.12),
                 x2: Real(min_value=-5.12, max_value=5.12)) \
        -> Real("y", min_value=0, max_value=120):
    """Rastrigin's function, shifted so that its global minimum 0 is at
    (1.1, -0.7). It has about 100 local minima."""
    z = np.array([x1 - 1.1, x2 + 0.7])
    return float(20 + np.sum(z ** 2 - 10 * np.cos(2 * np.pi * z)))


def rastrigin_d6(x: RealVector(6, min_value=-5.12, max_value=5.12)) -> Real("y", min_value=0, max_value=500):
    """Shifted Rastrigin's function in 6 dimensions: about 10^6 local minima."""
    z = np.asarray(x) - SHIFT6
    return float(60 + np.sum(z ** 2 - 10 * np.cos(2 * np.pi * z)))


def ackley_d4(x: RealVector(4, min_value=-5, max_value=5)) -> Real("y", min_value=0, max_value=20):
    """Ackley's function, shifted so that its minimum 0 is at SHIFT6[:4]. The
    landscape is nearly flat and bumpy far from the minimum and drops sharply
    near it."""
    z = np.asarray(x) - SHIFT6[:4]
    return float(-20 * np.exp(-0.2 * np.sqrt(np.mean(z ** 2)))
                 - np.exp(np.mean(np.cos(2 * np.pi * z))) + 20 + math.e)


def himmelblau_d2(x1: Real(min_value=-5, max_value=5),
                  x2: Real(min_value=-5, max_value=5)) \
        -> Real("y", min_value=0, max_value=1000):
    """Himmelblau's function: four separate global minima with value 0."""
    return float((x1 ** 2 + x2 - 11) ** 2 + (x1 + x2 ** 2 - 7) ** 2)


def styblinski_tang_d4(x: RealVector(4, min_value=-5, max_value=5)) -> Real("y", min_value=-160, max_value=1000):
    """Styblinski-Tang function: 2^4 = 16 local minima at the corners of a
    hypercube; the global minimum -156.66 is at (-2.90, ..., -2.90)."""
    x = np.asarray(x)
    return float(0.5 * np.sum(x ** 4 - 16 * x ** 2 + 5 * x))


def schwefel_d3(x: RealVector(3, min_value=-500, max_value=500)) -> Real("y", min_value=0, max_value=2600):
    """Schwefel's function. The global minimum 0 is at (420.97, 420.97,
    420.97), near a corner and far from the next-best local minima."""
    x = np.asarray(x)
    return float(418.9829 * 3 - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


PROBLEMS = [
    Problem("sines_d3", sines_d3, "result > 0",
            counterexample={"x1": math.pi / 2, "x2": math.pi / 4, "x3": math.pi / 6}, landscape="multimodal",
            description="stgem's demo problem: 2 x 3 local maxima of the sum of sines; the minimum is -3."),
    Problem("wave_d1", wave_d1, "y > 0.01",
            counterexample={"x": 7.3}, landscape="multimodal",
            description="1-D: 40 local minima; the falsifying funnel is 0.024 wide."),
    Problem("rastrigin_d2", rastrigin_d2, "y > 1",
            counterexample={"x1": 1.1, "x2": -0.7}, landscape="multimodal",
            description="2-D Rastrigin: a regular grid of local minima around a global bowl."),
    Problem("rastrigin_d6", rastrigin_d6, "y > 8",
            counterexample={"x": SHIFT6.tolist()}, landscape="multimodal",
            description="6-D Rastrigin: local minima everywhere, the global trend still helps."),
    Problem("ackley_d4", ackley_d4, "y > 2.5",
            counterexample={"x": SHIFT6[:4].tolist()}, landscape="multimodal",
            description="Nearly flat, bumpy outer region; sharp funnel near the minimum."),
    Problem("himmelblau_d2", himmelblau_d2, "y > 2",
            counterexample={"x1": 3.0, "x2": 2.0}, landscape="multimodal",
            description="Four separate falsifying regions."),
    Problem("styblinski_tang_d4", styblinski_tang_d4, "y > -145",
            counterexample={"x": [-2.903534] * 4}, landscape="multimodal",
            description="16 local minima; only the one at the far corner falsifies."),
    Problem("schwefel_d3", schwefel_d3, "y > 120",
            counterexample={"x": [420.9687] * 3}, landscape="multimodal",
            description="The second-best minima are far from the best one: misleading."),
]
