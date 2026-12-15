"""Static functions with many local minima.

The robustness is informative locally, but a search that follows it can get
stuck in a local minimum that does not falsify the requirement.
"""

import math

import numpy as np

from benchmark.falsipy.problem import Output, Parameter, Problem, System

SHIFT6 = np.array([1.1, -0.7, 2.3, -1.9, 0.4, 3.2])


def sines_d3(x1, x2, x3):
    """The function of stgem's demo (demo/demo1.py). Its minimum -3 is where
    the three sines are all 1; the sines have 1, 2 and 3 periods."""
    return {"result": 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))}


def wave_d1(x):
    """A gentle bowl with ripples (local minima every 0.25) and a narrow
    funnel at x = 7.3, the only place where y is near 0."""
    d = x - 7.3
    return {"y": float(0.8 * (1 - math.exp(-d ** 2 / 0.0225)) + 0.15 * (1 - math.cos(25 * d)) + 0.02 * d ** 2)}


def rastrigin_d2(x1, x2):
    """Rastrigin's function, shifted so that its global minimum 0 is at
    (1.1, -0.7). It has about 100 local minima."""
    z = np.array([x1 - 1.1, x2 + 0.7])
    return {"y": float(20 + np.sum(z ** 2 - 10 * np.cos(2 * np.pi * z)))}


def rastrigin_d6(x):
    """Shifted Rastrigin's function in 6 dimensions: about 10^6 local minima."""
    z = np.asarray(x) - SHIFT6
    return {"y": float(60 + np.sum(z ** 2 - 10 * np.cos(2 * np.pi * z)))}


def ackley_d4(x):
    """Ackley's function, shifted so that its minimum 0 is at SHIFT6[:4]. The
    landscape is nearly flat and bumpy far from the minimum and drops sharply
    near it."""
    z = np.asarray(x) - SHIFT6[:4]
    return {"y": float(-20 * np.exp(-0.2 * np.sqrt(np.mean(z ** 2)))
                       - np.exp(np.mean(np.cos(2 * np.pi * z))) + 20 + math.e)}


def himmelblau_d2(x1, x2):
    """Himmelblau's function: four separate global minima with value 0."""
    return {"y": float((x1 ** 2 + x2 - 11) ** 2 + (x1 + x2 ** 2 - 7) ** 2)}


def styblinski_tang_d4(x):
    """Styblinski-Tang function: 2^4 = 16 local minima at the corners of a
    hypercube; the global minimum -156.66 is at (-2.90, ..., -2.90)."""
    x = np.asarray(x)
    return {"y": float(0.5 * np.sum(x ** 4 - 16 * x ** 2 + 5 * x))}


def schwefel_d3(x):
    """Schwefel's function. The global minimum 0 is at (420.97, 420.97,
    420.97), near a corner and far from the next-best local minima."""
    x = np.asarray(x)
    return {"y": float(418.9829 * 3 - np.sum(x * np.sin(np.sqrt(np.abs(x)))))}


SINES_D3 = System("sines_d3", sines_d3, [Parameter(n, 0, 2 * math.pi) for n in ("x1", "x2", "x3")],
                  [Output("result", -10, 610)])
WAVE_D1 = System("wave_d1", wave_d1, [Parameter("x", 0, 10)], [Output("y", 0, 2.5)])
RASTRIGIN_D2 = System("rastrigin_d2", rastrigin_d2, [Parameter("x1", -5.12, 5.12), Parameter("x2", -5.12, 5.12)],
                      [Output("y", 0, 120)])
RASTRIGIN_D6 = System("rastrigin_d6", rastrigin_d6, [Parameter("x", -5.12, 5.12, dimension=6)],
                      [Output("y", 0, 500)])
ACKLEY_D4 = System("ackley_d4", ackley_d4, [Parameter("x", -5, 5, dimension=4)], [Output("y", 0, 20)])
HIMMELBLAU_D2 = System("himmelblau_d2", himmelblau_d2, [Parameter("x1", -5, 5), Parameter("x2", -5, 5)],
                       [Output("y", 0, 1000)])
STYBLINSKI_TANG_D4 = System("styblinski_tang_d4", styblinski_tang_d4, [Parameter("x", -5, 5, dimension=4)],
                            [Output("y", -160, 1000)])
SCHWEFEL_D3 = System("schwefel_d3", schwefel_d3, [Parameter("x", -500, 500, dimension=3)], [Output("y", 0, 2600)])

PROBLEMS = [
    Problem("sines_d3", SINES_D3, "result > 0",
            counterexample={"x1": math.pi / 2, "x2": math.pi / 4, "x3": math.pi / 6}, landscape="multimodal",
            description="stgem's demo problem: 2 x 3 local maxima of the sum of sines; the minimum is -3."),
    Problem("wave_d1", WAVE_D1, "y > 0.01",
            counterexample={"x": 7.3}, landscape="multimodal",
            description="1-D: 40 local minima; the falsifying funnel is 0.024 wide."),
    Problem("rastrigin_d2", RASTRIGIN_D2, "y > 1",
            counterexample={"x1": 1.1, "x2": -0.7}, landscape="multimodal",
            description="2-D Rastrigin: a regular grid of local minima around a global bowl."),
    Problem("rastrigin_d6", RASTRIGIN_D6, "y > 8",
            counterexample={"x": SHIFT6.tolist()}, landscape="multimodal",
            description="6-D Rastrigin: local minima everywhere, the global trend still helps."),
    Problem("ackley_d4", ACKLEY_D4, "y > 2.5",
            counterexample={"x": SHIFT6[:4].tolist()}, landscape="multimodal",
            description="Nearly flat, bumpy outer region; sharp funnel near the minimum."),
    Problem("himmelblau_d2", HIMMELBLAU_D2, "y > 2",
            counterexample={"x1": 3.0, "x2": 2.0}, landscape="multimodal",
            description="Four separate falsifying regions."),
    Problem("styblinski_tang_d4", STYBLINSKI_TANG_D4, "y > -145",
            counterexample={"x": [-2.903534] * 4}, landscape="multimodal",
            description="16 local minima; only the one at the far corner falsifies."),
    Problem("schwefel_d3", SCHWEFEL_D3, "y > 120",
            counterexample={"x": [420.9687] * 3}, landscape="multimodal",
            description="The second-best minima are far from the best one: misleading."),
]
