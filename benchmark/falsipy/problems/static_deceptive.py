"""Static functions where the robustness misleads, and requirements on several
outputs at once.

In a deceptive problem the broad trend of the robustness leads to a local
minimum that does not falsify the requirement; the falsifying inputs are in a
small pocket elsewhere. An algorithm that only exploits the trend fails;
random search does not care.
"""

import numpy as np

from benchmark.falsipy.problem import Output, Parameter, Problem, System

B5 = np.array([0.88, 0.13, 0.79, 0.91, 0.07])


def trap_d2(x1, x2):
    """A wide bowl whose minimum 0.25 at (0.45, 0.55) does not falsify, and a
    narrow pit at (0.9, 0.12) that goes down to -0.3."""
    bowl = 0.25 + 2 * ((x1 - 0.45) ** 2 + (x2 - 0.55) ** 2)
    pit = -0.3 + 12 * np.hypot(x1 - 0.9, x2 - 0.12)
    return {"y": float(min(bowl, pit))}


def trap_d5(x):
    """A wide bowl with minimum 0.2 at the centre and a pit at B5."""
    x = np.asarray(x)
    bowl = 0.2 + np.sum((x - 0.5) ** 2)
    pit = -0.2 + 1.5 * np.linalg.norm(x - B5)
    return {"y": float(min(bowl, pit))}


def slope_d4(x):
    """A slope that goes down towards the corner (1, 1, 1, 1), where y = 0.05,
    and a pocket around the opposite corner (0, 0, 0, 0)."""
    x = np.asarray(x)
    slope = 0.05 + np.mean(1 - x)
    pocket = 4 * np.linalg.norm(x) - 1
    return {"y": float(min(slope, pocket))}


def two_balls_d3(x1, x2, x3):
    """Distances to two points 0.6 apart."""
    p = np.array([x1, x2, x3])
    a = np.linalg.norm(p - np.array([-0.2, 0.1, 0.3]))
    b = np.linalg.norm(p - np.array([0.4, 0.1, 0.3]))
    return {"a": float(a), "b": float(b)}


def three_needles_d4(x):
    """Three narrow bumps in different places, one per output."""
    x = np.asarray(x)

    def bump(centre):
        return float(1 - np.exp(-np.sum((x - np.asarray(centre)) ** 2) / (2 * 0.07 ** 2)))

    return {"a": bump([0.2, 0.8, 0.3, 0.6]), "b": bump([0.7, 0.3, 0.9, 0.2]), "c": bump([0.5, 0.5, 0.1, 0.85])}


TRAP_D2 = System("trap_d2", trap_d2, [Parameter("x1", 0, 1), Parameter("x2", 0, 1)], [Output("y", -0.5, 2)])
TRAP_D5 = System("trap_d5", trap_d5, [Parameter("x", 0, 1, dimension=5)], [Output("y", -0.5, 1.5)])
SLOPE_D4 = System("slope_d4", slope_d4, [Parameter("x", 0, 1, dimension=4)], [Output("y", -1.5, 1.5)])
TWO_BALLS_D3 = System("two_balls_d3", two_balls_d3, [Parameter(n, -1, 1) for n in ("x1", "x2", "x3")],
                      [Output("a", 0, 4), Output("b", 0, 4)])
THREE_NEEDLES_D4 = System("three_needles_d4", three_needles_d4, [Parameter("x", 0, 1, dimension=4)],
                          [Output("a", 0, 1), Output("b", 0, 1), Output("c", 0, 1)])

PROBLEMS = [
    Problem("trap_d2", TRAP_D2, "y > 0",
            counterexample={"x1": 0.9, "x2": 0.12}, landscape="deceptive",
            description="The wide bowl attracts the search; the falsifying pit is small and elsewhere."),
    Problem("trap_d5", TRAP_D5, "y > 0",
            counterexample={"x": B5.tolist()}, landscape="deceptive",
            description="5-D version of trap_d2."),
    Problem("slope_d4", SLOPE_D4, "y > 0",
            counterexample={"x": [0.0, 0.0, 0.0, 0.0]}, landscape="deceptive",
            description="The slope leads to the wrong corner, which almost falsifies (y = 0.05)."),
    Problem("two_balls_d3", TWO_BALLS_D3, "a > 0.35 or b > 0.35",
            counterexample={"x1": 0.1, "x2": 0.1, "x3": 0.3}, landscape="smooth",
            description="Both outputs must be low at once: only the lens where two balls overlap falsifies."),
    Problem("three_needles_d4", THREE_NEEDLES_D4, "a > 0.5 and b > 0.5 and c > 0.5",
            counterexample={"x": [0.7, 0.3, 0.9, 0.2]}, landscape="plateau",
            description="Any of three narrow bumps falsifies; the robustness is the minimum over the outputs."),
]
