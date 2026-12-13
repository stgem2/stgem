"""Static functions with a smooth, unimodal robustness landscape.

The robustness decreases steadily towards the falsifying inputs, so any
algorithm that learns from the robustness should do much better than random
search. The difficulty comes from the input dimension and the size of the
falsifying region.
"""

import numpy as np

from stgem.features import Real, RealVector

from benchmark.problem import Problem

# Centres of the bowls. They are off-centre and off-diagonal on purpose:
# algorithms that sample the centre or the corners of the input space first
# get no free win.
C5 = np.array([1.7, -2.3, 0.6, 3.1, -1.2])
C10 = np.array([1.7, -2.3, 0.6, 3.1, -1.2, -3.4, 2.2, 0.9, -0.5, 2.8])
C20 = np.concatenate([C10, -0.8 * C10[::-1]])
C6 = np.array([0.31, -0.62, 0.15, 0.48, -0.27, 0.70])
W6 = 10.0 ** np.linspace(0, 3, 6)


def sphere_d2(x1: Real(min_value=-5, max_value=5),
              x2: Real(min_value=-5, max_value=5)) \
        -> Real("dist", min_value=0, max_value=15):
    """Distance from the point (1.3, -2.1)."""
    return float(np.hypot(x1 - 1.3, x2 + 2.1))


def sphere_d5(x: RealVector(5, min_value=-5, max_value=5)) -> Real("dist", min_value=0, max_value=23):
    """Distance from C5."""
    return float(np.linalg.norm(np.asarray(x) - C5))


def sphere_d10(x: RealVector(10, min_value=-5, max_value=5)) -> Real("dist", min_value=0, max_value=32):
    """Distance from C10."""
    return float(np.linalg.norm(np.asarray(x) - C10))


def sphere_d20(x: RealVector(20, min_value=-5, max_value=5)) -> Real("dist", min_value=0, max_value=45):
    """Distance from C20."""
    return float(np.linalg.norm(np.asarray(x) - C20))


def ellipsoid_d6(x: RealVector(6, min_value=-1, max_value=1)) -> Real("dist", min_value=0, max_value=80):
    """Weighted distance from C6. The weights grow from 1 to 1000: the bowl is
    a narrow ellipsoid, 30 times longer in its first axis than in its last."""
    return float(np.sqrt(np.sum(W6 * (np.asarray(x) - C6) ** 2)))


def rosenbrock_d2(x1: Real(min_value=-2, max_value=2),
                  x2: Real(min_value=-1, max_value=3)) \
        -> Real("y", min_value=0, max_value=2600):
    """Rosenbrock's banana function. The minimum 0 is at (1, 1) at the end of a
    long, curved, flat valley."""
    return float((1 - x1) ** 2 + 100 * (x2 - x1 ** 2) ** 2)


def rosenbrock_d4(x: RealVector(4, min_value=-2, max_value=2)) -> Real("y", min_value=0, max_value=11000):
    """Rosenbrock's function in 4 dimensions, minimum 0 at (1, 1, 1, 1)."""
    x = np.asarray(x)
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def linear_d8(x: RealVector(8, min_value=0, max_value=1)) -> Real("load", min_value=0, max_value=8):
    """Sum of the inputs. The gradient is the same everywhere and points to the
    corner (1, ..., 1)."""
    return float(np.sum(x))


def linear_d30(x: RealVector(30, min_value=0, max_value=1)) -> Real("load", min_value=-15, max_value=15):
    """Weighted sum of 30 inputs; half of the weights are negative."""
    w = np.where(np.arange(30) % 2 == 0, 1.0, -1.0)
    return float(np.dot(w, x))


PROBLEMS = [
    Problem("sphere_d2", sphere_d2, "dist > 0.5",
            counterexample={"x1": 1.3, "x2": -2.1}, landscape="smooth",
            description="2-D bowl; the falsifying disc covers 0.8% of the inputs. Sanity check: easy for everyone."),
    Problem("sphere_d5", sphere_d5, "dist > 1.5",
            counterexample={"x": C5.tolist()}, landscape="smooth",
            description="5-D bowl; the falsifying ball covers 4e-4 of the inputs."),
    Problem("sphere_d10", sphere_d10, "dist > 3.5",
            counterexample={"x": C10.tolist()}, landscape="smooth",
            description="10-D bowl; the falsifying ball covers 7e-5 of the inputs: needs the gradient."),
    Problem("sphere_d20", sphere_d20, "dist > 7",
            counterexample={"x": C20.tolist()}, landscape="smooth",
            description="20-D bowl; random search essentially never falsifies it."),
    Problem("ellipsoid_d6", ellipsoid_d6, "dist > 1",
            counterexample={"x": C6.tolist()}, landscape="smooth",
            description="Ill-conditioned 6-D bowl: very steep in some directions, flat in others."),
    Problem("rosenbrock_d2", rosenbrock_d2, "y > 0.1",
            counterexample={"x1": 1.0, "x2": 1.0}, landscape="smooth",
            description="Falsifying region is a thin piece of a curved valley."),
    Problem("rosenbrock_d4", rosenbrock_d4, "y > 5",
            counterexample={"x": [1.0, 1.0, 1.0, 1.0]}, landscape="smooth",
            description="4-D curved valley with a large range of output values."),
    Problem("linear_d8", linear_d8, "load < 6.5",
            counterexample={"x": [1.0] * 8}, landscape="smooth",
            description="Constant gradient; the falsifying corner covers 2e-3 of the inputs."),
    Problem("linear_d30", linear_d30, "load < 9",
            counterexample={"x": [1.0, 0.0] * 15}, landscape="smooth",
            description="30 inputs with a constant gradient; the falsifying corner is very small."),
]
