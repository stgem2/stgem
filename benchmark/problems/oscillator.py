"""A lightly damped mass-spring system and a pendulum, driven by a force.

Mass-spring: x'' + 2 zeta w x' + w^2 x = F with a natural period of 4 s and
zeta = 0.05. The force F in [-1, 1] is a piecewise constant signal with 20
pieces of 1 s. A large amplitude needs a force that alternates in step with
the oscillation (resonance): random forces mostly cancel out. The system is
linear, so the amplitude depends smoothly on the force.

Pendulum: theta'' = -sin(theta) - 0.1 theta' + tau with a torque tau in
[-0.4, 0.4] (20 pieces of 1 s). The torque is too weak to lift the pendulum
directly: it must pump energy into the swing in step with it. The output is
the height of the bob, from -1 (hanging) to 1 (upright).
"""

import math

import numpy as np

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal

from benchmark.problem import Problem, signal

DT = 0.05
F = PiecewiseConstantSignal(piece_durations=[1] * 20, sampling_period=DT, min_value=-1, max_value=1)
TAU = PiecewiseConstantSignal(piece_durations=[1] * 20, sampling_period=DT, min_value=-0.4, max_value=0.4)

OMEGA = 2 * math.pi / 4
ZETA = 0.05


def _rk4(deriv, state, u, substeps):
    """Integrate x' = deriv(x, u) over the samples of u; returns the states at
    the samples."""
    out = np.empty((len(u), len(state)))
    x = np.array(state, dtype=float)
    h = DT / substeps
    for i, ui in enumerate(u):
        out[i] = x
        for _ in range(substeps):
            k1 = deriv(x, ui)
            k2 = deriv(x + 0.5 * h * k1, ui)
            k3 = deriv(x + 0.5 * h * k2, ui)
            k4 = deriv(x + h * k3, ui)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return out


def _spring(x, f):
    return np.array([x[1], f - 2 * ZETA * OMEGA * x[1] - OMEGA ** 2 * x[0]])


def _pendulum(x, tau):
    return np.array([x[1], -math.sin(x[0]) - 0.1 * x[1] + tau])


def spring(f: F) -> FeatureVector(features=[Signal("x", min_value=-6, max_value=6),
                                            Signal("E", min_value=0, max_value=50)]):
    """Position x and energy E = (v^2 + w^2 x^2) / 2 of the mass."""
    t, f_values = signal(F, f)
    states = _rk4(_spring, [0.0, 0.0], f_values, substeps=2)
    x, v = states[:, 0], states[:, 1]
    energy = 0.5 * (v ** 2 + OMEGA ** 2 * x ** 2)
    return [[t, x], [t, energy]]


def pendulum(tau: TAU) -> FeatureVector(features=[Signal("height", min_value=-1, max_value=1)]):
    """Height of the bob, -cos(theta); it starts hanging at rest."""
    t, tau_values = signal(TAU, tau)
    states = _rk4(_pendulum, [0.0, 0.0], tau_values, substeps=2)
    return [[t, -np.cos(states[:, 0])]]


# Bang-bang force in step with the 4 s period: +1 for 2 s, -1 for 2 s.
RESONANT = [1, 1, -1, -1] * 5
# Torque that pumps the pendulum up (found by a greedy search on the energy).
PUMP = [-0.4, -0.4, 0.4, 0.4, 0.4, -0.4, -0.4, -0.4, -0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4]

PROBLEMS = [
    Problem("spring_amplitude", spring, "always[0,20] |x| < 2.2",
            counterexample={"f": RESONANT}, landscape="smooth",
            description="Resonance: the force must alternate every 2 s to build up the amplitude."),
    Problem("spring_energy_late", spring, "always[15,20] E < 6",
            counterexample={"f": RESONANT}, landscape="smooth",
            description="Build up energy and still have it at the end."),
    Problem("spring_decay", spring, "always[0,14] ((always[0,6] |f| < 0.1) -> eventually[0,6] E < 2)",
            counterexample={"f": RESONANT[:12] + [0] * 8}, landscape="smooth",
            description="After 6 s without force the energy must have decayed. Falsifying needs both a "
                        "large energy and a force near 0 for 6 pieces in a row, which random search never "
                        "produces."),
    Problem("pendulum_half", pendulum, "always[0,20] height < 0.5",
            counterexample={"tau": PUMP}, landscape="multimodal",
            description="Swing the pendulum above 60 degrees from the bottom."),
    Problem("pendulum_swing_up", pendulum, "always[0,20] height < 0.95",
            counterexample={"tau": PUMP}, landscape="multimodal",
            description="Swing the pendulum up to (almost) upright by pumping energy in step with the swing."),
]
