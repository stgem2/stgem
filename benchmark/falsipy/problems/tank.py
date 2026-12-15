"""A water tank with a controlled inflow and an outflow valve.

The level h follows dh/dt = u - 0.5 v sqrt(h), where u is the inflow and v the
opening of the outflow valve. Both inputs are piecewise constant signals with
6 pieces of 5 s over 30 s, 12 values in all. The tank starts at h = 1.

The level depends smoothly and monotonically on the inputs, so the robustness
of the simple requirements is informative. The more complex requirements need
the level to go somewhere and then stay there.
"""

import numpy as np

from benchmark.falsipy.problem import Output, PiecewiseConstant, Problem, SignalInput, System

DT = 0.1
HORIZON = 30


def simulate(u, v, h0=1.0, substeps=4):
    """Level of the tank at each sample of the inputs (explicit Euler)."""
    h = np.empty(len(u))
    level = h0
    dt = DT / substeps
    for i in range(len(u)):
        h[i] = level
        for _ in range(substeps):
            level = max(0.0, level + dt * (u[i] - 0.5 * v[i] * np.sqrt(level)))
    return h


def tank(u, v):
    return {"h": simulate(u, v)}


TANK = System("tank", tank, [SignalInput("u", 0, 1.5), SignalInput("v", 0.1, 1)], [Output("h", 0, 50)],
              horizon=HORIZON, sampling_period=DT,
              parametrization={"u": PiecewiseConstant.uniform(6, HORIZON), "v": PiecewiseConstant.uniform(6, HORIZON)})


PROBLEMS = [
    Problem("tank_overflow", TANK, "always[0,30] h < 22",
            counterexample={"u": [1.5] * 6, "v": [0.1] * 6}, landscape="smooth",
            description="Fill the tank: needs high inflow and a closed valve most of the time."),
    Problem("tank_low", TANK, "eventually[0,30] h > 2",
            counterexample={"u": [0.2] * 6, "v": [1.0] * 6}, landscape="smooth",
            description="A liveness requirement: keep the level below 2 for the whole 30 s."),
    Problem("tank_recover", TANK, "always[0,25] (h > 19 -> eventually[0,5] h < 18)",
            counterexample={"u": [1.5] * 6, "v": [0.1] * 6}, landscape="smooth",
            description="Raise the level above 19 and keep it above 18 for 5 s."),
    Problem("tank_band", TANK, "always[10,22] eventually[0,8] (h < 3.3 or h > 3.7)",
            counterexample={"u": [1.2, 0.935, 0.935, 0.935, 0.935, 0.935], "v": [1.0] * 6},
            landscape="smooth",
            description="Hold the level between 3.3 and 3.7 for 8 s after t = 10 s: needs a balance "
                        "of inflow and valve opening."),
]
