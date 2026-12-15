"""A steam condenser under pressure control, in the spirit of the steam
condenser of ARCH-COMP (SC), but much simpler.

Steam enters at the flow rate F (kg/s) and condenses on tubes cooled by water.
The pressure p (mbar) rises with the steam flow and falls with the heat that
the cooling water removes, which grows with the water flow q and with the
difference between p and the pressure of the cold water (30 mbar); the
condenser's capacity makes the pressure change slowly:

    10 dp/dt = 14.3125 F - q (p - 30).

A PI controller sets the demand of the water flow to keep p at 87.25; the
pump follows the demand with a lag of 3 s and its flow stays in [0.5, 1.5].
The loop is lightly damped: a steam flow that alternates in step with its
oscillation (a period of about 17 s) builds up the pressure swing, while
random flows mostly cancel out. The condenser starts in equilibrium at F = 4.

Input: the steam flow F in [3.99, 4.01], a piecewise constant signal with 20
pieces of 1.75 s over 35 s (20 values): a very small range. Output: the
pressure p.
"""

import numpy as np

from benchmark.falsipy.problem import Output, PiecewiseConstant, Problem, SignalInput, System

DT = 0.05
HORIZON = 35
P_REF, P_COLD = 87.25, 30.0
GAIN = (P_REF - P_COLD) / 4.0
CAPACITY = 10.0
KP, KI, PUMP_TAU = 0.05, 0.03, 3.0


def simulate(steam, substeps=2):
    n = len(steam)
    pressure = np.empty(n)
    p, q = P_REF, 1.0
    integral = 0.0
    h = DT / substeps
    for k in range(n):
        pressure[k] = p
        for _ in range(substeps):
            error = p - P_REF
            integral += h * error
            demand = min(1.5, max(0.5, 1.0 + KP * error + KI * integral))
            q += h * (demand - q) / PUMP_TAU
            p += h * (GAIN * steam[k] - q * (p - P_COLD)) / CAPACITY
    return pressure


def condenser(F):  # noqa: N803 (the name of the input)
    return {"p": simulate(F)}


CONDENSER = System("condenser", condenser, [SignalInput("F", 3.99, 4.01)], [Output("p", 80, 95)], horizon=HORIZON,
                   sampling_period=DT, parametrization={"F": PiecewiseConstant.uniform(20, HORIZON)})

# The steam flow that resonates with the pressure loop: high and low for 5 pieces (8.75 s) each.
RESONANT = [4.01, 4.01, 4.01, 3.99, 3.99, 3.99, 3.99, 3.99, 4.01, 4.01, 4.01, 4.01, 4.01, 3.99, 3.99, 3.99, 3.99,
            3.99, 4.01, 4.01]

PROBLEMS = [
    Problem("condenser_band", CONDENSER, "always[30,35] (p >= 87 and p <= 87.5)",
            counterexample={"F": RESONANT}, landscape="smooth", tags=("archcomplike",),
            description="Like ARCH-COMP SC: push the pressure out of the band 87.25 +- 0.25 between 30 and 35 s. "
                        "Random flows move it by at most about 0.15; only a flow that alternates with the period "
                        "of the loop, in the right phase, gets out. The scaled robustness is tiny."),
    Problem("condenser_band_narrow", CONDENSER, "always[30,35] (p >= 87.13 and p <= 87.37)",
            counterexample={"F": RESONANT}, landscape="smooth", tags=("archcomplike",),
            description="condenser_band with a band of +- 0.12: random flows sometimes leave it."),
]
