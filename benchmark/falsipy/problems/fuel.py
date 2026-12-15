"""Air-fuel ratio control of an engine, in the spirit of the abstract fuel
control of ARCH-COMP (AFC), but much simpler.

The pedal angle theta (deg) opens the throttle; the engine speed w (rpm) is
constant during a test. The intake manifold pressure p (normalized to the
ambient pressure) follows

    dp/dt = 3 (air_in - air_cyl),  air_in = 0.5 (theta + 2) / 63.2 sqrt(1 - p),
    air_cyl = 0.9 w / 1000 p.

Part of the injected fuel (25 %) wets the wall of the intake port and only
evaporates with a time constant of 0.4 s, so a change of the air flow makes
the mixture lean or rich for a while. The controller injects

    fuel = air_cyl_estimated / 14.7 (1 + I) + compensation of the wall film,

where air_cyl_estimated uses a filtered pressure (lag 0.05 s), the wall film
compensation assumes 22 % and 0.35 s (a model error), and I is an integral
controller on the air-fuel ratio measured by a lambda sensor (lag 0.1 s,
delay 0.1 s). The output mu = (air-fuel ratio - 14.7) / 14.7, the normalized
error of the air-fuel ratio, saturates at +-1.

Inputs: pedal angle theta in [0, 61.2], a piecewise constant signal with 10
pieces of 5 s over 50 s (10 values), and engine speed w in [900, 1100], a
constant. Output: mu. The requirements also refer to the input theta.
"""

import numpy as np

from benchmark.falsipy.problem import Output, Parameter, PiecewiseConstant, Problem, SignalInput, System

DT = 0.05
HORIZON = 50
AFR = 14.7
FILM_FRACTION, FILM_TAU = 0.25, 0.4
FILM_FRACTION_MODEL, FILM_TAU_MODEL = 0.22, 0.35
SENSOR_TAU, SENSOR_DELAY = 0.1, 0.1
KI = 2.0


def simulate(theta, w, substeps=10):
    n = len(theta)
    mu = np.empty(n)
    h = DT / substeps
    delay_steps = int(round(SENSOR_DELAY / h))
    p = 0.2
    # Start at the equilibrium of the first pedal angle.
    for _ in range(4000):
        p += 0.002 * 3 * (0.5 * (theta[0] + 2) / 63.2 * np.sqrt(max(0.0, 1 - p)) - 0.9 * w / 1000 * p)
    p_filtered = p
    air = 0.9 * w / 1000 * p
    # Wall films in equilibrium: the injected fuel equals the fuel into the cylinder.
    film = FILM_TAU * FILM_FRACTION * air / AFR
    film_model = FILM_TAU_MODEL * FILM_FRACTION_MODEL * (air / AFR)
    integral = 0.0
    sensor = AFR
    history = [AFR] * (delay_steps + 1)
    for k in range(n):
        for _ in range(substeps):
            air_in = 0.5 * (theta[k] + 2) / 63.2 * np.sqrt(max(0.0, 1 - p))
            air = 0.9 * w / 1000 * p
            p += h * 3 * (air_in - air)
            p_filtered += h * (p - p_filtered) / 0.05
            # Fuel command: desired fuel into the cylinder, corrected for the modelled wall film.
            desired = 0.9 * w / 1000 * p_filtered / AFR * (1 + integral)
            injected = (desired - film_model / FILM_TAU_MODEL) / (1 - FILM_FRACTION_MODEL)
            injected = max(0.0, injected)
            film_model += h * (FILM_FRACTION_MODEL * injected - film_model / FILM_TAU_MODEL)
            # The real wall film.
            fuel_cyl = (1 - FILM_FRACTION) * injected + film / FILM_TAU
            film += h * (FILM_FRACTION * injected - film / FILM_TAU)
            ratio = air / max(fuel_cyl, 1e-9)
            history.append(ratio)
            measured = history.pop(0)
            sensor += h * (measured - sensor) / SENSOR_TAU
            integral += h * KI * (sensor - AFR) / AFR
        # The sensor that reports mu saturates at +-1 (a fuel cut makes the mixture very lean).
        mu[k] = min(1.0, max(-1.0, (ratio - AFR) / AFR))
    return mu


def fuel(theta, w):
    return {"mu": simulate(theta, w)}


FUEL = System("fuel", fuel, [SignalInput("theta", 0, 61.2), Parameter("w", 900, 1100)],
              [Output("mu", -1, 1)], horizon=HORIZON, sampling_period=DT,
              parametrization={"theta": PiecewiseConstant.uniform(10, HORIZON)})

# A rise or a fall of the pedal angle: from below 8.8 to above 40 deg, or back, at the next sample.
RISE_OR_FALL = "((theta < 8.8 and eventually[0,0.05] theta > 40) or (theta > 40 and eventually[0,0.05] theta < 8.8))"

PROBLEMS = [
    Problem("fuel_rise_fall", FUEL, f"always[11,45] ({RISE_OR_FALL} -> always[1,4.5] |mu| < 0.08)",
            counterexample={"theta": [20.9071, 20.709, 39.8521, 20.0253, 30.1468, 57.9948, 0.0703, 22.9838, 30.6126,
                                      30.2264], "w": 1090.535},
            landscape="multimodal", tags=("archcomplike",),
            description="Like ARCH-COMP AFC27: 1 to 4.5 s after a large step of the pedal, the air-fuel ratio "
                        "must be within 8 % again. The requirement is vacuous unless the pedal steps from below 8.8 "
                        "to above 40 deg or back; mixes a signal input and a constant (the engine speed)."),
    Problem("fuel_normal", FUEL, "always[11,50] |mu| < 0.65",
            counterexample={"theta": [59.2732, 32.9666, 34.9703, 30.2583, 40.5818, 0.0317, 60.0682, 39.9803, 44.6898,
                                      55.2835], "w": 1056.6904},
            landscape="smooth", tags=("archcomplike",),
            description="Like ARCH-COMP AFC29: the air-fuel ratio stays within 65 % after the start-up. Only a "
                        "drop of the pedal to almost 0 cuts the fuel long enough to violate it."),
]
