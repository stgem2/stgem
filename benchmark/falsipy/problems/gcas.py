"""Ground collision avoidance of a diving aircraft, in the spirit of the F16
benchmark of ARCH-COMP, but with a point-mass model.

The aircraft starts at 2325 ft, flying at 540 ft/s, banked and diving. An
autopilot recovers it in two phases: it first rolls the wings level at
60 deg/s, keeping the load factor at 1 g, and only then pulls up, raising the
load factor by 5 g/s up to 5 g, until the flight path is level. The flight path
angle gamma, the bank angle phi, the speed V and the altitude h follow

    dgamma/dt = g / V (n cos(phi) - cos(gamma)),  dV/dt = -g sin(gamma) - 0.0016 (V^2 - 540^2) / 10,
    dh/dt = V sin(gamma).

The inputs are constants, chosen once per test, as in ARCH-COMP: the
initial bank (roll) angle in [36, 51] deg, the initial flight path (pitch)
angle in [-72, -63] deg and the heading (yaw) in [-67.5, -22.5] deg, which
has no effect on the altitude: an input dimension that does not matter.
Output: the altitude h (ft) over 15 s.
"""

import math

import numpy as np

from benchmark.falsipy.problem import Output, Parameter, Problem, System, sample_times

DT = 0.05
HORIZON = 15
G = 32.17
V0, H0 = 540.0, 2325.0
ROLL_RATE = math.radians(60)
N_MAX, N_RATE = 5.0, 5.0


def simulate(roll, pitch, substeps=4):
    times = sample_times(HORIZON, DT)
    altitude = np.empty(len(times))
    gamma, phi, v, h = math.radians(pitch), math.radians(roll), V0, H0
    n = 1.0
    h_step = DT / substeps
    for k in range(len(times)):
        altitude[k] = h
        for _ in range(substeps):
            if abs(phi) > 1e-6:
                # Phase 1: roll the wings level at 1 g.
                phi = math.copysign(max(0.0, abs(phi) - ROLL_RATE * h_step), phi)
                n = 1.0
            elif gamma < 0:
                # Phase 2: pull up until the flight path is level.
                n = min(N_MAX, n + N_RATE * h_step)
            else:
                n = 1.0
            gamma += h_step * G / v * (n * math.cos(phi) - math.cos(gamma))
            v += h_step * (-G * math.sin(gamma) - 0.0016 * (v ** 2 - V0 ** 2) / 10)
            h += h_step * v * math.sin(gamma)
    return altitude


def gcas(roll, pitch, yaw):  # pylint: disable=unused-argument
    return {"h": simulate(roll, pitch)}


GCAS = System("gcas", gcas,
              [Parameter("roll", 36, 51), Parameter("pitch", -72, -63), Parameter("yaw", -67.5, -22.5)],
              [Output("h", -500, 2500)], horizon=HORIZON, sampling_period=DT)

PROBLEMS = [
    Problem("gcas_ground", GCAS, "always[0,15] h > 0",
            counterexample={"roll": 51, "pitch": -72, "yaw": -45}, landscape="smooth", tags=("archcomplike",),
            description="Like ARCH-COMP F16: the recovery from a banked dive must not hit the ground. Only a "
                        "thin corner of the initial conditions, the steepest dive with the largest bank, loses "
                        "more than 2325 ft. The yaw does not matter. Three constant inputs, no signals."),
]
