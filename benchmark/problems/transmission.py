"""A car with a 4-speed automatic transmission.

A simple longitudinal model written for this benchmark (in the spirit of the
automatic transmission of ARCH-COMP, but much simpler, and in Python):

- Engine torque: throttle (0-100 %) times a torque curve with its maximum at
  3800 rpm; no torque above 6000 rpm (rev limiter).
- The engine speed is tied to the wheel speed through the gear (no torque
  converter), with an idle speed of 900 rpm.
- Gears shift up and down at speeds that depend on the throttle, with
  hysteresis: a high throttle shifts later and kicks down earlier.
- Brake force up to 4875 N, air drag and rolling resistance.

Inputs: throttle in [0, 100] and brake in [0, 325], piecewise constant signals
with 6 pieces of 5 s over 30 s (12 values). Outputs: speed (km/h), engine
speed rpm and gear (1-4).
"""

import numpy as np

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal

from benchmark.problem import Problem, signal

DT = 0.1
THROTTLE = PiecewiseConstantSignal(piece_durations=[5] * 6, sampling_period=DT, min_value=0, max_value=100)
BRAKE = PiecewiseConstantSignal(piece_durations=[5] * 6, sampling_period=DT, min_value=0, max_value=325)

MASS = 1600.0
WHEEL_RADIUS = 0.32
FINAL_DRIVE = 3.5
RATIOS = (3.6, 2.1, 1.4, 1.0)
EFFICIENCY = 0.9
RPM_PER_RAD_S = 60 / (2 * np.pi)


def _max_torque(rpm):
    if rpm > 6000:
        return 0.0
    return 330 - 1.2e-5 * (rpm - 3800) ** 2


def _upshift_speed(gear, throttle):
    """Speed (km/h) above which gear shifts up to gear + 1."""
    return (15 + 0.25 * throttle, 35 + 0.45 * throttle, 55 + 0.6 * throttle)[gear - 1]


def _downshift_speed(gear, throttle):
    """Speed (km/h) below which gear shifts down to gear - 1."""
    return (8 + 0.2 * throttle, 25 + 0.35 * throttle, 40 + 0.5 * throttle)[gear - 2]


def _engine_rpm(v, gear):
    return max(900.0, v / WHEEL_RADIUS * RATIOS[gear - 1] * FINAL_DRIVE * RPM_PER_RAD_S)


def simulate(throttle, brake, substeps=2):
    n = len(throttle)
    speed = np.empty(n)
    rpm = np.empty(n)
    gears = np.empty(n)
    v = 0.0
    gear = 1
    h = DT / substeps
    for i in range(n):
        thr, brk = throttle[i], brake[i]
        # At most one shift per sample.
        kmh = 3.6 * v
        if gear < 4 and kmh > _upshift_speed(gear, thr):
            gear += 1
        elif gear > 1 and kmh < _downshift_speed(gear, thr):
            gear -= 1
        speed[i] = 3.6 * v
        rpm[i] = _engine_rpm(v, gear)
        gears[i] = gear
        for _ in range(substeps):
            r = _engine_rpm(v, gear)
            drive = thr / 100 * _max_torque(r) * RATIOS[gear - 1] * FINAL_DRIVE * EFFICIENCY / WHEEL_RADIUS
            resist = 0.924 * v ** 2 + (188.0 + 15.0 * brk if v > 0 else 0.0)
            v = max(0.0, v + h * (drive - resist) / MASS)
    return speed, rpm, gears


def car(throttle: THROTTLE, brake: BRAKE) \
        -> FeatureVector(features=[Signal("speed", min_value=0, max_value=200),
                                   Signal("rpm", min_value=0, max_value=6500),
                                   Signal("gear", min_value=1, max_value=4)]):
    t, throttle_values = signal(THROTTLE, throttle)
    _, brake_values = signal(BRAKE, brake)
    speed, rpm, gear = simulate(throttle_values, brake_values)
    return [[t, speed], [t, rpm], [t, gear]]


PROBLEMS = [
    Problem("car_speed", car, "always[0,30] speed < 130",
            counterexample={"throttle": [100] * 6, "brake": [0] * 6}, landscape="smooth",
            description="Reach 130 km/h: needs high throttle and no brake almost all the time."),
    Problem("car_rpm", car, "always[0,30] rpm < 4900",
            counterexample={"throttle": [100] * 6, "brake": [0] * 6}, landscape="multimodal",
            description="Rev the engine above 4900 rpm: the gear shifts limit the engine speed, only "
                        "full throttle in 2nd gear gets there."),
    Problem("car_rpm_speed", car, "(always[0,30] rpm < 3000) -> (always[0,20] speed < 70)",
            counterexample={"throttle": [56, 31, 63, 30, 26, 36], "brake": [55, 38, 12, 248, 111, 246]},
            landscape="deceptive",
            description="Reach 70 km/h within 20 s without ever exceeding 3000 rpm. More throttle gives "
                        "more speed but also more rpm; the falsifying inputs are a thin set."),
    Problem("car_kickdown", car,
            "always[0,27] ((gear < 3.5 and eventually[0,0.2] gear > 3.5) -> always[0.2,1] gear > 3.5)",
            counterexample={"throttle": [7, 26, 81, 47, 45, 97], "brake": [104, 14, 127, 50, 27, 185]},
            landscape="staircase",
            description="Shift down from 4th gear within 1 s of shifting up into it: a throttle step "
                        "must come right after the upshift."),
]
