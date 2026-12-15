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

from benchmark.falsipy.problem import Output, PiecewiseConstant, PiecewiseLinear, Problem, SignalInput, System

DT = 0.1
HORIZON = 30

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


def car(throttle, brake):
    speed, rpm, gear = simulate(throttle, brake)
    return {"speed": speed, "rpm": rpm, "gear": gear}


CAR = System("car", car, [SignalInput("throttle", 0, 100), SignalInput("brake", 0, 325)],
             [Output("speed", 0, 200), Output("rpm", 0, 6500), Output("gear", 1, 4)],
             horizon=HORIZON, sampling_period=DT,
             parametrization={"throttle": PiecewiseConstant.uniform(6, HORIZON),
                              "brake": PiecewiseConstant.uniform(6, HORIZON)})

# The same car with a finer, continuous input: piecewise linear throttle and brake with 30 pieces of 1 s (31 values
# each). An ARCH-COMP instance 1 entry may choose such a parametrization; the requirements are the same.
CAR_FINE = System("car_fine", car, CAR.inputs, CAR.outputs, horizon=HORIZON, sampling_period=DT,
                  parametrization={"throttle": PiecewiseLinear.uniform(30, HORIZON),
                                   "brake": PiecewiseLinear.uniform(30, HORIZON)})


def _stay_in_gear(g):
    """After a shift into gear g, the car stays in it for at least 1 s."""
    in_gear = f"|gear - {g}| < 0.5"
    return f"always[0,29] ((not ({in_gear}) and eventually[0,0.1] {in_gear}) -> always[0.1,1] {in_gear})"


PROBLEMS = [
    Problem("car_speed", CAR, "always[0,30] speed < 130",
            counterexample={"throttle": [100] * 6, "brake": [0] * 6}, landscape="smooth", tags=("archcomplike",),
            description="Reach 130 km/h: needs high throttle and no brake almost all the time."),
    Problem("car_rpm", CAR, "always[0,30] rpm < 4900",
            counterexample={"throttle": [100] * 6, "brake": [0] * 6}, landscape="multimodal", tags=("archcomplike",),
            description="Rev the engine above 4900 rpm: the gear shifts limit the engine speed, only "
                        "full throttle in 2nd gear gets there."),
    Problem("car_rpm_speed", CAR, "(always[0,30] rpm < 3000) -> (always[0,20] speed < 70)",
            counterexample={"throttle": [56, 31, 63, 30, 26, 36], "brake": [55, 38, 12, 248, 111, 246]},
            landscape="deceptive", tags=("archcomplike",),
            description="Reach 70 km/h within 20 s without ever exceeding 3000 rpm. More throttle gives "
                        "more speed but also more rpm; the falsifying inputs are a thin set."),
    Problem("car_kickdown", CAR,
            "always[0,27] ((gear < 3.5 and eventually[0,0.2] gear > 3.5) -> always[0.2,1] gear > 3.5)",
            counterexample={"throttle": [7, 26, 81, 47, 45, 97], "brake": [104, 14, 127, 50, 27, 185]},
            landscape="staircase", tags=("archcomplike",),
            description="Shift down from 4th gear within 1 s of shifting up into it: a throttle step "
                        "must come right after the upshift."),
    # ARCH-COMP AT6a/b and AT6abc: reach a speed early without a high engine speed.
    Problem("car_rpm_speed_4s", CAR, "(always[0,30] rpm < 3000) -> (always[0,4] speed < 35)",
            counterexample={"throttle": [59.3826, 8.4093, 3.529, 29.2496, 51.8184, 32.2068],
                            "brake": [1.2549, 222.2751, 308.7457, 92.3157, 175.8265, 322.6937]},
            landscape="deceptive", tags=("archcomplike",),
            description="Like ARCH-COMP AT6a: 35 km/h within 4 s without ever exceeding 3000 rpm. Only a "
                        "throttle near 60 % in the first 5 s works, then a low throttle for the rest of the run."),
    Problem("car_rpm_speed_8s", CAR, "(always[0,30] rpm < 3000) -> (always[0,8] speed < 50)",
            counterexample={"throttle": [59.7369, 31.5043, 30.8621, 40.465, 45.4149, 45.5535],
                            "brake": [5.1303, 2.8018, 160.6279, 281.361, 152.6172, 49.4994]},
            landscape="deceptive", tags=("archcomplike",),
            description="Like ARCH-COMP AT6b: 50 km/h within 8 s without ever exceeding 3000 rpm."),
    Problem("car_rpm_speed_abc", CAR,
            "(always[0,30] rpm < 3000) -> ((always[0,4] speed < 35) and (always[0,8] speed < 50) and "
            "(always[0,20] speed < 70))",
            counterexample={"throttle": [59.3826, 8.4093, 3.529, 29.2496, 51.8184, 32.2068],
                            "brake": [1.2549, 222.2751, 308.7457, 92.3157, 175.8265, 322.6937]},
            landscape="deceptive", tags=("archcomplike",),
            description="Like ARCH-COMP AT6abc: the conjunction of car_rpm_speed_4s, car_rpm_speed_8s and "
                        "car_rpm_speed. Violating any one falsifies it, but the robustness is their minimum."),
    # ARCH-COMP AT51/AT52: once in a gear, stay in it.
    Problem("car_gear1_stable", CAR,
            _stay_in_gear(1),
            counterexample={"throttle": [61.5385, 38.3678, 99.721, 98.0835, 68.5542, 65.0459],
                            "brake": [223.7452, 126.3995, 43.9064, 234.4837, 170.7402, 100.8286]},
            landscape="plateau", tags=("archcomplike",),
            description="Like ARCH-COMP AT51: after a shift down into 1st gear, leave it again within 1 s. "
                        "The gear is an integer, so the robustness has two values."),
    Problem("car_gear2_stable", CAR,
            _stay_in_gear(2),
            counterexample={"throttle": [39.4187, 99.2023, 92.3745, 15.2008, 58.9961, 69.6215],
                            "brake": [44.3766, 101.5936, 232.6733, 292.8601, 111.0664, 77.6567]},
            landscape="plateau", tags=("archcomplike",),
            description="Like ARCH-COMP AT52: after a shift into 2nd gear, leave it again within 1 s."),
    # Instance 1 style: the same requirements with a finer parametrization (62 values).
    Problem("car_speed_fine", CAR_FINE, "always[0,30] speed < 130",
            counterexample={"throttle": [100] * 31, "brake": [0] * 31}, landscape="smooth", tags=("archcomplike",),
            description="car_speed with piecewise linear inputs of 30 pieces each: the same goal in 62 instead "
                        "of 12 dimensions."),
    Problem("car_kickdown_fine", CAR_FINE,
            "always[0,27] ((gear < 3.5 and eventually[0,0.2] gear > 3.5) -> always[0.2,1] gear > 3.5)",
            counterexample={"throttle": [3.4407, 98.7033, 81.739, 12.3705, 84.7969, 25.813, 24.7285, 77.2616, 75.7362,
                                         84.5957, 13.6652, 74.7586, 46.9824, 32.5883, 73.4303, 84.5143, 32.2461,
                                         15.4812, 99.1685, 91.919, 28.9841, 81.4414, 8.9693, 91.2546, 77.4652,
                                         19.6863, 29.5687, 59.5555, 35.5758, 73.6234, 59.2363],
                            "brake": [67.2843, 198.2856, 4.5692, 36.318, 52.3925, 114.9453, 3.8707, 302.2199, 77.8404,
                                      87.9575, 122.0838, 305.7401, 114.3413, 140.1182, 97.0149, 317.2796, 118.5786,
                                      27.1497, 213.8443, 232.8966, 120.9783, 68.7002, 133.0067, 142.6972, 323.4724,
                                      278.9915, 201.7954, 63.0233, 223.5722, 246.6747, 24.5013]},
            landscape="plateau", tags=("archcomplike",),
            description="car_kickdown with piecewise linear inputs of 30 pieces each: the finer timing makes the "
                        "throttle step after the upshift much easier to find than with 5 s pieces."),
]
