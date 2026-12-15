"""A wind turbine with pitch and torque control, in the spirit of the wind
turbine of ARCH-COMP (WT), but much simpler.

A 5 MW turbine (rotor radius 63 m, gearbox ratio 97) driven by the wind speed
v. The rotor speed W follows

    J dW/dt = P_aero / W - 97 Mg,   P_aero = 0.5 rho pi R^2 Cp(lambda, theta) v^3,

with the usual empirical power coefficient Cp of the tip speed ratio
lambda = W R / v and the blade pitch theta. Below the rated speed the
generator torque Mg grows with the square of the speed (maximum power
tracking) and then ramps up to the rated torque; once the blades pitch, Mg
keeps the power at 5 MW, up to the largest torque of 47.4 kNm. A gain-scheduled PI
controller on the speed error sets the pitch demand theta_d in [0, 30] deg; the
pitch follows it at most 4 deg/s. The turbine starts at rest at the first
wind speed's equilibrium.

Input: the wind speed v in [8, 16] m/s over 630 s, a piecewise linear signal
with 63 pieces of 10 s (64 values): a long horizon and a high input
dimension. Outputs: the pitch theta and its demand theta_d (deg), the
generator torque demand Mg (kNm) and the rotor speed W (rpm).
"""

import math

import numpy as np

from benchmark.falsipy.problem import Output, PiecewiseLinear, Problem, SignalInput, System

DT = 0.2
HORIZON = 630
RHO, RADIUS, GEAR = 1.225, 63.0, 97.0
AREA = math.pi * RADIUS ** 2
INERTIA = 4.0e7                     # kg m^2, rotor and generator seen from the rotor
P_RATED = 5.0e6                     # W
MG_MAX = 47402.9                    # Nm, the generator's largest torque
W_RATED = 12.1 * math.pi / 30       # rad/s
CP_MAX, LAMBDA_OPT = 0.48, 8.1
# Region 2: the generator torque (Nm) that keeps the tip speed ratio at its optimum.
K_TORQUE = 0.5 * RHO * AREA * RADIUS ** 3 * CP_MAX / LAMBDA_OPT ** 3 / GEAR
PITCH_MAX, PITCH_RATE = 30.0, 4.0
# PI gains of the pitch controller at zero pitch, in deg per rad/s of rotor speed error (and per rad).
KP, KI = 0.01883 * GEAR * 180 / math.pi, 0.008068 * GEAR * 180 / math.pi
SCHEDULE = 6.3                      # deg: the gains halve at this pitch


def power_coefficient(tip_speed_ratio, pitch):
    inv = 1 / (tip_speed_ratio + 0.08 * pitch) - 0.035 / (pitch ** 3 + 1)
    return max(0.0, 0.5176 * (116 * inv - 0.4 * pitch - 5) * math.exp(-21 * inv) + 0.0068 * tip_speed_ratio)


def generator_torque(w, pitch):
    """Generator torque (Nm) for the rotor speed w (rad/s) and the pitch (deg)."""
    constant_power = min(MG_MAX, P_RATED / (GEAR * max(w, 0.1)))
    if pitch > 1.0:
        # Region 3: constant power.
        return constant_power
    # Region 2: optimal tip speed ratio; region 2 1/2: a linear ramp to the
    # rated torque between 95 % and 100 % of the rated speed.
    w1 = 0.95 * W_RATED
    if w <= w1:
        return K_TORQUE * w ** 2
    ramp = K_TORQUE * w1 ** 2 + (P_RATED / (GEAR * W_RATED) - K_TORQUE * w1 ** 2) * (w - w1) / (W_RATED - w1)
    return min(ramp, constant_power)


def simulate(wind, substeps=2):
    n = len(wind)
    out = np.empty((n, 4))
    h = DT / substeps
    w = W_RATED * min(1.0, wind[0] / 11.4)
    pitch = demand = 0.0
    integral = 0.0
    for k in range(n):
        v = wind[k]
        mg = generator_torque(w, pitch)
        out[k] = (pitch, demand, mg / 1000, w * 30 / math.pi)
        for _ in range(substeps):
            mg = generator_torque(w, pitch)
            cp = power_coefficient(w * RADIUS / v, pitch)
            aero_torque = 0.5 * RHO * AREA * cp * v ** 3 / max(w, 0.1)
            w = max(0.0, w + h * (aero_torque - GEAR * mg) / INERTIA)
            # Gain-scheduled PI pitch controller with anti-windup.
            error = w - W_RATED
            gain = 1 / (1 + pitch / SCHEDULE)
            integral = min(PITCH_MAX / (KI * gain), max(0.0, integral + h * error))
            demand = min(PITCH_MAX, max(0.0, gain * (KP * error + KI * integral)))
            pitch += max(-PITCH_RATE * h, min(PITCH_RATE * h, demand - pitch))
    return out


def turbine(v):
    out = simulate(v)
    return {"theta": out[:, 0], "theta_d": out[:, 1], "Mg": out[:, 2], "W": out[:, 3]}


TURBINE = System("turbine", turbine, [SignalInput("v", 8, 16)],
                 [Output("theta", 0, 30), Output("theta_d", 0, 30), Output("Mg", 0, 50), Output("W", 0, 30)],
                 horizon=HORIZON, sampling_period=DT, parametrization={"v": PiecewiseLinear.uniform(63, HORIZON)})

# Counterexamples (found by random search).
WIND_PITCH = [
    9.2199, 8.2249, 10.2838, 14.6441, 8.7939, 8.1527, 15.9924, 15.9718, 15.8801, 9.8004, 14.638, 9.1449,
    11.0152, 8.0158, 8.7619, 15.201, 13.2758, 8.7335, 9.7097, 15.0671, 15.0321, 15.291, 15.0216, 15.3193,
    14.4342, 15.038, 14.1148, 15.3817, 14.548, 10.8326, 8.0954, 13.6284, 11.0068, 14.3937, 9.2586, 11.6913,
    8.5643, 9.6737, 13.4113, 9.4643, 13.7689, 11.9565, 10.0773, 10.0132, 10.3784, 8.348, 10.1891, 10.9498,
    10.3423, 8.8347, 11.3173, 11.1653, 15.737, 9.2436, 8.7771, 15.4795, 8.9306, 12.189, 9.4248, 15.5958,
    9.0006, 11.0869, 8.4349, 9.0594]
WIND_TORQUE = [
    15.2824, 10.1389, 10.4736, 10.4935, 14.8037, 12.8634, 10.7408, 8.2533, 10.9637, 11.796, 8.75, 15.745,
    10.0873, 12.1933, 9.8888, 12.2849, 15.0264, 9.9655, 10.7696, 15.0267, 13.9239, 9.0936, 15.7637, 15.9267,
    8.0469, 11.9184, 11.1642, 14.9177, 15.083, 12.9233, 14.9045, 11.2355, 13.7044, 12.5293, 14.1841, 14.6535,
    8.4062, 12.4601, 13.1176, 9.1741, 12.5218, 10.3431, 13.6069, 15.0338, 14.509, 8.4458, 15.6163, 12.815,
    14.4827, 8.2882, 15.8041, 9.1973, 10.1748, 8.1423, 13.747, 10.6791, 15.3586, 10.3256, 15.0086, 13.0361,
    10.3912, 9.1909, 12.9705, 11.878]
WIND_OVERSPEED = [
    9.2199, 8.2249, 10.2838, 14.6441, 8.7939, 8.1527, 15.9924, 15.9718, 15.8801, 9.8004, 14.638, 9.1449,
    11.0152, 8.0158, 8.7619, 15.201, 13.2758, 8.7335, 9.7097, 15.0671, 15.0321, 15.291, 15.0216, 15.3193,
    14.4342, 15.038, 14.1148, 15.3817, 14.548, 10.8326, 8.0954, 13.6284, 11.0068, 14.3937, 9.2586, 11.6913,
    8.5643, 9.6737, 13.4113, 9.4643, 13.7689, 11.9565, 10.0773, 10.0132, 10.3784, 8.348, 10.1891, 10.9498,
    10.3423, 8.8347, 11.3173, 11.1653, 15.737, 9.2436, 8.7771, 15.4795, 8.9306, 12.189, 9.4248, 15.5958,
    9.0006, 11.0869, 8.4349, 9.0594]
WIND_TRACKING = [
    15.1093, 15.6301, 11.1699, 11.7259, 12.7729, 10.0321, 13.3714, 15.7211, 12.4403, 13.1322, 10.8508, 8.1568,
    15.8767, 15.9427, 8.2666, 15.1344, 10.6722, 13.9296, 8.4304, 14.3903, 11.7096, 13.4104, 8.2524, 15.2226,
    12.8114, 15.6928, 11.8854, 8.5818, 10.6059, 14.3204, 8.0307, 11.8105, 15.3333, 11.93, 11.5376, 14.799,
    12.3235, 14.9034, 8.1569, 11.8761, 9.2369, 10.0757, 13.5487, 9.0025, 14.4855, 8.4506, 14.063, 15.2646,
    11.2105, 9.3655, 9.113, 15.8027, 11.6759, 15.3408, 15.6589, 10.5693, 12.745, 9.9463, 12.7214, 8.6497,
    15.4186, 13.576, 15.1186, 8.2755]

PROBLEMS = [
    Problem("turbine_pitch", TURBINE, "always[30,630] theta <= 20.8", counterexample={"v": WIND_PITCH},
            landscape="smooth",
            tags=("archcomplike",),
            description="Like ARCH-COMP WT1: the pitch stays below 20.8 deg. Only a strong gust after a lull, "
                        "when the rotor runs fast, needs that much pitch."),
    Problem("turbine_torque", TURBINE, "always[30,630] Mg >= 13", counterexample={"v": WIND_TORQUE}, landscape="smooth",
            tags=("archcomplike",),
            description="Like ARCH-COMP WT2 (lower bound): the generator torque stays above 13 kNm. A sudden "
                        "lull at full pitch slows the rotor below its optimal speed."),
    Problem("turbine_overspeed", TURBINE, "always[30,630] W <= 13.8", counterexample={"v": WIND_OVERSPEED},
            landscape="smooth",
            tags=("archcomplike",),
            description="Like ARCH-COMP WT3: the rotor speed stays below 13.8 rpm. The pitch rate limit lets a "
                        "fast rise of the wind speed overspeed the rotor."),
    Problem("turbine_tracking", TURBINE, "always[30,629] eventually[0,1] |theta - theta_d| <= 2.5",
            counterexample={"v": WIND_TRACKING},
            landscape="multimodal", tags=("archcomplike",),
            description="Like ARCH-COMP WT4: the pitch is never more than 2.5 deg from its demand for over 1 s. "
                        "The demand must change faster than the 4 deg/s the pitch can follow, for long enough."),
]
