"""A room heated by a radiator under an on/off thermostat (a hybrid system).

Room temperature T and radiator temperature R (time in minutes):

    dT/dt = 0.08 (R - T) - (0.005 + 0.02 w) (T - T_out)
    dR/dt = 4 heater - 0.4 (R - T)

The thermostat switches the heater on below 19 C and off above 21 C. The
radiator stores heat, so the room keeps warming after the heater switches off
(overshoot). Inputs: outside temperature T_out in [-25, 15] C and window
opening w in [0, 1], piecewise constant signals with 6 pieces of 10 min over
60 min (12 values). Outputs: T and heater (0 or 1).
"""

import numpy as np

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal

from benchmark.problem import Problem, signal

DT = 0.5
T_OUT = PiecewiseConstantSignal(piece_durations=[10] * 6, sampling_period=DT, min_value=-25, max_value=15)
WINDOW = PiecewiseConstantSignal(piece_durations=[10] * 6, sampling_period=DT, min_value=0, max_value=1)


def simulate(t_out, window, substeps=5):
    n = len(t_out)
    temperature = np.empty(n)
    heater_state = np.empty(n)
    room, radiator, heater = 20.0, 20.0, 0.0
    h = DT / substeps
    for i in range(n):
        if room < 19:
            heater = 1.0
        elif room > 21:
            heater = 0.0
        temperature[i] = room
        heater_state[i] = heater
        for _ in range(substeps):
            d_room = 0.08 * (radiator - room) - (0.005 + 0.02 * window[i]) * (room - t_out[i])
            d_radiator = 4 * heater - 0.4 * (radiator - room)
            room += h * d_room
            radiator += h * d_radiator
    return temperature, heater_state


def room(t_out: T_OUT, window: WINDOW) \
        -> FeatureVector(features=[Signal("T", min_value=0, max_value=40),
                                   Signal("heater", min_value=0, max_value=1)]):
    t, t_out_values = signal(T_OUT, t_out)
    _, window_values = signal(WINDOW, window)
    temperature, heater = simulate(t_out_values, window_values)
    return [[t, temperature], [t, heater]]


PROBLEMS = [
    Problem("room_cold", room, "always[10,60] T > 15.3",
            counterexample={"t_out": [-25] * 6, "window": [1] * 6}, landscape="smooth",
            description="Cool the room below 15.3 C despite the heater: very cold and an open window."),
    Problem("room_overshoot", room, "always[0,60] T < 22.5",
            counterexample={"t_out": [3.1088, -13.3288, -14.4735, -23.1028, 14.8718, -9.3144],
                     "window": [0.2783, 0.9912, 0.577, 0.6368, 0.0183, 0.0921]},
            landscape="deceptive",
            description="Overshoot above 22.5 C: the outside must turn warm and the window close while the "
                        "radiator is hot. Cold outside helps the heater run but hurts the overshoot. The heater "
                        "switching makes the falsifying set thin (about 0.1 C wide in T_out)."),
    Problem("room_heater_on", room, "always[0,15] (heater > 0.5 -> eventually[0,45] heater < 0.5)",
            counterexample={"t_out": [-25] * 6, "window": [1] * 6}, landscape="plateau",
            description="Keep the heater on for 45 min in a row. The heater output is 0 or 1, so the "
                        "robustness has only two values."),
]
