# Falsipy: problems and reports

Falsipy is a synthetic falsification benchmark: 74 falsification problems written in Python only (no MATLAB),
described without reference to any falsification tool, and a report that summarizes and compares the results of
runs. This folder does not depend on stgem: a tool runs the problems through `System.execute` or the JSON export and
writes result files that the report reads. [../stgem](../stgem) runs stgem's test suite generators on the problems
and calibrates them.

## Problems

A problem is a system under test (SUT) and an STL requirement on its inputs and outputs. The problems are
described in plain Python, without reference to stgem or any other tool ([problem.py](problem.py)), in three parts:

- **The system** (`System`): a Python function and its declared inputs and outputs. An input is a `Parameter`, a
  constant chosen once per test (a number or a vector, each value in a range), or a `SignalInput`, a function of time
  over the system's horizon with values in a range. Each `Output` has bounds that it never exceeds. This is the
  input space of an ARCH-COMP *instance 1* problem: ranges only, no parametrization.
- **The parametrization** of the signal inputs (`PiecewiseConstant`, `PiecewiseLinear`): how a vector of control
  points becomes a signal. Each system has a default parametrization, which makes the problem an *instance 2*
  problem: every test suite generator searches the same finite input space. The benchmark uses the default unless a
  factory chooses another one (see [the stgem README](../stgem/README.md)).
- **The requirement**: an STL formula over the input and output names.

The function of a system takes its inputs by name: parameters as numbers (or sequences), signals as arrays of
samples at `System.times()`, every `sampling_period` from 0 to the horizon. It returns a dictionary of outputs:
numbers for a static system, arrays of samples for a dynamic one. `System.execute(values, parametrization)` runs
it from control points. [stgem/sut.py](../stgem/sut.py) turns a problem and a parametrization into a stgem SUT; it is
the only part of the problem definitions that depends on stgem. `python -m benchmark.falsipy.problems_table --json`
exports all problems, with their input spaces and default parametrizations, for other tools.

The problem files in [problems/](problems) contain only the systems and the requirements: nothing in them runs a
falsification. Several problems share the same system with different requirements.

Each problem also has a **counterexample**, an input that violates the requirement with a strictly negative
robustness. It proves that the problem is falsifiable. `tests/synthetic_benchmark` checks every counterexample. The
harness never shows the counterexample to the test suite generator.

The problems vary in three ways:

- **Input dimension**: from 1 to 30 values. Signal inputs count one value per control point.
- **Landscape**: how much the robustness tells the test suite generator about where the falsifying inputs are.

  | landscape | meaning | problems |
  |---|---|---|
  | smooth | robustness decreases steadily towards the falsifying inputs | 33 |
  | multimodal | many local minima; the gradient helps locally | 18 |
  | deceptive | the broad trend of the robustness leads away from the falsifying inputs | 9 |
  | staircase | robustness is piecewise constant: coarse, step-wise information | 5 |
  | plateau | robustness is flat almost everywhere: little or no information | 9 |

- **Difficulty**: [calibration.json](calibration.json) gives, for each problem, the fraction of uniformly random
  inputs that falsify it (estimated from 50 000 samples, 20 000 for the slowest systems). It also gives the
  probability that random search succeeds within 300 and 1500 tests. The problems range from sanity checks that
  random search almost always solves to problems it practically never solves. Those can only be solved by a test
  suite generator that uses some sort of adaptive testing.

| file | SUT | inputs |
|---|---|---|
| [static_smooth.py](problems/static_smooth.py) | bowls, Rosenbrock, linear functions | 2-30 reals |
| [static_multimodal.py](problems/static_multimodal.py) | stgem's demo function, Rastrigin, Ackley, Schwefel, ... | 1-6 reals |
| [static_plateau.py](problems/static_plateau.py) | needles, a hole, a staircase, a combination lock, a gate | 3-6 reals |
| [static_deceptive.py](problems/static_deceptive.py) | traps, a misleading slope, requirements on 2-3 outputs | 2-5 reals |
| [tank.py](problems/tank.py) | water tank with inflow and valve | 2 signals, 12 values |
| [oscillator.py](problems/oscillator.py) | lightly damped spring (resonance), pendulum swing-up | 1 signal, 20 values |
| [transmission.py](problems/transmission.py) | car with a 4-speed automatic transmission | 2 signals, 12 values |
| [thermostat.py](problems/thermostat.py) | room with radiator and on/off thermostat (hybrid) | 2 signals, 12 values |
| [motor.py](problems/motor.py) | DC motor under PI control with saturation and windup | 2 signals, 10 values |
| [logic.py](problems/logic.py) | pulse counter, sequence lock, debounce timer, bucket | 1 signal, 12-20 values |
| [platoon.py](problems/platoon.py) | five cars with adaptive cruise control, string unstable | 2 signals, 20 values |
| [fuel.py](problems/fuel.py) | air-fuel ratio control with a wall film and a lambda sensor | 1 signal and 1 constant, 11 values |
| [maglev.py](problems/maglev.py) | magnetic levitation under a neural network controller | 1 signal, 8 values |
| [turbine.py](problems/turbine.py) | wind turbine with torque and pitch control, 630 s | 1 piecewise linear signal, 64 values |
| [condenser.py](problems/condenser.py) | steam condenser under PI pressure control, tiny input range | 1 signal, 20 values |
| [gcas.py](problems/gcas.py) | ground collision avoidance of a diving aircraft | 3 constants |

### ARCH-COMP analogues

The problems tagged `archcomplike` (`--tags archcomplike`) are analogues of the falsification benchmarks of
[ARCH-COMP](https://cps-vo.org/group/ARCH/FriendlyCompetition): simpler models written for this benchmark, with
requirements of the same shape and thresholds chosen so that every problem is falsifiable. They bring in what the
other problems lack: requirements nested three levels deep and conjunctions over several dynamic outputs, constant
inputs mixed with signals or alone, a long horizon with a high-dimensional input, a regulated output that must leave
a narrow band, and the same requirement under two parametrizations.

The models are our own, and so are most thresholds, so results on these problems are not comparable with
ARCH-COMP results. This holds even where the formula is the original one: `car_rpm_speed_4s` and `car_rpm_speed_8s`
use the formulas of AT6a and AT6b, but on a much simpler car. An ARCH-COMP name such as AT6a always means the original
benchmark ("Like ARCH-COMP AT6a"). If an analogue here is ever labelled with such a name, it gets the prefix `PY-`,
e.g. `PY-AT6a`, so that it cannot be mistaken for the original.

| original ARCH-COMP benchmark | analogues here | what they test |
|---|---|---|
| AT1, AT2, AT51-54, AT6a-c, AT6abc | `car_speed`, `car_rpm`, `car_gear1_stable`, `car_gear2_stable`, `car_kickdown`, `car_rpm_speed_4s`, `car_rpm_speed_8s`, `car_rpm_speed`, `car_rpm_speed_abc` | invariants, gear changes (two-valued robustness), implications whose premise must be kept true, a conjunction |
| instance 1 vs 2 | `car_speed_fine`, `car_kickdown_fine` | the same requirements with 30 piecewise linear pieces (62 values) instead of 6 constant pieces |
| AFC27, AFC29 | `fuel_rise_fall`, `fuel_normal` | a narrow band after events on an input signal, a constant input next to a signal |
| NN | `maglev_settle`, `maglev_overshoot` | an unstable plant, a network controller, `eventually always` recovery |
| CC1-CC5, CCx | `platoon_gap`, `platoon_close_up`, `platoon_lead_or_tail`, `platoon_settle`, `platoon_follow`, `platoon_collision` | requirements on several outputs, nesting up to `always eventually always` |
| WT1-WT4 | `turbine_pitch`, `turbine_torque`, `turbine_overspeed`, `turbine_tracking` | a 630 s horizon, 64 input values, tracking of a rate-limited actuator |
| SC | `condenser_band`, `condenser_band_narrow` | a tiny input range, a narrow band, resonance |
| F16 | `gcas_ground` | three constant inputs (one irrelevant), a thin falsifying corner |

[PROBLEMS.md](PROBLEMS.md) lists every problem with its requirement and difficulty, and every system with its
input space and default parametrization.

## Result files

A result file has one JSON object per line, one per run. The report uses these fields:

- `problem` (a problem id), `testsuitegenerator` (a name), `options` (a JSON object, may be empty), `label` (may be
  null) and `budget`: the report names a configuration by its label, or else by the test suite generator and its
  options, followed by the budget; each run of a configuration on a problem is one sample (one seed);
- `falsified` (true, false, or null after an error), `tests_to_falsify` (1-based index of the first falsifying test,
  null if not falsified) and `error` (null, or a message);
- `problem_sha256`, the hash of the file that defines the problem (`PROBLEM_SHA256[id]` in `falsipy.problems`);
- optionally `factory_sha256`, a hash of the code that built the test suite generator: the report warns when the runs
  of one configuration have different hashes.

The stgem harness writes more fields (see [the stgem README](../stgem/README.md)).

### Problem versions

Each problem file has a hash: the first 12 hex digits of the SHA-256 of the file, with line endings normalized. All
problems of a file share it, and a change to the file changes the hash of those problems only. A run records the
hash of its problem, and so does the calibration. Results with the same hash are for the same problem, so after a
change to one problem file only the problems of that file need new runs and a new calibration. Changes to
`problem.py` are not covered: they change how problems are described, not what they compute.

The report uses only the runs made with the current problem files and leaves out the others, with a warning. Runs
with no hash (made before it was recorded) are used for a problem only while it has no run with the current hash.
`--any-problem-version` uses all runs. PROBLEMS.md and the report show no difficulty for a problem whose calibration
was made with another version of its file.

## Reports

```shell
# Summary: one column per configuration, "falsified/runs (median tests to falsify)" per problem,
# and the falsification rate over all problems and per landscape.
python -m benchmark.falsipy.report results/ogan.jsonl results/random.jsonl [--markdown]

# Regression check: is the candidate worse than the baseline?
python -m benchmark.falsipy.report --compare results/main-ogan.jsonl results/branch-ogan.jsonl --fail-on-regression
```

The comparison has two levels:

- **Overall**, the regression gate. Two one-sided stratified permutation tests, over the problems that both files
  contain, ask whether the candidate's mean falsification rate is lower and whether it needs more tests (a failed
  run counting as budget + 1). Runs are shuffled between baseline and candidate only within a problem, so easy and
  hard problems are never mixed.
- **Per problem**. A Fisher exact test asks whether the candidate falsifies less often, and a Mann-Whitney U test
  whether it needs more tests. A problem with p < alpha is marked `worse`; with 74 problems and two tests each,
  about 7 problems get this mark by chance alone, so treat it as a hint. A problem is marked `WORSE` only if it stays
  significant after Holm's correction over all per-problem tests.

`--fail-on-regression` exits with 1 if an overall test is significant or a problem is `WORSE`.

How many seeds? Simulated with the overall rate test from the per-problem rates of the OGAN baseline (alpha = 0.05,
400 simulated comparisons per cell, so each value is within a few percentage points; a drop means the same drop in
falsification rate on every problem):

| seeds | false alarm (no change) | detects a drop of 0.03 | 0.05 | 0.10 |
|---|---|---|---|---|
| 10 | 3 % | 26 % | 63 % | 99 % |
| 20 | 6 % | 54 % | 88 % | 100 % |
| 30 | 3 % | 69 % | 98 % | 100 % |

Per problem, 10 seeds only detect large drops (a problem at 8/10 must fall to 3/10 to be marked; with 30 seeds,
24/30 to 17/30). Use 30 seeds for a regression check, and 10 seeds to screen many configurations while tuning, then
rerun the best ones with 30. `--seeds 30` on an existing file only runs the missing seeds.

## Adding a problem

1. Write the system's function in an existing file of `problems/` or a new one (add new files to `MODULES` in
   `problems/__init__.py`), and describe it with a `System`: its inputs with their ranges, its outputs with bounds
   that are never exceeded (stgem raises an error for an output outside its range, and the bounds scale the
   robustness), and for a dynamic system the horizon, the sampling period and the default parametrization of every
   signal input. A signal input arrives as its samples at `System.times()`.
2. Add a `Problem` with a unique id, the system, the requirement, a counterexample (control points under the
   default parametrization) and the landscape. For an integer output, use
   a threshold halfway between integers (`count < 4.5`). Otherwise reaching the threshold exactly gives robustness
   0, and the counterexample test requires a strictly negative robustness.
3. Run `python -m benchmark.stgem.calibrate --stale`, which calibrates the problems of every new or changed
   problem file, and `pytest tests/synthetic_benchmark`, then update PROBLEMS.md
   (`python -m benchmark.falsipy.problems_table > benchmark/falsipy/PROBLEMS.md`). The same applies after changing
   a problem: existing results for the problems of that file no longer count, and new runs are needed.
