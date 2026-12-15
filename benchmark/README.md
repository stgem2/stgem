# Synthetic falsification benchmark

74 falsification problems written in Python only (no MATLAB), a harness that runs a test suite generator on them
and records the results, and a report that summarizes and compares results. Use it to check that a change to stgem
does not make falsification worse, and to develop and tune test suite generators.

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
  factory chooses another one (see below).
- **The requirement**: an STL formula over the input and output names.

The function of a system takes its inputs by name: parameters as numbers (or sequences), signals as arrays of
samples at `System.times()`, every `sampling_period` from 0 to the horizon. It returns a dictionary of outputs:
numbers for a static system, arrays of samples for a dynamic one. `System.execute(values, parametrization)` runs
it from control points. [stgem_sut.py](stgem_sut.py) turns a problem and a parametrization into a stgem SUT; it is
the only part of the problem definitions that depends on stgem. `python -m benchmark.problems_table --json`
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

## Running the benchmark

From the repository root, in the stgem virtual environment:

```shell
# One test suite generator, all problems, 10 seeds, 300 tests per run, results appended to a JSON lines file.
python -m benchmark.run --testsuitegenerator OGAN --budget 300 --seeds 10 --workers 8 --out benchmark/results/ogan.jsonl

# A subset of the problems.
python -m benchmark.run --testsuitegenerator Random --problems 'sphere*' tank_low --out results/random.jsonl
python -m benchmark.run --testsuitegenerator OGAN --landscapes smooth deceptive --out results/ogan-smooth.jsonl

# Tuning: options are deep-merged into the test suite generator's parameters. The label names the configuration in reports.
python -m benchmark.run --testsuitegenerator OGAN --label ogan-de150 \
    --options '{"model_parameters": {"train_settings": {"discriminator_epochs": 150}}}' --out results/de150.jsonl
```

Each test suite generator is a module of [testsuitegenerators/](testsuitegenerators), one per test suite generator; [testsuitegenerator.py](testsuitegenerator.py) finds and
builds them. In stgem, a test suite generator decides when to
explore and when to exploit, and a test generator proposes the next test. They do not combine freely: only the two
explore-exploit suite generators accept any test generator, while the others build their own.

- `Random`, `OGAN`, `WOGAN` and `BO` are what `stgem.task.falsify` does with that `exploit_generator`.
  `OGAN` is falsify's default: 20 % random search, then OGAN.
- `BO_E5` is `BO` with 5 % of the budget for random exploration instead of 20 %; option `exploration` changes
  the share, `generator_parameters` and `model_parameters` go to the BO generator and its GP.
- `ExploreExploit` puts any test generator inside an explore-exploit suite generator. Its options:
  - `generator`: any registered test generator: `Random`, `OGAN` (default), `WOGAN` or `BO`;
  - `generator_parameters` and `model_parameters`: deep-merged into the defaults that falsify uses;
  - `suite`: `explore_exploit` (default, `ExploreExploitOneGoal`) or `probabilistic`
    (`ProbabilisticExploreExploitOneGoal`, which explores with probability min robustness + 0.05);
  - `exploration` (default 0.2) and `training` (default 1.0): shares of the budget.

  With no options it is the same test suite generator as `OGAN`.
- `OGAN_TSG`, `WOGAN_TSG` and `CFOGAN_TSG` are the suite generators that build their own
  generator, with their "default" preset (CFOGAN: "cf"). Options are deep-merged into the preset. CFOGAN runs
  without transfer learning, so runs do not share weights through files.
- A new test suite generator is a new module in [testsuitegenerators/](testsuitegenerators) and needs no other change: write a factory
  `factory(problem, budget, **options)` that returns the keyword arguments for `falsify`
  (`{"exploit_generator": ...}` or `{"test_suite_generator": ...}`) and register it with
  `@testsuitegenerator("Name", options=(...))` from `benchmark.testsuitegenerator`. `options` lists the options it accepts (`None`:
  any); `alpha=True` marks a draft. A module that builds a stgem test generator also registers the builder with
  `@generator("Name")`, which makes it available to `ExploreExploit`. The harness imports every module of the
  package, so the name works on the command line at once.
- A factory outside this repository needs no registration: pass `--testsuitegenerator mymodule:factory`.
- A factory may choose its own parametrization of the signal inputs, as an ARCH-COMP instance 1 entry does: it adds
  `"parametrization"` to the keyword arguments it returns, a dictionary from signal input names (of
  `problem.system.signal_inputs`) to `PiecewiseConstant`/`PiecewiseLinear` objects or their dictionary form, e.g.
  `{"throttle": {"type": "piecewise_linear", "pieces": 30}}`. Inputs it does not name keep the default. The record
  of the run then stores the `parametrization` and the resulting `input_dimension`. The counterexamples and the
  calibration are for the default parametrization.

```shell
# WOGAN inside the probabilistic explore-exploit suite generator.
python -m benchmark.run --testsuitegenerator ExploreExploit --label wogan-prob \
    --options '{"generator": "WOGAN", "suite": "probabilistic"}' --out results/wogan-prob.jsonl
```

A run stops at the first falsifying test (robustness <= 0, stgem's convention) or when the budget is used. Runs
execute in parallel processes, with one torch thread each. A run is identified by its problem, test suite generator, options,
budget and seed. Runs already in the output file are skipped, so an interrupted benchmark continues where it stopped.
`--history` also stores the robustness of every test, for anytime-performance curves. The harness refuses to run
when the `CICD` environment variable is set, because stgem then uses faster, different parameters.

Each line of the output file is one run: `problem`, `landscape`, `input_dimension`, `testsuitegenerator`, `options`,
`budget`, `seed`, `falsified`, `tests_to_falsify` (1-based index of the first falsifying test), `executed_tests`,
`min_robustness` (scaled, as the test suite generator sees it), `wall_time_s`, `error`, the stgem version and commit, the
Python version and the time. The machine is described by `os`, `arch`, `cpu` and `cpu_count`, plus an optional
`--machine` name. The harness records no host name, and it removes local paths from error messages and tracebacks,
so that result files can be published. `factory` and `factory_sha256` name the factory and hash the file that defines it: the stgem commit
does not cover a factory outside this repository, so the report warns when the runs of one configuration come from
different versions of that file.

Same seed, same machine, same result: the runs are deterministic. Results differ slightly between machines (torch
numerics), so compare runs made on the same machine.

## Reports

```shell
# Summary: one column per configuration, "falsified/runs (median tests to falsify)" per problem,
# and the falsification rate over all problems and per landscape.
python -m benchmark.report results/ogan.jsonl results/random.jsonl [--markdown]

# Regression check: is the candidate worse than the baseline?
python -m benchmark.report --compare results/main-ogan.jsonl results/branch-ogan.jsonl --fail-on-regression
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

To check a change to stgem: run the same test suite generator, budget and seeds on main and on the branch, on the same machine,
then compare. With OGAN at a budget of 300, one run takes 10-60 s, so the 50 original problems x 30 seeds take about
70 minutes on 14 cores; all 74 take about 1.5 times as long. The power table above was simulated for the 50 original
problems.

## Calibration

```shell
python -m benchmark.calibrate --samples 50000 [--problems ...]
```

This samples each problem uniformly at random and updates [calibration.json](calibration.json). Run it after adding
or changing a problem. It also records how informative the robustness is: its quantiles and its number of distinct
values over the samples.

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
3. Run `pytest tests/synthetic_benchmark` and `python -m benchmark.calibrate --problems <id>`, then update
   PROBLEMS.md (`python -m benchmark.problems_table > benchmark/PROBLEMS.md`).

## Baseline results

The baselines cover the 50 original problems; the ARCH-COMP analogues have none yet. `report --compare` only
compares the problems that both files contain.

[results/](results) holds the baselines, made on a MacBook with an Apple M5 Pro (15 cores, 14 workers) at benchmark commit 977b7c8, on top of main
d7d7d6d (stgem 2.1.4 with the float32 fix of PR #24 and the changes of PRs #21 and #22), 30 seeds, budget 300:

| configuration | falsification rate | mean tests per run | wall time per run |
|---|---|---|---|
| Random (`random-300.jsonl`) | 0.18 | 270 | 0.6 s |
| OGAN, falsify's default (`ogan-300.jsonl`) | 0.48 | 195 | 41 s |

Falsification rate per landscape (Random / OGAN): smooth 0.17 / 0.61, multimodal 0.18 / 0.47, staircase 0.11 / 0.33,
plateau 0.29 / 0.34, deceptive 0.19 / 0.32. No run ended in an error.

OGAN is far better than random search on smooth problems, and less so on plateau and deceptive ones. On hole_d3 it
is significantly worse than random search (after Holm's correction); rosenbrock_d2, trap_d2 and room_heater_on are
marked worse without correction. Neither test suite generator solved sphere_d20, rastrigin_d6 or spring_decay in any run, and
OGAN solved ellipsoid_d6 and car_rpm_speed in only 1 of 30 runs; these problems leave room for better test suite generators.

Compared with the earlier baseline on main 6f4b3e3 (`git log -- benchmark/results`), Random is identical and OGAN
is unchanged overall (0.485 -> 0.482, p = 0.39). Before the float32 fix, 28 of the 60 OGAN pendulum runs crashed;
now OGAN falsifies pendulum_half in 29 of 30 runs and pendulum_swing_up in 21 of 30.
