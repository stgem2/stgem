# Synthetic falsification benchmark

50 falsification problems written in Python only (no MATLAB), a harness that runs a falsification algorithm on them
and records the results, and a report that summarizes and compares results. Use it to check that a change to stgem
does not make falsification worse, and to develop and tune algorithms.

## Problems

A problem is a Python function, the system under test (SUT), and an STL requirement on its inputs and outputs. The
problem files in [problems/](problems) contain only the SUTs and the requirements: nothing in them runs a
falsification. Several problems share the same SUT with different requirements.

Each problem also has a **counterexample**, an input that violates the requirement with a strictly negative
robustness. It proves that the problem is falsifiable. `tests/synthetic_benchmark` checks every counterexample. The
harness never shows the counterexample to the algorithm.

The problems vary in three ways:

- **Input dimension**: from 1 to 30 values. Signal inputs count one value per control point.
- **Landscape**: how much the robustness tells the algorithm about where the falsifying inputs are.

  | landscape | meaning | problems |
  |---|---|---|
  | smooth | robustness decreases steadily towards the falsifying inputs | 21 |
  | multimodal | many local minima; the gradient helps locally | 12 |
  | deceptive | the broad trend of the robustness leads away from the falsifying inputs | 6 |
  | staircase | robustness is piecewise constant: coarse, step-wise information | 5 |
  | plateau | robustness is flat almost everywhere: little or no information | 6 |

- **Difficulty**: [calibration.json](calibration.json) gives, for each problem, the fraction of uniformly random
  inputs that falsify it (estimated from 50 000 samples). It also gives the probability that random search succeeds
  within 300 and 1500 tests. The problems range from sanity checks that random search almost always solves to
  problems it practically never solves. Those can only be solved by an algorithm that uses the robustness.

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

[PROBLEMS.md](PROBLEMS.md) lists every problem with its requirement and difficulty.

## Running the benchmark

From the repository root, in the stgem virtual environment:

```shell
# One algorithm, all problems, 10 seeds, 300 tests per run, results appended to a JSON lines file.
python -m benchmark.run --algorithm OGAN --budget 300 --seeds 10 --workers 8 --out benchmark/results/ogan.jsonl

# A subset of the problems.
python -m benchmark.run --algorithm Random --problems 'sphere*' tank_low --out results/random.jsonl
python -m benchmark.run --algorithm OGAN --landscapes smooth deceptive --out results/ogan-smooth.jsonl

# Tuning: options are deep-merged into the algorithm's parameters. The label names the configuration in reports.
python -m benchmark.run --algorithm OGAN --label ogan-de150 \
    --options '{"model_parameters": {"train_settings": {"discriminator_epochs": 150}}}' --out results/de150.jsonl
```

The algorithms are listed in [algorithms.py](algorithms.py). In stgem, a test suite generator decides when to
explore and when to exploit, and a test generator proposes the next test. They do not combine freely: only the two
explore-exploit suite generators accept any test generator, while the others build their own.

- `Random`, `OGAN`, `WOGAN`, `BO` and `Diffusion` are what `stgem.task.falsify` does with that `exploit_generator`.
  `OGAN` is falsify's default: 20 % random search, then OGAN.
- Diffusion (`Diffusion`, `Diffusion_TSG`, and `ExploreExploit` with `"generator": "Diffusion"`) is **alpha**: a
  draft in stgem. It runs, and the harness warns when it is used, but its results do not represent a finished
  algorithm.
- `ExploreExploit` puts any test generator inside an explore-exploit suite generator. Its options:
  - `generator`: `Random`, `OGAN` (default), `WOGAN`, `Diffusion` or `BO`;
  - `generator_parameters` and `model_parameters`: deep-merged into the defaults that falsify uses;
  - `suite`: `explore_exploit` (default, `ExploreExploitOneGoal`) or `probabilistic`
    (`ProbabilisticExploreExploitOneGoal`, which explores with probability min robustness + 0.05);
  - `exploration` (default 0.2) and `training` (default 1.0): shares of the budget.

  With no options it is the same algorithm as `OGAN`.
- `OGAN_TSG`, `WOGAN_TSG`, `Diffusion_TSG` and `CFOGAN_TSG` are the suite generators that build their own
  generator, with their "default" preset (CFOGAN: "cf"). Options are deep-merged into the preset. CFOGAN runs
  without transfer learning, so runs do not share weights through files.
- A new algorithm needs no change to the benchmark: write a factory `factory(problem, budget, **options)` that
  returns the keyword arguments for `falsify` (`{"exploit_generator": ...}` or `{"test_suite_generator": ...}`) and
  pass `--algorithm mymodule:factory`.

```shell
# WOGAN inside the probabilistic explore-exploit suite generator.
python -m benchmark.run --algorithm ExploreExploit --label wogan-prob \
    --options '{"generator": "WOGAN", "suite": "probabilistic"}' --out results/wogan-prob.jsonl
```

A run stops at the first falsifying test (robustness <= 0, stgem's convention) or when the budget is used. Runs
execute in parallel processes, with one torch thread each. A run is identified by its problem, algorithm, options,
budget and seed. Runs already in the output file are skipped, so an interrupted benchmark continues where it stopped.
`--history` also stores the robustness of every test, for anytime-performance curves. The harness refuses to run
when the `CICD` environment variable is set, because stgem then uses faster, different parameters.

Each line of the output file is one run: `problem`, `landscape`, `input_dimension`, `algorithm`, `options`,
`budget`, `seed`, `falsified`, `tests_to_falsify` (1-based index of the first falsifying test), `executed_tests`,
`min_robustness` (scaled, as the algorithm sees it), `wall_time_s`, `error`, the stgem version and commit, the host
and the time. `factory` and `factory_sha256` name the factory and hash the file that defines it: the stgem commit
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
  whether it needs more tests. A problem with p < alpha is marked `worse`; with 50 problems and two tests each,
  about 5 problems get this mark by chance alone, so treat it as a hint. A problem is marked `WORSE` only if it stays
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

To check a change to stgem: run the same algorithm, budget and seeds on main and on the branch, on the same machine,
then compare. With OGAN at a budget of 300, one run takes 10-60 s, so 50 problems x 30 seeds take about 70 minutes on
14 cores.

## Calibration

```shell
python -m benchmark.calibrate --samples 50000 [--problems ...]
```

This samples each problem uniformly at random and updates [calibration.json](calibration.json). Run it after adding
or changing a problem. It also records how informative the robustness is: its quantiles and its number of distinct
values over the samples.

## Adding a problem

1. Write the SUT as a Python function with stgem feature annotations, in an existing file of `problems/` or a new
   one (add new files to `MODULES` in `problems/__init__.py`). A signal input arrives as its control points: call
   `benchmark.problem.signal(feature, control_points)` to get the sampled signal. Declare output ranges that are
   never exceeded: stgem raises an error for an output outside its range, and the ranges scale the robustness.
2. Add a `Problem` with a unique id, the requirement, a counterexample and the landscape. For an integer output, use
   a threshold halfway between integers (`count < 4.5`). Otherwise reaching the threshold exactly gives robustness
   0, and the counterexample test requires a strictly negative robustness.
3. Run `pytest tests/synthetic_benchmark` and `python -m benchmark.calibrate --problems <id>`, then update
   PROBLEMS.md (`python -m benchmark.problems_table > benchmark/PROBLEMS.md`).

## Baseline results

[results/](results) holds the baselines, made on a MacBook (14 workers) with the stgem code of commit 6f4b3e3 of
main (stgem 2.1.4), 30 seeds, budget 300. Seeds 1-10 were run at benchmark commit 2823e02 and seeds 11-30 at 98aed4f;
the two differ only in the benchmark files, not in stgem.

| configuration | falsification rate | mean tests per run | wall time per run |
|---|---|---|---|
| Random (`random-300.jsonl`) | 0.18 | 270 | 0.5 s |
| OGAN, falsify's default (`ogan-300.jsonl`) | 0.49 | 193 | 39 s |

Falsification rate per landscape (Random / OGAN): smooth 0.17 / 0.61, multimodal 0.18 / 0.48, staircase 0.11 / 0.36,
plateau 0.29 / 0.36, deceptive 0.19 / 0.30.

OGAN is far better than random search on smooth problems, and less so on plateau and deceptive ones. On hole_d3 it
is significantly worse than random search (after Holm's correction); rosenbrock_d2, trap_d2 and room_heater_on are
marked worse without correction. Neither algorithm solved 5 problems in any run (sphere_d20, ellipsoid_d6,
rastrigin_d6, spring_decay, car_rpm_speed); they leave room for better algorithms.

39 of the 60 OGAN runs on pendulum_half and pendulum_swing_up end in an AssertionError, an stgem bug and not a
benchmark problem: OGAN's float32 outputs of exactly -1 or 1 pack back to just outside [-1, 1] for some input ranges,
and `SearchSpace.record` then fails (stgem issue #23, fixed by PR #24). The report ignores those runs, so the
pendulum rates above count only the runs that finished, and they are probably too optimistic. Rerun the OGAN
baseline once the fix is merged.
