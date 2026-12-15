# The stgem harness for Falsipy

The harness that runs stgem's test suite generators on the problems of [Falsipy](https://github.com/stgem2/falsipy),
the calibration of the problems, and baseline results. Use it to check that a change to stgem does not make
falsification worse, and to develop and tune test suite generators. [sut.py](sut.py) turns a problem, under its
default parametrization or another one, into a stgem system under test.

## Which Falsipy

Install Falsipy as described in [../README.md](../README.md): a clone installed with `pip install -e`, or the
version that stgem pins. Every run records the Falsipy version and commit (`falsipy_version`, `falsipy_commit`, with
`+dirty` for a checkout with changes), and the hash of its problem's file.

## Running the benchmark

From the repository root, in the stgem virtual environment:

```shell
# One test suite generator, all problems, 10 seeds, 300 tests per run, results appended to a JSON lines file.
python -m benchmark.stgem.run --testsuitegenerator OGAN --budget 300 --seeds 10 --workers 8 --out benchmark/stgem/results/ogan.jsonl

# A subset of the problems.
python -m benchmark.stgem.run --testsuitegenerator Random --problems 'sphere*' tank_low --out results/random.jsonl
python -m benchmark.stgem.run --testsuitegenerator OGAN --landscapes smooth deceptive --out results/ogan-smooth.jsonl

# Tuning: options are deep-merged into the test suite generator's parameters. The label names the configuration in reports.
python -m benchmark.stgem.run --testsuitegenerator OGAN --label ogan-de150 \
    --options '{"model_parameters": {"train_settings": {"discriminator_epochs": 150}}}' --out results/de150.jsonl
```

Each test suite generator is a module of [testsuitegenerators/](testsuitegenerators), one per test suite generator;
[testsuitegenerator.py](testsuitegenerator.py) finds and builds them. In stgem, a test suite generator decides when
to explore and when to exploit, and a test generator proposes the next test. They do not combine freely: only the
two explore-exploit suite generators accept any test generator, while the others build their own.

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
- A new test suite generator is a new module in [testsuitegenerators/](testsuitegenerators) and needs no other
  change: write a factory `factory(problem, budget, **options)` that returns the keyword arguments for `falsify`
  (`{"exploit_generator": ...}` or `{"test_suite_generator": ...}`) and register it with
  `@testsuitegenerator("Name", options=(...))` from `benchmark.stgem.testsuitegenerator`. `options` lists the
  options it accepts (`None`: any); `alpha=True` marks a draft. A module that builds a stgem test generator also
  registers the builder with `@generator("Name")`, which makes it available to `ExploreExploit`. The harness imports
  every module of the package, so the name works on the command line at once.
- A factory outside this repository needs no registration: pass `--testsuitegenerator mymodule:factory`.
- A factory may choose its own parametrization of the signal inputs, as an ARCH-COMP instance 1 entry does: it adds
  `"parametrization"` to the keyword arguments it returns, a dictionary from signal input names (of
  `problem.system.signal_inputs`) to `PiecewiseConstant`/`PiecewiseLinear` objects or their dictionary form, e.g.
  `{"throttle": {"type": "piecewise_linear", "pieces": 30}}`. Inputs it does not name keep the default. The record
  of the run then stores the `parametrization` and the resulting `input_dimension`. The counterexamples and the
  calibration are for the default parametrization.

```shell
# WOGAN inside the probabilistic explore-exploit suite generator.
python -m benchmark.stgem.run --testsuitegenerator ExploreExploit --label wogan-prob \
    --options '{"generator": "WOGAN", "suite": "probabilistic"}' --out results/wogan-prob.jsonl
```

A run stops at the first falsifying test (robustness <= 0, stgem's convention) or when the budget is used. Runs
execute in parallel processes, with one torch thread each. A run is identified by its problem, the hash of the
problem's file (`problem_sha256`), test suite generator, options, budget and seed. Runs already in the output file
are skipped, so an interrupted benchmark continues where it stopped, and after a change to a problem file only the
problems of that file run again. `--history` also stores the robustness of every test, for anytime-performance
curves. The harness refuses to run when the `CICD` environment variable is set, because stgem then uses faster,
different parameters.

Same seed, same machine, same result: the runs are deterministic. Results differ slightly between machines (torch
numerics), so compare runs made on the same machine.

Each line of the output file is one run: `problem`, `landscape`, `input_dimension`, `testsuitegenerator`, `options`,
`budget`, `seed`, `falsified`, `tests_to_falsify` (1-based index of the first falsifying test), `executed_tests`,
`min_robustness` (scaled, as the test suite generator sees it), `wall_time_s`, `error`, the stgem version and
commit, the Python version and the time. The machine is described by `os`, `arch`, `cpu` and `cpu_count`, plus an
optional `--machine` name. The harness records no host name, and it removes local paths from error messages and
tracebacks, so that result files can be published. `factory` and `factory_sha256` name the factory and hash the file
that defines it: the stgem commit does not cover a factory outside this repository, so the report warns when the
runs of one configuration come from different versions of that file.

## Checking a change to stgem

To check a change to stgem: run the same test suite generator, budget and seeds on main and on the branch, on the
same machine, then compare. With OGAN at a budget of 300, one run takes 10-60 s, so the 50 original problems x 30
seeds take about 70 minutes on 14 cores; all 74 take about 1.5 times as long. The power table above was simulated
for the 50 original problems.


## Calibration

```shell
python -m benchmark.stgem.calibrate --samples 50000 [--problems ...] [--stale]
```

This samples each problem uniformly at random and updates Falsipy's `calibration.json`, with the hash of each
problem's file. That must be a Falsipy checkout installed with `pip install -e`, so that the calibration can be
committed there; the script refuses to write into an installed package (give `--out` otherwise). Run it after adding
or changing a problem: `--stale` selects the problems whose calibration is missing or was made with another version
of their file. It also records how informative the robustness is: its quantiles and its number of distinct values
over the samples. `pytest tests/synthetic_benchmark` checks that every counterexample falsifies its requirement,
which Falsipy cannot check on its own.

## Baseline results

The baselines in [results/](results) cover the 50 original problems; [results/roihu/](results/roihu) covers all 74
(see [All 74 problems on Roihu](#all-74-problems-on-roihu)). `report --compare` only compares the problems that both
files contain. The baseline records were made before problem hashes were
recorded and have been stamped since: with the current hash, since those problems compute exactly what they did,
except for `debounce`. Its timer has since been fixed (it now starts at 0, so it stays within its declared range),
so its runs carry the hash of the old `logic.py` and the report leaves them out.

[results/](results) holds the baselines, made on a MacBook with an Apple M5 Pro (15 cores, 14 workers) at benchmark
commit 977b7c8, on top of main d7d7d6d (stgem 2.1.4 with the float32 fix of PR #24 and the changes of PRs #21 and
#22), 30 seeds, budget 300:

| configuration | falsification rate | mean tests per run | wall time per run |
|---|---|---|---|
| Random (`random-300.jsonl`) | 0.18 | 270 | 0.6 s |
| OGAN, falsify's default (`ogan-300.jsonl`) | 0.48 | 195 | 41 s |

Falsification rate per landscape (Random / OGAN): smooth 0.17 / 0.61, multimodal 0.18 / 0.47, staircase 0.11 / 0.33,
plateau 0.29 / 0.34, deceptive 0.19 / 0.32. No run ended in an error.

OGAN is far better than random search on smooth problems, and less so on plateau and deceptive ones. On hole_d3 it
is significantly worse than random search (after Holm's correction); rosenbrock_d2, trap_d2 and room_heater_on are
marked worse without correction. Neither test suite generator solved sphere_d20, rastrigin_d6 or spring_decay in any
run, and OGAN solved ellipsoid_d6 and car_rpm_speed in only 1 of 30 runs; these problems leave room for better test
suite generators.

Compared with the earlier baseline on main 6f4b3e3 (`git log -- benchmark/results benchmark/stgem/results`), Random
is identical and OGAN is unchanged overall (0.485 -> 0.482, p = 0.39). Before the float32 fix, 28 of the 60 OGAN
pendulum runs crashed; now OGAN falsifies pendulum_half in 29 of 30 runs and pendulum_swing_up in 21 of 30.

### All 74 problems on Roihu

[results/roihu/](results/roihu) holds runs of seven test suite generators on all 74 problems of Falsipy 0.1.0, 30
seeds, budget 300, made at stgem main b044542 on CSC's Roihu supercomputer (AMD EPYC 9965, one process per run,
256 runs at a time; `--machine roihu-cpu`). [REPORT.md](results/roihu/REPORT.md) is the full `falsipy.report` table.
No run ended in an error.

| configuration | falsification rate | mean tests per run | wall time per run |
|---|---|---|---|
| Random (`random-300.jsonl`) | 0.33 | 236 | 2.3 s |
| OGAN (`ogan-300.jsonl`) | 0.59 | 164 | 95 s |
| OGAN_TSG (`ogan-tsg-300.jsonl`) | 0.55 | 180 | 101 s |
| WOGAN (`wogan-300.jsonl`) | 0.64 | 181 | 16 s |
| WOGAN_TSG (`wogan-tsg-300.jsonl`) | 0.59 | 186 | 9 s |
| BO (`bo-300.jsonl`) | 0.84 | 114 | 355 s |
| BO_E5 (`bo-e5-300.jsonl`) | 0.83 | 94 | 378 s |

The 24 ARCH-COMP analogues are easier than the 50 original problems: random search falsifies 0.63 of their runs
against 0.18. On the 50 original problems the rates agree with the Mac baselines above (Random 0.18, OGAN 0.49,
BO 0.83, BO_E5 0.81, WOGAN 0.57, WOGAN_TSG 0.50, OGAN_TSG 0.40), and Random gives exactly the same runs as on the
Mac except on `debounce`, whose problem has changed since. Comparing OGAN with its Mac baseline (`report --compare`)
finds no significant difference (0.472 -> 0.480, p = 0.77). No test suite generator solved `condenser_band` in any
run.

Wall times are those of a fully loaded node and are about three times those of a MacBook core: compare them only
with other runs on Roihu. BO is slow on the high-dimensional problems: a run of BO on `car_speed_fine` (62 inputs)
takes up to an hour there.
