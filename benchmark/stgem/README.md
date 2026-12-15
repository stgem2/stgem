# The stgem harness for Falsipy

The harness that runs stgem's test suite generators on the problems of [Falsipy](https://github.com/stgem2/falsipy),
the calibration of the problems, and reference results. Use it to check that a change to stgem does not make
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
same machine, then compare. With OGAN at a budget of 300, one run takes 10-60 s on a MacBook core, so the 74
problems x 30 seeds take about 1 h 45 min on 14 cores.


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

## Results

[results/](results) holds runs of seven test suite generators on all 74 problems of Falsipy 0.2.0, 30 seeds, budget
300, made on CSC's Roihu supercomputer (AMD EPYC 9965, one process per run; `--machine roihu-cpu`): the 46 problems
that Falsipy 0.2.0 left unchanged at stgem main b044542, 256 runs at a time, and the 28 ARCH-like problems (tag
`archcomplike`), which 0.2.0 made harder, at 8737ac4, 128 runs at a time. [REPORT.md](results/REPORT.md) is the full
`falsipy.report` table. No run ended in an error. Use them as the reference when checking a change to stgem:
`report --compare` only compares the problems that both files contain.

| configuration | falsification rate | mean tests per run | wall time per run |
|---|---|---|---|
| Random (`random-300.jsonl`) | 0.18 | 267 | 3.8 s |
| OGAN, falsify's default (`ogan-300.jsonl`) | 0.56 | 175 | 99 s |
| OGAN_TSG (`ogan-tsg-300.jsonl`) | 0.54 | 188 | 102 s |
| WOGAN (`wogan-300.jsonl`) | 0.56 | 209 | 18 s |
| WOGAN_TSG (`wogan-tsg-300.jsonl`) | 0.51 | 217 | 11 s |
| BO (`bo-300.jsonl`) | 0.83 | 121 | 366 s |
| BO_E5 (`bo-e5-300.jsonl`) | 0.82 | 99 | 387 s |

Random search falsifies 0.16 of the runs on the 28 ARCH-like problems (0.55 with Falsipy 0.1.0) and 0.19 on the
other 46. No test suite generator solved `condenser_band` in any run.

Wall times are those of a fully loaded node and are about three times those of a MacBook core: compare them only
with other runs on Roihu. BO is slow on the high-dimensional problems: a run of BO on `car_speed_fine` (62 inputs)
takes up to two and a half hours there. Runs are deterministic on one machine but differ slightly between machines (torch
numerics), so to check a change, run main and the branch on the same machine rather than comparing with these
files across machines.
