# Falsipy: a synthetic falsification benchmark

Falsipy is a set of 74 falsification problems written in Python only (no MATLAB). This folder has two parts:

- [falsipy/](falsipy): Falsipy itself: the problems, described without reference to any falsification tool (systems
  with their input spaces and default parametrizations, STL requirements, counterexamples), their difficulty for
  random search, and a report that summarizes and compares result files. It does not import stgem.
- [stgem/](stgem): the harness that runs stgem's test suite generators on the problems and records the results, the
  calibration of the problems, and the baseline results.

```shell
# Run OGAN on all problems and summarize (from the repository root, in the stgem virtual environment).
python -m benchmark.stgem.run --testsuitegenerator OGAN --budget 300 --seeds 10 --out results/ogan.jsonl
python -m benchmark.falsipy.report results/ogan.jsonl
```
