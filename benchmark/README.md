# Falsipy benchmark

[Falsipy](https://github.com/stgem2/falsipy) is a synthetic falsification benchmark: 74 falsification problems
written in Python only (no MATLAB), described without reference to any falsification tool, with a report that
summarizes and compares result files. It is a separate package; [stgem/](stgem) is the harness that runs stgem's
test suite generators on it, calibrates the problems and holds the baseline results.

```shell
# Install Falsipy (from the repository root, in the stgem virtual environment).
pip install -e ".[benchmark]"
# Run OGAN on all problems and summarize.
python -m benchmark.stgem.run --testsuitegenerator OGAN --budget 300 --seeds 10 --out results/ogan.jsonl
python -m falsipy.report results/ogan.jsonl
```
