# stgem and Falsipy

[Falsipy](https://github.com/stgem2/falsipy) is a synthetic falsification benchmark: 74 falsification problems for
cyber-physical systems, written in Python only (no MATLAB), described without reference to any falsification tool.
This folder is the stgem side: a harness that runs stgem's test suite generators on Falsipy, calibrates the
problems, checks their counterexamples, and holds reference results. Falsipy itself is a separate repository.

## Setup

Clone Falsipy next to stgem and install it, in editable mode, into stgem's virtual environment:

```shell
# From the directory that contains the stgem checkout.
git clone https://github.com/stgem2/falsipy.git
cd stgem
source venv/bin/activate        # stgem's virtual environment
pip install -e ../falsipy       # add "../falsipy[report]" for report --compare (needs scipy)
```

With a checkout, changes to the problems take effect at once, and the calibration can be written back to it and
committed there. To only run the benchmark, `pip install -e ".[benchmark]"` instead installs the Falsipy version
that stgem pins (a tag in `pyproject.toml`), with no clone needed.

Check the setup with `pytest tests/synthetic_benchmark`: it is skipped when Falsipy is not installed.

## Quick start

From the stgem checkout, in its virtual environment:

```shell
# Run OGAN on all problems, 10 seeds, 300 tests per run, and summarize.
python -m benchmark.stgem.run --testsuitegenerator OGAN --budget 300 --seeds 10 --out results/ogan.jsonl
python -m falsipy.report results/ogan.jsonl
```

[stgem/README.md](stgem/README.md) describes the harness in full: running and tuning test suite generators,
regression checks, calibration and the reference results. The problems, the result file format and the report are
described in the [Falsipy README](https://github.com/stgem2/falsipy#readme).
