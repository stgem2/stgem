"""Falsipy, a synthetic falsification benchmark that does not depend on any
falsification tool: the problems (problem.py, problems/), their calibration
(calibration.json, PROBLEMS.md) and the reports on result files (report.py).
Nothing in this package imports stgem."""

from pathlib import Path

# The difficulty of each problem for uniform random search; written by
# benchmark.stgem.calibrate, read by problems_table and report.
CALIBRATION_FILE = Path(__file__).resolve().parent / "calibration.json"
