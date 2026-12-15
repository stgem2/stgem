"""The benchmark problems. Each module in this package defines systems and a
list PROBLEMS of Problem objects; this module collects them by id.

Problems tagged "archcomplike" are analogues of the falsification benchmarks of
ARCH-COMP (AT, AFC, NN, CC, WT, SC, F16): select them with tags=["archcomplike"].

PROBLEM_SHA256 gives, for each problem, a hash of the file that defines it:
results and calibrations made with the same hash are for the same problem. A
change to a problem file changes the hash of all problems in that file, and
only of those. Changes to problem.py are not covered: they change how every
problem is described, not what it computes, and the commit records them."""

import fnmatch
import hashlib
import importlib
from pathlib import Path

MODULES = [
    "static_smooth",
    "static_multimodal",
    "static_plateau",
    "static_deceptive",
    "tank",
    "oscillator",
    "transmission",
    "thermostat",
    "motor",
    "logic",
    "platoon",
    "fuel",
    "maglev",
    "turbine",
    "condenser",
    "gcas",
]


def file_sha256(path) -> str:
    """The first 12 hex digits of the SHA-256 of a source file, with line
    endings normalized so that a checkout on Windows gives the same hash."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()[:12]


def _load():
    problems, hashes = {}, {}
    for name in MODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        digest = file_sha256(module.__file__)
        for problem in module.PROBLEMS:
            if problem.id in problems:
                raise ValueError(f"Duplicate problem id '{problem.id}' in module {name}.")
            problems[problem.id] = problem
            hashes[problem.id] = digest
    return problems, hashes


PROBLEMS, PROBLEM_SHA256 = _load()


def select(patterns=None, landscapes=None, tags=None):
    """Problems whose id matches one of the glob patterns (all if None),
    whose landscape is one of the given ones (any if None) and that have one
    of the given tags (any if None), in the order of PROBLEMS."""

    selected = []
    for pid, problem in PROBLEMS.items():
        if patterns and not any(fnmatch.fnmatchcase(pid, p) for p in patterns):
            continue
        if landscapes and problem.landscape not in landscapes:
            continue
        if tags and not set(tags) & set(problem.tags):
            continue
        selected.append(problem)
    if patterns:
        for p in patterns:
            if not any(fnmatch.fnmatchcase(pid, p) for pid in PROBLEMS):
                raise ValueError(f"No problem matches '{p}'.")
    return selected
