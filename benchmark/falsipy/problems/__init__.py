"""The benchmark problems. Each module in this package defines systems and a
list PROBLEMS of Problem objects; this module collects them by id.

Problems tagged "archcomplike" are analogues of the falsification benchmarks of
ARCH-COMP (AT, AFC, NN, CC, WT, SC, F16): select them with tags=["archcomplike"]."""

import fnmatch
import importlib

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


def _load():
    problems = {}
    for name in MODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        for problem in module.PROBLEMS:
            if problem.id in problems:
                raise ValueError(f"Duplicate problem id '{problem.id}' in module {name}.")
            problems[problem.id] = problem
    return problems


PROBLEMS = _load()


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
