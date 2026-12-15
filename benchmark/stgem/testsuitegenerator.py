"""How the harness finds and builds test suite generators.

A test suite generator is a factory: factory(problem, budget, **options) returns the
keyword arguments for stgem.task.falsify that select the test suite generator, that is
either {"exploit_generator": ...} or {"test_suite_generator": ...}. The
harness adds the SUT, the requirement, the limit and the seed.

Each test suite generator lives in its own module of the benchmark.stgem.testsuitegenerators package and
registers itself with the @testsuitegenerator decorator, under the name that the
command line and the result files use. A module that builds a stgem test
generator also registers that builder with @generator, so that suite
generators such as ExploreExploit can take any generator by name. Adding a
module to the package is all it takes to add a test suite generator: this file knows no
test suite generator by name.

The harness also accepts "module:function" for a factory defined elsewhere,
so new test suite generators can be benchmarked without changing this repository.
"""

import copy
import hashlib
import importlib
import inspect
import pkgutil
from functools import wraps
from pathlib import Path
from typing import Callable

# Name -> factory, name -> generator builder, and the names of draft test suite generators.
_TESTSUITEGENERATORS: dict[str, Callable] = {}
_GENERATORS: dict[str, Callable] = {}
_ALPHA: set[str] = set()
_loaded = False


def testsuitegenerator(name: str, options: tuple | None = (), alpha: bool = False):
    """Register a factory under name.

    options: the option names the factory accepts; any other option is
        rejected with a ValueError before the factory runs. None accepts any
        option (factories that deep-merge options into a preset).
    alpha: the test suite generator is a draft in stgem: it runs, but its results do not
        represent a finished test suite generator. The harness warns about it."""

    def register(factory):
        if name in _TESTSUITEGENERATORS:
            raise ValueError(f"Test suite generator '{name}' is registered twice.")

        @wraps(factory)
        def checked(problem, budget, **given):
            if options is not None:
                check_options(name, given, options)
            return factory(problem, budget, **given)

        _TESTSUITEGENERATORS[name] = checked
        if alpha:
            _ALPHA.add(name)
        return checked

    return register


def generator(name: str):
    """Register builder(problem, generator_parameters, model_parameters), which
    returns a stgem test generator, under name."""

    def register(builder):
        if name in _GENERATORS:
            raise ValueError(f"Generator '{name}' is registered twice.")
        _GENERATORS[name] = builder
        return builder

    return register


def _load():
    """Import every module of benchmark.stgem.testsuitegenerators, so that they register."""
    global _loaded  # pylint: disable=global-statement
    if _loaded:
        return
    package = importlib.import_module("benchmark.stgem.testsuitegenerators")
    for module in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"{package.__name__}.{module.name}")
    _loaded = True


def testsuitegenerators() -> dict[str, Callable]:
    """The registered test suite generators: name -> factory."""
    _load()
    return dict(_TESTSUITEGENERATORS)


def generators() -> dict[str, Callable]:
    """The registered test generators: name -> builder."""
    _load()
    return dict(_GENERATORS)


def deep_merge(base: dict, override: dict) -> dict:
    """A copy of base with the values of override; nested dictionaries are
    merged, not replaced."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def network_type(problem) -> str:
    """The OGAN/WOGAN network for the problem's inputs."""
    return "convolution" if problem.has_signal_input else "dense"


def check_options(name: str, options: dict, allowed) -> None:
    unknown = set(options) - set(allowed)
    if unknown:
        raise ValueError(f"Test suite generator {name} does not accept the options {sorted(unknown)}.")


def lookup(registry: dict, kind: str, name: str):
    """registry[name], or a ValueError that lists the known names."""
    if name not in registry:
        raise ValueError(f"Unknown {kind} '{name}'. Known: {', '.join(sorted(registry))}.")
    return registry[name]


def make_generator(problem, name: str, generator_parameters: dict | None = None,
                   model_parameters: dict | None = None):
    """The registered stgem test generator called name, built as falsify()
    builds it, with the given parameters deep-merged into the defaults."""
    return lookup(generators(), "generator", name)(problem, generator_parameters or {}, model_parameters or {})


def alpha_warning(name: str, options: dict) -> str | None:
    """A warning if the configuration uses alpha (draft) code, else None."""
    _load()
    if name in _ALPHA:
        return (f"{name} {options or ''} uses alpha code: "
                "its results do not represent a finished test suite generator.")
    return None


def get_factory(name: str):
    """The factory for a registered name or for 'module:function'."""
    registry = testsuitegenerators()
    if name not in registry and ":" in name:
        module_name, function_name = name.split(":", 1)
        return getattr(importlib.import_module(module_name), function_name)
    return lookup(registry, "test suite generator", name)


def factory_source(name: str) -> dict:
    """Which code built the test suite generator: the factory as module:function and a
    hash of the file that defines it. Stored with every run, so a change to a
    factory outside this repository (not covered by the stgem commit) is
    visible in the results."""
    factory = inspect.unwrap(get_factory(name))
    path = inspect.getsourcefile(factory)
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12] if path else None
    return {"factory": f"{factory.__module__}:{factory.__qualname__}", "factory_sha256": digest}
