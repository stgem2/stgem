import os
import sys
import importlib.util
import shutil
from pathlib import Path

import pandas as pd

import pytest

from stgem.limit import ExecutionCount
from stgem.monitor.stl import as_robustness_monitor
from stgem.task import falsify
from stgem.testsuitegenerator.gllmpro.llm_build_tsg import build_tsg, llm_identifiers
from stgem.testsuitegenerator.gllmpro import (
    build_parent_map,
    compute_depths,
    critical_path,
    load_history,
    plot_lineage,
)

# tests/testsuitegenerator/gllmpro/<this file> -> repository root
REPO_ROOT = Path(__file__).resolve().parents[3]
# Benchmark results go to tests/Experiments (gitignored), wherever pytest is run from.
EXPERIMENTS_DIR = Path(__file__).resolve().parents[2] / "Experiments"

pytestmark = [
    pytest.mark.benchmark,
    pytest.mark.slow,
    pytest.mark.needs_models,
    pytest.mark.skipif(
        not (REPO_ROOT / "models").exists(),
        reason="needs the archcomp24models repository cloned as models/ in the repository root "
               "(git@gitlab.abo.fi:aidoart/problems/archcomp24models.git)",
    ),
]


def dynamic_import_models():
    package_name = "models"
    package_dir = REPO_ROOT / package_name

    if not package_dir.exists():
        raise RuntimeError(
            "Please clone the arch-comp repository in the root folder from git@gitlab.abo.fi:aidoart/problems/archcomp24models.git, rename the folder to models"
        )

    config_path = package_dir / "config.py"
    if not config_path.exists():
        raise RuntimeError("models/config.py was not found; verify the repository checkout")

    module_name = f"{package_name}.config"

    if module_name in sys.modules:
        config_module = sys.modules[module_name]
    else:
        spec = importlib.util.spec_from_file_location(module_name, config_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load module specification for {module_name} at {config_path}")
        config_module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = config_module
        spec.loader.exec_module(config_module)

    get_requirement = getattr(config_module, "get_requirement")
    get_sut = getattr(config_module, "get_sut")
    benchmarks = getattr(config_module, "benchmarks")
    requirements = getattr(config_module, "requirements")

    return get_requirement, get_sut, benchmarks, requirements




def _relocate_run_artifacts(source_run_dir, target_run_dir):
    if source_run_dir == target_run_dir or not source_run_dir.exists():
        return

    target_run_dir.mkdir(parents=True, exist_ok=True)
    for item in source_run_dir.iterdir():
        target_item = target_run_dir / item.name
        if target_item.exists():
            if target_item.is_dir():
                shutil.rmtree(target_item)
            else:
                target_item.unlink()
        shutil.move(str(item), str(target_item))

    try:
        source_run_dir.rmdir()
    except OSError:
        pass


def _resolve_history_path(tester, run_dir, source_run_dir):
    llm_loop = getattr(tester, "llm_loop", None)
    if llm_loop is not None:
        ledger = getattr(llm_loop, "ledger", None)
        projection_path = getattr(ledger, "projection_path", None) if ledger is not None else None
        if projection_path is not None:
            history_path = Path(projection_path)
            if history_path.exists():
                return history_path

    for candidate in (run_dir / "history.csv", source_run_dir / "history.csv"):
        if candidate.exists():
            return candidate

    return None


def _plot_lineage_if_history_exists(tester, run_dir, source_run_dir):
    history_path = _resolve_history_path(tester, run_dir, source_run_dir)
    if history_path is None:
        return

    df = load_history(history_path)
    parents = build_parent_map(df)
    depths = compute_depths(parents)
    crit = critical_path(df, parents)
    plot_lineage(
        df,
        parents,
        depths,
        crit,
        out_path=run_dir / "lineage.png",
        show=False,
    )


def test_arch_comp_sota():
    get_requirement, get_sut, benchmarks, requirements = dynamic_import_models()

    target_sut_names = ["AFC", "CC", "NN", "PM", "AT", ]
    target_requirements = ["AT1"]  


    execution_budget = 1500
    seeds = [1,]
    # Other presets: OPENAI-GPT-5-2025-08-07, STOCHASTIC-UNIFORM.
    # For GENERIC-LLM, pass client_parameters to build_tsg (see README).
    identifiers = ["MOCK-LLM"]
    alpha_renaming = False # Whether to enable interface aliasing for LLM-facing prompts/schemas

    for identifier in identifiers:
        for benchmark in benchmarks:
            if benchmark not in target_sut_names:
                continue
            for requirement in requirements[benchmark]:
                for seed in seeds:
                    if requirement not in target_requirements:
                        continue
                    if alpha_renaming and identifier in llm_identifiers:
                        results_dir = f"{EXPERIMENTS_DIR}/ARCHCOMP/{benchmark}_{requirement}_results/{identifier}_renamed/"
                    elif not alpha_renaming and identifier in llm_identifiers:
                        results_dir = f"{EXPERIMENTS_DIR}/ARCHCOMP/{benchmark}_{requirement}_results/{identifier}_unrenamed/"
                    else:
                        results_dir = f"{EXPERIMENTS_DIR}/ARCHCOMP/{benchmark}_{requirement}_results/{identifier}_na/"

                    tsg_parameters, tsg = build_tsg(identifier, results_dir, execution_budget, seed, alpha_renaming)
                    formulas, strict_horizon_check, sampling_period, mode = get_requirement(benchmark, requirement)
                    sut = get_sut(benchmark, mode)
                    limit = ExecutionCount(execution_budget)
                    tsg_parameters.setdefault("prompt_parameters", {})["goal_text"] = str(formulas[0])

                    critical_tests, all_tests, tester = falsify(
                        sut=sut,
                        seed=seed,
                        formula=formulas[0],
                        limit=limit,
                        test_suite_generator=tsg,
                        strict_horizon_check=strict_horizon_check,
                        sampling_period=sampling_period,
                    )

                    run_uuid = str(tsg.parameters.get("run_uuid", tsg.parameters.get("run_id", "run")))
                    source_run_dir = Path(results_dir) / run_uuid
                    run_dir = Path(results_dir) / f"seed_{seed}"
                    _relocate_run_artifacts(source_run_dir, run_dir)

                    try:
                        _plot_lineage_if_history_exists(tester, run_dir, source_run_dir)
                    except Exception:
                        # Keep CI from failing if plotting fails or history is empty.
                        pass
