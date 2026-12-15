"""Run a test suite generator on the benchmark problems and record the results.

Each run is one problem, one test suite generator and one seed. It stops at the first
falsifying test or when the budget of executed tests is used up. Every run
appends one JSON line to the output file, so an interrupted benchmark can be
continued: runs already in the file (same problem, test suite generator, options, budget
and seed) are skipped.

usage:
    python -m benchmark.stgem.run --testsuitegenerator OGAN --budget 300 --seeds 10 --workers 8 \\
        --out benchmark/stgem/results/ogan.jsonl [--problems 'sphere*' tank_low] [--landscapes smooth] \\
        [--tags archcomplike]
        [--options '{"model_parameters": {"train_settings": {"discriminator_epochs": 150}}}']
        [--label my-experiment] [--machine laptop-a] [--history]

Test suite generators: the names registered by the modules of benchmark/stgem/testsuitegenerators/ (see
--help), or module:function. Summarize the results with python -m falsipy.report.
"""

import argparse
import contextlib
import io
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from falsipy.records import load_records

REPO = Path(__file__).resolve().parents[2]


def git_commit(directory=REPO, short=True) -> str | None:
    """The commit of a git checkout (by default stgem's), with '+dirty' if it
    has changes, or None if it is not a git checkout."""
    try:
        command = ["git", "rev-parse"] + (["--short"] if short else []) + ["HEAD"]
        commit = subprocess.run(command, cwd=directory, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=directory,
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def falsipy_source() -> dict:
    """The Falsipy version and commit. pip records the commit of an install
    from git (pip install git+https://...) in direct_url.json; for an install
    from a local checkout, git gives it."""
    from importlib.metadata import PackageNotFoundError, distribution  # pylint: disable=import-outside-toplevel
    from urllib.parse import unquote, urlparse  # pylint: disable=import-outside-toplevel

    try:
        dist = distribution("falsipy")
    except PackageNotFoundError:
        return {"falsipy_version": None, "falsipy_commit": None}
    commit = None
    direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
    if "vcs_info" in direct_url:
        commit = direct_url["vcs_info"].get("commit_id")
    elif direct_url.get("url", "").startswith("file://"):
        commit = git_commit(Path(unquote(urlparse(direct_url["url"]).path)), short=False)
    return {"falsipy_version": dist.version, "falsipy_commit": commit}


def cpu_model() -> str | None:
    """The CPU model, e.g. "Apple M4 Pro", or None if it cannot be found."""
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  check=True).stdout.strip() or None
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or None


def machine_info(label: str | None = None) -> dict:
    """What describes the machine for comparing results, without identifying
    it: no host name, user name or path."""
    return {
        "machine": label,
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
    }


def strip_paths(text: str) -> str:
    """Removes local paths (which show user names and folder layouts) from an
    error message or traceback: the repository becomes relative, the Python
    installation <python> and the home folder ~."""
    for path, replacement in ((REPO, ""), (Path(sys.prefix), "<python>"), (Path(sys.base_prefix), "<python>"),
                              (Path.home(), "~")):
        text = text.replace(str(path) + os.sep, replacement + (os.sep if replacement else ""))
    return text


def run_key(record: dict) -> tuple:
    """What identifies a run: the same key means the same experiment."""
    return (record["problem"], record.get("problem_sha256"), record["testsuitegenerator"],
            json.dumps(record["options"], sort_keys=True), record["budget"], record["seed"])


def _init_worker():
    # One thread per run: runs are parallelized over processes instead.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch  # pylint: disable=import-outside-toplevel
    torch.set_num_threads(1)
    import stgem.logging  # pylint: disable=import-outside-toplevel
    # No progress bars.
    stgem.logging.basicConfig(stgem.logging.WARNING)


def run_one(problem_id: str, testsuitegenerator: str, options: dict, budget: int, seed: int,
            history: bool = False) -> dict:
    """Run one falsification and return its record."""
    import numpy as np  # pylint: disable=import-outside-toplevel
    from stgem.limit import ExecutionCount  # pylint: disable=import-outside-toplevel
    from stgem.task import falsify  # pylint: disable=import-outside-toplevel
    from benchmark.stgem.testsuitegenerator import get_factory  # pylint: disable=import-outside-toplevel
    from falsipy.problems import PROBLEM_SHA256, PROBLEMS  # pylint: disable=import-outside-toplevel
    from benchmark.stgem.sut import stgem_function  # pylint: disable=import-outside-toplevel

    problem = PROBLEMS[problem_id]
    record = {
        "problem": problem_id,
        "problem_sha256": PROBLEM_SHA256[problem_id],
        "landscape": problem.landscape,
        "input_dimension": problem.input_dimension,
        "testsuitegenerator": testsuitegenerator,
        "options": options,
        "budget": budget,
        "seed": seed,
    }
    start = time.perf_counter()
    try:
        kwargs = get_factory(testsuitegenerator)(problem, budget, **options)
        # A factory may choose its own parametrization of the signal inputs
        # (an ARCH-COMP instance 1 run); by default the problem's is used.
        parametrization = kwargs.pop("parametrization", None)
        if parametrization:
            resolved = problem.system.resolve_parametrization(parametrization)
            record["parametrization"] = {name: resolved[name].to_dict() for name in parametrization}
            record["input_dimension"] = problem.system.input_dimension(parametrization)
        sut = stgem_function(problem, parametrization)
        # falsify prints a summary of the run; keep the worker quiet.
        with contextlib.redirect_stdout(io.StringIO()):
            _, results, _ = falsify(sut, problem.requirement, limit=ExecutionCount(budget), seed=seed, **kwargs)
        robustness = results["robustness"].to_numpy(dtype=float)
        falsifying = np.flatnonzero(robustness <= 0)
        record.update({
            "falsified": bool(len(falsifying) > 0),
            # 1-based index of the first falsifying test, None if not falsified.
            "tests_to_falsify": int(falsifying[0]) + 1 if len(falsifying) else None,
            "executed_tests": int(len(robustness)),
            "min_robustness": float(robustness.min()),
            "error": None,
        })
        if history:
            record["robustness_history"] = [round(float(r), 5) for r in robustness]
    except Exception as e:  # pylint: disable=broad-except
        record.update({"falsified": None, "tests_to_falsify": None, "executed_tests": None,
                       "min_robustness": None, "error": strip_paths(f"{type(e).__name__}: {e}"),
                       "traceback": strip_paths(traceback.format_exc())})
    record["wall_time_s"] = round(time.perf_counter() - start, 3)
    return record


def main(argv=None):
    from benchmark.stgem.testsuitegenerator import testsuitegenerators  # pylint: disable=import-outside-toplevel
    from falsipy.problems import PROBLEM_SHA256, select  # pylint: disable=import-outside-toplevel

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--testsuitegenerator", required=True, help=f"One of {', '.join(sorted(testsuitegenerators()))} (benchmark/stgem/testsuitegenerators/), or "
                             "module:function.")
    parser.add_argument("--options", default="{}", help="JSON object passed to the test suite generator factory.")
    parser.add_argument("--budget", type=int, default=300, help="Maximum executed tests per run (default 300).")
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds per problem (default 10).")
    parser.add_argument("--first-seed", type=int, default=1, help="Seeds are first-seed, first-seed + 1, ...")
    parser.add_argument("--problems", nargs="*", default=None, help="Problem ids or glob patterns (default all).")
    parser.add_argument("--landscapes", nargs="*", default=None, help="Only problems with these landscapes.")
    parser.add_argument("--tags", nargs="*", default=None,
                        help="Only problems with one of these tags, e.g. 'archcomplike' for the ARCH-COMP analogues.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", type=Path, required=True, help="JSON lines file; new runs are appended.")
    parser.add_argument("--label", default=None, help="Free text stored with every run, e.g. the experiment name.")
    parser.add_argument("--history", action="store_true", help="Store the robustness of every test.")
    parser.add_argument("--machine", default=None,
                        help="A name for this machine stored with every run, e.g. 'laptop-a' or 'roihu-cpu'. The host "
                             "name is not recorded.")
    args = parser.parse_args(argv)

    if os.getenv("CICD") is not None:
        sys.exit("The CICD environment variable is set: stgem would use faster, different parameters. Unset it.")

    options = json.loads(args.options)
    if not isinstance(options, dict):
        sys.exit("--options must be a JSON object.")
    from benchmark.stgem.testsuitegenerator import alpha_warning  # pylint: disable=import-outside-toplevel
    warning = alpha_warning(args.testsuitegenerator, options)
    if warning:
        print(f"Warning: {warning}", file=sys.stderr)
    problems = select(args.problems, args.landscapes, args.tags)
    seeds = range(args.first_seed, args.first_seed + args.seeds)

    done = {run_key(r) for r in load_records(args.out) if r.get("error") is None}
    todo = []
    for problem in problems:
        for seed in seeds:
            key = (problem.id, PROBLEM_SHA256[problem.id], args.testsuitegenerator,
                   json.dumps(options, sort_keys=True), args.budget, seed)
            if key not in done:
                todo.append((problem.id, seed))
    print(f"{len(problems)} problems x {len(seeds)} seeds: {len(todo)} runs to do, "
          f"{len(problems) * len(seeds) - len(todo)} already in {args.out}.")
    if not todo:
        return

    from importlib.metadata import version  # pylint: disable=import-outside-toplevel
    from benchmark.stgem.testsuitegenerator import factory_source  # pylint: disable=import-outside-toplevel
    context = {
        "label": args.label,
        **factory_source(args.testsuitegenerator),
        "stgem_version": version("stgem"),
        "stgem_commit": git_commit(),
        **falsipy_source(),
        "python": platform.python_version(),
        **machine_info(args.machine),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    finished = falsified = errors = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool, \
            open(args.out, "a", encoding="utf-8") as out:
        futures = [pool.submit(run_one, pid, args.testsuitegenerator, options, args.budget, seed, args.history)
                   for pid, seed in todo]
        for future in as_completed(futures):
            record = future.result()
            record.update(context)
            record["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            out.write(json.dumps(record) + "\n")
            out.flush()
            finished += 1
            falsified += bool(record["falsified"])
            errors += record["error"] is not None
            status = "ERROR " + record["error"] if record["error"] else (
                f"falsified at test {record['tests_to_falsify']}" if record["falsified"]
                else f"not falsified, min robustness {record['min_robustness']:.4f}")
            print(f"[{finished}/{len(todo)} {time.perf_counter() - start:7.0f}s] {record['problem']} "
                  f"seed {record['seed']}: {status} ({record['wall_time_s']:.1f}s)", flush=True)

    print(f"Done: {finished} runs, {falsified} falsified, {errors} errors, "
          f"{time.perf_counter() - start:.0f}s. Results in {args.out}.")


if __name__ == "__main__":
    main()
