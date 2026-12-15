"""Estimate the difficulty of the benchmark problems for uniform random search.

For each problem, sample inputs uniformly at random (the way stgem's random
generator does) and record which fraction p of them falsify the requirement.
Random search with a budget of B tests then succeeds with probability
1 - (1 - p)^B. The script also records how informative the robustness is:
the spread of the scaled robustness over the random samples.

usage: python -m benchmark.stgem.calibrate [--samples 20000] [--workers 8] [--problems ID ...] [--stale]
           [--out path/to/falsipy/falsipy/calibration.json]

The calibration belongs to Falsipy: by default it goes to the calibration.json
of the installed Falsipy, which must be a checkout installed with
pip install -e, so that the result can be committed there.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from falsipy import CALIBRATION_FILE as DEFAULT_OUT
BUDGETS = (300, 1500)


def _calibrate_one(problem_id, samples, seed):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from stgem.monitor.stl import as_robustness_monitor  # pylint: disable=import-outside-toplevel
    from stgem.sut import as_SystemUnderTest  # pylint: disable=import-outside-toplevel
    from falsipy.problems import PROBLEM_SHA256, PROBLEMS  # pylint: disable=import-outside-toplevel
    from benchmark.stgem.sut import stgem_function  # pylint: disable=import-outside-toplevel

    problem = PROBLEMS[problem_id]
    sut = as_SystemUnderTest(stgem_function(problem))
    input_fv = sut.new_ifv()
    monitor = as_robustness_monitor(problem.requirement, input_fv=input_fv, scale=True)
    rng = np.random.default_rng(seed)

    start = time.perf_counter()
    raw = np.empty(samples)
    scaled = np.empty(samples)
    for i in range(samples):
        input_fv.set_packed(rng.uniform(-1, 1, size=input_fv.dimension))
        output_fv, _ = sut.execute_test_fv(input_fv)
        trace = input_fv | output_fv
        raw[i] = monitor(trace, scale=False)
        scaled[i] = monitor(trace, scale=True)
    elapsed = time.perf_counter() - start

    hits = int(np.sum(raw <= 0))
    # With no hits, report the 95% upper bound of p (rule of three).
    p = hits / samples
    p_upper = 3 / samples if hits == 0 else None
    result = {
        "problem": problem_id,
        "problem_sha256": PROBLEM_SHA256[problem_id],
        "landscape": problem.landscape,
        "input_dimension": input_fv.dimension,
        "samples": samples,
        "hits": hits,
        "p_falsify": p,
        "p_falsify_upper95": p_upper,
        "scaled_robustness_quantiles": {
            q: float(np.quantile(scaled, float(q))) for q in ("0.0", "0.01", "0.1", "0.5", "0.9")
        },
        "distinct_scaled_robustness": int(len(np.unique(np.round(scaled, 6)))),
        "ms_per_test": 1000 * elapsed / samples,
    }
    for b in BUDGETS:
        result[f"random_success_{b}"] = float(1 - (1 - (p if hits else p_upper)) ** b)
        if hits == 0:
            result[f"random_success_{b}"] = f"< {result[f'random_success_{b}']:.3f}"
    return result


def main(argv=None):
    from falsipy.problems import PROBLEM_SHA256, select  # pylint: disable=import-outside-toplevel

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--problems", nargs="*", default=None, help="Problem ids or glob patterns.")
    parser.add_argument("--tags", nargs="*", default=None, help="Only problems with one of these tags.")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="JSON file; existing entries for other problems are kept.")
    parser.add_argument("--no-save", action="store_true", help="Only print the table.")
    parser.add_argument("--stale", action="store_true",
                        help="Only problems whose calibration is missing or was made with another version of "
                             "their problem file (see problem_sha256).")
    args = parser.parse_args(argv)
    if not args.no_save and "site-packages" in args.out.resolve().parts:
        parser.error(f"{args.out} is in an installed package. Install a Falsipy checkout with "
                     f"pip install -e path/to/falsipy, or give --out.")

    problems = select(args.problems, tags=args.tags)
    if args.stale:
        calibration = json.loads(args.out.read_text()) if args.out.exists() else {}
        problems = [p for p in problems
                    if calibration.get(p.id, {}).get("problem_sha256") != PROBLEM_SHA256[p.id]]
        print(f"{len(problems)} problems with a missing or stale calibration.")
        if not problems:
            return
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_calibrate_one, p.id, args.samples, args.seed): p.id for p in problems}
        for future in as_completed(futures):
            try:
                r = future.result()
            except Exception as e:
                raise RuntimeError(f"Calibration of problem {futures[future]} failed: {e}") from e
            results[r["problem"]] = r

    print(f"{'problem':24s} {'land':10s} {'dim':>4s} {'p_falsify':>10s} {'rand@300':>9s} {'rand@1500':>9s}"
          f" {'r10%':>6s} {'r50%':>6s} {'distinct':>8s} {'ms':>6s}")
    for p in problems:
        r = results[p.id]
        pf = f"{r['p_falsify']:.2e}" if r["hits"] else f"<{r['p_falsify_upper95']:.0e}"

        def fmt(v):
            return f"{v:9.3f}" if isinstance(v, float) else f"{v:>9s}"

        q = r["scaled_robustness_quantiles"]
        print(f"{p.id:24s} {p.landscape:10s} {r['input_dimension']:4d} {pf:>10s} {fmt(r['random_success_300'])}"
              f" {fmt(r['random_success_1500'])} {q['0.1']:6.3f} {q['0.5']:6.3f} {r['distinct_scaled_robustness']:8d}"
              f" {r['ms_per_test']:6.2f}")

    if not args.no_save:
        existing = json.loads(args.out.read_text()) if args.out.exists() else {}
        existing.update(results)
        ordered = {pid: existing[pid] for pid in sorted(existing)}
        args.out.write_text(json.dumps(ordered, indent=1) + "\n")
        print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
