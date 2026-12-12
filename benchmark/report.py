"""Summarize and compare benchmark results written by benchmark.run.

Summary of one or more result files (one column per configuration, i.e. per
algorithm, options, budget and label):

    python -m benchmark.report benchmark/results/ogan.jsonl benchmark/results/random.jsonl

Each cell is "falsified runs / runs" and the median number of tests to the
first falsifying test (over the falsified runs). The last rows give the
falsification rate over all problems and per landscape, and the mean number
of tests per run, counting a failed run as the whole budget.

Comparison of a candidate against a baseline (e.g. a branch against main):

    python -m benchmark.report --compare baseline.jsonl candidate.jsonl [--alpha 0.05] [--fail-on-regression]

For each problem, a one-sided Fisher exact test checks whether the candidate
falsifies less often than the baseline, and a Mann-Whitney U test whether it
needs more tests (failed runs count as budget + 1). Problems with p < alpha are
flagged. With --fail-on-regression the exit code is 1 if any problem regressed,
so the comparison can gate a pull request.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark.run import load_records

CALIBRATION = Path(__file__).resolve().parent / "calibration.json"


def config_name(record: dict) -> str:
    name = record.get("label") or record["algorithm"]
    if record.get("options") and not record.get("label"):
        name += " " + json.dumps(record["options"], sort_keys=True)
    return f"{name} @{record['budget']}"


def group(records):
    """{config: {problem: [records]}}, ignoring runs that failed with an error."""
    groups = defaultdict(lambda: defaultdict(list))
    errors = 0
    for r in records:
        if r.get("error"):
            errors += 1
            continue
        groups[config_name(r)][r["problem"]].append(r)
    if errors:
        print(f"Note: {errors} runs ended with an error and are ignored.", file=sys.stderr)
    return groups


def cost(run):
    """Tests used by a run: tests to falsify, or budget + 1 if not falsified."""
    return run["tests_to_falsify"] if run["falsified"] else run["budget"] + 1


def problem_order():
    from benchmark.problems import PROBLEMS  # pylint: disable=import-outside-toplevel
    return PROBLEMS


def summary(groups, markdown=False):
    problems = problem_order()
    configs = list(groups)
    calibration = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
    present = [pid for pid in problems if any(pid in groups[c] for c in configs)]

    def random_reference(pid, budget):
        c = calibration.get(pid)
        if not c:
            return ""
        p = c["p_falsify"] if c["hits"] else c["p_falsify_upper95"]
        value = 1 - (1 - p) ** budget
        return f"{value:.2f}" if c["hits"] else f"<{value:.2f}"

    budgets = sorted({next(iter(groups[c].values()))[0]["budget"] for c in configs})
    header = ["problem", "landscape", "dim"] + [f"rnd@{b}" for b in budgets] + configs
    rows = []
    for pid in present:
        problem = problems[pid]
        row = [pid, problem.landscape, str(problem.input_dimension)]
        row += [random_reference(pid, b) for b in budgets]
        for c in configs:
            runs = groups[c].get(pid, [])
            if not runs:
                row.append("")
                continue
            k = sum(r["falsified"] for r in runs)
            tests = [r["tests_to_falsify"] for r in runs if r["falsified"]]
            med = f" ({int(np.median(tests))})" if tests else ""
            row.append(f"{k}/{len(runs)}{med}")
        rows.append(row)

    # Aggregate rows: mean falsification rate over problems (each problem
    # weighs the same, whatever its number of runs).
    def rate(c, pids):
        rates = [np.mean([r["falsified"] for r in groups[c][p]]) for p in pids if p in groups[c]]
        return f"{np.mean(rates):.3f} ({len(rates)})" if rates else ""

    landscapes = sorted({problems[p].landscape for p in present})
    footer = [["falsification rate", "all", ""] + [""] * len(budgets) + [rate(c, present) for c in configs]]
    for land in landscapes:
        pids = [p for p in present if problems[p].landscape == land]
        footer.append(["falsification rate", land, ""] + [""] * len(budgets) + [rate(c, pids) for c in configs])
    footer.append(["mean tests per run", "all", ""] + [""] * len(budgets) + [
        f"{np.mean([np.mean([cost(r) for r in groups[c][p]]) for p in present if p in groups[c]]):.1f}"
        for c in configs])
    footer.append(["wall time per run (s)", "all", ""] + [""] * len(budgets) + [
        f"{np.mean([r['wall_time_s'] for p in groups[c] for r in groups[c][p]]):.1f}" for c in configs])

    _print_table(header, rows, footer, markdown)


def _print_table(header, rows, footer, markdown):
    all_rows = [header] + rows + footer
    if markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "|".join("---" for _ in header) + "|")
        for row in rows + footer:
            print("| " + " | ".join(row) + " |")
        return
    widths = [max(len(r[i]) for r in all_rows) for i in range(len(header))]

    def fmt(row):
        return "  ".join(cell.ljust(w) if i < 2 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths)))

    print(fmt(header))
    print("-" * len(fmt(header)))
    for row in rows:
        print(fmt(row))
    print("-" * len(fmt(header)))
    for row in footer:
        print(fmt(row))


def compare(base_records, cand_records, alpha=0.05, markdown=False):
    """Per-problem comparison; returns the ids of problems where the candidate is worse."""
    from scipy.stats import fisher_exact, mannwhitneyu  # pylint: disable=import-outside-toplevel

    base, cand = group(base_records), group(cand_records)
    if len(base) != 1 or len(cand) != 1:
        sys.exit(f"Each file must hold exactly one configuration; found {list(base)} and {list(cand)}.")
    (base_name, base_runs), = base.items()
    (cand_name, cand_runs), = cand.items()
    problems = problem_order()
    common = [p for p in problems if p in base_runs and p in cand_runs]

    header = ["problem", "landscape", "base", "cand", "p(rate)", "base tests", "cand tests", "p(tests)", ""]
    rows, worse, better = [], [], []
    for pid in common:
        b, c = base_runs[pid], cand_runs[pid]
        kb, kc = sum(r["falsified"] for r in b), sum(r["falsified"] for r in c)
        # One-sided: is the candidate's falsification rate lower?
        p_rate = fisher_exact([[kb, len(b) - kb], [kc, len(c) - kc]], alternative="greater")[1]
        p_rate_better = fisher_exact([[kb, len(b) - kb], [kc, len(c) - kc]], alternative="less")[1]
        cb, cc = [cost(r) for r in b], [cost(r) for r in c]
        if len(set(cb + cc)) > 1:
            p_tests = mannwhitneyu(cc, cb, alternative="greater").pvalue
            p_tests_better = mannwhitneyu(cc, cb, alternative="less").pvalue
        else:
            p_tests = p_tests_better = 1.0
        flag = ""
        if p_rate < alpha or p_tests < alpha:
            flag = "WORSE"
            worse.append(pid)
        elif p_rate_better < alpha or p_tests_better < alpha:
            flag = "better"
            better.append(pid)
        rows.append([pid, problems[pid].landscape, f"{kb}/{len(b)}", f"{kc}/{len(c)}", f"{p_rate:.3f}",
                     f"{np.median(cb):.0f}", f"{np.median(cc):.0f}", f"{p_tests:.3f}", flag])

    def overall(runs):
        return np.mean([np.mean([r["falsified"] for r in runs[p]]) for p in common])

    footer = [["falsification rate", "all", f"{overall(base_runs):.3f}", f"{overall(cand_runs):.3f}",
               "", "", "", "", ""]]
    print(f"base: {base_name}\ncand: {cand_name}\n"
          f"tests = median tests to the first falsifying test, a failed run counting as budget + 1\n")
    _print_table(header, rows, footer, markdown)
    print(f"\n{len(worse)} problems worse (p < {alpha}): {', '.join(worse) or '-'}")
    print(f"{len(better)} problems better (p < {alpha}): {', '.join(better) or '-'}")
    if common:
        print(f"With {len(common)} problems and two tests each, about {2 * len(common) * alpha:.1f} "
              f"problems are flagged by chance alone at alpha = {alpha}: confirm a flag with more seeds.")
    return worse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", type=Path, help="Result files to summarize.")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown tables.")
    args = parser.parse_args(argv)

    if args.compare:
        worse = compare(load_records(args.compare[0]), load_records(args.compare[1]), args.alpha, args.markdown)
        if worse and args.fail_on_regression:
            sys.exit(1)
        return
    if not args.files:
        parser.error("Give result files to summarize, or --compare BASELINE CANDIDATE.")
    records = [r for f in args.files for r in load_records(f)]
    summary(group(records), args.markdown)


if __name__ == "__main__":
    main()
