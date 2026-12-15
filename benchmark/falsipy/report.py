"""Summarize and compare benchmark results written by benchmark.stgem.run.

Summary of one or more result files (one column per configuration, i.e. per
test suite generator, options, budget and label):

    python -m benchmark.falsipy.report benchmark/stgem/results/ogan.jsonl benchmark/stgem/results/random.jsonl

Each cell is "falsified runs / runs" and the median number of tests to the
first falsifying test (over the falsified runs). The last rows give the
falsification rate over all problems and per landscape, and the mean number
of tests per run, counting a failed run as the whole budget.

Comparison of a candidate against a baseline (e.g. a branch against main):

    python -m benchmark.falsipy.report --compare baseline.jsonl candidate.jsonl [--alpha 0.05] [--fail-on-regression]

Overall, two one-sided stratified permutation tests check whether the
candidate falsifies less often, and whether it needs more tests (as a fraction
of the budget, a failed run counting as budget + 1), averaged over the problems
that both files contain. Runs are permuted between baseline and candidate only
within each problem, so problems of different difficulty are never mixed. These
tests are the regression gate: per problem, 10 seeds only detect very large
drops, while the overall test detects a drop of 0.05 in the mean falsification
rate in about two thirds of comparisons with 10 seeds and almost always with 30.

Per problem, a one-sided Fisher exact test checks whether the candidate
falsifies less often than the baseline, and a Mann-Whitney U test whether it
needs more tests. A problem with p < alpha is marked "worse"; it is marked
"WORSE" only if it stays significant after Holm's correction over all the
per-problem tests (2 per problem), since about 2 * problems * alpha problems
are marked "worse" by chance alone.

With --fail-on-regression the exit code is 1 if an overall test has
p < alpha or a problem is "WORSE", so the comparison can gate a pull request.

Each run records problem_sha256, the hash of the file that defines its
problem. Only runs made with the current problem files are used: runs with
another hash are left out, with a warning. Runs without a hash (made before
it was recorded) are used for a problem only if it has no run with the
current hash. --any-problem-version uses all runs.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark.falsipy import CALIBRATION_FILE as CALIBRATION
from benchmark.falsipy.records import load_records


def current_runs(records, any_version=False):
    """The records made with the current version of their problem's file (see
    the module docstring), with a warning about the others. Records of
    problems that no longer exist are left out."""
    from benchmark.falsipy.problems import PROBLEM_SHA256  # pylint: disable=import-outside-toplevel

    unknown = sorted({r["problem"] for r in records if r["problem"] not in PROBLEM_SHA256})
    if unknown:
        print(f"Warning: runs of problems that no longer exist are left out: {', '.join(unknown)}.", file=sys.stderr)
    records = [r for r in records if r["problem"] in PROBLEM_SHA256]
    if any_version:
        return records
    current = {r["problem"] for r in records if r.get("problem_sha256") == PROBLEM_SHA256[r["problem"]]}
    kept, stale, legacy = [], defaultdict(int), defaultdict(int)
    for r in records:
        digest = r.get("problem_sha256")
        if digest == PROBLEM_SHA256[r["problem"]]:
            kept.append(r)
        elif digest is None and r["problem"] not in current:
            kept.append(r)
            legacy[r["problem"]] += 1
        else:
            stale[r["problem"]] += 1
    if stale:
        print(f"Warning: {sum(stale.values())} runs were made with another version of their problem's file and "
              f"are left out ({', '.join(f'{p}: {n}' for p, n in sorted(stale.items()))}). Rerun these problems, "
              f"or use --any-problem-version.", file=sys.stderr)
    if legacy:
        print(f"Note: {sum(legacy.values())} runs of {len(legacy)} problems record no problem_sha256 (made before "
              f"it was recorded) and are assumed to match the current problem files.", file=sys.stderr)
    return kept


def config_name(record: dict) -> str:
    name = record.get("label") or record["testsuitegenerator"]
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
    for name, runs in groups.items():
        hashes = {r.get("factory_sha256") for p in runs.values() for r in p} - {None}
        if len(hashes) > 1:
            print(f"Warning: the runs of {name} come from {len(hashes)} versions of the test suite generator's source file "
                  f"(factory_sha256 {', '.join(sorted(hashes))}).", file=sys.stderr)
    return groups


def cost(run):
    """Tests used by a run: tests to falsify, or budget + 1 if not falsified."""
    return run["tests_to_falsify"] if run["falsified"] else run["budget"] + 1


def problem_order():
    from benchmark.falsipy.problems import PROBLEMS  # pylint: disable=import-outside-toplevel
    return PROBLEMS


def summary(groups, markdown=False):
    from benchmark.falsipy.problems import PROBLEM_SHA256  # pylint: disable=import-outside-toplevel
    problems = problem_order()
    configs = list(groups)
    calibration = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
    present = [pid for pid in problems if any(pid in groups[c] for c in configs)]

    def random_reference(pid, budget):
        c = calibration.get(pid)
        if not c or c.get("problem_sha256") != PROBLEM_SHA256[pid]:  # missing or stale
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


PERMUTATIONS = 10000


def permutation_test(base, cand, permutations=PERMUTATIONS, seed=0):
    """One-sided stratified permutation test that the candidate's values are
    lower than the baseline's.

    base and cand are lists with one entry per problem (stratum), each an array
    of per-run values. The statistic is the mean over problems of
    mean(base) - mean(cand). Under the null hypothesis, baseline and candidate
    runs of a problem are exchangeable, so labels are permuted within each
    problem. Returns (statistic, p-value); the p-value counts the observed
    labelling as one of the permutations, so it is never 0."""
    rng = np.random.default_rng(seed)
    observed = 0.0
    null = np.zeros(permutations)
    for b, c in zip(base, cand):
        b, c = np.asarray(b, dtype=float), np.asarray(c, dtype=float)
        observed += b.mean() - c.mean()
        pooled = np.tile(np.concatenate([b, c]), (permutations, 1))
        pooled = rng.permuted(pooled, axis=1)
        null += pooled[:, :len(b)].mean(axis=1) - pooled[:, len(b):].mean(axis=1)
    n = len(base)
    observed, null = observed / n, null / n
    p = (1 + np.sum(null >= observed - 1e-12)) / (permutations + 1)
    return observed, float(p)


def format_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def holm(p_values):
    """Holm-adjusted p-values (family-wise error rate), in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def compare(base_records, cand_records, alpha=0.05, markdown=False):
    """Compares a candidate with a baseline. Returns a dict with the ids of the
    problems marked "worse" (uncorrected) and "WORSE" (after Holm), the overall
    p-values, and whether the candidate regressed (an overall test or a
    problem significant after correction)."""
    from scipy.stats import fisher_exact, mannwhitneyu  # pylint: disable=import-outside-toplevel

    base, cand = group(base_records), group(cand_records)
    if len(base) != 1 or len(cand) != 1:
        sys.exit(f"Each file must hold exactly one configuration; found {list(base)} and {list(cand)}.")
    (base_name, base_runs), = base.items()
    (cand_name, cand_runs), = cand.items()
    problems = problem_order()
    common = [p for p in problems if p in base_runs and p in cand_runs]
    if not common:
        sys.exit("The two files have no problem in common.")

    stats = []
    for pid in common:
        b, c = base_runs[pid], cand_runs[pid]
        kb, kc = sum(r["falsified"] for r in b), sum(r["falsified"] for r in c)
        table = [[kb, len(b) - kb], [kc, len(c) - kc]]
        # One-sided: is the candidate's falsification rate lower (or higher)?
        p_rate = fisher_exact(table, alternative="greater")[1]
        p_rate_better = fisher_exact(table, alternative="less")[1]
        cb, cc = [cost(r) for r in b], [cost(r) for r in c]
        if len(set(cb + cc)) > 1:
            p_tests = mannwhitneyu(cc, cb, alternative="greater").pvalue
            p_tests_better = mannwhitneyu(cc, cb, alternative="less").pvalue
        else:
            p_tests = p_tests_better = 1.0
        stats.append((pid, kb, len(b), kc, len(c), p_rate, p_rate_better, cb, cc, p_tests, p_tests_better))

    adjusted = holm([s[5] for s in stats] + [s[9] for s in stats])
    adj_rate, adj_tests = adjusted[:len(stats)], adjusted[len(stats):]

    header = ["problem", "landscape", "base", "cand", "p(rate)", "base tests", "cand tests", "p(tests)", ""]
    rows, worse, worse_corrected, better = [], [], [], []
    for i, (pid, kb, nb, kc, nc, p_rate, p_rate_better, cb, cc, p_tests, p_tests_better) in enumerate(stats):
        flag = ""
        if min(adj_rate[i], adj_tests[i]) < alpha:
            flag = "WORSE"
            worse_corrected.append(pid)
            worse.append(pid)
        elif p_rate < alpha or p_tests < alpha:
            flag = "worse"
            worse.append(pid)
        elif p_rate_better < alpha or p_tests_better < alpha:
            flag = "better"
            better.append(pid)
        rows.append([pid, problems[pid].landscape, f"{kb}/{nb}", f"{kc}/{nc}", format_p(p_rate),
                     f"{np.median(cb):.0f}", f"{np.median(cc):.0f}", format_p(p_tests), flag])

    # Overall tests over the common problems, each problem weighing the same.
    falsified_b = [[r["falsified"] for r in base_runs[p]] for p in common]
    falsified_c = [[r["falsified"] for r in cand_runs[p]] for p in common]
    rate_diff, p_rate_overall = permutation_test(falsified_b, falsified_c)
    # Tests as a fraction of the budget; negated so that "lower" means worse.
    cost_b = [[-cost(r) / r["budget"] for r in base_runs[p]] for p in common]
    cost_c = [[-cost(r) / r["budget"] for r in cand_runs[p]] for p in common]
    cost_diff, p_cost_overall = permutation_test(cost_b, cost_c)

    def overall(runs):
        return np.mean([np.mean([r["falsified"] for r in runs[p]]) for p in common])

    def mean_cost(runs):
        return np.mean([np.mean([cost(r) for r in runs[p]]) for p in common])

    footer = [["falsification rate", "all", f"{overall(base_runs):.3f}", f"{overall(cand_runs):.3f}",
               format_p(p_rate_overall), f"{mean_cost(base_runs):.1f}", f"{mean_cost(cand_runs):.1f}",
               format_p(p_cost_overall), ""]]
    print(f"base: {base_name}\ncand: {cand_name}\n"
          f"tests = median tests to the first falsifying test, a failed run counting as budget + 1; "
          f"in the last row, mean tests per run\n")
    _print_table(header, rows, footer, markdown)

    overall_worse = p_rate_overall < alpha or p_cost_overall < alpha
    print(f"\nOverall ({len(common)} problems, stratified permutation tests, one-sided):")
    print(f"  falsification rate {overall(base_runs):.3f} -> {overall(cand_runs):.3f} "
          f"(change {-rate_diff:+.3f}), p = {format_p(p_rate_overall)}")
    print(f"  mean tests per run {mean_cost(base_runs):.1f} -> {mean_cost(cand_runs):.1f}, "
          f"p = {format_p(p_cost_overall)}")
    print(f"  {'WORSE' if overall_worse else 'no significant regression'} at alpha = {alpha}")
    print(f"\n{len(worse_corrected)} problem(s) WORSE after Holm correction: {', '.join(worse_corrected) or '-'}")
    print(f"{len(worse)} problem(s) worse (p < {alpha}, uncorrected): {', '.join(worse) or '-'}")
    print(f"{len(better)} problem(s) better (p < {alpha}, uncorrected): {', '.join(better) or '-'}")
    print(f"About {2 * len(common) * alpha:.1f} problems are marked worse by chance alone at alpha = {alpha}: "
          f"confirm an uncorrected mark with more seeds.")
    return {"worse": worse, "worse_corrected": worse_corrected, "better": better,
            "p_rate": p_rate_overall, "p_tests": p_cost_overall,
            "regressed": overall_worse or bool(worse_corrected)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", type=Path, help="Result files to summarize.")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown tables.")
    parser.add_argument("--any-problem-version", action="store_true",
                        help="Use runs made with any version of the problem files, not only the current one.")
    args = parser.parse_args(argv)

    def load(path):
        return current_runs(load_records(path), args.any_problem_version)

    if args.compare:
        result = compare(load(args.compare[0]), load(args.compare[1]), args.alpha, args.markdown)
        if result["regressed"] and args.fail_on_regression:
            sys.exit(1)
        return
    if not args.files:
        parser.error("Give result files to summarize, or --compare BASELINE CANDIDATE.")
    records = current_runs([r for f in args.files for r in load_records(f)], args.any_problem_version)
    summary(group(records), args.markdown)


if __name__ == "__main__":
    main()
