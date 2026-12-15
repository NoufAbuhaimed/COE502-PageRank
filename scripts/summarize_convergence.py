#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""Validate and aggregate the repeated convergence runs (results/convergence.csv).

Raw schema (one row per run, written by scripts/convergence.sh):
  run,impl,dataset,threads,schedule,iters,max_change,rank_sum,time_s

Summary schema (results/convergence_summary.csv, one row per configuration):
  dataset,version,threads,runs,min_iters,max_iters,median_time_s,min_time_s,max_time_s,
  max_final_change,max_rank_sum_error

  version             serial | dynamic-64 | edge-balanced
  max_final_change    largest final max |rank change| over the runs
  max_rank_sum_error  largest |rank_sum - 1| over the runs

Per-run validation (results/convergence_validation.csv when --validation is given):
  run,dataset,version,threads,iters,status,max_change,rank_sum_error,max_abs_diff_vs_serial,result

  status  converged          max_change < tol
          max_iters_reached  stopped at the iteration limit without meeting tol
  result  REF (serial), PASS or FAIL. FAIL when: a value is non-finite; the run
          stopped although neither stopping condition holds; |rank_sum - 1| is
          above the bound; or the ranks differ from the same round's serial ranks
          (scripts/validate.py, passed in with --rank-diffs).

The rank sum alone does not prove correctness, so the rank comparison is part of
the result whenever --rank-diffs is given.

A file without the `run` column is the older single-run experiment ("legacy"):
it is read as run 1 and reported as such.

Usage: uv run scripts/summarize_convergence.py [raw.csv] [summary.csv]
           [--tol 1e-10] [--max-iters 100] [--expect-runs N] [--expect-configs N]
           [--rank-diffs diffs.csv] [--validation validation.csv]
Exit code 1 if any run fails validation or an expectation is not met.
"""
import argparse
import csv
import math
import sys
from collections import OrderedDict
from statistics import median

RAW_COLS = ["run", "impl", "dataset", "threads", "schedule", "iters", "max_change", "rank_sum",
            "time_s"]
SUMMARY_COLS = ["dataset", "version", "threads", "runs", "min_iters", "max_iters",
                "median_time_s", "min_time_s", "max_time_s", "max_final_change",
                "max_rank_sum_error"]
VALIDATION_COLS = ["run", "dataset", "version", "threads", "iters", "status", "max_change",
                   "rank_sum_error", "max_abs_diff_vs_serial", "result"]
RANK_SUM_BOUND = 1e-9   # |rank_sum - 1| above this fails a run


def version_of(impl, schedule):
    return "serial" if impl == "serial" else schedule


def load(path):
    """-> (rows, legacy, problems). rows = list of dicts in file order."""
    rows, problems = [], []
    with open(path, newline="") as f:
        lines = [ln for ln in csv.reader(f) if ln]
    legacy = not lines or lines[0][0] != "run"
    for n, ln in enumerate(lines, start=1):
        if ln[0] in ("run", "impl"):
            continue
        if legacy:
            ln = ["1"] + ln
        if len(ln) != len(RAW_COLS):
            problems.append(f"{path}:{n}: expected {len(RAW_COLS)} fields, got {len(ln)}")
            continue
        try:
            r = dict(run=int(ln[0]), impl=ln[1], dataset=ln[2], threads=int(ln[3]),
                     schedule=ln[4], iters=int(ln[5]), max_change=float(ln[6]),
                     rank_sum=float(ln[7]), time_s=float(ln[8]))
        except ValueError:
            problems.append(f"{path}:{n}: malformed row")
            continue
        r["version"] = version_of(r["impl"], r["schedule"])
        rows.append(r)
    return rows, legacy, problems


def check_run(r, tol, max_iters):
    """-> (status, [reasons the run fails])."""
    bad = []
    if not all(math.isfinite(r[k]) for k in ("max_change", "rank_sum", "time_s")):
        return "invalid", ["non-finite value"]
    if r["time_s"] <= 0:
        bad.append("non-positive time")
    if r["max_change"] < tol and r["iters"] <= max_iters:
        status = "converged"
    elif r["iters"] == max_iters:
        status = "max_iters_reached"
    else:
        status = "invalid"
        bad.append(f"stopped after {r['iters']} iterations with max_change {r['max_change']:.3e}"
                   f" (tol {tol:g}, limit {max_iters})")
    if abs(r["rank_sum"] - 1.0) > RANK_SUM_BOUND:
        bad.append(f"|rank_sum - 1| = {abs(r['rank_sum'] - 1.0):.3e} > {RANK_SUM_BOUND:g}")
    return status, bad


def aggregate(rows):
    """One summary row per (dataset, version, threads), in first-seen order."""
    groups = OrderedDict()
    for r in rows:
        groups.setdefault((r["dataset"], r["version"], r["threads"]), []).append(r)
    out = []
    for (ds, ver, p), rs in groups.items():
        t = [r["time_s"] for r in rs]
        out.append(dict(dataset=ds, version=ver, threads=p, runs=len(rs),
                        run_ids=sorted(r["run"] for r in rs),
                        min_iters=min(r["iters"] for r in rs),
                        max_iters=max(r["iters"] for r in rs),
                        median_time_s=median(t), min_time_s=min(t), max_time_s=max(t),
                        max_final_change=max(r["max_change"] for r in rs),
                        max_rank_sum_error=max(abs(r["rank_sum"] - 1.0) for r in rs)))
    return out


def iteration_notes(summary):
    """Human-readable notes on iteration-count differences (reported, not failures)."""
    notes = []
    by_ds = OrderedDict()
    for s in summary:
        by_ds.setdefault(s["dataset"], []).append(s)
        if s["min_iters"] != s["max_iters"]:
            notes.append(f"{s['dataset']} {s['version']}: iteration count varies across runs "
                         f"({s['min_iters']}-{s['max_iters']})")
    for ds, ss in by_ds.items():
        counts = {s["version"]: (s["min_iters"], s["max_iters"]) for s in ss}
        if len(set(counts.values())) > 1:
            notes.append(f"{ds}: iteration counts differ between implementations: " + ", ".join(
                f"{v} {lo}" if lo == hi else f"{v} {lo}-{hi}" for v, (lo, hi) in counts.items()))
    return notes


def write_summary(summary, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SUMMARY_COLS)
        for s in summary:
            w.writerow([s["dataset"], s["version"], s["threads"], s["runs"], s["min_iters"],
                        s["max_iters"], f"{s['median_time_s']:.6f}", f"{s['min_time_s']:.6f}",
                        f"{s['max_time_s']:.6f}", f"{s['max_final_change']:.6e}",
                        f"{s['max_rank_sum_error']:.3e}"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("raw", nargs="?", default="results/convergence.csv")
    ap.add_argument("summary", nargs="?", default="results/convergence_summary.csv")
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--max-iters", type=int, default=100)
    ap.add_argument("--expect-runs", type=int)
    ap.add_argument("--expect-configs", type=int)
    ap.add_argument("--rank-diffs", help="CSV run,dataset,version,max_abs_diff,result")
    ap.add_argument("--validation", help="write the per-run validation CSV here")
    a = ap.parse_args()

    rows, legacy, problems = load(a.raw)
    if legacy:
        print(f"warning: {a.raw} has no `run` column: legacy single-run experiment",
              file=sys.stderr)

    diffs = None
    if a.rank_diffs:
        with open(a.rank_diffs, newline="") as f:
            diffs = {(int(d[0]), d[1], d[2]): (d[3], d[4]) for d in csv.reader(f) if d}

    seen, validation = set(), []
    for r in rows:
        name = f"run {r['run']} {r['dataset']} {r['version']}"
        key = (r["run"], r["dataset"], r["version"], r["threads"])
        if key in seen:
            problems.append(f"{name}: duplicate row")
        seen.add(key)
        status, bad = check_run(r, a.tol, a.max_iters)
        diff, verdict = "", ""
        if diffs is not None:
            diff, verdict = diffs.get((r["run"], r["dataset"], r["version"]), ("", "MISSING"))
            if verdict not in ("PASS", "REF"):
                bad.append(f"rank comparison with serial: {verdict or 'no result'}"
                           + (f" (max_abs_diff {diff})" if diff else ""))
        problems += [f"{name}: {b}" for b in bad]
        result = "FAIL" if bad else ("REF" if r["version"] == "serial" else "PASS")
        validation.append([r["run"], r["dataset"], r["version"], r["threads"], r["iters"], status,
                           f"{r['max_change']:.6e}", f"{abs(r['rank_sum'] - 1.0):.3e}", diff,
                           result])

    summary = aggregate(rows)
    if a.expect_configs is not None and len(summary) != a.expect_configs:
        problems.append(f"{len(summary)} configurations, expected {a.expect_configs}")
    for s in summary:
        if a.expect_runs is not None and s["run_ids"] != list(range(1, a.expect_runs + 1)):
            problems.append(f"{s['dataset']} {s['version']}: runs {s['run_ids']}, expected "
                            f"1..{a.expect_runs}")

    if a.validation:
        with open(a.validation, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(VALIDATION_COLS)
            w.writerows(validation)

    notes = iteration_notes(summary)
    notes += [f"run {v[0]} {v[1]} {v[2]}: stopped at the iteration limit, tolerance not met"
              for v in validation if v[5] == "max_iters_reached"]
    for n in notes:
        print(f"note: {n}")
    if not notes:
        print("note: every run met the tolerance; iteration counts are identical across runs "
              "and implementations")

    if problems:
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr)
        sys.exit(f"{a.raw}: {len(problems)} problem(s); summary NOT written")
    write_summary(summary, a.summary)
    for s in summary:
        it = s["min_iters"] if s["min_iters"] == s["max_iters"] else \
            f"{s['min_iters']}-{s['max_iters']}"
        print(f"{s['dataset']:<14} {s['version']:<14} P={s['threads']:<3} runs={s['runs']}  "
              f"iters {it}  median {s['median_time_s']:.6f} s  "
              f"[{s['min_time_s']:.6f}, {s['max_time_s']:.6f}]")
    print(f"wrote {a.summary} ({len(rows)} runs, {len(summary)} configurations)")


if __name__ == "__main__":
    main()
