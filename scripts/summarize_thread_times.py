#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""Aggregate the repeated load-imbalance profile (results/thread_times.csv).

Raw schema (one row per thread per run, written by scripts/imbalance.sh):
  run,impl,dataset,threads,schedule,iters,thread,busy_s,idle_s,loop_s

Each run is one execution, and its metrics are computed from that run alone:
  B_mean          = (1/P) * sum_i B_i            (B_i = busy time of thread i)
  imbalance ratio = max_i(B_i) / B_mean
  mean busy share = B_mean / T_loop * 100        (percent)

The summary reports the MEDIAN of each run-level metric over the runs of a
configuration. Thread records from different runs are never pooled into one
execution.

Summary schema (results/thread_times_summary.csv):
  dataset,version,threads,iters,runs,median_loop_s,median_imbalance_ratio,median_busy_share_pct

A file without the `run` column is the older single-run profile ("legacy"): it
is read as run 1 and reported as such.

Usage: uv run scripts/summarize_thread_times.py [raw.csv] [summary.csv]
           [--expect-runs N] [--expect-threads P] [--expect-configs N]
Exit code 1 if a run is incomplete or inconsistent, or an expectation is not met.
"""
import argparse
import csv
import math
import sys
from collections import OrderedDict
from statistics import median

SUMMARY_COLS = ["dataset", "version", "threads", "iters", "runs", "median_loop_s",
                "median_imbalance_ratio", "median_busy_share_pct"]


def load(path):
    """-> (runs, legacy, problems).

    runs: OrderedDict {(dataset, version, threads, iters): {run: [(thread, busy, idle, loop)]}}
    version is the schedule column: static, dynamic-64 or edge-balanced.
    """
    runs, problems = OrderedDict(), []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        legacy = "run" not in (reader.fieldnames or [])
        for n, row in enumerate(reader, start=2):
            try:
                key = (row["dataset"], row["schedule"], int(row["threads"]), int(row["iters"]))
                run = 1 if legacy else int(row["run"])
                rec = (int(row["thread"]), float(row["busy_s"]), float(row["idle_s"]),
                       float(row["loop_s"]))
            except (KeyError, TypeError, ValueError):
                problems.append(f"{path}:{n}: malformed row")
                continue
            if not all(math.isfinite(x) and x >= 0 for x in rec[1:]):
                problems.append(f"{path}:{n}: negative or non-finite time")
            runs.setdefault(key, OrderedDict()).setdefault(run, []).append(rec)
    return runs, legacy, problems


def run_metrics(recs, threads):
    """Metrics of ONE execution -> (dict, problems). recs = [(thread, busy, idle, loop)]."""
    problems = []
    tids = sorted(r[0] for r in recs)
    if tids != list(range(threads)):
        problems.append(f"has {len(recs)} thread records, expected threads 0..{threads - 1}")
    loops = {r[3] for r in recs}
    if len(loops) != 1:
        problems.append("loop_s differs between the threads of one run")
    busy = [r[1] for r in sorted(recs)]
    loop = recs[0][3]
    mean = sum(busy) / len(busy)
    if mean <= 0 or loop <= 0:
        problems.append("zero busy or loop time")
        return None, problems
    return dict(loop_s=loop, busy=busy, mean_busy_s=mean, max_busy_s=max(busy),
                ratio=max(busy) / mean, share_pct=100.0 * mean / loop), problems


def aggregate(runs):
    """-> (rows, problems). One row per configuration: medians of the run-level metrics."""
    rows, problems = [], []
    for (ds, ver, p, it), by_run in runs.items():
        ms = []
        for run, recs in by_run.items():
            m, bad = run_metrics(recs, p)
            problems += [f"{ds} {ver} P={p} run {run}: {b}" for b in bad]
            if m:
                ms.append(m)
        if not ms:
            continue
        rows.append(dict(dataset=ds, version=ver, threads=p, iters=it, runs=len(ms),
                         median_loop_s=median(m["loop_s"] for m in ms),
                         median_imbalance_ratio=median(m["ratio"] for m in ms),
                         median_busy_share_pct=median(m["share_pct"] for m in ms),
                         per_run=ms))
    return rows, problems


def write_summary(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SUMMARY_COLS)
        for r in rows:
            w.writerow([r["dataset"], r["version"], r["threads"], r["iters"], r["runs"],
                        f"{r['median_loop_s']:.6f}", f"{r['median_imbalance_ratio']:.6f}",
                        f"{r['median_busy_share_pct']:.4f}"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("raw", nargs="?", default="results/thread_times.csv")
    ap.add_argument("summary", nargs="?", default="results/thread_times_summary.csv")
    ap.add_argument("--expect-runs", type=int)
    ap.add_argument("--expect-threads", type=int)
    ap.add_argument("--expect-configs", type=int)
    a = ap.parse_args()

    runs, legacy, problems = load(a.raw)
    rows, bad = aggregate(runs)
    problems += bad
    if legacy:
        print(f"warning: {a.raw} has no `run` column: legacy single-run profile, "
              "medians are over 1 run", file=sys.stderr)
    if a.expect_configs is not None and len(rows) != a.expect_configs:
        problems.append(f"{len(rows)} configurations, expected {a.expect_configs}")
    for r in rows:
        name = f"{r['dataset']} {r['version']} P={r['threads']}"
        if a.expect_runs is not None and r["runs"] != a.expect_runs:
            problems.append(f"{name}: {r['runs']} complete run(s), expected {a.expect_runs}")
        if a.expect_threads is not None and r["threads"] != a.expect_threads:
            problems.append(f"{name}: expected {a.expect_threads} threads")

    if problems:
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr)
        sys.exit(f"{a.raw}: {len(problems)} problem(s); summary NOT written")
    write_summary(rows, a.summary)
    for r in rows:
        print(f"{r['dataset']:<14} {r['version']:<14} P={r['threads']:<3} runs={r['runs']}  "
              f"median loop {r['median_loop_s']:.4f} s  max/mean {r['median_imbalance_ratio']:.3f}"
              f"  mean busy share {r['median_busy_share_pct']:.1f}%")
    print(f"wrote {a.summary}")


if __name__ == "__main__":
    main()
