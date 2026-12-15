#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = ["matplotlib"]
# ///
"""Plot per-thread busy vs idle time from results/thread_times.csv.

One panel per (dataset, version); one stacked bar per thread.
busy = time in its share of the update loop, idle = the rest of the timed loop
(waiting at the barrier, plus phase 1 and fork/join in parallel.cpp).

Repeated measurements (file with a `run` column):
  - bar height  = median over the runs of that thread's busy time,
  - whisker     = minimum to maximum of that thread's busy time over the runs,
  - idle bar    = median loop time - median busy time,
  - panel title = median over the runs of the run-level loop time and of the
                  run-level imbalance ratio max(B_i) / mean(B_i). Each ratio is
                  computed inside one run; runs are never pooled.
A legacy single-run file is drawn the same way with n = 1 (no whiskers).

Usage: uv run scripts/plot_thread_times.py results/thread_times.csv plots/thread_imbalance.png
"""
import os
import sys
from collections import OrderedDict
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_thread_times import aggregate, load  # noqa: E402

LABELS = {"static": "static", "dynamic-64": "dynamic,64", "edge-balanced": "edge-balanced (opt)"}


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "results/thread_times.csv"
    out = sys.argv[2] if len(sys.argv) > 2 else "plots/thread_imbalance.png"
    runs, legacy, problems = load(src)
    rows, bad = aggregate(runs)
    for p in problems + bad:
        print(f"warning: {p}", file=sys.stderr)
    if not rows:
        sys.exit(f"{src}: nothing to plot")
    groups = OrderedDict(((r["dataset"], r["version"]), r) for r in rows)

    datasets = list(OrderedDict.fromkeys(k[0] for k in groups))
    versions = list(OrderedDict.fromkeys(k[1] for k in groups))
    fig, axes = plt.subplots(len(datasets), len(versions), sharey="row",
                             figsize=(4.2 * len(versions), 3.4 * len(datasets)), squeeze=False)
    for i, ds in enumerate(datasets):
        for j, ver in enumerate(versions):
            ax = axes[i][j]
            r = groups.get((ds, ver))
            if r is None:
                ax.axis("off")
                continue
            per_run = [m["busy"] for m in r["per_run"]]      # one list of P values per run
            tids = list(range(r["threads"]))
            busy = [median(b[t] for b in per_run) for t in tids]
            loop = r["median_loop_s"]
            idle = [max(0.0, loop - b) for b in busy]
            ax.bar(tids, busy, color="#3b6fb6", label="busy (median)")
            ax.bar(tids, idle, bottom=busy, color="#d9d9d9", label="idle (median loop − busy)")
            if r["runs"] > 1:
                lo = [b - min(x[t] for x in per_run) for t, b in zip(tids, busy)]
                hi = [max(x[t] for x in per_run) - b for t, b in zip(tids, busy)]
                ax.errorbar(tids, busy, yerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.8,
                            capsize=2, label="busy min–max over runs")
            ax.set_title(f"{ds} · {LABELS.get(ver, ver)}\nmedian loop {loop:.2f} s · "
                         f"median max/mean {r['median_imbalance_ratio']:.2f} · n = {r['runs']}",
                         fontsize=9)
            ax.set_xlabel("thread")
            ax.set_xticks(tids if len(tids) <= 16 else tids[::2])
            if j == 0:
                ax.set_ylabel("time (s)")
            ax.tick_params(labelsize=8)
    axes[0][0].legend(fontsize=7, loc="upper right")
    n = sorted({r["runs"] for r in rows})
    how = ("single run per configuration (legacy data)" if legacy or n == [1] else
           f"bars: per-thread median of {'/'.join(map(str, n))} runs; "
           "max/mean: median of the per-run ratios")
    fig.suptitle(f"Per-thread busy vs idle time in the rank-update loop\n{how}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
