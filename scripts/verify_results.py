#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""Check that the result files are complete and consistent with each other.

Read-only: it never rewrites or "repairs" a result file. Every formula is
recomputed here from the raw timings, independently of scripts/plot_results.py:

  median time  T_P       median of the runs of a configuration
  speedup      S_P = T_serial / T_P          (T_serial = median serial time, same graph)
  efficiency   E_P = S_P / P
  Karp-Flatt   e_P = (1/S_P - 1/P) / (1 - 1/P)     undefined for P = 1 (blank in the CSV)

All intermediate values keep full double precision; rounding happens only when
a value is compared with a rounded number stored in a CSV.

Files:
  results/raw_timings.csv      560 runs = 112 configurations x 5 runs, 1000 iterations
  results/summary.csv          must match the values recomputed from raw_timings.csv
  results/correctness.csv      3 serial references + 45 OpenMP comparisons, all PASS
  results/convergence.csv      repeated (run column) or legacy single-run
  results/thread_times.csv     repeated (run column) or legacy single-run
  results/variability.csv      optional, checked against raw_timings.csv when present

Legacy single-run supplementary files are reported as WARN (pending repetition
on the benchmark machine), not as failures; --strict turns warnings into failures.

Usage: uv run scripts/verify_results.py [--results DIR] [--strict]
Exit code 1 if any check fails.
"""
import argparse
import csv
import math
import os
import sys
from collections import defaultdict
from statistics import mean, median, stdev

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_convergence as conv  # noqa: E402
import summarize_thread_times as tt  # noqa: E402

GRAPHS = ["pr_u10k_100k", "pr_s10k_100k", "pr_u100k_1m", "pr_s100k_1m", "pr_u500k_5m",
          "pr_s500k_5m"]
THREADS = [1, 2, 4, 8, 16]
MAIN = ["static", "dynamic-64", "edge-balanced"]
SWEEP_GRAPHS, SWEEP_THREADS = ["pr_s100k_1m", "pr_s500k_5m"], [8, 16]
SWEEP_CHUNKS = [16, 64, 256, 1024, 4096]
RUNS, ITERS = 5, 1000
SUMMARY_REL_TOL = 1e-5     # summary.csv stores 6 significant digits (%.6g): half a unit in
                           # the 6th digit is a relative error of at most 5e-6
# Speedups quoted in the report (2 decimals). They must still follow from the raw data.
REPORTED = [("pr_u100k_1m", "edge-balanced", 16, 13.56), ("pr_u500k_5m", "static", 16, 12.66),
            ("pr_s500k_5m", "static", 16, 1.55), ("pr_s500k_5m", "dynamic-64", 16, 3.83),
            ("pr_s500k_5m", "edge-balanced", 16, 12.45)]
CONV_GRAPHS = ["pr_u100k_1m", "pr_s100k_1m", "pr_u500k_5m", "pr_s500k_5m"]
CONV_VERSIONS = [("serial", 1), ("dynamic-64", 16), ("edge-balanced", 16)]
PROF_GRAPHS = ["pr_u500k_5m", "pr_s500k_5m"]


class Report:
    def __init__(self):
        self.fail = self.warn = 0

    def section(self, title):
        print(f"\n== {title}")

    def ok(self, msg):
        print(f"  [PASS] {msg}")

    def info(self, msg):
        print(f"  [INFO] {msg}")

    def warning(self, msg):
        self.warn += 1
        print(f"  [WARN] {msg}")

    def failure(self, msg, details=()):
        self.fail += 1
        print(f"  [FAIL] {msg}")
        for d in list(details)[:10]:
            print(f"         - {d}")
        if len(details) > 10:
            print(f"         ... and {len(details) - 10} more")

    def check(self, msg, problems):
        self.failure(msg, problems) if problems else self.ok(msg)


def expected_configs():
    cfg = set()
    for g in GRAPHS:
        cfg.add((g, "serial", 1))
        cfg |= {(g, v, p) for v in MAIN for p in THREADS}
    cfg |= {(g, f"dynamic-{c}", p) for g in SWEEP_GRAPHS for p in SWEEP_THREADS
            for c in SWEEP_CHUNKS}
    return cfg


def close(a, b, rel=SUMMARY_REL_TOL):
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)


def recompute(times):
    """{(ds, version, P): [t]} -> {(ds, version, P): dict(median, speedup, efficiency, kf)}."""
    serial = {ds: median(t) for (ds, v, _), t in times.items() if v == "serial"}
    out = {}
    for (ds, v, p), t in times.items():
        med = median(t)
        s = serial[ds] / med if ds in serial and med > 0 else None
        out[(ds, v, p)] = dict(
            median=med, min=min(t), max=max(t), runs=len(t), speedup=s,
            efficiency=None if s is None else s / p,
            kf=None if s is None or p == 1 else (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p))
    return out


# ---- raw_timings.csv -----------------------------------------------------------------
def check_raw(rep, path):
    rep.section(f"{path}: main timing experiment")
    times, run_ids = defaultdict(list), defaultdict(list)
    malformed, bad_time, nonfinite, bad_iters, bad_label, bad_sum = [], [], [], [], [], []
    n = 0
    with open(path, newline="") as f:
        for ln, row in enumerate(csv.DictReader(f), start=2):
            n += 1
            try:
                key = (row["dataset"], row["version"], int(row["threads"]))
                run, iters = int(row["run"]), int(row["iters"])
                t, mc, rs = float(row["time_s"]), float(row["max_change"]), float(row["rank_sum"])
            except (KeyError, TypeError, ValueError):
                malformed.append(f"line {ln}")
                continue
            name = f"line {ln} ({key[0]} {key[1]} P={key[2]} run {run})"
            if not all(math.isfinite(x) for x in (t, mc, rs)):
                nonfinite.append(name)
                continue
            if t <= 0:
                bad_time.append(f"{name}: time_s = {t}")
            if iters != ITERS:
                bad_iters.append(f"{name}: iters = {iters}")
            if abs(rs - 1.0) > 1e-9:
                bad_sum.append(f"{name}: rank_sum = {rs!r}")
            want = ("serial", "none") if key[1] == "serial" else \
                   ("openmp_opt", "edge-balanced") if key[1] == "edge-balanced" else \
                   ("openmp", key[1])
            if (row["impl"], row["schedule"]) != want or \
                    (key[1] == "serial" and key[2] != 1):
                bad_label.append(f"{name}: impl={row['impl']} schedule={row['schedule']}")
            times[key].append(t)
            run_ids[key].append(run)

    rep.check("every row parses", malformed)
    rep.check("no non-finite values (time, max change, rank sum)", nonfinite)
    rep.check("no zero or negative execution times", bad_time)
    rep.check(f"every run did exactly {ITERS} iterations (fixed-iteration timing runs)", bad_iters)
    rep.check("version label agrees with the impl and schedule printed by the binary", bad_label)
    rep.check("rank sum within 1e-9 of 1.0 in every run (sanity check only)", bad_sum)

    want = expected_configs()
    missing = sorted(want - set(times))
    extra = sorted(set(times) - want)
    rep.check(f"all {len(want)} expected configurations present",
              [f"missing {c}" for c in missing])
    rep.check("no unexpected configurations", [f"unexpected {c}" for c in extra])
    dup = [f"{k}: runs {sorted(r)}" for k, r in run_ids.items() if len(set(r)) != len(r)]
    rep.check("no duplicate (configuration, run) rows", dup)
    wrong = [f"{k}: runs {sorted(r)}" for k, r in run_ids.items()
             if sorted(r) != list(range(1, RUNS + 1))]
    rep.check(f"every configuration has runs 1..{RUNS}, each exactly once", wrong)
    if n == len(want) * RUNS:
        rep.ok(f"{n} timing records = {len(want)} configurations x {RUNS} runs")
    else:
        rep.failure(f"{n} timing records, expected {len(want) * RUNS}")
    return times


# ---- summary.csv -----------------------------------------------------------------------
def check_summary(rep, path, times):
    rep.section(f"{path}: medians, speedup, efficiency, Karp-Flatt vs recomputed values")
    calc = recompute(times)
    rows, dup = {}, []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["version"], int(row["threads"]))
            if key in rows:
                dup.append(str(key))
            rows[key] = row
    rep.check("no duplicate configurations", dup)
    rep.check("same configurations as raw_timings.csv",
              [f"only in raw: {k}" for k in sorted(set(calc) - set(rows))] +
              [f"only in summary: {k}" for k in sorted(set(rows) - set(calc))])

    bad = defaultdict(list)
    worst = defaultdict(float)
    for key in sorted(set(calc) & set(rows)):
        c, row = calc[key], rows[key]
        name = f"{key[0]} {key[1]} P={key[2]}"
        if int(row["runs"]) != c["runs"]:
            bad["runs"].append(f"{name}: summary {row['runs']}, raw {c['runs']}")
        for col, field in (("median_s", "median"), ("min_s", "min"), ("max_s", "max"),
                           ("speedup", "speedup"), ("efficiency", "efficiency"),
                           ("karp_flatt", "kf")):
            got, exp = row[col].strip(), c[field]
            if exp is None:
                if got:
                    bad[col].append(f"{name}: must be blank, summary has {got}")
                continue
            if not got:
                bad[col].append(f"{name}: blank, recomputed {exp:.6g}")
                continue
            g = float(got)
            if not math.isfinite(g):
                bad[col].append(f"{name}: non-finite value {got}")
            elif not close(g, exp):
                bad[col].append(f"{name}: summary {got}, recomputed {exp:.8g}")
            elif exp:
                worst[col] = max(worst[col], abs(g - exp) / abs(exp))
    rep.check("run counts match", bad["runs"])
    for col, label in (("median_s", "median time = median of the raw runs"),
                       ("min_s", "minimum time"), ("max_s", "maximum time"),
                       ("speedup", "speedup S_P = T_serial / T_P"),
                       ("efficiency", "efficiency E_P = S_P / P"),
                       ("karp_flatt", "Karp-Flatt e_P = (1/S_P - 1/P) / (1 - 1/P), blank at P = 1")):
        rep.check(f"{label}  (max relative deviation {worst[col]:.1e}, tolerance "
                  f"{SUMMARY_REL_TOL:g})", bad[col])

    neg = [k for k, c in calc.items() if c["kf"] is not None and c["kf"] < 0]
    sup = [k for k, c in calc.items() if c["efficiency"] is not None and c["efficiency"] > 1
           and k[1] != "serial"]
    rep.info(f"{len(neg)} configuration(s) have a negative Karp-Flatt value and {len(sup)} have "
             "efficiency > 1 (super-linear vs the serial median); both are legitimate outcomes "
             "of the measurements and are accepted")
    for k in sorted(sup):
        rep.info(f"  efficiency > 1: {k[0]} {k[1]} P={k[2]}: E = {calc[k]['efficiency']:.4f}"
                 + (f", e = {calc[k]['kf']:.4f}" if calc[k]["kf"] is not None else ""))

    wrong = []
    for ds, v, p, quoted in REPORTED:
        s = calc.get((ds, v, p), {}).get("speedup")
        if s is None or f"{s:.2f}" != f"{quoted:.2f}":
            wrong.append(f"{ds} {v} P={p}: report {quoted:.2f}, recomputed "
                         + ("n/a" if s is None else f"{s:.4f}"))
    rep.check("speedups quoted in the report follow from the raw data: "
              + ", ".join(f"{q:.2f}x" for *_, q in REPORTED), wrong)
    return calc


# ---- correctness.csv -------------------------------------------------------------------
def check_correctness(rep, path):
    rep.section(f"{path}: serial vs OpenMP rank comparison")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    ref = [r for r in rows if r["result"] == "REF"]
    par = [r for r in rows if r["result"] != "REF"]
    notpass = [f"{r['dataset']} P={r['threads']} {r['schedule']}: {r['result'] or 'no result'}"
               for r in par if r["result"] != "PASS"]
    if len(par) == 45 and len(ref) == 3:
        rep.ok("3 serial references and 45 OpenMP comparisons "
               "(3 graphs x 3 versions x 5 thread counts)")
    else:
        rep.failure(f"{len(ref)} references and {len(par)} comparisons, expected 3 and 45")
    rep.check("all OpenMP comparisons PASS", notpass)
    keys = [(r["dataset"], r["threads"], r["schedule"]) for r in rows]
    rep.check("no duplicate comparisons", sorted({str(k) for k in keys if keys.count(k) > 1}))
    bad, worst = [], 0.0
    for r in par:
        try:
            d = float(r["max_abs_diff_vs_serial"])
            if not math.isfinite(d) or not math.isfinite(float(r["max_change"])) \
                    or not math.isfinite(float(r["rank_sum"])):
                raise ValueError
            worst = max(worst, d)
        except ValueError:
            bad.append(f"{r['dataset']} P={r['threads']} {r['schedule']}")
    rep.check(f"rank differences are finite (largest |difference| vs serial: {worst:.1e})", bad)
    by_ds = defaultdict(set)
    for r in rows:
        by_ds[r["dataset"]].add(r["iters"])
    rep.check("OpenMP runs converge in the same number of iterations as serial",
              [f"{ds}: iteration counts {sorted(v)}" for ds, v in by_ds.items() if len(v) > 1])


# ---- convergence.csv -------------------------------------------------------------------
def check_convergence(rep, results):
    path = os.path.join(results, "convergence.csv")
    rep.section(f"{path}: convergence experiment")
    rows, legacy, problems = conv.load(path)
    rep.check("every row parses", problems)
    bad = []
    for r in rows:
        status, why = conv.check_run(r, 1e-10, 100)
        bad += [f"run {r['run']} {r['dataset']} {r['version']}: {w}" for w in why]
    rep.check("every run: finite values, a stopping condition holds (max change < 1e-10 or "
              "100 iterations), |rank sum - 1| <= 1e-9", bad)
    summary = conv.aggregate(rows)
    want = {(g, v, p) for g in CONV_GRAPHS for v, p in CONV_VERSIONS}
    have = {(s["dataset"], s["version"], s["threads"]) for s in summary}
    rep.check("the 12 configurations (4 graphs x serial / dynamic,64 / edge-balanced) are present",
              [f"missing {c}" for c in sorted(want - have)] +
              [f"unexpected {c}" for c in sorted(have - want)])
    for note in conv.iteration_notes(summary):
        rep.info(note)
    if legacy:
        rep.warning(f"LEGACY single-run file ({len(rows)} measurements, no `run` column): not a "
                    "repeated measurement. Pending: RUNS=5 MAX_ITERS=100 TOL=1e-10 THREADS=16 "
                    "make convergence on the benchmark machine")
        return
    rep.info("repeated-measurement file (has a `run` column)")
    rep.check("5 runs (1..5) per configuration, 60 measurements",
              [f"{s['dataset']} {s['version']}: runs {s['run_ids']}" for s in summary
               if s["run_ids"] != [1, 2, 3, 4, 5]] +
              ([] if len(rows) == 60 else [f"{len(rows)} rows"]))
    spath = os.path.join(results, "convergence_summary.csv")
    if not os.path.exists(spath):
        rep.failure(f"{spath} is missing")
    else:
        with open(spath, newline="") as f:
            stored = {(r["dataset"], r["version"], int(r["threads"])): r
                      for r in csv.DictReader(f)}
        bad = []
        for s in summary:
            key = (s["dataset"], s["version"], s["threads"])
            r = stored.get(key)
            if r is None:
                bad.append(f"{key}: not in summary")
                continue
            if (int(r["runs"]), int(r["min_iters"]), int(r["max_iters"])) != \
                    (s["runs"], s["min_iters"], s["max_iters"]):
                bad.append(f"{key}: runs / iteration range differ")
            for col in ("median_time_s", "min_time_s", "max_time_s"):
                if abs(float(r[col]) - s[col]) > 5.1e-7:      # stored with 6 decimals
                    bad.append(f"{key}: {col} summary {r[col]}, recomputed {s[col]:.7f}")
        rep.check(f"{spath} matches the medians recomputed from the raw runs", bad)
    vpath = os.path.join(results, "convergence_validation.csv")
    if not os.path.exists(vpath):
        rep.failure(f"{vpath} is missing (per-run status and rank comparison)")
    else:
        with open(vpath, newline="") as f:
            v = list(csv.DictReader(f))
        rep.check(f"{vpath}: {len(v)} runs, rank comparison with serial PASS for every OpenMP run",
                  [f"run {r['run']} {r['dataset']} {r['version']}: {r['result']}" for r in v
                   if r["result"] not in ("PASS", "REF")] +
                  ([] if len(v) == len(rows) else [f"{len(v)} rows, raw has {len(rows)}"]) +
                  [f"run {r['run']} {r['dataset']} {r['version']}: no rank difference recorded"
                   for r in v if r["result"] == "PASS" and not r["max_abs_diff_vs_serial"]])


# ---- thread_times.csv ------------------------------------------------------------------
def check_thread_times(rep, results):
    path = os.path.join(results, "thread_times.csv")
    rep.section(f"{path}: load-imbalance profile")
    runs, legacy, problems = tt.load(path)
    rows, bad = tt.aggregate(runs)
    rep.check("every row parses; no negative or non-finite times", problems)
    rep.check("every run has one record per thread and one loop time", bad)
    want = {(g, v) for g in PROF_GRAPHS for v in MAIN}
    have = {(r["dataset"], r["version"]) for r in rows}
    rep.check("the 6 configurations (2 graphs x static / dynamic,64 / edge-balanced) are present",
              [f"missing {c}" for c in sorted(want - have)] +
              [f"unexpected {c}" for c in sorted(have - want)])
    records = sum(len(r) for by_run in runs.values() for r in by_run.values())
    if legacy:
        rep.warning(f"LEGACY single-run file ({records} thread records, no `run` column): not a "
                    "repeated measurement. Pending: RUNS=5 ITERS=200 THREADS=16 make imbalance "
                    "on the benchmark machine")
        return
    rep.info("repeated-measurement file (has a `run` column)")
    rep.check("5 runs per configuration at 16 threads and 200 iterations, 480 thread records",
              [f"{r['dataset']} {r['version']}: {r['runs']} runs, P={r['threads']}, "
               f"iters={r['iters']}" for r in rows
               if (r["runs"], r["threads"], r["iters"]) != (5, 16, 200)] +
              ([] if records == 480 else [f"{records} thread records"]))
    spath = os.path.join(results, "thread_times_summary.csv")
    if not os.path.exists(spath):
        rep.failure(f"{spath} is missing")
        return
    with open(spath, newline="") as f:
        stored = {(r["dataset"], r["version"]): r for r in csv.DictReader(f)}
    bad = []
    for r in rows:
        s = stored.get((r["dataset"], r["version"]))
        if s is None:
            bad.append(f"{r['dataset']} {r['version']}: not in summary")
            continue
        for col, tol in (("median_loop_s", 5.1e-7), ("median_imbalance_ratio", 5.1e-7),
                         ("median_busy_share_pct", 5.1e-5)):
            if abs(float(s[col]) - r[col]) > tol:
                bad.append(f"{r['dataset']} {r['version']}: {col} summary {s[col]}, "
                           f"recomputed {r[col]:.7f}")
    rep.check(f"{spath} matches the per-run metrics recomputed from the raw records", bad)


# ---- variability.csv -------------------------------------------------------------------
def check_variability(rep, path, times):
    rep.section(f"{path}: run-to-run variability")
    if not os.path.exists(path):
        rep.warning("missing: run `make variability`")
        return
    with open(path, newline="") as f:
        rows = {(r["dataset"], r["version"], int(r["threads"])): r for r in csv.DictReader(f)}
    bad = [f"missing {k}" for k in sorted(set(times) - set(rows))]
    for k in set(times) & set(rows):
        t, r = times[k], rows[k]
        m, s = mean(t), stdev(t)
        if not (close(float(r["mean_s"]), m, 1e-6) and close(float(r["median_s"]), median(t), 1e-6)
                and abs(float(r["stddev_s"]) - s) <= 1e-8
                and close(float(r["cv_pct"]), 100 * s / m, 1e-4)):
            bad.append(f"{k}: mean / median / sample std (n-1) / CV differ from the raw runs")
    rep.check(f"{len(rows)} configurations; mean, median, sample standard deviation (n-1) and CV "
              "match raw_timings.csv", bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--strict", action="store_true", help="treat warnings as failures")
    a = ap.parse_args()
    rep = Report()
    p = lambda name: os.path.join(a.results, name)  # noqa: E731

    missing = [n for n in ("raw_timings.csv", "summary.csv", "correctness.csv", "convergence.csv",
                           "thread_times.csv") if not os.path.exists(p(n))]
    if missing:
        rep.section("required files")
        rep.failure("missing result files", [p(n) for n in missing])
    times = None
    if os.path.exists(p("raw_timings.csv")):
        times = check_raw(rep, p("raw_timings.csv"))
        if os.path.exists(p("summary.csv")):
            check_summary(rep, p("summary.csv"), times)
    if os.path.exists(p("correctness.csv")):
        check_correctness(rep, p("correctness.csv"))
    if os.path.exists(p("convergence.csv")):
        check_convergence(rep, a.results)
    if os.path.exists(p("thread_times.csv")):
        check_thread_times(rep, a.results)
    if times is not None:
        check_variability(rep, p("variability.csv"), times)

    print(f"\n== Result: {rep.fail} failed check(s), {rep.warn} warning(s)")
    if rep.fail or (a.strict and rep.warn):
        print("VERIFICATION FAILED")
        sys.exit(1)
    print("VERIFICATION PASSED" + (" (with warnings: see WARN lines above)" if rep.warn else ""))


if __name__ == "__main__":
    main()
