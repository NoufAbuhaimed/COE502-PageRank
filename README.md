# COE 502 — OpenMP Parallel PageRank

Serial and OpenMP PageRank in C++ (d = 0.85, ranks start at 1/N, double-buffered ranks, dangling-node rank spread evenly over all nodes).

## Prerequisites

You need a C++17 compiler with OpenMP support (`-fopenmp`; the report used GCC 14.2.0), `make`, `bash` and [uv](https://docs.astral.sh/uv/). Every Python script runs with `uv run scripts/<name>.py`; uv reads the dependencies listed at the top of each script and installs them by itself (Python ≥ 3.9; `matplotlib` for the three plotting/table scripts, nothing but the standard library for the others), so no pip or system Python packages are needed.

**Automatic setup.** This script detects the platform, installs the packages and checks that the compiler can build OpenMP code:

```bash
./scripts/setup.sh
```

**Manual install**, by platform:

| Platform | Command |
| --- | --- |
| Ubuntu / Debian | `sudo apt-get install -y build-essential make curl && curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Fedora / RHEL | `sudo dnf install -y gcc-c++ make curl && curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Arch | `sudo pacman -S --needed gcc make uv` |
| macOS | `xcode-select --install && brew install libomp uv` |
| Windows (WSL2, recommended) | `wsl --install -d Ubuntu` in PowerShell, then use the Ubuntu command inside WSL |
| Windows (MSYS2 UCRT64 shell) | `pacman -S --needed make mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-uv` |

Notes:
- macOS uses Apple clang, which needs Homebrew's `libomp` and the special build command shown under **Build**.
- Native Windows with MSVC is not supported because the Makefile and scripts need `bash`. Use WSL2 or MSYS2.

## Reproducing the report: all commands

Run everything from the repo root. Each step is explained in its own section below.

| Step | Command | Writes |
| --- | --- | --- |
| Build | `make clean && make` | `./serial`, `./parallel`, `./parallel_opt` |
| Correctness | `make check` | `results/correctness.csv` |
| Main timing experiment | `RUNS=5 ITERS=1000 make bench` | `results/raw_timings.csv`, `results/system_info.txt` |
| Summary + scaling plots | `make plots` | `results/summary.csv`, `plots/scaling_*.png`, `plots/speedup_overview.png`, `plots/chunk_sweep.png` |
| Convergence experiment | `RUNS=5 MAX_ITERS=100 TOL=1e-10 THREADS=16 make convergence` | `results/convergence.csv`, `convergence_summary.csv`, `convergence_validation.csv`, `convergence_env.txt` |
| Thread imbalance profile | `RUNS=5 ITERS=200 THREADS=16 make imbalance` | `results/thread_times.csv`, `thread_times_summary.csv`, `thread_times_env.txt`, `plots/thread_imbalance.png` |
| Statistical analysis | `make variability` | `results/variability.csv`, `report/variability.md` |
| Results verification | `make verify-results` | nothing (prints a report; non-zero exit on failure) |
| Report tables | `uv run scripts/report_tables.py all` | Markdown tables on stdout |

**Status of the committed results.** `raw_timings.csv`, `summary.csv`, `correctness.csv`, `variability.csv` are final. `convergence.csv` and `thread_times.csv` are still the earlier **single-run** files; the 5-run versions have to be measured on the benchmark machine. One command does everything that is pending there, without rerunning the main timing experiment:

```bash
make pending-experiments   # check + convergence + imbalance + verify-results --strict,
                           # and prints the two new report tables to report/pending_tables.md
```

## Build

```bash
make clean
make            # builds ./serial, ./parallel, ./parallel_opt (g++ -O3 -mcpu=native -std=c++17 -fopenmp)
```

The Makefile uses `-mcpu=native` on Arm and `-march=native` elsewhere. `CXX`, `CXXFLAGS`, `CPUFLAG` and `OMPFLAGS` can be overridden on the command line.

On macOS (Apple clang + Homebrew libomp), for local testing only:

```bash
make OMPFLAGS="-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp" CPUFLAG=
```

## Run

```bash
./serial   <graph> <max_iters> <tol> [ranks_out]
./parallel <graph> <max_iters> <tol> [ranks_out]
```

- `tol > 0`: stop when the max absolute rank change < `tol` or after `max_iters` (**convergence runs**).
- `tol <= 0`: run exactly `max_iters` iterations (**fixed-iteration timing runs**).
- `ranks_out`: optional file of final ranks (`node rank`).

OpenMP settings come from the environment:

```bash
export OMP_PROC_BIND=close OMP_PLACES=cores
OMP_NUM_THREADS=16 OMP_SCHEDULE="dynamic,64" ./parallel /workspace/coe502/datasets/pr_s500k_5m.txt 500 0
```

Each run prints one CSV line:

```
impl,dataset,threads,schedule,iters,max_change,rank_sum,time_s
```

### Timing methodology

- `time_s` is measured with `omp_get_wtime()` around the iteration loop only. File reading, CSR construction, rank initialisation and (for `parallel_opt`) the edge-balanced partition are not timed.
- **Serial baseline.** `./serial` is a separate program with no OpenMP pragmas (it links OpenMP only for `omp_get_wtime()`). T_serial in every speedup is the median of its runs, not the OpenMP program at one thread; the 1-thread OpenMP runs are reported separately.
- **Thread affinity.** Every experiment script exports `OMP_PROC_BIND=close OMP_PLACES=cores` (unless already set), so each thread stays on its own physical core. The benchmark machine has 16 cores with one hardware thread each.
- **Fixed-iteration vs convergence.** The speedup experiment (`make bench`) passes `tol = 0`, so every run does exactly `ITERS` iterations and all versions do the same work. The convergence experiment (`make convergence`) uses the stopping rule; its run times are a few milliseconds to ~0.15 s, so they are reported for completeness and are not used for speedup.
- **Repetitions.** Timing, convergence and profiling runs are repeated `RUNS` times (default 5) and reported as medians. Loops go round by round (run → graph → configuration), so slow drift on the machine affects all configurations alike.

## Correctness verification

```bash
make check      # serial vs OpenMP on tiny_dangling + both 10k graphs,
                # 1/2/4/8/16 threads, static, dynamic,64 and edge-balanced -> results/correctness.csv
uv run scripts/validate.py ranks_a.txt ranks_b.txt [tol]   # compare two rank files
```

All runs use `tol = 1e-10`, at most 100 iterations. A comparison passes when the largest absolute rank difference from the serial ranks is ≤ 1e-12 (`validate.py` default). 3 graphs × 3 versions × 5 thread counts = 45 comparisons.

## Main performance experiments

```bash
RUNS=5 ITERS=1000 make bench   # = ./scripts/benchmark.sh -> results/raw_timings.csv, results/system_info.txt
make plots                     # = uv run scripts/plot_results.py -> results/summary.csv, plots/*.png
```

`benchmark.sh` runs every configuration RUNS times with a fixed ITERS (tol = 0):

- **Main:** serial, plus `static`, `dynamic,64` and `edge-balanced` at 1, 2, 4, 8 and 16 threads, on all six graphs.
- **Chunk sweep:** `dynamic` with chunk 16, 64, 256, 1024 and 4096 at 8 and 16 threads, on `pr_s100k_1m` and `pr_s500k_5m`.

That is 112 configurations × 5 runs = 560 timing records.

It is resumable. A run that is already in the CSV is skipped, so after a Spot VM stop you just run it again, and **with the committed `results/raw_timings.csv` in place the command above measures nothing and changes nothing**. If a stop cut the last line short, that line is dropped and the run is redone. The script refuses to mix iteration counts in one CSV.

Settings come from the environment: `RUNS`, `ITERS`, `THREADS`, `GRAPHS`, `SWEEP_GRAPHS`, `SWEEP_CHUNKS`, `SWEEP_THREADS`, `DATA` (graph folder, see Datasets), `OUT`.

`plot_results.py` takes the median of each configuration. It computes speedup S_P = T_serial / T_P, efficiency E_P = S_P / P and the Karp–Flatt serial fraction e_P = (1/S_P − 1/P) / (1 − 1/P) (blank for P = 1), and writes:

- `plots/scaling_<graph>.png`
- `plots/speedup_overview.png`
- `plots/chunk_sweep.png`

## Convergence experiments

```bash
RUNS=5 MAX_ITERS=100 TOL=1e-10 THREADS=16 make convergence   # = ./scripts/convergence.sh
```

Runs to the stopping rule on `pr_u100k_1m`, `pr_s100k_1m`, `pr_u500k_5m` and `pr_s500k_5m` with three configurations: serial (1 thread), OpenMP `dynamic,64` (16 threads) and optimized edge-balanced (16 threads). 4 × 3 × 5 = 60 measurements, damping d = 0.85 (fixed in `src/graph.hpp`).

Every run is validated: the values are finite, a stopping condition holds (max change < TOL, or the iteration limit was reached, recorded as `converged` / `max_iters_reached`), |rank sum − 1| ≤ 1e-9, and the final ranks of each OpenMP run match the serial ranks of the same round (`validate.py`, `RANK_TOL=1e-12`). The rank sum alone is not treated as proof of correctness. Differences in iteration counts between runs or versions are printed.

The result files are replaced only after all 60 runs passed. Otherwise the existing files stay as they are and the new data is left in `results/convergence.failed.csv`.

Other settings: `GRAPHS`, `RANK_TOL`, `DATA`, `OUT`.

## Thread imbalance profiling

```bash
RUNS=5 ITERS=200 THREADS=16 make imbalance   # builds *_prof binaries, runs ./scripts/imbalance.sh
```

Measures each thread's busy time in the rank-update loop for `static`, `dynamic,64` and edge-balanced on `pr_u500k_5m` and `pr_s500k_5m`: 6 configurations × 5 runs = 30 executions = 480 thread records.

For each run separately: B_mean = mean of the per-thread busy times, imbalance ratio = max(B_i) / B_mean, mean busy share = 100 · B_mean / T_loop. The summary and the plot give the **median of these per-run values**; thread records from different runs are never pooled into one execution. In `plots/thread_imbalance.png` each bar is the per-thread median busy time over the runs and the whisker is its min–max.

As for convergence, the files are replaced only after all runs are complete (16 records per run, 5 runs per configuration); otherwise the new data goes to `results/thread_times.failed.csv`.

The `*_prof` binaries add timing calls, so use them only for the imbalance profile, not for the speedup tables. Other settings: `GRAPHS`, `DATA`, `THREAD_TIMES_CSV`, `PLOT`.

## Statistical analysis

```bash
make variability   # = uv run scripts/analyze_variability.py -> results/variability.csv, report/variability.md
```

Uses the existing `results/raw_timings.csv` only (no new runs). For each of the 112 configurations: mean, median, sample standard deviation (n − 1), coefficient of variation CV = 100 · s / mean, min, max, Q1, Q3 and IQR. `report/variability.md` summarises the CV distribution, the five most variable configurations and the variability per scheduling policy. No outlier is removed, and the speedups stay median-based. Five runs are a small sample, so these numbers describe the observed spread only.

## Results verification

```bash
make verify-results              # = uv run scripts/verify_results.py
uv run scripts/verify_results.py --strict   # also fail on warnings (single-run files)
```

Read-only consistency check, with a non-zero exit code on any failure:

- `raw_timings.csv`: 112 configurations, runs 1–5 each exactly once, 1000 iterations, no duplicate or missing configuration, no negative or non-finite value.
- `summary.csv`: medians, speedup, efficiency and Karp–Flatt recomputed from the raw runs at full precision and compared with the stored 6-significant-digit values (relative tolerance 1e-5). Negative Karp–Flatt values and efficiency > 1 are accepted when the measurements give them. The speedups quoted in the report are checked too.
- `correctness.csv`: 45 OpenMP comparisons, all PASS.
- `convergence.csv`, `thread_times.csv`: validated, and classified as **repeated** (has a `run` column; then run counts and the summary files are checked) or **legacy single-run** (reported as a warning).
- `variability.csv`: recomputed from the raw runs.

It never modifies a result file.

## Extra experiments

**Optimized version (`parallel_opt`).** This uses an edge-balanced static split: each thread gets a contiguous node range with about the same number of in-edges. It keeps one persistent parallel region for the whole timed computation, and it fuses the contribution pass into the rank update. Synchronization is still needed at every iteration boundary: one explicit barrier, then an OpenMP `single` region that ends in an implicit barrier, so two barriers per iteration. Inside the `single`, one thread combines the thread-local maximum changes and dangling contributions in O(P), swaps the rank and contribution buffers and tests convergence in O(1). What the persistent region removes is the repeated creation and termination of parallel regions, not the synchronization. It produces the same CSV line (impl `openmp_opt`, schedule `edge-balanced`) and is covered by `make check`.

```bash
OMP_NUM_THREADS=16 ./parallel_opt /workspace/coe502/datasets/pr_s500k_5m.txt 500 0
```

## Regenerating plots and report tables

```bash
make plots                                                   # scaling_<graph>.png, speedup_overview.png, chunk_sweep.png (+ summary.csv)
uv run scripts/plot_thread_times.py results/thread_times.csv plots/thread_imbalance.png
uv run scripts/report_tables.py all                          # every table of the report, as Markdown
uv run scripts/report_tables.py convergence imbalance        # only some sections
```

`report_tables.py` sections: `system`, `datasets`, `correctness`, `convergence`, `speedup`, `knee`, `karpflatt`, `sweep`, `imbalance`, `bandwidth`. `datasets` and `bandwidth` read the graph files in `DATA`. The `bandwidth` table is an *estimate* (bytes touched per iteration from a model, divided by the measured time); it is not a measured DRAM bandwidth.

## Result files

| File | Written by | One row per | Columns |
| --- | --- | --- | --- |
| `results/raw_timings.csv` | `make bench` | run | `version,run,impl,dataset,threads,schedule,iters,max_change,rank_sum,time_s` |
| `results/summary.csv` | `make plots` | configuration | `dataset,version,threads,runs,median_s,min_s,max_s,speedup,efficiency,karp_flatt` |
| `results/correctness.csv` | `make check` | comparison | `dataset,threads,schedule,iters,max_change,rank_sum,max_abs_diff_vs_serial,result` |
| `results/convergence.csv` | `make convergence` | run | `run,impl,dataset,threads,schedule,iters,max_change,rank_sum,time_s` |
| `results/convergence_summary.csv` | `make convergence` | configuration | `dataset,version,threads,runs,min_iters,max_iters,median_time_s,min_time_s,max_time_s,max_final_change,max_rank_sum_error` |
| `results/convergence_validation.csv` | `make convergence` | run | `run,dataset,version,threads,iters,status,max_change,rank_sum_error,max_abs_diff_vs_serial,result` |
| `results/thread_times.csv` | `make imbalance` | thread per run | `run,impl,dataset,threads,schedule,iters,thread,busy_s,idle_s,loop_s` |
| `results/thread_times_summary.csv` | `make imbalance` | configuration | `dataset,version,threads,iters,runs,median_loop_s,median_imbalance_ratio,median_busy_share_pct` |
| `results/variability.csv` | `make variability` | configuration | `dataset,version,threads,schedule,iters,runs,mean_s,median_s,stddev_s,cv_pct,min_s,max_s,q1_s,q3_s,iqr_s` |
| `results/system_info.txt`, `results/*_env.txt` | experiment scripts | – | machine, OS, compiler, OpenMP binding, settings |

`version` is `serial`, `static`, `dynamic-<chunk>` or `edge-balanced`. The committed single-run `convergence.csv` (no header, no `run` column) and `thread_times.csv` (no `run` column) are still read by every script and labelled as single-run data.

## Not overwriting the original results

- `make bench` only appends runs that are missing. To measure again without touching the committed file: `OUT=results/rerun/raw_timings.csv RUNS=5 ITERS=1000 make bench`, then `uv run scripts/plot_results.py results/rerun/raw_timings.csv plots_rerun` (the summary is written next to the raw file).
- `make convergence` and `make imbalance` write to a temporary folder and replace the result files only after validation. Before replacing, the old file is kept: a single-run file goes to `results/legacy/<name>_single_run.csv`, a repeated one to `results/<name>.bak-<UTC time>.csv`.
- To try any experiment without touching `results/` at all: `OUT=/tmp/try/convergence.csv make convergence`, `THREAD_TIMES_CSV=/tmp/try/thread_times.csv PLOT=/tmp/try/imbalance.png make imbalance`, `OUT=/tmp/try/correctness.csv make check`.
- `make plots` and `make variability` rewrite `summary.csv` / `variability.csv` from `raw_timings.csv`; they are deterministic and never change the raw file. `make verify-results` writes nothing.

## Hardware and reproducibility limits

The reported numbers come from one machine (see `results/system_info.txt`): Google Cloud `c4a-highcpu-16`, Google Axion (Arm Neoverse-V2), 16 physical cores with 1 thread per core, 31 GiB memory, Debian GNU/Linux 13, GCC 14.2.0, `-O3 -mcpu=native -std=c++17 -fopenmp`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`.

- Iteration counts, final max change, rank sums and the correctness results are reproducible on any machine. Times, speedups and the imbalance profile are not: they depend on the core count, cache sizes, memory bandwidth, compiler and other load on the host.
- New numbers for the report must be measured on the same machine type with the same settings. Timings from a laptop (or with more threads than cores) are only good for testing the scripts; each script warns when fewer CPUs are online than threads requested and records the machine in `results/*_env.txt`.
- A cloud VM shares its host, so run-to-run variation exists even on the same machine type; `report/variability.md` quantifies it for the main experiment.

## Datasets

The provided graphs (`pr_[u|s][N]_[M].txt`, about 160 MB) are not in Git. All scripts read them from one place, set in `scripts/data_dir.sh`:

| Machine | Graph folder |
| --- | --- |
| Course server | `/workspace/coe502/datasets` (used whenever it exists) |
| Our own machines | `../datasets`, next to the repo (unpack `dataset.zip` there) |

**Instructor-provided or other datasets.** Put the files in any folder and pass it with `DATA=<folder>`, which overrides both defaults, e.g. `DATA=~/graphs make check`. The scripts expect the six file names below; other graphs in the same edge-list format (`#` comment lines, then `N M`, then `M` lines `src dst`) can be run directly (`./serial <file> 100 1e-10`) or selected with `GRAPHS="name1 name2"` (file names without `.txt`). The hand-made `tiny_dangling.txt` stays in the repo's `datasets/`.

| File | Nodes | Edges | Kind |
| --- | --- | --- | --- |
| tiny_dangling.txt (in repo) | 5 | 6 | hand-made, node 4 dangling |
| pr_u10k_100k.txt / pr_s10k_100k.txt | 10,000 | 100,000 | uniform / skewed |
| pr_u100k_1m.txt / pr_s100k_1m.txt | 100,000 | 1,000,000 | uniform / skewed |
| pr_u500k_5m.txt / pr_s500k_5m.txt | 500,000 | 5,000,000 | uniform / skewed |

## Layout

```
src/        graph.hpp/.cpp (loader + incoming CSR), serial.cpp, parallel.cpp,
            parallel_opt.cpp (optimized extra), thread_times.hpp (profiling)
scripts/    setup.sh (prerequisites), data_dir.sh, results_lib.sh (shared helpers),
            correctness.sh, validate.py,
            benchmark.sh, plot_results.py,
            convergence.sh, summarize_convergence.py,
            imbalance.sh, summarize_thread_times.py, plot_thread_times.py,
            analyze_variability.py, verify_results.py, report_tables.py
datasets/   tiny_dangling.txt (provided graphs: /workspace/coe502/datasets or ../datasets)
results/    see "Result files"
plots/      thread_imbalance.png, scaling_<graph>.png, speedup_overview.png, chunk_sweep.png
report/     q1_tables.md, variability.md (generated), final_report_corrections.md
```
