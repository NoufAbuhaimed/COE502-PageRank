# Final report: corrections to paste into the Google Doc

Each block below replaces or extends the named section of the report. Text inside a
"Replacement text" block is ready to paste.

**Status of the numbers in this file**

| Section | Source | Status |
| --- | --- | --- |
| 3, 8, 9.3, 9.4 | Source code and existing results | Final |
| 6, 6.1 | `results/raw_timings.csv` (560 runs), `results/variability.csv` | Final, computed by `make variability` |
| 5.2 | `results/convergence.csv` | **Pending experimental execution** (5-run data not yet measured) |
| 9.1 | `results/thread_times.csv` | **Pending experimental execution** (5-run data not yet measured) |
| Appendix A | Repository | Final |

The two pending sections need one command on the benchmark machine (`c4a-highcpu-16`):

```bash
make pending-experiments
```

It reruns the correctness check, runs the convergence and profiling experiments five times
each, verifies all result files (`verify_results.py --strict`) and writes the two finished
tables to `report/pending_tables.md`. No number for these two sections is given here, and
none may be taken from a different machine.

---

## Section 3: Parallel design (synchronization of the optimized version)

**What was wrong.** The text described one synchronization point per iteration and did not
mention the serial combination of the thread-local results.

**Replacement text**

> The optimized implementation maintains a persistent parallel region throughout the timed
> computation. Each iteration contains one explicit barrier followed by an OpenMP single
> region with an implicit barrier. The single region combines thread-local maximum changes
> and dangling contributions in O(P) time, swaps rank and contribution buffers, and
> evaluates convergence. This eliminates repeated parallel-region creation and termination
> while retaining the synchronization required for correctness.

**Supporting detail (add after the paragraph, or as a table)**

| Property of `parallel_opt` | Value |
| --- | --- |
| Parallel regions in the timed computation | 1, persistent (a separate region initialises the ranks before timing starts) |
| Explicit barriers per iteration | 1 (`#pragma omp barrier`) |
| Implicit barriers per iteration | 1 (end of `#pragma omp single`) |
| Synchronization barriers per iteration, total | 2 |
| Serial reduction over thread-local results | O(P): maximum of P partial maximum changes, sum of P partial dangling contributions |
| Buffer swap and convergence test | O(1) |

> Both barriers are required. The explicit barrier guarantees that every thread has
> finished its node range and published its partial results before one thread combines
> them. The implicit barrier at the end of the single region guarantees that every thread
> observes the swapped buffers, the new dangling contribution and the termination flag
> before it starts the next iteration. The baseline OpenMP version also synchronizes twice
> per iteration, at the end of each of its two work-sharing loops; the optimized version
> therefore does not reduce the number of synchronization points. It removes the two
> parallel-region entries and exits per iteration and the separate contribution pass.

---

## Section 5.2: Convergence results — PENDING EXPERIMENTAL EXECUTION

**What was wrong.** The convergence table contained one measurement per configuration
(12 rows). The requirement is at least three runs and median times.

**New experiment (implemented, not yet measured on the benchmark machine)**

```bash
RUNS=5 MAX_ITERS=100 TOL=1e-10 THREADS=16 make convergence
```

4 graphs × 3 configurations × 5 runs = 60 measurements; d = 0.85, tolerance 1e-10 and the
100-iteration limit are identical for all runs.

**Replacement text (paste now; it contains no measurements)**

> Convergence was evaluated on the four medium and large graphs with three configurations:
> the serial program, the OpenMP version with schedule(dynamic,64) on 16 threads, and the
> optimized edge-balanced version on 16 threads. Every configuration was executed five
> times with a damping factor of 0.85, a tolerance of 1e-10 on the maximum absolute rank
> change, and a limit of 100 iterations. Table X reports the iteration count and the
> median, minimum and maximum execution time over the five runs. Each run was validated
> individually: the stopping criterion was satisfied or the iteration limit was reached,
> the final maximum change and rank sum were finite, the rank sum deviated from 1 by at most
> 1e-9, and the final ranks of each OpenMP run agreed with the serial ranks of the same
> round within 1e-12. The rank sum is reported as a sanity check only; agreement with the
> serial ranks is the correctness criterion. Because these runs last between about one
> millisecond and a few hundred milliseconds, their times are reported for completeness and
> are not used for the speedup analysis, which relies on the fixed 1,000-iteration
> experiment.

**Replacement table.** Paste the "Convergence" table from `report/pending_tables.md` after
running the command above (or `uv run scripts/report_tables.py convergence`). Its columns:

| Graph | Version | Threads | Runs | Iterations | Median time (s) | Min time (s) | Max time (s) | Largest final max change | Largest \|rank sum − 1\| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| _pending experimental execution_ | | | | | | | | | |

The script also prints one sentence on whether iteration counts differ between runs or
between implementations, and one validation sentence (runs that met the tolerance, rank
comparisons passed). Paste both under the table.

**Until the experiment has run:** the existing 12-row table may stay only if its caption
says "single run per configuration".

---

## Section 6: Experimental methodology (repetition counts)

**Replacement text**

> Every reported time is the median of repeated runs. Table Y lists the number of
> repetitions of each experiment. Timing loops are ordered by repetition first, so that
> one round measures every configuration once before the next round starts; slow drift of
> the machine therefore affects all configurations alike. Only the iteration loop is
> timed, with omp_get_wtime(); file reading, construction of the CSR structure, rank
> initialisation and the edge-balanced partition are excluded. The serial baseline is a
> separate program without OpenMP directives, and all speedups are relative to the median
> of its five runs.

| Experiment | Configurations | Runs per configuration | Iterations | Reported statistic | Data file |
| --- | --- | --- | --- | --- | --- |
| Main timing (speedup, efficiency, Karp–Flatt) | 96 | 5 | 1,000 fixed | median (min and max kept) | `results/raw_timings.csv` |
| Dynamic chunk-size sweep | 20, of which 4 are shared with the main experiment | 5 | 1,000 fixed | median | `results/raw_timings.csv` |
| Main timing and sweep together | 112 | 5 (560 records) | 1,000 fixed | median | `results/raw_timings.csv` |
| Correctness (serial vs OpenMP ranks) | 45 comparisons + 3 serial references | 1 (pass/fail comparison, not a timing) | until tolerance 1e-10 | PASS/FAIL, largest rank difference | `results/correctness.csv` |
| Convergence | 12 | 5 (60 records) — **pending; the file currently holds 1 run each** | until tolerance 1e-10, at most 100 | median time, iteration range | `results/convergence.csv` |
| Thread-level load-imbalance profile | 6 | 5 (30 executions, 480 thread records) — **pending; the file currently holds 1 run each** | 200 fixed | median of per-run metrics | `results/thread_times.csv` |

---

## Section 6.1 (new): Statistical reliability of the timing measurements

All values below are computed by `scripts/analyze_variability.py` from the 560 existing
timing records; the full output is `report/variability.md` and the per-configuration
values are in `results/variability.csv`.

**Replacement text**

> To assess the stability of the measurements, the run-to-run variability of the main
> timing experiment was analysed. The 560 timing records were grouped into 112
> configurations (graph, version, thread count, schedule and iteration count), each with
> five runs. For every configuration the arithmetic mean, the sample standard deviation
> (with n − 1 in the denominator), the coefficient of variation (CV, the standard
> deviation as a percentage of the mean), the median, the minimum, the maximum, the
> quartiles and the interquartile range were computed. No measurement was removed as an
> outlier, and all speedup, efficiency and Karp–Flatt values in this report remain based
> on medians.
>
> The median CV over the 112 configurations is 1.12%, the 95th percentile is 5.41% and the
> maximum is 10.60%. Using 5% and 10% as descriptive thresholds chosen for this analysis,
> 104 configurations (92.9%) have a CV below 5% and 111 (99.1%) have a CV below 10%. The
> serial baselines, on which every speedup depends, have CVs between 0.31% and 1.89%.
>
> Variability is not uniform. The two most variable configurations both use
> schedule(dynamic,16), the smallest chunk size of the sweep, on skewed graphs:
> pr_s100k_1m with 8 threads (CV 10.60%) and pr_s500k_5m with 16 threads (CV 9.69%). The
> next two are short runs of the edge-balanced version on the 10,000-node graphs with 4
> threads (7.42% and 5.99%), whose median times are 23 ms and 40 ms. The large graphs are
> the most stable: the median CV is 0.43% on pr_u500k_5m and 0.35% on pr_s500k_5m.
>
> Among the three versions measured at all thread counts, the median CV is similar:
> 1.15% for static, 1.09% for dynamic,64 and 1.08% for edge-balanced, with maxima of 5.46%,
> 5.08% and 7.42%. In the chunk-size sweep, dynamic,16 stands out with a median CV of
> 7.53% over its four configurations, compared with 1.19% for dynamic,256 and 0.69% for
> dynamic,4096; this comparison rests on four configurations per chunk size.
>
> Five runs per configuration are a small sample. The standard deviation of an individual
> configuration is itself uncertain, so these figures describe the spread that was
> observed and do not support confidence intervals or significance tests. They indicate
> that most reported medians vary by a few percent between runs, and that differences of
> that size between two configurations should not be interpreted, in particular for
> dynamic,16 and for the runs on the smallest graphs. The measurements were taken on a
> cloud virtual machine, where activity of other tenants is a possible source of the
> remaining variation that this experiment cannot separate.

**Table 6.1-a: Coefficient of variation over all configurations**

| Statistic | Value |
| --- | --- |
| Configurations analyzed | 112 |
| Runs per configuration | 5 |
| Median CV | 1.12% |
| Mean CV | 1.77% |
| 95th percentile CV | 5.41% |
| Maximum CV | 10.60% |
| Configurations with CV < 5% | 104 of 112 (92.9%) |
| Configurations with CV < 10% | 111 of 112 (99.1%) |

**Table 6.1-b: Five configurations with the highest variability**

| Graph | Version | Threads | Median (s) | Mean (s) | Std dev (s) | CV | Min (s) | Max (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pr_s100k_1m | dynamic,16 | 8 | 0.447317 | 0.430647 | 0.045651 | 10.60% | 0.354329 | 0.468785 |
| pr_s500k_5m | dynamic,16 | 16 | 1.993525 | 2.062206 | 0.199830 | 9.69% | 1.876128 | 2.370508 |
| pr_u10k_100k | edge-balanced | 4 | 0.022887 | 0.022836 | 0.001695 | 7.42% | 0.021035 | 0.024849 |
| pr_s10k_100k | edge-balanced | 4 | 0.039574 | 0.039458 | 0.002364 | 5.99% | 0.037117 | 0.042707 |
| pr_s100k_1m | dynamic,1024 | 16 | 0.450021 | 0.463600 | 0.026538 | 5.72% | 0.445022 | 0.508435 |

**Table 6.1-c: Variability by scheduling policy**

| Version | Configurations | Median CV | Mean CV | 95th percentile CV | Maximum CV | CV < 5% | CV < 10% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| serial | 6 | 1.19% | 1.12% | 1.77% | 1.89% | 6 (100.0%) | 6 (100.0%) |
| static | 30 | 1.15% | 1.63% | 3.77% | 5.46% | 29 (96.7%) | 30 (100.0%) |
| dynamic,64 | 30 | 1.09% | 1.41% | 3.85% | 5.08% | 29 (96.7%) | 30 (100.0%) |
| edge-balanced | 30 | 1.08% | 1.72% | 5.09% | 7.42% | 28 (93.3%) | 30 (100.0%) |
| dynamic,16 (sweep only) | 4 | 7.53% | 7.55% | 10.46% | 10.60% | 1 (25.0%) | 3 (75.0%) |
| dynamic,256 (sweep only) | 4 | 1.19% | 1.16% | 1.82% | 1.87% | 4 (100.0%) | 4 (100.0%) |
| dynamic,1024 (sweep only) | 4 | 2.34% | 2.64% | 5.47% | 5.72% | 3 (75.0%) | 4 (100.0%) |
| dynamic,4096 (sweep only) | 4 | 0.69% | 0.84% | 1.35% | 1.44% | 4 (100.0%) | 4 (100.0%) |

_The sweep-only rows cover 8 and 16 threads on the two skewed sweep graphs, so they are
not directly comparable with the 30-configuration rows._

---

## Section 8: Amdahl / Karp–Flatt discussion (algorithmic serial work)

**What was wrong.** The discussion of serial work did not mention the O(P) combination of
thread-local results in the optimized version.

**Replacement text**

> The work that is serial by construction is small in both parallel versions, but it is
> not zero. In the baseline OpenMP version, the master thread computes the common term of
> the update, swaps the two rank buffers and tests convergence between the parallel
> regions, which is O(1) per iteration; the dangling sum and the maximum change are
> combined by the OpenMP reduction clauses, one contribution per thread. In the optimized
> version the combination is explicit: inside the single region one thread takes the
> maximum of the P thread-local maximum changes and the sum of the P thread-local dangling
> contributions, which is O(P) per iteration, and then swaps the rank and contribution
> buffers and evaluates convergence in O(1). While this thread works, the other P − 1
> threads wait at the implicit barrier of the single region.
>
> This O(P) reduction is strictly serial work and grows with the number of threads,
> whereas the parallel work per thread, O((N + M)/P), shrinks. For the graphs and thread
> counts studied here (P ≤ 16, N + M between 1.1 × 10^5 and 5.5 × 10^6) it amounts to 2P
> memory reads per iteration and is negligible beside the parallel work, so it cannot by
> itself account for the measured loss of efficiency. It is nevertheless part of the
> per-iteration cost that does not scale, together with the two barriers.
>
> The Karp–Flatt metric should therefore be read as an effective serial fraction: it
> collects everything that prevents ideal scaling, that is, the algorithmic serial work
> described above, barrier and scheduling overhead, load imbalance and contention for
> shared caches and memory. It is not a measurement of the algorithmic serial fraction
> alone. This is visible in the data. On pr_s500k_5m at 16 threads the effective serial
> fraction is 0.622 for static, 0.212 for dynamic,64 and 0.019 for edge-balanced, although
> the three versions execute the same algorithm; the difference is load imbalance and
> scheduling cost, not serial code. For the edge-balanced version on pr_u10k_100k and
> pr_u100k_1m the metric is slightly negative at 2 and 4 threads (between −0.070 and
> −0.006), because the measured efficiency exceeds 1 there; a negative value has no
> interpretation as a serial fraction and is reported as measured.

---

## Section 9.1: Load-imbalance profile — PENDING EXPERIMENTAL EXECUTION

**What was wrong.** The profile was a single execution per configuration (96 thread
records).

**New experiment (implemented, not yet measured on the benchmark machine)**

```bash
RUNS=5 ITERS=200 THREADS=16 make imbalance
```

6 configurations × 5 runs = 30 executions, 480 thread records.

**Replacement text for the method paragraph (paste now; it contains no measurements)**

> The per-thread profile was repeated five times for each of the six configurations
> (static, dynamic,64 and edge-balanced on pr_u500k_5m and pr_s500k_5m, 16 threads, 200
> iterations). The busy time B_i of thread i is the time it spends in its share of the
> rank-update loop, summed over the iterations. For each run separately, the mean busy
> time B_mean = (1/P) Σ B_i, the imbalance ratio max(B_i)/B_mean and the mean busy share
> B_mean/T_loop were computed, where T_loop is the timed loop of that run. Table Z reports
> the median of these run-level values over the five runs; thread records of different
> runs were never combined into one execution. An imbalance ratio of 1.00 means that all
> threads were busy for the same time. In Figure W each bar is the median busy time of
> one thread over the five runs and the whisker shows its minimum and maximum. The
> profiling binaries contain additional timer calls and were used for this experiment
> only, not for the speedup measurements.

**Replacement table.** Paste the "Load imbalance" table from `report/pending_tables.md`
(or `uv run scripts/report_tables.py imbalance`) and replace the figure with the
regenerated `plots/thread_imbalance.png`. Columns:

| Graph | Schedule | P | Iterations | Runs | Median loop time (s) | Loop time min–max (s) | Median max / mean | Max / mean min–max | Median mean-busy share | Median not-busy share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| _pending experimental execution_ | | | | | | | | | | |

**Interpretation paragraph.** To be written from the measured medians. Do not reuse the
numerical statements of the current paragraph unless the new medians confirm them.

**Until the experiment has run:** the existing table and figure may stay only if their
captions say "single run per configuration".

---

## Section 9.3: Persistent parallel region (synchronization explanation)

**What was wrong.** The text suggested that the persistent region removes synchronization
overhead.

**Replacement text**

> The optimized implementation maintains a persistent parallel region throughout the timed
> computation. Each iteration contains one explicit barrier followed by an OpenMP single
> region with an implicit barrier. The single region combines thread-local maximum changes
> and dangling contributions in O(P) time, swaps rank and contribution buffers, and
> evaluates convergence. This eliminates repeated parallel-region creation and termination
> while retaining the synchronization required for correctness.
>
> The benefit of the persistent region is therefore limited to thread management: the
> baseline enters and leaves two parallel regions in every iteration, whereas the
> optimized version enters one region once. The number of synchronization points per
> iteration is the same, two, and an iteration cannot complete faster than its slowest
> thread in either version. Because the optimized version also differs from the baseline
> in its partitioning (edge-balanced instead of static or dynamic) and in the fusion of
> the contribution pass with the rank update, the measured difference between the two
> programs cannot be attributed to the persistent region alone; the three changes were
> not measured separately.

---

## Section 9.4: Memory throughput (estimate versus measured DRAM bandwidth)

**What must be preserved.** The numbers in this section are an estimate of data
throughput. No DRAM bandwidth was measured.

**Replacement text (wording only; the table values do not change)**

> The values in Table V are estimates of the data throughput of each run, not measurements
> of memory bandwidth. They are obtained from a model of the data touched in one
> iteration, about 44·N + 12·M bytes (rank, contribution, out-degree and offset arrays,
> the edge list, and the gather of one contribution per edge), multiplied by the number
> of iterations and divided by the measured median time. The model counts each access
> once and ignores the cache lines wasted by the irregular gather, so it is a lower bound
> on the bytes actually moved; conversely, part of this data is served from the caches and
> never reaches main memory, so the estimate is not the DRAM traffic either. The DRAM
> bandwidth of the machine was not measured in this project: no memory benchmark such as
> STREAM was run and no hardware performance counters were collected. The estimates are
> therefore used only to compare configurations with each other and to argue that the
> large graphs are in a regime where memory access, not arithmetic, dominates; a statement
> that a run "saturates the memory bandwidth" would require a measured bandwidth figure
> and is not made here.

Keep the caption of Table V as "Estimated data throughput (GB/s)", not "memory bandwidth".

---

## Appendix A: Reproducibility (commands and file inventory)

**Replacement text**

Environment: Google Cloud c4a-highcpu-16 (Google Axion, Arm Neoverse-V2, 16 physical
cores, 1 thread per core, 31 GiB), Debian GNU/Linux 13, GCC 14.2.0, `-O3 -mcpu=native
-std=c++17 -fopenmp`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`. Python scripts run with
`uv`, which installs their dependencies. Graphs are read from `/workspace/coe502/datasets`,
from `../datasets`, or from the folder given in `DATA`.

| Purpose | Command | Output |
| --- | --- | --- |
| Build | `make clean` then `make` | `serial`, `parallel`, `parallel_opt` |
| Correctness | `make check` | `results/correctness.csv` |
| Main timing experiment | `RUNS=5 ITERS=1000 make bench` | `results/raw_timings.csv`, `results/system_info.txt` |
| Summary and scaling plots | `make plots` | `results/summary.csv`, `plots/scaling_<graph>.png`, `plots/speedup_overview.png`, `plots/chunk_sweep.png` |
| Convergence | `RUNS=5 MAX_ITERS=100 TOL=1e-10 THREADS=16 make convergence` | `results/convergence.csv`, `results/convergence_summary.csv`, `results/convergence_validation.csv`, `results/convergence_env.txt` |
| Load-imbalance profile | `RUNS=5 ITERS=200 THREADS=16 make imbalance` | `results/thread_times.csv`, `results/thread_times_summary.csv`, `results/thread_times_env.txt`, `plots/thread_imbalance.png` |
| Statistical analysis | `make variability` | `results/variability.csv`, `report/variability.md` |
| Verification of all results and formulas | `make verify-results` | printed report, non-zero exit code on failure |
| Report tables | `uv run scripts/report_tables.py all` | Markdown tables |

| File | Content |
| --- | --- |
| `src/serial.cpp` | Serial baseline |
| `src/parallel.cpp` | OpenMP version (work-sharing loops, schedule chosen at run time) |
| `src/parallel_opt.cpp` | Optimized version (edge-balanced partition, persistent region, fused contribution pass) |
| `src/graph.hpp`, `src/graph.cpp` | Graph loader, CSR structure, argument parsing, rank output |
| `src/thread_times.hpp` | Per-thread busy-time profiling (profiling builds only) |
| `scripts/correctness.sh`, `scripts/validate.py` | Rank comparison between serial and OpenMP runs |
| `scripts/benchmark.sh`, `scripts/plot_results.py` | Main timing experiment; medians, speedup, efficiency, Karp–Flatt, plots |
| `scripts/convergence.sh`, `scripts/summarize_convergence.py` | Repeated convergence experiment, validation and summary |
| `scripts/imbalance.sh`, `scripts/summarize_thread_times.py`, `scripts/plot_thread_times.py` | Repeated load-imbalance profile, summary and plot |
| `scripts/analyze_variability.py` | Run-to-run variability of the timing data |
| `scripts/verify_results.py` | Independent recomputation and consistency check of all result files |
| `scripts/report_tables.py` | Tables of the report as Markdown |
| `results/raw_timings.csv` | 560 timing records (112 configurations × 5 runs, 1,000 iterations) |
| `results/summary.csv` | Median, minimum, maximum, speedup, efficiency and Karp–Flatt per configuration |
| `results/correctness.csv` | 3 serial references and 45 OpenMP comparisons |
| `results/convergence*.csv` | Convergence runs, summary and per-run validation (5-run data pending) |
| `results/thread_times*.csv` | Per-thread profile and summary (5-run data pending) |
| `results/variability.csv`, `report/variability.md` | Variability statistics per configuration and their summary |
| `results/system_info.txt` | Machine, operating system and compiler of the timing experiment |

> Iteration counts, rank sums and correctness results are reproducible on any machine.
> Execution times, speedups and the load-imbalance profile depend on the hardware and on
> other load on the host, and will differ on another machine.
