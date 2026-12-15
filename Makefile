CXX      ?= g++
ARCH     := $(shell uname -m)
ifeq ($(ARCH),aarch64)
  CPUFLAG ?= -mcpu=native
else ifeq ($(ARCH),arm64)
  CPUFLAG ?= -mcpu=native
else
  CPUFLAG ?= -march=native
endif
CXXFLAGS ?= -O3 $(CPUFLAG) -std=c++17 -Wall -Wextra
OMPFLAGS ?= -fopenmp

COMMON := src/graph.cpp src/graph.hpp src/thread_times.hpp

# serial, parallel   : required versions (timing experiments)
# parallel_opt       : optimized extra (edge-balanced, one persistent region, fused phases)
# *_prof             : same code + per-thread busy-time profiling (imbalance plots only;
#                      don't use these binaries for the speedup timings)
all: serial parallel parallel_opt
prof: parallel_prof parallel_opt_prof

# serial uses omp_get_wtime() for timing only; it has no OpenMP pragmas.
serial: src/serial.cpp $(COMMON)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ src/serial.cpp src/graph.cpp

parallel: src/parallel.cpp $(COMMON)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ src/parallel.cpp src/graph.cpp

parallel_opt: src/parallel_opt.cpp $(COMMON)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ src/parallel_opt.cpp src/graph.cpp

parallel_prof: src/parallel.cpp $(COMMON)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -DPROFILE_THREADS -o $@ src/parallel.cpp src/graph.cpp

parallel_opt_prof: src/parallel_opt.cpp $(COMMON)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -DPROFILE_THREADS -o $@ src/parallel_opt.cpp src/graph.cpp

check: all
	./scripts/correctness.sh

# Load-imbalance profile, RUNS times per configuration (default 5)
#   -> results/thread_times.csv, results/thread_times_summary.csv, plots/thread_imbalance.png
imbalance: prof
	./scripts/imbalance.sh

# Timing experiments -> results/raw_timings.csv (resumable: rerun after a stop).
bench: all
	./scripts/benchmark.sh

# Convergence runs (stopping rule), RUNS times per configuration (default 5)
#   -> results/convergence.csv, convergence_summary.csv, convergence_validation.csv
convergence: all
	./scripts/convergence.sh

# Medians, speedup, efficiency, Karp-Flatt -> results/summary.csv + plots/
plots:
	uv run scripts/plot_results.py

# Run-to-run variability of results/raw_timings.csv (no new measurements)
#   -> results/variability.csv, report/variability.md
variability:
	uv run scripts/analyze_variability.py

# Consistency check of all result files and formulas; non-zero exit on failure.
verify-results:
	uv run scripts/verify_results.py

# Everything that still has to be measured on the benchmark machine
# (c4a-highcpu-16), in one command. The main timing experiment is NOT rerun.
pending-experiments: all prof
	./scripts/correctness.sh
	./scripts/convergence.sh
	./scripts/imbalance.sh
	uv run scripts/verify_results.py --strict
	uv run scripts/report_tables.py convergence imbalance | tee report/pending_tables.md

clean:
	rm -f serial parallel parallel_opt parallel_prof parallel_opt_prof

.PHONY: all prof check imbalance bench convergence plots variability verify-results \
        pending-experiments clean
