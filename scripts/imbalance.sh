#!/usr/bin/env bash
# Load-imbalance experiment: per-thread busy time for static, dynamic,64 and
# the edge-balanced optimized version, on the uniform and skewed graphs,
# RUNS times per configuration. Uses the *_prof binaries (make prof).
#
#   RUNS=5 ITERS=200 THREADS=16 ./scripts/imbalance.sh   (= make imbalance)
#
# Defaults: 2 graphs x 3 versions x 5 runs = 30 executions, 480 thread records.
#
# Writes (only after ALL runs finished and the data passed the completeness check):
#   results/thread_times.csv          raw: run,impl,dataset,threads,schedule,iters,thread,busy_s,idle_s,loop_s
#   results/thread_times_summary.csv  per configuration: medians of the per-run metrics
#   results/thread_times_env.txt      machine and settings
#   plots/thread_imbalance.png        (via uv, which brings matplotlib)
# If anything fails, the existing files are left untouched and the new data
# stays in results/thread_times.failed.csv for inspection.
#
# Loop order is run -> graph -> version, so each round measures every
# configuration once.
set -euo pipefail

. "$(dirname "$0")/data_dir.sh"      # DATA = /workspace/coe502/datasets on the server, else ../datasets
. "$(dirname "$0")/results_lib.sh"
RUNS=${RUNS:-5}
ITERS=${ITERS:-200}
THREADS=${THREADS:-16}
GRAPHS=${GRAPHS:-"pr_u500k_5m pr_s500k_5m"}
OUT=${THREAD_TIMES_CSV:-results/thread_times.csv}
SUMMARY=${SUMMARY:-${OUT%.csv}_summary.csv}
PLOT=${PLOT:-plots/thread_imbalance.png}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}

for b in parallel_prof parallel_opt_prof; do
    [ -x "./$b" ] || { echo "missing ./$b: run make prof first" >&2; exit 1; }
done
for g in $GRAPHS; do
    [ -f "$DATA/$g.txt" ] || { echo "missing $DATA/$g.txt (set DATA=<folder with the graphs>)" >&2; exit 1; }
done
warn_cpus "$THREADS"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
NEW=$TMP/thread_times.csv
echo "run,impl,dataset,threads,schedule,iters,thread,busy_s,idle_s,loop_s" > "$NEW"

ngraphs=$(wc -w <<< "$GRAPHS" | tr -d ' ')
total=$((RUNS * ngraphs * 3))
echo "graphs: $DATA"
echo "plan: $total executions (RUNS=$RUNS ITERS=$ITERS THREADS=$THREADS)"

# The binaries append their per-thread rows to $THREAD_TIMES_CSV. Each execution
# gets its own empty file, and its rows are copied to $NEW with the run number.
export THREAD_TIMES_CSV=$TMP/one.csv
i=0
for run in $(seq 1 "$RUNS"); do
    for g in $GRAPHS; do
        f="$DATA/$g.txt"
        for v in static dynamic-64 edge-balanced; do
            i=$((i + 1))
            rm -f "$THREAD_TIMES_CSV"
            printf '[%d/%d] run %s ' "$i" "$total" "$run" >&2
            case "$v" in
                static)        OMP_NUM_THREADS=$THREADS OMP_SCHEDULE=static \
                                   ./parallel_prof "$f" "$ITERS" 0 > /dev/null ;;
                dynamic-64)    OMP_NUM_THREADS=$THREADS OMP_SCHEDULE="dynamic,64" \
                                   ./parallel_prof "$f" "$ITERS" 0 > /dev/null ;;
                edge-balanced) OMP_NUM_THREADS=$THREADS \
                                   ./parallel_opt_prof "$f" "$ITERS" 0 > /dev/null ;;
            esac
            got=$(awk 'NR > 1' "$THREAD_TIMES_CSV" 2>/dev/null | wc -l | tr -d ' ')
            if [ "$got" != "$THREADS" ]; then
                echo "$v $g run $run: $got thread records, expected $THREADS" >&2
                exit 1
            fi
            awk -v run="$run" 'NR > 1 { print run "," $0 }' "$THREAD_TIMES_CSV" >> "$NEW"
        done
    done
done

# ---- Completeness check + summary, then replace the old files ------------------
if ! uv run --quiet scripts/summarize_thread_times.py "$NEW" "$TMP/summary.csv" \
        --expect-runs "$RUNS" --expect-threads "$THREADS" --expect-configs $((ngraphs * 3)); then
    mkdir -p "$(dirname "$OUT")"
    cp "$NEW" "${OUT%.csv}.failed.csv"
    echo "validation FAILED: existing results left untouched; new data in ${OUT%.csv}.failed.csv" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUT")" "$(dirname "$PLOT")"
preserve_previous "$OUT"
cp "$NEW" "$OUT"
cp "$TMP/summary.csv" "$SUMMARY"
write_run_env "${OUT%.csv}_env.txt" "RUNS=$RUNS ITERS=$ITERS THREADS=$THREADS GRAPHS=$GRAPHS"
echo "wrote $OUT, $SUMMARY, ${OUT%.csv}_env.txt"
uv run --quiet scripts/plot_thread_times.py "$OUT" "$PLOT" \
    || echo "plot skipped (needs uv: run ./scripts/setup.sh)"
