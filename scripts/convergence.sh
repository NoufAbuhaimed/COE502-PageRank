#!/usr/bin/env bash
# Convergence experiment: run to the stopping rule (max |rank change| < TOL, or
# MAX_ITERS) instead of a fixed iteration count, RUNS times per configuration.
#
#   RUNS=5 MAX_ITERS=100 TOL=1e-10 THREADS=16 ./scripts/convergence.sh   (= make convergence)
#
# Configurations, on every graph in GRAPHS (damping d = 0.85 is fixed in src/graph.hpp):
#   serial         ./serial        1 thread
#   dynamic-64     ./parallel      THREADS threads, OMP_SCHEDULE=dynamic,64
#   edge-balanced  ./parallel_opt  THREADS threads
# Defaults: 4 graphs x 3 configurations x 5 runs = 60 measurements.
#
# Every run also writes its final ranks; the two OpenMP runs of a round are
# compared with that round's serial ranks (scripts/validate.py), because a rank
# sum close to 1 does not prove the ranks are right.
#
# Writes (only after ALL runs finished and passed validation):
#   results/convergence.csv             raw, one row per run
#   results/convergence_summary.csv     one row per configuration (medians)
#   results/convergence_validation.csv  per-run convergence status and rank check
#   results/convergence_env.txt         machine and settings
# If anything fails, the existing files are left untouched and the new data
# stays in results/convergence.failed.csv for inspection.
#
# Loop order is run -> graph -> config (as in benchmark.sh), so slow drift on
# the machine hits all configurations alike.
set -euo pipefail

. "$(dirname "$0")/data_dir.sh"      # DATA = /workspace/coe502/datasets on the server, else ../datasets
. "$(dirname "$0")/results_lib.sh"
RUNS=${RUNS:-5}
MAX_ITERS=${MAX_ITERS:-100}
TOL=${TOL:-1e-10}
THREADS=${THREADS:-16}
RANK_TOL=${RANK_TOL:-1e-12}          # max allowed |rank difference| vs serial (as in make check)
GRAPHS=${GRAPHS:-"pr_u100k_1m pr_s100k_1m pr_u500k_5m pr_s500k_5m"}
OUT=${OUT:-results/convergence.csv}
SUMMARY=${SUMMARY:-${OUT%.csv}_summary.csv}
VALIDATION=${VALIDATION:-${OUT%.csv}_validation.csv}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}

# ---- Checks before starting -------------------------------------------------
for b in serial parallel parallel_opt; do
    [ -x "./$b" ] || { echo "missing ./$b: run make first" >&2; exit 1; }
done
for g in $GRAPHS; do
    [ -f "$DATA/$g.txt" ] || { echo "missing $DATA/$g.txt (set DATA=<folder with the graphs>)" >&2; exit 1; }
done
awk -v t="$TOL" 'BEGIN { exit !(t + 0 > 0) }' \
    || { echo "TOL must be > 0 for a convergence run (got '$TOL')" >&2; exit 1; }
warn_cpus "$THREADS"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
NEW=$TMP/convergence.csv
DIFFS=$TMP/rank_diffs.csv
echo "run,impl,dataset,threads,schedule,iters,max_change,rank_sum,time_s" > "$NEW"
: > "$DIFFS"

ngraphs=$(wc -w <<< "$GRAPHS" | tr -d ' ')
total=$((RUNS * ngraphs * 3))
echo "graphs: $DATA"
echo "plan: $total runs (RUNS=$RUNS MAX_ITERS=$MAX_ITERS TOL=$TOL THREADS=$THREADS)"

# ---- Run ---------------------------------------------------------------------
i=0
for run in $(seq 1 "$RUNS"); do
    for g in $GRAPHS; do
        f="$DATA/$g.txt"
        for v in serial dynamic-64 edge-balanced; do
            i=$((i + 1))
            case "$v" in
                serial)        t=1
                               line=$(./serial "$f" "$MAX_ITERS" "$TOL" "$TMP/serial.txt" < /dev/null) ;;
                dynamic-64)    t=$THREADS
                               line=$(OMP_NUM_THREADS=$t OMP_SCHEDULE="dynamic,64" \
                                      ./parallel "$f" "$MAX_ITERS" "$TOL" "$TMP/par.txt" < /dev/null) ;;
                edge-balanced) t=$THREADS
                               line=$(OMP_NUM_THREADS=$t \
                                      ./parallel_opt "$f" "$MAX_ITERS" "$TOL" "$TMP/par.txt" < /dev/null) ;;
            esac
            IFS=, read -r _ _ got_t _ it mc _ secs <<< "$line"
            if [ "$got_t" != "$t" ]; then
                echo "unexpected output for $v $g P=$t: $line" >&2
                exit 1
            fi
            echo "$run,$line" >> "$NEW"
            if [ "$v" = serial ]; then
                echo "$run,$g,$v,0,REF" >> "$DIFFS"
                res=REF
            else
                chk=$(uv run --quiet scripts/validate.py "$TMP/serial.txt" "$TMP/par.txt" "$RANK_TOL" || true)
                diff=$(sed -n 's/.*max_abs_diff=\([^ ]*\).*/\1/p' <<< "$chk")
                res=${chk%%:*}
                echo "$run,$g,$v,$diff,${res:-ERROR}" >> "$DIFFS"
            fi
            printf '[%d/%d] %-14s %-12s P=%-2s run %s: %s iters, max change %s, %s s, ranks %s\n' \
                "$i" "$total" "$v" "$g" "$t" "$run" "$it" "$mc" "$secs" "${res:-ERROR}"
        done
    done
done

# ---- Validate + summarize, then replace the old files ---------------------------
if ! uv run --quiet scripts/summarize_convergence.py "$NEW" "$TMP/summary.csv" \
        --tol "$TOL" --max-iters "$MAX_ITERS" --expect-runs "$RUNS" \
        --expect-configs $((ngraphs * 3)) --rank-diffs "$DIFFS" --validation "$TMP/validation.csv"; then
    mkdir -p "$(dirname "$OUT")"
    cp "$NEW" "${OUT%.csv}.failed.csv"
    echo "validation FAILED: existing results left untouched; new data in ${OUT%.csv}.failed.csv" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUT")"
preserve_previous "$OUT"
cp "$NEW" "$OUT"
cp "$TMP/summary.csv" "$SUMMARY"
cp "$TMP/validation.csv" "$VALIDATION"
write_run_env "${OUT%.csv}_env.txt" "RUNS=$RUNS MAX_ITERS=$MAX_ITERS TOL=$TOL THREADS=$THREADS" \
    "RANK_TOL=$RANK_TOL DAMPING=0.85 GRAPHS=$GRAPHS"
echo "wrote $OUT, $SUMMARY, $VALIDATION, ${OUT%.csv}_env.txt"
