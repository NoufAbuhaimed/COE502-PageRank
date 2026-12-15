# Sourced by convergence.sh and imbalance.sh: helpers that protect earlier
# results and record where a new measurement was taken.

# preserve_previous <file.csv>
# Call just before replacing a result file. Nothing is ever deleted:
#   - an older single-run file (no `run` column) is copied once to
#     results/legacy/<name>_single_run.csv,
#   - a repeated-measurement file is copied to <name>.bak-<UTC time>.csv.
preserve_previous() {
    local f=$1 dir base
    [ -s "$f" ] || return 0
    dir=$(dirname "$f")
    base=$(basename "$f" .csv)
    if head -1 "$f" | grep -q '^run,'; then
        cp -p "$f" "$dir/$base.bak-$(date -u +%Y%m%dT%H%M%SZ).csv"
        echo "kept the previous $f as $dir/$base.bak-*.csv"
    else
        mkdir -p "$dir/legacy"
        if [ ! -e "$dir/legacy/${base}_single_run.csv" ]; then
            cp -p "$f" "$dir/legacy/${base}_single_run.csv"
            echo "kept the single-run $f as $dir/legacy/${base}_single_run.csv"
        fi
    fi
}

# warn_cpus <threads>: the timings are only meaningful with one core per thread.
warn_cpus() {
    local cores
    cores=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 0)
    [ "$cores" -ge "$1" ] || echo "warning: $1 threads requested but only $cores CPUs online" >&2
}

# write_run_env <file> <settings...>: machine, compiler and settings of this
# experiment, so every result file can be traced to the machine it came from.
write_run_env() {
    local out=$1 mt
    shift
    {
        echo "date: $(date -u '+%Y-%m-%d %H:%M UTC')"
        echo "settings: $*"
        echo "uname: $(uname -srm)"
        [ -f /etc/os-release ] && echo "os: $(. /etc/os-release && echo "$PRETTY_NAME")"
        echo "compiler: $(${CXX:-c++} --version 2>/dev/null | head -1)"
        echo "OMP_PROC_BIND=${OMP_PROC_BIND:-} OMP_PLACES=${OMP_PLACES:-}"
        echo "cpus_online: $(getconf _NPROCESSORS_ONLN 2>/dev/null || echo unknown)"
        if command -v lscpu >/dev/null; then
            echo "cpu: $(lscpu | sed -n 's/^Model name: *//p' | head -1)"
        else
            echo "cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
        fi
        mt=$(curl -s -m 2 -H 'Metadata-Flavor: Google' \
             http://metadata.google.internal/computeMetadata/v1/instance/machine-type 2>/dev/null || true)
        echo "machine_type: ${mt:+${mt##*/}}"
    } > "$out"
}
