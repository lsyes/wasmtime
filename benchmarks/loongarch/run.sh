#!/usr/bin/env bash
#
# LoongArch64 JIT-vs-AOT benchmark driver for `bench.wat`.
#
# For every kernel this script measures the full CLI wall-clock time of
#
#   * JIT:  wasmtime run --invoke <kernel> bench.wat <arg>
#   * AOT:  wasmtime compile ... && wasmtime run --allow-precompiled bench.cwasm <arg>
#
# at two problem sizes (`n` and `2n`).  The difference between the two
# timings cancels process startup and, for the JIT case, the time spent
# compiling the module, so the reported `ns/iter` is the steady-state cost of
# one unit of work.  The raw end-to-end timings are also printed because that
# is what a user actually observes.
#
# For the `calls` kernel the argument is the `fib` exponent, so one extra unit
# of `n` corresponds to `fib(n+1) - fib(n)` extra recursive calls; the
# reported ns/iter is therefore ns per recursive call.
#
# Environment knobs:
#
#   WASMTIME      wasmtime binary to use (default: target/release/wasmtime)
#   INT_N         iterations for the `int` kernel     (default: 50000000)
#   FLOAT_N       iterations for the `float` kernel   (default: 20000000)
#   MEM_N         iterations for the `mem` kernel     (default: 4000000;
#                 the module has 512 pages = 32 MiB, so `2*MEM_N*4` must fit)
#   CALLS_N       `n` for the recursive `fib` kernel  (default: 36)
#   REPS          repetitions per measurement         (default: 3)
#
# Usage: benchmarks/loongarch/run.sh [--rebuild]
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)

bin=${WASMTIME:-$root/target/release/wasmtime}
wat=$here/bench.wat
cwasm=$here/bench.cwasm

int_n=${INT_N:-50000000}
float_n=${FLOAT_N:-20000000}
mem_n=${MEM_N:-4000000}
calls_n=${CALLS_N:-36}
reps=${REPS:-3}

if [[ ${1:-} == --rebuild ]]; then
    ( cd "$root" && cargo build --release --bin wasmtime )
fi

if [[ ! -x $bin ]]; then
    echo "error: $bin not found; build it first with:" >&2
    echo "  cargo build --release --bin wasmtime" >&2
    exit 1
fi

if ! "$bin" run --help >/dev/null 2>&1; then
    echo "error: $bin does not look like a working wasmtime CLI" >&2
    exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "==> compiling $wat -> $cwasm (AOT)"
rm -f "$cwasm"
"$bin" compile -o "$cwasm" "$wat"

echo "==> wasmtime: $("$bin" --version)"
echo "==> host:     $(uname -m) / $(uname -r)"
if [[ -r /proc/cpuinfo ]]; then
    cpu=$(awk -F: '/^[[:space:]]*model name/ {gsub(/^[ \t]+/, "", $2); print $2; exit}' /proc/cpuinfo)
    [[ -n $cpu ]] && echo "==> cpu:      $cpu"
fi
echo "==> knobs:    int=$int_n float=$float_n mem=$mem_n calls=$calls_n reps=$reps"
echo

now_ms() { date +%s%N | cut -b1-13; }

# Run one timed measurement, echoing milliseconds. A failure aborts the whole
# benchmark so that a broken backend cannot masquerade as a fast one.
run_timed() {
    local mode=$1 kernel=$2 arg=${3:-}
    local -a cmd
    if [[ $mode == jit ]]; then
        cmd=("$bin" run --invoke "$kernel" "$wat")
    else
        cmd=("$bin" run --allow-precompiled --invoke "$kernel" "$cwasm")
    fi
    [[ -n $arg ]] && cmd+=("$arg")

    local start end
    start=$(now_ms)
    if ! "${cmd[@]}" >"$tmp/out" 2>"$tmp/err"; then
        echo "error: benchmark failed: ${cmd[*]}" >&2
        cat "$tmp/err" >&2
        exit 1
    fi
    end=$(now_ms)
    echo $((end - start))
}

# best_of <mode> <kernel> [arg]: minimum of $reps timed runs.
best_of() {
    local best=
    local t
    for _ in $(seq "$reps"); do
        t=$(run_timed "$@")
        if [[ -z $best || $t -lt $best ]]; then best=$t; fi
    done
    echo "$best"
}

# count_for <kernel> <n>: number of units of work executed at argument `n`.
count_for() {
    local kernel=$1 n=$2
    if [[ $kernel != calls ]]; then
        echo "$n"
    else
        # Number of `fib` activations for fib(n) is 2*F(n+1)-1.
        awk -v n="$n" 'BEGIN {
            a = 0; b = 1
            for (i = 0; i <= n; i++) { t = a + b; a = b; b = t }
            printf "%.0f\n", 2 * a - 1
        }'
    fi
}

declare -A jit_ms jit_ms2 jit_ns aot_ms aot_ms2 aot_ns

bench_kernel() {
    local kernel=$1 n=$2 n2=$3
    # Warmup: populate instruction/data caches and, for AOT, the page cache.
    run_timed jit "$kernel" "$n" >/dev/null
    run_timed aot "$kernel" "$n" >/dev/null

    local j1 j2 a1 a2
    j1=$(best_of jit "$kernel" "$n")
    j2=$(best_of jit "$kernel" "$n2")
    a1=$(best_of aot "$kernel" "$n")
    a2=$(best_of aot "$kernel" "$n2")

    local units jns ans
    units=$(( $(count_for "$kernel" "$n2") - $(count_for "$kernel" "$n") ))
    jns=$(awk -v a="$j1" -v b="$j2" -v u="$units" 'BEGIN { printf "%.2f", (b - a) * 1e6 / u }')
    ans=$(awk -v a="$a1" -v b="$a2" -v u="$units" 'BEGIN { printf "%.2f", (b - a) * 1e6 / u }')

    jit_ms[$kernel]=$j1; jit_ms2[$kernel]=$j2; jit_ns[$kernel]=$jns
    aot_ms[$kernel]=$a1; aot_ms2[$kernel]=$a2; aot_ns[$kernel]=$ans
}

echo "==> measuring JIT (bench.wat) and AOT (bench.cwasm)"
bench_kernel int "$int_n" "$((int_n * 2))"
bench_kernel float "$float_n" "$((float_n * 2))"
bench_kernel mem "$mem_n" "$((mem_n * 2))"
bench_kernel calls "$calls_n" "$((calls_n + 1))"

# `empty` has no argument and measures fixed process/startup overhead only.
empty_jit=$(best_of jit empty)
empty_aot=$(best_of aot empty)

printf '%-8s %12s %12s %12s %12s %12s %12s %8s\n' \
    kernel 'jit@n(ms)' 'jit@2n(ms)' 'jit(ns/it)' 'aot@n(ms)' 'aot@2n(ms)' 'aot(ns/it)' 'aot/jit'
for k in int float mem calls; do
    ratio=$(awk -v a="${aot_ns[$k]}" -v j="${jit_ns[$k]}" 'BEGIN { if (j == 0) print "n/a"; else printf "%.3f", a / j }')
    printf '%-8s %12s %12s %12s %12s %12s %12s %8s\n' \
        "$k" "${jit_ms[$k]}" "${jit_ms2[$k]}" "${jit_ns[$k]}" \
        "${aot_ms[$k]}" "${aot_ms2[$k]}" "${aot_ns[$k]}" "$ratio"
done
printf '\nstartup (empty, end-to-end): jit %s ms, aot %s ms\n' "$empty_jit" "$empty_aot"
