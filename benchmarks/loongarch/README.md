# LoongArch64 JIT/AOT benchmarks

`bench.wat` contains four scalar kernels plus an empty kernel:

| kernel  | work per iteration                                        |
|---------|-----------------------------------------------------------|
| `int`   | xorshift64 chain + 64-bit multiply-accumulate             |
| `float` | dependent `f64` multiply-add plus `f64` divide-add chain  |
| `mem`   | 32-bit strided stores followed by 32-bit loads (32 MiB)   |
| `calls` | recursive `fib` (direct calls)                            |
| `empty` | nothing; used to measure fixed process/startup overhead   |

Each kernel takes its iteration count as an argument, so it can be driven from
the Wasmtime CLI for both JIT-compiled `.wat` and AOT-precompiled `.cwasm`
modules.

## Running

```console
$ cargo build --release --bin wasmtime
$ REPS=5 benchmarks/loongarch/run.sh
```

The script

1. precompiles `bench.wat` to `bench.cwasm` with `wasmtime compile`,
2. measures end-to-end CLI wall-clock time for every kernel at `n` and `2n`,
   for both `wasmtime run --invoke ... bench.wat` (JIT) and
   `wasmtime run --allow-precompiled --invoke ... bench.cwasm` (AOT),
3. reports the minimum of `REPS` runs.

The `ns/iter` columns are derived from the *slope* between the two problem
sizes (`(t(2n) - t(n)) / n`), which cancels process startup and, importantly
for the JIT case, the time spent compiling the module.

Knobs: `WASMTIME` (binary path), `INT_N`, `FLOAT_N`, `MEM_N`, `CALLS_N`
(`fib` exponent), `REPS`. `--rebuild` builds the CLI first.

## Results

Measured on a native LoongArch64 Linux host (8 cores, Debian, Rust 1.100,
Wasmtime 52.0.0-dev):

| kernel | JIT ns/iter | AOT ns/iter | AOT/JIT | GCC 16.2 `-O2` ns/iter | wasm/GCC |
|--------|------------:|------------:|--------:|-----------------------:|---------:|
| int    |        2.70 |        2.76 |   1.02  |                   2.62 |     1.03 |
| float  |        3.30 |        3.35 |   1.02  |                   2.05 |     1.61 |
| mem    |        2.25 |        2.25 |   1.00  |                   1.75 |     1.29 |

`calls` is not compared against C: GCC 16.2 rewrites the naive recursive
`fib` into an iterative loop, so the C timing is not comparable. For reference
the JIT/AOT numbers are 2.75/2.95 ns per recursive call.

JIT and AOT run identical machine code, so their slopes match; AOT only avoids
JIT compilation at startup.

## Analysis

* Integer and memory kernels are within a few percent of GCC.
* The `float` kernel is slower mainly because Cranelift's egraph pass marks
  `f32const`/`f64const` (and integer constants) as rematerializable, so every
  block that uses a loop-invariant constant re-materializes it. On LoongArch a
  `f64` constant costs a 64-bit `li` (up to three GPR instructions) plus
  `movgr2fr.d`. The `float` loop therefore emits three such sequences per
  iteration, while GCC keeps the constants in FPRs. This is a generic
  Cranelift tradeoff (favoring lower register pressure), not specific to this
  backend.
* The `mem` loop additionally pays a `zext32` (`bstrpick.d`) after the address
  shift, which wasm32 semantics require (the address must be truncated to 32
  bits before adding the memory base; a plain `alsl.d` would not trap
  correctly for out-of-range indices).
