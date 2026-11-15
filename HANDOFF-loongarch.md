# LoongArch64 port — handoff notes

## Git state

Branch `master` (local commits on top of upstream cf538e2317):

- `64907391cf` cranelift: fix LoongArch64 scalar backend, add tests and benchmarks
- `5faad6afdd` cranelift: fold scaled shifts into add on LoongArch64
- `1d0ee1fcdf` cranelift: fix LoongArch64 veneer fixups; run wast tests natively

Working tree should be clean. Do not push / do not open PRs (Bytecode
Alliance AI policy).

## What is done

- Full scalar correctness pass: spec suite 190/192 root `.wast` files
  (the two failures, `array_init_data`/`array_new_data`, need SIMD).
  Key fixes: signed-equality (`sltui`), wasm NaN-propagating fmin/fmax,
  float select encodings (`movgr2cf`/`fsel`), float→int bounds and
  saturation constants, popcnt SWAR step, all narrow (i8/i16) op
  semantics, `br_table` jump-table offset, NaN canonicalization scalar
  path, AOT pcala addend support, JIT pcala-lo12 relocation, and the
  escape-veneer fixup offset (this one corrupted the first instruction of
  large functions and caused SIGILL).
- Cranelift tests: full filetest suite 1412 tests pass; 71 shared
  runtests enabled for loongarch64 pass; 6–7 backend filetests in
  `cranelift/filetests/filetests/isa/loongarch64/` pass; 3 backend unit
  tests pass.
- Benchmark driver + results: `benchmarks/loongarch/run.sh` and
  `README.md` (JIT vs AOT, C baseline, analysis of constant
  rematerialization).
- Backend docs/gaps: `cranelift/codegen/src/isa/loongarch64/README.md`.
- Test harness integration: `crates/test-util/src/wast.rs` now lists
  loongarch64 as a native Cranelift host and marks SIMD/threads/
  wide-arithmetic tests as expected failures; `tests/all/{module,memory}.rs`
  updated for the missing SIMD default.

## Immediate next step (real bug still open)

The **full** `cargo test --test wast` run still hits a SIGILL somewhere
after the veneer fix. To find the next offending test:

```console
$ cargo test --test wast -- --test-threads 1 --format pretty | tee /tmp/wast.log
```

The last `... ok` line before the crash identifies the test. Reproduce it
with the CLI (`./target/debug/wasmtime wast --ignore-error-messages <file>`)
and debug with gdb (`x/8i $pc`, `info registers`). A useful guard already
exists: `LabelUse::Branch26::patch` debug-asserts that the patched word is
a `b`/`bl`, so misplaced label-uses trap at compile time with offsets in
the message. Similar guards for B16/B21 would be worthwhile.

Other tests may SIGSEGV/SIGILL due to traps executed without a handler
(remember `Inst::TRAP_OPCODE` is currently all-zero bytes, which is an
illegal instruction; consider using `break 0` = `0x002a0000` instead so
the signal handler can identify traps deterministically).

## SIMD (LSX) work — in progress by a subagent

Isolated worktree: `/home/lsyes/wasmtime-simd`, branch `simd-lsx`,
based on WIP commit `cb29227b67` (an import of the fixes as of before
commits `5faad6afdd`/`1d0ee1fcdf`). **It must be rebased onto current
master before merging.** The subagent keeps `SIMD_STATUS.md` there and is
adding vector register classes, LSX encodings, v128 memory ops, integer
SIMD lowering, and eventually float SIMD. When it finishes:

1. Rebase `simd-lsx` onto `master`.
2. Review the diff, run `./target/debug/wasmtime wast --ignore-error-messages
   -W simd=y tests/spec_testsuite/simd_*.wast` plus scalar regressions.
3. If broad SIMD passes, flip the default in `crates/wasmtime/src/config.rs`
   and remove the loongarch64 entries added in `crates/test-util/src/wast.rs`.
4. Update the backend README gap list.

## Other known gaps (clean `CodegenError::Unsupported`)

Threads/atomics, i128 ops (wide-arithmetic), F16/F128, TLS,
stack switching, `dynamic_stack_addr`, `interrupt_poll`, scalar saturating
integer ops. `emit_island`/B26 direct-call range: functions with >±128 MiB
between a call and its target will assert (upstream FIXME #3277); no veneer
for Branch26.

## Performance notes

Measured (this host, best-of-7, slope method): int 2.70 ns/iter,
float 3.30, mem 2.25; JIT≈AOT. GCC 16.2 -O2 is 2.62 / 2.05 / 1.75, so
float/mem are slower mainly because Cranelift rematerializes loop-invariant
constants (a 64-bit `li` + `movgr2fr` per use) while GCC keeps them in
registers. Ideas: constant-pool loads for f32/f64 constants; direct
`bceqz`/`bcnez` branches on `fcmp` (saves `movcf2gr`); scaled-addressing
patterns beyond the current `alsl.d/w` fold. Re-run the benchmark only on
an idle machine (other builds perturb the numbers) and update
`benchmarks/loongarch/README.md` if numbers change.

## Environment

- `tests/spec_testsuite` and `tests/component-model` submodules initialized.
- `wasm32-unknown-unknown` and `wasm32-wasip1` rustup targets installed
  (needed by `crates/test-programs` for `cargo test`).
