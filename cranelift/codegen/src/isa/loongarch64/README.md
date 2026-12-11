# LoongArch64 (LP64D) backend

This backend targets the LoongArch64 base integer and floating-point ISA
(LP64D ABI) on Linux.  It is a MachInst/ISLE backend, structured similarly to
the AArch64 and RISC-V backends.

## Supported

* Scalar WebAssembly: integer (i8/i16/i32/i64) and floating-point (f32/f64)
  arithmetic, comparisons, conversions (trapping and saturating), select,
  loads/stores of all widths, branches, `br_table`, direct/indirect calls,
  tail calls, and the GC/reference-types/exceptions/tail-call instruction
  subset that lowers to scalar operations.
* WebAssembly SIMD and relaxed SIMD using the LoongArch LSX extension: v128
  constants and memory operations, all integer/float lane arithmetic,
  comparisons, conversions, shuffles, and lane access.  SIMD is enabled by
  default.
* Threads/atomics: `atomic_load`, `atomic_store`, `atomic_rmw` (add, sub, and,
  or, xor, xchg, nand, and the signed/unsigned min/max operations), `atomic_cas`
  for 8/16/32/64-bit integers, and `fence`.  The baseline implementation uses
  only LA64 v1.0 instructions (`ll.w`/`sc.w`/`ll.d`/`sc.d` and `dbar`); see
  below for the optional v1.1 fast paths.
* LP64D calling convention: integer arguments in `$a0`-`$a7`, FP arguments in
  `$fa0`-`$fa7`, returns in `$a0`/`$a1` and `$fa0`/`$fa1`, additional returns
  via the implicit sret area when enabled.
* System V unwind information (CFI with LoongArch DWARF register numbers).
* JIT and AOT: ELF object relocations for direct calls and PC-relative address
  materialization, including AOT text-section relocation resolution (with
  addends) and the `cranelift-jit` relocation path.

## Not supported (yet)

These produce a `CodegenError::Unsupported` rather than a panic:

* 128-bit atomics (`atomic_*` on `i128`).
* `i128` arithmetic (`isplit`/`iconcat`/`iadd_carry`, ...).
* F16, F128, and complex types.
* TLS (`ElfTlsGetAddr`), stack switching, `dynamic_stack_addr`,
  `interrupt_poll`, and the scalar saturating integer arithmetic ops.
* Winch.

## Optional LA64 v1.1 atomics

The LA64 v1.1 extensions add `amcas` (`lamcas`), byte/halfword
`amswap`/`amadd` (`lam_bh`), and 128-bit `sc.q` (`scq`).  These are *not*
part of the v1.0 baseline: some implementations, such as the Loongson 3A5000,
raise an illegal-instruction exception when they are executed.  They are
therefore controlled by three ISA settings which default to off:

* `has_lam_bh` — use `amswap.b/h` and `amadd.b/h` for 8/16-bit xchg/add/sub.
* `has_lamcas` — use `amcas.b/h/w/d` for all compare-and-swap operations.
* `has_scq` — reserved for 128-bit atomics (not implemented yet).

When compiling for the native host (JIT), `cranelift-native` queries CPUCFG
word 2 and enables the features the CPU implements.  Ahead-of-time compilation
must pass the settings explicitly, for example:

```console
$ wasmtime compile -C cranelift-has-lamcas -C cranelift-has-lam_bh foo.wasm
```

Every transaction is made sequentially consistent with a full `dbar 0` before
and after it; the `dbar` hints could be tightened once the fine-grained
ordering semantics are exercised more broadly.

## Known limitations / risks

* Branch range: `B16`/`B21` branches get veneers from `MachBuffer`; `B26`
  direct calls do not (external relocations are not tracked by `MachBuffer`,
  see upstream FIXME #3277).  A function with more than ~+/-128 MiB between a
  `bl` and its target would fail an assertion rather than being relaxed.
* `Inst::worst_case_size()` is a generous bound used only to schedule islands.
* The LP64D ABI passes 128-bit vectors in GPR pairs, but Cranelift's LoongArch64
  backend uses one vector register for each v128 value.  This is self-contained
  inside generated code (Wasmtime uses the array-call ABI at host boundaries).
* Floating-point `min`/`max`: the base ISA's `fmin`/`fmax` return the non-NaN
  operand when one input is NaN, and `fmina`/`fmaxa` compare absolute values.
  The backend therefore expands `fmin`/`fmax` to explicit NaN checks plus
  `fmin`/`fmax`, which implements the wasm semantics (NaN propagation and the
  signed-zero rules).
* NaN canonicalization uses the scalar path (the `vselect` path needs SIMD).

## Tests

```console
$ cargo build --bin wasmtime
$ ./target/debug/wasmtime wast --ignore-error-messages tests/spec_testsuite/i32.wast
$ ./target/debug/wasmtime wast --ignore-error-messages -W nan-canonicalization \
      tests/misc_testsuite/canonicalize-nan-scalar.wast
$ cargo build -p cranelift-tools --bin clif-util
$ ./target/debug/clif-util test cranelift/filetests/filetests/isa/loongarch64
$ ./target/debug/clif-util test cranelift/filetests/filetests/runtests/call.clif
```

The WebAssembly spec suite passes all 258 root `.wast` files on this host,
including SIMD and relaxed SIMD tests.  See `SIMD_STATUS.md` in the repository
root for the full list and additional details.
