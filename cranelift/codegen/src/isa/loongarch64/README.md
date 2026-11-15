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
* LP64D calling convention: integer arguments in `$a0`-`$a7`, FP arguments in
  `$fa0`-`$fa7`, returns in `$a0`/`$a1` and `$fa0`/`$fa1`, additional returns
  via the implicit sret area when enabled.
* System V unwind information (CFI with LoongArch DWARF register numbers).
* JIT and AOT: ELF object relocations for direct calls and PC-relative address
  materialization, including AOT text-section relocation resolution (with
  addends) and the `cranelift-jit` relocation path.

## Not supported (yet)

These produce a `CodegenError::Unsupported` rather than a panic:

* LSX/SIMD (`v128`) and relaxed SIMD.  The wasmtime `Config` disables the SIMD
  feature by default on LoongArch64 for this reason.
* Threads/atomics (`atomic_*` CLIF instructions).
* `i128` arithmetic (`isplit`/`iconcat`/`iadd_carry`, ...).
* F16, F128, and complex types.
* TLS (`ElfTlsGetAddr`), stack switching, `dynamic_stack_addr`,
  `interrupt_poll`, and the scalar saturating integer arithmetic ops.
* Winch.

## Known limitations / risks

* Branch range: `B16`/`B21` branches get veneers from `MachBuffer`; `B26`
  direct calls do not (external relocations are not tracked by `MachBuffer`,
  see upstream FIXME #3277).  A function with more than ~+/-128 MiB between a
  `bl` and its target would fail an assertion rather than being relaxed.
* `Inst::worst_case_size()` is a generous bound used only to schedule islands.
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

The scalar WebAssembly spec suite passes 190 of 192 root `.wast` files on this
host; the two failures are GC data-segment tests that also use `v128` and are
therefore gated on SIMD.
