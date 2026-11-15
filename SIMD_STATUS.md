# LoongArch64 LSX (SIMD) backend status

Branch: `simd-lsx`, isolated worktree `/home/lsyes/wasmtime-simd`.
Base commit: `cb29227b67` ("wip: import local LoongArch64 backend fixes ...").

**NOTE: this branch must be rebased onto current master before merging.**  It is
missing (at least) these scalar-backend commits from master:

- `1d0ee1fcdf` — `LabelUse::generate_veneer` must return the *absolute* buffer
  offset (`veneer_offset`) rather than 0, otherwise a veneer's `B26` fixup
  patches offset 0 and corrupts the prologue of large functions.
  (A copy of that one-line fix has been mirrored into this branch so it can be
  tested standalone; the rebase will make it identical/trivial.)
- `5faad6afdd` — `alsl` folding.
- `64907391cf` — scalar fixes.
- the `test-util`/`wast.rs` LoongArch64 gating changes.

## Implemented

### Infrastructure
- `RegClass::Vector` for `I8X16`, `I16X8`, `I32X4`, `I64X2`, `F32X4`, `F64X2`
  (`Inst::rc_for_type`); `$vr0`-`$vr31` register definitions
  (`inst/regs.rs`: `v_reg`, `pv_reg`, `writable_v_reg`).
- Machine environment: `$vr0`-`$vr23` allocatable.  These are all caller-saved
  in the LP64D ABI.  `$vr24`-`$vr31` are *never* allocated because the ABI only
  preserves the low 64 bits of `$f24`-`$f31` across calls.  Vector call
  clobbers are modelled (`DEFAULT_CLOBBERS`, `ALL_CLOBBERS`).
- Vector moves (`vor.v`), spills/reloads (2 x 8-byte spill slots), and vector
  callee-save/restore for `CallConv::PreserveAll`.
- v128 parameters/returns in a single vector register (see *Deviations*).
- `v128.load` / `v128.store` (`VecLoad`/`VecStore`), and `vconst`
  materialization from the constant pool (`pcaddu12i`+`addi.d`+`vld`).
- `Inst::worst_case_size()` unchanged (384); the largest vector expansion is a
  few instructions.

### Integer SIMD
- Bitwise: `vand.v`, `vor.v`, `vxor.v`, `vnor.v`, `vandn.v`, `vbitsel.v`
  (`bitselect`), `bnot`, `x & !y`.
- add/sub/mul (8/16/32/64-bit lanes), saturating add/sub, min/max (signed and
  unsigned), `avg_round` (u), `neg`, `abs`, div/rem (s/u), `popcnt` (`vpcnt`).
- Shifts: `vsll`/`vsrl`/`vsra` with a splatted scalar shift count.
- Comparisons: `vseq`, `vslt.{b,h,w,d,u}`, `vsle.*` producing all-ones masks;
  `ne` as `~eq`.
- `any_true` (`vmsknz.b`), `all_true`, `bitmask` (`vmskltz.*`).
- `splat`, `extractlane`, `insertlane`, `scalar_to_vector`.
- Lane widening: `swiden_low`/`swiden_high`/`uwiden_*` (`vsllwil`/`vexth`).
- Lane narrowing: `snarrow`, `unarrow`, `uunarrow` (clamp + `vpickev`).
- Pairwise add: `iadd_pairwise` (`vhaddw` for the widening wasm patterns, a
  generic pick/interleave sequence otherwise).
- `i8x16.shuffle` (`vshuf.b` with a rewritten constant mask) and
  `i8x16.swizzle` (`vmini.bu` + `vxori.b` + `vshuf.b`).
- Widening loads `sload8x8`/`uload8x8`/`sload16x4`/`uload16x4`/`sload32x2`/
  `uload32x2` (`vldrepl.d` + widening).
- `sqmul_round_sat` (wasm `i16x8.q15mulr_sat_s`): widening even/odd products,
  rounding shift, saturating narrow, interleave.

### Floating-point SIMD
- `fadd`, `fsub`, `fmul`, `fdiv`, `fsqrt`, `fma` (`vfmadd`).
- `fabs`/`fneg` via `vbitclri`/`vbitrevi` (there is no `vfabs`/`vfneg`).
- `fmin`/`fmax` with wasm's NaN propagation (`vfcmp.cun` mask + `vbitsel`).
- Comparisons via `vfcmp.cond.s/d`; `gt`/`ge` use swapped operands.
- Conversions: `fcvt_to_{sint,uint}_sat` (`vftintrz.*`, which saturates),
  `fcvt_from_{sint,uint}` (`vffint.*`), `fvpromote_low` (`vfcvtl.d.s`),
  `fvdemote` (`vfcvt.s.d` with a zero low half).

## Not implemented (reported as `CodegenError::Unsupported`, no panics)

- Relaxed-SIMD-only ops: only the `i32x4.relaxed_dot_i8x16_i7x16_add_s`
  reduction is currently miscompiled (see below); relaxed SIMD is therefore
  left disabled by default.
- `x86_*` lowering hooks (`use_x86_pmaddubsw_for_dot`, `has_x86_pshufb_lowering`,
  `has_blendv_lowering`, `has_x86_pmulhrsw_lowering`) are all `false`, so the
  portable lowerings are used.
- `vldx`/`vstx`, `vldrepl`/`vstelm` have `MInst` variants and emission but no
  ISLE rule yet (the equivalent `load`+`splat` / `extractlane`+`store` forms
  are used instead).
- `v128.load*_lane` / `v128.store*_lane` are lowered through
  `insertlane`/`extractlane` (correct, but not single instructions).

## Known bugs / next steps

1. `i32x4.relaxed_dot_i8x16_i7x16_add_s` miscompiles (see
   `tests/spec_testsuite/relaxed_dot_product.wast` line ~59): the exact
   signed dot-product tree with a double `swiden`+`iadd_pairwise` reduction
   produces wrong values.  `i32x4.dot_i16x8_s` (single level) is correct, so
   the bug is in the nested/narrowing combination.  Until fixed, relaxed SIMD
   stays off by default.
2. Rebase onto master (see top of file).
3. `Inst::worst_case_size()` could be tightened now that instruction expansion
   is known.

## Deviations from the native ABI

The LoongArch LP64D ABI passes 128-bit vector values in **GPR pairs** (verified
against GCC 16.2 on this host).  This backend instead passes each v128 in a
single vector register, occupying two consecutive floating-point argument
slots (so a v128 never collides with an f32/f64 argument).  Everything Wasmtime
generates agrees on this convention, and Wasmtime never passes a v128 across
the *native* ABI boundary in registers (host calls go through the array-call
ABI), so this is self-consistent.  It matches how the aarch64 backend models
vectors.

## Configuration change (outside the backend)

`crates/wasmtime/src/config.rs` previously removed `SIMD | RELAXED_SIMD` from
the default feature set for LoongArch64.  Now that the whole SIMD spec suite
passes, only `RELAXED_SIMD` is removed; **wasm SIMD is enabled by default on
LoongArch64**.  Explicitly enabling relaxed SIMD still works (and currently
exposes bug 1 above).

## Test commands and results

Built with `cargo build --bin wasmtime` (debug).

### SIMD spec suite — 59/59 pass

```
for f in tests/spec_testsuite/simd_*.wast; do
  ./target/debug/wasmtime wast --ignore-error-messages -W simd=y "$f"
done
```
(with `-W simd=y` before the default was flipped; the files also pass without
it now).  Passing files:
simd_address, simd_align, simd_bit_shift, simd_bitwise, simd_boolean,
simd_const, simd_conversions, simd_f32x4, simd_f32x4_arith, simd_f32x4_cmp,
simd_f32x4_pmin_pmax, simd_f32x4_rounding, simd_f64x2, simd_f64x2_arith,
simd_f64x2_cmp, simd_f64x2_pmin_pmax, simd_f64x2_rounding, simd_i8x16_arith,
simd_i8x16_arith2, simd_i8x16_cmp, simd_i8x16_sat_arith, simd_i16x8_arith,
simd_i16x8_arith2, simd_i16x8_cmp, simd_i16x8_extadd_pairwise_i8x16,
simd_i16x8_extmul_i8x16, simd_i16x8_q15mulr_sat_s, simd_i16x8_sat_arith,
simd_i32x4_arith, simd_i32x4_arith2, simd_i32x4_cmp, simd_i32x4_dot_i16x8,
simd_i32x4_extadd_pairwise_i16x8, simd_i32x4_extmul_i16x8,
simd_i32x4_trunc_sat_f32x4, simd_i32x4_trunc_sat_f64x2, simd_i64x2_arith,
simd_i64x2_arith2, simd_i64x2_cmp, simd_i64x2_extmul_i32x4,
simd_int_to_int_extend, simd_lane, simd_linking, simd_load, simd_load16_lane,
simd_load32_lane, simd_load64_lane, simd_load8_lane, simd_load_extend,
simd_load_splat, simd_load_zero, simd_memory-multi, simd_select, simd_splat,
simd_store, simd_store16_lane, simd_store32_lane, simd_store64_lane,
simd_store8_lane.

### Relaxed SIMD — 6/7 pass (explicitly enabled)

```
./target/debug/wasmtime wast --ignore-error-messages -W simd=y -W relaxed-simd=y \
    tests/spec_testsuite/<file>.wast
```
- pass: i16x8_relaxed_q15mulr_s, i32x4_relaxed_trunc, i8x16_relaxed_swizzle,
  relaxed_laneselect, relaxed_madd_nmadd, relaxed_min_max
- fail: relaxed_dot_product (see known bug 1)

### Scalar spec suite — no regressions (190 pass / 9 fail, same as baseline)

```
for f in tests/spec_testsuite/*.wast; do
  case "$f" in *simd_*) continue;; esac
  ./target/debug/wasmtime wast --ignore-error-messages "$f"
done
```
- 190 files pass.
- 9 fail, all pre-existing and unrelated: `array_init_data`, `array_new_data`
  (fail to *parse*; GC-proposal files that the harness/feature set does not
  accept) and the 7 `*_relaxed_*` files, which require `-W simd=y
  -W relaxed-simd=y` (6 of those 7 pass with the features enabled, see above).

Spot checks: `i32.wast`, `f64.wast`, `i64.wast`, `f32.wast` all pass.
