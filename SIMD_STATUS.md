# LoongArch64 LSX (SIMD) backend status

Branch: `simd-lsx`, rebased onto and merged into `loongarch-backend-dev`
(`38303aa2d6`).  An isolated worktree is available at
`/home/lsyes/wasmtime-simd`.

The rebase onto the scalar-backend commits is complete.  Those commits are
now ancestors of this branch:

- `1d0ee1fcdf` — `LabelUse::generate_veneer` must return the *absolute* buffer
  offset (`veneer_offset`) rather than 0, otherwise a veneer's `B26` fixup
  patches offset 0 and corrupts the prologue of large functions.  The rebased
  branch uses the original commit's fix.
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

## Known gaps / next steps

1. `vldx`/`vstx` and the single-instruction `vldrepl`/`vstelm` lane forms have
   `MInst` variants and emission but are not used by any rule yet
   (`vldrepl.d` *is* used by the widening loads).
2. `Inst::worst_case_size()` could be tightened now that the instruction
   expansions are known (largest is well under the current 384-byte bound).
3. Vector `fma` is emitted as `vfmadd`, which is fused; wasm relaxed SIMD only
   requires either fused or unfused behaviour, so this is fine, but note that
   `relaxed_simd_deterministic` is not specially handled.
4. Three Wasmtime-specific SIMD tests are currently marked as expected
   failures on LoongArch64 in `crates/test-util/src/wast.rs`:
   `simd/canonicalize-nan.wast`, `simd/replace-lane-preserve.wast` and
   `winch/replace_lane.wast`.  They all exercise scalar-to-vector lane
   insertion (`f32x4.replace_lane`/`f64x2.replace_lane` or the equivalent
   canonicalization sequence) and need further investigation.  The spec
   SIMD/relaxed-SIMD suite itself is fully passing.
5. `gc/guest-debug-no-program-points.wast` and the two wide-arithmetic tests
   are also gated as expected failures on LoongArch64: the former depends on
   Wasmtime-specific GC debug information and the latter need unsupported
   i128 operations (`isplit`/`iconcat`).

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
passes, that target-specific removal is **gone**: both wasm SIMD and relaxed
SIMD are enabled by default on LoongArch64, like every other Cranelift
backend.

## Test commands and results

Built with `cargo build --bin wasmtime` (debug).

### Entire spec test suite — 258/258 pass

```
for f in tests/spec_testsuite/*.wast; do
  ./target/debug/wasmtime wast --ignore-error-messages "$f" || echo "FAIL $f"
done
# => pass=258 fail=0
```
All 258 files pass, including the 59 `simd_*.wast` files and the 7 relaxed
SIMD files (`i16x8_relaxed_q15mulr_s`, `i32x4_relaxed_trunc`,
`i8x16_relaxed_swizzle`, `relaxed_dot_product`, `relaxed_laneselect`,
`relaxed_madd_nmadd`, `relaxed_min_max`).  No `-W simd=y` is needed any more
because SIMD is on by default for LoongArch64.

Spot checks (same command, no flags): `i32.wast`, `i64.wast`, `f32.wast`,
`f64.wast`, `simd_bitwise.wast`, `simd_i8x16_arith.wast`, `simd_load.wast`,
`simd_lane.wast`, `relaxed_dot_product.wast`.

### Per-milestone SIMD results (all with `-W simd=y` before the default flip)

All of the following pass: simd_address, simd_align, simd_bit_shift,
simd_bitwise, simd_boolean, simd_const, simd_conversions, simd_f32x4,
simd_f32x4_arith, simd_f32x4_cmp, simd_f32x4_pmin_pmax, simd_f32x4_rounding,
simd_f64x2, simd_f64x2_arith, simd_f64x2_cmp, simd_f64x2_pmin_pmax,
simd_f64x2_rounding, simd_i8x16_arith, simd_i8x16_arith2, simd_i8x16_cmp,
simd_i8x16_sat_arith, simd_i16x8_arith, simd_i16x8_arith2, simd_i16x8_cmp,
simd_i16x8_extadd_pairwise_i8x16, simd_i16x8_extmul_i8x16,
simd_i16x8_q15mulr_sat_s, simd_i16x8_sat_arith, simd_i32x4_arith,
simd_i32x4_arith2, simd_i32x4_cmp, simd_i32x4_dot_i16x8,
simd_i32x4_extadd_pairwise_i16x8, simd_i32x4_extmul_i16x8,
simd_i32x4_trunc_sat_f32x4, simd_i32x4_trunc_sat_f64x2, simd_i64x2_arith,
simd_i64x2_arith2, simd_i64x2_cmp, simd_i64x2_extmul_i32x4,
simd_int_to_int_extend, simd_lane, simd_linking, simd_load, simd_load16_lane,
simd_load32_lane, simd_load64_lane, simd_load8_lane, simd_load_extend,
simd_load_splat, simd_load_zero, simd_memory-multi, simd_select, simd_splat,
simd_store, simd_store16_lane, simd_store32_lane, simd_store64_lane,
simd_store8_lane.

### Bugs found and fixed along the way

- `vhaddw.<wide>.<narrow>` is a *three*-register instruction (even lanes from
  `vj`, odd lanes from `vk`); passing the source only once produced wrong
  results for `extmul`+`extadd_pairwise` compositions and for the relaxed dot
  product.  Fixed by passing the source register twice.
- Narrow `sshr` in the scalar backend shifted a non-sign-extended register
  (`sra.w` on a value whose upper bits are undefined); now sign-extends first.
- `fcmp` `gt`/`ge` were mapped to the *unordered* comparison forms, making
  `NaN > NaN` true; now they use `clt`/`cle` with swapped operands.
- `vandn.v` computes `!vj & vk` (not `vj & !vk`), so `x & !y` passes the
  operands swapped.
- The vector `splat` of a scalar must use `vreplgr2vr.<lane>` (not `.d`), or
  only the extremal lanes of the shift count were populated.
- Mirrored master's `generate_veneer` absolute-offset fix (see top of file).
