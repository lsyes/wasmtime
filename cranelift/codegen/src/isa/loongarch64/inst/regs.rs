//! LoongArch64 ISA definitions: registers.
//!
//! The integer register file follows the LoongArch LP64D ABI:
//!
//! | Encoding | Alias      | Role                         |
//! |----------|------------|------------------------------|
//! | 0        | `$r0`/zero | hardwired zero               |
//! | 1        | `$r1`/ra   | return address               |
//! | 2        | `$r2`/tp   | thread pointer (reserved)    |
//! | 3        | `$r3`/sp   | stack pointer                |
//! | 4-11     | `$a0`-`$a7`| argument / return registers  |
//! | 12-20    | `$t0`-`$t8`| temporaries                  |
//! | 21       | `$r21`     | reserved                     |
//! | 22       | `$fp`      | frame pointer                |
//! | 23-31    | `$s0`-`$s8`| callee-saved                 |

use crate::machinst::{Reg, Writable};
use regalloc2::{PReg, RegClass, VReg};

/// First argument of a function call (also the first return value).
#[inline]
pub fn a0() -> Reg {
    x_reg(4)
}

#[inline]
pub fn a1() -> Reg {
    x_reg(5)
}

#[inline]
pub fn a2() -> Reg {
    x_reg(6)
}

#[inline]
pub fn a3() -> Reg {
    x_reg(7)
}

#[inline]
pub fn a4() -> Reg {
    x_reg(8)
}

#[inline]
pub fn a5() -> Reg {
    x_reg(9)
}

#[inline]
pub fn a6() -> Reg {
    x_reg(10)
}

#[inline]
pub fn a7() -> Reg {
    x_reg(11)
}

/// The first floating-point argument/return register.
#[inline]
pub fn fa0() -> Reg {
    f_reg(0)
}

#[inline]
pub fn fa1() -> Reg {
    f_reg(1)
}

#[inline]
pub fn writable_a0() -> Writable<Reg> {
    Writable::from_reg(a0())
}

#[inline]
pub fn writable_a1() -> Writable<Reg> {
    Writable::from_reg(a1())
}

#[inline]
pub fn writable_fa0() -> Writable<Reg> {
    Writable::from_reg(fa0())
}

#[inline]
pub fn writable_fa1() -> Writable<Reg> {
    Writable::from_reg(fa1())
}

/// The zero register.
#[inline]
pub fn zero_reg() -> Reg {
    x_reg(0)
}

#[inline]
pub fn writable_zero_reg() -> Writable<Reg> {
    Writable::from_reg(zero_reg())
}

/// The stack pointer.
#[inline]
pub fn stack_reg() -> Reg {
    x_reg(3)
}

#[inline]
pub fn writable_stack_reg() -> Writable<Reg> {
    Writable::from_reg(stack_reg())
}

/// The link/return-address register.
#[inline]
pub fn link_reg() -> Reg {
    x_reg(1)
}

#[inline]
pub fn writable_link_reg() -> Writable<Reg> {
    Writable::from_reg(link_reg())
}

/// The frame pointer.
#[inline]
pub fn fp_reg() -> Reg {
    x_reg(22)
}

#[inline]
pub fn writable_fp_reg() -> Writable<Reg> {
    Writable::from_reg(fp_reg())
}

/// The thread pointer (reserved, not allocatable).
#[inline]
pub fn thread_pointer_reg() -> Reg {
    x_reg(2)
}

/// First scratch register.  This register is *not* part of the allocatable
/// register set and is used by instruction emission for scratch values that
/// never live across more than one machine instruction.
#[inline]
pub fn spilltmp_reg() -> Reg {
    x_reg(20)
}

#[inline]
pub fn writable_spilltmp_reg() -> Writable<Reg> {
    Writable::from_reg(spilltmp_reg())
}

/// Second scratch register.
#[inline]
pub fn spilltmp_reg2() -> Reg {
    x_reg(19)
}

#[inline]
pub fn writable_spilltmp_reg2() -> Writable<Reg> {
    Writable::from_reg(spilltmp_reg2())
}

#[inline]
pub const fn x_reg(enc: usize) -> Reg {
    let p_reg = PReg::new(enc, RegClass::Int);
    let v_reg = VReg::new(p_reg.index(), p_reg.class());
    Reg::from_virtual_reg(v_reg)
}

#[inline]
pub const fn px_reg(enc: usize) -> PReg {
    PReg::new(enc, RegClass::Int)
}

#[inline]
pub fn f_reg(enc: usize) -> Reg {
    let p_reg = PReg::new(enc, RegClass::Float);
    let v_reg = VReg::new(p_reg.index(), p_reg.class());
    Reg::from(v_reg)
}

#[inline]
pub fn writable_f_reg(enc: usize) -> Writable<Reg> {
    Writable::from_reg(f_reg(enc))
}

#[inline]
pub const fn pf_reg(enc: usize) -> PReg {
    PReg::new(enc, RegClass::Float)
}

//=============================================================================
// Vector (LSX) registers.
//
// The LSX vector registers `$vr0`-`$vr31` alias the floating-point registers:
// `$vrN` is the full 128-bit view of `$fN`.  Only the low 64 bits of
// `$f24`-`$f31` (i.e. `$vr24`-`$vr31`) are preserved across calls by the
// LP64D ABI, so those registers can only ever hold vector values that do not
// need to be preserved across a call.  We simply never allocate them for
// vector values.

/// A vector register.
#[inline]
pub fn v_reg(enc: usize) -> Reg {
    // LSX vector registers alias the FPRs, so they live in the same register
    // class as floating-point values.
    let p_reg = PReg::new(enc, RegClass::Float);
    let v_reg = VReg::new(p_reg.index(), p_reg.class());
    Reg::from(v_reg)
}

#[inline]
pub fn writable_v_reg(enc: usize) -> Writable<Reg> {
    Writable::from_reg(v_reg(enc))
}

#[inline]
pub const fn pv_reg(enc: usize) -> PReg {
    PReg::new(enc, RegClass::Vector)
}
