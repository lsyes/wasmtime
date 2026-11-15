//! LoongArch64 ISA definitions: instruction arguments.

use super::*;
use crate::ir::condcodes::IntCC;
use crate::machinst::isle::WritableReg;
use core::fmt::{Display, Formatter, Result};

/// An addressing mode specified for a load/store operation.
#[derive(Clone, Debug, Copy)]
pub enum AMode {
    /// Offset from a register.
    RegOffset(Reg, i64),
    /// Offset from the stack pointer.
    SPOffset(i64),
    /// Offset from the frame pointer.
    FPOffset(i64),
    /// Offset into the slot area of the stack; converted to an `SPOffset` at
    /// emission time using the running virtual-SP adjustment.
    SlotOffset(i64),
    /// Offset into the incoming argument area.
    IncomingArg(i64),
    /// A constant (normally a constant pool entry).
    Const(VCodeConstant),
    /// A reference to a label.
    Label(MachLabel),
}

impl AMode {
    pub(crate) fn get_operands(&mut self, collector: &mut impl OperandVisitor) {
        match self {
            AMode::RegOffset(reg, ..) => collector.reg_use(reg),
            AMode::SPOffset(..)
            | AMode::FPOffset(..)
            | AMode::SlotOffset(..)
            | AMode::IncomingArg(..)
            | AMode::Const(..)
            | AMode::Label(..) => {}
        }
    }

    pub(crate) fn get_base_register(&self) -> Option<Reg> {
        match self {
            &AMode::RegOffset(reg, ..) => Some(reg),
            &AMode::SPOffset(..) => Some(stack_reg()),
            &AMode::FPOffset(..) => Some(fp_reg()),
            &AMode::SlotOffset(..) => Some(stack_reg()),
            &AMode::IncomingArg(..) => Some(stack_reg()),
            &AMode::Const(..) | AMode::Label(..) => None,
        }
    }

    pub(crate) fn get_offset_with_state(&self, state: &EmitState) -> i64 {
        match self {
            &AMode::SlotOffset(offset) => {
                offset + i64::from(state.frame_layout().outgoing_args_size)
            }
            &AMode::IncomingArg(offset) => {
                let frame_layout = state.frame_layout();
                let sp_offset = frame_layout.tail_args_size
                    + frame_layout.setup_area_size
                    + frame_layout.clobber_size
                    + frame_layout.fixed_frame_storage_size
                    + frame_layout.outgoing_args_size;
                i64::from(sp_offset) - offset
            }
            &AMode::RegOffset(_, offset) => offset,
            &AMode::SPOffset(offset) => offset,
            &AMode::FPOffset(offset) => offset,
            &AMode::Const(_) | &AMode::Label(_) => 0,
        }
    }

    pub(crate) fn get_label_with_sink(&self, sink: &mut MachBuffer<Inst>) -> Option<MachLabel> {
        match self {
            &AMode::Const(addr) => Some(sink.get_label_for_constant(addr)),
            &AMode::Label(label) => Some(label),
            &AMode::RegOffset(..)
            | &AMode::SPOffset(..)
            | &AMode::FPOffset(..)
            | &AMode::IncomingArg(..)
            | &AMode::SlotOffset(..) => None,
        }
    }
}

impl Display for AMode {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        match self {
            &AMode::RegOffset(r, offset) => write!(f, "{}({})", offset, reg_name(r)),
            &AMode::SPOffset(offset) => write!(f, "{offset}(sp)"),
            &AMode::SlotOffset(offset) => write!(f, "{offset}(slot)"),
            &AMode::IncomingArg(offset) => write!(f, "-{offset}(incoming_arg)"),
            &AMode::FPOffset(offset) => write!(f, "{offset}(fp)"),
            &AMode::Const(addr) => write!(f, "[const({})]", addr.as_u32()),
            &AMode::Label(label) => write!(f, "[label{}]", label.as_u32()),
        }
    }
}

impl From<StackAMode> for AMode {
    fn from(stack: StackAMode) -> AMode {
        match stack {
            StackAMode::IncomingArg(offset, stack_args_size) => {
                AMode::IncomingArg(i64::from(stack_args_size) - offset)
            }
            StackAMode::OutgoingArg(offset) => AMode::SPOffset(offset),
            StackAMode::Slot(offset) => AMode::SlotOffset(offset),
        }
    }
}

/// An integer comparison of two registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerCompare {
    pub(crate) kind: IntCC,
    pub(crate) rs1: Reg,
    pub(crate) rs2: Reg,
}

pub(crate) fn intcc_inverse(cc: IntCC) -> IntCC {
    use IntCC::*;
    match cc {
        Equal => NotEqual,
        NotEqual => Equal,
        SignedLessThan => SignedGreaterThanOrEqual,
        SignedGreaterThanOrEqual => SignedLessThan,
        SignedGreaterThan => SignedLessThanOrEqual,
        SignedLessThanOrEqual => SignedGreaterThan,
        UnsignedLessThan => UnsignedGreaterThanOrEqual,
        UnsignedGreaterThanOrEqual => UnsignedLessThan,
        UnsignedGreaterThan => UnsignedLessThanOrEqual,
        UnsignedLessThanOrEqual => UnsignedGreaterThan,
    }
}

pub(crate) fn intcc_swap_args(cc: IntCC) -> IntCC {
    use IntCC::*;
    match cc {
        Equal | NotEqual => cc,
        SignedLessThan => SignedGreaterThan,
        SignedGreaterThan => SignedLessThan,
        SignedLessThanOrEqual => SignedGreaterThanOrEqual,
        SignedGreaterThanOrEqual => SignedLessThanOrEqual,
        UnsignedLessThan => UnsignedGreaterThan,
        UnsignedGreaterThan => UnsignedLessThan,
        UnsignedLessThanOrEqual => UnsignedGreaterThanOrEqual,
        UnsignedGreaterThanOrEqual => UnsignedLessThanOrEqual,
    }
}

impl IntegerCompare {
    pub(crate) fn inverse(self) -> Self {
        Self {
            kind: intcc_inverse(self.kind),
            rs1: self.rs1,
            rs2: self.rs2,
        }
    }

    pub(crate) fn swap_args(self) -> Self {
        Self {
            kind: intcc_swap_args(self.kind),
            rs1: self.rs2,
            rs2: self.rs1,
        }
    }
}

impl Display for IntegerCompare {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        write!(
            f,
            "{} {},{}",
            self.kind.to_static_str(),
            reg_name(self.rs1),
            reg_name(self.rs2)
        )
    }
}

/// A conditional branch target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CondBrTarget {
    /// An unresolved reference to a label.
    Label(MachLabel),
    /// Fall through to the next instruction.
    Fallthrough,
}

impl CondBrTarget {
    pub(crate) fn as_label(self) -> Option<MachLabel> {
        match self {
            CondBrTarget::Label(l) => Some(l),
            _ => None,
        }
    }

    pub(crate) fn is_fallthrough(&self) -> bool {
        *self == CondBrTarget::Fallthrough
    }
}

impl Display for CondBrTarget {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        match self {
            CondBrTarget::Label(l) => write!(f, "{}", l.to_string()),
            CondBrTarget::Fallthrough => write!(f, "0"),
        }
    }
}

/// Pretty-print a register using its ABI name.
pub fn reg_name(reg: Reg) -> String {
    match reg.to_real_reg() {
        Some(real) => match real.class() {
            RegClass::Int => {
                const NAMES: [&str; 32] = [
                    "$zero", "$ra", "$tp", "$sp", "$a0", "$a1", "$a2", "$a3", "$a4", "$a5",
                    "$a6", "$a7", "$t0", "$t1", "$t2", "$t3", "$t4", "$t5", "$t6", "$t7",
                    "$t8", "$r21", "$fp", "$s0", "$s1", "$s2", "$s3", "$s4", "$s5", "$s6",
                    "$s7", "$s8",
                ];
                NAMES[real.hw_enc() as usize].to_string()
            }
            RegClass::Float => format!("$f{}", real.hw_enc()),
            RegClass::Vector => format!("$vr{}", real.hw_enc()),
        },
        None => format!("{reg:?}"),
    }
}

pub(crate) const fn writable_writable(reg: WritableReg) -> WritableReg {
    reg
}
