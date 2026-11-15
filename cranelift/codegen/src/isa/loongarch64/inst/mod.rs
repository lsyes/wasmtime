//! This module defines LoongArch64-specific machine instruction types.
//!
//! Some helpers (register aliases, encoding utilities, and instruction fields
//! used only by a subset of lowering rules) are part of the backend's
//! vocabulary and are intentionally kept even when not yet referenced.
#![allow(dead_code)]

use crate::binemit::{Addend, CodeOffset, Reloc};
pub use crate::ir::condcodes::IntCC;
use crate::ir::types::{F32, F64, F128, I8, I16, I32, I64, I128};
pub use crate::ir::{ExternalName, MemFlagsData, Type};
use crate::isa::FunctionAlignment;
use crate::machinst::*;
use crate::{CodegenError, CodegenResult, settings};

pub use crate::ir::condcodes::FloatCC;

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::{Display, Formatter, Write};
use regalloc2::RegClass;
use smallvec::{SmallVec, smallvec};

pub mod regs;
pub use self::regs::*;
pub mod imms;
pub use self::imms::*;
pub mod args;
pub use self::args::*;
pub mod encode;
pub(crate) use self::encode::*;
pub mod emit;
pub use self::emit::*;
pub mod unwind;

use crate::isa::loongarch64::abi::LoongArch64MachineDeps;

pub(crate) type VecU8 = Vec<u8>;

pub use crate::isa::loongarch64::lower::isle::generated_code::{
    AluBitfieldOP, AluOPRRI, AluOPRRImm20, AluOPRRR, AluOPRRShift, AluRRRShiftOP, FpuCond, FpuOPRR,
    FpuOPRRR, FpuOPRRRR, LoadOP, MInst as Inst, StoreOP, UnaryOP,
};

/// Additional information for `return_call[_ind]` instructions.
#[derive(Clone, Debug)]
pub struct ReturnCallInfo<T> {
    pub dest: T,
    pub uses: CallArgList,
    pub new_stack_arg_size: u32,
}

//=============================================================================
// Instruction encodings (base opcodes).

pub(crate) fn alu_rrr_base(op: AluOPRRR) -> u32 {
    use AluOPRRR::*;
    match op {
        AddD => 0x0010_8000,
        SubD => 0x0011_8000,
        AddW => 0x0010_0000,
        SubW => 0x0011_0000,
        MulD => 0x001d_8000,
        MulW => 0x001c_0000,
        MulhD => 0x001e_0000,
        MulhDu => 0x001e_8000,
        MulhW => 0x001c_8000,
        MulhWu => 0x001d_0000,
        DivD => 0x0022_0000,
        DivDu => 0x0023_0000,
        ModD => 0x0022_8000,
        ModDu => 0x0023_8000,
        DivW => 0x0020_0000,
        DivWu => 0x0021_0000,
        ModW => 0x0020_8000,
        ModWu => 0x0021_8000,
        And => 0x0014_8000,
        Or => 0x0015_0000,
        Xor => 0x0015_8000,
        Nor => 0x0014_0000,
        Andn => 0x0016_8000,
        Orn => 0x0016_0000,
        SllD => 0x0018_8000,
        SrlD => 0x0019_0000,
        SraD => 0x0019_8000,
        SllW => 0x0017_0000,
        SrlW => 0x0017_8000,
        SraW => 0x0018_0000,
        Slt => 0x0012_0000,
        Sltu => 0x0012_8000,
        RotrD => 0x001b_8000,
        RotrW => 0x001b_0000,
        MaskEqz => 0x0013_0000,
        MaskNez => 0x0013_8000,
    }
}

pub(crate) fn alu_rri12_base(op: AluOPRRI) -> u32 {
    use AluOPRRI::*;
    match op {
        AddiD => 0x02c0_0000,
        AddiW => 0x0280_0000,
        Andi => 0x0340_0000,
        Ori => 0x0380_0000,
        Xori => 0x03c0_0000,
        Slti => 0x0200_0000,
        Sltui => 0x0240_0000,
        Lu52iD => 0x0300_0000,
    }
}

pub(crate) fn alu_rrshift_base(op: AluOPRRShift) -> u32 {
    use AluOPRRShift::*;
    match op {
        SlliD => 0x0041_0000,
        SrliD => 0x0045_0000,
        SraiD => 0x0049_0000,
        SlliW => 0x0040_8000,
        SrliW => 0x0044_8000,
        SraiW => 0x0048_8000,
        RotriD => 0x004d_0000,
        RotriW => 0x004c_8000,
    }
}

pub(crate) fn alu_imm20_base(op: AluOPRRImm20) -> u32 {
    use AluOPRRImm20::*;
    match op {
        Lu12iW => 0x1400_0000,
        Lu32iD => 0x1600_0000,
        Pcaddu12i => 0x1c00_0000,
        Pcaddu18i => 0x1e00_0000,
    }
}

pub(crate) fn bitfield_base(op: AluBitfieldOP) -> u32 {
    use AluBitfieldOP::*;
    match op {
        BstrinsD => 0x0080_0000,
        BstrpickD => 0x00c0_0000,
        BstrinsW => 0x0060_0000,
        BstrpickW => 0x0060_8000,
    }
}

pub(crate) fn alu_rrrshift_base(op: AluRRRShiftOP) -> u32 {
    use AluRRRShiftOP::*;
    match op {
        AlslD => 0x002c_0000,
        AlslW => 0x0004_0000,
    }
}

pub(crate) fn unary_base(op: UnaryOP) -> u32 {
    use UnaryOP::*;
    match op {
        ClzW => 0x0000_1400,
        ClzD => 0x0000_2400,
        CtzW => 0x0000_1c00,
        CtzD => 0x0000_2c00,
        ExtWB => 0x0000_5c00,
        ExtWH => 0x0000_5800,
        Revb2h => 0x0000_3000,
        Revb4h => 0x0000_3400,
        Revb2w => 0x0000_3800,
        RevbD => 0x0000_3c00,
        BitrevD => 0x0000_5400,
        BitrevW => 0x0000_5000,
    }
}

pub(crate) fn fpu_rrr_base(op: FpuOPRRR, ty: Type) -> u32 {
    use FpuOPRRR::*;
    match (op, ty) {
        (Fadd, F32) => 0x0100_8000,
        (Fadd, F64) => 0x0101_0000,
        (Fsub, F32) => 0x0102_8000,
        (Fsub, F64) => 0x0103_0000,
        (Fmul, F32) => 0x0104_8000,
        (Fmul, F64) => 0x0105_0000,
        (Fdiv, F32) => 0x0106_8000,
        (Fdiv, F64) => 0x0107_0000,
        (Fmin, F32) => 0x010a_8000,
        (Fmin, F64) => 0x010b_0000,
        (Fmax, F32) => 0x0108_8000,
        (Fmax, F64) => 0x0109_0000,
        (Fmina, F32) => 0x010e_8000,
        (Fmina, F64) => 0x010f_0000,
        (Fmaxa, F32) => 0x010c_8000,
        (Fmaxa, F64) => 0x010d_0000,
        (Fcopysign, F32) => 0x0112_8000,
        (Fcopysign, F64) => 0x0113_0000,
        _ => panic!("invalid fpu_rrr type {ty}"),
    }
}

pub(crate) fn fpu_rr_base(op: FpuOPRR, ty: Type) -> u32 {
    use FpuOPRR::*;
    match (op, ty) {
        (Fabs, F32) => 0x0114_0400,
        (Fabs, F64) => 0x0114_0800,
        (Fneg, F32) => 0x0114_1400,
        (Fneg, F64) => 0x0114_1800,
        (Fsqrt, F32) => 0x0114_4400,
        (Fsqrt, F64) => 0x0114_4800,
        (FcvtSD, _) => 0x0119_1800,
        (FcvtDS, _) => 0x0119_2400,
        (Frint, F32) => 0x011e_4400,
        (Frint, F64) => 0x011e_4800,
        (FtintRzWS, _) => 0x011a_8400,
        (FtintRzWD, _) => 0x011a_8800,
        (FtintRzLS, _) => 0x011a_a400,
        (FtintRzLD, _) => 0x011a_a800,
        (FfintSW, _) => 0x011d_1000,
        (FfintSL, _) => 0x011d_1800,
        (FfintDW, _) => 0x011d_2000,
        (FfintDL, _) => 0x011d_2800,
        _ => panic!("invalid fpu_rr type {ty}"),
    }
}

pub(crate) fn fpu_rrrr_base(op: FpuOPRRRR, ty: Type) -> u32 {
    use FpuOPRRRR::*;
    match (op, ty) {
        (Fmadd, F32) => 0x0810_0000,
        (Fmadd, F64) => 0x0820_0000,
        (Fmsub, F32) => 0x0850_0000,
        (Fmsub, F64) => 0x0860_0000,
        (Fnmadd, F32) => 0x0890_0000,
        (Fnmadd, F64) => 0x08a0_0000,
        (Fnmsub, F32) => 0x08d0_0000,
        (Fnmsub, F64) => 0x08e0_0000,
        _ => panic!("invalid fpu_rrrr type {ty}"),
    }
}

pub(crate) fn load_base(op: LoadOP) -> u32 {
    use LoadOP::*;
    match op {
        LdB => 0x2800_0000,
        LdBu => 0x2a00_0000,
        LdH => 0x2840_0000,
        LdHu => 0x2a40_0000,
        LdW => 0x2880_0000,
        LdWu => 0x2a80_0000,
        LdD => 0x28c0_0000,
        FldS => 0x2b00_0000,
        FldD => 0x2b80_0000,
    }
}

pub(crate) fn store_base(op: StoreOP) -> u32 {
    use StoreOP::*;
    match op {
        StB => 0x2900_0000,
        StH => 0x2940_0000,
        StW => 0x2980_0000,
        StD => 0x29c0_0000,
        FstS => 0x2b40_0000,
        FstD => 0x2bc0_0000,
    }
}

impl LoadOP {
    pub fn from_type(ty: Type) -> Self {
        match ty {
            I8 => LoadOP::LdB,
            I16 => LoadOP::LdH,
            I32 => LoadOP::LdW,
            I64 => LoadOP::LdD,
            F32 => LoadOP::FldS,
            F64 => LoadOP::FldD,
            _ => panic!("invalid load type {ty}"),
        }
    }
}

impl StoreOP {
    pub fn from_type(ty: Type) -> Self {
        match ty {
            I8 => StoreOP::StB,
            I16 => StoreOP::StH,
            I32 => StoreOP::StW,
            I64 => StoreOP::StD,
            F32 => StoreOP::FstS,
            F64 => StoreOP::FstD,
            _ => panic!("invalid store type {ty}"),
        }
    }
}

#[inline]
pub(crate) fn fpucond_base(cond: FpuCond, ty: Type) -> u32 {
    use FpuCond::*;
    match (cond, ty) {
        (Caf, F32) => 0x0c10_0000,
        (Caf, F64) => 0x0c20_0000,
        (Clt, F32) => 0x0c11_0000,
        (Clt, F64) => 0x0c21_0000,
        (Ceq, F32) => 0x0c12_0000,
        (Ceq, F64) => 0x0c22_0000,
        (Cle, F32) => 0x0c13_0000,
        (Cle, F64) => 0x0c23_0000,
        (Cun, F32) => 0x0c14_0000,
        (Cun, F64) => 0x0c24_0000,
        (Cult, F32) => 0x0c15_0000,
        (Cult, F64) => 0x0c25_0000,
        (Cueq, F32) => 0x0c16_0000,
        (Cueq, F64) => 0x0c26_0000,
        (Cule, F32) => 0x0c17_0000,
        (Cule, F64) => 0x0c27_0000,
        (Cne, F32) => 0x0c18_0000,
        (Cne, F64) => 0x0c28_0000,
        (Cor, F32) => 0x0c1a_0000,
        (Cor, F64) => 0x0c2a_0000,
        (Cune, F32) => 0x0c1c_0000,
        (Cune, F64) => 0x0c2c_0000,
        // `cugt`/`cuge` are aliases for `cult`/`cule` with swapped operands;
        // emission handles the swap.
        (Cugt, F32) => 0x0c15_0000,
        (Cugt, F64) => 0x0c25_0000,
        (Cuge, F32) => 0x0c17_0000,
        (Cuge, F64) => 0x0c27_0000,
        _ => panic!("invalid fcmp type {ty}"),
    }
}

//=============================================================================
// Instruction construction helpers.

impl Inst {
    /// The size of a plain (uncompressed) instruction.
    pub(crate) const INSTRUCTION_SIZE: i32 = 4;

    #[inline]
    pub(crate) fn load_imm12(rd: Writable<Reg>, imm: Imm12) -> Inst {
        Inst::AluRRImm12 {
            alu_op: AluOPRRI::AddiD,
            rd,
            rs: zero_reg(),
            imm,
        }
    }

    /// Materialize a 64-bit constant in a GPR.  `LoadInlineConst` performs the
    /// optimal lu12i.w/ori/lu32i.d/lu52i.d sequence during emission.
    pub fn load_constant_u64(rd: Writable<Reg>, value: u64) -> Inst {
        Inst::LoadInlineConst {
            rd,
            ty: I64,
            imm: value,
        }
    }

    pub fn load_constant_u32(rd: Writable<Reg>, value: u64) -> Inst {
        Inst::LoadInlineConst {
            rd,
            ty: I32,
            imm: value,
        }
    }

    /// Generic constructor for a load.
    pub fn gen_load(into_reg: Writable<Reg>, mem: AMode, ty: Type, flags: MemFlagsData) -> Inst {
        Inst::Load {
            rd: into_reg,
            op: LoadOP::from_type(ty),
            from: mem,
            flags,
        }
    }

    /// Generic constructor for a store.
    pub fn gen_store(mem: AMode, from_reg: Reg, ty: Type, flags: MemFlagsData) -> Inst {
        Inst::Store {
            to: mem,
            op: StoreOP::from_type(ty),
            src: from_reg,
            flags,
        }
    }

    pub fn gen_jump(target: MachLabel) -> Inst {
        Inst::Jal { label: target }
    }

    pub fn gen_return_address() -> Inst {
        Inst::Mov {
            rd: writable_a0(),
            rm: link_reg(),
            ty: I64,
        }
    }
}

//=============================================================================
// Operand collection.

fn loongarch64_get_operands(inst: &mut Inst, collector: &mut impl OperandVisitor) {
    match inst {
        Inst::Nop => {}
        Inst::LoadInlineConst { rd, .. } => collector.reg_def(rd),
        Inst::AluRRR { rd, rs1, rs2, .. } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_def(rd);
        }
        Inst::AluRRImm12 { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::AluRRShift { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::AluRRImm20 { rd, .. } => collector.reg_def(rd),
        Inst::AluBitfield { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::AluRRRShift { rd, rs1, rs2, .. } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_def(rd);
        }
        Inst::UnaryRR { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::FpuRRR { rd, rs1, rs2, .. } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_def(rd);
        }
        Inst::FpuRR { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::FpuRRRR {
            rd, rs1, rs2, rs3, ..
        } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_use(rs3);
            collector.reg_def(rd);
        }
        Inst::Fcmp { rd, rs1, rs2, .. } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_def(rd);
        }
        Inst::Bitcast { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::Select {
            rd, cond, rs1, rs2, ..
        } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_late_use(cond);
            collector.reg_def(rd);
        }
        Inst::FpuSelect {
            rd, cond, rs1, rs2, ..
        } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_late_use(cond);
            collector.reg_def(rd);
        }
        Inst::FminMax { rd, rs1, rs2, .. } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_def(rd);
        }
        Inst::Load { rd, from, .. } => {
            from.get_operands(collector);
            collector.reg_def(rd);
        }
        Inst::Store { to, src, .. } => {
            to.get_operands(collector);
            collector.reg_use(src);
        }
        Inst::Args { args } => {
            for ArgPair { vreg, preg } in args {
                collector.reg_fixed_def(vreg, *preg);
            }
        }
        Inst::Rets { rets } => {
            for RetPair { vreg, preg } in rets {
                collector.reg_fixed_use(vreg, *preg);
            }
        }
        Inst::Ret => {}
        Inst::Extend { rd, rn, .. } => {
            collector.reg_use(rn);
            collector.reg_def(rd);
        }
        Inst::Call { info } => {
            let CallInfo { uses, defs, .. } = &mut **info;
            for CallArgPair { vreg, preg } in uses {
                collector.reg_fixed_use(vreg, *preg);
            }
            for CallRetPair { vreg, location } in defs {
                match location {
                    RetLocation::Reg(preg, ..) => collector.reg_fixed_def(vreg, *preg),
                    RetLocation::Stack(..) => collector.any_def(vreg),
                }
            }
            collector.reg_clobbers(info.clobbers);
            if let Some(try_call_info) = &mut info.try_call_info {
                try_call_info.collect_operands(collector);
            }
        }
        Inst::CallInd { info } => {
            let CallInfo {
                dest, uses, defs, ..
            } = &mut **info;
            collector.reg_use(dest);
            for CallArgPair { vreg, preg } in uses {
                collector.reg_fixed_use(vreg, *preg);
            }
            for CallRetPair { vreg, location } in defs {
                match location {
                    RetLocation::Reg(preg, ..) => collector.reg_fixed_def(vreg, *preg),
                    RetLocation::Stack(..) => collector.any_def(vreg),
                }
            }
            collector.reg_clobbers(info.clobbers);
            if let Some(try_call_info) = &mut info.try_call_info {
                try_call_info.collect_operands(collector);
            }
        }
        Inst::ReturnCall { info } => {
            for CallArgPair { vreg, preg } in &mut info.uses {
                collector.reg_fixed_use(vreg, *preg);
            }
        }
        Inst::ReturnCallInd { info } => {
            collector.reg_use(&mut info.dest);
            for CallArgPair { vreg, preg } in &mut info.uses {
                collector.reg_fixed_use(vreg, *preg);
            }
        }
        Inst::TrapIf { cmp, .. } => {
            collector.reg_use(&mut cmp.rs1);
            collector.reg_use(&mut cmp.rs2);
        }
        Inst::Jal { .. } => {}
        Inst::CondBr {
            kind: IntegerCompare { rs1, rs2, .. },
            ..
        } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
        }
        Inst::LoadExtName { rd, .. } => collector.reg_def(rd),
        Inst::LoadAddr { rd, mem } => {
            mem.get_operands(collector);
            collector.reg_early_def(rd);
        }
        Inst::Mov { rd, rm, .. } => {
            collector.reg_use(rm);
            collector.reg_def(rd);
        }
        Inst::MovFromPReg { rd, .. } => {
            collector.reg_def(rd);
        }
        Inst::Fence { .. } => {}
        Inst::Ebreak => {}
        Inst::Udf { .. } => {}
        Inst::Jirl { rd, base, .. } => {
            collector.reg_use(base);
            collector.reg_def(rd);
        }
        Inst::BrTable {
            index, tmp1, tmp2, ..
        } => {
            collector.reg_use(index);
            collector.reg_early_def(tmp1);
            collector.reg_early_def(tmp2);
        }
        Inst::RawData { .. } => {}
        Inst::LabelAddress { dst, .. } => collector.reg_def(dst),
        Inst::Popcnt { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::StackProbeLoop { .. } => {}
        Inst::SequencePoint => {}
        Inst::Unwind { .. } => {}
        Inst::DummyUse { reg } => {
            collector.reg_use(reg);
        }
        Inst::EmitIsland { .. } => {}
        Inst::CvtFloatToInt { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::CvtIntToFloat { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
    }
}

//=============================================================================
// `MachInst` implementation.

impl MachInst for Inst {
    type LabelUse = LabelUse;
    type ABIMachineSpec = LoongArch64MachineDeps;

    /// An all-zero word is an unallocated LoongArch opcode, so executing it
    /// raises an illegal-instruction exception (SIGILL), which Wasmtime's trap
    /// handler catches.
    const TRAP_OPCODE: &'static [u8] = &[0x00, 0x00, 0x00, 0x00];

    fn gen_dummy_use(reg: Reg) -> Self {
        Inst::DummyUse { reg }
    }

    fn canonical_type_for_rc(rc: RegClass) -> Type {
        match rc {
            regalloc2::RegClass::Int => I64,
            regalloc2::RegClass::Float => F64,
            regalloc2::RegClass::Vector => I64,
        }
    }

    fn is_safepoint(&self) -> bool {
        matches!(self, Inst::Call { .. } | Inst::CallInd { .. })
    }

    fn get_operands(&mut self, collector: &mut impl OperandVisitor) {
        loongarch64_get_operands(self, collector);
    }

    fn is_move(&self) -> Option<(Writable<Reg>, Reg)> {
        match self {
            Inst::Mov { rd, rm, .. } => Some((*rd, *rm)),
            _ => None,
        }
    }

    fn is_included_in_clobbers(&self) -> bool {
        !matches!(self, Inst::Args { .. })
    }

    fn is_trap(&self) -> bool {
        matches!(self, Inst::Udf { .. })
    }

    fn is_args(&self) -> bool {
        matches!(self, Inst::Args { .. })
    }

    fn call_type(&self) -> CallType {
        match self {
            Inst::Call { .. } | Inst::CallInd { .. } => CallType::Regular,
            Inst::ReturnCall { .. } | Inst::ReturnCallInd { .. } => CallType::TailCall,
            _ => CallType::None,
        }
    }

    fn is_term(&self) -> MachTerminator {
        match self {
            Inst::Jal { .. } | Inst::CondBr { .. } | Inst::Jirl { .. } | Inst::BrTable { .. } => {
                MachTerminator::Branch
            }
            Inst::Rets { .. } => MachTerminator::Ret,
            Inst::ReturnCall { .. } | Inst::ReturnCallInd { .. } => MachTerminator::RetCall,
            Inst::Call { info } if info.try_call_info.is_some() => MachTerminator::Branch,
            Inst::CallInd { info } if info.try_call_info.is_some() => MachTerminator::Branch,
            _ => MachTerminator::None,
        }
    }

    fn is_mem_access(&self) -> bool {
        matches!(self, Inst::Load { .. } | Inst::Store { .. })
    }

    fn gen_move(to_reg: Writable<Reg>, from_reg: Reg, ty: Type) -> Inst {
        Inst::Mov {
            rd: to_reg,
            rm: from_reg,
            ty,
        }
    }

    fn gen_nop(preferred_size: usize) -> Inst {
        assert!(preferred_size >= 4);
        Inst::Nop
    }

    fn gen_nop_units() -> Vec<Vec<u8>> {
        // `nop` = 0x03400000
        vec![vec![0x00, 0x00, 0x40, 0x03]]
    }

    fn rc_for_type(ty: &Type) -> CodegenResult<(&[RegClass], &[Type])> {
        match *ty {
            I8 | I16 | I32 | I64 => Ok((&[RegClass::Int], core::slice::from_ref(ty))),
            F32 | F64 => Ok((&[RegClass::Float], core::slice::from_ref(ty))),
            I128 | F128 => Ok((&[RegClass::Int, RegClass::Int], &[I64, I64])),
            _ if ty.is_vector() => Err(CodegenError::Unsupported(
                "vector types are not supported on LoongArch64 without LSX".into(),
            )),
            _ => Err(CodegenError::Unsupported(
                "LoongArch64 does not support this type".into(),
            )),
        }
    }

    fn gen_jump(target: MachLabel) -> Inst {
        Inst::Jal { label: target }
    }

    fn gen_imm_u64(value: u64, dst: Writable<Reg>) -> Option<Self> {
        Some(Inst::LoadInlineConst {
            rd: dst,
            ty: I64,
            imm: value,
        })
    }

    fn gen_imm_f64(value: f64, tmp: Writable<Reg>, dst: Writable<Reg>) -> SmallVec<[Self; 2]> {
        smallvec![
            Inst::LoadInlineConst {
                rd: tmp,
                ty: I64,
                imm: value.to_bits(),
            },
            Inst::Bitcast {
                rd: dst,
                rs: tmp.to_reg(),
                from: I64,
                to: F64,
            },
        ]
    }

    fn worst_case_size() -> CodeOffset {
        // The largest single-instruction expansion is a trapping or saturating
        // float-to-int conversion: three bounds checks (each a 64-bit constant
        // load, comparison and branch), the conversion itself, the unsigned
        // high-half fixup, and the out-of-line saturation/trap stubs.  That is
        // well under 96 instructions; keep a generous bound here because this
        // value only controls how eagerly out-of-line islands are emitted.
        384
    }

    fn worst_case_island_growth() -> CodeOffset {
        128
    }

    fn function_alignment() -> FunctionAlignment {
        FunctionAlignment {
            minimum: 4,
            preferred: 16,
        }
    }
}

//=============================================================================
// Label references.

/// A reference from an instruction to a label, providing the patching logic
/// used by the `MachBuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelUse {
    /// A 16-bit PC-relative conditional branch (B16).
    Branch16,
    /// A 21-bit PC-relative branch (B21, beqz/bnez).
    Branch21,
    /// A 21-bit PC-relative branch on an FCC register
    /// (bceqz/bcnez).  The offset's high bits live in bits 0..2 while the
    /// condition-code register lives in bits 5..7.
    Branch21Fcc,
    /// A 26-bit PC-relative branch (B26, b/bl).
    Branch26,
    /// A `pcaddu12i` + `addi.d` pair (8 bytes) materializing a PC-relative
    /// address.
    Pcala32,
    /// The `pcaddu12i` half of a PC-relative address materialization that was
    /// split into two relocations.  The payload is the relocation addend in
    /// bytes, which must be folded into the PC-relative offset because the
    /// symbol may be defined at a nonzero offset inside the function (for
    /// example `symbol_value` with a nonzero field offset).
    PcalaHi20(i32),
    /// The `addi.d` half of a PC-relative address materialization that was
    /// split into two relocations; see `PcalaHi20`.
    PcalaLo12(i32),
    /// A 32-bit PC-relative data word (used by jump tables).
    Pcrel32,
}

impl MachInstLabelUse for LabelUse {
    const ALIGN: CodeOffset = 4;

    fn max_pos_range(self) -> CodeOffset {
        match self {
            // (2^15 - 1) * 4
            LabelUse::Branch16 => ((1 << 15) - 1) * 4,
            // (2^20 - 1) * 4
            LabelUse::Branch21 | LabelUse::Branch21Fcc => ((1 << 20) - 1) * 4,
            // (2^25 - 1) * 4
            LabelUse::Branch26 => ((1 << 25) - 1) * 4,
            LabelUse::Pcala32
            | LabelUse::PcalaHi20(_)
            | LabelUse::PcalaLo12(_)
            | LabelUse::Pcrel32 => i32::MAX as CodeOffset,
        }
    }

    fn max_neg_range(self) -> CodeOffset {
        match self {
            LabelUse::Branch16 => 1 << 17,
            LabelUse::Branch21 | LabelUse::Branch21Fcc => 1 << 22,
            LabelUse::Branch26 => 1 << 27,
            LabelUse::Pcala32
            | LabelUse::PcalaHi20(_)
            | LabelUse::PcalaLo12(_)
            | LabelUse::Pcrel32 => (i32::MAX as CodeOffset) + 1,
        }
    }

    fn patch_size(self) -> CodeOffset {
        match self {
            LabelUse::Branch16
            | LabelUse::Branch21
            | LabelUse::Branch21Fcc
            | LabelUse::Branch26
            | LabelUse::PcalaHi20(_)
            | LabelUse::PcalaLo12(_)
            | LabelUse::Pcrel32 => 4,
            LabelUse::Pcala32 => 8,
        }
    }

    fn patch(self, buffer: &mut [u8], use_offset: CodeOffset, label_offset: CodeOffset) {
        // Symbol relocations may carry an addend (e.g. `symbol_value` with a
        // nonzero offset); fold it into the PC-relative delta for the
        // split pcala halves.  Branch label-uses always have a zero addend
        // because `from_reloc` rejects nonzero addends for them.
        let addend = match self {
            LabelUse::PcalaHi20(addend) | LabelUse::PcalaLo12(addend) => i64::from(addend),
            _ => 0,
        };
        let offset = (label_offset as i64) - (use_offset as i64) + addend;
        assert!(
            offset >= -(self.max_neg_range() as i64) && offset <= (self.max_pos_range() as i64),
            "{self:?} offset {offset} use_offset {use_offset} label_offset {label_offset}"
        );
        match self {
            LabelUse::Branch16 => {
                let word = u32::from_le_bytes(buffer[..4].try_into().unwrap());
                let val = ((offset >> 2) as u32) & 0xffff;
                let word = (word & !(0xffff << 10)) | (val << 10);
                buffer[..4].copy_from_slice(&word.to_le_bytes());
            }
            LabelUse::Branch21 => {
                let word = u32::from_le_bytes(buffer[..4].try_into().unwrap());
                let val = ((offset >> 2) as u32) & ((1 << 21) - 1);
                // Low 16 bits at bit 10, high bits at bits 0..4.
                let word = (word & !((0xffff << 10) | 0x1f))
                    | ((val & 0xffff) << 10)
                    | ((val >> 16) & 0x1f);
                buffer[..4].copy_from_slice(&word.to_le_bytes());
            }
            LabelUse::Branch21Fcc => {
                let word = u32::from_le_bytes(buffer[..4].try_into().unwrap());
                let val = ((offset >> 2) as u32) & ((1 << 21) - 1);
                let word =
                    (word & !((0xffff << 10) | 0x7)) | ((val & 0xffff) << 10) | ((val >> 16) & 0x7);
                buffer[..4].copy_from_slice(&word.to_le_bytes());
            }
            LabelUse::Branch26 => {
                let word = u32::from_le_bytes(buffer[..4].try_into().unwrap());
                // `b` (0x14) and `bl` (0x15) are the only users of this
                // relocation.  If the opcode is something else a relocation
                // was applied at the wrong offset, which would silently
                // corrupt the instruction stream.
                debug_assert!(
                    matches!(word >> 26, 0x14 | 0x15),
                    "Branch26 label use at offset {use_offset} (label {label_offset}, \
                     buffer len {}) patches non-branch word {word:#010x}",
                    buffer.len()
                );
                let val = ((offset >> 2) as u32) & ((1 << 26) - 1);
                let word = (word & !((0xffff << 10) | 0x3ff))
                    | ((val & 0xffff) << 10)
                    | ((val >> 16) & 0x3ff);
                buffer[..4].copy_from_slice(&word.to_le_bytes());
            }
            LabelUse::Pcala32 => {
                let hi = ((offset + 0x800) >> 12) as u32 & 0xfffff;
                let lo = (offset as u32) & 0xfff;
                let w0 = u32::from_le_bytes(buffer[..4].try_into().unwrap());
                let w0 = (w0 & !(0xfffff << 5)) | (hi << 5);
                let w1 = u32::from_le_bytes(buffer[4..8].try_into().unwrap());
                let w1 = (w1 & !(0xfff << 10)) | (lo << 10);
                buffer[..4].copy_from_slice(&w0.to_le_bytes());
                buffer[4..8].copy_from_slice(&w1.to_le_bytes());
            }
            LabelUse::PcalaHi20(_) => {
                let hi = ((offset + 0x800) >> 12) as u32 & 0xfffff;
                let word = u32::from_le_bytes(buffer[..4].try_into().unwrap());
                let word = (word & !(0xfffff << 5)) | (hi << 5);
                buffer[..4].copy_from_slice(&word.to_le_bytes());
            }
            LabelUse::PcalaLo12(_) => {
                // The `addi.d` follows the `pcaddu12i` by four bytes; the low
                // 12 bits are the offset of the target from the
                // `pcaddu12i` anchor.
                let anchor_delta = offset + 4;
                let lo = (anchor_delta as u32) & 0xfff;
                let word = u32::from_le_bytes(buffer[..4].try_into().unwrap());
                let word = (word & !(0xfff << 10)) | (lo << 10);
                buffer[..4].copy_from_slice(&word.to_le_bytes());
            }
            LabelUse::Pcrel32 => {
                let val = offset as i32;
                buffer[..4].copy_from_slice(&val.to_le_bytes());
            }
        }
    }

    fn supports_veneer(self) -> bool {
        matches!(
            self,
            LabelUse::Branch16 | LabelUse::Branch21 | LabelUse::Branch21Fcc
        )
    }

    fn veneer_size(self) -> CodeOffset {
        match self {
            LabelUse::Branch16 | LabelUse::Branch21 | LabelUse::Branch21Fcc => 4,
            _ => unreachable!(),
        }
    }

    fn worst_case_veneer_size() -> CodeOffset {
        4
    }

    fn generate_veneer(self, buffer: &mut [u8], veneer_offset: CodeOffset) -> (CodeOffset, Self) {
        // Emit an unconditional `b` (B26) to the real target.  The returned
        // fixup offset is absolute within the buffer (it is used directly by
        // `MachBuffer::emit_veneer`).
        buffer[..4].copy_from_slice(&enc_b(OP_B, 0).to_le_bytes());
        (veneer_offset, LabelUse::Branch26)
    }

    fn from_reloc(reloc: Reloc, addend: Addend) -> Option<Self> {
        match (reloc, addend) {
            // Branch relocations target the start of a function and cannot
            // represent a nonzero addend.
            (Reloc::LArchBranch26, 0) => Some(LabelUse::Branch26),
            (Reloc::LArchBranch16, 0) => Some(LabelUse::Branch16),
            (Reloc::LArchBranch21, 0) => Some(LabelUse::Branch21),
            (Reloc::LArchPcalaHi20, addend) => {
                Some(LabelUse::PcalaHi20(i32::try_from(addend).ok()?))
            }
            (Reloc::LArchPcalaLo12, addend) => {
                Some(LabelUse::PcalaLo12(i32::try_from(addend).ok()?))
            }
            _ => None,
        }
    }
}

//=============================================================================
// Pretty-printing.

impl Display for Inst {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        let mut s = String::new();
        self.print_with_state(&mut s);
        write!(f, "{s}")
    }
}

impl Inst {
    fn print_with_state(&self, out: &mut String) {
        let r = |reg: Reg| reg_name(reg);
        let wr = |reg: Writable<Reg>| reg_name(reg.to_reg());
        match self {
            Inst::Nop => write!(out, "nop").unwrap(),
            Inst::LoadInlineConst { rd, imm, .. } => {
                write!(out, "li {},0x{:x}", wr(*rd), imm).unwrap()
            }
            Inst::AluRRR {
                alu_op,
                rd,
                rs1,
                rs2,
            } => write!(out, "{:?} {},{},{}", alu_op, wr(*rd), r(*rs1), r(*rs2)).unwrap(),
            Inst::AluRRImm12 {
                alu_op,
                rd,
                rs,
                imm,
            } => write!(out, "{:?} {},{},{}", alu_op, wr(*rd), r(*rs), imm).unwrap(),
            Inst::AluRRShift {
                alu_op,
                rd,
                rs,
                imm,
            } => write!(out, "{:?} {},{},{}", alu_op, wr(*rd), r(*rs), imm).unwrap(),
            Inst::AluRRImm20 { alu_op, rd, imm } => {
                write!(out, "{:?} {},{}", alu_op, wr(*rd), imm).unwrap()
            }
            Inst::AluBitfield {
                alu_op,
                rd,
                rs,
                msb,
                lsb,
            } => write!(out, "{:?} {},{},{},{}", alu_op, wr(*rd), r(*rs), msb, lsb).unwrap(),
            Inst::AluRRRShift {
                alu_op,
                rd,
                rs1,
                rs2,
                shift,
            } => write!(
                out,
                "{:?} {},{},{},{}",
                alu_op,
                wr(*rd),
                r(*rs1),
                r(*rs2),
                shift
            )
            .unwrap(),
            Inst::UnaryRR { alu_op, rd, rs } => {
                write!(out, "{:?} {},{},", alu_op, wr(*rd), r(*rs)).unwrap()
            }
            Inst::FpuRRR {
                alu_op,
                ty,
                rd,
                rs1,
                rs2,
            } => write!(out, "{:?}.{ty} {},{},{}", alu_op, wr(*rd), r(*rs1), r(*rs2)).unwrap(),
            Inst::FpuRR { alu_op, ty, rd, rs } => {
                write!(out, "{:?}.{ty} {},{},", alu_op, wr(*rd), r(*rs)).unwrap()
            }
            Inst::FpuRRRR {
                alu_op,
                ty,
                rd,
                rs1,
                rs2,
                rs3,
            } => write!(
                out,
                "{:?}.{ty} {},{},{},{}",
                alu_op,
                wr(*rd),
                r(*rs1),
                r(*rs2),
                r(*rs3)
            )
            .unwrap(),
            Inst::Fcmp {
                cond,
                ty,
                rd,
                rs1,
                rs2,
            } => write!(
                out,
                "fcmp.{cond:?}.{ty} {},{},{}",
                wr(*rd),
                r(*rs1),
                r(*rs2)
            )
            .unwrap(),
            Inst::Bitcast { rd, rs, from, to } => {
                write!(out, "bitcast {from}->{to} {},{},", wr(*rd), r(*rs)).unwrap()
            }
            Inst::Select { rd, cond, rs1, rs2 } => write!(
                out,
                "select {},{},{},{}",
                wr(*rd),
                r(*rs1),
                r(*rs2),
                r(*cond)
            )
            .unwrap(),
            Inst::FpuSelect {
                ty,
                rd,
                cond,
                rs1,
                rs2,
            } => write!(
                out,
                "fsel.{ty} {},{},{},{}",
                wr(*rd),
                r(*rs1),
                r(*rs2),
                r(*cond)
            )
            .unwrap(),
            Inst::FminMax {
                ty,
                is_min,
                rd,
                rs1,
                rs2,
            } => write!(
                out,
                "{}.{ty} {},{},{}",
                if *is_min { "fmin" } else { "fmax" },
                wr(*rd),
                r(*rs1),
                r(*rs2)
            )
            .unwrap(),
            Inst::Load { rd, op, from, .. } => {
                write!(out, "{:?} {},", op, wr(*rd)).unwrap();
                write!(out, "{from}").unwrap()
            }
            Inst::Store { to, op, src, .. } => {
                write!(out, "{:?} {},", op, r(*src)).unwrap();
                write!(out, "{to}").unwrap()
            }
            Inst::Args { .. } => write!(out, "args").unwrap(),
            Inst::Rets { .. } => write!(out, "rets").unwrap(),
            Inst::Ret => write!(out, "ret").unwrap(),
            Inst::Extend {
                rd,
                rn,
                signed,
                from_bits,
                to_bits,
            } => write!(
                out,
                "extend {}{} {},{},{}",
                if *signed { "s" } else { "z" },
                to_bits,
                wr(*rd),
                r(*rn),
                from_bits
            )
            .unwrap(),
            Inst::Call { .. } => write!(out, "call").unwrap(),
            Inst::CallInd { .. } => write!(out, "call_ind").unwrap(),
            Inst::ReturnCall { .. } => write!(out, "return_call").unwrap(),
            Inst::ReturnCallInd { .. } => write!(out, "return_call_ind").unwrap(),
            Inst::TrapIf { cmp, trap_code } => write!(out, "trap_if {cmp} {trap_code:?}").unwrap(),
            Inst::Jal { label } => write!(out, "b {label:?}").unwrap(),
            Inst::CondBr { kind, .. } => write!(out, "br_if {kind}").unwrap(),
            Inst::LoadExtName { rd, name, offset } => {
                write!(out, "la {},{:?} + {}", wr(*rd), name, offset).unwrap()
            }
            Inst::LoadAddr { rd, mem } => write!(out, "la {},{}", wr(*rd), mem).unwrap(),
            Inst::Mov { rd, rm, ty } => write!(out, "mov.{ty} {},{}", wr(*rd), r(*rm)).unwrap(),
            Inst::MovFromPReg { rd, rm } => write!(out, "mov {},{}", wr(*rd), rm).unwrap(),
            Inst::Fence { pred, succ } => write!(out, "dbar {pred},{succ}").unwrap(),
            Inst::Ebreak => write!(out, "break").unwrap(),
            Inst::Udf { trap_code } => write!(out, "udf {trap_code:?}").unwrap(),
            Inst::Jirl { rd, base, offset } => {
                write!(out, "jirl {}, {}, {offset}", wr(*rd), r(*base)).unwrap()
            }
            Inst::BrTable { index, .. } => write!(out, "br_table {}", r(*index)).unwrap(),
            Inst::RawData { data } => write!(out, ".data {data:?}").unwrap(),
            Inst::LabelAddress { dst, label } => {
                write!(out, "la {},{:?}", wr(*dst), label).unwrap()
            }
            Inst::Popcnt { rd, rs, ty } => {
                write!(out, "popcnt.{ty} {},{}", wr(*rd), r(*rs)).unwrap()
            }
            Inst::StackProbeLoop {
                guard_size,
                probe_count,
                tmp,
            } => write!(
                out,
                "stack_probe_loop guard={guard_size} count={probe_count} tmp={}",
                wr(*tmp)
            )
            .unwrap(),
            Inst::SequencePoint => write!(out, "sequence_point").unwrap(),
            Inst::CvtFloatToInt {
                rd,
                rs,
                from: _,
                to,
                signed,
                saturating,
                ..
            } => write!(
                out,
                "cvt.{}{}.{} {},{}",
                if *signed { "s" } else { "u" },
                if *saturating { "sat" } else { "" },
                to,
                wr(*rd),
                r(*rs)
            )
            .unwrap(),
            Inst::CvtIntToFloat {
                rd,
                rs,
                from,
                to,
                signed,
            } => write!(
                out,
                "cvt.{}{}.{} {},{}",
                if *signed { "s" } else { "u" },
                from,
                to,
                wr(*rd),
                r(*rs)
            )
            .unwrap(),
            Inst::Unwind { inst } => write!(out, "unwind {inst:?}").unwrap(),
            Inst::DummyUse { reg } => write!(out, "dummy_use {}", r(*reg)).unwrap(),
            Inst::EmitIsland { needed_space } => write!(out, "emit_island {needed_space}").unwrap(),
        }
    }
}

/// A small helper for the `Display` implementation of `Inst`.
pub(crate) fn reg_to_string(reg: Reg) -> String {
    reg_name(reg)
}

pub(crate) fn writable_reg_to_string(reg: Writable<Reg>) -> String {
    reg_name(reg.to_reg())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The split `pcaddu12i`/`addi.d` pair must fold the relocation addend into
    /// the PC-relative delta.  `pcaddu12i` adds `si20 << 12` to its own
    /// address, and the following `addi.d` adds `(target - pcaddu12i) & 0xfff`.
    #[test]
    fn pcala_addend_is_folded_into_patch() {
        let label: CodeOffset = 0x2000;

        // No addend: high part 2, low part 0.
        let mut hi = [0u8; 4];
        LabelUse::PcalaHi20(0).patch(&mut hi, 0, label);
        assert_eq!((u32::from_le_bytes(hi) >> 5) & 0xf_ffff, 2);
        let mut lo = [0u8; 4];
        LabelUse::PcalaLo12(0).patch(&mut lo, 4, label);
        assert_eq!((u32::from_le_bytes(lo) >> 10) & 0xfff, 0);

        // Positive addend crossing a 4 KiB boundary: high part 3.
        let mut hi = [0u8; 4];
        LabelUse::PcalaHi20(0x800).patch(&mut hi, 0, label);
        assert_eq!((u32::from_le_bytes(hi) >> 5) & 0xf_ffff, 3);
        // The low part is relative to the `pcaddu12i` (i.e. the addend is
        // folded into `target - pcaddu12i`, not just the label offset).
        let mut lo = [0u8; 4];
        LabelUse::PcalaLo12(0x800).patch(&mut lo, 4, label);
        assert_eq!((u32::from_le_bytes(lo) >> 10) & 0xfff, 0x800);

        // Negative addend: -8 makes the target 8 bytes closer.
        let mut hi = [0u8; 4];
        LabelUse::PcalaHi20(-8).patch(&mut hi, 0, label);
        assert_eq!((u32::from_le_bytes(hi) >> 5) & 0xf_ffff, 2);
        let mut lo = [0u8; 4];
        LabelUse::PcalaLo12(-8).patch(&mut lo, 4, label);
        assert_eq!((u32::from_le_bytes(lo) >> 10) & 0xfff, 0xff8);
    }

    #[test]
    fn from_reloc_rejects_nonzero_branch_addends() {
        for addend in [0, 4, -4] {
            assert_eq!(
                LabelUse::from_reloc(Reloc::LArchPcalaHi20, addend),
                Some(LabelUse::PcalaHi20(addend as i32))
            );
            assert_eq!(
                LabelUse::from_reloc(Reloc::LArchPcalaLo12, addend),
                Some(LabelUse::PcalaLo12(addend as i32))
            );
        }
        assert_eq!(
            LabelUse::from_reloc(Reloc::LArchBranch26, 0),
            Some(LabelUse::Branch26)
        );
        assert_eq!(LabelUse::from_reloc(Reloc::LArchBranch26, 4), None);
        assert_eq!(LabelUse::from_reloc(Reloc::LArchBranch16, -4), None);
        assert_eq!(LabelUse::from_reloc(Reloc::LArchBranch21, 4), None);
    }
}
