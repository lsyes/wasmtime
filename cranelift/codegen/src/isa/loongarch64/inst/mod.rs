//! This module defines LoongArch64-specific machine instruction types.
//!
//! Some helpers (register aliases, encoding utilities, and instruction fields
//! used only by a subset of lowering rules) are part of the backend's
//! vocabulary and are intentionally kept even when not yet referenced.
#![allow(dead_code)]

use crate::binemit::{Addend, CodeOffset, Reloc};
pub use crate::ir::condcodes::IntCC;
pub use crate::ir::types::{
    F32, F32X4, F64, F64X2, F128, I8, I8X16, I16, I16X8, I32, I32X4, I64, I64X2, I128,
};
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
    AluBitfieldOP, AluOPRRImm20, AluOPRRShift, AluOPRRI, AluOPRRR, AluRRRShiftOP, FpuCond, FpuOPRR,
    FpuOPRRRR, FpuOPRRR, LoadOP, MInst as Inst, StoreOP, UnaryOP, VecALUImmOp, VecALUOp,
    VecFALUOp, VecFCmpCond, VecFUnALUOp, VecLane, VecLaneImmOp, VecUnALUOp,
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
// LSX (vector) instruction encodings.
//
// All encodings are taken from GNU binutils' `opcodes/loongarch-opc.c` and are
// validated by the unit tests in `encode.rs`.

/// The opcode base of a two-source vector ALU operation.  All of these use the
/// `vd, vj, vk` format (register fields at bits 0, 5 and 10).
pub(crate) fn vec_alu_rrr_base(op: VecALUOp, lane: VecLane) -> u32 {
    use VecALUOp::*;
    use VecLane::*;
    match (op, lane) {
        (Add, B) => 0x700a_0000,
        (Add, H) => 0x700a_8000,
        (Add, W) => 0x700b_0000,
        (Add, D) => 0x700b_8000,
        (Sub, B) => 0x700c_0000,
        (Sub, H) => 0x700c_8000,
        (Sub, W) => 0x700d_0000,
        (Sub, D) => 0x700d_8000,
        (Mul, B) => 0x7084_0000,
        (Mul, H) => 0x7084_8000,
        (Mul, W) => 0x7085_0000,
        (Mul, D) => 0x7085_8000,
        (MulhS, B) => 0x7086_0000,
        (MulhS, H) => 0x7086_8000,
        (MulhS, W) => 0x7087_0000,
        (MulhS, D) => 0x7087_8000,
        (MulhU, B) => 0x7088_0000,
        (MulhU, H) => 0x7088_8000,
        (MulhU, W) => 0x7089_0000,
        (MulhU, D) => 0x7089_8000,
        (DivS, B) => 0x70e0_0000,
        (DivS, H) => 0x70e0_8000,
        (DivS, W) => 0x70e1_0000,
        (DivS, D) => 0x70e1_8000,
        (DivU, B) => 0x70e4_0000,
        (DivU, H) => 0x70e4_8000,
        (DivU, W) => 0x70e5_0000,
        (DivU, D) => 0x70e5_8000,
        (ModS, B) => 0x70e2_0000,
        (ModS, H) => 0x70e2_8000,
        (ModS, W) => 0x70e3_0000,
        (ModS, D) => 0x70e3_8000,
        (ModU, B) => 0x70e6_0000,
        (ModU, H) => 0x70e6_8000,
        (ModU, W) => 0x70e7_0000,
        (ModU, D) => 0x70e7_8000,
        (MinS, B) => 0x7072_0000,
        (MinS, H) => 0x7072_8000,
        (MinS, W) => 0x7073_0000,
        (MinS, D) => 0x7073_8000,
        (MinU, B) => 0x7076_0000,
        (MinU, H) => 0x7076_8000,
        (MinU, W) => 0x7077_0000,
        (MinU, D) => 0x7077_8000,
        (MaxS, B) => 0x7070_0000,
        (MaxS, H) => 0x7070_8000,
        (MaxS, W) => 0x7071_0000,
        (MaxS, D) => 0x7071_8000,
        (MaxU, B) => 0x7074_0000,
        (MaxU, H) => 0x7074_8000,
        (MaxU, W) => 0x7075_0000,
        (MaxU, D) => 0x7075_8000,
        (AvgS, B) => 0x7064_0000,
        (AvgS, H) => 0x7064_8000,
        (AvgS, W) => 0x7065_0000,
        (AvgS, D) => 0x7065_8000,
        (AvgU, B) => 0x7066_0000,
        (AvgU, H) => 0x7066_8000,
        (AvgU, W) => 0x7067_0000,
        (AvgU, D) => 0x7067_8000,
        (AvgrS, B) => 0x7068_0000,
        (AvgrS, H) => 0x7068_8000,
        (AvgrS, W) => 0x7069_0000,
        (AvgrS, D) => 0x7069_8000,
        (AvgrU, B) => 0x706a_0000,
        (AvgrU, H) => 0x706a_8000,
        (AvgrU, W) => 0x706b_0000,
        (AvgrU, D) => 0x706b_8000,
        (And, _) => 0x7126_0000,
        (Or, _) => 0x7126_8000,
        (Xor, _) => 0x7127_0000,
        (Nor, _) => 0x7127_8000,
        (Andn, _) => 0x7128_0000,
        (Orn, _) => 0x7128_8000,
        (Sll, B) => 0x70e8_0000,
        (Sll, H) => 0x70e8_8000,
        (Sll, W) => 0x70e9_0000,
        (Sll, D) => 0x70e9_8000,
        (Srl, B) => 0x70ea_0000,
        (Srl, H) => 0x70ea_8000,
        (Srl, W) => 0x70eb_0000,
        (Srl, D) => 0x70eb_8000,
        (Sra, B) => 0x70ec_0000,
        (Sra, H) => 0x70ec_8000,
        (Sra, W) => 0x70ed_0000,
        (Sra, D) => 0x70ed_8000,
        (LtS, B) => 0x7006_0000,
        (LtS, H) => 0x7006_8000,
        (LtS, W) => 0x7007_0000,
        (LtS, D) => 0x7007_8000,
        (LtU, B) => 0x7008_0000,
        (LtU, H) => 0x7008_8000,
        (LtU, W) => 0x7009_0000,
        (LtU, D) => 0x7009_8000,
        (LeS, B) => 0x7002_0000,
        (LeS, H) => 0x7002_8000,
        (LeS, W) => 0x7003_0000,
        (LeS, D) => 0x7003_8000,
        (LeU, B) => 0x7004_0000,
        (LeU, H) => 0x7004_8000,
        (LeU, W) => 0x7005_0000,
        (LeU, D) => 0x7005_8000,
        (Eq, B) => 0x7000_0000,
        (Eq, H) => 0x7000_8000,
        (Eq, W) => 0x7001_0000,
        (Eq, D) => 0x7001_8000,
        (AddSatS, B) => 0x7046_0000,
        (AddSatS, H) => 0x7046_8000,
        (AddSatS, W) => 0x7047_0000,
        (AddSatS, D) => 0x7047_8000,
        (AddSatU, B) => 0x704a_0000,
        (AddSatU, H) => 0x704a_8000,
        (AddSatU, W) => 0x704b_0000,
        (AddSatU, D) => 0x704b_8000,
        (SubSatS, B) => 0x7048_0000,
        (SubSatS, H) => 0x7048_8000,
        (SubSatS, W) => 0x7049_0000,
        (SubSatS, D) => 0x7049_8000,
        (SubSatU, B) => 0x704c_0000,
        (SubSatU, H) => 0x704c_8000,
        (SubSatU, W) => 0x704d_0000,
        (SubSatU, D) => 0x704d_8000,
        (Signcov, B) => 0x712e_0000,
        (Signcov, H) => 0x712e_8000,
        (Signcov, W) => 0x712f_0000,
        (Signcov, D) => 0x712f_8000,
        (AbsdS, B) => 0x7060_0000,
        (AbsdS, H) => 0x7060_8000,
        (AbsdS, W) => 0x7061_0000,
        (AbsdS, D) => 0x7061_8000,
        (AbsdU, B) => 0x7062_0000,
        (AbsdU, H) => 0x7062_8000,
        (AbsdU, W) => 0x7063_0000,
        (AbsdU, D) => 0x7063_8000,
        (MulWev, B) => 0x7090_0000,
        (MulWev, H) => 0x7090_8000,
        (MulWev, W) => 0x7091_0000,
        (MulWev, D) => 0x7091_8000,
        (MulWod, B) => 0x7092_0000,
        (MulWod, H) => 0x7092_8000,
        (MulWod, W) => 0x7093_0000,
        (MulWod, D) => 0x7093_8000,
        (IlvlB, _) => 0x711a_0000,
        (IlvlH, _) => 0x711a_8000,
        (IlvlW, _) => 0x711b_0000,
        (PickEv, B) => 0x711e_0000,
        (PickEv, H) => 0x711e_8000,
        (PickEv, W) => 0x711f_0000,
        (PickEv, D) => 0x711f_8000,
        (PickOd, B) => 0x7120_0000,
        (PickOd, H) => 0x7120_8000,
        (PickOd, W) => 0x7121_0000,
        (PickOd, D) => 0x7121_8000,
        (IlvlD, _) => 0x711b_8000,
    }
}

/// The opcode base of a one-source vector ALU operation (`vd, vj` format).
pub(crate) fn vec_alu_rr_base(op: VecUnALUOp, lane: VecLane) -> u32 {
    use VecLane::*;
    use VecUnALUOp::*;
    match (op, lane) {
        (Neg, B) => 0x729c_3000,
        (Neg, H) => 0x729c_3400,
        (Neg, W) => 0x729c_3800,
        (Neg, D) => 0x729c_3c00,
        (Pcnt, B) => 0x729c_2000,
        (Pcnt, H) => 0x729c_2400,
        (Pcnt, W) => 0x729c_2800,
        (Pcnt, D) => 0x729c_2c00,
        (Clo, B) => 0x729c_1000,
        (Clo, H) => 0x729c_1400,
        (Clo, W) => 0x729c_1800,
        (Clo, D) => 0x729c_1c00,
        (Clz, B) => 0x729c_0000,
        (Clz, H) => 0x729c_0400,
        (Clz, W) => 0x729c_0800,
        (Clz, D) => 0x729c_0c00,
        (MaskLtZ, B) => 0x729c_4000,
        (MaskLtZ, H) => 0x729c_4400,
        (MaskLtZ, W) => 0x729c_4800,
        (MaskLtZ, D) => 0x729c_4c00,
        (MaskNz, B) => 0x729c_6000,
        (MaskNz, lane) => panic!("vmsknz has no {lane:?} variant"),
    }
}

/// The opcode base of a widening horizontal add (`vhaddw.<wide>.<narrow>`).
pub(crate) fn vec_haddw_base(lane: VecLane, signed: bool) -> u32 {
    use VecLane::*;
    match (lane, signed) {
        (B, true) => 0x7054_0000,  // vhaddw.h.b
        (H, true) => 0x7054_8000,  // vhaddw.w.h
        (W, true) => 0x7055_0000,  // vhaddw.d.w
        (B, false) => 0x7058_0000, // vhaddw.hu.bu
        (H, false) => 0x7058_8000, // vhaddw.wu.hu
        (W, false) => 0x7059_0000, // vhaddw.du.wu
        (D, _) => panic!("cannot widen 64-bit lanes"),
    }
}

/// The opcode base of a float-to-integer vector conversion (round toward
/// zero, saturating).
pub(crate) fn vec_cvt_rz_base(to: VecLane, from: VecLane, signed: bool) -> u32 {
    use VecLane::*;
    match (to, from, signed) {
        (W, W, true) => 0x729e_4800,  // vftintrz.w.s
        (W, W, false) => 0x729e_7000, // vftintrz.wu.s
        (D, D, true) => 0x729e_4c00,  // vftintrz.l.d
        (D, D, false) => 0x729e_7400, // vftintrz.lu.d
        _ => panic!("unsupported vector float->int conversion {from:?}->{to:?}"),
    }
}

/// The opcode base of an integer-to-float vector conversion.
pub(crate) fn vec_cvt_int_to_float_base(to: VecLane, from: VecLane, signed: bool) -> u32 {
    use VecLane::*;
    match (to, from, signed) {
        (W, W, true) => 0x729e_0000,  // vffint.s.w
        (W, W, false) => 0x729e_0400, // vffint.s.wu
        (D, D, true) => 0x729e_0800,  // vffint.d.l
        (D, D, false) => 0x729e_0c00, // vffint.d.lu
        _ => panic!("unsupported vector int->float conversion {from:?}->{to:?}"),
    }
}

/// The opcode base of a widening operation (`vsllwil.*` for the low half with
/// a zero shift, `vexth.*` for the high half).
pub(crate) fn vec_widen_base(lane: VecLane, high: bool, signed: bool) -> u32 {
    use VecLane::*;
    match (lane, high, signed) {
        (B, false, true) => 0x7308_2000,
        (H, false, true) => 0x7308_4000,
        (W, false, true) => 0x7308_8000,
        (B, false, false) => 0x730c_2000,
        (H, false, false) => 0x730c_4000,
        (W, false, false) => 0x730c_8000,
        (B, true, true) => 0x729e_e000,
        (H, true, true) => 0x729e_e400,
        (W, true, true) => 0x729e_e800,
        (B, true, false) => 0x729e_f000,
        (H, true, false) => 0x729e_f400,
        (W, true, false) => 0x729e_f800,
        (D, ..) => panic!("cannot widen 64-bit lanes"),
    }
}

/// The opcode base of a two-source vector floating-point operation.
pub(crate) fn vec_falu_rrr_base(op: VecFALUOp, lane: VecLane) -> u32 {
    use VecFALUOp::*;
    use VecLane::*;
    match (op, lane) {
        (Add, W) => 0x7130_8000,
        (Add, D) => 0x7131_0000,
        (Sub, W) => 0x7132_8000,
        (Sub, D) => 0x7133_0000,
        (Mul, W) => 0x7138_8000,
        (Mul, D) => 0x7139_0000,
        (Div, W) => 0x713a_8000,
        (Div, D) => 0x713b_0000,
        (Min, W) => 0x713e_8000,
        (Min, D) => 0x713f_0000,
        (Max, W) => 0x713c_8000,
        (Max, D) => 0x713d_0000,
        _ => panic!("invalid vector float operation {op:?}.{lane:?}"),
    }
}

/// The opcode base of a one-source vector floating-point operation.
pub(crate) fn vec_falu_rr_base(op: VecFUnALUOp, lane: VecLane) -> u32 {
    use VecFUnALUOp::*;
    use VecLane::*;
    match (op, lane) {
        (Sqrt, W) => 0x729c_e400,
        (Sqrt, D) => 0x729c_e800,
        _ => panic!("invalid vector float operation {op:?}.{lane:?}"),
    }
}

/// The opcode base of a vector fused multiply-add.
pub(crate) fn vec_fma_base(lane: VecLane) -> u32 {
    use VecLane::*;
    match lane {
        W => 0x0910_0000,
        D => 0x0920_0000,
        _ => panic!("invalid vector fma lane {lane:?}"),
    }
}

/// The opcode base of a vector ALU operation with an immediate (`vd, vj, imm`
/// format; the immediate occupies the bits directly above the `vj` field).
pub(crate) fn vec_alu_rri_base(op: VecALUImmOp, lane: VecLane) -> u32 {
    use VecALUImmOp::*;
    use VecLane::*;
    match (op, lane) {
        (Slli, B) => 0x732c_2000,
        (Slli, H) => 0x732c_4000,
        (Slli, W) => 0x732c_8000,
        (Slli, D) => 0x732d_0000,
        (Srli, B) => 0x7330_2000,
        (Srli, H) => 0x7330_4000,
        (Srli, W) => 0x7330_8000,
        (Srli, D) => 0x7331_0000,
        (Srai, B) => 0x7334_2000,
        (Srai, H) => 0x7334_4000,
        (Srai, W) => 0x7334_8000,
        (Srai, D) => 0x7335_0000,
        (SltS, B) => 0x7286_0000,
        (SltS, H) => 0x7286_8000,
        (SltS, W) => 0x7287_0000,
        (SltS, D) => 0x7287_8000,
        (SltU, B) => 0x7288_0000,
        (SltU, H) => 0x7288_8000,
        (SltU, W) => 0x7289_0000,
        (SltU, D) => 0x7289_8000,
        (LeS, B) => 0x7282_0000,
        (LeS, H) => 0x7282_8000,
        (LeS, W) => 0x7283_0000,
        (LeS, D) => 0x7283_8000,
        (LeU, B) => 0x7284_0000,
        (LeU, H) => 0x7284_8000,
        (LeU, W) => 0x7285_0000,
        (LeU, D) => 0x7285_8000,
        (Eq, B) => 0x7280_0000,
        (Eq, H) => 0x7280_8000,
        (Eq, W) => 0x7281_0000,
        (Eq, D) => 0x7281_8000,
        (MinS, B) => 0x7292_0000,
        (MinS, H) => 0x7292_8000,
        (MinS, W) => 0x7293_0000,
        (MinS, D) => 0x7293_8000,
        (MinU, B) => 0x7296_0000,
        (MinU, H) => 0x7296_8000,
        (MinU, W) => 0x7297_0000,
        (MinU, D) => 0x7297_8000,
        (MaxS, B) => 0x7290_0000,
        (MaxS, H) => 0x7290_8000,
        (MaxS, W) => 0x7291_0000,
        (MaxS, D) => 0x7291_8000,
        (MaxU, B) => 0x7294_0000,
        (MaxU, H) => 0x7294_8000,
        (MaxU, W) => 0x7295_0000,
        (MaxU, D) => 0x7295_8000,
    }
}

/// The opcode base of a vector operation taking an 8-bit immediate.
pub(crate) fn vec_lane_imm_base(op: VecLaneImmOp, lane: VecLane) -> u32 {
    use VecLane::*;
    use VecLaneImmOp::*;
    match (op, lane) {
        (Shuf4i, B) => 0x7390_0000,
        (Shuf4i, H) => 0x7394_0000,
        (Shuf4i, W) => 0x7398_0000,
        (Shuf4i, D) => 0x739c_0000,
        (Extrinsi, B) => 0x738c_0000,
        (Extrinsi, H) => 0x7388_0000,
        (Extrinsi, W) => 0x7384_0000,
        (Extrinsi, D) => 0x7380_0000,
        (Bitseli, B) => 0x73c4_0000,
        (Bitseli, _) => panic!("vbitseli has no {lane:?} variant"),
        (Permi, W) => 0x73e4_0000,
        (Permi, _) => panic!("vpermi has no {lane:?} variant"),
        (Replvei, B) => 0x72f7_8000,
        (Replvei, H) => 0x72f7_c000,
        (Replvei, W) => 0x72f7_e000,
        (Replvei, D) => 0x72f7_f000,
        (Andi, _) => 0x73d0_0000,
        (Ori, _) => 0x73d4_0000,
        (Xori, _) => 0x73d8_0000,
        (Nori, _) => 0x73dc_0000,
        (Bitclri, W) => 0x7310_8000,
        (Bitclri, D) => 0x7311_0000,
        (Bitrevi, W) => 0x7318_8000,
        (Bitrevi, D) => 0x7319_0000,
        (Bitseti, W) => 0x7314_8000,
        (Bitseti, D) => 0x7315_0000,
        (Bitclri, lane) | (Bitrevi, lane) | (Bitseti, lane) => {
            panic!("vector bit immediate has no {lane:?} variant")
        }
    }
}

/// The opcode base of the `vpickve2gr`/`vinsgr2vr`/`vreplgr2vr` register moves.
pub(crate) fn vec_pick_gpr_base(lane: VecLane, signed: bool) -> u32 {
    use VecLane::*;
    match (lane, signed) {
        (B, true) => 0x72ef_8000,
        (H, true) => 0x72ef_c000,
        (W, true) => 0x72ef_e000,
        (D, true) => 0x72ef_f000,
        (B, false) => 0x72f3_8000,
        (H, false) => 0x72f3_c000,
        (W, false) => 0x72f3_e000,
        (D, false) => 0x72f3_f000,
    }
}

pub(crate) fn vec_ins_gpr_base(lane: VecLane) -> u32 {
    use VecLane::*;
    match lane {
        B => 0x72eb_8000,
        H => 0x72eb_c000,
        W => 0x72eb_e000,
        D => 0x72eb_f000,
    }
}

pub(crate) fn vec_repl_gpr_base(lane: VecLane) -> u32 {
    use VecLane::*;
    match lane {
        B => 0x729f_0000,
        H => 0x729f_0400,
        W => 0x729f_0800,
        D => 0x729f_0c00,
    }
}

pub(crate) fn vec_fcmp_base(cond: VecFCmpCond, lane: VecLane) -> u32 {
    use VecFCmpCond::*;
    use VecLane::*;
    let base = match cond {
        Caf => 0x0c50_0000,
        Ceq => 0x0c52_0000,
        Cle => 0x0c53_0000,
        Clt => 0x0c51_0000,
        Cne => 0x0c58_0000,
        Cor => 0x0c5a_0000,
        Cueq => 0x0c56_0000,
        Cule => 0x0c57_0000,
        Cult => 0x0c55_0000,
        Cun => 0x0c54_0000,
        Cune => 0x0c5c_0000,
        Gt => 0x0c51_0000,  // `clt` with swapped operands
        Ge => 0x0c53_0000,  // `cle` with swapped operands
        Ugt => 0x0c55_0000, // `cult` with swapped operands
        Uge => 0x0c57_0000, // `cule` with swapped operands
    };
    match lane {
        W => base,
        D => base + 0x0010_0000,
        _ => panic!("vfcmp has no {lane:?} variant"),
    }
}

/// The opcode base of a `vldrepl.<lane>` instruction, plus the log2 of the
/// lane size (the memory offset is scaled by the lane size).
pub(crate) fn vec_load_repl_base(lane: VecLane) -> (u32, u32) {
    use VecLane::*;
    match lane {
        B => (0x3080_0000, 0),
        H => (0x3040_0000, 1),
        W => (0x3020_0000, 2),
        D => (0x3010_0000, 3),
    }
}

/// The opcode base of a `vstelm.<lane>` instruction, plus the log2 of the
/// lane size (the memory offset is scaled by the lane size).
pub(crate) fn vec_store_lane_base(lane: VecLane) -> (u32, u32) {
    use VecLane::*;
    match lane {
        B => (0x3180_0000, 0),
        H => (0x3140_0000, 1),
        W => (0x3120_0000, 2),
        D => (0x3110_0000, 3),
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
        if ty.is_vector() {
            Inst::VecLoad {
                rd: into_reg,
                from: mem,
                flags,
            }
        } else {
            Inst::Load {
                rd: into_reg,
                op: LoadOP::from_type(ty),
                from: mem,
                flags,
            }
        }
    }

    /// Generic constructor for a store.
    pub fn gen_store(mem: AMode, from_reg: Reg, ty: Type, flags: MemFlagsData) -> Inst {
        if ty.is_vector() {
            Inst::VecStore {
                to: mem,
                src: from_reg,
                flags,
            }
        } else {
            Inst::Store {
                to: mem,
                op: StoreOP::from_type(ty),
                src: from_reg,
                flags,
            }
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
        Inst::AtomicLoad { rd, p, .. } => {
            collector.reg_use(p);
            collector.reg_def(rd);
        }
        Inst::AtomicStore { src, p, .. } => {
            collector.reg_use(src);
            collector.reg_use(p);
        }
        Inst::AtomicRmwLoop {
            dst, t0, t1, p, x, ..
        } => {
            collector.reg_use(p);
            collector.reg_use(x);
            collector.reg_early_def(t0);
            collector.reg_early_def(t1);
            collector.reg_early_def(dst);
        }
        Inst::AtomicCas {
            dst,
            t0,
            t1,
            p,
            expected,
            new,
            ..
        } => {
            collector.reg_use(p);
            collector.reg_use(expected);
            collector.reg_use(new);
            collector.reg_early_def(t0);
            collector.reg_early_def(t1);
            collector.reg_early_def(dst);
        }
        Inst::AtomicRmwAm { dst, p, x, .. } => {
            collector.reg_use(p);
            collector.reg_use(x);
            collector.reg_early_def(dst);
        }
        Inst::AtomicCasAm {
            dst, p, expected, new, ..
        } => {
            collector.reg_use(p);
            collector.reg_use(expected);
            collector.reg_use(new);
            collector.reg_early_def(dst);
        }
        Inst::Ebreak => {}
        Inst::Udf { .. } => {}
        Inst::StackLimitJump { .. } => {
            // Only generated in the prologue, after register allocation, using
            // fixed registers that are not visible to regalloc.
            unreachable!("only generated after register allocation")
        }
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
        Inst::VecAluRRR { rd, rs1, rs2, .. } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_def(rd);
        }
        Inst::VecAluRR { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecAluRRImm { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecLaneImm { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecShufB {
            rd, rs1, rs2, mask,
        } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_use(mask);
            collector.reg_def(rd);
        }
        Inst::VecBitsel {
            rd, rs1, rs2, mask,
        } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_use(mask);
            collector.reg_def(rd);
        }
        Inst::VecDemoteLow { rd, rs, zero } => {
            collector.reg_use(rs);
            collector.reg_use(zero);
            collector.reg_def(rd);
        }
        Inst::VecPromoteLow { rd, rs } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecHAddW { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecCvtRZ { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecCvtIntToFloat { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecWiden { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecFAluRRR { rd, rs1, rs2, .. } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_def(rd);
        }
        Inst::VecFAluRR { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecFma {
            rd, rs1, rs2, rs3, ..
        } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
            collector.reg_use(rs3);
            collector.reg_def(rd);
        }
        Inst::VecInsGpr {
            rd, vec, val, ..
        } => {
            collector.reg_use(vec);
            collector.reg_use(val);
            collector.reg_def(rd);
        }
        Inst::VecPickGpr { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecReplGpr { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecReplLane { rd, rs, .. } => {
            collector.reg_use(rs);
            collector.reg_def(rd);
        }
        Inst::VecLoad { rd, from, .. } => {
            from.get_operands(collector);
            collector.reg_def(rd);
        }
        Inst::VecStore { to, src, .. } => {
            to.get_operands(collector);
            collector.reg_use(src);
        }
        Inst::VecLoadX {
            rd, base, index, ..
        } => {
            collector.reg_use(base);
            collector.reg_use(index);
            collector.reg_def(rd);
        }
        Inst::VecStoreX {
            base, index, src, ..
        } => {
            collector.reg_use(base);
            collector.reg_use(index);
            collector.reg_use(src);
        }
        Inst::VecLoadRepl { rd, from, .. } => {
            from.get_operands(collector);
            collector.reg_def(rd);
        }
        Inst::VecStoreLane { to, src, .. } => {
            to.get_operands(collector);
            collector.reg_use(src);
        }
        Inst::VecConst { rd, .. } => collector.reg_def(rd),
        Inst::VecFCmp {
            rd, rs1, rs2, ..
        } => {
            collector.reg_use(rs1);
            collector.reg_use(rs2);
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
            regalloc2::RegClass::Float => I8X16,
            regalloc2::RegClass::Vector => I8X16,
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
        matches!(
            self,
            Inst::Load { .. }
                | Inst::Store { .. }
                | Inst::VecLoad { .. }
                | Inst::VecStore { .. }
                | Inst::VecLoadX { .. }
                | Inst::VecStoreX { .. }
                | Inst::VecLoadRepl { .. }
                | Inst::VecStoreLane { .. }
        )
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
            I8X16 | I16X8 | I32X4 | I64X2 | F32X4 | F64X2 => {
                // The LSX vector registers alias the floating-point registers
                // (an FPR is the low 64 bits of the corresponding vector
                // register), so both use the same register class.
                Ok((&[RegClass::Float], core::slice::from_ref(ty)))
            }
            _ if ty.is_vector() => Err(CodegenError::Unsupported(
                "LoongArch64 LSX does not support this vector type".into(),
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
            Inst::AtomicLoad { rd, ty, p } => {
                write!(out, "atomic_load.{ty} {},({})", wr(*rd), r(*p)).unwrap()
            }
            Inst::AtomicStore { src, ty, p } => {
                write!(out, "atomic_store.{ty} {},({})", r(*src), r(*p)).unwrap()
            }
            Inst::AtomicRmwLoop {
                op, dst, ty, p, x, ..
            } => write!(
                out,
                "atomic_rmw.{ty} {op:?} {},({}),{}",
                wr(*dst),
                r(*p),
                r(*x)
            )
            .unwrap(),
            Inst::AtomicRmwAm { op, dst, ty, p, x } => write!(
                out,
                "atomic_rmw_am.{ty} {op:?} {},({}),{}",
                wr(*dst),
                r(*p),
                r(*x)
            )
            .unwrap(),
            Inst::AtomicCasAm {
                dst,
                ty,
                p,
                expected,
                new,
            } => write!(
                out,
                "atomic_cas_am.{ty} {},({}),{},{}",
                wr(*dst),
                r(*p),
                r(*expected),
                r(*new)
            )
            .unwrap(),
            Inst::AtomicCas {
                dst,
                ty,
                p,
                expected,
                new,
                ..
            } => write!(
                out,
                "atomic_cas.{ty} {},({}),{},{}",
                wr(*dst),
                r(*p),
                r(*expected),
                r(*new)
            )
            .unwrap(),
            Inst::Ebreak => write!(out, "break").unwrap(),
            Inst::Udf { trap_code } => write!(out, "udf {trap_code:?}").unwrap(),
            Inst::StackLimitJump { limit, handler } => {
                write!(out, "bgeu $sp,{},$ok ; b {:?} ; $ok:", r(*limit), handler).unwrap()
            }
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
            Inst::VecAluRRR {
                op,
                lane,
                rd,
                rs1,
                rs2,
            } => write!(
                out,
                "v{:?}.{:?} {},{},{}",
                op,
                lane,
                wr(*rd),
                r(*rs1),
                r(*rs2)
            )
            .unwrap(),
            Inst::VecAluRR { op, lane, rd, rs } => {
                write!(out, "v{:?}.{:?} {},{}", op, lane, wr(*rd), r(*rs)).unwrap()
            }
            Inst::VecAluRRImm {
                op,
                lane,
                rd,
                rs,
                imm,
            } => write!(
                out,
                "v{:?}i.{:?} {},{},{}",
                op,
                lane,
                wr(*rd),
                r(*rs),
                imm
            )
            .unwrap(),
            Inst::VecLaneImm {
                op,
                lane,
                rd,
                rs,
                imm,
            } => write!(
                out,
                "v{:?}.{:?} {},{},{}",
                op,
                lane,
                wr(*rd),
                r(*rs),
                imm
            )
            .unwrap(),
            Inst::VecShufB {
                rd, rs1, rs2, mask,
            } => write!(
                out,
                "vshuf.b {},{},{},{}",
                wr(*rd),
                r(*rs1),
                r(*rs2),
                r(*mask)
            )
            .unwrap(),
            Inst::VecBitsel {
                rd, rs1, rs2, mask,
            } => write!(
                out,
                "vbitsel.v {},{},{},{}",
                wr(*rd),
                r(*rs1),
                r(*rs2),
                r(*mask)
            )
            .unwrap(),
            Inst::VecDemoteLow { rd, rs, zero } => {
                write!(out, "vfcvt.s.d {},{},{}", wr(*rd), r(*zero), r(*rs)).unwrap()
            }
            Inst::VecPromoteLow { rd, rs } => {
                write!(out, "vfcvtl.d.s {},{}", wr(*rd), r(*rs)).unwrap()
            }
            Inst::VecHAddW {
                rd,
                rs,
                lane,
                signed,
            } => write!(
                out,
                "vhaddw{}.{:?} {},{},{}",
                if *signed { "" } else { "u" },
                lane,
                wr(*rd),
                r(*rs),
                r(*rs)
            )
            .unwrap(),
            Inst::VecCvtRZ {
                rd,
                rs,
                to,
                from,
                signed,
            } => write!(
                out,
                "vftintrz{:?}.{:?}.{:?} {},{}",
                if *signed { "" } else { "u" },
                to,
                from,
                wr(*rd),
                r(*rs)
            )
            .unwrap(),
            Inst::VecCvtIntToFloat {
                rd,
                rs,
                to,
                from,
                signed,
            } => write!(
                out,
                "vffint.{:?}.{:?}{} {},{}",
                to,
                from,
                if *signed { "" } else { "u" },
                wr(*rd),
                r(*rs)
            )
            .unwrap(),
            Inst::VecWiden {
                rd,
                rs,
                lane,
                high,
                signed,
            } => write!(
                out,
                "v{:?}{}.{:?} {},{}",
                if *high { "ext" } else { "sllwil" },
                if *signed { "" } else { "u" },
                lane,
                wr(*rd),
                r(*rs)
            )
            .unwrap(),
            Inst::VecFAluRRR {
                op,
                lane,
                rd,
                rs1,
                rs2,
            } => write!(
                out,
                "vf{:?}.{:?} {},{},{}",
                op,
                lane,
                wr(*rd),
                r(*rs1),
                r(*rs2)
            )
            .unwrap(),
            Inst::VecFAluRR { op, lane, rd, rs } => {
                write!(out, "vf{:?}.{:?} {},{}", op, lane, wr(*rd), r(*rs)).unwrap()
            }
            Inst::VecFma {
                lane,
                rd,
                rs1,
                rs2,
                rs3,
            } => write!(
                out,
                "vfmadd.{:?} {},{},{},{}",
                lane,
                wr(*rd),
                r(*rs1),
                r(*rs2),
                r(*rs3)
            )
            .unwrap(),
            Inst::VecInsGpr {
                rd,
                vec,
                val,
                lane,
                idx,
            } => write!(
                out,
                "vinsgr2vr.{:?} {},{},{},{}",
                lane,
                wr(*rd),
                r(*vec),
                r(*val),
                idx
            )
            .unwrap(),
            Inst::VecPickGpr {
                rd,
                rs,
                lane,
                signed,
                idx,
            } => write!(
                out,
                "vpickve2gr.{:?}{} {},{},{}",
                lane,
                if *signed { "" } else { "u" },
                wr(*rd),
                r(*rs),
                idx
            )
            .unwrap(),
            Inst::VecReplGpr { rd, rs, lane } => {
                write!(out, "vreplgr2vr.{:?} {},{}", lane, wr(*rd), r(*rs)).unwrap()
            }
            Inst::VecReplLane { rd, rs, lane, idx } => write!(
                out,
                "vreplvei.{:?} {},{},{}",
                lane,
                wr(*rd),
                r(*rs),
                idx
            )
            .unwrap(),
            Inst::VecLoad { rd, from, .. } => {
                write!(out, "vld {},{}", wr(*rd), from).unwrap()
            }
            Inst::VecStore { to, src, .. } => {
                write!(out, "vst {},{}", r(*src), to).unwrap()
            }
            Inst::VecLoadX {
                rd, base, index, ..
            } => write!(out, "vldx {},{},{}", wr(*rd), r(*base), r(*index)).unwrap(),
            Inst::VecStoreX {
                base, index, src, ..
            } => write!(out, "vstx {},{},{}", r(*src), r(*base), r(*index)).unwrap(),
            Inst::VecLoadRepl { rd, lane, from, .. } => {
                write!(out, "vldrepl.{:?} {},{}", lane, wr(*rd), from).unwrap()
            }
            Inst::VecStoreLane {
                to,
                src,
                lane,
                idx,
                ..
            } => write!(out, "vstelm.{:?} {},{},{},", lane, r(*src), to, idx).unwrap(),
            Inst::VecConst { rd, constant } => {
                write!(out, "vconst.const {} [{}]", wr(*rd), constant.as_u32()).unwrap()
            }
            Inst::VecFCmp {
                cond,
                lane,
                rd,
                rs1,
                rs2,
            } => write!(
                out,
                "vfcmp.{:?}.{:?} {},{},{}",
                cond,
                lane,
                wr(*rd),
                r(*rs1),
                r(*rs2)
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

