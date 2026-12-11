//! LoongArch64 instruction encodings.
//!
//! Encoding layouts follow the LoongArch Reference Manual and are verified
//! against GNU binutils 2.47 (`opcodes/loongarch-opc.c`).

use super::*;

#[inline]
pub(crate) fn reg_enc(r: Reg) -> u32 {
    u32::from(r.to_real_reg().unwrap().hw_enc())
}

#[inline]
pub(crate) fn is_zero_reg(r: Reg) -> bool {
    r.to_real_reg().is_some_and(|r| r.hw_enc() == 0)
}

/// 3-register format: `rd, rj, rk`.
#[inline]
pub(crate) fn enc_rrr(base: u32, rd: Reg, rj: Reg, rk: Reg) -> u32 {
    base | reg_enc(rd) | (reg_enc(rj) << 5) | (reg_enc(rk) << 10)
}

/// 2-register + 12-bit signed immediate format.
#[inline]
pub(crate) fn enc_rri12(base: u32, rd: Reg, rj: Reg, imm: u32) -> u32 {
    debug_assert!(imm <= 0xfff);
    base | reg_enc(rd) | (reg_enc(rj) << 5) | (imm << 10)
}

/// 2-register + 5/6-bit immediate format (shifts, rotri).
#[inline]
pub(crate) fn enc_rr_imm(base: u32, rd: Reg, rj: Reg, imm: u32) -> u32 {
    base | reg_enc(rd) | (reg_enc(rj) << 5) | (imm << 10)
}

/// 1-register + 20-bit immediate format (lu12i.w, lu32i.d, pcaddu12i).
#[inline]
pub(crate) fn enc_ri20(base: u32, rd: Reg, imm: u32) -> u32 {
    debug_assert!(imm <= 0xf_ffff);
    base | reg_enc(rd) | (imm << 5)
}

/// Bit-field format (bstrins.d/bstrpick.d and .w variants).
#[inline]
pub(crate) fn enc_bitfield(base: u32, rd: Reg, rj: Reg, msb: u32, lsb: u32) -> u32 {
    base | reg_enc(rd) | (reg_enc(rj) << 5) | (lsb << 10) | (msb << 16)
}

/// Shift-add format (alsl.d/alsl.w).
#[inline]
pub(crate) fn enc_alsl(base: u32, rd: Reg, rj: Reg, rk: Reg, sa: u32) -> u32 {
    debug_assert!((1..=4).contains(&sa));
    base | reg_enc(rd) | (reg_enc(rj) << 5) | (reg_enc(rk) << 10) | ((sa - 1) << 15)
}

/// Two-register format (clz, ctz, revb, ...).
#[inline]
pub(crate) fn enc_rr(base: u32, rd: Reg, rj: Reg) -> u32 {
    base | reg_enc(rd) | (reg_enc(rj) << 5)
}

/// Load/store format: `rd, rj, si12`.
#[inline]
pub(crate) fn enc_load_store(base: u32, rd: Reg, rj: Reg, off: u32) -> u32 {
    debug_assert!(off <= 0xfff);
    base | reg_enc(rd) | (reg_enc(rj) << 5) | (off << 10)
}

/// Unconditional branch (`b`, B26).
#[inline]
pub(crate) fn enc_b(base: u32, offs: i64) -> u32 {
    let val = ((offs >> 2) as u32) & ((1 << 26) - 1);
    base | ((val & 0xffff) << 10) | ((val >> 16) & 0x3ff)
}

/// Unconditional branch with link (`bl`, B26).
pub(crate) const OP_BL: u32 = 0x5400_0000;
pub(crate) const OP_B: u32 = 0x5000_0000;

/// Conditional branch with two registers (B16).
#[inline]
pub(crate) fn enc_cond16(base: u32, rj: Reg, rd: Reg, offs: i64) -> u32 {
    let val = ((offs >> 2) as u32) & 0xffff;
    base | reg_enc(rd) | (reg_enc(rj) << 5) | (val << 10)
}

/// Conditional branch against zero (`beqz`/`bnez`, B21).
#[inline]
pub(crate) fn enc_cond21_zero(base: u32, rj: Reg, offs: i64) -> u32 {
    let val = ((offs >> 2) as u32) & ((1 << 21) - 1);
    base | reg_enc(rj) << 5 | ((val & 0xffff) << 10) | ((val >> 16) & 0x1f)
}

/// Conditional branch on an FCC register (`bceqz`/`bcnez`, B21).
#[inline]
pub(crate) fn enc_cond21_fcc(base: u32, fcc: u32, offs: i64) -> u32 {
    let val = ((offs >> 2) as u32) & ((1 << 21) - 1);
    base | (fcc << 5) | ((val & 0xffff) << 10) | ((val >> 16) & 0x7)
}

/// Indirect jump (`jirl`).
#[inline]
pub(crate) fn enc_jirl(rd: Reg, rj: Reg, byte_off: i32) -> u32 {
    let val = ((byte_off >> 2) as u32) & 0xffff;
    0x4c00_0000 | reg_enc(rd) | (reg_enc(rj) << 5) | (val << 10)
}

/// `ll.w`/`ll.d`/`sc.w`/`sc.d` format: `rd, rj, si14`.
#[inline]
pub(crate) fn enc_ll_sc(base: u32, rd: Reg, rj: Reg, byte_off: i32) -> u32 {
    debug_assert!(byte_off % 4 == 0 && (-(1 << 15)..(1 << 15)).contains(&byte_off));
    let imm = ((byte_off >> 2) as u32) & 0x3fff;
    base | reg_enc(rd) | (reg_enc(rj) << 5) | (imm << 10)
}

// LA64 v1.1 atomic memory operations.  `am<op> rd, rk, rj` stores `rk` (or
// computes `Mem[rj] op rk`) and returns the old value in `rd`; `amcas rd, rk,
// rj` compares `Mem[rj]` with `rk`, stores `rd` on success, and always returns
// the old value in `rd`.
pub(crate) const OP_AMSWAP_B: u32 = 0x385c_0000;
pub(crate) const OP_AMSWAP_H: u32 = 0x385c_8000;
pub(crate) const OP_AMADD_B: u32 = 0x385d_0000;
pub(crate) const OP_AMADD_H: u32 = 0x385d_8000;
pub(crate) const OP_AMCAS_B: u32 = 0x3858_0000;
pub(crate) const OP_AMCAS_H: u32 = 0x3858_8000;
pub(crate) const OP_AMCAS_W: u32 = 0x3859_0000;
pub(crate) const OP_AMCAS_D: u32 = 0x3859_8000;

pub(crate) const OP_LL_W: u32 = 0x2000_0000;
pub(crate) const OP_SC_W: u32 = 0x2100_0000;
pub(crate) const OP_LL_D: u32 = 0x2200_0000;
pub(crate) const OP_SC_D: u32 = 0x2300_0000;

/// `break` instruction.
#[inline]
pub(crate) fn enc_break(code: u32) -> u32 {
    debug_assert!(code < (1 << 15));
    0x002a_0000 | code
}

/// `dbar` instruction.
#[inline]
pub(crate) fn enc_dbar(hint: u32) -> u32 {
    0x3872_0000 | (hint << 15)
}

//=============================================================================
// LSX vector instruction formats.
//
// Vector registers are encoded exactly like integer register numbers in the
// same bit positions.

/// 3-register vector format: `vd, vj, vk`.
#[inline]
pub(crate) fn enc_vvv(base: u32, vd: u32, vj: u32, vk: u32) -> u32 {
    debug_assert!(vd < 32 && vj < 32 && vk < 32);
    base | vd | (vj << 5) | (vk << 10)
}

/// 4-register vector format: `vd, vj, vk, va`.
#[inline]
pub(crate) fn enc_vvvv(base: u32, vd: u32, vj: u32, vk: u32, va: u32) -> u32 {
    debug_assert!(vd < 32 && vj < 32 && vk < 32 && va < 32);
    base | vd | (vj << 5) | (vk << 10) | (va << 15)
}

/// 2-register vector format: `vd, vj`.
#[inline]
pub(crate) fn enc_vv(base: u32, vd: u32, vj: u32) -> u32 {
    debug_assert!(vd < 32 && vj < 32);
    base | vd | (vj << 5)
}

/// Vector register plus a small immediate at bit 10: `vd, vj, imm`.
#[inline]
pub(crate) fn enc_vv_imm(base: u32, vd: u32, vj: u32, imm: u32) -> u32 {
    debug_assert!(vd < 32 && vj < 32);
    base | vd | (vj << 5) | (imm << 10)
}

/// Vector load/store format: `vd, rj, si12`.
#[inline]
pub(crate) fn enc_vld_st(base: u32, vd: u32, rj: u32, off: u32) -> u32 {
    debug_assert!(vd < 32 && rj < 32 && off <= 0xfff);
    base | vd | (rj << 5) | (off << 10)
}

/// `vstelm.<lane>` format: `vd, rj, si8, uiN`.
#[inline]
pub(crate) fn enc_vstelm(base: u32, vd: u32, rj: u32, off: u32, idx: u32) -> u32 {
    debug_assert!(vd < 32 && rj < 32 && off <= 0xff && idx < 16);
    base | vd | (rj << 5) | (off << 10) | (idx << 18)
}

/// `vldx`/`vstx` format: `vd, rj, rk`.
#[inline]
pub(crate) fn enc_vldx_stx(base: u32, vd: u32, rj: u32, rk: u32) -> u32 {
    debug_assert!(vd < 32 && rj < 32 && rk < 32);
    base | vd | (rj << 5) | (rk << 10)
}

pub(crate) const OP_VLD: u32 = 0x2c00_0000;
pub(crate) const OP_VST: u32 = 0x2c40_0000;
pub(crate) const OP_VLDX: u32 = 0x3840_0000;
pub(crate) const OP_VSTX: u32 = 0x3844_0000;
pub(crate) const OP_VSHUF_B: u32 = 0x0d50_0000;
pub(crate) const OP_VBITSEL: u32 = 0x0d10_0000;

pub(crate) const OP_BEQ: u32 = 0x5800_0000;
pub(crate) const OP_BNE: u32 = 0x5c00_0000;
pub(crate) const OP_BLT: u32 = 0x6000_0000;
pub(crate) const OP_BGE: u32 = 0x6400_0000;
pub(crate) const OP_BLTU: u32 = 0x6800_0000;
pub(crate) const OP_BGEU: u32 = 0x6c00_0000;
pub(crate) const OP_BEQZ: u32 = 0x4000_0000;
pub(crate) const OP_BNEZ: u32 = 0x4400_0000;
pub(crate) const OP_BCEQZ: u32 = 0x4800_0000;
pub(crate) const OP_BCNEZ: u32 = 0x4800_0100;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodings_match_gnu_as() {
        // Reference words produced by GNU binutils 2.47 `as`/`objdump`.
        assert_eq!(
            enc_rrr(alu_rrr_base(AluOPRRR::AddD), x_reg(4), x_reg(5), x_reg(6)),
            0x0010_98a4
        );
        assert_eq!(
            enc_rri12(
                alu_rri12_base(AluOPRRI::AddiD),
                x_reg(4),
                x_reg(5),
                (-1i16 as u16 & 0xfff) as u32
            ),
            0x02ff_fca4
        );
        assert_eq!(
            enc_ri20(alu_imm20_base(AluOPRRImm20::Lu12iW), x_reg(4), 0x12345),
            0x1424_68a4
        );
        assert_eq!(
            enc_rr_imm(alu_rrshift_base(AluOPRRShift::SlliD), x_reg(4), x_reg(5), 3),
            0x0041_0ca4
        );
        assert_eq!(
            enc_rrr(
                fpu_rrr_base(FpuOPRRR::Fadd, F64),
                f_reg(1),
                f_reg(2),
                f_reg(3)
            ),
            0x0101_0c41
        );
        assert_eq!(
            0x0d00_0000 | reg_enc(f_reg(1)) | (reg_enc(f_reg(2)) << 5) | (reg_enc(f_reg(3)) << 10),
            0x0d00_0c41
        );
        assert_eq!(enc_b(OP_B, 0x48), 0x5000_4800);
        assert_eq!(enc_cond16(OP_BEQ, x_reg(4), x_reg(5), 0x38), 0x5800_3885);
        assert_eq!(enc_cond21_zero(OP_BEQZ, x_reg(4), 0x20), 0x4000_2080);
        assert_eq!(enc_cond21_fcc(OP_BCEQZ, 0, 0x18), 0x4800_1800);
        assert_eq!(enc_cond21_fcc(OP_BCNEZ, 1, 0x14), 0x4800_1520);
        assert_eq!(enc_jirl(link_reg(), x_reg(4), 8), 0x4c00_0881);
        assert_eq!(
            0x0c22_0000 | (reg_enc(f_reg(1)) << 5) | (reg_enc(f_reg(2)) << 10),
            0x0c22_0820
        );
        assert_eq!(0x0114_dc00 | reg_enc(x_reg(4)), 0x0114_dc04);
    }
}
