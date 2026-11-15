//! LoongArch64 ISA definitions: immediate constants.

use core::fmt::{Debug, Display, Formatter, Result};

/// A 12-bit immediate.
///
/// LoongArch uses 12-bit immediates for sign-extended operations (`addi.d`,
/// `slti`, loads and stores) and zero-extended operations (`andi`, `ori`,
/// `xori`).  The raw 12-bit payload is stored here; consumers pick the
/// interpretation that the instruction uses.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Imm12 {
    bits: u16,
}

impl Imm12 {
    pub(crate) const ZERO: Self = Self { bits: 0 };
    pub(crate) const ONE: Self = Self { bits: 1 };

    pub fn maybe_from_u64(val: u64) -> Option<Imm12> {
        if val <= 0xfff {
            Some(Imm12 {
                bits: val as u16 & 0xfff,
            })
        } else {
            None
        }
    }

    pub fn maybe_from_i64(val: i64) -> Option<Imm12> {
        if val >= -2048 && val <= 2047 {
            Some(Imm12 {
                bits: val as u16 & 0xfff,
            })
        } else {
            None
        }
    }

    #[inline]
    pub fn from_i16(bits: i16) -> Self {
        assert!(bits >= -2048 && bits <= 2047, "Imm12 out of range: {bits}");
        Self {
            bits: (bits & 0xfff) as u16,
        }
    }

    #[inline]
    pub fn from_u16(bits: u16) -> Self {
        assert!(bits <= 0xfff, "Imm12 out of range: {bits}");
        Self { bits }
    }

    /// The immediate interpreted as a sign-extended 12-bit value.
    #[inline]
    pub fn as_i16(self) -> i16 {
        (self.bits << 4) as i16 >> 4
    }

    /// The immediate interpreted as a zero-extended 12-bit value.
    #[inline]
    pub fn as_u16(self) -> u16 {
        self.bits
    }

    /// The raw 12-bit encoding.
    #[inline]
    pub fn bits(&self) -> u32 {
        self.bits.into()
    }
}

impl From<Imm12> for i64 {
    fn from(imm12: Imm12) -> i64 {
        imm12.as_i16().into()
    }
}

impl Display for Imm12 {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        write!(f, "{:+}", self.as_i16())
    }
}

/// A signed 20-bit immediate, used by `lu12i.w`, `lu32i.d`, `lu52i.d` and
/// `pcaddu12i`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Imm20 {
    bits: u32,
}

impl Imm20 {
    pub(crate) const ZERO: Self = Self { bits: 0 };

    pub fn maybe_from_u64(val: u64) -> Option<Imm20> {
        if val <= 0xf_ffff {
            Some(Imm20 { bits: val as u32 })
        } else {
            None
        }
    }

    pub fn maybe_from_i64(val: i64) -> Option<Imm20> {
        Self::maybe_from_i32(val as i32)
    }

    pub fn maybe_from_i32(val: i32) -> Option<Imm20> {
        if val >= -(0x7_ffff + 1) && val <= 0x7_ffff {
            Some(Imm20 {
                bits: (val as u32) & 0xf_ffff,
            })
        } else {
            None
        }
    }

    #[inline]
    pub fn from_i32(bits: i32) -> Self {
        assert!(
            (-(0x7_ffff + 1)..=0x7_ffff).contains(&bits),
            "Imm20 out of range: {bits}"
        );
        Self {
            bits: (bits as u32) & 0xf_ffff,
        }
    }

    #[inline]
    pub fn as_i32(&self) -> i32 {
        ((self.bits << 12) as i32) >> 12
    }

    /// The raw 20-bit encoding.
    #[inline]
    pub fn bits(&self) -> u32 {
        self.bits
    }
}

impl Debug for Imm20 {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        write!(f, "{}", self.as_i32())
    }
}

impl Display for Imm20 {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        write!(f, "{}", self.bits)
    }
}
