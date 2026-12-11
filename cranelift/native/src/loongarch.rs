//! LoongArch64 host feature detection.

use cranelift_codegen::settings::Configurable;

// Feature bits in CPUCFG word 2, as defined by the LoongArch reference
// manual.  These correspond to the optional LA64 v1.1 atomic extensions.
const CPUCFG2_LAM_BH: u32 = 1 << 27;
const CPUCFG2_LAMCAS: u32 = 1 << 28;
const CPUCFG2_SCQ: u32 = 1 << 30;

#[inline]
fn cpucfg(index: u32) -> u32 {
    let value: u32;
    // SAFETY: `cpucfg` is a user-mode configuration instruction and `index` is
    // a valid configuration word number.
    unsafe {
        core::arch::asm!(
            "cpucfg {value}, {index}",
            value = out(reg) value,
            index = in(reg) index,
            options(nostack)
        );
    }
    value
}

/// Enable the optional LA64 v1.1 atomic extensions that the host implements.
pub fn detect(isa_builder: &mut dyn Configurable) -> Result<(), &'static str> {
    let features = cpucfg(2);
    if features & CPUCFG2_LAM_BH != 0 {
        isa_builder.enable("has_lam_bh").unwrap();
    }
    if features & CPUCFG2_LAMCAS != 0 {
        isa_builder.enable("has_lamcas").unwrap();
    }
    if features & CPUCFG2_SCQ != 0 {
        isa_builder.enable("has_scq").unwrap();
    }
    Ok(())
}
