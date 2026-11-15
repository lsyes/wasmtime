//! Define the LoongArch64 ISA and its settings.

use crate::cdsl::isa::TargetIsa;
use crate::cdsl::settings::SettingGroupBuilder;

pub(crate) fn define() -> TargetIsa {
    let mut setting = SettingGroupBuilder::new("loongarch64");

    // The LoongArch64 base ISA (LA64) is the baseline that this backend
    // targets.  Floating point support is part of the base ISA (F/D), so no
    // separate flag is needed for scalar floating point.
    let _has_lsx = setting.add_bool(
        "has_lsx",
        "Has the LSX vector extension?",
        "LSX: 128-bit vector extension (LoongArch SIMD eXtension)",
        false,
    );

    let _has_lasx = setting.add_bool(
        "has_lasx",
        "Has the LASX vector extension?",
        "LASX: 256-bit vector extension",
        false,
    );

    TargetIsa::new("loongarch64", setting.build())
}
