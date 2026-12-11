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

    // The LA64 v1.1 atomic extensions.  They are all optional: some
    // implementations (e.g. the Loongson 3A5000) raise an illegal instruction
    // exception when they are executed, so they default to off.  Native JIT
    // compilation enables them from CPUCFG, while ahead-of-time compilation
    // needs an explicit `-C cranelift-has-<name>` setting.
    let _has_lam_bh = setting.add_bool(
        "has_lam_bh",
        "Has the LAM_BH atomic extension?",
        "LAM_BH: byte and halfword amswap/amadd instructions (LA64 v1.1)",
        false,
    );

    let _has_lamcas = setting.add_bool(
        "has_lamcas",
        "Has the LAMCAS atomic extension?",
        "LAMCAS: amcas byte/halfword/word/doubleword compare-and-swap (LA64 v1.1)",
        false,
    );

    let _has_scq = setting.add_bool(
        "has_scq",
        "Has the SCQ atomic extension?",
        "SCQ: 128-bit sc.q store-conditional instruction (LA64 v1.1)",
        false,
    );

    TargetIsa::new("loongarch64", setting.build())
}
