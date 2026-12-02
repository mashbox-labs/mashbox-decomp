//! The AArch64 (A64) register model and [`ISA`] descriptor.
//!
//! General-purpose registers `x0`..`x30` and `sp` are 64-bit roots (`wN` writes zero-extend into
//! `xN`; `xzr`/`wzr` is not a root register). Vector registers `v0`..`v7` and `v16`..`v31` are
//! 128-bit roots; `v8`..`v15` are split into callee-saved 64-bit `d8`..`d15` and caller-clobbered
//! upper 64-bit `v8_hi`..`v15_hi` so AAPCS64/Darwin ABI preservation of `d8`..`d15` is exact.

use fd_ir::{IntrinsicDesc, IsaDesc, RegClass, RegDesc, RegId, RegSet, Ty};

macro_rules! regs {
    ($($index:literal $konst:ident $name:literal $bits:literal $class:ident;)*) => {
        $(pub const $konst: RegId = RegId($index);)*
        pub static REGS: &[RegDesc] = &[$(RegDesc::new($name, $bits, RegClass::$class)),*];
    };
}

regs! {
    // 64-bit general-purpose registers x0..x30 and sp
    0  X0  "x0"  64 Gpr; 1  X1  "x1"  64 Gpr; 2  X2  "x2"  64 Gpr; 3  X3  "x3"  64 Gpr;
    4  X4  "x4"  64 Gpr; 5  X5  "x5"  64 Gpr; 6  X6  "x6"  64 Gpr; 7  X7  "x7"  64 Gpr;
    8  X8  "x8"  64 Gpr; 9  X9  "x9"  64 Gpr; 10 X10 "x10" 64 Gpr; 11 X11 "x11" 64 Gpr;
    12 X12 "x12" 64 Gpr; 13 X13 "x13" 64 Gpr; 14 X14 "x14" 64 Gpr; 15 X15 "x15" 64 Gpr;
    16 X16 "x16" 64 Gpr; 17 X17 "x17" 64 Gpr; 18 X18 "x18" 64 Gpr; 19 X19 "x19" 64 Gpr;
    20 X20 "x20" 64 Gpr; 21 X21 "x21" 64 Gpr; 22 X22 "x22" 64 Gpr; 23 X23 "x23" 64 Gpr;
    24 X24 "x24" 64 Gpr; 25 X25 "x25" 64 Gpr; 26 X26 "x26" 64 Gpr; 27 X27 "x27" 64 Gpr;
    28 X28 "x28" 64 Gpr; 29 X29 "x29" 64 Gpr; 30 X30 "x30" 64 Gpr; 31 SP  "sp"  64 Gpr;

    // PSTATE NZCV condition flags
    32 NF "nf" 1 Flag;
    33 ZF "zf" 1 Flag;
    34 CF "cf" 1 Flag;
    35 VF "vf" 1 Flag;

    // Vector/FP registers v0..v7 (128-bit volatile)
    36 V0 "v0" 128 Vector; 37 V1 "v1" 128 Vector; 38 V2 "v2" 128 Vector; 39 V3 "v3" 128 Vector;
    40 V4 "v4" 128 Vector; 41 V5 "v5" 128 Vector; 42 V6 "v6" 128 Vector; 43 V7 "v7" 128 Vector;

    // Callee-saved low 64 bits of v8..v15 (d8..d15)
    44 D8  "d8"  64 Vector; 45 D9  "d9"  64 Vector; 46 D10 "d10" 64 Vector; 47 D11 "d11" 64 Vector;
    48 D12 "d12" 64 Vector; 49 D13 "d13" 64 Vector; 50 D14 "d14" 64 Vector; 51 D15 "d15" 64 Vector;

    // Caller-clobbered upper 64 bits of v8..v15
    52 V8_HI  "v8_hi"  64 Vector; 53 V9_HI  "v9_hi"  64 Vector;
    54 V10_HI "v10_hi" 64 Vector; 55 V11_HI "v11_hi" 64 Vector;
    56 V12_HI "v12_hi" 64 Vector; 57 V13_HI "v13_hi" 64 Vector;
    58 V14_HI "v14_hi" 64 Vector; 59 V15_HI "v15_hi" 64 Vector;

    // Vector/FP registers v16..v31 (128-bit volatile)
    60 V16 "v16" 128 Vector; 61 V17 "v17" 128 Vector; 62 V18 "v18" 128 Vector; 63 V19 "v19" 128 Vector;
    64 V20 "v20" 128 Vector; 65 V21 "v21" 128 Vector; 66 V22 "v22" 128 Vector; 67 V23 "v23" 128 Vector;
    68 V24 "v24" 128 Vector; 69 V25 "v25" 128 Vector; 70 V26 "v26" 128 Vector; 71 V27 "v27" 128 Vector;
    72 V28 "v28" 128 Vector; 73 V29 "v29" 128 Vector; 74 V30 "v30" 128 Vector; 75 V31 "v31" 128 Vector;

    // Thread pointer and FP control/status registers
    76 TPIDR_EL0 "tpidr_el0" 64 Segment;
    77 FPCR      "fpcr"      32 Control;
    78 FPSR      "fpsr"      32 Control;
}

/// Every general-purpose register `x0`..`x30` plus `sp`.
pub const ALL_GPRS: [RegId; 32] = [
    X0, X1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11, X12, X13, X14, X15, X16, X17, X18, X19, X20, X21, X22,
    X23, X24, X25, X26, X27, X28, X29, X30, SP,
];

/// The four NZCV condition flags.
pub const STATUS_FLAG_SET: RegSet = RegSet::from_regs(&[NF, ZF, CF, VF]);

/// Volatile vector registers: `v0`..`v7`, `v8_hi`..`v15_hi`, `v16`..`v31`.
pub const VOLATILE_VECS: RegSet = RegSet::from_regs(&[
    V0, V1, V2, V3, V4, V5, V6, V7, V8_HI, V9_HI, V10_HI, V11_HI, V12_HI, V13_HI, V14_HI, V15_HI, V16, V17,
    V18, V19, V20, V21, V22, V23, V24, V25, V26, V27, V28, V29, V30, V31,
]);

/// Callee-saved low 64-bit vector halves `d8`..`d15`.
pub const CALLEE_SAVED_VECS: RegSet = RegSet::from_regs(&[D8, D9, D10, D11, D12, D13, D14, D15]);

/// Returns the root GPR `x0`..`x30` for register number `0..=30`, or `SP` for `31`.
#[inline]
pub const fn gpr_sp(n: u8) -> RegId {
    RegId((n & 31) as u16)
}

/// Returns the root GPR `x0`..`x30`, or `None` for `31` (`xzr`/`wzr`).
#[inline]
pub const fn gpr_zr(n: u8) -> Option<RegId> {
    let idx = n & 31;
    if idx == 31 { None } else { Some(RegId(idx as u16)) }
}

/// Low (or full 128-bit) root register for SIMD/FP register `v0`..`v31`.
#[inline]
pub const fn vec_lo(n: u8) -> RegId {
    let idx = (n & 31) as u16;
    if idx < 8 {
        RegId(V0.0 + idx)
    } else if idx < 16 {
        RegId(D8.0 + (idx - 8))
    } else {
        RegId(V16.0 + (idx - 16))
    }
}

/// Upper 64-bit root register for split registers `v8`..`v15`, else `None`.
#[inline]
pub const fn vec_hi(n: u8) -> Option<RegId> {
    let idx = (n & 31) as u16;
    if idx >= 8 && idx < 16 { Some(RegId(V8_HI.0 + (idx - 8))) } else { None }
}

// Intrinsics for system/special instructions that have clean functional shapes.
pub const INTRIN_SVC: u32 = 0;
pub const INTRIN_RBIT32: u32 = 1;
pub const INTRIN_RBIT64: u32 = 2;
pub const INTRIN_CLS32: u32 = 3;
pub const INTRIN_CLS64: u32 = 4;
pub const INTRIN_MRS: u32 = 5;
pub const INTRIN_MSR: u32 = 6;
pub const INTRIN_BARRIER: u32 = 7;

pub static INTRINSICS: &[IntrinsicDesc] = &[
    IntrinsicDesc { name: "svc", params: &[Ty::I32], results: &[], pure: false },
    IntrinsicDesc { name: "rbit32", params: &[Ty::I32], results: &[Ty::I32], pure: true },
    IntrinsicDesc { name: "rbit64", params: &[Ty::I64], results: &[Ty::I64], pure: true },
    IntrinsicDesc { name: "cls32", params: &[Ty::I32], results: &[Ty::I32], pure: true },
    IntrinsicDesc { name: "cls64", params: &[Ty::I64], results: &[Ty::I64], pure: true },
    IntrinsicDesc { name: "mrs", params: &[Ty::I32], results: &[Ty::I64], pure: false },
    IntrinsicDesc { name: "msr", params: &[Ty::I32, Ty::I64], results: &[], pure: false },
    IntrinsicDesc { name: "barrier", params: &[Ty::I32], results: &[], pure: false },
];

pub static ISA: IsaDesc = IsaDesc { name: "aarch64", ptr_bits: 64, regs: REGS, intrinsics: INTRINSICS };
