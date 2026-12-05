//! The two x86-64 calling conventions as plain data over the register roots.

use fd_ir::{AbiDesc, RegId, RegSet};

use crate::regs::*;

/// State both conventions let a callee destroy besides its own volatile registers: the status
/// flags, the upper YMM halves, the x87 / MMX data registers with their status and tag words, and
/// the AVX-512-only state. Not included, because a conforming callee leaves them alone: `df`
/// (clear at every call and return, premise P3), `mxcsr` and `fpcw` (control bits are preserved;
/// MXCSR's status bits are not modelled), the FS and GS bases.
const COMMON_CLOBBERS: RegSet =
    STATUS_FLAG_SET.union(YMM_HI_ALL).union(FPR_ALL).union(RegSet::from_regs(&[FPSW, FPTW, AVX512]));

const SYSV_INT_ARGS: [RegId; 6] = [RDI, RSI, RDX, RCX, R8, R9];
const SYSV_VEC_ARGS: [RegId; 8] = [XMM0, XMM1, XMM2, XMM3, XMM4, XMM5, XMM6, XMM7];

/// System V AMD64 (Linux, BSD, macOS).
pub static SYSV: AbiDesc = AbiDesc {
    name: "sysv",
    int_args: &SYSV_INT_ARGS,
    vec_args: &SYSV_VEC_ARGS,
    args_share_positions: false,
    int_results: &[RAX, RDX],
    vec_results: &[XMM0, XMM1],
    callee_saved: RegSet::from_regs(&[RBX, RBP, R12, R13, R14, R15]),
    sp: RSP,
    shadow_space: 0,
    red_zone: 128,
    call_clobbers: RegSet::from_regs(&[RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11])
        .union(XMM_ALL)
        .union(COMMON_CLOBBERS),
    stack_align: 16,
    return_address_bytes: 8,
    link: None,
    entry_values: &[(DF, 0)],
};

/// Windows x86 (PE32: cdecl/stdcall/thiscall baseline; stack arguments above the 4-byte return address).
pub static WIN32: AbiDesc = AbiDesc {
    name: "win32",
    int_args: &[],
    vec_args: &[],
    args_share_positions: false,
    int_results: &[RAX, RDX],
    vec_results: &[XMM0],
    callee_saved: RegSet::from_regs(&[RBX, RBP, RSI, RDI, R12, R13, R14, R15]),
    sp: RSP,
    shadow_space: 0,
    red_zone: 0,
    call_clobbers: RegSet::from_regs(&[RAX, RCX, RDX, R8, R9, R10, R11])
        .union(XMM_ALL)
        .union(COMMON_CLOBBERS),
    stack_align: 4,
    return_address_bytes: 4,
    link: None,
    entry_values: &[(DF, 0)],
};

/// Windows x64.
pub static WIN64: AbiDesc = AbiDesc {
    name: "win64",
    int_args: &[RCX, RDX, R8, R9],
    vec_args: &[XMM0, XMM1, XMM2, XMM3],
    args_share_positions: true,
    int_results: &[RAX],
    vec_results: &[XMM0],
    callee_saved: RegSet::from_regs(&[
        RBX, RBP, RSI, RDI, R12, R13, R14, R15, XMM6, XMM7, XMM8, XMM9, XMM10, XMM11, XMM12, XMM13, XMM14,
        XMM15,
    ]),
    sp: RSP,
    shadow_space: 32,
    red_zone: 0,
    call_clobbers: RegSet::from_regs(&[RAX, RCX, RDX, R8, R9, R10, R11, XMM0, XMM1, XMM2, XMM3, XMM4, XMM5])
        .union(COMMON_CLOBBERS),
    stack_align: 16,
    return_address_bytes: 8,
    link: None,
    entry_values: &[(DF, 0)],
};

/// The write and clobber sets of a call to a callee nothing is known about.
///
/// The writes are the ABI's result registers plus the rest of the state a result can be returned
/// in: the upper halves of the vector result registers (a 256-bit vector), and the x87 data
/// registers with the status and tag words (`long double`, returned in `st(0)` by System V and
/// by mingw on Windows). Everything else the ABI lets a callee change is clobbered (premise P1).
pub const fn call_sets(abi: &AbiDesc) -> (RegSet, RegSet) {
    let mut writes = abi.call_results().union(FPR_ALL).union(RegSet::from_regs(&[FPSW, FPTW]));
    let mut i = 0;
    while i < abi.vec_results.len() {
        let reg = abi.vec_results[i];
        if reg.0 >= XMM0.0 && reg.0 < XMM0.0 + 16 {
            writes = writes.union(RegSet::from_regs(&[ymm_hi((reg.0 - XMM0.0) as u32)]));
        }
        i += 1;
    }
    let writes = writes.intersection(abi.call_clobbers);
    (writes, abi.call_clobbers.difference(writes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clobbers_and_callee_saved_are_disjoint() {
        for abi in [&SYSV, &WIN64] {
            assert!(abi.call_clobbers.intersection(abi.callee_saved).is_empty(), "{}", abi.name);
            assert!(!abi.call_clobbers.contains(abi.sp) && !abi.callee_saved.contains(abi.sp));
            // Every general-purpose register is either volatile, preserved or the stack pointer.
            for reg in ALL_GPRS {
                let known = abi.call_clobbers.contains(reg) || abi.callee_saved.contains(reg) || reg == RSP;
                assert!(known, "{} {reg:?}", abi.name);
            }
            assert!(abi.int_args.iter().chain(abi.vec_args).all(|&r| abi.call_clobbers.contains(r)));
            assert!(abi.int_results.iter().chain(abi.vec_results).all(|&r| abi.call_clobbers.contains(r)));
            assert!(STATUS_FLAG_SET.is_subset(&abi.call_clobbers) && !abi.call_clobbers.contains(DF));
            assert!(YMM_HI_ALL.is_subset(&abi.call_clobbers));
            assert_eq!(abi.return_address_bytes, 8);
        }
    }

    #[test]
    fn unknown_callees_write_their_results_and_clobber_the_rest() {
        let (writes, clobbers) = call_sets(&SYSV);
        let results = RegSet::from_regs(&[RAX, RDX, XMM0, XMM1, ymm_hi(0), ymm_hi(1), FPSW, FPTW]);
        assert_eq!(writes, results.union(FPR_ALL));
        assert!(clobbers.contains(RCX) && clobbers.contains(XMM2) && clobbers.contains(ymm_hi(2)));
        assert!(clobbers.contains(ZF) && !clobbers.contains(RAX) && !clobbers.contains(RBX));
        assert_eq!(writes.union(clobbers), SYSV.call_clobbers);
        assert!(writes.intersection(clobbers).is_empty());
        let (writes, clobbers) = call_sets(&WIN64);
        assert_eq!(writes, RegSet::from_regs(&[RAX, XMM0, ymm_hi(0), FPSW, FPTW]).union(FPR_ALL));
        assert!(clobbers.contains(RDX) && clobbers.contains(R11) && !clobbers.contains(RSI));
        assert_eq!(writes.union(clobbers), WIN64.call_clobbers);
    }

    #[test]
    fn the_two_conventions() {
        assert_eq!((SYSV.red_zone, SYSV.shadow_space), (128, 0));
        assert_eq!((WIN64.red_zone, WIN64.shadow_space), (0, 32));
        assert!(WIN64.args_share_positions && !SYSV.args_share_positions);
        assert!(WIN64.callee_saved.contains(XMM6) && WIN64.callee_saved.contains(XMM15));
        assert!(WIN64.call_clobbers.contains(XMM5) && !WIN64.call_clobbers.contains(XMM6));
        assert!(WIN64.callee_saved.contains(RSI) && SYSV.call_clobbers.contains(RSI));
        let mut reads = Vec::new();
        SYSV.call_reads(&mut reads);
        assert_eq!(reads.len(), 6 + 8 + 1);
        WIN64.return_reads(&mut reads);
        assert_eq!(reads.len(), 1 + 1 + 18 + 1);
    }
}
