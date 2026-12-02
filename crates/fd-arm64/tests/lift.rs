//! Integration tests for the AArch64 decoder, formatter, and IR lifter.

use fd_arm64::decode::{Cond, decode};
use fd_arm64::fmt::format_inst;
use fd_arm64::regs::{ISA, SP, X0, X1, X2, X3, X29, X30};
use fd_arm64::{AAPCS64, CodeSlice, DARWIN, LiftOptions, LiftScratch, lift, lift_with};
use fd_core::{BlockEnd, EdgeKind, FuncGraph, FuncGraphBuilder, Va};
use fd_ir::{Function, HashOracle, Interp, Memory, Op, RegId, RegState, Trace, Ty, Value, verify};

fn words(insns: &[u32]) -> Vec<u8> {
    insns.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn lift_single_block(insns: &[u32], end: BlockEnd) -> (Function, LiftScratch) {
    let bytes = words(insns);
    let base = Va(0x1000);
    let mut g = FuncGraph::new();
    let mut b = FuncGraphBuilder::new();
    b.begin(base);
    b.block(base, Va(base.0 + bytes.len() as u64), end);
    b.finish(&mut g).expect("valid graph");
    let mut func = Function::new(&ISA);
    let mut scratch = LiftScratch::new();
    let code = CodeSlice { base, bytes: &bytes };
    lift(&g, &code, &DARWIN, &mut func, &mut scratch);
    verify(&func).expect("lifted IR must verify");
    (func, scratch)
}

fn eval_regs(func: &Function, inputs: &[(RegId, u64)], mem: &mut Memory) -> (Trace, Vec<Value>) {
    let mut regs = RegState::zeroed(&ISA);
    regs.set(SP, Value::new(Ty::I64, 0x1_0000));
    for &(reg, val) in inputs {
        regs.set(reg, Value::new(Ty::I64, val));
    }
    let mut interp = Interp::new();
    let mut trace = Trace::new();
    interp.run(func, &regs, mem, &mut HashOracle::new(7), 10_000, &mut trace);
    (trace, interp.regs().to_vec())
}

fn eval_u64(func: &Function, inputs: &[(RegId, u64)], mem: &mut Memory) -> u64 {
    let (_trace, out) = eval_regs(func, inputs, mem);
    out[X0.index()].to_u64().expect("x0 defined")
}

#[test]
fn formats_canonical_arm64_aliases() {
    let cases = [
        (0xd503_201f, 0x1000, "nop"),
        (0xd503_237f, 0x1000, "pacibsp"),
        (0xd503_23ff, 0x1000, "autibsp"),
        (0xd65f_03c0, 0x1000, "ret"),
        (0xd65f_0fff, 0x1000, "retab"),
        (0xaa01_03e0, 0x1000, "mov     x0, x1"),
        (0xeb01_001f, 0x1000, "cmp     x0, x1"),
        (0x9a9f_17e0, 0x1000, "cset    x0, eq"),
        (0x9b01_7c00, 0x1000, "mul     x0, x0, x1"),
        (0x9340_7c00, 0x1000, "sxtw    x0, w0"),
        (0x5300_1c00, 0x1000, "uxtb    w0, w0"),
    ];
    for (raw, pc, expected) in cases {
        let ins = decode(raw, pc);
        let mut s = String::new();
        format_inst(&ins, &mut s);
        assert_eq!(s, expected, "raw={raw:#010x}");
    }
}

#[test]
fn lifts_and_evaluates_arithmetic_and_bitfields() {
    // add x0, x0, x1; sub x0, x0, #5; lsl x0, x0, #2; ret
    let (func, _) = lift_single_block(
        &[
            0x8b01_0000, // add x0, x0, x1
            0xd100_1400, // sub x0, x0, #5
            0xd37e_f400, // lsl x0, x0, #2 (ubfm x0, x0, #62, #61)
            0xd65f_03c0, // ret
        ],
        BlockEnd::Return,
    );
    let mut mem = Memory::new(1);
    assert_eq!(eval_u64(&func, &[(X0, 10), (X1, 7)], &mut mem), (10 + 7 - 5) << 2);
}

#[test]
fn w_register_writes_zero_extend_upper_32_bits() {
    // mov w0, #0x1234; add w0, w0, w1; ret
    let (func, _) = lift_single_block(
        &[
            0x5282_4680, // movz w0, #0x1234
            0x0b01_0000, // add w0, w0, w1
            0xd65f_03c0, // ret
        ],
        BlockEnd::Return,
    );
    let mut mem = Memory::new(1);
    let res = eval_u64(&func, &[(X0, 0xffff_ffff_0000_0000), (X1, 0xdead_beef_ffff_fffe)], &mut mem);
    assert_eq!(res, u64::from(0x1234u32.wrapping_add(0xffff_fffeu32)));
}

#[test]
fn all_16_conditions_with_cmp_and_csel_match_arm64_semantics() {
    // Test CMP x0, x1; CSET x0, <cond>; RET with both flag fusion and explicit NZCV flags.
    let pairs: &[(u64, u64)] = &[
        (0, 0),
        (5, 5),
        (5, 10),
        (10, 5),
        (u64::MAX, 0),
        (0, u64::MAX),
        (i64::MIN as u64, 1),
        (i64::MAX as u64, i64::MIN as u64),
    ];
    // Test all 14 conditional codes via CSET (CSINC x0, xzr, xzr, invert(cond))
    for cond_code in 0u8..14 {
        let cond = Cond::from_u8(cond_code);
        let enc_cond = u32::from(cond.invert() as u8);
        let cset = 0x9a9f_07e0 | (enc_cond << 12);
        let insns = [
            0xeb01_001f, // cmp x0, x1 (subs xzr, x0, x1)
            cset,        // cset x0, cond
            0xd65f_03c0, // ret
        ];
        let bytes = words(&insns);
        let base = Va(0x1000);
        let mut g = FuncGraph::new();
        let mut b = FuncGraphBuilder::new();
        b.begin(base);
        b.block(base, Va(base.0 + bytes.len() as u64), BlockEnd::Return);
        b.finish(&mut g).unwrap();
        let code = CodeSlice { base, bytes: &bytes };

        for all_flags in [false, true] {
            let mut func = Function::new(&ISA);
            let mut scratch = LiftScratch::new();
            lift_with(
                &g,
                &code,
                &AAPCS64,
                &LiftOptions { all_flags, resolver: None },
                &mut func,
                &mut scratch,
            );
            verify(&func).unwrap();

            for &(a, b_val) in pairs {
                let mut mem = Memory::new(1);
                let got = eval_u64(&func, &[(X0, a), (X1, b_val)], &mut mem);
                let (sa, sb) = (a as i64, b_val as i64);
                let (diff, overflow) = sa.overflowing_sub(sb);
                let n = diff < 0;
                let z = a == b_val;
                let c = a >= b_val;
                let v = overflow;
                let expected = match cond {
                    Cond::Eq => z,
                    Cond::Ne => !z,
                    Cond::Cs => c,
                    Cond::Cc => !c,
                    Cond::Mi => n,
                    Cond::Pl => !n,
                    Cond::Vs => v,
                    Cond::Vc => !v,
                    Cond::Hi => c && !z,
                    Cond::Ls => !c || z,
                    Cond::Ge => n == v,
                    Cond::Lt => n != v,
                    Cond::Gt => !z && (n == v),
                    Cond::Le => z || (n != v),
                    Cond::Al | Cond::Nv => true,
                };
                assert_eq!(
                    got,
                    u64::from(expected),
                    "cond={cond:?} all_flags={all_flags} a={a:#x} b={b_val:#x}"
                );
            }
        }
    }
    // AL (0xe) and NV (0xf) always select Rn in CSEL.
    for enc_cond in [0xeu32, 0xfu32] {
        // csel x0, x1, x2, al/nv
        let csel = 0x9a82_0020 | (enc_cond << 12);
        let (func, _) = lift_single_block(&[csel, 0xd65f_03c0], BlockEnd::Return);
        let mut mem = Memory::new(1);
        assert_eq!(eval_u64(&func, &[(X1, 0x1111), (X2, 0x2222)], &mut mem), 0x1111);
    }
}

#[test]
fn udiv_and_sdiv_handle_arm64_non_trapping_edge_cases() {
    let (udiv_fn, _) = lift_single_block(&[0x9ac1_0800, 0xd65f_03c0], BlockEnd::Return);
    let mut mem = Memory::new(1);
    assert_eq!(eval_u64(&udiv_fn, &[(X0, 100), (X1, 7)], &mut mem), 14);
    assert_eq!(eval_u64(&udiv_fn, &[(X0, 100), (X1, 0)], &mut mem), 0);

    let (sdiv_fn, _) = lift_single_block(&[0x9ac1_0c00, 0xd65f_03c0], BlockEnd::Return);
    assert_eq!(eval_u64(&sdiv_fn, &[(X0, (-100i64) as u64), (X1, 7)], &mut mem), (-14i64) as u64);
    assert_eq!(eval_u64(&sdiv_fn, &[(X0, 42), (X1, 0)], &mut mem), 0);
    assert_eq!(eval_u64(&sdiv_fn, &[(X0, i64::MIN as u64), (X1, u64::MAX)], &mut mem), i64::MIN as u64);
}

#[test]
fn pac_prologue_and_stp_ldp_roundtrip_stack_frame() {
    // pacibsp; stp x29, x30, [sp, #-16]!; mov x29, sp; add x0, x0, #1; ldp x29, x30, [sp], #16; retab
    let (func, _) = lift_single_block(
        &[
            0xd503_237f, // pacibsp
            0xa9bf_7bfd, // stp x29, x30, [sp, #-16]!
            0x9100_03fd, // mov x29, sp
            0x9100_0400, // add x0, x0, #1
            0xa8c1_7bfd, // ldp x29, x30, [sp], #16
            0xd65f_0fff, // retab
        ],
        BlockEnd::Return,
    );
    let mut mem = Memory::new(1);
    let (_trace, out) = eval_regs(&func, &[(X0, 41), (X29, 0xaaaa), (X30, 0xbbbb)], &mut mem);
    assert_eq!(out[X0.index()].to_u64(), Some(42));
    assert_eq!(out[SP.index()].to_u64(), Some(0x1_0000));
    assert_eq!(out[X29.index()].to_u64(), Some(0xaaaa));
    assert_eq!(out[X30.index()].to_u64(), Some(0xbbbb));
}

#[test]
fn cbz_branches_correctly() {
    let bytes = words(&[
        0xb400_0060, // cbz x0, +12 (0x100c)
        0xd280_0020, // mov x0, #1
        0xd65f_03c0, // ret
        0xd280_0040, // mov x0, #2
        0xd65f_03c0, // ret
    ]);
    let base = Va(0x1000);
    let mut g = FuncGraph::new();
    let mut b = FuncGraphBuilder::new();
    b.begin(base);
    let b0 = b.block(Va(0x1000), Va(0x1004), BlockEnd::CondJump);
    b.block(Va(0x1004), Va(0x100c), BlockEnd::Return);
    b.block(Va(0x100c), Va(0x1014), BlockEnd::Return);
    b.edge(b0, EdgeKind::CondTaken, Va(0x100c));
    b.edge(b0, EdgeKind::CondNotTaken, Va(0x1004));
    b.finish(&mut g).unwrap();

    let mut func = Function::new(&ISA);
    let mut scratch = LiftScratch::new();
    lift(&g, &CodeSlice { base, bytes: &bytes }, &DARWIN, &mut func, &mut scratch);
    verify(&func).unwrap();

    let mut mem = Memory::new(1);
    assert_eq!(eval_u64(&func, &[(X0, 0)], &mut mem), 2);
    assert_eq!(eval_u64(&func, &[(X0, 99)], &mut mem), 1);
}

#[test]
fn adds_and_adc_128bit_carry_chain() {
    // 128-bit addition: (x0, x1) + (x2, x3) -> adds x0, x0, x2; adc x1, x1, x3; ret
    let (func, _) = lift_single_block(
        &[
            0xab02_0000, // adds x0, x0, x2
            0x9a03_0021, // adc  x1, x1, x3
            0xd65f_03c0, // ret
        ],
        BlockEnd::Return,
    );
    let mut mem = Memory::new(1);
    let (_trace, out) = eval_regs(&func, &[(X0, u64::MAX), (X1, 10), (X2, 5), (X3, 20)], &mut mem);
    assert_eq!(out[X0.index()].to_u64(), Some(4));
    assert_eq!(out[X1.index()].to_u64(), Some(31));
}

#[test]
fn unlifted_instruction_emits_verified_unknown_without_panicking() {
    let (func, scratch) = lift_single_block(&[0x4e20_2800, 0xd65f_03c0], BlockEnd::Return);
    assert_eq!(scratch.unlifted().len(), 1);
    let unknown_count: usize =
        func.blocks().map(|b| func.block_insts(b).filter(|&i| func.op(i) == Op::Unknown).count()).sum();
    assert_eq!(unknown_count, 1);
}
