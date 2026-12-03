use std::collections::HashSet;
use std::process::Command;

use fd_ir::test_isa::{ISA, R0, R1, R2, SP};
use fd_ir::{Builder, Form, Function, Inst, IntCC, RegId, Ty, Va};

use crate::cff::detect_cff;
use crate::hashes::resolve_hashes;
use crate::mba::detect_mba;
use crate::opaque::detect_opaque_branches;
use crate::strings::{detect_strings, validate_clean_ascii};
use crate::{
    API_NAMES, DeobfOptions, DeobfReport, analyze_function, hash_crc32, hash_djb2, hash_fnv1a_32,
    hash_ror13, hash_ror13_lower, hash_ror13_upper, hash_sdbm, lookup_api_hash,
};

fn new_ssa_func() -> Function {
    let mut f = Function::new(&ISA);
    f.form = Form::Ssa;
    f
}

fn entry_arg(b: &mut Builder<'_>, ty: Ty, reg: RegId) -> Inst {
    let r = b.entry_reg(reg);
    b.zext_or_trunc(ty, r)
}

// =========================================================================
// 1. MBA Simplifier Tests
// =========================================================================

#[test]
fn mba_all_core_patterns_verified_across_widths() {
    for (bits, ty) in [(8, Ty::I8), (16, Ty::I16), (32, Ty::I32), (64, Ty::I64)] {
        // 1a. (x ^ y) + 2*(x & y) via shl 1 -> x + y
        {
            let mut f = new_ssa_func();
            let mut b = Builder::new(&mut f);
            let bb = b.new_block();
            b.switch_to(bb);
            b.set_va(Va(0x1000));
            let x = entry_arg(&mut b, ty, R1);
            let y = entry_arg(&mut b, ty, R2);
            let xor = b.xor(x, y);
            let and = b.and(x, y);
            let one = b.iconst(ty, 1);
            let shl = b.shl(and, one);
            let res = b.add(xor, shl);
            let r64 = b.zext_or_trunc(Ty::I64, res);
            b.ret(&[R0], &[r64]);

            let rewrites = detect_mba(&f, true);
            assert_eq!(rewrites.len(), 1, "width {bits} (x^y)+((x&y)<<1)");
            assert_eq!(rewrites[0].pattern, "(x ^ y) + 2*(x & y) -> x + y");
            assert!(rewrites[0].verified);
            assert!(rewrites[0].test_vectors >= 64);
        }

        // 1b. ((x & y) + (x & y)) + (x ^ y) (commuted + add x, x) -> x + y
        {
            let mut f = new_ssa_func();
            let mut b = Builder::new(&mut f);
            let bb = b.new_block();
            b.switch_to(bb);
            let x = entry_arg(&mut b, ty, R1);
            let y = entry_arg(&mut b, ty, R2);
            let xor = b.xor(y, x);
            let and = b.and(x, y);
            let mul2 = b.add(and, and);
            let res = b.add(mul2, xor);
            let r64 = b.zext_or_trunc(Ty::I64, res);
            b.ret(&[R0], &[r64]);

            let rewrites = detect_mba(&f, true);
            assert_eq!(rewrites.len(), 1, "width {bits} commuted add-self");
            assert_eq!(rewrites[0].pattern, "(x ^ y) + 2*(x & y) -> x + y");
            assert!(rewrites[0].verified);
        }

        // 2. (x | y) + (x & y) -> x + y
        {
            let mut f = new_ssa_func();
            let mut b = Builder::new(&mut f);
            let bb = b.new_block();
            b.switch_to(bb);
            let x = entry_arg(&mut b, ty, R1);
            let y = entry_arg(&mut b, ty, R2);
            let or = b.or(x, y);
            let and = b.and(y, x);
            let res = b.add(or, and);
            let r64 = b.zext_or_trunc(Ty::I64, res);
            b.ret(&[R0], &[r64]);

            let rewrites = detect_mba(&f, true);
            assert_eq!(rewrites.len(), 1, "width {bits} (x|y)+(x&y)");
            assert_eq!(rewrites[0].pattern, "(x | y) + (x & y) -> x + y");
            assert!(rewrites[0].verified);
        }

        // 3. (x | y) - (x & y) -> x ^ y
        {
            let mut f = new_ssa_func();
            let mut b = Builder::new(&mut f);
            let bb = b.new_block();
            b.switch_to(bb);
            let x = entry_arg(&mut b, ty, R1);
            let y = entry_arg(&mut b, ty, R2);
            let or = b.or(x, y);
            let and = b.and(x, y);
            let res = b.sub(or, and);
            let r64 = b.zext_or_trunc(Ty::I64, res);
            b.ret(&[R0], &[r64]);

            let rewrites = detect_mba(&f, true);
            assert_eq!(rewrites.len(), 1, "width {bits} (x|y)-(x&y)");
            assert_eq!(rewrites[0].pattern, "(x | y) - (x & y) -> x ^ y");
            assert!(rewrites[0].verified);
        }

        // 4. (x + y) - 2*(x & y) via mul 2 -> x ^ y
        {
            let mut f = new_ssa_func();
            let mut b = Builder::new(&mut f);
            let bb = b.new_block();
            b.switch_to(bb);
            let x = entry_arg(&mut b, ty, R1);
            let y = entry_arg(&mut b, ty, R2);
            let sum = b.add(x, y);
            let and = b.and(x, y);
            let two = b.iconst(ty, 2);
            let m2 = b.mul(and, two);
            let res = b.sub(sum, m2);
            let r64 = b.zext_or_trunc(Ty::I64, res);
            b.ret(&[R0], &[r64]);

            let rewrites = detect_mba(&f, true);
            assert_eq!(rewrites.len(), 1, "width {bits} (x+y)-2*(x&y)");
            assert_eq!(rewrites[0].pattern, "(x + y) - 2*(x & y) -> x ^ y");
            assert!(rewrites[0].verified);
        }

        // 5. (x ^ y) - 2*(~x & y) -> x - y
        {
            let mut f = new_ssa_func();
            let mut b = Builder::new(&mut f);
            let bb = b.new_block();
            b.switch_to(bb);
            let x = entry_arg(&mut b, ty, R1);
            let y = entry_arg(&mut b, ty, R2);
            let xor = b.xor(x, y);
            let nx = b.not(x);
            let and = b.and(nx, y);
            let one = b.iconst(ty, 1);
            let m2 = b.shl(and, one);
            let res = b.sub(xor, m2);
            let r64 = b.zext_or_trunc(Ty::I64, res);
            b.ret(&[R0], &[r64]);

            let rewrites = detect_mba(&f, true);
            assert_eq!(rewrites.len(), 1, "width {bits} (x^y)-2*(~x&y)");
            assert_eq!(rewrites[0].pattern, "(x ^ y) - 2*(~x & y) -> x - y");
            assert!(rewrites[0].verified);
        }

        // 6. ~(~x | ~y) -> x & y (De Morgan)
        {
            let mut f = new_ssa_func();
            let mut b = Builder::new(&mut f);
            let bb = b.new_block();
            b.switch_to(bb);
            let x = entry_arg(&mut b, ty, R1);
            let y = entry_arg(&mut b, ty, R2);
            let nx = b.not(x);
            let ny = b.not(y);
            let or = b.or(nx, ny);
            let res = b.not(or);
            let r64 = b.zext_or_trunc(Ty::I64, res);
            b.ret(&[R0], &[r64]);

            let rewrites = detect_mba(&f, true);
            assert_eq!(rewrites.len(), 1, "width {bits} ~(~x|~y)");
            assert_eq!(rewrites[0].pattern, "~(~x | ~y) -> x & y");
            assert!(rewrites[0].verified);
        }

        // 7. ~(~x & ~y) -> x | y (De Morgan via xor -1)
        {
            let mut f = new_ssa_func();
            let mut b = Builder::new(&mut f);
            let bb = b.new_block();
            b.switch_to(bb);
            let x = entry_arg(&mut b, ty, R1);
            let y = entry_arg(&mut b, ty, R2);
            let all_ones = b.iconst(ty, u64::MAX);
            let nx = b.xor(x, all_ones);
            let ny = b.xor(y, all_ones);
            let and = b.and(nx, ny);
            let res = b.xor(and, all_ones);
            let r64 = b.zext_or_trunc(Ty::I64, res);
            b.ret(&[R0], &[r64]);

            let rewrites = detect_mba(&f, true);
            assert_eq!(rewrites.len(), 1, "width {bits} ~(~x&~y)");
            assert_eq!(rewrites[0].pattern, "~(~x & ~y) -> x | y");
            assert!(rewrites[0].verified);
        }

        // 8. (x | y) - y -> x & ~y
        {
            let mut f = new_ssa_func();
            let mut b = Builder::new(&mut f);
            let bb = b.new_block();
            b.switch_to(bb);
            let x = entry_arg(&mut b, ty, R1);
            let y = entry_arg(&mut b, ty, R2);
            let or = b.or(x, y);
            let res = b.sub(or, y);
            let r64 = b.zext_or_trunc(Ty::I64, res);
            b.ret(&[R0], &[r64]);

            let rewrites = detect_mba(&f, true);
            assert_eq!(rewrites.len(), 1, "width {bits} (x|y)-y");
            assert_eq!(rewrites[0].pattern, "(x | y) - y -> x & ~y");
            assert!(rewrites[0].verified);
        }
    }
}

#[test]
fn mba_rejects_non_mba_expression() {
    let mut f = new_ssa_func();
    let mut b = Builder::new(&mut f);
    let bb = b.new_block();
    b.switch_to(bb);
    let x = entry_arg(&mut b, Ty::I32, R1);
    let y = entry_arg(&mut b, Ty::I32, R2);
    // (x ^ y) + (x & y) is NOT x + y (missing factor of 2).
    let xor = b.xor(x, y);
    let and = b.and(x, y);
    let res = b.add(xor, and);
    let r64 = b.zext_or_trunc(Ty::I64, res);
    b.ret(&[R0], &[r64]);

    let rewrites = detect_mba(&f, true);
    assert!(rewrites.is_empty());
}

// =========================================================================
// 2. Opaque Predicate Tests
// =========================================================================

fn build_branch_func(build_cond: impl FnOnce(&mut Builder<'_>, Inst) -> Inst) -> Function {
    let mut f = new_ssa_func();
    let mut b = Builder::new(&mut f);
    let entry = b.new_block();
    let t_blk = b.new_block();
    let f_blk = b.new_block();

    b.switch_to(entry);
    b.set_va(Va(0x2000));
    let x = entry_arg(&mut b, Ty::I32, R1);
    let cond = build_cond(&mut b, x);
    b.branch(cond, t_blk, f_blk);

    b.switch_to(t_blk);
    let c1 = b.iconst(Ty::I64, 1);
    b.ret(&[R0], &[c1]);

    b.switch_to(f_blk);
    let c0 = b.iconst(Ty::I64, 0);
    b.ret(&[R0], &[c0]);

    f
}

#[test]
fn opaque_predicates_proven_and_verified() {
    // 1. (x * (x + 1)) & 1 == 0 -> always true
    let f1 = build_branch_func(|b, x| {
        let one = b.iconst(Ty::I32, 1);
        let zero = b.iconst(Ty::I32, 0);
        let xp1 = b.add(x, one);
        let prod = b.mul(x, xp1);
        let lsb = b.and(prod, one);
        b.icmp(IntCC::Eq, lsb, zero)
    });
    let r1 = detect_opaque_branches(&f1, true);
    assert_eq!(r1.len(), 1);
    assert!(r1[0].always_taken);
    assert!(r1[0].verified);

    // 2. (x * (x - 1)) & 1 == 0 -> always true
    let f2 = build_branch_func(|b, x| {
        let one = b.iconst(Ty::I32, 1);
        let zero = b.iconst(Ty::I32, 0);
        let xm1 = b.sub(x, one);
        let prod = b.mul(x, xm1);
        let lsb = b.and(prod, one);
        b.icmp(IntCC::Eq, lsb, zero)
    });
    let r2 = detect_opaque_branches(&f2, true);
    assert_eq!(r2.len(), 1);
    assert!(r2[0].always_taken);
    assert!(r2[0].verified);

    // 3. ((x * x) + x) & 1 == 0 -> always true
    let f3 = build_branch_func(|b, x| {
        let one = b.iconst(Ty::I32, 1);
        let zero = b.iconst(Ty::I32, 0);
        let sq = b.mul(x, x);
        let sum = b.add(sq, x);
        let lsb = b.and(sum, one);
        b.icmp(IntCC::Eq, lsb, zero)
    });
    let r3 = detect_opaque_branches(&f3, true);
    assert_eq!(r3.len(), 1);
    assert!(r3[0].always_taken);
    assert!(r3[0].verified);

    // 4. (x | ~x) == -1 -> always true
    let f4 = build_branch_func(|b, x| {
        let nx = b.not(x);
        let or = b.or(x, nx);
        let neg1 = b.iconst(Ty::I32, 0xFFFF_FFFF);
        b.icmp(IntCC::Eq, or, neg1)
    });
    let r4 = detect_opaque_branches(&f4, true);
    assert_eq!(r4.len(), 1);
    assert!(r4[0].always_taken);
    assert!(r4[0].verified);

    // 5. (x & ~x) == 0 -> always true
    let f5 = build_branch_func(|b, x| {
        let nx = b.not(x);
        let and = b.and(x, nx);
        let zero = b.iconst(Ty::I32, 0);
        b.icmp(IntCC::Eq, and, zero)
    });
    let r5 = detect_opaque_branches(&f5, true);
    assert_eq!(r5.len(), 1);
    assert!(r5[0].always_taken);
    assert!(r5[0].verified);

    // 6. (x ^ x) == 0 -> always true
    let f6 = build_branch_func(|b, x| {
        let xr = b.xor(x, x);
        let zero = b.iconst(Ty::I32, 0);
        b.icmp(IntCC::Eq, xr, zero)
    });
    let r6 = detect_opaque_branches(&f6, true);
    assert_eq!(r6.len(), 1);
    assert!(r6[0].always_taken);
    assert!(r6[0].verified);

    // 7. (x | 1) != 0 -> always true; (x | 1) == 0 -> always false
    let f7 = build_branch_func(|b, x| {
        let one = b.iconst(Ty::I32, 1);
        let zero = b.iconst(Ty::I32, 0);
        let or1 = b.or(x, one);
        b.icmp(IntCC::Ne, or1, zero)
    });
    let r7 = detect_opaque_branches(&f7, true);
    assert_eq!(r7.len(), 1);
    assert!(r7[0].always_taken);
    assert!(r7[0].verified);

    let f8 = build_branch_func(|b, x| {
        let one = b.iconst(Ty::I32, 1);
        let zero = b.iconst(Ty::I32, 0);
        let or1 = b.or(x, one);
        b.icmp(IntCC::Eq, or1, zero)
    });
    let r8 = detect_opaque_branches(&f8, true);
    assert_eq!(r8.len(), 1);
    assert!(!r8[0].always_taken);
    assert!(r8[0].verified);
}

#[test]
fn opaque_no_false_positive_on_ordinary_magic_check() {
    // x == 0x12345678 evaluates to false on every random vector, but is NOT an opaque predicate!
    let f = build_branch_func(|b, x| {
        let magic = b.iconst(Ty::I32, 0x1234_5678);
        b.icmp(IntCC::Eq, x, magic)
    });
    let r = detect_opaque_branches(&f, true);
    assert!(r.is_empty(), "must not falsely flag ordinary data-dependent check x == 0x12345678");
}

// =========================================================================
// 3. Control-Flow Flattening (CFF) Tests
// =========================================================================

#[test]
fn cff_switch_dispatcher_proven() {
    let mut f = new_ssa_func();
    let mut b = Builder::new(&mut f);
    let entry = b.new_block();
    let disp = b.new_block();
    let c0 = b.new_block();
    let c1 = b.new_block();
    let c2 = b.new_block();
    let c3 = b.new_block();
    let c4 = b.new_block();
    let exit = b.new_block();

    let state = b.param(disp, Ty::I32);
    let acc = b.param(disp, Ty::I64);

    b.switch_to(entry);
    b.set_va(Va(0x3000));
    let init_s = b.iconst(Ty::I32, 0x10);
    let init_a = b.entry_reg(R1);
    b.jump_args(disp, &[init_s, init_a]);

    b.switch_to(disp);
    b.set_va(Va(0x3010));
    b.switch(state, &[(0x10, c0), (0x20, c1), (0x30, c2), (0x40, c3), (0x50, c4)], exit);

    let transitions = [
        (c0, 0x20u64, 1u64),
        (c1, 0x30, 2),
        (c2, 0x40, 3),
        (c3, 0x50, 4),
        (c4, 0x99, 5),
    ];
    for (blk, next_state, delta) in transitions {
        b.switch_to(blk);
        let ns = b.iconst(Ty::I32, next_state);
        let d = b.iconst(Ty::I64, delta);
        let na = b.add(acc, d);
        b.jump_args(disp, &[ns, na]);
    }

    b.switch_to(exit);
    b.ret(&[R0], &[acc]);

    let info = detect_cff(&f).expect("CFF dispatcher must be detected");
    assert!(info.detected);
    assert_eq!(info.dispatcher_block, disp.index());
    assert_eq!(info.dispatcher_va, Some(0x3010));
    assert!(info.in_degree >= 5);
    assert!(info.case_count >= 5);
    assert_eq!(info.confidence, "proven");
}

#[test]
fn cff_negative_on_normal_loop() {
    let mut f = new_ssa_func();
    let mut b = Builder::new(&mut f);
    let entry = b.new_block();
    let header = b.new_block();
    let body = b.new_block();
    let exit = b.new_block();

    let idx = b.param(header, Ty::I64);
    b.switch_to(entry);
    let z = b.iconst(Ty::I64, 0);
    b.jump_args(header, &[z]);

    b.switch_to(header);
    let limit = b.iconst(Ty::I64, 10);
    let cond = b.icmp(IntCC::Ult, idx, limit);
    b.branch(cond, body, exit);

    b.switch_to(body);
    let one = b.iconst(Ty::I64, 1);
    let next = b.add(idx, one);
    b.jump_args(header, &[next]);

    b.switch_to(exit);
    b.ret(&[R0], &[idx]);

    assert!(detect_cff(&f).is_none());
}

// =========================================================================
// 4. Stack-String & Stack-XOR Reconstruction Tests
// =========================================================================

#[test]
fn stack_string_reconstruction_mixed_widths() {
    let mut f = new_ssa_func();
    let mut b = Builder::new(&mut f);
    let bb = b.new_block();
    b.switch_to(bb);
    b.set_va(Va(0x4000));

    let sp = b.entry_reg(SP);
    let secret = b"secret_stack_key\0";
    let off0 = b.iconst(Ty::I64, 0x30);
    let base = b.sub(sp, off0);

    let q0 = u64::from_le_bytes(secret[0..8].try_into().unwrap());
    let d1 = u32::from_le_bytes(secret[8..12].try_into().unwrap());
    let d2 = u32::from_le_bytes(secret[12..16].try_into().unwrap());

    let v0 = b.iconst(Ty::I64, q0);
    b.store(base, v0);

    let o8 = b.iconst(Ty::I64, 8);
    let p8 = b.add(base, o8);
    let v1 = b.iconst(Ty::I32, u64::from(d1));
    b.store(p8, v1);

    let o12 = b.iconst(Ty::I64, 12);
    let p12 = b.add(base, o12);
    let v2 = b.iconst(Ty::I32, u64::from(d2));
    b.store(p12, v2);

    let o16 = b.iconst(Ty::I64, 16);
    let p16 = b.add(base, o16);
    let v3 = b.iconst(Ty::I8, 0);
    b.store(p16, v3);

    b.ret(&[R0], &[base]);

    let decoded = detect_strings(&f, None, None, 4096);
    assert!(
        decoded.iter().any(|s| s.text == "secret_stack_key" && s.method == "stack-string"),
        "expected stack string 'secret_stack_key', got: {decoded:?}"
    );
}

#[test]
fn stack_xor_string_reconstruction() {
    let mut f = new_ssa_func();
    let mut b = Builder::new(&mut f);
    let entry = b.new_block();
    let loop_hdr = b.new_block();
    let loop_body = b.new_block();
    let exit = b.new_block();

    let idx = b.param(loop_hdr, Ty::I64);
    b.switch_to(entry);
    b.set_va(Va(0x4100));
    let sp = b.entry_reg(SP);
    let off = b.iconst(Ty::I64, 0x20);
    let base = b.sub(sp, off);

    let plain = b"payload.dll";
    for (i, &ch) in plain.iter().enumerate() {
        let oi = b.iconst(Ty::I64, i as u64);
        let p = b.add(base, oi);
        let c = b.iconst(Ty::I8, u64::from(ch ^ 0x37));
        b.store(p, c);
    }
    let zero = b.iconst(Ty::I64, 0);
    b.jump_args(loop_hdr, &[zero]);

    b.switch_to(loop_hdr);
    let len = b.iconst(Ty::I64, plain.len() as u64);
    let cond = b.icmp(IntCC::Ult, idx, len);
    b.branch(cond, loop_body, exit);

    b.switch_to(loop_body);
    let p = b.add(base, idx);
    let byte = b.load(Ty::I8, p);
    let key = b.iconst(Ty::I8, 0x37);
    let dec = b.xor(byte, key);
    b.store(p, dec);
    let one = b.iconst(Ty::I64, 1);
    let next = b.add(idx, one);
    b.jump_args(loop_hdr, &[next]);

    b.switch_to(exit);
    b.ret(&[R0], &[base]);

    let decoded = detect_strings(&f, None, None, 4096);
    assert!(
        decoded.iter().any(|s| s.text == "payload.dll" && s.method == "stack-xor(0x37)"),
        "expected stack-xor(0x37) 'payload.dll', got: {decoded:?}"
    );
}

#[test]
fn clean_ascii_filter_rejects_junk() {
    assert!(validate_clean_ascii(b"short").is_none());
    assert!(validate_clean_ascii(b"hello\x01world").is_none());
    assert!(validate_clean_ascii(b"hello\xffworld").is_none());
    assert!(validate_clean_ascii(b"------").is_none());
    assert_eq!(validate_clean_ascii(b"kernel32.dll").as_deref(), Some("kernel32.dll"));
}

// =========================================================================
// 5. API Hash Resolver Tests (all 6 algorithms, >= 180 APIs)
// =========================================================================

#[test]
fn api_hash_table_size_and_all_six_algorithms() {
    assert!(API_NAMES.len() >= 180, "expected >= 180 API names, found {}", API_NAMES.len());
    let unique: HashSet<&str> = API_NAMES.iter().copied().collect();
    assert_eq!(unique.len(), API_NAMES.len(), "API_NAMES must have no duplicates");

    let checks: [(&str, u32, &str); 7] = [
        ("VirtualAlloc", hash_ror13("VirtualAlloc"), "ror13"),
        ("LoadLibraryA", hash_ror13_upper("LoadLibraryA"), "ror13_ci"),
        ("GetProcAddress", hash_ror13_lower("GetProcAddress"), "ror13_ci"),
        ("CreateRemoteThread", hash_djb2("CreateRemoteThread"), "djb2"),
        ("NtAllocateVirtualMemory", hash_fnv1a_32("NtAllocateVirtualMemory"), "fnv1a_32"),
        ("WriteProcessMemory", hash_sdbm("WriteProcessMemory"), "sdbm"),
        ("mprotect", hash_crc32("mprotect"), "crc32"),
    ];

    for (expected_api, h, expected_algo) in checks {
        let (algo, api) = lookup_api_hash(h)
            .unwrap_or_else(|| panic!("hash {h:#010x} for {expected_api} ({expected_algo}) not found"));
        assert_eq!(api, expected_api);
        assert_eq!(algo, expected_algo);
    }

    for tiny in [0u32, 1, 2, 13, 42, 0x1000, 0xFFFF] {
        assert!(lookup_api_hash(tiny).is_none());
    }
}

#[test]
fn api_hash_ir_extraction_and_sign_extended_64() {
    let mut f = new_ssa_func();
    let mut b = Builder::new(&mut f);
    let bb = b.new_block();
    b.switch_to(bb);
    b.set_va(Va(0x5000));

    let h1 = hash_ror13("VirtualAlloc");
    let h2 = hash_djb2("LoadLibraryA");
    let h3 = hash_crc32("NtProtectVirtualMemory");

    let c1 = b.iconst(Ty::I32, u64::from(h1));
    let c2 = b.iconst(Ty::I64, i64::from(h2 as i32) as u64);
    let c3 = b.iconst(Ty::I32, u64::from(h3));
    let tiny = b.iconst(Ty::I32, 0x42);

    let x = entry_arg(&mut b, Ty::I32, R1);
    let t1 = b.xor(x, c1);
    let t2 = b.xor(t1, c3);
    let t3 = b.xor(t2, tiny);
    let t3_64 = b.zext(Ty::I64, t3);
    let r = b.add(t3_64, c2);
    b.ret(&[R0], &[r]);

    let resolved = resolve_hashes(&f, None);
    assert!(resolved.iter().any(|h| h.api_name == "VirtualAlloc" && h.algorithm == "ror13"));
    assert!(resolved.iter().any(|h| h.api_name == "LoadLibraryA" && h.algorithm == "djb2"));
    assert!(
        resolved
            .iter()
            .any(|h| h.api_name == "NtProtectVirtualMemory" && h.algorithm == "crc32")
    );
}

// =========================================================================
// 6. Report Serialization Tests
// =========================================================================

#[test]
fn report_json_and_text_formatting() {
    let rep = DeobfReport {
        function_name: "demo_obf".to_string(),
        function_va: 0x401000,
        mba_rewrites: vec![crate::MbaRewrite {
            inst_va: Some(0x401010),
            pattern: "(x ^ y) + 2*(x & y) -> x + y".to_string(),
            original: "((rdi ^ rsi) + ((rdi & rsi) << 1))".to_string(),
            simplified: "rdi + rsi".to_string(),
            verified: true,
            test_vectors: 128,
        }],
        opaque_branches: vec![crate::OpaqueBranch {
            block_id: 0,
            va: Some(0x401020),
            condition: "(((rdi * (rdi + 1)) & 1) == 0)".to_string(),
            always_taken: true,
            verified: true,
        }],
        cff: None,
        decoded_strings: vec![crate::DecodedString {
            va: Some(0x402000),
            method: "xor(0x5a)".to_string(),
            text: "secret_endpoint".to_string(),
            confidence: "proven".to_string(),
        }],
        resolved_hashes: vec![crate::ResolvedHash {
            inst_va: Some(0x401030),
            hash_hex: "0x91afca54".to_string(),
            algorithm: "ror13".to_string(),
            api_name: "VirtualAlloc".to_string(),
        }],
        summary: "1 MBA rewrite(s), 1 opaque predicate(s)".to_string(),
    };

    let json = rep.to_json();
    assert!(json.starts_with('{') && json.trim_end().ends_with('}'));
    assert!(json.contains("\"function_name\": \"demo_obf\""));
    assert!(json.contains("\"mba_rewrites\""));
    assert!(json.contains("\"opaque_branches\""));
    assert!(json.contains("\"cff\": null"));
    assert!(json.contains("\"decoded_strings\""));
    assert!(json.contains("\"resolved_hashes\""));

    let text = rep.to_text();
    assert!(text.contains("demo_obf"));
    assert!(text.contains("VirtualAlloc"));
    assert!(text.contains("secret_endpoint"));
}

// =========================================================================
// 7. End-to-End Integration Test: Real x86-64 GCC C Fixture
// =========================================================================

#[test]
fn integration_real_x86_64_gcc_fixture() {
    let va_ror13 = hash_ror13("VirtualAlloc");
    let ll_djb2 = hash_djb2("LoadLibraryA");

    let secret = b"https://c2.example.invalid/beacon\0";
    let enc_bytes: String = secret
        .iter()
        .map(|b| format!("0x{:02x}", b ^ 0x5a))
        .collect::<Vec<_>>()
        .join(", ");

    let c_src = format!(
        r#"
#include <stdint.h>
#include <stddef.h>

__attribute__((noinline))
uint32_t obf_mba_add(uint32_t x, uint32_t y) {{
    uint32_t a = x ^ y;
    uint32_t b = x & y;
    return a + (b << 1);
}}

__attribute__((noinline))
int obf_opaque_check(int x) {{
    if (((x * (x + 1)) & 1) == 0) {{
        return x + 42;
    }}
    return -1;
}}

static const uint8_t ENC_URL[] = {{ {enc_bytes} }};

__attribute__((noinline))
void obf_decrypt_url(char *out) {{
    for (size_t i = 0; i < sizeof(ENC_URL); i++) {{
        out[i] = (char)(ENC_URL[i] ^ 0x5a);
    }}
}}

__attribute__((noinline))
int obf_resolve_api(uint32_t h) {{
    if (h == 0x{va_ror13:08x}u) {{
        return 1;
    }}
    if (h == 0x{ll_djb2:08x}u) {{
        return 2;
    }}
    return 0;
}}

__attribute__((noinline))
int obf_cff_state_machine(int x) {{
    volatile int acc = x;
    int state = 10;
    while (state != 99) {{
        switch (state) {{
            case 10: acc += 3;  state = 20; break;
            case 20: acc ^= 7;  state = 30; break;
            case 30: acc *= 5;  state = 40; break;
            case 40: acc -= 11; state = 50; break;
            case 50: acc += 13; state = 99; break;
            default: state = 99; break;
        }}
    }}
    return acc;
}}

__attribute__((noinline))
int benign_check(uint32_t x) {{
    if (x == 0x12345678u) {{
        return 1;
    }}
    return 0;
}}

int main(int argc, char **argv) {{
    char buf[64];
    (void)argv;
    obf_decrypt_url(buf);
    return (int)obf_mba_add((uint32_t)argc, 7)
        + obf_opaque_check(argc)
        + obf_resolve_api((uint32_t)argc)
        + obf_cff_state_machine(argc)
        + benign_check((uint32_t)argc)
        + (int)buf[0];
}}
"#
    );

    let tmp_dir = std::env::temp_dir().join(format!("fd-deobf-it-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let c_path = tmp_dir.join("fixture.c");
    let bin_path = tmp_dir.join("fixture.elf");
    std::fs::write(&c_path, &c_src).expect("write fixture.c");

    let status = Command::new("gcc")
        .args(["-O0", "-fno-inline", "-no-pie", "-o"])
        .arg(&bin_path)
        .arg(&c_path)
        .status()
        .expect("invoke gcc on build host");
    assert!(status.success(), "gcc failed to compile x86-64 fixture");

    let session = fd_pipeline::open(&bin_path, &fd_pipeline::Options::default())
        .expect("open compiled ELF fixture");
    let mut worker = session.new_worker();
    let opts = DeobfOptions::default();

    // 1. MBA
    let mba_id = session.select(fd_pipeline::Selector::Name("obf_mba_add")).expect("select obf_mba_add");
    let mba_rep = analyze_function(&session, mba_id, &mut worker, &opts).expect("analyze obf_mba_add");
    assert!(
        mba_rep
            .mba_rewrites
            .iter()
            .any(|m| m.pattern == "(x ^ y) + 2*(x & y) -> x + y" && m.verified && m.test_vectors >= 64),
        "expected verified MBA rewrite in obf_mba_add, got: {}",
        mba_rep.to_text()
    );

    // 2. Opaque predicate
    let opq_id = session
        .select(fd_pipeline::Selector::Name("obf_opaque_check"))
        .expect("select obf_opaque_check");
    let opq_rep = analyze_function(&session, opq_id, &mut worker, &opts).expect("analyze obf_opaque_check");
    assert!(
        opq_rep.opaque_branches.iter().any(|o| o.verified),
        "expected verified opaque branch in obf_opaque_check, got: {}",
        opq_rep.to_text()
    );

    // 3. XOR-encrypted rodata string
    let str_id = session
        .select(fd_pipeline::Selector::Name("obf_decrypt_url"))
        .expect("select obf_decrypt_url");
    let str_rep = analyze_function(&session, str_id, &mut worker, &opts).expect("analyze obf_decrypt_url");
    assert!(
        str_rep
            .decoded_strings
            .iter()
            .any(|s| s.text == "https://c2.example.invalid/beacon" && s.method.contains("xor(0x5a)")),
        "expected decrypted URL string in obf_decrypt_url, got: {}",
        str_rep.to_text()
    );

    // 4. API hashes (ror13 + djb2)
    let hash_id = session
        .select(fd_pipeline::Selector::Name("obf_resolve_api"))
        .expect("select obf_resolve_api");
    let hash_rep = analyze_function(&session, hash_id, &mut worker, &opts).expect("analyze obf_resolve_api");
    assert!(
        hash_rep
            .resolved_hashes
            .iter()
            .any(|h| h.api_name == "VirtualAlloc" && h.algorithm == "ror13"),
        "expected ror13 VirtualAlloc in obf_resolve_api, got: {}",
        hash_rep.to_text()
    );
    assert!(
        hash_rep
            .resolved_hashes
            .iter()
            .any(|h| h.api_name == "LoadLibraryA" && h.algorithm == "djb2"),
        "expected djb2 LoadLibraryA in obf_resolve_api, got: {}",
        hash_rep.to_text()
    );

    // 5. CFF state machine
    let cff_id = session
        .select(fd_pipeline::Selector::Name("obf_cff_state_machine"))
        .expect("select obf_cff_state_machine");
    let cff_rep = analyze_function(&session, cff_id, &mut worker, &opts).expect("analyze obf_cff_state_machine");
    assert!(
        cff_rep.cff.as_ref().is_some_and(|c| c.detected && c.case_count >= 5),
        "expected CFF detection in obf_cff_state_machine, got: {}",
        cff_rep.to_text()
    );

    // 6. Benign function must have ZERO false positives!
    let ben_id = session.select(fd_pipeline::Selector::Name("benign_check")).expect("select benign_check");
    let ben_rep = analyze_function(&session, ben_id, &mut worker, &opts).expect("analyze benign_check");
    assert!(ben_rep.mba_rewrites.is_empty(), "false MBA in benign_check: {:?}", ben_rep.mba_rewrites);
    assert!(
        ben_rep.opaque_branches.is_empty(),
        "false opaque branch in benign_check: {:?}",
        ben_rep.opaque_branches
    );
    assert!(ben_rep.cff.is_none(), "false CFF in benign_check: {:?}", ben_rep.cff);
    assert!(ben_rep.resolved_hashes.is_empty(), "false hash in benign_check: {:?}", ben_rep.resolved_hashes);

    for rep in [&mba_rep, &opq_rep, &str_rep, &hash_rep, &cff_rep, &ben_rep] {
        let j = rep.to_json();
        assert!(j.starts_with('{') && j.trim_end().ends_with('}'));
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn integration_gcc_o1_stack_string_sub_cipher_rolling_emu_and_hash_table() {
    let h_va = hash_ror13("VirtualAlloc");
    let h_vp = hash_ror13("VirtualProtect");
    let h_gpa = hash_djb2("GetProcAddress");

    // SUB-encrypted string: store (c + 3) in .rodata, decrypt with (b - 3).
    let sub_plain = b"config/stage2.bin\0";
    let sub_enc: String = sub_plain
        .iter()
        .map(|b| format!("0x{:02x}", b.wrapping_add(3)))
        .collect::<Vec<_>>()
        .join(", ");

    // Rolling-key encrypted string: store (c ^ (0x41 + i)) in .rodata, decrypt via IR emulation!
    let roll_plain = b"rolling_key_secret_token\0";
    let roll_enc: String = roll_plain
        .iter()
        .enumerate()
        .map(|(i, b)| format!("0x{:02x}", b ^ (0x41u8.wrapping_add(i as u8))))
        .collect::<Vec<_>>()
        .join(", ");

    let c_src = format!(
        r#"
#include <stdint.h>
#include <stddef.h>

static const uint8_t SUB_BLOB[] = {{ {sub_enc} }};
static const uint8_t ROLL_BLOB[] = {{ {roll_enc} }};
static const uint32_t HASH_TBL[] = {{ 0x{h_va:08x}u, 0x{h_vp:08x}u, 0x{h_gpa:08x}u, 0u }};

__attribute__((noinline))
void obf_decrypt_sub(char *out) {{
    for (size_t i = 0; i < sizeof(SUB_BLOB); i++) {{
        out[i] = (char)(SUB_BLOB[i] - 3);
    }}
}}

__attribute__((noinline))
void obf_decrypt_rolling(char *out) {{
    for (size_t i = 0; i < sizeof(ROLL_BLOB); i++) {{
        out[i] = (char)(ROLL_BLOB[i] ^ (uint8_t)(0x41u + i));
    }}
}}

__attribute__((noinline))
void obf_stack_dll(char *out) {{
    volatile char s[16];
    s[0] = 'k'; s[1] = 'e'; s[2] = 'r'; s[3] = 'n';
    s[4] = 'e'; s[5] = 'l'; s[6] = '3'; s[7] = '2';
    s[8] = '.'; s[9] = 'd'; s[10] = 'l'; s[11] = 'l';
    s[12] = '\0';
    for (int i = 0; i < 13; i++) out[i] = s[i];
}}

__attribute__((noinline))
uint32_t obf_scan_hash_table(size_t idx) {{
    return HASH_TBL[idx & 3];
}}

int main(int argc, char **argv) {{
    char buf[64];
    (void)argv;
    obf_decrypt_sub(buf);
    obf_decrypt_rolling(buf);
    obf_stack_dll(buf);
    return (int)obf_scan_hash_table((size_t)argc) + (int)buf[0];
}}
"#
    );

    let tmp_dir = std::env::temp_dir().join(format!("fd-deobf-o1-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let c_path = tmp_dir.join("fixture_o1.c");
    let bin_path = tmp_dir.join("fixture_o1.elf");
    std::fs::write(&c_path, &c_src).expect("write fixture_o1.c");

    let status = Command::new("gcc")
        .args(["-O1", "-fno-inline", "-no-pie", "-o"])
        .arg(&bin_path)
        .arg(&c_path)
        .status()
        .expect("invoke gcc -O1");
    assert!(status.success(), "gcc -O1 failed");

    let session = fd_pipeline::open(&bin_path, &fd_pipeline::Options::default())
        .expect("open compiled -O1 ELF fixture");
    let mut worker = session.new_worker();
    let opts = DeobfOptions::default();

    // 1. SUB(3) rodata decryption
    let sub_id = session.select(fd_pipeline::Selector::Name("obf_decrypt_sub")).expect("select obf_decrypt_sub");
    let sub_rep = analyze_function(&session, sub_id, &mut worker, &opts).expect("analyze obf_decrypt_sub");
    assert!(
        sub_rep.decoded_strings.iter().any(|s| s.text == "config/stage2.bin"),
        "expected 'config/stage2.bin' in obf_decrypt_sub, got: {}",
        sub_rep.to_text()
    );

    // 2. Rolling-key IR emulation decryption (`ir-emu`)
    let roll_id = session
        .select(fd_pipeline::Selector::Name("obf_decrypt_rolling"))
        .expect("select obf_decrypt_rolling");
    let roll_rep = analyze_function(&session, roll_id, &mut worker, &opts).expect("analyze obf_decrypt_rolling");
    assert!(
        roll_rep
            .decoded_strings
            .iter()
            .any(|s| s.text == "rolling_key_secret_token" && s.method == "ir-emu"),
        "expected ir-emu 'rolling_key_secret_token' in obf_decrypt_rolling, got: {}",
        roll_rep.to_text()
    );

    // 3. Stack-constructed string
    let stk_id = session.select(fd_pipeline::Selector::Name("obf_stack_dll")).expect("select obf_stack_dll");
    let stk_rep = analyze_function(&session, stk_id, &mut worker, &opts).expect("analyze obf_stack_dll");
    assert!(
        stk_rep
            .decoded_strings
            .iter()
            .any(|s| s.text == "kernel32.dll" && s.method == "stack-string"),
        "expected stack-string 'kernel32.dll' in obf_stack_dll, got: {}",
        stk_rep.to_text()
    );

    // 4. Rodata u32 API hash table resolution
    let tbl_id = session
        .select(fd_pipeline::Selector::Name("obf_scan_hash_table"))
        .expect("select obf_scan_hash_table");
    let tbl_rep = analyze_function(&session, tbl_id, &mut worker, &opts).expect("analyze obf_scan_hash_table");
    assert!(
        tbl_rep.resolved_hashes.iter().any(|h| h.api_name == "VirtualAlloc")
            && tbl_rep.resolved_hashes.iter().any(|h| h.api_name == "VirtualProtect")
            && tbl_rep.resolved_hashes.iter().any(|h| h.api_name == "GetProcAddress"),
        "expected all 3 rodata table hashes in obf_scan_hash_table, got: {}",
        tbl_rep.to_text()
    );

    // 5. Verify DeobfOptions toggles disable passes cleanly
    let disabled = DeobfOptions {
        mba_simplify: false,
        fold_opaque: false,
        detect_cff: false,
        emu_strings: false,
        resolve_hashes: false,
        verify_equiv: true,
        max_emu_steps: 4096,
    };
    let empty_rep = analyze_function(&session, tbl_id, &mut worker, &disabled).expect("analyze disabled");
    assert!(empty_rep.resolved_hashes.is_empty());
    assert_eq!(empty_rep.summary, "no obfuscation artifacts detected");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
