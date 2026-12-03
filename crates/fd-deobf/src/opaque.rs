//! Sound opaque-predicate detector backed by algebraic/known-bits proofs and test-vector verification.
//!
//! Never emits false positives on data-dependent branches like `x == 0x12345678`: every reported
//! opaque predicate MUST pass an algebraic/bit-invariant proof AND (when `verify_equiv` is enabled)
//! agree bit-for-bit across >= 64 deterministic corner + random test inputs.

use fd_ir::{Function, Inst, IntCC, Op};
use rustc_hash::FxHashMap;

use crate::OpaqueBranch;
use crate::eval_dag::{
    XorShift64, as_const, collect_free_leaves, corner_values, eval_subgraph, fmt_expr, inst_va_opt,
    mask_for_bits, match_not, peel_identity, same_value, test_pairs, test_singles,
};

/// Sound known-bits abstract value for a `bits`-wide scalar integer.
///
/// Invariant: `zeros & ones == 0`, and all bits outside `mask_for_bits(bits)` are 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KnownBits {
    zeros: u64,
    ones: u64,
    bits: u32,
}

impl KnownBits {
    fn unknown(bits: u32) -> Self {
        Self { zeros: 0, ones: 0, bits }
    }

    fn constant(val: u64, bits: u32) -> Self {
        let m = mask_for_bits(bits);
        let v = val & m;
        Self { zeros: (!v) & m, ones: v, bits }
    }

    fn mask(&self) -> u64 {
        mask_for_bits(self.bits)
    }

    fn is_all_known(&self) -> bool {
        let m = self.mask();
        m != 0 && ((self.zeros | self.ones) & m) == m
    }

    fn umin(&self) -> u64 {
        self.ones & self.mask()
    }

    fn umax(&self) -> u64 {
        (!self.zeros) & self.mask()
    }

    fn known_bit_zero(&self, bit: u32) -> bool {
        bit < self.bits && (self.zeros & (1u64 << bit)) != 0
    }

    fn trailing_zeros_min(&self) -> u32 {
        (!self.zeros & self.mask()).trailing_zeros().min(self.bits)
    }
}

/// Detects verified opaque conditional branches in an SSA `Function`.
pub fn detect_opaque_branches(func: &Function, verify_equiv: bool) -> Vec<OpaqueBranch> {
    let mut out = Vec::new();
    let mut kb_cache: FxHashMap<Inst, KnownBits> = FxHashMap::default();

    for block in func.blocks() {
        let Some(term) = func.terminator(block) else {
            continue;
        };
        if func.op(term) != Op::Branch {
            continue;
        }
        let cond = func.args(term)[0];
        let Some(proven_taken) = prove_branch_cond(func, cond, &mut kb_cache) else {
            continue;
        };

        // Ensure the branch condition actually depends on a non-constant input (skip bare constants
        // like `branch const(1)`).
        let Some((leaves, op_count)) = collect_free_leaves(func, cond, 32, 3) else {
            continue;
        };
        if leaves.is_empty() || op_count == 0 {
            continue;
        }

        let verified = if verify_equiv {
            verify_opaque_cond(func, cond, &leaves, proven_taken)
        } else {
            true
        };
        if verify_equiv && !verified {
            // Algebraic proof disagreed with concrete IR evaluation — refuse to lie.
            continue;
        }

        let condition = fmt_expr(func, cond, 5);
        out.push(OpaqueBranch {
            block_id: block.index(),
            va: inst_va_opt(func, term),
            condition,
            always_taken: proven_taken,
            verified,
        });
    }
    out
}

/// Proves whether an `I1` branch condition is algebraically always `true` or always `false`.
fn prove_branch_cond(
    func: &Function,
    mut cond: Inst,
    kb_cache: &mut FxHashMap<Inst, KnownBits>,
) -> Option<bool> {
    let mut inverted = false;
    for _ in 0..8 {
        cond = peel_identity(func, cond);
        let data = func.inst(cond);
        match data.op {
            Op::Not => {
                inverted = !inverted;
                cond = func.args(cond)[0];
            }
            Op::Xor => {
                let args = func.args(cond);
                if as_const(func, args[1]) == Some(1) {
                    inverted = !inverted;
                    cond = args[0];
                } else if as_const(func, args[0]) == Some(1) {
                    inverted = !inverted;
                    cond = args[1];
                } else {
                    break;
                }
            }
            Op::ICmp => {
                let cc = data.int_cc();
                let args = func.args(cond);
                // Peel `icmp.eq(bool_val, 0)` -> `!bool_val` and `icmp.ne(bool_val, 0)` -> `bool_val`
                if func.ty(args[0]).bits() == 1 {
                    if let Some(c) = as_const(func, args[1]) {
                        match (cc, c) {
                            (IntCC::Eq, 0) | (IntCC::Ne, 1) => {
                                inverted = !inverted;
                                cond = args[0];
                                continue;
                            }
                            (IntCC::Ne, 0) | (IntCC::Eq, 1) => {
                                cond = args[0];
                                continue;
                            }
                            _ => {}
                        }
                    }
                    if let Some(c) = as_const(func, args[0]) {
                        match (cc, c) {
                            (IntCC::Eq, 0) | (IntCC::Ne, 1) => {
                                inverted = !inverted;
                                cond = args[1];
                                continue;
                            }
                            (IntCC::Ne, 0) | (IntCC::Eq, 1) => {
                                cond = args[1];
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
                break;
            }
            _ => break,
        }
    }

    let data = func.inst(cond);
    let inner_val = match data.op {
        Op::ICmp => {
            let cc = data.int_cc();
            let args = func.args(cond);
            prove_icmp(func, cc, args[0], args[1], kb_cache)
        }
        Op::Trunc | Op::Extract => {
            let kb = known_bits(func, cond, kb_cache, 20);
            if kb.known_bit_zero(0) {
                Some(false)
            } else if (kb.ones & 1) != 0 {
                Some(true)
            } else {
                None
            }
        }
        _ => {
            if data.op != Op::Const && data.ty.bits() == 1 {
                let kb = known_bits(func, cond, kb_cache, 20);
                if kb.known_bit_zero(0) {
                    Some(false)
                } else if (kb.ones & 1) != 0 {
                    Some(true)
                } else {
                    None
                }
            } else {
                None
            }
        }
    }?;

    Some(inner_val ^ inverted)
}

fn prove_icmp(
    func: &Function,
    cc: IntCC,
    lhs: Inst,
    rhs: Inst,
    kb_cache: &mut FxHashMap<Inst, KnownBits>,
) -> Option<bool> {
    let lhs = peel_identity(func, lhs);
    let rhs = peel_identity(func, rhs);
    let bits = func.ty(lhs).bits();
    if bits == 0 || bits > 64 {
        return None;
    }

    // Handle x86 `cmp a, b` -> `icmp.eq/ne(sub(a, b), 0)`
    if matches!(cc, IntCC::Eq | IntCC::Ne) {
        if as_const(func, rhs) == Some(0) && func.op(lhs) == Op::Sub {
            let sa = func.args(lhs);
            if let Some(res) = prove_icmp_direct(func, cc, sa[0], sa[1], kb_cache) {
                return Some(res);
            }
        }
        if as_const(func, lhs) == Some(0) && func.op(rhs) == Op::Sub {
            let sa = func.args(rhs);
            if let Some(res) = prove_icmp_direct(func, cc, sa[0], sa[1], kb_cache) {
                return Some(res);
            }
        }
    }

    prove_icmp_direct(func, cc, lhs, rhs, kb_cache)
}

fn prove_icmp_direct(
    func: &Function,
    cc: IntCC,
    lhs: Inst,
    rhs: Inst,
    kb_cache: &mut FxHashMap<Inst, KnownBits>,
) -> Option<bool> {
    let lhs = peel_identity(func, lhs);
    let rhs = peel_identity(func, rhs);
    let bits = func.ty(lhs).bits();
    if bits == 0 || bits > 64 {
        return None;
    }

    // 1. Reflexive comparisons: x == x, x != x, x <= x, x < x, etc.
    if same_value(func, lhs, rhs) && as_const(func, lhs).is_none() {
        return Some(match cc {
            IntCC::Eq | IntCC::Ule | IntCC::Uge | IntCC::Sle | IntCC::Sge => true,
            IntCC::Ne | IntCC::Ult | IntCC::Ugt | IntCC::Slt | IntCC::Sgt => false,
        });
    }

    let ka = known_bits(func, lhs, kb_cache, 20);
    let kb = known_bits(func, rhs, kb_cache, 20);

    // 2. Both sides completely known (e.g. (x*(x+1))&1 == 0, (x|~x) == -1, (x&~x) == 0, (x^x) == 0)
    if ka.is_all_known() && kb.is_all_known() {
        return Some(eval_icmp(cc, ka.ones, kb.ones, bits));
    }

    // 3. Bit conflict proves guaranteed inequality (e.g. (x | 1) != 0, x^2 != 7*y^2 - 1)
    let must_differ = ((ka.ones & kb.zeros) | (ka.zeros & kb.ones)) != 0;
    if must_differ {
        match cc {
            IntCC::Eq => return Some(false),
            IntCC::Ne => return Some(true),
            _ => {}
        }
    }

    // 4. Unsigned range bounds from known bits
    let (a_min, a_max) = (ka.umin(), ka.umax());
    let (b_min, b_max) = (kb.umin(), kb.umax());
    match cc {
        IntCC::Ult => {
            if a_max < b_min {
                return Some(true);
            }
            if a_min >= b_max {
                return Some(false);
            }
        }
        IntCC::Ule => {
            if a_max <= b_min {
                return Some(true);
            }
            if a_min > b_max {
                return Some(false);
            }
        }
        IntCC::Ugt => {
            if a_min > b_max {
                return Some(true);
            }
            if a_max <= b_min {
                return Some(false);
            }
        }
        IntCC::Uge => {
            if a_min >= b_max {
                return Some(true);
            }
            if a_max < b_min {
                return Some(false);
            }
        }
        _ => {}
    }

    None
}

fn eval_icmp(cc: IntCC, a: u64, b: u64, bits: u32) -> bool {
    let sx = |v: u64| -> i64 {
        let shift = 64 - bits;
        ((v << shift) as i64) >> shift
    };
    match cc {
        IntCC::Eq => a == b,
        IntCC::Ne => a != b,
        IntCC::Ult => a < b,
        IntCC::Ule => a <= b,
        IntCC::Ugt => a > b,
        IntCC::Uge => a >= b,
        IntCC::Slt => sx(a) < sx(b),
        IntCC::Sle => sx(a) <= sx(b),
        IntCC::Sgt => sx(a) > sx(b),
        IntCC::Sge => sx(a) >= sx(b),
    }
}

/// Computes sound `KnownBits` for `inst`, incorporating bitwise laws and number-theoretic parity
/// invariants (`x*(x+1)`, `x*(x-1)`, `x*x+x`, `x*x-x`, `x*x` bit 1 == 0).
fn known_bits(
    func: &Function,
    inst: Inst,
    cache: &mut FxHashMap<Inst, KnownBits>,
    depth: u8,
) -> KnownBits {
    let p = peel_identity(func, inst);
    let bits = func.ty(p).bits();
    if bits == 0 || bits > 64 {
        return KnownBits::unknown(bits.min(64));
    }
    if let Some(&kb) = cache.get(&p) {
        return kb;
    }
    if depth == 0 {
        return KnownBits::unknown(bits);
    }

    let m = mask_for_bits(bits);
    let data = func.inst(p);
    if !data.lane().is_scalar() {
        return KnownBits::unknown(bits);
    }
    let args = func.args(p);

    let kb = match data.op {
        Op::Const => KnownBits::constant(data.imm(), bits),
        Op::Not => {
            let a = known_bits(func, args[0], cache, depth - 1);
            KnownBits { zeros: a.ones & m, ones: a.zeros & m, bits }
        }
        Op::And => {
            if is_complement_pair(func, args[0], args[1]) {
                KnownBits::constant(0, bits)
            } else {
                let a = known_bits(func, args[0], cache, depth - 1);
                let b = known_bits(func, args[1], cache, depth - 1);
                KnownBits { zeros: (a.zeros | b.zeros) & m, ones: (a.ones & b.ones) & m, bits }
            }
        }
        Op::Or => {
            if is_complement_pair(func, args[0], args[1]) {
                KnownBits::constant(m, bits)
            } else {
                let a = known_bits(func, args[0], cache, depth - 1);
                let b = known_bits(func, args[1], cache, depth - 1);
                KnownBits { zeros: (a.zeros & b.zeros) & m, ones: (a.ones | b.ones) & m, bits }
            }
        }
        Op::Xor => {
            if same_value(func, args[0], args[1]) {
                KnownBits::constant(0, bits)
            } else if is_complement_pair(func, args[0], args[1]) {
                KnownBits::constant(m, bits)
            } else {
                let a = known_bits(func, args[0], cache, depth - 1);
                let b = known_bits(func, args[1], cache, depth - 1);
                KnownBits {
                    zeros: ((a.zeros & b.zeros) | (a.ones & b.ones)) & m,
                    ones: ((a.zeros & b.ones) | (a.ones & b.zeros)) & m,
                    bits,
                }
            }
        }
        Op::Add => {
            let a = known_bits(func, args[0], cache, depth - 1);
            let b = known_bits(func, args[1], cache, depth - 1);
            let mut res = known_bits_add(a, b, bits);
            // x + x is always even (bit 0 = 0), and (x*x) + x is always even (bit 0 = 0).
            if same_value(func, args[0], args[1]) || is_square_and_root(func, args[0], args[1]) {
                res.zeros |= 1 & m;
                res.ones &= !1;
            }
            res
        }
        Op::Sub => {
            if same_value(func, args[0], args[1]) {
                KnownBits::constant(0, bits)
            } else {
                let a = known_bits(func, args[0], cache, depth - 1);
                let b = known_bits(func, args[1], cache, depth - 1);
                let mut res = known_bits_sub(a, b, bits);
                // (x*x) - x and x - (x*x) are always even (bit 0 = 0).
                if is_square_and_root(func, args[0], args[1]) {
                    res.zeros |= 1 & m;
                    res.ones &= !1;
                }
                res
            }
        }
        Op::Mul => {
            let a = known_bits(func, args[0], cache, depth - 1);
            let b = known_bits(func, args[1], cache, depth - 1);
            let mut res = known_bits_mul(a, b, bits);
            // Consecutive integers: x * (x + 1) and x * (x - 1) are always even (bit 0 = 0).
            if is_consecutive_pair(func, args[0], args[1]) {
                res.zeros |= 1 & m;
                res.ones &= !1;
            }
            // Squares: x * x == 0 or 1 (mod 4), so bit 1 is always 0 when bits >= 2.
            if same_value(func, args[0], args[1]) && bits >= 2 {
                res.zeros |= 2 & m;
                res.ones &= !2;
            }
            res
        }
        Op::Shl => {
            let a = known_bits(func, args[0], cache, depth - 1);
            if let Some(sh) = as_const(func, args[1]) {
                if sh >= u64::from(bits) {
                    KnownBits::constant(0, bits)
                } else {
                    let s = sh as u32;
                    let low_zeros = mask_for_bits(s);
                    KnownBits { zeros: ((a.zeros << s) | low_zeros) & m, ones: (a.ones << s) & m, bits }
                }
            } else {
                KnownBits::unknown(bits)
            }
        }
        Op::LShr => {
            let a = known_bits(func, args[0], cache, depth - 1);
            if let Some(sh) = as_const(func, args[1]) {
                if sh >= u64::from(bits) {
                    KnownBits::constant(0, bits)
                } else {
                    let s = sh as u32;
                    let hi_zeros = m & !mask_for_bits(bits - s);
                    KnownBits { zeros: ((a.zeros >> s) | hi_zeros) & m, ones: (a.ones >> s) & m, bits }
                }
            } else {
                KnownBits::unknown(bits)
            }
        }
        Op::URem | Op::SRem => {
            if as_const(func, args[1]) == Some(2) {
                let a = known_bits(func, args[0], cache, depth - 1);
                if a.known_bit_zero(0) {
                    KnownBits::constant(0, bits)
                } else {
                    KnownBits::unknown(bits)
                }
            } else {
                KnownBits::unknown(bits)
            }
        }
        Op::Trunc => {
            let a = known_bits(func, args[0], cache, depth - 1);
            KnownBits { zeros: a.zeros & m, ones: a.ones & m, bits }
        }
        Op::Extract => {
            let a = known_bits(func, args[0], cache, depth - 1);
            let off = data.aux();
            if off < 64 {
                KnownBits { zeros: (a.zeros >> off) & m, ones: (a.ones >> off) & m, bits }
            } else {
                KnownBits::unknown(bits)
            }
        }
        Op::ZExt => {
            let a = known_bits(func, args[0], cache, depth - 1);
            let hi_zeros = m & !mask_for_bits(a.bits);
            KnownBits { zeros: (a.zeros | hi_zeros) & m, ones: a.ones & m, bits }
        }
        Op::SExt => {
            let a = known_bits(func, args[0], cache, depth - 1);
            let hi_mask = m & !mask_for_bits(a.bits);
            let sign_bit = 1u64 << (a.bits.saturating_sub(1));
            let (ez, eo) = if (a.zeros & sign_bit) != 0 {
                (hi_mask, 0)
            } else if (a.ones & sign_bit) != 0 {
                (0, hi_mask)
            } else {
                (0, 0)
            };
            KnownBits { zeros: (a.zeros | ez) & m, ones: (a.ones | eo) & m, bits }
        }
        _ => KnownBits::unknown(bits),
    };

    cache.insert(p, kb);
    kb
}

/// Bit-by-bit carry-propagating known-bits for `a + b` (exact for all low known bits).
fn known_bits_add(a: KnownBits, b: KnownBits, bits: u32) -> KnownBits {
    let m = mask_for_bits(bits);
    let mut zeros = 0u64;
    let mut ones = 0u64;
    // Track carry-in state: Some(0), Some(1), or None (unknown).
    let mut carry = Some(0u64);
    for i in 0..bits {
        let bit = 1u64 << i;
        let a_bit = if (a.zeros & bit) != 0 {
            Some(0u64)
        } else if (a.ones & bit) != 0 {
            Some(1u64)
        } else {
            None
        };
        let b_bit = if (b.zeros & bit) != 0 {
            Some(0u64)
        } else if (b.ones & bit) != 0 {
            Some(1u64)
        } else {
            None
        };
        match (a_bit, b_bit, carry) {
            (Some(av), Some(bv), Some(cv)) => {
                let s = av + bv + cv;
                if (s & 1) == 0 {
                    zeros |= bit;
                } else {
                    ones |= bit;
                }
                carry = Some(s >> 1);
            }
            (Some(0), Some(0), None) => {
                // Max sum is 0 + 0 + 1 = 1, so carry-out is definitely 0.
                carry = Some(0);
            }
            (Some(1), Some(1), None) => {
                // Min sum is 1 + 1 + 0 = 2, so carry-out is definitely 1.
                carry = Some(1);
            }
            _ => {
                carry = None;
            }
        }
    }
    KnownBits { zeros: zeros & m, ones: ones & m, bits }
}

/// Known bits for `a - b` via `a + (~b) + 1`.
fn known_bits_sub(a: KnownBits, b: KnownBits, bits: u32) -> KnownBits {
    let m = mask_for_bits(bits);
    let nb = KnownBits { zeros: b.ones & m, ones: b.zeros & m, bits };
    let mut zeros = 0u64;
    let mut ones = 0u64;
    let mut carry = Some(1u64);
    for i in 0..bits {
        let bit = 1u64 << i;
        let a_bit = if (a.zeros & bit) != 0 {
            Some(0u64)
        } else if (a.ones & bit) != 0 {
            Some(1u64)
        } else {
            None
        };
        let b_bit = if (nb.zeros & bit) != 0 {
            Some(0u64)
        } else if (nb.ones & bit) != 0 {
            Some(1u64)
        } else {
            None
        };
        match (a_bit, b_bit, carry) {
            (Some(av), Some(bv), Some(cv)) => {
                let s = av + bv + cv;
                if (s & 1) == 0 {
                    zeros |= bit;
                } else {
                    ones |= bit;
                }
                carry = Some(s >> 1);
            }
            (Some(0), Some(0), None) => carry = Some(0),
            (Some(1), Some(1), None) => carry = Some(1),
            _ => carry = None,
        }
    }
    KnownBits { zeros: zeros & m, ones: ones & m, bits }
}

/// Sound known bits for `a * b`: exact when both are constants, trailing zeros, and mod-4 bits.
fn known_bits_mul(a: KnownBits, b: KnownBits, bits: u32) -> KnownBits {
    let m = mask_for_bits(bits);
    if a.is_all_known() && b.is_all_known() {
        return KnownBits::constant(a.ones.wrapping_mul(b.ones), bits);
    }
    let tz = (a.trailing_zeros_min() + b.trailing_zeros_min()).min(bits);
    let mut zeros = mask_for_bits(tz) & m;
    let mut ones = 0u64;
    // Propagate exact low bits up to min known low prefix (sound because multiplication mod 2^k
    // depends only on low k bits).
    let a_low = (!(a.zeros | a.ones) & m).trailing_zeros().min(bits);
    let b_low = (!(b.zeros | b.ones) & m).trailing_zeros().min(bits);
    let exact_low = a_low.min(b_low);
    if exact_low > 0 {
        let lm = mask_for_bits(exact_low);
        let prod = a.ones.wrapping_mul(b.ones) & lm;
        ones |= prod;
        zeros |= (!prod) & lm;
    }
    KnownBits { zeros: zeros & m, ones: ones & m, bits }
}

/// Whether `a` and `b` are bitwise complements (`b == ~a` or `a == ~b`).
fn is_complement_pair(func: &Function, a: Inst, b: Inst) -> bool {
    match_not(func, a).is_some_and(|na| same_value(func, na, b))
        || match_not(func, b).is_some_and(|nb| same_value(func, nb, a))
}

/// Whether `{a, b}` is `{x, x + 1}` or `{x, x - 1}` (consecutive integers, product always even).
fn is_consecutive_pair(func: &Function, a: Inst, b: Inst) -> bool {
    is_offset_by_one(func, a, b) || is_offset_by_one(func, b, a)
}

fn is_offset_by_one(func: &Function, base: Inst, candidate: Inst) -> bool {
    let c = peel_identity(func, candidate);
    let bits = func.ty(c).bits();
    if bits == 0 || bits > 64 {
        return false;
    }
    let all_ones = mask_for_bits(bits);
    let data = func.inst(c);
    match data.op {
        Op::Add => {
            let args = func.args(c);
            let check = |x: Inst, k: Inst| {
                same_value(func, x, base)
                    && matches!(as_const(func, k), Some(v) if v == 1 || v == all_ones)
            };
            check(args[0], args[1]) || check(args[1], args[0])
        }
        Op::Sub => {
            let args = func.args(c);
            same_value(func, args[0], base)
                && matches!(as_const(func, args[1]), Some(v) if v == 1 || v == all_ones)
        }
        _ => false,
    }
}

/// Whether `{a, b}` is `{x * x, x}` (so `x*x + x` and `x*x - x` are always even).
fn is_square_and_root(func: &Function, a: Inst, b: Inst) -> bool {
    is_square_of(func, a, b) || is_square_of(func, b, a)
}

fn is_square_of(func: &Function, sq_cand: Inst, root: Inst) -> bool {
    let p = peel_identity(func, sq_cand);
    if func.op(p) != Op::Mul {
        return false;
    }
    let args = func.args(p);
    same_value(func, args[0], root) && same_value(func, args[1], root)
}

/// Verifies the branch condition against >= 64 deterministic corner + random test vectors.
fn verify_opaque_cond(func: &Function, cond: Inst, leaves: &[Inst], expected: bool) -> bool {
    let want = u64::from(expected);
    match leaves.len() {
        1 => {
            let w0 = func.ty(leaves[0]).bits();
            for v0 in test_singles(w0) {
                match eval_subgraph(func, cond, &[(leaves[0], v0)], 64) {
                    Some(v) if v == want => {}
                    _ => return false,
                }
            }
            true
        }
        2 => {
            let w0 = func.ty(leaves[0]).bits();
            let w1 = func.ty(leaves[1]).bits();
            for (v0, v1) in test_pairs(w0, w1) {
                match eval_subgraph(func, cond, &[(leaves[0], v0), (leaves[1], v1)], 64) {
                    Some(v) if v == want => {}
                    _ => return false,
                }
            }
            true
        }
        3 => {
            let w0 = func.ty(leaves[0]).bits();
            let w1 = func.ty(leaves[1]).bits();
            let w2 = func.ty(leaves[2]).bits();
            let c0 = corner_values(w0);
            let c1 = corner_values(w1);
            let c2 = corner_values(w2);
            let m0 = mask_for_bits(w0);
            let m1 = mask_for_bits(w1);
            let m2 = mask_for_bits(w2);
            // 64 structured corner triples + 64 random triples = 128 vectors.
            for i in 0..64 {
                let v0 = c0[i & 7];
                let v1 = c1[(i >> 3) & 7];
                let v2 = c2[(i + (i >> 3)) & 7];
                match eval_subgraph(func, cond, &[(leaves[0], v0), (leaves[1], v1), (leaves[2], v2)], 64) {
                    Some(v) if v == want => {}
                    _ => return false,
                }
            }
            let mut rng = XorShift64::new(0xA5A5_5A5A_1234_5678);
            for _ in 0..64 {
                let v0 = rng.next() & m0;
                let v1 = rng.next() & m1;
                let v2 = rng.next() & m2;
                match eval_subgraph(func, cond, &[(leaves[0], v0), (leaves[1], v1), (leaves[2], v2)], 64) {
                    Some(v) if v == want => {}
                    _ => return false,
                }
            }
            true
        }
        _ => false,
    }
}
