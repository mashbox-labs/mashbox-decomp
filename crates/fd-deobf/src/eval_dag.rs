//! Pure-SSA expression DAG evaluation, structural matching, bit-width helpers, and formatting.

use fd_ir::{Function, Inst, Op, SYNTHETIC, Ty, eval_small};
use rustc_hash::FxHashMap;

/// Bitmask for `bits` (1..=64).
#[inline]
pub fn mask_for_bits(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else if bits == 0 {
        0
    } else {
        (1u64 << bits) - 1
    }
}

/// Returns `Some(va)` when `inst` has real machine-instruction provenance.
#[inline]
pub fn inst_va_opt(func: &Function, inst: Inst) -> Option<u64> {
    let va = func.inst_va(inst);
    if va == SYNTHETIC { None } else { Some(va.0) }
}

/// Returns the constant immediate of `inst` if it is an `Op::Const` of at most 64 bits.
#[inline]
pub fn as_const(func: &Function, inst: Inst) -> Option<u64> {
    let data = func.inst(inst);
    if data.op == Op::Const && data.ty.bits() <= 64 {
        Some(data.imm() & mask_for_bits(data.ty.bits()))
    } else {
        None
    }
}

/// Peels strictly bit-exact no-op conversions around `inst`:
/// - `Extract(x, aux=0)` / `Trunc(x)` / `ZExt(x)` / `SExt(x)` with identical width
/// - `Extract(ZExt(y), 0)` / `Trunc(ZExt(y))` where `ty(y) == ty(inst)`
/// - `Extract(SExt(y), 0)` / `Trunc(SExt(y))` where `ty(y) == ty(inst)`
/// - `Extract(Insert(_, val, 0), 0)` / `Trunc(Insert(_, val, 0))` where `ty(val) == ty(inst)`
pub fn peel_identity(func: &Function, mut inst: Inst) -> Inst {
    for _ in 0..8 {
        let data = func.inst(inst);
        let ty = data.ty;
        match data.op {
            Op::Extract if data.aux() == 0 => {
                let src = func.args(inst)[0];
                if func.ty(src) == ty {
                    inst = src;
                    continue;
                }
                let sd = func.inst(src);
                match sd.op {
                    Op::ZExt | Op::SExt => {
                        let inner = func.args(src)[0];
                        if func.ty(inner) == ty {
                            inst = inner;
                            continue;
                        }
                    }
                    Op::Insert if sd.aux() == 0 => {
                        let val = func.args(src)[1];
                        if func.ty(val) == ty {
                            inst = val;
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            Op::Trunc => {
                let src = func.args(inst)[0];
                if func.ty(src) == ty {
                    inst = src;
                    continue;
                }
                let sd = func.inst(src);
                match sd.op {
                    Op::ZExt | Op::SExt => {
                        let inner = func.args(src)[0];
                        if func.ty(inner) == ty {
                            inst = inner;
                            continue;
                        }
                    }
                    Op::Insert if sd.aux() == 0 => {
                        let val = func.args(src)[1];
                        if func.ty(val) == ty {
                            inst = val;
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            Op::ZExt | Op::SExt => {
                let src = func.args(inst)[0];
                if func.ty(src) == ty {
                    inst = src;
                    continue;
                }
            }
            _ => {}
        }
        break;
    }
    inst
}

/// Sound SSA value equivalence: identical `Inst` IDs after peeling, or structurally identical
/// pure expressions (constants, entry registers, pure unary/binary ops up to bounded depth).
pub fn same_value(func: &Function, a: Inst, b: Inst) -> bool {
    same_value_depth(func, a, b, 6)
}

fn same_value_depth(func: &Function, a: Inst, b: Inst, depth: u8) -> bool {
    let a = peel_identity(func, a);
    let b = peel_identity(func, b);
    if a == b {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let da = func.inst(a);
    let db = func.inst(b);
    if da.op != db.op || da.ty != db.ty || da.sub != db.sub {
        return false;
    }
    if !da.op.is_pure() {
        return false;
    }
    match da.op {
        Op::Const => da.imm() == db.imm(),
        Op::EntryReg => da.reg() == db.reg(),
        Op::Undef => false,
        _ => {
            if da.op.shape() != fd_ir::Shape::Fixed(3) && da.aux() != db.aux() {
                return false;
            }
            let aa = func.args(a);
            let ab = func.args(b);
            if aa.len() != ab.len() {
                return false;
            }
            if aa.iter().zip(ab.iter()).all(|(&x, &y)| same_value_depth(func, x, y, depth - 1)) {
                return true;
            }
            if is_commutative(da.op) && aa.len() == 2 {
                return same_value_depth(func, aa[0], ab[1], depth - 1)
                    && same_value_depth(func, aa[1], ab[0], depth - 1);
            }
            false
        }
    }
}

/// Whether `op` is a commutative binary operation.
#[inline]
pub fn is_commutative(op: Op) -> bool {
    matches!(op, Op::Add | Op::Mul | Op::And | Op::Or | Op::Xor | Op::UMin | Op::UMax | Op::SMin | Op::SMax)
}

/// Matches bitwise NOT: `Not(x)`, `Xor(x, -1)`, `Xor(-1, x)`, or `Sub(-1, x)`.
pub fn match_not(func: &Function, inst: Inst) -> Option<Inst> {
    let p = peel_identity(func, inst);
    let data = func.inst(p);
    let bits = data.ty.bits();
    if bits == 0 || bits > 64 {
        return None;
    }
    let all_ones = mask_for_bits(bits);
    match data.op {
        Op::Not => Some(peel_identity(func, func.args(p)[0])),
        Op::Xor => {
            let args = func.args(p);
            if as_const(func, args[1]) == Some(all_ones) {
                Some(peel_identity(func, args[0]))
            } else if as_const(func, args[0]) == Some(all_ones) {
                Some(peel_identity(func, args[1]))
            } else {
                None
            }
        }
        Op::Sub => {
            let args = func.args(p);
            if as_const(func, args[0]) == Some(all_ones) {
                Some(peel_identity(func, args[1]))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Matches `2 * x`: `Shl(x, 1)`, `Add(x, x)`, `Mul(x, 2)`, or `Mul(2, x)`,
/// including x86-64 `lea edx, [rax + rax]` lifted as `trunc/extract(add/shl(zext(x), ...), 0)`.
pub fn match_mul2(func: &Function, inst: Inst) -> Option<Inst> {
    let p = peel_identity(func, inst);
    let data = func.inst(p);
    match data.op {
        Op::Shl => {
            let args = func.args(p);
            if as_const(func, args[1]) == Some(1) {
                Some(peel_identity(func, args[0]))
            } else {
                None
            }
        }
        Op::Add => {
            let args = func.args(p);
            if same_value(func, args[0], args[1]) {
                Some(peel_identity(func, args[0]))
            } else {
                None
            }
        }
        Op::Mul => {
            let args = func.args(p);
            if as_const(func, args[1]) == Some(2) {
                Some(peel_identity(func, args[0]))
            } else if as_const(func, args[0]) == Some(2) {
                Some(peel_identity(func, args[1]))
            } else {
                None
            }
        }
        Op::Trunc | Op::Extract if data.op == Op::Trunc || data.aux() == 0 => {
            let wide = func.args(p)[0];
            let inner = match_mul2(func, wide)?;
            let idata = func.inst(inner);
            if matches!(idata.op, Op::ZExt | Op::SExt) {
                let orig = peel_identity(func, func.args(inner)[0]);
                if func.ty(orig) == data.ty {
                    return Some(orig);
                }
            }
            None
        }
        _ => None,
    }
}

/// Deterministic corner values for bit width `bits` (1..=64).
pub fn corner_values(bits: u32) -> [u64; 8] {
    let m = mask_for_bits(bits);
    let sign_bit = if bits >= 1 { 1u64 << (bits - 1) } else { 0 };
    [
        0,
        1 & m,
        2 & m,
        u64::MAX & m,
        0x5555_5555_5555_5555 & m,
        0xAAAA_AAAA_AAAA_AAAA & m,
        sign_bit & m,
        sign_bit.wrapping_sub(1) & m,
    ]
}

/// Deterministic xorshift64 PRNG for test vector generation.
#[derive(Clone, Copy)]
pub struct XorShift64(u64);

impl XorShift64 {
    pub const fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    #[inline]
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Generates >= 64 deterministic test pairs (all 64 corner-value combinations + 64 random pairs = 128).
pub fn test_pairs(bits_x: u32, bits_y: u32) -> Vec<(u64, u64)> {
    let cx = corner_values(bits_x);
    let cy = corner_values(bits_y);
    let mx = mask_for_bits(bits_x);
    let my = mask_for_bits(bits_y);
    let mut out = Vec::with_capacity(128);
    for &x in &cx {
        for &y in &cy {
            out.push((x, y));
        }
    }
    let mut rng = XorShift64::new(0x9E37_79B9_7F4A_7C15 ^ (u64::from(bits_x) << 8) ^ u64::from(bits_y));
    for _ in 0..64 {
        out.push((rng.next() & mx, rng.next() & my));
    }
    out
}

/// Generates >= 64 deterministic single-variable test values (8 corners + 8 small/edge + 56 random = 72).
pub fn test_singles(bits: u32) -> Vec<u64> {
    let m = mask_for_bits(bits);
    let mut out = Vec::with_capacity(72);
    out.extend_from_slice(&corner_values(bits));
    for v in [3u64, 4, 7, 8, 15, 16, 0xFF, m >> 1] {
        out.push(v & m);
    }
    let mut rng = XorShift64::new(0xD1B5_4A32_D192_ED03 ^ u64::from(bits));
    for _ in 0..56 {
        out.push(rng.next() & m);
    }
    out
}

/// Evaluates an SSA pure-expression subgraph rooted at `root` under concrete bindings for free leaves.
///
/// Any leaf matching a bound `(leaf_inst, val)` (either by `Inst` ID or via `same_value`) evaluates
/// to `val` masked to its type width. Returns `None` if an unbound non-pure instruction, wide (>64-bit)
/// operand, lane-wise op, trapping division, or node-budget overflow is encountered.
pub fn eval_subgraph(
    func: &Function,
    root: Inst,
    bindings: &[(Inst, u64)],
    max_nodes: usize,
) -> Option<u64> {
    let mut memo: FxHashMap<Inst, u64> = FxHashMap::default();
    let mut visited = 0usize;
    eval_rec(func, root, bindings, &mut memo, &mut visited, max_nodes)
}

fn eval_rec(
    func: &Function,
    inst: Inst,
    bindings: &[(Inst, u64)],
    memo: &mut FxHashMap<Inst, u64>,
    visited: &mut usize,
    max_nodes: usize,
) -> Option<u64> {
    if let Some(&val) = memo.get(&inst) {
        return Some(val);
    }
    if *visited >= max_nodes {
        return None;
    }
    *visited += 1;

    let ty = func.ty(inst);
    if ty.is_void() || ty.bits() > 64 {
        return None;
    }
    let m = mask_for_bits(ty.bits());

    // Check explicit bindings first (exact Inst ID or sound structural equivalence).
    for &(bound_inst, val) in bindings {
        if inst == bound_inst || (func.ty(bound_inst) == ty && same_value(func, inst, bound_inst)) {
            let masked = val & m;
            memo.insert(inst, masked);
            return Some(masked);
        }
    }

    let data = func.inst(inst);
    if data.op == Op::Const {
        let v = data.imm() & m;
        memo.insert(inst, v);
        return Some(v);
    }
    if !data.op.is_pure() || !data.lane().is_scalar() || matches!(data.op, Op::EntryReg | Op::Undef | Op::ConstWide) {
        return None;
    }

    let args = func.args(inst);
    let mut vals = [0u64; 3];
    let mut tys = [Ty::I1; 3];
    if args.len() > 3 {
        return None;
    }
    for (i, &arg) in args.iter().enumerate() {
        let arg_ty = func.ty(arg);
        if arg_ty.is_void() || arg_ty.bits() > 64 {
            return None;
        }
        tys[i] = arg_ty;
        vals[i] = eval_rec(func, arg, bindings, memo, visited, max_nodes)?;
    }

    let res = eval_small(
        data.op,
        data.sub,
        data.ty,
        data.aux(),
        vals[0],
        vals[1],
        vals[2],
        tys[0],
        tys[1],
    )
    .ok()?;
    let masked = res & m;
    memo.insert(inst, masked);
    Some(masked)
}

/// Collects the free leaf inputs of a bounded pure-SSA expression tree rooted at `root`.
/// Returns `Some((leaves, op_count))` if the tree uses at most `max_ops` pure operations,
/// at most `max_leaves` distinct free inputs, and every node is scalar <= 64 bits.
pub fn collect_free_leaves(
    func: &Function,
    root: Inst,
    max_ops: usize,
    max_leaves: usize,
) -> Option<(Vec<Inst>, usize)> {
    let mut leaves: Vec<Inst> = Vec::new();
    let mut seen: FxHashMap<Inst, ()> = FxHashMap::default();
    let mut op_count = 0usize;
    let mut stack = vec![root];

    while let Some(inst) = stack.pop() {
        let p = peel_identity(func, inst);
        if seen.contains_key(&p) {
            continue;
        }
        seen.insert(p, ());

        let ty = func.ty(p);
        if ty.is_void() || ty.bits() > 64 {
            return None;
        }
        let data = func.inst(p);
        if data.op == Op::Const {
            continue;
        }

        let is_leaf = !data.op.is_pure()
            || !data.lane().is_scalar()
            || matches!(data.op, Op::EntryReg | Op::Undef | Op::ConstWide)
            || data.op.may_trap();
        if is_leaf {
            if matches!(data.op, Op::Undef) {
                return None;
            }
            if !leaves.iter().any(|&l| func.ty(l) == ty && same_value(func, l, p)) {
                if leaves.len() >= max_leaves {
                    return None;
                }
                leaves.push(p);
            }
            continue;
        }

        op_count += 1;
        if op_count > max_ops {
            return None;
        }
        for &arg in func.args(p) {
            stack.push(arg);
        }
    }

    Some((leaves, op_count))
}

/// Human-readable short name for a leaf value (register name if `EntryReg`, or `vN`).
pub fn fmt_leaf(func: &Function, inst: Inst) -> String {
    let p = peel_identity(func, inst);
    let data = func.inst(p);
    match data.op {
        Op::Const => format!("{:#x}", data.imm() & mask_for_bits(data.ty.bits())),
        Op::EntryReg => func.isa().reg_name(data.reg()).to_string(),
        Op::Extract if data.aux() == 0 => {
            let src = peel_identity(func, func.args(p)[0]);
            if func.inst(src).op == Op::EntryReg {
                format!("{}:i{}", func.isa().reg_name(func.inst(src).reg()), data.ty.bits())
            } else {
                format!("v{}", p.index())
            }
        }
        Op::Trunc => {
            let src = peel_identity(func, func.args(p)[0]);
            if func.inst(src).op == Op::EntryReg {
                format!("{}:i{}", func.isa().reg_name(func.inst(src).reg()), data.ty.bits())
            } else {
                format!("v{}", p.index())
            }
        }
        _ => format!("v{}", p.index()),
    }
}

/// Human-readable rendering of a bounded pure-SSA expression tree (depth-limited).
pub fn fmt_expr(func: &Function, inst: Inst, depth: u8) -> String {
    let p = peel_identity(func, inst);
    if depth == 0 {
        return fmt_leaf(func, p);
    }
    let data = func.inst(p);
    let args = func.args(p);
    match data.op {
        Op::Const => {
            let v = data.imm() & mask_for_bits(data.ty.bits());
            if v <= 16 { format!("{v}") } else { format!("{v:#x}") }
        }
        Op::EntryReg => func.isa().reg_name(data.reg()).to_string(),
        Op::Not => format!("~{}", fmt_expr(func, args[0], depth - 1)),
        Op::Neg => format!("-{}", fmt_expr(func, args[0], depth - 1)),
        Op::Add => format!("({} + {})", fmt_expr(func, args[0], depth - 1), fmt_expr(func, args[1], depth - 1)),
        Op::Sub => format!("({} - {})", fmt_expr(func, args[0], depth - 1), fmt_expr(func, args[1], depth - 1)),
        Op::Mul => format!("({} * {})", fmt_expr(func, args[0], depth - 1), fmt_expr(func, args[1], depth - 1)),
        Op::And => format!("({} & {})", fmt_expr(func, args[0], depth - 1), fmt_expr(func, args[1], depth - 1)),
        Op::Or => format!("({} | {})", fmt_expr(func, args[0], depth - 1), fmt_expr(func, args[1], depth - 1)),
        Op::Xor => format!("({} ^ {})", fmt_expr(func, args[0], depth - 1), fmt_expr(func, args[1], depth - 1)),
        Op::Shl => format!("({} << {})", fmt_expr(func, args[0], depth - 1), fmt_expr(func, args[1], depth - 1)),
        Op::LShr => format!("({} >> {})", fmt_expr(func, args[0], depth - 1), fmt_expr(func, args[1], depth - 1)),
        Op::AShr => format!("({} >>s {})", fmt_expr(func, args[0], depth - 1), fmt_expr(func, args[1], depth - 1)),
        Op::ICmp => {
            let sym = match data.int_cc() {
                fd_ir::IntCC::Eq => "==",
                fd_ir::IntCC::Ne => "!=",
                fd_ir::IntCC::Ult => "<u",
                fd_ir::IntCC::Ule => "<=u",
                fd_ir::IntCC::Ugt => ">u",
                fd_ir::IntCC::Uge => ">=u",
                fd_ir::IntCC::Slt => "<s",
                fd_ir::IntCC::Sle => "<=s",
                fd_ir::IntCC::Sgt => ">s",
                fd_ir::IntCC::Sge => ">=s",
            };
            format!("({} {sym} {})", fmt_expr(func, args[0], depth - 1), fmt_expr(func, args[1], depth - 1))
        }
        Op::ZExt | Op::SExt | Op::Trunc | Op::Extract => fmt_leaf(func, p),
        _ => fmt_leaf(func, p),
    }
}
