//! Verified Mixed Boolean-Arithmetic (MBA) simplifier pass.
//!
//! Recognizes real MBA identities in SSA expression DAGs (with commutativity, `2*z` equivalence,
//! bitwise-NOT equivalence, and x86-64 `ZExt`/`Extract` peeling) and verifies every candidate
//! rewrite bit-for-bit across >= 64 deterministic corner + random test vectors.

use fd_ir::{Function, Inst, Op};

use crate::MbaRewrite;
use crate::eval_dag::{
    as_const, eval_subgraph, fmt_expr, fmt_leaf, inst_va_opt, mask_for_bits, match_mul2, match_not,
    peel_identity, same_value, test_pairs, test_singles,
};

#[derive(Clone, Copy, Debug)]
enum SimplifiedOp {
    Add,
    Sub,
    Xor,
    And,
    Or,
    AndNot, // x & ~y
}

impl SimplifiedOp {
    fn eval(self, x: u64, y: u64, bits: u32) -> u64 {
        let m = mask_for_bits(bits);
        let x = x & m;
        let y = y & m;
        match self {
            SimplifiedOp::Add => x.wrapping_add(y) & m,
            SimplifiedOp::Sub => x.wrapping_sub(y) & m,
            SimplifiedOp::Xor => (x ^ y) & m,
            SimplifiedOp::And => (x & y) & m,
            SimplifiedOp::Or => (x | y) & m,
            SimplifiedOp::AndNot => (x & (!y & m)) & m,
        }
    }

    fn format(self, x_name: &str, y_name: &str) -> String {
        match self {
            SimplifiedOp::Add => format!("{x_name} + {y_name}"),
            SimplifiedOp::Sub => format!("{x_name} - {y_name}"),
            SimplifiedOp::Xor => format!("{x_name} ^ {y_name}"),
            SimplifiedOp::And => format!("{x_name} & {y_name}"),
            SimplifiedOp::Or => format!("{x_name} | {y_name}"),
            SimplifiedOp::AndNot => format!("{x_name} & ~{y_name}"),
        }
    }
}

struct MbaCandidate {
    pattern: &'static str,
    x: Inst,
    y: Inst,
    op: SimplifiedOp,
}

/// Scans an SSA `Function` for MBA expression patterns and verifies each candidate.
pub fn detect_mba(func: &Function, verify_equiv: bool) -> Vec<MbaRewrite> {
    let mut out = Vec::new();
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            let ty = func.ty(inst);
            if ty.is_void() || !matches!(ty.bits(), 8 | 16 | 32 | 64) {
                continue;
            }
            if !func.inst(inst).lane().is_scalar() {
                continue;
            }
            let Some(cand) = match_mba_at(func, inst) else {
                continue;
            };
            // Skip purely constant expressions (not MBA).
            if as_const(func, cand.x).is_some() && as_const(func, cand.y).is_some() {
                continue;
            }
            let (verified, vectors) = if verify_equiv {
                verify_candidate(func, inst, &cand)
            } else {
                (false, 0)
            };
            if verify_equiv && !verified {
                // Never emit an unverified or disproven algebraic rewrite.
                continue;
            }
            let x_name = fmt_leaf(func, cand.x);
            let y_name = fmt_leaf(func, cand.y);
            let original = fmt_expr(func, inst, 4);
            let simplified = cand.op.format(&x_name, &y_name);
            out.push(MbaRewrite {
                inst_va: inst_va_opt(func, inst),
                pattern: cand.pattern.to_string(),
                original,
                simplified,
                verified,
                test_vectors: vectors,
            });
        }
    }
    out
}

/// Peels `ZExt` over bitwise binary ops (`And`/`Or`/`Xor`) because `zext` distributes over them
/// (`zext(x op y) == zext(x) op zext(y)`), which occurs in x86-64 `lea eax, [rax + rdx*2]`.
fn match_binop(func: &Function, inst: Inst, target_op: Op) -> Option<(Inst, Inst)> {
    let p = peel_identity(func, inst);
    let data = func.inst(p);
    if data.op == target_op && data.lane().is_scalar() {
        let args = func.args(p);
        return Some((peel_identity(func, args[0]), peel_identity(func, args[1])));
    }
    if data.op == Op::ZExt && matches!(target_op, Op::And | Op::Or | Op::Xor) {
        let inner = peel_identity(func, func.args(p)[0]);
        let idata = func.inst(inner);
        if idata.op == target_op && idata.lane().is_scalar() {
            let args = func.args(inner);
            return Some((peel_identity(func, args[0]), peel_identity(func, args[1])));
        }
    }
    None
}

/// Checks if unordered pairs `{a, b}` and `{c, d}` represent the same two SSA values.
fn same_unordered_pair(func: &Function, a: Inst, b: Inst, c: Inst, d: Inst) -> bool {
    (same_value(func, a, c) && same_value(func, b, d))
        || (same_value(func, a, d) && same_value(func, b, c))
}

fn match_mba_at(func: &Function, inst: Inst) -> Option<MbaCandidate> {
    let data = func.inst(inst);
    match data.op {
        Op::Add => {
            let args = func.args(inst);
            let (lhs, rhs) = (args[0], args[1]);
            // 1. (x ^ y) + 2*(x & y) -> x + y  (and commuted)
            for (a, b) in [(lhs, rhs), (rhs, lhs)] {
                if let (Some((x1, y1)), Some(m2)) = (match_binop(func, a, Op::Xor), match_mul2(func, b))
                    && let Some((x2, y2)) = match_binop(func, m2, Op::And)
                    && same_unordered_pair(func, x1, y1, x2, y2)
                {
                    return Some(MbaCandidate {
                        pattern: "(x ^ y) + 2*(x & y) -> x + y",
                        x: x1,
                        y: y1,
                        op: SimplifiedOp::Add,
                    });
                }
            }
            // 2. (x | y) + (x & y) -> x + y  (and commuted)
            for (a, b) in [(lhs, rhs), (rhs, lhs)] {
                if let (Some((x1, y1)), Some((x2, y2))) =
                    (match_binop(func, a, Op::Or), match_binop(func, b, Op::And))
                    && same_unordered_pair(func, x1, y1, x2, y2)
                {
                    return Some(MbaCandidate {
                        pattern: "(x | y) + (x & y) -> x + y",
                        x: x1,
                        y: y1,
                        op: SimplifiedOp::Add,
                    });
                }
            }
            None
        }
        Op::Sub => {
            let args = func.args(inst);
            let (lhs, rhs) = (args[0], args[1]);

            // 3. (x | y) - (x & y) -> x ^ y
            if let (Some((x1, y1)), Some((x2, y2))) =
                (match_binop(func, lhs, Op::Or), match_binop(func, rhs, Op::And))
                && same_unordered_pair(func, x1, y1, x2, y2)
            {
                return Some(MbaCandidate {
                    pattern: "(x | y) - (x & y) -> x ^ y",
                    x: x1,
                    y: y1,
                    op: SimplifiedOp::Xor,
                });
            }

            // 4. (x + y) - 2*(x & y) -> x ^ y
            if let (Some((x1, y1)), Some(m2)) = (match_binop(func, lhs, Op::Add), match_mul2(func, rhs))
                && let Some((x2, y2)) = match_binop(func, m2, Op::And)
                && same_unordered_pair(func, x1, y1, x2, y2)
            {
                return Some(MbaCandidate {
                    pattern: "(x + y) - 2*(x & y) -> x ^ y",
                    x: x1,
                    y: y1,
                    op: SimplifiedOp::Xor,
                });
            }

            // 5. (x ^ y) - 2*(~x & y) -> x - y
            if let (Some((x1, y1)), Some(m2)) = (match_binop(func, lhs, Op::Xor), match_mul2(func, rhs))
                && let Some((a2, b2)) = match_binop(func, m2, Op::And)
            {
                // Check (~x & y) in either operand order of `&` and either order of `^`.
                for (not_cand, plain_cand) in [(a2, b2), (b2, a2)] {
                    if let Some(nx) = match_not(func, not_cand) {
                        if same_value(func, nx, x1) && same_value(func, plain_cand, y1) {
                            return Some(MbaCandidate {
                                pattern: "(x ^ y) - 2*(~x & y) -> x - y",
                                x: x1,
                                y: y1,
                                op: SimplifiedOp::Sub,
                            });
                        }
                        if same_value(func, nx, y1) && same_value(func, plain_cand, x1) {
                            return Some(MbaCandidate {
                                pattern: "(x ^ y) - 2*(~x & y) -> x - y",
                                x: y1,
                                y: x1,
                                op: SimplifiedOp::Sub,
                            });
                        }
                    }
                }
            }

            // 9. 2*(x | y) - (x ^ y) -> x + y
            if let (Some(m2), Some((x2, y2))) = (match_mul2(func, lhs), match_binop(func, rhs, Op::Xor))
                && let Some((x1, y1)) = match_binop(func, m2, Op::Or)
                && same_unordered_pair(func, x1, y1, x2, y2)
            {
                return Some(MbaCandidate {
                    pattern: "2*(x | y) - (x ^ y) -> x + y",
                    x: x1,
                    y: y1,
                    op: SimplifiedOp::Add,
                });
            }

            // 10. (x + y) - (x | y) -> x & y
            if let (Some((x1, y1)), Some((x2, y2))) =
                (match_binop(func, lhs, Op::Add), match_binop(func, rhs, Op::Or))
                && same_unordered_pair(func, x1, y1, x2, y2)
            {
                return Some(MbaCandidate {
                    pattern: "(x + y) - (x | y) -> x & y",
                    x: x1,
                    y: y1,
                    op: SimplifiedOp::And,
                });
            }

            // 11. 2*(x & ~y) - (x ^ y) -> x - y
            if let (Some(m2), Some((x2, y2))) = (match_mul2(func, lhs), match_binop(func, rhs, Op::Xor))
                && let Some((a1, b1)) = match_binop(func, m2, Op::And)
            {
                for (plain_cand, not_cand) in [(a1, b1), (b1, a1)] {
                    if let Some(ny) = match_not(func, not_cand)
                        && same_unordered_pair(func, plain_cand, ny, x2, y2)
                    {
                        return Some(MbaCandidate {
                            pattern: "2*(x & ~y) - (x ^ y) -> x - y",
                            x: plain_cand,
                            y: ny,
                            op: SimplifiedOp::Sub,
                        });
                    }
                }
            }

            // 12. (x & ~y) - (~x & y) -> x - y
            if let (Some((a1, b1)), Some((a2, b2))) =
                (match_binop(func, lhs, Op::And), match_binop(func, rhs, Op::And))
            {
                for (px, n_y) in [(a1, b1), (b1, a1)] {
                    if let Some(y) = match_not(func, n_y) {
                        for (n_x, py) in [(a2, b2), (b2, a2)] {
                            if let Some(x) = match_not(func, n_x)
                                && same_value(func, px, x)
                                && same_value(func, py, y)
                            {
                                return Some(MbaCandidate {
                                    pattern: "(x & ~y) - (~x & y) -> x - y",
                                    x: px,
                                    y: py,
                                    op: SimplifiedOp::Sub,
                                });
                            }
                        }
                    }
                }
            }

            // 8. (x | y) - y -> x & ~y  (checked after (x|y)-(x&y) so the richer pattern wins)
            if let Some((x1, y1)) = match_binop(func, lhs, Op::Or) {
                let r = peel_identity(func, rhs);
                let r_unext = if func.inst(r).op == Op::ZExt {
                    peel_identity(func, func.args(r)[0])
                } else {
                    r
                };
                if same_value(func, y1, r) || same_value(func, y1, r_unext) {
                    return Some(MbaCandidate {
                        pattern: "(x | y) - y -> x & ~y",
                        x: x1,
                        y: y1,
                        op: SimplifiedOp::AndNot,
                    });
                }
                if same_value(func, x1, r) || same_value(func, x1, r_unext) {
                    return Some(MbaCandidate {
                        pattern: "(x | y) - y -> x & ~y",
                        x: y1,
                        y: x1,
                        op: SimplifiedOp::AndNot,
                    });
                }
            }

            None
        }
        Op::Not | Op::Xor => {
            // 6. ~(~x | ~y) -> x & y  (De Morgan)
            // 7. ~(~x & ~y) -> x | y  (De Morgan)
            let inner = match_not(func, inst)?;
            if let Some((a, b)) = match_binop(func, inner, Op::Or)
                && let (Some(x), Some(y)) = (match_not(func, a), match_not(func, b))
            {
                return Some(MbaCandidate {
                    pattern: "~(~x | ~y) -> x & y",
                    x,
                    y,
                    op: SimplifiedOp::And,
                });
            }
            if let Some((a, b)) = match_binop(func, inner, Op::And)
                && let (Some(x), Some(y)) = (match_not(func, a), match_not(func, b))
            {
                return Some(MbaCandidate {
                    pattern: "~(~x & ~y) -> x | y",
                    x,
                    y,
                    op: SimplifiedOp::Or,
                });
            }
            None
        }
        _ => None,
    }
}

/// Bit-for-bit verification of the matched SSA subgraph against `cand.op` at exact bit widths.
/// Returns `(all_passed, num_vectors_tested)`.
fn verify_candidate(func: &Function, root: Inst, cand: &MbaCandidate) -> (bool, usize) {
    let root_bits = func.ty(root).bits();
    let x_bits = func.ty(cand.x).bits();
    let y_bits = func.ty(cand.y).bits();
    if root_bits == 0 || root_bits > 64 || x_bits == 0 || x_bits > 64 || y_bits == 0 || y_bits > 64 {
        return (false, 0);
    }

    // Handle degenerate case where x and y are the same SSA value.
    if same_value(func, cand.x, cand.y) {
        let singles = test_singles(x_bits);
        for &xv in &singles {
            let expected = cand.op.eval(xv, xv, root_bits);
            let actual = match eval_subgraph(func, root, &[(cand.x, xv)], 64) {
                Some(v) => v,
                None => return (false, 0),
            };
            if actual != expected {
                return (false, 0);
            }
        }
        return (true, singles.len());
    }

    // Handle when one operand is a constant.
    if let Some(xc) = as_const(func, cand.x) {
        let singles = test_singles(y_bits);
        for &yv in &singles {
            let expected = cand.op.eval(xc, yv, root_bits);
            let actual = match eval_subgraph(func, root, &[(cand.y, yv)], 64) {
                Some(v) => v,
                None => return (false, 0),
            };
            if actual != expected {
                return (false, 0);
            }
        }
        return (true, singles.len());
    }
    if let Some(yc) = as_const(func, cand.y) {
        let singles = test_singles(x_bits);
        for &xv in &singles {
            let expected = cand.op.eval(xv, yc, root_bits);
            let actual = match eval_subgraph(func, root, &[(cand.x, xv)], 64) {
                Some(v) => v,
                None => return (false, 0),
            };
            if actual != expected {
                return (false, 0);
            }
        }
        return (true, singles.len());
    }

    let pairs = test_pairs(x_bits, y_bits);
    for &(xv, yv) in &pairs {
        let expected = cand.op.eval(xv, yv, root_bits);
        let actual = match eval_subgraph(func, root, &[(cand.x, xv), (cand.y, yv)], 64) {
            Some(v) => v,
            None => return (false, 0),
        };
        if actual != expected {
            return (false, 0);
        }
    }
    (true, pairs.len())
}
