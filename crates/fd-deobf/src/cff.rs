//! Control-Flow Flattening (CFF) detector over `fd_ir::Cfg` and `fd_ir::DomTree`.
//!
//! Detects dominant loop-header dispatcher blocks with high back-edge in-degree (>= 4)
//! that branch/switch on a state variable updated to distinct constants in leaf blocks.

use fd_ir::{Block, Cfg, DomTree, Edge, Function, Inst, Op};
use rustc_hash::FxHashSet;

use crate::CffInfo;
use crate::eval_dag::{as_const, inst_va_opt, peel_identity, same_value};

/// Analyzes `func` for Control-Flow Flattening (CFF) dispatcher loops.
pub fn detect_cff(func: &Function) -> Option<CffInfo> {
    if func.num_live_blocks() < 5 {
        return None;
    }

    let mut cfg = Cfg::new();
    cfg.compute(func);
    let mut dom = DomTree::new();
    dom.compute(func, &cfg);

    let reachable_count = cfg.rpo().len();
    if reachable_count < 5 {
        return None;
    }

    let mut best: Option<(u8 /* rank: 2=proven, 1=likely */, usize /* case_count */, usize /* back_edges */, CffInfo)> =
        None;

    for &disp in cfg.rpo() {
        let Some(back) = collect_back_edges(func, &cfg, &dom, disp) else {
            continue;
        };
        if back.edges.len() < 4 {
            continue;
        }

        // Count how many reachable blocks this dispatcher dominates.
        let dominated_blocks = cfg.rpo().iter().filter(|&&b| dom.dominates(disp, b, &cfg)).count();
        let dom_ratio = dominated_blocks as f64 / reachable_count as f64;

        // Strategy 1: SSA block-parameter state variable.
        let mut best_state: Option<(usize /* dispatch_cases */, usize /* distinct_consts */, usize /* const_edges */, String)> =
            None;

        for (param_idx, param_inst) in func.block_params(disp).enumerate() {
            let dispatch_cases = count_dispatch_cases(func, disp, param_inst);
            if dispatch_cases < 2 {
                continue;
            }
            let (distinct_consts, const_edges) =
                collect_param_const_updates(func, &back, param_idx);
            let desc = format!(
                "state param v{} dispatched across {} cases with {} distinct constant updates on {}/{} back-edges",
                param_inst.index(),
                dispatch_cases,
                distinct_consts,
                const_edges,
                back.edges.len(),
            );
            let better = best_state.as_ref().is_none_or(|b| {
                (distinct_consts, dispatch_cases, const_edges) > (b.1, b.0, b.2)
            });
            if better {
                best_state = Some((dispatch_cases, distinct_consts, const_edges, desc));
            }
        }

        // Strategy 2: Stack-slot state variable (e.g. -O0 unpromoted switch/state variable).
        if let Some((slot_cases, slot_consts, slot_const_edges, slot_desc)) =
            analyze_stack_state(func, &cfg, &dom, disp, &back)
        {
            let better = best_state.as_ref().is_none_or(|b| {
                (slot_consts, slot_cases, slot_const_edges) > (b.1, b.0, b.2)
            });
            if better {
                best_state = Some((slot_cases, slot_consts, slot_const_edges, slot_desc));
            }
        }

        let Some((dispatch_cases, distinct_consts, const_edges, detail)) = best_state else {
            continue;
        };

        let case_count = dispatch_cases.max(distinct_consts);
        let is_proven = back.edges.len() >= 4
            && dispatch_cases >= 3
            && distinct_consts >= 3
            && const_edges * 2 >= back.edges.len();
        let is_likely = back.edges.len() >= 4
            && ((dispatch_cases >= 3 && distinct_consts >= 2)
                || (dispatch_cases >= 4 && dom_ratio >= 0.65));

        if !is_proven && !is_likely {
            continue;
        }

        let rank = if is_proven { 2 } else { 1 };
        let confidence = if is_proven { "proven" } else { "likely" };
        let dispatcher_va = first_block_va(func, disp);
        let notes = format!(
            "dispatcher b{} (in-degree {}, {} back-edges, {:.0}% CFG dominated): {}",
            disp.index(),
            back.in_degree,
            back.edges.len(),
            dom_ratio * 100.0,
            detail,
        );
        let info = CffInfo {
            detected: true,
            dispatcher_block: disp.index(),
            dispatcher_va,
            in_degree: back.in_degree,
            case_count,
            confidence: confidence.to_string(),
            notes,
        };

        let better = best
            .as_ref()
            .is_none_or(|b| (rank, case_count, back.edges.len()) > (b.0, b.1, b.2));
        if better {
            best = Some((rank, case_count, back.edges.len(), info));
        }
    }

    best.map(|(_, _, _, info)| info)
}

struct BackEdges {
    /// `(source_block, incoming_edge)` pairs returning to the dispatcher (or via trampoline).
    edges: Vec<(Block, Edge)>,
    /// If back-edges go through a pure trampoline collector block `T -> disp`, store `(T, edge_T_to_disp)`.
    trampoline: Option<(Block, Edge)>,
    /// Total in-degree of the dispatcher (or trampoline if collapsed).
    in_degree: usize,
}

fn collect_back_edges(func: &Function, cfg: &Cfg, dom: &DomTree, disp: Block) -> Option<BackEdges> {
    let preds = cfg.preds(disp);
    let pred_edges = cfg.pred_edges(disp);
    let mut direct: Vec<(Block, Edge)> = Vec::new();
    for (&p, &e) in preds.iter().zip(pred_edges.iter()) {
        if dom.dominates(disp, p, cfg) {
            direct.push((p, e));
        }
    }

    if direct.len() >= 4 {
        return Some(BackEdges { edges: direct, trampoline: None, in_degree: preds.len() });
    }

    // Check for a single-hop back-edge collector trampoline block `tramp -> disp`.
    if direct.len() == 1 {
        let (tramp, tramp_edge) = direct[0];
        if tramp != disp && is_pure_jump_trampoline(func, tramp) {
            let tpreds = cfg.preds(tramp);
            let tedges = cfg.pred_edges(tramp);
            let mut via_tramp: Vec<(Block, Edge)> = Vec::new();
            for (&p, &e) in tpreds.iter().zip(tedges.iter()) {
                if dom.dominates(disp, p, cfg) {
                    via_tramp.push((p, e));
                }
            }
            if via_tramp.len() >= 4 {
                return Some(BackEdges {
                    edges: via_tramp,
                    trampoline: Some((tramp, tramp_edge)),
                    in_degree: preds.len() + tpreds.len().saturating_sub(1),
                });
            }
        }
    }

    None
}

fn is_pure_jump_trampoline(func: &Function, block: Block) -> bool {
    let Some(term) = func.terminator(block) else {
        return false;
    };
    if func.op(term) != Op::Jump {
        return false;
    }
    for inst in func.block_insts(block) {
        let op = func.op(inst);
        if matches!(op, Op::Store | Op::Call | Op::Unknown | Op::Trap | Op::TrapIf) {
            return false;
        }
    }
    true
}

/// Checks if `expr` is derived from `state` via pure scalar unary/arithmetic ops (e.g. `Sub(state, min)`,
/// `Trunc(state)`, `ZExt(state)`, `Extract(state, 0)`).
fn derived_from_state(func: &Function, expr: Inst, state: Inst, depth: u8) -> bool {
    let e = peel_identity(func, expr);
    let s = peel_identity(func, state);
    if same_value(func, e, s) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let data = func.inst(e);
    let args = func.args(e);
    match data.op {
        Op::ZExt | Op::SExt | Op::Trunc | Op::Extract => derived_from_state(func, args[0], s, depth - 1),
        Op::Add | Op::Sub | Op::Xor | Op::And => {
            (as_const(func, args[1]).is_some() && derived_from_state(func, args[0], s, depth - 1))
                || (as_const(func, args[0]).is_some() && derived_from_state(func, args[1], s, depth - 1))
        }
        _ => false,
    }
}

/// Counts how many dispatch cases `disp` fans out into based on `state` (via `Switch` or an `if/else`
/// comparison cascade rooted at `disp`).
fn count_dispatch_cases(func: &Function, disp: Block, state: Inst) -> usize {
    let Some(term) = func.terminator(disp) else {
        return 0;
    };
    match func.op(term) {
        Op::Switch => {
            let selector = func.args(term)[0];
            if derived_from_state(func, selector, state, 4) {
                let edges = func.succ_edges(term);
                // Switch has N case edges + 1 default edge.
                edges.len().saturating_sub(1)
            } else {
                0
            }
        }
        Op::Branch => {
            // Walk conditional dispatch tree (binary search or linear if-else-if chain)
            // comparing `state` against constants.
            let mut visited: FxHashSet<Block> = FxHashSet::default();
            let mut case_consts: FxHashSet<u64> = FxHashSet::default();
            let mut work = vec![disp];
            let mut dispatch_nodes = 0usize;

            while let Some(b) = work.pop() {
                if !visited.insert(b) || dispatch_nodes >= 64 {
                    continue;
                }
                let Some(t) = func.terminator(b) else {
                    continue;
                };
                match func.op(t) {
                    Op::Switch => {
                        let selector = func.args(t)[0];
                        if derived_from_state(func, selector, state, 4) {
                            for e in func.succ_edges(t) {
                                case_consts.insert(func.edge(e).case);
                            }
                        }
                    }
                    Op::Branch => {
                        let cond = func.args(t)[0];
                        if let Some(c) = match_state_cmp_const(func, cond, state) {
                            dispatch_nodes += 1;
                            case_consts.insert(c);
                            for e in func.succ_edges(t) {
                                let tgt = func.edge_target(e);
                                if tgt != disp && is_pure_dispatch_block(func, tgt) {
                                    work.push(tgt);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            case_consts.len().max(if dispatch_nodes >= 2 { dispatch_nodes + 1 } else { 0 })
        }
        _ => 0,
    }
}

fn is_pure_dispatch_block(func: &Function, block: Block) -> bool {
    let Some(term) = func.terminator(block) else {
        return false;
    };
    if !matches!(func.op(term), Op::Branch | Op::Switch) {
        return false;
    }
    let mut inst_count = 0usize;
    for inst in func.block_insts(block) {
        inst_count += 1;
        if inst_count > 16 {
            return false;
        }
        let op = func.op(inst);
        if matches!(op, Op::Store | Op::Call | Op::Unknown) {
            return false;
        }
    }
    true
}

/// Checks if `cond` compares `state` against a constant `c`, returning `Some(c)`.
fn match_state_cmp_const(func: &Function, mut cond: Inst, state: Inst) -> Option<u64> {
    for _ in 0..4 {
        cond = peel_identity(func, cond);
        match func.op(cond) {
            Op::Not => cond = func.args(cond)[0],
            Op::Xor if as_const(func, func.args(cond)[1]) == Some(1) => cond = func.args(cond)[0],
            _ => break,
        }
    }
    if func.op(cond) != Op::ICmp {
        return None;
    }
    let args = func.args(cond);
    // Direct `icmp(derived(state), const)`
    if let Some(c) = as_const(func, args[1])
        && derived_from_state(func, args[0], state, 4)
    {
        return Some(c);
    }
    if let Some(c) = as_const(func, args[0])
        && derived_from_state(func, args[1], state, 4)
    {
        return Some(c);
    }
    // x86 `icmp(sub(derived(state), const), 0)`
    if as_const(func, args[1]) == Some(0) && func.op(args[0]) == Op::Sub {
        let sa = func.args(args[0]);
        if let Some(c) = as_const(func, sa[1])
            && derived_from_state(func, sa[0], state, 4)
        {
            return Some(c);
        }
    }
    None
}

/// Collects distinct constant values flowing into `disp`'s `param_idx` along all back-edges.
fn collect_param_const_updates(
    func: &Function,
    back: &BackEdges,
    param_idx: usize,
) -> (usize, usize) {
    let mut distinct: FxHashSet<u64> = FxHashSet::default();
    let mut const_edges = 0usize;

    // Resolve which parameter index on the trampoline (if any) feeds `disp`'s `param_idx`.
    let tramp_param_idx = back.trampoline.and_then(|(tramp, tramp_edge)| {
        let arg = *func.edge_args(tramp_edge).get(param_idx)?;
        func.block_params(tramp).position(|p| p == arg)
    });

    for &(_pred, edge) in &back.edges {
        let idx = match back.trampoline {
            Some(_) => match tramp_param_idx {
                Some(ti) => ti,
                None => continue,
            },
            None => param_idx,
        };
        let Some(&arg) = func.edge_args(edge).get(idx) else {
            continue;
        };
        if collect_const_value(func, arg, &mut distinct) {
            const_edges += 1;
        }
    }

    (distinct.len(), const_edges)
}

fn collect_const_value(func: &Function, inst: Inst, out: &mut FxHashSet<u64>) -> bool {
    let p = peel_identity(func, inst);
    if let Some(c) = as_const(func, p) {
        out.insert(c);
        return true;
    }
    if func.op(p) == Op::Select {
        let args = func.args(p);
        let mut any = false;
        if let Some(c1) = as_const(func, peel_identity(func, args[1])) {
            out.insert(c1);
            any = true;
        }
        if let Some(c2) = as_const(func, peel_identity(func, args[2])) {
            out.insert(c2);
            any = true;
        }
        return any;
    }
    false
}

/// Fallback for unoptimized `-O0` CFF where the state variable stays in a stack slot.
fn analyze_stack_state(
    func: &Function,
    cfg: &Cfg,
    dom: &DomTree,
    disp: Block,
    back: &BackEdges,
) -> Option<(usize, usize, usize, String)> {
    // Look for a Load in `disp` whose result is dispatched on.
    for inst in func.block_insts(disp) {
        if func.op(inst) != Op::Load {
            continue;
        }
        let dispatch_cases = count_dispatch_cases(func, disp, inst);
        if dispatch_cases < 3 {
            continue;
        }
        let load_addr = func.args(inst)[0];
        let mut distinct: FxHashSet<u64> = FxHashSet::default();
        let mut const_edges = 0usize;

        for &(pred, _) in &back.edges {
            if !dom.dominates(disp, pred, cfg) {
                continue;
            }
            let mut found_const = false;
            for pi in func.block_insts(pred) {
                if func.op(pi) == Op::Store {
                    let sargs = func.args(pi);
                    if same_value(func, sargs[0], load_addr)
                        && collect_const_value(func, sargs[1], &mut distinct)
                    {
                        found_const = true;
                    }
                }
            }
            if found_const {
                const_edges += 1;
            }
        }
        if distinct.len() >= 2 {
            let desc = format!(
                "stack-slot state v{} dispatched across {} cases with {} distinct constant updates on {}/{} back-edges",
                inst.index(),
                dispatch_cases,
                distinct.len(),
                const_edges,
                back.edges.len(),
            );
            return Some((dispatch_cases, distinct.len(), const_edges, desc));
        }
    }
    None
}

fn first_block_va(func: &Function, block: Block) -> Option<u64> {
    for inst in func.block_insts(block) {
        if let Some(va) = inst_va_opt(func, inst) {
            return Some(va);
        }
    }
    None
}
