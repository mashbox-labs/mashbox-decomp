//! IR inspection, symbol resolution, stack-alias tracking, and control-dependence helpers.

use std::collections::VecDeque;
use std::fmt::Write as _;

use fd_core::Va;
use fd_discover::FuncId;
use fd_ir::{
    Block, Cfg, DomTree, Edge, Function, Inst, IntCC, Op, RegId, SYNTHETIC, Uses,
};
use fd_pipeline::Session;
use rustc_hash::{FxHashMap, FxHashSet};

/// Calling-convention registers relevant to slicing and dataflow.
#[derive(Clone, Debug)]
pub(crate) struct AbiInfo {
    pub sp: Option<RegId>,
    pub int_args: Vec<RegId>,
}

impl AbiInfo {
    pub(crate) fn from_session(session: &Session) -> Self {
        let abi = session.abi();
        AbiInfo {
            sp: Some(abi.sp),
            int_args: abi.int_args.to_vec(),
        }
    }

    /// Fallback for synthetic IR unit tests built without a `Session`.
    pub(crate) fn from_func(func: &Function) -> Self {
        let isa = func.isa();
        let sp = isa.reg_by_name("rsp").or_else(|| isa.reg_by_name("sp"));
        let int_args = ["rdi", "rsi", "rdx", "rcx", "r8", "r9", "r0", "r1", "r2", "r3"]
            .iter()
            .filter_map(|name| isa.reg_by_name(name))
            .collect();
        AbiInfo { sp, int_args }
    }
}

/// Resolved target of a `Call` or `TailCall` instruction.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedCall {
    pub display_name: String,
    pub normalized: String,
    pub func_id: Option<FuncId>,
}

/// Normalizes symbol/import names for matching (e.g. `memcpy@plt`, `_memcpy`, `__memcpy_chk` -> `memcpy`).
pub(crate) fn normalize_symbol_name(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(stripped) = s.strip_prefix("__imp_").or_else(|| s.strip_prefix("_imp_")) {
        s = stripped;
    }
    if let Some((head, _)) = s.split_once('@') {
        s = head;
    }
    // Strip glibc fortified wrappers like `__memcpy_chk`, `__read_chk`, `__sprintf_chk`.
    if let Some(inner) = s.strip_prefix("__").and_then(|t| t.strip_suffix("_chk"))
        && !inner.is_empty()
    {
        s = inner;
    }
    // Strip glibc ISO C scanf/sscanf prefixes.
    for prefix in ["__isoc99_", "__isoc23_", "__isoc11_"] {
        if let Some(inner) = s.strip_prefix(prefix) {
            s = inner;
        }
    }
    // Strip leading underscores for C symbol matching (e.g. `_memcpy`, `__memcpy` -> `memcpy`).
    let trimmed = s.trim_start_matches('_');
    if !trimmed.is_empty() {
        s = trimmed;
    }
    s.to_ascii_lowercase()
}

/// Returns true if `candidate` matches `pattern` (after normalizing wrappers/PLT suffixes).
pub(crate) fn symbol_matches(candidate: &str, pattern: &str) -> bool {
    if candidate.is_empty() || pattern.is_empty() {
        return false;
    }
    let norm_cand = normalize_symbol_name(candidate);
    let norm_pat = normalize_symbol_name(pattern);
    if norm_cand == norm_pat {
        return true;
    }
    // Also check exact raw case-insensitive match (e.g. `CreateProcessA`).
    candidate.eq_ignore_ascii_case(pattern)
}

/// Resolves the target of a `Call` or `TailCall` instruction in `func`.
pub(crate) fn resolve_call_target(
    session: Option<&Session>,
    func: &Function,
    inst: Inst,
) -> Option<ResolvedCall> {
    let data = func.inst(inst);
    if !matches!(data.op, Op::Call | Op::TailCall) {
        return None;
    }
    let site = func.site(data.site());
    let inst_va = func.inst_va(inst);

    let Some(session) = session else {
        // Without a session (synthetic IR test), fall back to direct VA hex label.
        return site.target.map(|va| {
            let name = format!("sub_{:x}", va.0);
            ResolvedCall { normalized: normalize_symbol_name(&name), display_name: name, func_id: None }
        });
    };

    let names = session.names();
    let program = session.program();

    // 1. Check direct import call site first (covers `call [rip+got]` and PLT calls).
    if inst_va != SYNTHETIC
        && let Some(imp) = names.import_at(inst_va)
    {
        let display = imp.to_string();
        return Some(ResolvedCall {
            normalized: normalize_symbol_name(&display),
            display_name: display,
            func_id: None,
        });
    }

    // 2. Direct target VA from site metadata.
    if let Some(target_va) = site.target {
        return Some(resolve_va_target(session, target_va));
    }

    // 3. Indirect call operand: check for load from GOT/IAT slot or constant address.
    if let Some(&target_inst) = func.args(inst).first() {
        if let Some(va) = func.const_u64(target_inst) {
            return Some(resolve_va_target(session, Va(va)));
        }
        if func.op(target_inst) == Op::Load
            && let Some(&addr_inst) = func.args(target_inst).first()
            && let Some(slot_va) = func.const_u64(addr_inst)
            && let Some(imp) = names.import_slot(Va(slot_va))
        {
            let display = imp.to_string();
            return Some(ResolvedCall {
                normalized: normalize_symbol_name(&display),
                display_name: display,
                func_id: None,
            });
        }
    }

    // 4. Fallback: check discovery call_sites at `inst_va` if site.target was cleared.
    if inst_va != SYNTHETIC
        && let Some(fid) = program.function_at(func.va)
    {
        for (site_va, direct) in program.function(fid).call_sites() {
            if site_va == inst_va
                && let Some(target_va) = direct
            {
                return Some(resolve_va_target(session, target_va));
            }
        }
    }

    None
}

fn resolve_va_target(session: &Session, target_va: Va) -> ResolvedCall {
    let program = session.program();
    let names = session.names();
    if let Some(fid) = program.function_at(target_va) {
        let dfunc = program.function(fid);
        if let Some(imp_idx) = dfunc.thunk_import()
            && let Some(imp) = session.image().import_by_index(imp_idx)
        {
            let display = if imp.name.is_empty() {
                imp.ordinal.map_or_else(|| "import_unnamed".to_string(), |o| format!("ordinal_{o}"))
            } else {
                imp.name.to_string()
            };
            return ResolvedCall {
                normalized: normalize_symbol_name(&display),
                display_name: display,
                func_id: None,
            };
        }
        let display = names.function(fid).to_string();
        return ResolvedCall {
            normalized: normalize_symbol_name(&display),
            display_name: display,
            func_id: Some(fid),
        };
    }
    if let Some(imp) = names.import_slot(target_va) {
        let display = imp.to_string();
        return ResolvedCall {
            normalized: normalize_symbol_name(&display),
            display_name: display,
            func_id: None,
        };
    }
    let display = format!("sub_{:x}", target_va.0);
    ResolvedCall {
        normalized: normalize_symbol_name(&display),
        display_name: display,
        func_id: None,
    }
}

/// Base of an address expression for alias analysis.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum AddrBase {
    Stack,
    Value(Inst),
}

/// Linear address expression `base + offset`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct AddrExpr {
    pub base: AddrBase,
    pub offset: i64,
}

/// Precomputed CFG, dominator tree, uses, block/index mapping, and memory alias tables for an IR function.
pub(crate) struct FuncIndex {
    pub cfg: Cfg,
    pub dom: DomTree,
    pub uses: Uses,
    /// `(block_id, inst_index)` for each instruction id.
    inst_loc: Vec<(usize, usize)>,
    /// Maps `Op::Param` to `(block, param_index)`.
    param_pos: FxHashMap<Inst, (Block, usize)>,
    /// Memoized address expressions for pointer values.
    addr_exprs: FxHashMap<Inst, AddrExpr>,
    /// Exact `(base, offset)` -> `Op::Store` instructions.
    pub stores_by_addr: FxHashMap<AddrExpr, Vec<Inst>>,
    /// Exact `(base, offset)` -> `Op::Load` instructions.
    pub loads_by_addr: FxHashMap<AddrExpr, Vec<Inst>>,
    /// All stack-relative loads: `(offset, load_inst)`.
    pub stack_loads: Vec<(i64, Inst)>,
    /// All stack-relative stores: `(offset, store_inst)`.
    pub stack_stores: Vec<(i64, Inst)>,
}

impl FuncIndex {
    pub(crate) fn build(func: &Function, abi: &AbiInfo) -> Self {
        let mut cfg = Cfg::new();
        cfg.compute(func);
        let mut dom = DomTree::new();
        dom.compute(func, &cfg);
        let mut uses = Uses::new();
        uses.compute(func);

        let mut inst_loc = vec![(0usize, 0usize); func.num_insts()];
        let mut param_pos = FxHashMap::default();
        for block in func.blocks() {
            let b_id = block.index();
            for (idx, inst) in func.block_insts(block).enumerate() {
                inst_loc[inst.index()] = (b_id, idx);
                if func.op(inst) == Op::Param {
                    param_pos.insert(inst, (block, idx));
                }
            }
        }

        let mut addr_exprs = FxHashMap::default();
        let mut visiting = FxHashSet::default();
        let mut stores_by_addr: FxHashMap<AddrExpr, Vec<Inst>> = FxHashMap::default();
        let mut loads_by_addr: FxHashMap<AddrExpr, Vec<Inst>> = FxHashMap::default();
        let mut stack_loads = Vec::new();
        let mut stack_stores = Vec::new();

        for block in func.blocks() {
            for inst in func.block_insts(block) {
                match func.op(inst) {
                    Op::Load => {
                        if let Some(&addr) = func.args(inst).first() {
                            let expr = resolve_addr_expr(
                                func,
                                &cfg,
                                &param_pos,
                                abi.sp,
                                addr,
                                &mut addr_exprs,
                                &mut visiting,
                            );
                            loads_by_addr.entry(expr).or_default().push(inst);
                            if expr.base == AddrBase::Stack {
                                stack_loads.push((expr.offset, inst));
                            }
                        }
                    }
                    Op::Store => {
                        if let Some(&addr) = func.args(inst).first() {
                            let expr = resolve_addr_expr(
                                func,
                                &cfg,
                                &param_pos,
                                abi.sp,
                                addr,
                                &mut addr_exprs,
                                &mut visiting,
                            );
                            stores_by_addr.entry(expr).or_default().push(inst);
                            if expr.base == AddrBase::Stack {
                                stack_stores.push((expr.offset, inst));
                            }
                        }
                    }
                    Op::Call | Op::TailCall => {
                        for &arg in func.args(inst).iter().skip(1) {
                            let _ = resolve_addr_expr(
                                func,
                                &cfg,
                                &param_pos,
                                abi.sp,
                                arg,
                                &mut addr_exprs,
                                &mut visiting,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }

        FuncIndex {
            cfg,
            dom,
            uses,
            inst_loc,
            param_pos,
            addr_exprs,
            stores_by_addr,
            loads_by_addr,
            stack_loads,
            stack_stores,
        }
    }

    pub(crate) fn loc(&self, inst: Inst) -> (usize, usize) {
        self.inst_loc.get(inst.index()).copied().unwrap_or((0, 0))
    }

    pub(crate) fn param_info(&self, inst: Inst) -> Option<(Block, usize)> {
        self.param_pos.get(&inst).copied()
    }

    pub(crate) fn addr_of(&self, inst: Inst) -> Option<AddrExpr> {
        self.addr_exprs.get(&inst).copied()
    }

    /// Resolves the `AddrExpr` of `val` on demand if not already cached.
    pub(crate) fn resolve_addr(&self, func: &Function, abi: &AbiInfo, val: Inst) -> AddrExpr {
        if let Some(&expr) = self.addr_exprs.get(&val) {
            return expr;
        }
        let mut cache = FxHashMap::default();
        let mut visiting = FxHashSet::default();
        resolve_addr_expr(func, &self.cfg, &self.param_pos, abi.sp, val, &mut cache, &mut visiting)
    }

    /// Returns `(pred_block, pred_edge, incoming_val)` for every incoming edge to a `Param` instruction.
    pub(crate) fn param_incomings(
        &self,
        func: &Function,
        param: Inst,
    ) -> Vec<(Block, Edge, Inst)> {
        let Some((block, idx)) = self.param_info(param) else {
            return Vec::new();
        };
        let preds = self.cfg.preds(block);
        let pred_edges = self.cfg.pred_edges(block);
        let mut out = Vec::with_capacity(preds.len());
        for (&pred, &edge) in preds.iter().zip(pred_edges.iter()) {
            if let Some(&arg) = func.edge_args(edge).get(idx) {
                out.push((pred, edge, arg));
            }
        }
        out
    }

    /// Given a terminator `term` that uses `val` as an edge argument, returns the target `Op::Param`s it feeds.
    pub(crate) fn edge_params_fed_by(&self, func: &Function, term: Inst, val: Inst) -> Vec<Inst> {
        let mut out = Vec::new();
        for edge in func.succ_edges(term) {
            let target = func.edge_target(edge);
            for (idx, &arg) in func.edge_args(edge).iter().enumerate() {
                if arg == val
                    && let Some(param) = func.block_params(target).nth(idx)
                {
                    out.push(param);
                }
            }
        }
        out
    }

    /// Returns true if `later` can execute after `earlier` (same block with larger index, or block-reachable).
    pub(crate) fn can_reach_inst(&self, func: &Function, earlier: Inst, later: Inst) -> bool {
        if earlier == later {
            return false;
        }
        let (Some(b1), Some(b2)) = (func.inst_block(earlier), func.inst_block(later)) else {
            return false;
        };
        if b1 == b2 {
            let (_, i1) = self.loc(earlier);
            let (_, i2) = self.loc(later);
            if i1 < i2 {
                return true;
            }
            // Only reachable in same block after earlier if there is a loop back to b1.
            return block_reaches(func, b1, b1, true);
        }
        block_reaches(func, b1, b2, false)
    }

    /// Returns the `CallDef` / `EffectDef` / `Result` instructions that project from `call_inst`.
    pub(crate) fn call_defs(&self, func: &Function, call_inst: Inst) -> Vec<Inst> {
        let mut defs = Vec::new();
        for user in self.uses.users(call_inst) {
            if func.inst_block(user).is_some() && func.op(user).is_projection() && !defs.contains(&user) {
                defs.push(user);
            }
        }
        defs
    }

    /// Returns `(reg_id, arg_inst)` pairs for a `Call`, `TailCall`, or `Return` snapshot.
    pub(crate) fn site_reg_args(func: &Function, inst: Inst) -> Vec<(RegId, Inst)> {
        let data = func.inst(inst);
        if !data.op.has_site() {
            return Vec::new();
        }
        let has_target = matches!(data.op, Op::Call | Op::TailCall | Op::IndirectJump);
        let fixed = usize::from(has_target);
        let reads = func.site_reads(data.site());
        let snapshot = func.args(inst).get(fixed..).unwrap_or(&[]);
        reads.iter().copied().zip(snapshot.iter().copied()).collect()
    }
}

fn resolve_addr_expr(
    func: &Function,
    cfg: &Cfg,
    param_pos: &FxHashMap<Inst, (Block, usize)>,
    sp: Option<RegId>,
    inst: Inst,
    cache: &mut FxHashMap<Inst, AddrExpr>,
    visiting: &mut FxHashSet<Inst>,
) -> AddrExpr {
    if let Some(&expr) = cache.get(&inst) {
        return expr;
    }
    if !visiting.insert(inst) {
        return AddrExpr { base: AddrBase::Value(inst), offset: 0 };
    }
    let data = func.inst(inst);
    let args = func.args(inst);
    let expr = match data.op {
        Op::EntryReg if Some(data.reg()) == sp => AddrExpr { base: AddrBase::Stack, offset: 0 },
        Op::Add if args.len() == 2 => {
            if let Some(c) = func.const_u64(args[1]) {
                let base = resolve_addr_expr(func, cfg, param_pos, sp, args[0], cache, visiting);
                AddrExpr { base: base.base, offset: base.offset.wrapping_add(c as i64) }
            } else if let Some(c) = func.const_u64(args[0]) {
                let base = resolve_addr_expr(func, cfg, param_pos, sp, args[1], cache, visiting);
                AddrExpr { base: base.base, offset: base.offset.wrapping_add(c as i64) }
            } else {
                AddrExpr { base: AddrBase::Value(inst), offset: 0 }
            }
        }
        Op::Sub if args.len() == 2 => {
            if let Some(c) = func.const_u64(args[1]) {
                let base = resolve_addr_expr(func, cfg, param_pos, sp, args[0], cache, visiting);
                AddrExpr { base: base.base, offset: base.offset.wrapping_sub(c as i64) }
            } else {
                AddrExpr { base: AddrBase::Value(inst), offset: 0 }
            }
        }
        Op::ZExt | Op::SExt | Op::Trunc if args.len() == 1 => {
            resolve_addr_expr(func, cfg, param_pos, sp, args[0], cache, visiting)
        }
        Op::Param => {
            if let Some(&(block, idx)) = param_pos.get(&inst) {
                let mut resolved: Option<AddrExpr> = None;
                let mut consistent = true;
                for &edge in cfg.pred_edges(block) {
                    if let Some(&arg) = func.edge_args(edge).get(idx) {
                        if arg == inst {
                            continue;
                        }
                        let candidate =
                            resolve_addr_expr(func, cfg, param_pos, sp, arg, cache, visiting);
                        match resolved {
                            None => resolved = Some(candidate),
                            Some(prev) if prev == candidate => {}
                            Some(_) => {
                                consistent = false;
                                break;
                            }
                        }
                    }
                }
                if consistent {
                    resolved.unwrap_or(AddrExpr { base: AddrBase::Value(inst), offset: 0 })
                } else {
                    AddrExpr { base: AddrBase::Value(inst), offset: 0 }
                }
            } else {
                AddrExpr { base: AddrBase::Value(inst), offset: 0 }
            }
        }
        _ => AddrExpr { base: AddrBase::Value(inst), offset: 0 },
    };
    visiting.remove(&inst);
    cache.insert(inst, expr);
    expr
}

/// Checks whether `target` is reachable from `start` via CFG edges.
/// When `require_step` is true, at least one edge must be traversed.
fn block_reaches(func: &Function, start: Block, target: Block, require_step: bool) -> bool {
    if !require_step && start == target {
        return true;
    }
    let mut visited = FxHashSet::default();
    let mut queue = VecDeque::new();
    for edge in func.block_succs(start) {
        let next = func.edge_target(edge);
        if next == target {
            return true;
        }
        if visited.insert(next) {
            queue.push_back(next);
        }
    }
    while let Some(b) = queue.pop_front() {
        for edge in func.block_succs(b) {
            let next = func.edge_target(edge);
            if next == target {
                return true;
            }
            if visited.insert(next) {
                queue.push_back(next);
            }
        }
    }
    false
}

/// Checks whether `target` is reachable from `start` without traversing through `avoid`.
fn block_reaches_without(func: &Function, start: Block, target: Block, avoid: Block) -> bool {
    if start == target {
        return true;
    }
    if start == avoid {
        return false;
    }
    let mut visited = FxHashSet::default();
    visited.insert(avoid);
    visited.insert(start);
    let mut queue = VecDeque::new();
    queue.push_back(start);
    while let Some(b) = queue.pop_front() {
        for edge in func.block_succs(b) {
            let next = func.edge_target(edge);
            if next == target {
                return true;
            }
            if visited.insert(next) {
                queue.push_back(next);
            }
        }
    }
    false
}

/// Describes a conditional branch block that strictly dominates and gates execution of a target block.
#[derive(Clone, Debug)]
pub(crate) struct GatingBranch {
    #[cfg_attr(not(test), allow(dead_code))]
    pub branch_block: Block,
    pub term_inst: Inst,
    pub cond_inst: Inst,
    /// For `Op::Branch`: `Some(true)` if target is reached only via taken edge, `Some(false)` if only via not-taken edge.
    /// For `Op::Switch`: `None`.
    pub takes_true: Option<bool>,
}

/// Finds all conditional branch/switch blocks strictly dominating `target_block` that actually gate
/// entry into `target_block` (i.e., `target_block` is reachable from one side of the branch, not all sides).
pub(crate) fn find_gating_branches(
    func: &Function,
    _cfg: &Cfg,
    dom: &DomTree,
    target_block: Block,
) -> Vec<GatingBranch> {
    let mut guards = Vec::new();
    let mut cur = dom.idom(target_block);
    let mut seen = FxHashSet::default();
    while let Some(d) = cur {
        if !seen.insert(d) {
            break;
        }
        if let Some(term) = func.terminator(d) {
            match func.op(term) {
                Op::Branch => {
                    let mut edges = func.succ_edges(term);
                    if let (Some(e_taken), Some(e_not_taken)) = (edges.next(), edges.next()) {
                        let t_blk = func.edge_target(e_taken);
                        let f_blk = func.edge_target(e_not_taken);
                        if t_blk != f_blk {
                            let reach_t = block_reaches_without(func, t_blk, target_block, d);
                            let reach_f = block_reaches_without(func, f_blk, target_block, d);
                            if reach_t != reach_f
                                && let Some(&cond) = func.args(term).first()
                            {
                                guards.push(GatingBranch {
                                    branch_block: d,
                                    term_inst: term,
                                    cond_inst: cond,
                                    takes_true: Some(reach_t),
                                });
                            }
                        }
                    }
                }
                Op::Switch => {
                    let mut reach_count = 0usize;
                    let mut total = 0usize;
                    for edge in func.succ_edges(term) {
                        total += 1;
                        let succ = func.edge_target(edge);
                        if block_reaches_without(func, succ, target_block, d) {
                            reach_count += 1;
                        }
                    }
                    if reach_count > 0
                        && reach_count < total
                        && let Some(&sel) = func.args(term).first()
                    {
                        guards.push(GatingBranch {
                            branch_block: d,
                            term_inst: term,
                            cond_inst: sel,
                            takes_true: None,
                        });
                    }
                }
                _ => {}
            }
        }
        cur = dom.idom(d);
    }
    guards.reverse(); // Outer-to-inner dominator order.
    guards
}

/// Unwraps boolean negations (`Not`, `Xor(_, 1)`, `ICmp(Eq, x, 0)`) to reach the underlying comparison.
pub(crate) fn unwrap_condition(func: &Function, mut cond: Inst, mut polarity: bool) -> (Inst, bool) {
    let mut visited = FxHashSet::default();
    while visited.insert(cond) {
        let data = func.inst(cond);
        let args = func.args(cond);
        match data.op {
            Op::Not if args.len() == 1 => {
                cond = args[0];
                polarity = !polarity;
            }
            Op::Xor if args.len() == 2 => {
                if func.const_u64(args[1]) == Some(1) {
                    cond = args[0];
                    polarity = !polarity;
                } else if func.const_u64(args[0]) == Some(1) {
                    cond = args[1];
                    polarity = !polarity;
                } else {
                    break;
                }
            }
            Op::ZExt | Op::Trunc if args.len() == 1 => {
                cond = args[0];
            }
            Op::ICmp if args.len() == 2 => {
                let cc = data.int_cc();
                if matches!(cc, IntCC::Eq | IntCC::Ne) {
                    let other = if func.const_u64(args[1]) == Some(0) {
                        Some(args[0])
                    } else if func.const_u64(args[0]) == Some(0) {
                        Some(args[1])
                    } else {
                        None
                    };
                    if let Some(inner) = other
                        && matches!(func.op(inner), Op::ICmp | Op::FCmp | Op::Not)
                    {
                        cond = inner;
                        if cc == IntCC::Eq {
                            polarity = !polarity;
                        }
                        continue;
                    }
                }
                break;
            }
            _ => break,
        }
    }
    (cond, polarity)
}

/// Formats a value operand nicely (inlining small/hex constants when appropriate).
fn fmt_operand(func: &Function, val: Inst) -> String {
    if let Some(c) = func.const_u64(val) {
        if c < 10 {
            format!("{c}")
        } else {
            format!("{c:#x}")
        }
    } else {
        format!("v{}", val.as_u32())
    }
}

/// Formats a gating branch predicate in readable IR form, e.g. `cmp ule v4, 0x100`.
pub(crate) fn format_guard_predicate(func: &Function, gate: &GatingBranch) -> String {
    let Some(takes_true) = gate.takes_true else {
        return format!("switch v{}", gate.cond_inst.as_u32());
    };
    let (inner, polarity) = unwrap_condition(func, gate.cond_inst, takes_true);
    let data = func.inst(inner);
    let args = func.args(inner);
    match data.op {
        Op::ICmp if args.len() == 2 => {
            let cc = if polarity { data.int_cc() } else { data.int_cc().inverse() };
            format!("cmp {} {}, {}", cc.name(), fmt_operand(func, args[0]), fmt_operand(func, args[1]))
        }
        Op::FCmp if args.len() == 2 => {
            let cc = if polarity { data.float_cc() } else { data.float_cc().inverse() };
            format!("fcmp {} {}, {}", cc.name(), fmt_operand(func, args[0]), fmt_operand(func, args[1]))
        }
        _ => {
            if polarity {
                format!("cond v{} != 0", inner.as_u32())
            } else {
                format!("cond v{} == 0", inner.as_u32())
            }
        }
    }
}

/// Formats a single IR instruction into a concise, human-readable line for `SliceNode::text`.
pub(crate) fn format_inst(
    func: &Function,
    inst: Inst,
    session: Option<&Session>,
    index: Option<&FuncIndex>,
) -> String {
    let data = func.inst(inst);
    let op = data.op;
    let args = func.args(inst);
    let isa = func.isa();
    let mut out = String::new();

    if !data.ty.is_void() {
        let _ = write!(out, "v{}:i{} = ", inst.as_u32(), data.ty.bits());
    }

    match op {
        Op::Const | Op::ConstWide => {
            if let Some(c) = func.const_u64(inst) {
                let _ = write!(out, "const {c:#x}");
            } else if let Some(val) = func.const_value(inst) {
                let _ = write!(out, "const {val}");
            } else {
                out.push_str("const ?");
            }
        }
        Op::EntryReg => {
            let _ = write!(out, "entryreg {}", isa.reg_name(data.reg()));
        }
        Op::GetReg => {
            let _ = write!(out, "getreg {}", isa.reg_name(data.reg()));
        }
        Op::SetReg => {
            let _ = write!(
                out,
                "setreg {}, v{}",
                isa.reg_name(data.reg()),
                args.first().map_or(0, |v| v.as_u32())
            );
        }
        Op::Param => {
            out.push_str("param");
        }
        Op::CallDef | Op::EffectDef => {
            let _ = write!(
                out,
                "{} v{}, {}",
                op.name(),
                args.first().map_or(0, |v| v.as_u32()),
                isa.reg_name(data.reg())
            );
        }
        Op::ICmp if args.len() == 2 => {
            let _ = write!(
                out,
                "cmp {} {}, {}",
                data.int_cc().name(),
                fmt_operand(func, args[0]),
                fmt_operand(func, args[1])
            );
        }
        Op::FCmp if args.len() == 2 => {
            let _ = write!(
                out,
                "fcmp {} {}, {}",
                data.float_cc().name(),
                fmt_operand(func, args[0]),
                fmt_operand(func, args[1])
            );
        }
        Op::Load if !args.is_empty() => {
            let _ = write!(out, "load v{}", args[0].as_u32());
            if let Some(expr) = index.and_then(|idx| idx.addr_of(args[0]))
                && expr.base == AddrBase::Stack
            {
                let _ = write!(out, " [sp{:+x}]", expr.offset);
            }
        }
        Op::Store if args.len() >= 2 => {
            let _ = write!(out, "store v{}, {}", args[0].as_u32(), fmt_operand(func, args[1]));
            if let Some(expr) = index.and_then(|idx| idx.addr_of(args[0]))
                && expr.base == AddrBase::Stack
            {
                let _ = write!(out, " [sp{:+x}]", expr.offset);
            }
        }
        Op::Call | Op::TailCall => {
            let label = resolve_call_target(session, func, inst)
                .map(|c| c.display_name)
                .or_else(|| args.first().map(|v| format!("v{}", v.as_u32())))
                .unwrap_or_else(|| "?".to_string());
            let _ = write!(out, "{} {label}(", op.name());
            let reg_args = FuncIndex::site_reg_args(func, inst);
            for (i, (reg, val)) in reg_args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{}={}", isa.reg_name(*reg), fmt_operand(func, *val));
            }
            out.push(')');
        }
        Op::Return => {
            out.push_str("return");
            let reg_args = FuncIndex::site_reg_args(func, inst);
            if !reg_args.is_empty() {
                out.push_str(" [");
                for (i, (reg, val)) in reg_args.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let _ = write!(out, "{}={}", isa.reg_name(*reg), fmt_operand(func, *val));
                }
                out.push(']');
            }
        }
        Op::Branch => {
            let cond = args.first().map_or_else(|| "?".to_string(), |v| format!("v{}", v.as_u32()));
            let mut edges = func.succ_edges(inst);
            let t = edges.next().map_or(0, |e| func.edge_target(e).index());
            let f = edges.next().map_or(0, |e| func.edge_target(e).index());
            let _ = write!(out, "branch {cond}, b{t}, b{f}");
        }
        Op::Jump => {
            let t = func.succ_edges(inst).next().map_or(0, |e| func.edge_target(e).index());
            let _ = write!(out, "jump b{t}");
        }
        Op::Switch => {
            let sel = args.first().map_or_else(|| "?".to_string(), |v| format!("v{}", v.as_u32()));
            let _ = write!(out, "switch {sel} ({} cases)", func.succ_edges(inst).len());
        }
        _ => {
            out.push_str(op.name());
            for (i, &arg) in args.iter().enumerate() {
                out.push_str(if i == 0 { " " } else { ", " });
                out.push_str(&fmt_operand(func, arg));
            }
        }
    }
    out
}

/// Converts an IR instruction VA to `Option<u64>` (`None` for synthetic instructions).
pub(crate) fn inst_va_opt(func: &Function, inst: Inst) -> Option<u64> {
    let va = func.inst_va(inst);
    (va != SYNTHETIC).then_some(va.0)
}
