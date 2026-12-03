//! Intra-procedural backward and forward SSA slicing.

use std::collections::VecDeque;

use fd_core::Va;
use fd_ir::{Function, Inst, Op, RegId};
use fd_pipeline::Session;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir_util::{
    AbiInfo, AddrBase, AddrExpr, FuncIndex, find_gating_branches, format_inst, inst_va_opt,
    resolve_call_target, symbol_matches, unwrap_condition,
};
use crate::{SliceDirection, SliceNode, SliceOptions, SliceReport};

/// Priority rank for node roles when an instruction is visited multiple ways.
fn role_rank(role: &str) -> u8 {
    match role {
        "anchor" => 6,
        "guard" => 5,
        "sink" => 4,
        "source" => 3,
        "transform" => 2,
        _ => 1,
    }
}

fn set_role(roles: &mut FxHashMap<Inst, &'static str>, inst: Inst, role: &'static str) {
    roles
        .entry(inst)
        .and_modify(|cur| {
            if role_rank(role) > role_rank(cur) {
                *cur = role;
            }
        })
        .or_insert(role);
}

/// Performs backward or forward slicing directly on a lifted IR `Function`.
/// Works both with a real `Session` and with `session = None` for synthetic IR unit tests.
pub(crate) fn slice_ir(
    session: Option<&Session>,
    func: &Function,
    func_name: String,
    func_va: u64,
    opts: &SliceOptions,
) -> Result<SliceReport, String> {
    let abi = session.map_or_else(|| AbiInfo::from_func(func), AbiInfo::from_session);
    let index = FuncIndex::build(func, &abi);

    let anchors = resolve_anchors(session, func, &index, &abi, opts)?;
    if anchors.is_empty() {
        return Err(format!("could not resolve slice anchor in {func_name}"));
    }

    let (mode, roles) = match opts.direction {
        SliceDirection::Backward => ("backward", run_backward_slice(session, func, &index, &abi, &anchors)),
        SliceDirection::Forward => ("forward", run_forward_slice(session, func, &index, &abi, &anchors)),
        SliceDirection::Dataflow => ("dataflow", run_backward_slice(session, func, &index, &abi, &anchors)),
    };

    let nodes = build_slice_nodes(session, func, &index, &roles, opts.max_paths.max(1));
    let guard_count = nodes.iter().filter(|n| n.role == "guard").count();
    let anchor_desc = opts
        .target_var
        .as_deref()
        .map(|s| format!("target `{s}`"))
        .or_else(|| opts.target_inst_va.map(|va| format!("va {va:#x}")))
        .unwrap_or_else(|| "default anchor".to_string());

    let summary = format!(
        "{mode} slice of {func_name} ({func_va:#x}) from {anchor_desc}: {} nodes ({guard_count} guard(s))",
        nodes.len()
    );

    Ok(SliceReport {
        mode: mode.to_string(),
        function_name: Some(func_name),
        function_va: Some(func_va),
        profile: opts.profile.clone(),
        slice_nodes: nodes,
        dataflow_paths: Vec::new(),
        summary,
    })
}

fn resolve_anchors(
    session: Option<&Session>,
    func: &Function,
    index: &FuncIndex,
    abi: &AbiInfo,
    opts: &SliceOptions,
) -> Result<Vec<Inst>, String> {
    // 1. Anchor by explicit machine instruction VA.
    if let Some(target_va) = opts.target_inst_va {
        let mut at_va: Vec<Inst> = Vec::new();
        for block in func.blocks() {
            for inst in func.block_insts(block) {
                if func.inst_va(inst) == Va(target_va) {
                    at_va.push(inst);
                }
            }
        }
        if at_va.is_empty() {
            // Find closest instruction VA in the function if exact VA was folded/elided.
            let mut best: Option<(u64, Inst)> = None;
            for block in func.blocks() {
                for inst in func.block_insts(block) {
                    if let Some(va) = inst_va_opt(func, inst) {
                        let dist = va.abs_diff(target_va);
                        if best.is_none_or(|(d, _)| dist < d) {
                            best = Some((dist, inst));
                        }
                    }
                }
            }
            if let Some((_, inst)) = best {
                return Ok(vec![inst]);
            }
            return Err(format!("no instruction found at VA {target_va:#x}"));
        }
        if let Some(ref var) = opts.target_var {
            let filtered: Vec<Inst> = at_va
                .iter()
                .copied()
                .filter(|&i| format_inst(func, i, session, Some(index)).to_ascii_lowercase().contains(&var.to_ascii_lowercase()))
                .collect();
            if !filtered.is_empty() {
                return Ok(filtered);
            }
        }
        // Pick the highest-signal instruction at this machine VA.
        let picked = pick_best_inst_at_va(func, &at_va);
        return Ok(vec![picked]);
    }

    // 2. Anchor by target_var: SSA value id ("v12"), callee name ("memcpy"), register ("rdi"), or text substring.
    if let Some(ref raw_target) = opts.target_var {
        let target = raw_target.trim();
        if !target.is_empty() {
            // 2a. Exact SSA value id: `v12`, `%12`, or `12`.
            let id_str = target.strip_prefix('v').or_else(|| target.strip_prefix('%')).unwrap_or(target);
            if !id_str.is_empty()
                && id_str.chars().all(|c| c.is_ascii_digit())
                && let Ok(num) = id_str.parse::<u32>()
            {
                let inst = Inst::from_u32(num);
                if (inst.index() < func.num_insts()) && func.inst_block(inst).is_some() {
                    return Ok(vec![inst]);
                }
            }

            // 2b. Call target name match (exact normalized match first, then substring).
            let call_matches = find_matching_calls(session, func, target);
            if !call_matches.is_empty() {
                if opts.direction == SliceDirection::Forward {
                    let mut out = Vec::new();
                    for call in call_matches {
                        out.push(call);
                        for def in index.call_defs(func, call) {
                            if !out.contains(&def) {
                                out.push(def);
                            }
                        }
                    }
                    return Ok(out);
                }
                return Ok(call_matches);
            }

            // 2c. Register name match (e.g. "rdi", "rax", "rsi").
            if let Some(reg) = find_reg_case_insensitive(func, target) {
                let reg_anchors = find_reg_anchors(func, reg, opts.direction);
                if !reg_anchors.is_empty() {
                    return Ok(reg_anchors);
                }
            }

            // 2d. Fallback substring match on formatted IR instruction text.
            let needle = target.to_ascii_lowercase();
            let mut matches = Vec::new();
            for block in func.blocks() {
                for inst in func.block_insts(block) {
                    let text = format_inst(func, inst, session, Some(index)).to_ascii_lowercase();
                    if text.contains(&needle) {
                        matches.push(inst);
                    }
                }
            }
            if !matches.is_empty() {
                // Keep first match for forward, last match for backward (most natural anchor).
                return Ok(match opts.direction {
                    SliceDirection::Forward => vec![matches[0]],
                    SliceDirection::Backward | SliceDirection::Dataflow => vec![*matches.last().unwrap()],
                });
            }

            return Err(format!("slice target `{target}` not found in function"));
        }
    }

    // 3. Default anchor when neither target_var nor target_inst_va is given.
    match opts.direction {
        SliceDirection::Backward | SliceDirection::Dataflow => {
            let mut returns = Vec::new();
            let mut last_call = None;
            let mut last_term = None;
            for block in func.blocks() {
                for inst in func.block_insts(block) {
                    match func.op(inst) {
                        Op::Return => returns.push(inst),
                        Op::Call | Op::TailCall => last_call = Some(inst),
                        op if op.is_terminator() => last_term = Some(inst),
                        _ => {}
                    }
                }
            }
            if !returns.is_empty() {
                Ok(returns)
            } else if let Some(call) = last_call {
                Ok(vec![call])
            } else if let Some(term) = last_term {
                Ok(vec![term])
            } else {
                Err("function contains no instructions to anchor backward slice".to_string())
            }
        }
        SliceDirection::Forward => {
            let mut entry_params = Vec::new();
            let mut first_call = None;
            let mut first_inst = None;
            for block in func.blocks() {
                for inst in func.block_insts(block) {
                    if first_inst.is_none() {
                        first_inst = Some(inst);
                    }
                    let data = func.inst(inst);
                    if data.op == Op::EntryReg
                        && Some(data.reg()) != abi.sp
                        && abi.int_args.contains(&data.reg())
                    {
                        entry_params.push(inst);
                    } else if first_call.is_none() && matches!(data.op, Op::Call | Op::CallDef) {
                        first_call = Some(inst);
                    }
                }
            }
            if !entry_params.is_empty() {
                Ok(vec![entry_params[0]])
            } else if let Some(c) = first_call {
                Ok(vec![c])
            } else if let Some(i) = first_inst {
                Ok(vec![i])
            } else {
                Err("function contains no instructions to anchor forward slice".to_string())
            }
        }
    }
}

fn pick_best_inst_at_va(func: &Function, insts: &[Inst]) -> Inst {
    let priority = |op: Op| -> u8 {
        match op {
            Op::Call | Op::TailCall => 7,
            Op::Store => 6,
            Op::Return => 5,
            Op::Branch | Op::Switch => 4,
            Op::ICmp | Op::FCmp => 3,
            Op::Load => 2,
            Op::Const | Op::ConstWide | Op::Nop => 0,
            _ => 1,
        }
    };
    let mut best = insts[0];
    let mut best_p = priority(func.op(best));
    for &inst in &insts[1..] {
        let p = priority(func.op(inst));
        if p >= best_p {
            best = inst;
            best_p = p;
        }
    }
    best
}

fn find_matching_calls(session: Option<&Session>, func: &Function, target: &str) -> Vec<Inst> {
    let mut exact = Vec::new();
    let mut substr = Vec::new();
    let needle = target.to_ascii_lowercase();
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            if matches!(func.op(inst), Op::Call | Op::TailCall)
                && let Some(resolved) = resolve_call_target(session, func, inst)
            {
                if symbol_matches(&resolved.display_name, target) {
                    exact.push(inst);
                } else if resolved.display_name.to_ascii_lowercase().contains(&needle)
                    || resolved.normalized.contains(&needle)
                {
                    substr.push(inst);
                }
            }
        }
    }
    if !exact.is_empty() { exact } else { substr }
}

fn find_reg_case_insensitive(func: &Function, name: &str) -> Option<RegId> {
    func.isa()
        .regs
        .iter()
        .position(|r| r.name.eq_ignore_ascii_case(name))
        .map(|i| RegId(i as u16))
}

fn find_reg_anchors(func: &Function, reg: RegId, dir: SliceDirection) -> Vec<Inst> {
    let mut entry_regs = Vec::new();
    let mut call_defs = Vec::new();
    let mut call_reads = Vec::new();
    let mut ret_reads = Vec::new();
    let mut get_set = Vec::new();

    for block in func.blocks() {
        for inst in func.block_insts(block) {
            let data = func.inst(inst);
            match data.op {
                Op::EntryReg if data.reg() == reg => entry_regs.push(inst),
                Op::CallDef | Op::EffectDef if data.reg() == reg => call_defs.push(inst),
                Op::GetReg | Op::SetReg if data.reg() == reg => get_set.push(inst),
                Op::Call | Op::TailCall => {
                    for (r, val) in FuncIndex::site_reg_args(func, inst) {
                        if r == reg {
                            call_reads.push(val);
                        }
                    }
                }
                Op::Return => {
                    for (r, val) in FuncIndex::site_reg_args(func, inst) {
                        if r == reg {
                            ret_reads.push(val);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    match dir {
        SliceDirection::Forward => {
            if !entry_regs.is_empty() {
                entry_regs
            } else if !call_defs.is_empty() {
                vec![call_defs[0]]
            } else if !get_set.is_empty() {
                vec![get_set[0]]
            } else if !call_reads.is_empty() {
                vec![call_reads[0]]
            } else {
                ret_reads
            }
        }
        SliceDirection::Backward | SliceDirection::Dataflow => {
            if !ret_reads.is_empty() {
                ret_reads
            } else if !call_reads.is_empty() {
                vec![*call_reads.last().unwrap()]
            } else if !call_defs.is_empty() {
                vec![*call_defs.last().unwrap()]
            } else if !get_set.is_empty() {
                vec![*get_set.last().unwrap()]
            } else {
                entry_regs
            }
        }
    }
}

fn run_backward_slice(
    session: Option<&Session>,
    func: &Function,
    index: &FuncIndex,
    abi: &AbiInfo,
    anchors: &[Inst],
) -> FxHashMap<Inst, &'static str> {
    let mut roles: FxHashMap<Inst, &'static str> = FxHashMap::default();
    let mut visited: FxHashSet<Inst> = FxHashSet::default();
    let mut queue: VecDeque<Inst> = VecDeque::new();
    let mut guard_blocks_done: FxHashSet<fd_ir::Block> = FxHashSet::default();

    // Precompute stack buffers touched by calls (for linking `read(fd, &buf, n)` -> `memcpy(dst, &buf, len)`).
    let stack_calls = collect_stack_buffer_calls(func, index, abi);

    for &anchor in anchors {
        set_role(&mut roles, anchor, "anchor");
        if visited.insert(anchor) {
            queue.push_back(anchor);
        }
        // Include dominating gating branches for every anchor block.
        if let Some(blk) = func.inst_block(anchor)
            && guard_blocks_done.insert(blk)
        {
            enqueue_gating_guards(func, index, blk, &mut roles, &mut visited, &mut queue);
        }
    }

    while let Some(inst) = queue.pop_front() {
        let data = func.inst(inst);
        let op = data.op;
        let args = func.args(inst);

        // 1. Follow direct value operands.
        let operands: &[Inst] = match op {
            Op::Call | Op::TailCall => {
                // Skip constant direct target operand so slices stay focused on data arguments.
                if let Some(&first) = args.first()
                    && func.const_u64(first).is_some()
                {
                    &args[1..]
                } else {
                    args
                }
            }
            _ => args,
        };

        for &arg in operands {
            if func.inst_block(arg).is_none() || matches!(func.op(arg), Op::Const | Op::ConstWide | Op::Nop) {
                continue;
            }
            let arg_role = classify_backward_role(session, func, abi, arg);
            set_role(&mut roles, arg, arg_role);
            if visited.insert(arg) {
                queue.push_back(arg);
            }
        }

        // 2. For SSA block parameters (`Op::Param`), follow all incoming edge values and gating preds.
        if op == Op::Param {
            for (pred_blk, _, incoming) in index.param_incomings(func, inst) {
                if func.inst_block(incoming).is_some()
                    && !matches!(func.op(incoming), Op::Const | Op::ConstWide | Op::Nop)
                {
                    let r = classify_backward_role(session, func, abi, incoming);
                    set_role(&mut roles, incoming, r);
                    if visited.insert(incoming) {
                        queue.push_back(incoming);
                    }
                }
                if let Some(term) = func.terminator(pred_blk)
                    && matches!(func.op(term), Op::Branch | Op::Switch)
                    && let Some(&cond) = func.args(term).first()
                {
                    set_role(&mut roles, term, "guard");
                    visited.insert(term);
                    if func.inst_block(cond).is_some() {
                        set_role(&mut roles, cond, "guard");
                        if visited.insert(cond) {
                            queue.push_back(cond);
                        }
                    }
                }
            }
        }

        // 3. Stack/memory alias links: `Op::Load` <- reaching `Op::Store` at same `(base, offset)`
        //    or earlier `Call` writing to the same stack buffer.
        if op == Op::Load
            && let Some(&addr) = args.first()
        {
            let expr = index.resolve_addr(func, abi, addr);
            if let Some(stores) = index.stores_by_addr.get(&expr) {
                for &store in stores {
                    if index.can_reach_inst(func, store, inst) {
                        set_role(&mut roles, store, "transform");
                        if visited.insert(store) {
                            queue.push_back(store);
                        }
                    }
                }
            }
            if expr.base == AddrBase::Stack {
                for &(call_off, call_inst) in &stack_calls {
                    if expr.offset >= call_off
                        && expr.offset < call_off + 4096
                        && index.can_reach_inst(func, call_inst, inst)
                    {
                        set_role(&mut roles, call_inst, "source");
                        if visited.insert(call_inst) {
                            queue.push_back(call_inst);
                        }
                    }
                }
            }
        }

        // 4. If a Call/TailCall takes a stack buffer pointer argument, link backwards to stores/calls
        //    that populated that stack buffer.
        if matches!(op, Op::Call | Op::TailCall) {
            for &arg in args.iter().skip(1) {
                let expr = index.resolve_addr(func, abi, arg);
                if expr.base == AddrBase::Stack {
                    for &(store_off, store_inst) in &index.stack_stores {
                        if store_off >= expr.offset
                            && store_off < expr.offset + 256
                            && index.can_reach_inst(func, store_inst, inst)
                        {
                            set_role(&mut roles, store_inst, "transform");
                            if visited.insert(store_inst) {
                                queue.push_back(store_inst);
                            }
                        }
                    }
                    for &(call_off, call_inst) in &stack_calls {
                        if call_inst != inst
                            && call_off == expr.offset
                            && index.can_reach_inst(func, call_inst, inst)
                        {
                            set_role(&mut roles, call_inst, "source");
                            if visited.insert(call_inst) {
                                queue.push_back(call_inst);
                            }
                        }
                    }
                }
            }
        }
    }

    roles
}

fn enqueue_gating_guards(
    func: &Function,
    index: &FuncIndex,
    block: fd_ir::Block,
    roles: &mut FxHashMap<Inst, &'static str>,
    visited: &mut FxHashSet<Inst>,
    queue: &mut VecDeque<Inst>,
) {
    for gate in find_gating_branches(func, &index.cfg, &index.dom, block) {
        set_role(roles, gate.term_inst, "guard");
        visited.insert(gate.term_inst);
        if func.inst_block(gate.cond_inst).is_some()
            && !matches!(func.op(gate.cond_inst), Op::Const | Op::ConstWide)
        {
            set_role(roles, gate.cond_inst, "guard");
            if visited.insert(gate.cond_inst) {
                queue.push_back(gate.cond_inst);
            }
            let (inner, _) = unwrap_condition(func, gate.cond_inst, true);
            if inner != gate.cond_inst && func.inst_block(inner).is_some() {
                set_role(roles, inner, "guard");
                if visited.insert(inner) {
                    queue.push_back(inner);
                }
            }
        }
    }
}

fn run_forward_slice(
    session: Option<&Session>,
    func: &Function,
    index: &FuncIndex,
    abi: &AbiInfo,
    anchors: &[Inst],
) -> FxHashMap<Inst, &'static str> {
    let mut roles: FxHashMap<Inst, &'static str> = FxHashMap::default();
    let mut visited: FxHashSet<Inst> = FxHashSet::default();
    let mut queue: VecDeque<Inst> = VecDeque::new();
    let stack_calls = collect_stack_buffer_calls(func, index, abi);

    for &anchor in anchors {
        set_role(&mut roles, anchor, "anchor");
        if visited.insert(anchor) {
            queue.push_back(anchor);
        }
        // If anchoring on a Call, also seed its CallDef projections and any stack buffer it populates.
        if matches!(func.op(anchor), Op::Call | Op::TailCall) {
            for def in index.call_defs(func, anchor) {
                set_role(&mut roles, def, "transform");
                if visited.insert(def) {
                    queue.push_back(def);
                }
            }
            for &(call_off, call_inst) in &stack_calls {
                if call_inst == anchor {
                    enqueue_stack_consumers(func, index, call_off, anchor, &stack_calls, &mut roles, &mut visited, &mut queue);
                }
            }
        }
    }

    while let Some(inst) = queue.pop_front() {
        // 1. Follow all SSA users via `Uses`.
        for user in index.uses.users(inst) {
            if func.inst_block(user).is_none() || func.op(user) == Op::Nop {
                continue;
            }
            let user_op = func.op(user);
            match user_op {
                Op::Jump => {
                    for param in index.edge_params_fed_by(func, user, inst) {
                        set_role(&mut roles, param, "transform");
                        if visited.insert(param) {
                            queue.push_back(param);
                        }
                    }
                }
                Op::Branch | Op::Switch => {
                    // Direct condition use marks guard; edge-arg use forwards to block param.
                    if func.args(user).first() == Some(&inst) {
                        set_role(&mut roles, user, "guard");
                        visited.insert(user);
                    }
                    for param in index.edge_params_fed_by(func, user, inst) {
                        set_role(&mut roles, param, "transform");
                        if visited.insert(param) {
                            queue.push_back(param);
                        }
                    }
                }
                Op::Store => {
                    set_role(&mut roles, user, "transform");
                    if visited.insert(user) {
                        queue.push_back(user);
                    }
                    // If `inst` is the stored value (args[1]), propagate across memory alias to reaching Loads & Calls.
                    let sargs = func.args(user);
                    if sargs.len() >= 2 && sargs[1] == inst {
                        let expr = index.resolve_addr(func, abi, sargs[0]);
                        if let Some(loads) = index.loads_by_addr.get(&expr) {
                            for &load in loads {
                                if index.can_reach_inst(func, user, load) {
                                    set_role(&mut roles, load, "transform");
                                    if visited.insert(load) {
                                        queue.push_back(load);
                                    }
                                }
                            }
                        }
                        if expr.base == AddrBase::Stack {
                            enqueue_stack_consumers(
                                func,
                                index,
                                expr.offset,
                                user,
                                &stack_calls,
                                &mut roles,
                                &mut visited,
                                &mut queue,
                            );
                        }
                    }
                }
                Op::Call | Op::TailCall => {
                    let is_sink = resolve_call_target(session, func, user).is_some_and(|c| {
                        crate::dataflow::is_known_sink(&c.normalized)
                    });
                    set_role(&mut roles, user, if is_sink { "sink" } else { "stmt" });
                    if visited.insert(user) {
                        // Also propagate through non-sink call return values (e.g. `strlen`, `atoi`).
                        if !is_sink {
                            for def in index.call_defs(func, user) {
                                set_role(&mut roles, def, "transform");
                                if visited.insert(def) {
                                    queue.push_back(def);
                                }
                            }
                        }
                    }
                }
                Op::Return => {
                    set_role(&mut roles, user, "sink");
                    visited.insert(user);
                }
                Op::ICmp | Op::FCmp => {
                    let feeds_branch = index.uses.users(user).any(|u| {
                        func.inst_block(u).is_some()
                            && matches!(func.op(u), Op::Branch | Op::Switch | Op::Not | Op::Xor)
                    });
                    set_role(&mut roles, user, if feeds_branch { "guard" } else { "transform" });
                    if visited.insert(user) {
                        queue.push_back(user);
                    }
                }
                _ => {
                    set_role(&mut roles, user, "transform");
                    if visited.insert(user) {
                        queue.push_back(user);
                    }
                }
            }
        }
    }

    roles
}

#[allow(clippy::too_many_arguments)]
fn enqueue_stack_consumers(
    func: &Function,
    index: &FuncIndex,
    base_off: i64,
    producer: Inst,
    stack_calls: &[(i64, Inst)],
    roles: &mut FxHashMap<Inst, &'static str>,
    visited: &mut FxHashSet<Inst>,
    queue: &mut VecDeque<Inst>,
) {
    for &(load_off, load_inst) in &index.stack_loads {
        if load_off >= base_off
            && load_off < base_off + 256
            && index.can_reach_inst(func, producer, load_inst)
        {
            set_role(roles, load_inst, "transform");
            if visited.insert(load_inst) {
                queue.push_back(load_inst);
            }
        }
    }
    for &(call_off, call_inst) in stack_calls {
        if call_inst != producer
            && call_off == base_off
            && index.can_reach_inst(func, producer, call_inst)
        {
            set_role(roles, call_inst, "stmt");
            if visited.insert(call_inst) {
                queue.push_back(call_inst);
            }
        }
    }
}

/// Collects `(stack_offset, call_inst)` for every call that receives a stack-relative address argument.
fn collect_stack_buffer_calls(
    func: &Function,
    index: &FuncIndex,
    abi: &AbiInfo,
) -> Vec<(i64, Inst)> {
    let mut out = Vec::new();
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            if matches!(func.op(inst), Op::Call | Op::TailCall) {
                for &arg in func.args(inst).iter().skip(1) {
                    let expr = index.resolve_addr(func, abi, arg);
                    if expr.base == AddrBase::Stack && expr.offset != 0 {
                        out.push((expr.offset, inst));
                    }
                }
            }
        }
    }
    out
}

fn classify_backward_role(
    session: Option<&Session>,
    func: &Function,
    abi: &AbiInfo,
    inst: Inst,
) -> &'static str {
    let data = func.inst(inst);
    match data.op {
        Op::EntryReg if Some(data.reg()) != abi.sp => "source",
        Op::Call | Op::TailCall => {
            if let Some(c) = resolve_call_target(session, func, inst) {
                if crate::dataflow::is_known_source(&c.normalized) {
                    return "source";
                }
                if crate::dataflow::is_known_sink(&c.normalized) {
                    return "sink";
                }
            }
            "stmt"
        }
        Op::ICmp | Op::FCmp | Op::Branch | Op::Switch => "guard",
        Op::Return => "sink",
        _ => "transform",
    }
}

/// Converts a set of `(Inst -> role)` into deterministic program-ordered `SliceNode`s, capped at `max_nodes`.
pub(crate) fn build_slice_nodes(
    session: Option<&Session>,
    func: &Function,
    index: &FuncIndex,
    roles: &FxHashMap<Inst, &'static str>,
    max_nodes: usize,
) -> Vec<SliceNode> {
    let mut entries: Vec<(usize, usize, Inst, &'static str)> = roles
        .iter()
        .filter(|&(inst, _)| func.inst_block(*inst).is_some())
        .map(|(&inst, &role)| {
            let (b, i) = index.loc(inst);
            (b, i, inst, role)
        })
        .collect();

    entries.sort_unstable_by_key(|&(b, i, inst, _)| (b, i, inst.as_u32()));

    if entries.len() > max_nodes {
        // Always retain anchors, guards, sources, and sinks first if truncating.
        let mut priority_idx: Vec<usize> = (0..entries.len()).collect();
        priority_idx.sort_by_key(|&k| (std::cmp::Reverse(role_rank(entries[k].3)), k));
        priority_idx.truncate(max_nodes);
        priority_idx.sort_unstable();
        entries = priority_idx.into_iter().map(|k| entries[k]).collect();
    }

    entries
        .into_iter()
        .map(|(block_id, inst_index, inst, role)| SliceNode {
            block_id,
            inst_index,
            va: inst_va_opt(func, inst),
            role: role.to_string(),
            text: format_inst(func, inst, session, Some(index)),
        })
        .collect()
}

/// Helper to check whether `expr` is stack-based for alias diagnostics.
#[allow(dead_code)]
pub(crate) fn is_stack_addr(expr: AddrExpr) -> bool {
    expr.base == AddrBase::Stack
}
