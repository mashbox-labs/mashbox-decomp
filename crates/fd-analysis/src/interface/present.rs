//! The presentation: parameters, per-call arguments and results (INTERFACE.md section 3). Nothing
//! here changes the IR or the summary's sound sets.

use fd_ir::{AbiDesc, Block, Cfg, Function, Inst, Op, RegId, RegSet, UndefReason};

use super::exits::{Exits, Walk};
use super::format::{printf_args, scanf_args};
use super::reads::{LIKELY, RESULT, Relevance, SEMANTIC, callee_read_bits};
use super::{
    Arg, CallArgs, Callee, CalleeKind, EXTRA_CALL, EXTRA_INDIRECT_CALL, EXTRA_JUMP, EXTRA_OTHER,
    EXTRA_TAIL_CALL, Evidence, FuncResult, Interface, InterfaceContext, InterfaceStats, Loc, Param,
    ParamShape, Proto, ResultDemand, ResultKind, ResultShape, ResultUse, Summary, ValueClass, VarRule,
    likely_read_bits,
};
use crate::stack::{Area, Base, FrameInfo, MemoryReason, SlotKind};

#[derive(Default)]
pub(crate) struct PresentScratch {
    /// Stack slots (bit `k`: the slot `k` after the register positions) of the function's own
    /// incoming arguments that a tail call hands on unchanged to a callee that reads them.
    handed_stack: u32,
    /// Per block: registers that may still hold their entry value at the block's start (no call
    /// or unknown effect has written or clobbered them on some path from the entry).
    untouched: Vec<RegSet>,
    walk: Walk,
    /// Per call and tail call (in `Interface::calls` order): the snapshot registers whose use is
    /// semantic, and those that are only `likely` arguments (the prepared-prefix rule).
    semantic_slots: Vec<(RegSet, RegSet)>,
    likely_roots: Vec<Inst>,
    direct: Vec<u8>,
    /// `FrameInfo::calls` by instruction: (call, index), sorted.
    call_index: Vec<(Inst, u32)>,
    /// Per argument slot: the bits of the entry value the semantic and result markings demand.
    entry_bits: [u128; 16],
    /// The `va_start` register save area: first saved integer slot, and the area's entry offset.
    variadic: Option<(usize, i64)>,
    order: Vec<usize>,
    classes: Vec<ValueClass>,
    /// Per value: 1 when it reaches, unchanged (through block parameters), a `Return`'s slot of
    /// the ABI's first integer or vector result register.
    returned: Vec<u8>,
    dead: DeadSlice,
    /// Per value: its uses (operands and edge arguments of instructions in blocks).
    use_count: Vec<u32>,
    /// `InterfaceContext::extra_params` of the function being presented.
    own_extra: u16,
    /// Argument registers whose entry value the function hands on, untouched, in a call whose
    /// stack arguments prove the register positions (Win64): `likely` parameters.
    positioned: RegSet,
}

/// Bits of a register parameter used through `trunc`/`extract` only.
#[derive(Clone, Copy, Default)]
struct Width {
    max: u16,
}

/// What [`present`] needs to know about the result decision.
struct OwnResult {
    /// The printed result register.
    regs: RegSet,
    /// The weak candidate a `void` text leaves out: a call's result that reaches it is passed
    /// on to this function's callers, should one of them read it.
    candidate: Option<RegId>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn present(
    func: &Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    ctx: &InterfaceContext,
    frame: &FrameInfo,
    exits: &Exits,
    summary: &mut Summary,
    out: &mut Interface,
    marks: &mut Relevance,
    s: &mut PresentScratch,
    stats: &mut InterfaceStats,
) {
    untouched_since_entry(func, cfg, &mut s.untouched);
    s.own_extra = ctx.extra_params;
    s.positioned = RegSet::EMPTY;
    s.dead.sp = Some(abi.sp);
    s.use_count.clear();
    s.use_count.resize(func.num_insts(), 0);
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            func.for_each_use(inst, |v| {
                if let Some(n) = s.use_count.get_mut(v.index()) {
                    *n += 1;
                }
            });
        }
    }
    s.call_index.clear();
    s.call_index.extend(frame.calls.iter().enumerate().map(|(i, c)| (c.inst, i as u32)));
    s.call_index.sort_unstable();
    let mut forwarded_params = RegSet::EMPTY;
    s.semantic_slots.clear();
    for &block in cfg.rpo() {
        let mut untouched = s.untouched.get(block.index()).copied().unwrap_or(RegSet::EMPTY);
        for inst in func.block_insts(block) {
            let op = func.op(inst);
            if matches!(op, Op::Call | Op::TailCall) {
                let semantic =
                    call_args(func, cfg, abi, ctx, frame, inst, untouched, out, s, &mut forwarded_params);
                s.semantic_slots.push(semantic);
                stats.calls += 1;
            }
            if matches!(op, Op::Call | Op::Unknown) {
                let site = func.site(func.inst(inst).site());
                untouched = untouched.difference(site.writes).difference(site.clobbers);
            }
        }
    }

    // Semantic uses, then the uses by the printed result. The stores of a `va_start` save area
    // are no use of the registers they save (they are the variadic mechanism).
    s.variadic = variadic_start(func, abi);
    let sp =
        func.block_insts(func.entry()).find(|&i| func.op(i) == Op::EntryReg && func.inst(i).reg() == abi.sp);
    marks.reset(func);
    s.likely_roots.clear();
    let mut call_index = 0;
    for &block in cfg.rpo() {
        for inst in func.block_insts(block) {
            if s.variadic.is_some_and(|(_, base)| saves_argument(func, abi, sp, inst, base)) {
                continue;
            }
            if marks.common_roots(func, inst, SEMANTIC) {
                continue;
            }
            match func.op(inst) {
                Op::Call | Op::TailCall => {
                    let (slots, likely) =
                        s.semantic_slots.get(call_index).copied().unwrap_or((RegSet::EMPTY, RegSet::EMPTY));
                    call_index += 1;
                    let site = func.site(func.inst(inst).site());
                    let callee = ctx.callees.map_or(Callee::Unknown, |c| {
                        c.callee(func.inst_va(inst), site.target, func.op(inst) == Op::TailCall)
                    });
                    let regs = func.site_reads(func.inst(inst).site());
                    let head = func.args(inst).len() - regs.len();
                    for i in 0..head {
                        marks.push(func.args(inst)[i], SEMANTIC);
                    }
                    for (i, &reg) in regs.iter().enumerate() {
                        if slots.contains(reg) {
                            // The presented widths pass through wrappers like the sound ones,
                            // with the callee's likely width where nothing narrower is proven (a
                            // parameter its body does not use: the narrowest).
                            let bits = callee_read_bits(abi, &callee, reg).or_else(|| match callee {
                                Callee::Summary(..) => likely_read_bits(abi, &callee, reg, Some(8)),
                                _ => None,
                            });
                            match bits {
                                None => marks.push(func.args(inst)[head + i], SEMANTIC),
                                Some(bits) => {
                                    marks.push_low(func.args(inst)[head + i], SEMANTIC, u32::from(bits))
                                }
                            }
                        } else if likely.contains(reg) {
                            s.likely_roots.push(func.args(inst)[head + i]);
                        }
                    }
                }
                Op::IndirectJump => marks.push(func.args(inst)[0], SEMANTIC),
                _ => {}
            }
        }
    }
    marks.propagate(func, cfg, SEMANTIC);
    record_entry_bits(func, abi, marks, &mut s.entry_bits, true);
    // Separately: a work list holds the roots of one marking at a time.
    for &root in &s.likely_roots {
        marks.push(root, LIKELY);
    }
    marks.propagate(func, cfg, LIKELY);
    record_entry_bits(func, abi, marks, &mut s.entry_bits, false);
    let own =
        decide_result(func, cfg, abi, ctx, exits, out, marks, &mut s.returned, &mut s.walk, &mut s.dead);
    for exit in cfg.rpo().iter().filter_map(|&b| func.terminator(b)) {
        if func.op(exit) != Op::Return {
            continue;
        }
        let regs = func.site_reads(func.inst(exit).site());
        // A narrow result (a `double` in `xmm0`) is all the callers read of its register.
        let bits = u32::from(out.result.shape.bits);
        for (i, &reg) in regs.iter().enumerate() {
            if own.regs.contains(reg) {
                let full = func.ty(func.args(exit)[i]).bits();
                if bits != 0 && bits < full {
                    marks.push_low(func.args(exit)[i], RESULT, bits);
                } else {
                    marks.push(func.args(exit)[i], RESULT);
                }
            }
        }
    }
    marks.propagate(func, cfg, RESULT);
    record_entry_bits(func, abi, marks, &mut s.entry_bits, false);

    direct_uses(func, marks, out, &s.semantic_slots, &mut s.direct);
    // What reaches a weak candidate at a return (no marking: a `void` text has no result that
    // could prove a parameter).
    s.returned.clear();
    if let Some(reg) = own.candidate {
        returned_values(func, cfg, &[reg], &mut s.returned, &mut s.walk);
    }
    call_results(func, abi, ctx, out, marks, &s.direct, own.candidate.map(|reg| (reg, &s.returned[..])));
    s.handed_stack = handed_stack(abi, out);
    params(func, cfg, abi, ctx, frame, out, marks, forwarded_params, RegSet::EMPTY, summary.reads, s);
    unread_values_from_parameters(func, abi, out);
    tail_calls_pass_parameters(func, abi, out);
    self_calls(func, abi, frame, &s.call_index, out);
    summary.params = shape_of(abi, out);
    summary.params.stack_unread = stack_unread(abi, frame, summary.params.stack_slots) & !s.handed_stack;
    // The callers see a weak candidate as the value it may be: one that reads the register
    // prints the call's result, and return demand then prints the value here.
    summary.result = out.result.candidate.unwrap_or(out.result.shape);
    for call in &out.calls {
        match call.callee {
            CalleeKind::Summary => stats.calls_summary += 1,
            CalleeKind::Proto => stats.calls_proto += 1,
            CalleeKind::Unknown => stats.calls_unknown += 1,
        }
        if call.evidence == Evidence::Proven && call.callee != CalleeKind::Unknown {
            stats.calls_proven += 1;
        }
    }
}

/// A tail call of a callee nothing is known about (`jmp [rax+0x28]`) passes the function's own
/// register parameters that are still in their registers: the jump hands the callee the
/// function's arguments in place, and the prepared prefix, which only sees what the function
/// set, ends before them (`return procs[type(tile)]->status(tile, mode, sub_mode, side);`
/// printed as a call without arguments). The guessed list is extended to the last such
/// parameter (integer registers; Win64: positions); a position between that holds what a call
/// left passes nothing.
fn tail_calls_pass_parameters(func: &Function, abi: &AbiDesc, out: &mut Interface) {
    let own = |reg: RegId| out.params.iter().any(|p| p.loc == Loc::Reg(reg));
    for index in 0..out.calls.len() {
        let call = out.calls[index];
        if !call.tail || !call.guessed || call.presented || call.variadic_from.is_some() {
            continue;
        }
        let still_own = |reg: RegId| {
            own(reg)
                && snapshot_value(func, call.call, reg)
                    .is_some_and(|v| func.op(v) == Op::EntryReg && func.inst(v).reg() == reg)
        };
        // The register chosen for each position, and the last one that passes a parameter.
        let position_reg = |pos: usize| {
            let int = abi.int_args[pos];
            match abi.vec_args.get(pos) {
                Some(&vec) if abi.args_share_positions && !still_own(int) && still_own(vec) => vec,
                _ => int,
            }
        };
        let Some(top) = (0..abi.int_args.len()).rev().find(|&pos| still_own(position_reg(pos))) else {
            continue;
        };
        // The leading register arguments the list has (System V: the integer ones).
        let (start, len) = (call.args.0 as usize, call.args.1 as usize);
        let listed = out
            .args
            .get(start..start + len)
            .unwrap_or(&[])
            .iter()
            .take_while(|a| match a.loc {
                Loc::Reg(reg) => abi.args_share_positions || abi.int_args.contains(&reg),
                Loc::Stack(_) => false,
            })
            .count();
        if listed > top || start + listed > out.args.len() {
            continue;
        }
        let added = top + 1 - listed;
        let at = start + listed;
        for pos in (listed..=top).rev() {
            let reg = position_reg(pos);
            let value = snapshot_value(func, call.call, reg).filter(|&v| !is_clobber_of(func, v, reg));
            out.args.insert(
                at,
                Arg {
                    loc: Loc::Reg(reg),
                    value,
                    store: None,
                    store_removable: false,
                    unread: false,
                    slot: None,
                    name: None,
                    bits: 0,
                    likely_bits: 0,
                },
            );
        }
        for other in out.calls.iter_mut() {
            for range in [&mut other.args, &mut other.shown] {
                if range.0 as usize >= at && !(other.call == call.call && range.0 as usize == start) {
                    range.0 += added as u32;
                }
            }
        }
        let this = &mut out.calls[index];
        let same = this.shown == this.args;
        this.args.1 += added as u32;
        if same {
            this.shown = this.args;
        }
    }
}

/// A call of the function itself (its own call-graph cycle: no summary) takes the arguments of
/// the parameter list just decided, with that list's evidence, and returns its result.
fn self_calls(
    func: &Function,
    abi: &AbiDesc,
    frame: &FrameInfo,
    call_index: &[(Inst, u32)],
    out: &mut Interface,
) {
    let rab = i64::from(abi.return_address_bytes);
    for c in 0..out.calls.len() {
        let call = out.calls[c];
        if call.target != Some(func.va) {
            continue;
        }
        let first = out.args.len() as u32;
        let call_frame = call_frame_of(frame, call_index, call.call);
        for p in 0..out.params.len() {
            let param = out.params[p];
            let arg = match param.loc {
                Loc::Reg(reg) => Arg {
                    loc: param.loc,
                    value: snapshot_value(func, call.call, reg),
                    store: None,
                    store_removable: false,
                    unread: false,
                    slot: None,
                    name: param.name,
                    bits: 0,
                    // The parameter's presented width, as for a callee with a summary.
                    likely_bits: if param.class == ValueClass::Int && param.used && param.bits <= 16 {
                        param.bits
                    } else {
                        0
                    },
                },
                Loc::Stack(off) => {
                    let position = call_frame
                        .and_then(|f| if f.relative { Some(0) } else { f.sp })
                        .map(|sp| sp + off - rab);
                    let found = call_frame
                        .and_then(|f| frame.call_args(f).iter().find(|a| Some(a.offset) == position));
                    Arg {
                        loc: param.loc,
                        value: found.map(|a| a.value),
                        store: found.map(|a| a.store),
                        store_removable: found.is_some_and(|a| store_removable(frame, a.offset)),
                        unread: false,
                        slot: None,
                        name: param.name,
                        bits: 0,
                        likely_bits: 0,
                    }
                }
            };
            out.args.push(arg);
        }
        let call = &mut out.calls[c];
        call.args = (first, out.args.len() as u32 - first);
        call.shown = call.args;
        call.presented = false;
        call.evidence = out.params_evidence;
        call.variadic_from = out.variadic.then_some(out.params.len() as u32);
        call.results = match (out.result.shape.kind, out.result.shape.reg) {
            (ResultKind::Value, Some(reg)) if call.results.contains(&Some(reg)) => [Some(reg), None],
            _ => [None, None],
        };
    }
}

/// The stack facts of call `inst` (`index`: `FrameInfo::calls` by instruction).
fn call_frame_of<'f>(
    frame: &'f FrameInfo,
    index: &[(Inst, u32)],
    inst: Inst,
) -> Option<&'f crate::stack::CallFrame> {
    let at = index.binary_search_by_key(&inst, |e| e.0).ok()?;
    frame.calls.get(index[at].1 as usize)
}

/// Forward "may still hold its entry value" over the blocks.
fn untouched_since_entry(func: &Function, cfg: &Cfg, out: &mut Vec<RegSet>) {
    out.clear();
    out.resize(func.num_blocks(), RegSet::EMPTY);
    let all = all_regs(func);
    if let Some(slot) = out.get_mut(func.entry().index()) {
        *slot = all;
    }
    loop {
        let mut changed = false;
        for &block in cfg.rpo() {
            let mut set = out.get(block.index()).copied().unwrap_or(RegSet::EMPTY);
            for inst in func.block_insts(block) {
                if matches!(func.op(inst), Op::Call | Op::Unknown) {
                    let site = func.site(func.inst(inst).site());
                    set = set.difference(site.writes).difference(site.clobbers);
                }
            }
            for edge in func.block_succs(block) {
                let target: Block = func.edge_target(edge);
                if let Some(slot) = out.get_mut(target.index()) {
                    let joined = slot.union(set);
                    if joined != *slot {
                        *slot = joined;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
}

fn all_regs(func: &Function) -> RegSet {
    let mut set = RegSet::EMPTY;
    for i in 0..func.isa().regs.len().min(RegSet::CAPACITY) {
        set.insert(RegId(i as u16));
    }
    set
}

/// Whether `value` in `reg`'s slot is what `reg` held anyway: its entry value while possibly
/// untouched, a value a call left in it, its clobbered value, or a merge with one of those on
/// some path (through block parameters, at most 64 values). A compiler prepares an argument on
/// every path to its call; a register that holds a leftover on one path is no argument, whatever
/// it holds on the others (`xmm2` zeroed for a `memset` on one path, left by a call on another).
fn unprepared(
    func: &Function,
    cfg: &Cfg,
    value: Inst,
    reg: RegId,
    untouched: RegSet,
    walk: &mut Walk,
) -> bool {
    walk.visited.clear();
    walk.stack.clear();
    walk.stack.push(value);
    while let Some(v) = walk.stack.pop() {
        if walk.visited.contains(&v) {
            continue;
        }
        if walk.visited.len() >= 64 {
            return false;
        }
        walk.visited.push(v);
        let data = func.inst(v);
        let own = match data.op {
            Op::EntryReg => data.reg() == reg && untouched.contains(reg),
            Op::CallDef => data.reg() == reg,
            Op::Undef => data.undef_reason() == UndefReason::Clobber && data.reg() == reg,
            Op::Param => {
                let Some(block) = func.inst_block(v) else { return false };
                let Some(index) = func.block_params(block).position(|p| p == v) else { return false };
                for &edge in cfg.pred_edges(block) {
                    match func.edge_args(edge).get(index) {
                        Some(&arg) => walk.stack.push(arg),
                        None => return false,
                    }
                }
                false
            }
            _ => false,
        };
        if own {
            return true;
        }
    }
    false
}

/// Whether `value`, in `reg` at `call`, was set for that call: it is no leftover (`unprepared`),
/// it is defined in the call's block, and it is a constant or a value (not a merge) whose only
/// use is this snapshot entry. A value computed for something else and still in the register is no
/// argument, nor is what a rewrite of the simplifier left there (the `x + 3` of a signed division
/// by 4 merged at a join).
#[allow(clippy::too_many_arguments)]
fn set_for_call(
    func: &Function,
    cfg: &Cfg,
    call: Inst,
    value: Inst,
    reg: RegId,
    untouched: RegSet,
    use_count: &[u32],
    walk: &mut Walk,
) -> bool {
    if unprepared(func, cfg, value, reg, untouched, walk) {
        return false;
    }
    if func.const_u64(value).is_some() {
        // A constant (shared by every use of its value) was set for the call when every path
        // from its definition to the call passes a call that changes the register: the
        // register was set again after it (a constant still there from `rep stos` is not).
        return set_again(func, cfg, value, call, reg, walk);
    }
    func.inst_block(value) == func.inst_block(call)
        && use_count.get(value.index()) == Some(&1)
        && func.op(value) != Op::Param
}

/// Whether `value` (no constant, no leftover), in `reg` at `call`, was put there after the last
/// change of the register: every path from its definition to the call passes a call or effect
/// that writes or clobbers `reg`, so the code set the register again with a value it already
/// had (`lea rcx, [rbp+0x17]; call ctor; lea rdx, [rbp+0x17]; call f`: the address is one value
/// in the IR, with two uses). Weaker than [`set_for_call`] (the register may have been set for
/// the code between the change and the call): evidence over all the callers of a function
/// only, and only in code whose compiler keeps no value of its own in an argument register
/// across a call (`CallArgs::extra_set_again`).
fn set_after_change(
    func: &Function,
    cfg: &Cfg,
    call: Inst,
    value: Inst,
    reg: RegId,
    untouched: RegSet,
    walk: &mut Walk,
) -> bool {
    func.const_u64(value).is_none()
        && func.op(value) != Op::Param
        && !unprepared(func, cfg, value, reg, untouched, walk)
        && set_again(func, cfg, value, call, reg, walk)
}

/// The argument register whose entry value `value` is, unchanged or through copies of its low
/// bits (truncations and extensions).
fn entry_copy(func: &Function, value: Inst) -> Option<RegId> {
    let mut v = value;
    for _ in 0..8 {
        match func.op(v) {
            Op::EntryReg => return Some(func.inst(v).reg()),
            Op::ZExt | Op::SExt | Op::Trunc => v = *func.args(v).first()?,
            _ => return None,
        }
    }
    None
}

/// Whether the call sets `reg` (holding `value`) for its callee, as the evidence for an argument a
/// presented callee's own code does not read: a constant that is no leftover (wherever it was set:
/// the IR places a constant at its first use, not where the register got it), or a value made
/// for the call alone ([`set_for_call`]).
#[allow(clippy::too_many_arguments)]
fn caller_sets(
    func: &Function,
    cfg: &Cfg,
    call: Inst,
    value: Inst,
    reg: RegId,
    untouched: RegSet,
    use_count: &[u32],
    walk: &mut Walk,
) -> bool {
    if func.const_u64(value).is_some() {
        !unprepared(func, cfg, value, reg, untouched, walk)
    } else {
        set_for_call(func, cfg, call, value, reg, untouched, use_count, walk)
    }
}

/// Whether every path from `value`'s definition to `call` passes a call or effect that writes or
/// clobbers `reg` (at most 256 blocks walked; beyond, no).
fn set_again(func: &Function, cfg: &Cfg, value: Inst, call: Inst, reg: RegId, walk: &mut Walk) -> bool {
    let changes = |inst: Inst| {
        matches!(func.op(inst), Op::Call | Op::Unknown) && {
            let site = func.site(func.inst(inst).site());
            site.writes.contains(reg) || site.clobbers.contains(reg)
        }
    };
    let (Some(def_block), Some(call_block)) = (func.inst_block(value), func.inst_block(call)) else {
        return false;
    };
    // The part of a block before `until` (the call), or after `from` (the definition): whether a
    // change of the register lies in it.
    let scan = |block: Block, from: Option<Inst>, until: Option<Inst>| {
        let mut started = from.is_none();
        for inst in func.block_insts(block) {
            if Some(inst) == until {
                break;
            }
            if started && changes(inst) {
                return true;
            }
            if Some(inst) == from {
                started = true;
            }
        }
        false
    };
    if def_block == call_block {
        return scan(call_block, Some(value), Some(call));
    }
    if scan(call_block, None, Some(call)) {
        return true;
    }
    walk.visited.clear();
    walk.stack.clear();
    walk.stack.extend(cfg.preds(call_block).iter().map(|b| Inst::from_u32(b.index() as u32)));
    while let Some(b) = walk.stack.pop() {
        if walk.visited.contains(&b) {
            continue;
        }
        if walk.visited.len() >= 256 {
            return false;
        }
        walk.visited.push(b);
        let block = Block::from_u32(b.index() as u32);
        if block == def_block {
            if !scan(block, Some(value), None) {
                return false;
            }
            continue;
        }
        if scan(block, None, None) {
            continue;
        }
        walk.stack.extend(cfg.preds(block).iter().map(|p| Inst::from_u32(p.index() as u32)));
    }
    true
}

/// Whether `value` is the stack pointer at entry plus or minus a constant: a frame location's
/// address, which the text prints as a name (`&local_68`), no computation.
fn frame_address(func: &Function, sp: RegId, value: Inst) -> bool {
    if !matches!(func.op(value), Op::Add | Op::Sub) {
        return false;
    }
    let args = func.args(value);
    args.len() == 2
        && func.op(args[0]) == Op::EntryReg
        && func.inst(args[0]).reg() == sp
        && func.const_u64(args[1]).is_some()
}

/// The snapshot value of `reg` at site instruction `inst`.
pub(crate) fn snapshot_value(func: &Function, inst: Inst, reg: RegId) -> Option<Inst> {
    let regs = func.site_reads(func.inst(inst).site());
    let args = func.args(inst);
    let head = args.len() - regs.len();
    regs.iter().position(|&r| r == reg).and_then(|i| args.get(head + i).copied())
}

/// The arguments of one call or tail call; returns the snapshot registers whose use is semantic.
#[allow(clippy::too_many_arguments)]
fn call_args(
    func: &Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    ctx: &InterfaceContext,
    frame: &FrameInfo,
    inst: Inst,
    untouched: RegSet,
    out: &mut Interface,
    s: &mut PresentScratch,
    forwarded_params: &mut RegSet,
) -> (RegSet, RegSet) {
    let tail = func.op(inst) == Op::TailCall;
    let site = func.site(func.inst(inst).site());
    let target = site.target;
    let callee = ctx
        .callees
        .map_or(Callee::Unknown, |c| c.callee(func.inst_va(inst), target, func.op(inst) == Op::TailCall));
    // A direct call of a member of the function's own call-graph component, lifted with the
    // ABI's defaults, whose callee's summary is known by now (`CalleeFacts::presented`): the text
    // shows its parameters. The guessed list stays the call's arguments for everything else
    // (the markings, the types), so that nothing but the text depends on it.
    let presented = match (callee, target) {
        (Callee::Unknown, Some(t))
            if !tail && ctx.virtual_args.binary_search_by_key(&func.inst_va(inst), |v| v.0).is_err() =>
        {
            ctx.callees
                .and_then(|c| c.presented(func.inst_va(inst), t))
                .filter(|s| s.known && !s.params.variadic)
        }
        _ => None,
    };
    let first = out.args.len() as u32;
    let call_frame = if tail {
        frame.tail_calls.iter().find(|c| c.inst == inst)
    } else {
        call_frame_of(frame, &s.call_index, inst)
    };
    let rab = i64::from(abi.return_address_bytes);
    let stack_arg = |off: i64, name: Option<&'static str>, out: &mut Interface| {
        push_stack_arg(abi, frame, call_frame, tail, off, name, out);
    };
    let reg_arg = |reg: RegId, name: Option<&'static str>, out: &mut Interface| {
        let value = snapshot_value(func, inst, reg);
        let bits = callee_read_bits(abi, &callee, reg).unwrap_or(0);
        let likely_bits = if bits == 0 {
            likely_read_bits(abi, &callee, reg, value.and_then(|v| prepared_low_bits(func, v))).unwrap_or(0)
        } else {
            0
        };
        out.args.push(Arg {
            loc: Loc::Reg(reg),
            value,
            store: None,
            store_removable: false,
            unread: false,
            slot: None,
            name,
            bits,
            likely_bits,
        });
    };
    let mut semantic = RegSet::EMPTY;
    let mut likely_slots = RegSet::EMPTY;
    let mut extra_passed = 0u16;
    let mut extra_constant = 0u16;
    let mut extra_prepared = 0u16;
    let mut extra_set_again = 0u16;
    let mut extra_forwards = 0u32;
    let mut set_slots = 0u16;
    let mut open = false;
    let mut guessed = false;
    let mut evidence;
    let mut variadic_from = None;
    let kind;
    match callee {
        Callee::Summary(sum, ev) if sum.known => {
            kind = CalleeKind::Summary;
            evidence = ev;
            let shape = sum.params;
            shape.ordered(abi, &mut s.order);
            for i in 0..s.order.len() {
                let k = s.order[i];
                let Some(reg) = ParamShape::slot_reg(abi, k) else { continue };
                reg_arg(reg, None, out);
                if !sum.reads.contains(reg) {
                    // A position the callee does not read (lifted for this): what the call
                    // sets there for it (a value made for the call, a constant set again, the
                    // function's own argument reloaded, the address of a frame object), else
                    // nothing (`__noarg`).
                    let set = snapshot_value(func, inst, reg).is_some_and(|v| {
                        !is_clobber_of(func, v, reg)
                            && (caller_sets(func, cfg, inst, v, reg, untouched, &s.use_count, &mut s.walk)
                                || set_after_change(func, cfg, inst, v, reg, untouched, &mut s.walk)
                                || frame_address(func, abi.sp, v))
                    });
                    if let Some(arg) = out.args.last_mut() {
                        arg.unread = true;
                        if !set {
                            arg.value = None;
                        }
                    }
                } else if shape.likely & (1 << k) == 0 {
                    semantic.insert(reg);
                } else {
                    match snapshot_value(func, inst, reg) {
                        Some(v) if !unprepared(func, cfg, v, reg, untouched, &mut s.walk) => {
                            likely_slots.insert(reg);
                        }
                        Some(v) if func.op(v) == Op::EntryReg && func.inst(v).reg() == reg => {
                            forwarded_params.insert(reg);
                        }
                        _ => {}
                    }
                }
            }
            // Registers the callee reads beyond its parameters (its list is "at least these"):
            // the ones this call sets for it, up to the last one of each sequence (Win64: of the
            // positions), are `likely` arguments.
            // Win64: a position a parameter takes holds no further argument.
            let mut extra = shape.extra;
            if abi.args_share_positions {
                let ints = abi.int_args.len().min(16);
                for p in 0..ints.min(abi.vec_args.len()).min(16 - ints) {
                    let both = 1u16 << p | 1u16 << (ints + p);
                    if shape.present & both != 0 {
                        extra &= !both;
                    }
                }
            }
            open = extra != 0;
            if extra != 0 {
                // The registers this call sets for the callee beyond its list: not printed
                // (measured against the source on `sqlite-gcc-O2`, printing them made 23 call
                // sites exact and 342 print too many arguments: what the caller left there for
                // itself). A register every direct call sets becomes a parameter of
                // the callee (passed-on parameters, `demand::passed_on_params`), which the
                // callers' second texts print. A computation left out this way is the text's
                // check to catch (`fd_emit::check_likely_lowered`): that call's list is then
                // taken back to the argument registers.
                let mut set = 0u16;
                for k in 0..16 {
                    if extra & (1 << k) != 0
                        && let Some(reg) = ParamShape::slot_reg(abi, k)
                        && let Some(v) = snapshot_value(func, inst, reg)
                    {
                        if let Some(own) = entry_copy(func, v)
                            && let Some(j) = abi.int_args.iter().position(|&r| r == own)
                            && k < 8
                            && j < 7
                        {
                            // Bit 3: still in its own register, never moved (weaker).
                            let untouched_own = func.op(v) == Op::EntryReg && own == reg;
                            extra_forwards |= ((j as u32 + 1) | (u32::from(untouched_own) << 3)) << (4 * k);
                        }
                        if set_for_call(func, cfg, inst, v, reg, untouched, &s.use_count, &mut s.walk) {
                            set |= 1 << k;
                        } else if func.const_u64(v).is_some() {
                            extra_constant |= 1 << k;
                        } else if set_after_change(func, cfg, inst, v, reg, untouched, &mut s.walk) {
                            extra_set_again |= 1 << k;
                        } else if !unprepared(func, cfg, v, reg, untouched, &mut s.walk) {
                            extra_prepared |= 1 << k;
                        }
                    }
                }
                extra_passed = set;
            }
            let stride: i64 = if rab == 4 { 4 } else { 8 };
            for k in 0..u32::from(shape.stack_slots) {
                let off = rab + i64::from(abi.shadow_space) + stride * i64::from(k);
                stack_arg(off, None, out);
                mark_unread(&shape, k, out);
            }
            // Win64: after a list that reaches the stack, the stack arguments the call prepares
            // beyond it, in order and without a gap, each a store nothing else can read
            // (`StackArg::only_argument`): the callee hands its own incoming arguments on, or
            // does not read the last ones (measured against the PDB prototypes, INTERFACE.md
            // section 3). Not after a list of registers only: a slot at the first stack
            // position that only the compiler's runtime reads (MSVC's exception-handling state)
            // is no argument, and nothing tells the two apart.
            if abi.args_share_positions
                && !shape.variadic
                && shape.stack_slots > 0
                && let Some(cf) = call_frame.filter(|c| !c.relative)
                && let Some(sp) = cf.sp
            {
                let start = sp + i64::from(abi.shadow_space);
                let mut k = i64::from(shape.stack_slots);
                let args = frame.call_args(cf);
                while let Some(a) = args.iter().find(|a| a.offset == start + 8 * k && a.only_argument) {
                    evidence = Evidence::Likely;
                    out.args.push(Arg {
                        loc: Loc::Stack(a.offset - sp + rab),
                        value: Some(a.value),
                        store: Some(a.store),
                        store_removable: store_removable(frame, a.offset),
                        unread: false,
                        slot: None,
                        name: None,
                        bits: 0,
                        likely_bits: 0,
                    });
                    k += 1;
                }
            }
            // Registers the callee reads that are not parameters (`al` of a variadic callee, a
            // static chain): their values matter.
            let mut params = RegSet::EMPTY;
            for k in 0..16 {
                if shape.present & (1 << k) != 0
                    && let Some(reg) = ParamShape::slot_reg(abi, k)
                {
                    params.insert(reg);
                }
            }
            semantic = semantic.union(sum.reads.difference(params).difference(arg_regs(abi)));
            if shape.likely != 0 {
                evidence = Evidence::Likely;
            }
            if shape.variadic {
                variadic_from = Some(out.args.len() as u32 - first);
                evidence = Evidence::Likely;
                let fixed = fixed_counts(abi, &shape);
                prefix(
                    func,
                    cfg,
                    abi,
                    frame,
                    inst,
                    untouched,
                    fixed,
                    true,
                    out,
                    s,
                    &mut likely_slots,
                    forwarded_params,
                );
            }
        }
        Callee::Proto(proto, ev) => {
            kind = CalleeKind::Proto;
            evidence = ev;
            for p in proto.params {
                match p.loc {
                    Loc::Reg(reg) => {
                        reg_arg(reg, Some(p.name), out);
                        semantic.insert(reg);
                    }
                    Loc::Stack(off) => stack_arg(off, Some(p.name), out),
                }
            }
            if proto.variadic {
                variadic_from = Some(out.args.len() as u32 - first);
                // `al` (System V) and any other non-argument read.
                semantic = semantic.union(proto.reads.difference(arg_regs(abi)));
                let counted = variadic_count(func, abi, ctx, inst, &proto, s);
                match counted {
                    Some(count) => {
                        place_variadic(abi, &proto, &s.classes[..count], |loc| match loc {
                            Loc::Reg(reg) => {
                                reg_arg(reg, None, out);
                                semantic.insert(reg);
                            }
                            Loc::Stack(off) => stack_arg(off, None, out),
                        });
                    }
                    None => {
                        evidence = Evidence::Likely;
                        let fixed = proto_fixed_counts(abi, &proto);
                        prefix(
                            func,
                            cfg,
                            abi,
                            frame,
                            inst,
                            untouched,
                            fixed,
                            true,
                            out,
                            s,
                            &mut likely_slots,
                            forwarded_params,
                        );
                    }
                }
            }
        }
        _ if let Ok(i) = ctx.virtual_args.binary_search_by_key(&func.inst_va(inst), |v| v.0) => {
            // A virtual call whose implementations' parameters are known: those slots, each
            // a `likely` argument as a likely parameter of a summary is.
            kind = CalleeKind::Unknown;
            evidence = Evidence::Likely;
            let shape =
                ParamShape { present: ctx.virtual_args[i].1, likely: u16::MAX, ..ParamShape::default() };
            shape.ordered(abi, &mut s.order);
            for i in 0..s.order.len() {
                let k = s.order[i];
                let Some(mut reg) = ParamShape::slot_reg(abi, k) else { continue };
                // Win64: the implementations' integer slot, where this call sets only the vector
                // register of that position (a `float` the implementations take as another
                // type): the value the call passes.
                if abi.args_share_positions
                    && k < abi.int_args.len()
                    && let Some(&vec) = abi.vec_args.get(k)
                {
                    let set = |r: RegId, walk: &mut Walk| {
                        snapshot_value(func, inst, r)
                            .is_some_and(|v| !unprepared(func, cfg, v, r, untouched, walk))
                    };
                    if !set(reg, &mut s.walk) && set(vec, &mut s.walk) {
                        reg = vec;
                    }
                }
                reg_arg(reg, None, out);
                match snapshot_value(func, inst, reg) {
                    Some(v) if !unprepared(func, cfg, v, reg, untouched, &mut s.walk) => {
                        likely_slots.insert(reg);
                    }
                    Some(v) if func.op(v) == Op::EntryReg && func.inst(v).reg() == reg => {
                        forwarded_params.insert(reg);
                    }
                    _ => {}
                }
            }
            // After the implementations' parameters, the integer registers this call sets for
            // its callee, in order and without a gap: an argument no implementation reads (a
            // default argument, `xor edx, edx; call [rax+0x38]` for `Close(0)`), which the
            // prepared prefix would have shown.
            let ints = abi.int_args.len().min(16);
            let position = |k: usize| if k < ints { k } else { k - ints };
            let top = (0..16usize)
                .filter(|&k| shape.present & (1 << k) != 0)
                .map(|k| if abi.args_share_positions { position(k) } else { k })
                .filter(|&k| k < ints)
                .max()
                .map_or(0, |k| k + 1);
            if !abi.args_share_positions && shape.present >> ints != 0 {
                // (System V vector parameters follow the integer ones in the list: nothing
                // can be added between them.)
            } else {
                for &reg in abi.int_args.iter().take(ints).skip(top) {
                    let Some(v) = snapshot_value(func, inst, reg) else { break };
                    if !caller_sets(func, cfg, inst, v, reg, untouched, &s.use_count, &mut s.walk) {
                        break;
                    }
                    reg_arg(reg, None, out);
                    likely_slots.insert(reg);
                }
            }
        }
        _ => {
            kind = CalleeKind::Unknown;
            evidence = Evidence::Likely;
            guessed = true;
            if target.is_some() && !tail {
                for (k, &reg) in abi.int_args.iter().enumerate().take(16) {
                    if snapshot_value(func, inst, reg).is_some_and(|v| {
                        caller_sets(func, cfg, inst, v, reg, untouched, &s.use_count, &mut s.walk)
                    }) {
                        set_slots |= 1 << k;
                    }
                }
            }
            prefix(
                func,
                cfg,
                abi,
                frame,
                inst,
                untouched,
                (0, 0),
                false,
                out,
                s,
                &mut likely_slots,
                forwarded_params,
            );
        }
    }
    let args = (first, out.args.len() as u32 - first);
    let shown = match presented {
        Some(sum) => {
            let start = out.args.len() as u32;
            presented_args(func, cfg, abi, frame, inst, sum, untouched, s, out);
            open = true;
            (start, out.args.len() as u32 - start)
        }
        None => args,
    };
    out.calls.push(CallArgs {
        call: inst,
        tail,
        target,
        callee: kind,
        args,
        shown,
        variadic_from,
        evidence,
        results: [None, None],
        semantic: RegSet::EMPTY,
        likely_use: RegSet::EMPTY,
        forwards_result: false,
        result_use: [ResultUse::None; 2],
        extra_passed,
        extra_constant,
        extra_prepared,
        extra_set_again,
        extra_forwards,
        open,
        set_slots,
        presented: presented.is_some(),
        guessed,
    });
    (semantic, likely_slots)
}

/// The arguments a presented callee's text shows (`CallArgs::shown`), pushed to `out.args`: the
/// callee's parameters, the value of a position it does not read (an unused parameter) only when
/// the call sets it (as a call lifted with the summary, which has no value there, prints none),
/// then the integer registers after the list that the call sets for it, in order and without a
/// gap (an unused trailing parameter of the source, `sqlite3InitCallback(.., 0)` whose `NotUsed`
/// its body never reads: the guessed list showed it), and the stack arguments. What a call left
/// in a register is no argument (premise P1), as in the guessed list; nor are the arguments
/// narrowed to what the callee reads: where the two lists name the same registers they print the
/// same, so that `demand::presented_differs` can tell from the guess whether the text changes.
#[allow(clippy::too_many_arguments)]
fn presented_args(
    func: &Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    frame: &FrameInfo,
    inst: Inst,
    sum: &Summary,
    untouched: RegSet,
    s: &mut PresentScratch,
    out: &mut Interface,
) {
    let shape = sum.params;
    let push = |reg: RegId, value: Option<Inst>, out: &mut Interface| {
        out.args.push(Arg {
            loc: Loc::Reg(reg),
            value,
            store: None,
            store_removable: false,
            unread: false,
            slot: None,
            name: None,
            bits: 0,
            likely_bits: prepared_width(abi, reg, value.and_then(|v| prepared_low_bits(func, v))),
        });
    };
    shape.ordered(abi, &mut s.order);
    for i in 0..s.order.len() {
        let Some(reg) = ParamShape::slot_reg(abi, s.order[i]) else { continue };
        let value = snapshot_value(func, inst, reg).filter(|&v| {
            !is_clobber_of(func, v, reg)
                && (sum.reads.contains(reg)
                    || caller_sets(func, cfg, inst, v, reg, untouched, &s.use_count, &mut s.walk))
        });
        push(reg, value, out);
    }
    if !abi.args_share_positions && shape.stack_slots == 0 {
        let ints = abi.int_args.len();
        let top = (0..ints).rev().find(|&k| shape.present & (1 << k) != 0).map_or(0, |k| k + 1);
        for &reg in &abi.int_args[top..] {
            let Some(v) = snapshot_value(func, inst, reg) else { break };
            if !caller_sets(func, cfg, inst, v, reg, untouched, &s.use_count, &mut s.walk) {
                break;
            }
            push(reg, Some(v), out);
        }
    }
    let call_frame = call_frame_of(frame, &s.call_index, inst);
    let stride: i64 = if abi.return_address_bytes == 4 { 4 } else { 8 };
    for k in 0..u32::from(shape.stack_slots) {
        let off = i64::from(abi.return_address_bytes) + i64::from(abi.shadow_space) + stride * i64::from(k);
        push_stack_arg(abi, frame, call_frame, false, off, None, out);
        mark_unread(&shape, k, out);
    }
}

/// Marks the stack argument just pushed for slot `k` of `shape` as a slot the callee does not
/// read: without a store of the call there, it passes nothing (`__noarg`), as a register
/// position the callee does not read.
fn mark_unread(shape: &ParamShape, k: u32, out: &mut Interface) {
    if k < 32
        && shape.stack_unread & (1 << k) != 0
        && let Some(arg) = out.args.last_mut()
    {
        arg.unread = true;
    }
}

/// Whether `v` is what a call left in `reg` (its `undef.clobber`).
fn is_clobber_of(func: &Function, v: Inst, reg: RegId) -> bool {
    let data = func.inst(v);
    data.op == Op::Undef && data.undef_reason() == UndefReason::Clobber && data.reg() == reg
}

/// Pushes the argument at callee-relative stack offset `off` of a call (`call_frame`: its stack
/// facts): the prepared store's value there, or none.
fn push_stack_arg(
    abi: &AbiDesc,
    frame: &FrameInfo,
    call_frame: Option<&crate::stack::CallFrame>,
    tail: bool,
    off: i64,
    name: Option<&'static str>,
    out: &mut Interface,
) {
    let rab = i64::from(abi.return_address_bytes);
    let stride: i64 = if rab == 4 { 4 } else { 8 };
    let position = call_frame.and_then(|c| if c.relative { Some(0) } else { c.sp }).map(|sp| sp + off - rab);
    let found = call_frame.and_then(|c| frame.call_args(c).iter().find(|a| Some(a.offset) == position));
    // A tail call's argument slot the function did not write still holds its own incoming
    // argument, which the callee gets unchanged.
    let passed_on = || {
        let position = position.filter(|_| tail && found.is_none())?;
        frame.inputs.iter().find(|i| i.offset == position && i.size == stride as u32).and_then(|i| i.load)
    };
    // No single store reaches the call (different stores on different paths, one before
    // another call), or a tail call hands on its own incoming argument: the slot's content at
    // the call is the argument (P8(a)). A position no store writes stays unknown.
    let value = found.map(|a| a.value).or_else(passed_on);
    let slot = match (value, call_frame, position) {
        (None, Some(c), Some(position)) if !c.relative => {
            let k = (off - rab - i64::from(abi.shadow_space)) / stride;
            let written = (0..32).contains(&k) && c.written & (1 << k) != 0;
            let size = frame
                .slots
                .iter()
                .find(|s| s.base == Base::Entry && s.offset == position)
                .map_or(8, |s| s.size.min(8));
            (tail || written).then_some((position, size))
        }
        _ => None,
    };
    out.args.push(Arg {
        loc: Loc::Stack(off),
        value,
        slot,
        store: found.map(|a| a.store),
        // After a tail call nothing of this function reads the slot again.
        store_removable: found.is_some_and(|a| {
            tail || call_frame.is_some_and(|c| !c.relative) && store_removable(frame, a.offset)
        }),
        unread: false,
        name,
        bits: 0,
        likely_bits: 0,
    });
}

fn arg_regs(abi: &AbiDesc) -> RegSet {
    RegSet::from_regs(abi.int_args).union(RegSet::from_regs(abi.vec_args))
}

/// Integer and vector register parameters of a shape (Win64: positions, in the first number).
fn fixed_counts(abi: &AbiDesc, shape: &ParamShape) -> (usize, usize) {
    let ints = abi.int_args.len();
    let int_mask = shape.present & ((1u16 << ints) - 1);
    let vec_mask = shape.present >> ints;
    let top = |mask: u16| if mask == 0 { 0 } else { 16 - mask.leading_zeros() as usize };
    if abi.args_share_positions { (top(int_mask | vec_mask), 0) } else { (top(int_mask), top(vec_mask)) }
}

fn proto_fixed_counts(abi: &AbiDesc, proto: &Proto) -> (usize, usize) {
    let (mut ints, mut vecs) = (0, 0);
    for p in proto.params {
        if let Loc::Reg(reg) = p.loc {
            if let Some(k) = abi.int_args.iter().position(|&r| r == reg) {
                ints = ints.max(k + 1);
            } else if let Some(k) = abi.vec_args.iter().position(|&r| r == reg) {
                if abi.args_share_positions {
                    ints = ints.max(k + 1);
                } else {
                    vecs = vecs.max(k + 1);
                }
            }
        }
    }
    (ints, vecs)
}

/// The number of variadic arguments the call's format (or flag) argument describes, with their
/// classes in `s.classes`; `None` when it cannot be read.
fn variadic_count(
    func: &Function,
    abi: &AbiDesc,
    ctx: &InterfaceContext,
    inst: Inst,
    proto: &Proto,
    s: &mut PresentScratch,
) -> Option<usize> {
    let (index, kind) = match proto.rule? {
        VarRule::Printf(i) => (i, 0u64),
        VarRule::Scanf(i) => (i, 1),
        VarRule::OpenFlags(i, mask) => (i, 2 | (mask << 2)),
    };
    let param = proto.params.get(usize::from(index))?;
    let Loc::Reg(reg) = param.loc else { return None };
    let value = snapshot_value(func, inst, reg)?;
    let constant = func.const_u64(value)?;
    let _ = abi;
    if kind & 3 == 2 {
        s.classes.clear();
        if constant & (kind >> 2) != 0 {
            s.classes.push(ValueClass::Int);
        }
        return Some(s.classes.len());
    }
    let bytes = ctx.strings?.string_at(constant)?;
    let ok = if kind == 0 { printf_args(bytes, &mut s.classes) } else { scanf_args(bytes, &mut s.classes) };
    ok.then_some(s.classes.len())
}

/// Places variadic arguments of the given classes after a prototype's fixed parameters.
pub(crate) fn place_variadic(
    abi: &AbiDesc,
    proto: &Proto,
    classes: &[ValueClass],
    mut place: impl FnMut(Loc),
) {
    let (mut ints, mut vecs) = proto_fixed_counts(abi, proto);
    let stride: i64 = if abi.return_address_bytes == 4 { 4 } else { 8 };
    let first_stack = i64::from(abi.return_address_bytes) + i64::from(abi.shadow_space);
    let mut stack = proto
        .params
        .iter()
        .filter_map(|p| match p.loc {
            Loc::Stack(off) => Some((off - first_stack) / stride + 1),
            Loc::Reg(_) => None,
        })
        .max()
        .unwrap_or(0);
    for &class in classes {
        let reg = if abi.args_share_positions {
            // Win64: by position; a variadic `double` is also passed in the integer register.
            let reg = abi.int_args.get(ints).copied();
            ints += 1;
            reg
        } else if class == ValueClass::Float {
            let reg = abi.vec_args.get(vecs).copied();
            vecs += 1;
            reg
        } else {
            let reg = abi.int_args.get(ints).copied();
            ints += 1;
            reg
        };
        match reg {
            Some(reg) => place(Loc::Reg(reg)),
            None => {
                place(Loc::Stack(first_stack + stride * stack));
                stack += 1;
            }
        }
    }
}

/// open-decomp's prepared-prefix rule (all `likely`): scan the argument slots after the first
/// `fixed` ones in order; a slot counts when the caller prepared it (the value is not what the
/// register held anyway); the list ends at the last prepared slot, and unprepared slots inside it
/// are the caller's own parameters passed on. Stack arguments count only after a full register
/// prefix.
#[allow(clippy::too_many_arguments)]
fn prefix(
    func: &Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    frame: &FrameInfo,
    inst: Inst,
    untouched: RegSet,
    fixed: (usize, usize),
    variadic: bool,
    out: &mut Interface,
    s: &mut PresentScratch,
    semantic: &mut RegSet,
    forwarded: &mut RegSet,
) {
    // System V: a variadic callee gets in `al` the number of vector registers the call passes;
    // a constant there bounds the vector arguments.
    let vec_limit = match (variadic, abi.args_share_positions, abi.int_results.first()) {
        (true, false, Some(&al)) => snapshot_value(func, inst, al)
            .and_then(|v| func.const_u64(v))
            .map_or(abi.vec_args.len(), |n| ((n & 0xff) as usize).min(abi.vec_args.len())),
        _ => abi.vec_args.len(),
    };
    // The function's own passed-on parameters (`InterfaceContext::extra_params`), still in their
    // registers: arguments it passes on.
    let own_extra = s.own_extra;
    let passed_on = |v: Inst, reg: RegId| {
        func.op(v) == Op::EntryReg
            && func.inst(v).reg() == reg
            && ParamShape::slot_of(abi, reg).is_some_and(|k| k < 16 && own_extra & (1 << k) != 0)
    };
    // A merge with a leftover is no prepared argument. Should leaving it out leave a computation
    // out of the text (`code` of `sqlite3AuthCheck(pParse, code, ...)` in `sqlite3DropTable`,
    // clang), the text's check takes this list back to the argument registers
    // (`fd_emit::check_likely_lowered`).
    let prepared = |reg: RegId, walk: &mut Walk| match snapshot_value(func, inst, reg) {
        Some(v) => passed_on(v, reg) || !unprepared(func, cfg, v, reg, untouched, walk),
        None => false,
    };
    let regs = func.site_reads(func.inst(inst).site());
    let repeated_later = |reg: RegId, walk: &mut Walk| {
        let Some(v) = snapshot_value(func, inst, reg).filter(|&v| func.const_u64(v).is_none()) else {
            return false;
        };
        regs.iter().any(|&r| {
            r != reg
                && snapshot_value(func, inst, r) == Some(v)
                && holds_call_operand(func, abi, inst, r)
                && prepared(r, walk)
        })
    };
    let mut push = |reg: RegId, out: &mut Interface, walk: &mut Walk| {
        // What a call left in a register it clobbers is no argument (premise P1): a position
        // inside the list that holds it passes nothing.
        let value = snapshot_value(func, inst, reg).filter(|&v| !is_clobber_of(func, v, reg));
        if value.is_some_and(|v| passed_on(v, reg)) {
            // A `likely` parameter of the function, passed on: no use that proves it.
        } else if value.is_some_and(|v| !unprepared(func, cfg, v, reg, untouched, walk))
            || repeated_later(reg, walk)
        {
            // (A value the call holds again in a later register was put in the argument
            // registers, even when it is the function's own entry value in its own register.)
            semantic.insert(reg);
        } else if let Some(v) = value
            && func.op(v) == Op::EntryReg
            && func.inst(v).reg() == reg
        {
            forwarded.insert(reg);
        }
        // A guess: the width the call site wrote of the register is as likely as the list.
        let likely_bits = prepared_width(abi, reg, value.and_then(|v| prepared_low_bits(func, v)));
        out.args.push(Arg {
            loc: Loc::Reg(reg),
            value,
            store: None,
            store_removable: false,
            unread: false,
            slot: None,
            name: None,
            bits: 0,
            likely_bits,
        });
    };
    // What can end the list: a prepared slot that holds no part of the call's own operands (the
    // vtable the target is loaded from, the value of an earlier argument register again):
    // compilers leave those in argument registers, and a later slot set for the call still
    // takes them in (the list has no gaps). The earlier register of such a pair holds an
    // argument, even when it is the function's own entry value passed on (`mov r8, rdx` at the
    // entry, `mov rdx, r8` before the call). Not for a variadic callee (`printf("%s %s", z, z)`).
    // The function's own entry value of the register, passed on: an argument inside a guessed
    // list, which a cut operand after it must not take away (`sqlite3OsUnlock(pPager->fd,
    // eLock)` in `pagerUnlockDb`: `eLock` untouched in `esi`, the vtable in `rdx`).
    let entry_own = |reg: RegId| {
        snapshot_value(func, inst, reg)
            .is_some_and(|v| func.op(v) == Op::EntryReg && func.inst(v).reg() == reg)
    };
    let ends = |reg: RegId, walk: &mut Walk| {
        if variadic {
            return prepared(reg, walk);
        }
        (prepared(reg, walk) && !holds_call_operand(func, abi, inst, reg))
            || repeated_later(reg, walk)
            || (entry_own(reg)
                && !holds_call_operand(func, abi, inst, reg)
                && regs.iter().any(|&r| {
                    position_after(abi, r, reg) && prepared(r, walk) && holds_call_operand(func, abi, inst, r)
                }))
    };
    // The call's target is loaded from a table that is loaded from the first integer argument.
    let receiver =
        abi.int_args.first().and_then(|&reg| snapshot_value(func, inst, reg)).is_some_and(|object| {
            let base = |v: Inst| {
                (func.op(v) == Op::Load)
                    .then(|| func.args(v)[0])
                    .map(|addr| if func.op(addr) == Op::Add { func.args(addr)[0] } else { addr })
            };
            let head = func.args(inst).len() - regs.len();
            func.args(inst)[..head].iter().any(|&target| base(target).and_then(base) == Some(object))
        });
    let full = if abi.args_share_positions {
        let n = abi.int_args.len().min(abi.vec_args.len());
        let mut last = None;
        for pos in fixed.0..n {
            if ends(abi.int_args[pos], &mut s.walk) || ends(abi.vec_args[pos], &mut s.walk) {
                last = Some(pos);
            }
        }
        // Win64: a stack argument is the fifth or a later one, so a call that prepares one
        // passes every register position, whatever the registers hold: the function's own
        // entry values, never touched, are parameters it hands on (`emit(this, id, o0, o1)`
        // calling `this->_emit(id, o0, o1, none, none)`). The store must be one nothing else
        // explains: its slot is never loaded and no frame address reaches it.
        let stack_proves = !variadic
            && n > fixed.0
            && call_frame_of(frame, &s.call_index, inst)
                .and_then(|call| {
                    let first = frame.call_args(call).first()?;
                    (Some(first.offset) == call.sp.map(|sp| sp + i64::from(abi.shadow_space)))
                        .then_some(first)
                })
                .is_some_and(|arg| argument_only(frame, arg.offset));
        if stack_proves {
            last = Some(n - 1);
            for pos in fixed.0..n {
                let int = abi.int_args[pos];
                if entry_own(int) && untouched.contains(int) && !prepared(abi.vec_args[pos], &mut s.walk) {
                    s.positioned.insert(int);
                }
            }
        }
        if let Some(last) = last {
            for pos in fixed.0..=last {
                let (int, vec) = (abi.int_args[pos], abi.vec_args[pos]);
                // A value set in the vector register wins over the integer one that holds only
                // a passed-on parameter of the function.
                let int_set = prepared(int, &mut s.walk)
                    && !snapshot_value(func, inst, int).is_some_and(|v| passed_on(v, int));
                // (Not for the object whose table the target is loaded from: `mov r8, [rcx];
                // call [r8+8]` passes `rcx`, whatever `xmm0` was zeroed for.)
                let use_vec = !int_set && prepared(vec, &mut s.walk) && !(pos == 0 && receiver);
                push(if use_vec { vec } else { int }, out, &mut s.walk);
            }
        }
        last == Some(n - 1)
    } else {
        let last_int = (fixed.0..abi.int_args.len()).rev().find(|&k| ends(abi.int_args[k], &mut s.walk));
        if let Some(last) = last_int {
            for &reg in &abi.int_args[fixed.0..=last] {
                push(reg, out, &mut s.walk);
            }
        }
        let last_vec = (fixed.1..vec_limit).rev().find(|&k| ends(abi.vec_args[k], &mut s.walk));
        if let Some(last) = last_vec {
            for &reg in &abi.vec_args[fixed.1..=last] {
                push(reg, out, &mut s.walk);
            }
        }
        if abi.int_args.is_empty() { true } else { last_int == Some(abi.int_args.len() - 1) }
    };
    if full && let Some(call) = call_frame_of(frame, &s.call_index, inst) {
        let rab = i64::from(abi.return_address_bytes);
        let stride: i64 = if rab == 4 { 4 } else { 8 };
        let sp = if call.relative { Some(0) } else { call.sp };
        let start = sp.map_or(0, |sp| sp + i64::from(abi.shadow_space));
        let run = frame
            .call_args(call)
            .iter()
            .enumerate()
            .take_while(|(i, a)| a.offset == start + stride * *i as i64);
        for (_, arg) in run {
            let off = sp.map_or(0, |sp| arg.offset - sp + rab);
            out.args.push(Arg {
                loc: Loc::Stack(off),
                value: Some(arg.value),
                store: Some(arg.store),
                store_removable: !call.relative && store_removable(frame, arg.offset),
                unread: false,
                slot: None,
                name: None,
                bits: 0,
                likely_bits: 0,
            });
        }
    }
}

/// Whether argument register `r` comes after `reg` in the ABI's order (System V: in the same
/// sequence; Win64: by position).
fn position_after(abi: &AbiDesc, r: RegId, reg: RegId) -> bool {
    let position = |x: RegId| {
        abi.int_args.iter().position(|&a| a == x).map(|k| (0, k)).or_else(|| {
            abi.vec_args
                .iter()
                .position(|&a| a == x)
                .map(|k| (if abi.args_share_positions { 0 } else { 1 }, k))
        })
    };
    matches!((position(r), position(reg)), (Some(a), Some(b)) if a.0 == b.0 && a.1 > b.1)
}

/// Whether `reg` holds, at `call`, a part of the call's own operands rather than an argument: the
/// target, the table the target is loaded from (`call [rax+0x28]` with the vtable also in
/// `rdx`), or the value of an earlier argument register again (a non-constant: the register a
/// value was loaded into and then moved from).
fn holds_call_operand(func: &Function, abi: &AbiDesc, call: Inst, reg: RegId) -> bool {
    let Some(v) = snapshot_value(func, call, reg) else { return false };
    if func.const_u64(v).is_some() {
        return false;
    }
    // The first argument is no part of the call: an object whose function pointer is called
    // takes itself first (`pVfs->xSleep(pVfs, n)`, the object a load from a field).
    if abi.int_args.first() == Some(&reg) || abi.vec_args.first() == Some(&reg) {
        return false;
    }
    let regs = func.site_reads(func.inst(call).site());
    let args = func.args(call);
    let head = args.len() - regs.len();
    // The target and the base of the load it comes from.
    for &target in &args[..head] {
        if target == v {
            return true;
        }
        // A table loaded itself (a vtable: `call [rax+0x28]`, `rax = [rdi]`); an object holding
        // function pointers is no such table (`p->xMethod(p)` passes it).
        if func.op(target) == Op::Load {
            let addr = func.args(target)[0];
            let base = if matches!(func.op(addr), Op::Add) { func.args(addr)[0] } else { addr };
            if base == v && func.op(base) == Op::Load {
                return true;
            }
        }
    }
    // The argument registers before `reg` (System V: its sequence; Win64: the positions).
    let position = |r: RegId| {
        abi.int_args.iter().position(|&x| x == r).map(|k| (0, k)).or_else(|| {
            abi.vec_args
                .iter()
                .position(|&x| x == r)
                .map(|k| (if abi.args_share_positions { 0 } else { 1 }, k))
        })
    };
    let Some(here) = position(reg) else { return false };
    for (&r, &w) in regs.iter().zip(&args[head..]) {
        let Some(there) = position(r) else { continue };
        if there.0 != here.0 || there.1 >= here.1 {
            continue;
        }
        if w == v {
            return true;
        }
    }
    false
}

/// Whether the store to the frame position at entry offset `offset` can only be a stack
/// argument: its slot is never loaded in the function and stays private (no frame address that
/// escapes can reach it), so the store would be dead otherwise.
fn argument_only(frame: &FrameInfo, offset: i64) -> bool {
    frame
        .slots
        .iter()
        .find(|slot| {
            slot.base == Base::Entry && slot.offset <= offset && offset < slot.offset + i64::from(slot.size)
        })
        .is_some_and(|slot| {
            slot.loads == 0
                && slot.area == Area::Local
                && !matches!(slot.kind, SlotKind::Memory(MemoryReason::Escaped | MemoryReason::Aligned))
        })
}

/// Whether the prepared store of a stack argument at entry offset `offset` may be left out of the
/// text, the call printing its value (INTERFACE.md, "Prepared stores"): the slot has no load
/// anywhere in the function (by P8(a) the callee owns its argument area, and the caller does not
/// read it again before writing it).
fn store_removable(frame: &FrameInfo, offset: i64) -> bool {
    frame
        .slots
        .iter()
        .find(|slot| {
            slot.base == Base::Entry && slot.offset <= offset && offset < slot.offset + i64::from(slot.size)
        })
        .is_some_and(|slot| slot.loads == 0)
}

/// Whether printing the function `void` would leave computation out of the text (INTERFACE.md
/// section 5, "A likely decision never deletes computation").
///
/// What `void` removes is the *dead slice*: the values that reach a result register at a return
/// and what they are computed from, back to what something else the text prints uses (a value
/// with a semantic or `likely` use stays). Leftovers (entry values, a call's or effect's outputs,
/// clobbered or undefined values, constants, loads: premise P7 lets the text drop a load nothing
/// uses, such as the jump-table entry of a resolved switch) and copies (block parameters, extensions,
/// truncations, insertions, concatenations) are no computation. An operation is: when the slice
/// holds one that is computed from another one of the slice (a chain, a loop that accumulates the
/// value: `s += x` in `clamp_sum`), the value was computed for the result, which is evidence of a
/// result, and the function keeps it. One operation alone on values the text prints anyway (the
/// quotient beside a remainder the code uses, `x * 3` beside the address `p + x * 24` an indexed
/// store forms, a register reloaded from the frame) is the shape of an instruction's second
/// output: compilers leave it in `rax` of `void` functions, and leaving it out of the text hides
/// no operand. A slice larger than `LIMIT` values is taken as a chain.
fn void_deletes_computation(
    func: &Function,
    marks: &Relevance,
    returned: &[u8],
    cfg: &Cfg,
    s: &mut DeadSlice,
) -> bool {
    const LIMIT: usize = 4096;
    let leaf = |op: Op| {
        matches!(
            op,
            Op::EntryReg
                | Op::CallDef
                | Op::EffectDef
                | Op::Result
                | Op::Undef
                | Op::Const
                | Op::ConstWide
                | Op::Load
        )
    };
    let copy = |op: Op| {
        matches!(op, Op::Param | Op::ZExt | Op::SExt | Op::Trunc | Op::Extract | Op::Insert | Op::Concat)
    };
    // The output of a pure intrinsic (`pshufb`) is computation, like any pure operation's (its
    // projection is a copy of it); an effect's output is a leftover.
    let pure_result = |v: Inst| {
        func.op(v) == Op::Result
            && func.args(v).first().is_some_and(|&parent| {
                func.op(parent) == Op::Intrinsic
                    && func.isa().intrinsics.get(func.inst(parent).aux() as usize).is_some_and(|d| d.pure)
            })
    };
    let leaf =
        |v: Inst| (leaf(func.op(v)) && !pure_result(v)) || s.sp.is_some_and(|sp| frame_address(func, sp, v));
    let copy = |v: Inst| copy(func.op(v)) || pure_result(v);
    let dead = |v: Inst| !marks.marked(v, SEMANTIC) && !marks.marked(v, LIKELY) && !leaf(v);
    s.in_slice.clear();
    s.in_slice.resize(func.num_insts(), false);
    s.slice.clear();
    s.stack.clear();
    s.stack.extend(
        returned
            .iter()
            .enumerate()
            .filter(|(_, m)| **m & RETURNED != 0)
            .map(|(i, _)| Inst::from_u32(i as u32)),
    );
    // The values a slice value reads: its operands, or a parameter's incoming arguments.
    let feeds = |v: Inst, out: &mut Vec<Inst>| {
        if func.op(v) == Op::Param {
            let Some(block) = func.inst_block(v) else { return };
            let Some(index) = func.block_params(block).position(|p| p == v) else { return };
            for (&pred, &edge) in cfg.preds(block).iter().zip(cfg.pred_edges(block)) {
                if cfg.is_reachable(pred)
                    && let Some(&arg) = func.edge_args(edge).get(index)
                {
                    out.push(arg);
                }
            }
        } else {
            out.extend_from_slice(func.args(v));
        }
    };
    while let Some(v) = s.stack.pop() {
        if s.in_slice[v.index()] || !dead(v) {
            continue;
        }
        if s.slice.len() >= LIMIT {
            return true;
        }
        s.in_slice[v.index()] = true;
        s.slice.push(v);
        feeds(v, &mut s.stack);
    }
    // A computation fed, through copies of the slice, by a computation of the slice.
    let mut steps = 0usize;
    for i in 0..s.slice.len() {
        let op = s.slice[i];
        if copy(op) {
            continue;
        }
        s.seen.clear();
        s.stack.clear();
        feeds(op, &mut s.stack);
        while let Some(v) = s.stack.pop() {
            steps += 1;
            if steps > LIMIT * 4 {
                return true;
            }
            if !s.in_slice[v.index()] || s.seen.contains(&v) {
                continue;
            }
            if !copy(v) {
                return true;
            }
            s.seen.push(v);
            feeds(v, &mut s.stack);
        }
    }
    false
}

/// Whether leaving `reg` out of the returns would leave computation out of the text (the rule of
/// [`void_deletes_computation`] for that register alone).
fn computed_for(
    func: &Function,
    cfg: &Cfg,
    reg: Option<RegId>,
    marks: &Relevance,
    walk: &mut Walk,
    dead: &mut DeadSlice,
) -> bool {
    let Some(reg) = reg else { return false };
    // Most returns hand back a leftover directly (a call's result, an entry value, a constant):
    // nothing to walk then.
    let leftover = |v: Inst| {
        matches!(
            func.op(v),
            Op::EntryReg | Op::CallDef | Op::EffectDef | Op::Undef | Op::Const | Op::ConstWide | Op::Load
        )
    };
    let all_leftovers = func
        .blocks()
        .filter_map(|b| func.terminator(b))
        .filter(|&t| func.op(t) == Op::Return)
        .all(|t| snapshot_value(func, t, reg).is_none_or(leftover));
    if all_leftovers {
        return false;
    }
    let mut returned = std::mem::take(&mut dead.returned);
    returned_values(func, cfg, &[reg], &mut returned, walk);
    let computed = void_deletes_computation(func, marks, &returned, cfg, dead);
    dead.returned = returned;
    computed
}

/// Whether the bits a narrow result of `reg` leaves out hold a computation done for the result:
/// the base of a low-part insertion returned in `reg` (through block parameters) is a dead slice
/// with a chain ([`void_deletes_computation`]).
fn narrow_hides_computation(
    func: &Function,
    cfg: &Cfg,
    reg: RegId,
    marks: &Relevance,
    walk: &mut Walk,
    dead: &mut DeadSlice,
) -> bool {
    let mut returned = std::mem::take(&mut dead.returned);
    returned_values(func, cfg, &[reg], &mut returned, walk);
    let mut any = false;
    let mut bases = Vec::new();
    for (i, &m) in returned.iter().enumerate() {
        let v = Inst::from_u32(i as u32);
        if m & RETURNED != 0 && func.op(v) == Op::Insert {
            bases.push(func.args(v)[0]);
        }
    }
    for m in returned.iter_mut() {
        *m = 0;
    }
    for base in bases {
        returned[base.index()] = RETURNED;
        any = true;
    }
    let hides = any && void_deletes_computation(func, marks, &returned, cfg, dead);
    dead.returned = returned;
    hides
}

/// Scratch of [`void_deletes_computation`].
#[derive(Default)]
pub(crate) struct DeadSlice {
    /// The stack pointer (frame addresses are no computation).
    sp: Option<RegId>,
    /// `returned` of one register ([`computed_for`]).
    returned: Vec<u8>,
    in_slice: Vec<bool>,
    slice: Vec<Inst>,
    stack: Vec<Inst>,
    seen: Vec<Inst>,
}

/// The function's own result: from its prototype, else from what every returning exit holds.
#[allow(clippy::too_many_arguments)]
fn decide_result(
    func: &Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    ctx: &InterfaceContext,
    exits: &Exits,
    out: &mut Interface,
    marks: &Relevance,
    returned: &mut Vec<u8>,
    walk: &mut Walk,
    dead: &mut DeadSlice,
) -> OwnResult {
    // The values reaching the first result registers at a return, computed when a `likely`
    // void needs them (`void_deletes`).
    let mut first_regs = [RegId(0); 2];
    let mut n = 0;
    for reg in [abi.int_results.first(), abi.vec_results.first()].into_iter().flatten() {
        first_regs[n] = *reg;
        n += 1;
    }
    let mut void_deletes = |walk: &mut Walk, dead: &mut DeadSlice| {
        returned_values(func, cfg, &first_regs[..n], returned, walk);
        void_deletes_computation(func, marks, returned, cfg, dead)
    };
    let int = abi.int_results.first().copied();
    let vec = abi.vec_results.first().copied();
    let mut shape = ResultShape::default();
    // The integer result is a constant on some paths and a call's result on others.
    let mut beside_call = false;
    let mut from_prototype = false;
    if let Some((proto, evidence)) = ctx.own {
        from_prototype = true;
        shape.evidence = evidence;
        match proto.result {
            None => shape.kind = ResultKind::Void,
            Some((reg, bits, _)) => {
                shape.kind = ResultKind::Value;
                shape.reg = Some(reg);
                shape.bits = bits;
            }
        }
    } else if exits.returning > 0 {
        // The integer result register holds a value at every exit, but on some path into an exit
        // only what it held anyway: a leftover merged with values (one return block for paths
        // that compute something in `rax` and paths that leave it). Compiled code sets the result
        // on every path, so that is no result; a heuristic (`likely` void).
        let value = |reg: Option<RegId>| reg.is_some_and(|r| exits.value_everywhere.contains(r));
        let leftover = value(int) && int.is_some_and(|reg| leftover_on_some_path(func, cfg, ctx, reg, walk));
        let void = |reg: Option<RegId>| reg.is_none_or(|r| exits.void_somewhere.contains(r));
        let reg = if leftover {
            // The vector register then is the result only when every exit computes it as a
            // float.
            let float = vec.is_some_and(|reg| float_result_at_every_exit(func, cfg, ctx, reg, walk));
            if value(vec) && float { vec } else { None }
        } else if value(int) && !value(vec) {
            int
        } else if value(vec) && !value(int) {
            vec
        } else if value(int) && value(vec) {
            // Both written everywhere (a float result next to an integer call result, or the
            // reverse): the vector register when every exit computes it as a float and the
            // integer register holds a value nothing else reads (TYPES.md), else the integer
            // register; a heuristic either way.
            out.notes.push("integer and vector result registers both written at every exit");
            let float = vec.is_some_and(|reg| crate::types::float_at_every_exit(func, reg));
            if float && int.is_some_and(|reg| crate::types::leftover_at_every_exit(func, reg)) {
                vec
            } else if computed_for(func, cfg, vec, marks, walk, dead)
                && !computed_for(func, cfg, int, marks, walk, dead)
            {
                // A likely choice never deletes computation: the vector register holds a value
                // computed for the result (`clamp_sum<double>`'s sum), the integer one none.
                vec
            } else {
                int
            }
        } else {
            None
        };
        match reg {
            Some(reg) => {
                shape.kind = ResultKind::Value;
                shape.reg = Some(reg);
                shape.evidence = Evidence::Likely;
                shape.forwarded = exits.forwarded.contains(reg);
                shape.bits = result_bits(func, cfg, abi, ctx, reg, walk);
                if Some(reg) == int {
                    let set = set_for_the_caller(func, cfg, abi, reg, marks, walk);
                    shape.weak = set == SetForCaller::No;
                    beside_call = set == SetForCaller::BesideCall;
                }
            }
            None if void(int) && void(vec) => {
                shape.kind = ResultKind::Void;
                shape.evidence = Evidence::Proven;
            }
            // A likely `void` never deletes computation: the computed value stays the result.
            None if leftover && !void_deletes(walk, dead) => {
                shape.kind = ResultKind::Void;
                shape.evidence = Evidence::Likely;
            }
            None if leftover => {
                shape.kind = ResultKind::Value;
                shape.reg = int;
                shape.evidence = Evidence::Likely;
                shape.forwarded = int.is_some_and(|r| exits.forwarded.contains(r));
                shape.bits = int.map_or(0, |r| result_bits(func, cfg, abi, ctx, r, walk));
            }
            None => {}
        }
    }
    let mut by_demand = false;
    let mut candidate = None;
    if shape.kind == ResultKind::Value && shape.evidence == Evidence::Likely && !from_prototype {
        let demand = ctx.result_demand;
        let (mine, other_reg, other) = if shape.reg.is_some() && shape.reg == vec {
            (demand.vec, int, demand.int)
        } else {
            (demand.int, vec, demand.vec)
        };
        // A caller computes with the other result register (stores it, tests it, passes it as
        // a proven argument), which every exit sets to a value computed for the result, and
        // none reads the printed one: the other one is the result (`rax` and `xmm0` both
        // written, the callers read `xmm0`). A use only as a `likely` argument, or of a
        // register that holds no computation of its own, is no evidence (a leftover passed on).
        let other_value = other_reg.is_some_and(|r| exits.value_everywhere.contains(r));
        let other_read = mine == ResultDemand::Unused
            && other == ResultDemand::UsedProven
            && other_value
            && computed_for(func, cfg, other_reg, marks, walk, dead);
        match mine {
            _ if other_read => {
                let reg = other_reg.unwrap_or(RegId(0));
                shape.reg = Some(reg);
                shape.forwarded = exits.forwarded.contains(reg);
                shape.bits = result_bits(func, cfg, abi, ctx, reg, walk);
                shape.weak = false;
                by_demand = true;
            }
            // A caller uses the register after the call (not merely passing it on): the compiled
            // callers expect a value there.
            ResultDemand::UsedProven if !shape.weak => {
                shape.evidence = Evidence::Proven;
                by_demand = true;
            }
            // A caller reads what a weak candidate leaves: the candidate is printed. It stays
            // `likely` (measured on sqlite-clang-O2, 23 `void` functions have a caller that
            // computes with a leftover merged into the register on another path).
            ResultDemand::Used | ResultDemand::UsedProven if shape.weak => by_demand = true,
            // A weak candidate nobody is known to read: a callee's result or a value the
            // function uses for something else, left in the register. Compiled code sets a
            // result for its caller on some path; `void` (`likely`), which still never deletes
            // computation.
            // Likewise a constant beside a call's result when every caller is known and none
            // reads the register (measured: all 86 such functions of three games are `void`).
            ResultDemand::Unused if beside_call && !void_deletes(walk, dead) => {
                by_demand = true;
                shape = ResultShape { kind: ResultKind::Void, evidence: Evidence::Likely, ..shape };
            }
            ResultDemand::Unused | ResultDemand::Unknown
                if shape.weak
                    && (mine == ResultDemand::Unused || ctx.weak_unread_void)
                    && !void_deletes(walk, dead) =>
            {
                by_demand = mine == ResultDemand::Unused;
                candidate = Some(shape);
                shape =
                    ResultShape { kind: ResultKind::Void, evidence: Evidence::Likely, weak: false, ..shape };
            }
            // Where compilers drop the result nobody reads (`weak_unread_void` off): every caller
            // is known and none can read the register, so what is left there is no result.
            ResultDemand::Unused if !ctx.weak_unread_void && !void_deletes(walk, dead) => {
                by_demand = true;
                shape =
                    ResultShape { kind: ResultKind::Void, evidence: Evidence::Likely, weak: false, ..shape };
            }
            // A value set for the caller stays the result when no caller reads it (`return 0;`,
            // a constructor's `this`): the callers' not looking is no evidence against it.
            _ => {}
        }
    }
    // A likely narrow width (`uint8_t`: `mov al, 1` into a register) never hides what the rest
    // of the register holds when that is computed for the result.
    if let (ResultKind::Value, Some(reg), Evidence::Likely) = (shape.kind, shape.reg, shape.evidence) {
        let raw_full = func.isa().reg(reg).map_or(64, |d| d.bits);
        let full = if abi.return_address_bytes == 4 && abi.int_results.contains(&reg) {
            raw_full.min(32)
        } else {
            raw_full
        };
        // (A general register only: a `float` or `double` in a vector register's low lane leaves
        // in the other lanes what the instruction kept, which this walk cannot tell apart.)
        if shape.bits != 0
            && shape.bits < full
            && abi.int_results.contains(&reg)
            && narrow_hides_computation(func, cfg, reg, marks, walk, dead)
        {
            shape.bits = full;
        }
    }
    // The other first result register holds a computation done for the result too (an
    // `__int128` in `xmm0` beside its high half in `rax`): both are printed (`__regs_t`), a
    // `likely` choice of one never hides the other.
    let mut also = None;
    if let (ResultKind::Value, Some(reg), Evidence::Likely, false) =
        (shape.kind, shape.reg, shape.evidence, from_prototype)
    {
        let other = if Some(reg) == vec { int } else { vec };
        if computed_for(func, cfg, other, marks, walk, dead) {
            also = other;
            out.notes.push("both result registers hold a value computed for the result: both are printed");
        }
    }
    let unused_voids = beside_call && shape.kind == ResultKind::Value && shape.evidence == Evidence::Likely;
    out.result = FuncResult { shape, from_prototype, by_demand, also, candidate, unused_voids };
    let mut regs = RegSet::EMPTY;
    if let (ResultKind::Value, Some(reg)) = (shape.kind, shape.reg) {
        regs.insert(reg);
    }
    // (`also` is printed, not marked: what it returns proves no parameter.)
    OwnResult { regs, candidate: candidate.and_then(|c| c.reg) }
}

/// [`set_for_the_caller`]'s answer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SetForCaller {
    Yes,
    /// Only by a constant on one path beside a call's result on another: a value, unless every
    /// caller is known and none reads the register.
    BesideCall,
    No,
}

/// Whether some returning exit holds in `reg` (the first integer result register, which holds a
/// value at every returning exit) a value put there for the caller, as far as the code shows:
///
/// - the entry value of an integer argument register (`mov rax, rcx`: a constructor's `this`,
///   the hidden pointer of a result returned through memory, `return dst;`);
/// - a value nothing else in the function uses (no semantic or `likely` use of it, nor of what
///   it extends): a load, a computation, a constant, a partial write (`mov al, 1`, `setcc al`)
///   made for the register alone;
/// - a value that was in a register or a slot across a call that changes `reg`, and so was
///   moved back into it for the return (`p = f(); g(); return p;`);
/// - two different constants on different paths, or the constant 0 or 1 beside nothing else
///   (`return false;`);
/// - less surely (`BesideCall`): a constant on one path beside a call's result on another
///   (`if (!p) return 0; return f(p);`), or 0 or 1 beside values with other uses.
///
/// What says nothing: a call's result still in the register (`f(); return;` and `return f();`
/// are the same code), a tail call, a value the function also stores, tests or passes on (a
/// scratch value left behind), another constant with other uses (MSVC leaves a vtable's address
/// in `rax` after storing it). Through block parameters (at most 64 values; beyond that the
/// register counts as set, the rule before this one).
fn set_for_the_caller(
    func: &Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    reg: RegId,
    marks: &Relevance,
    walk: &mut Walk,
) -> SetForCaller {
    use SetForCaller::{No, Yes};
    walk.visited.clear();
    let (mut calls, mut small) = (false, false);
    let mut consts: [Option<u64>; 2] = [None, None];
    let used = |v: Inst| marks.marked(v, SEMANTIC) || marks.marked(v, LIKELY);
    // `walk.at`: the block at whose end the value of `walk.stack` is still in the register.
    walk.at.clear();
    for &block in cfg.rpo() {
        let Some(term) = func.terminator(block) else { continue };
        match func.op(term) {
            Op::Return => {
                if let Some(v) = snapshot_value(func, term, reg) {
                    walk.stack.push(v);
                    walk.at.push(block);
                }
            }
            Op::TailCall => calls = true,
            _ => {}
        }
    }
    let mut others = false;
    while let (Some(top), Some(at)) = (walk.stack.pop(), walk.at.pop()) {
        if walk.visited.contains(&top) {
            continue;
        }
        if walk.visited.len() >= 64 {
            return Yes;
        }
        walk.visited.push(top);
        // Through the extensions a narrower write of the register makes.
        let mut v = top;
        let mut unused = !used(v);
        while matches!(func.op(v), Op::ZExt | Op::SExt | Op::Trunc) {
            v = func.args(v)[0];
            unused &= !used(v);
        }
        let data = func.inst(v);
        // A call that changes the register lies between the value and the exit: the value was
        // moved back into the register after it (`mov rax, rbx` before the return). A constant
        // has no place of its own in the IR.
        if !matches!(data.op, Op::Const | Op::ConstWide) && crosses_call(func, at, v, reg) {
            return Yes;
        }
        match data.op {
            Op::Param => {
                let Some(block) = func.inst_block(v) else { return Yes };
                let Some(index) = func.block_params(block).position(|p| p == v) else { return Yes };
                for (&pred, &edge) in cfg.preds(block).iter().zip(cfg.pred_edges(block)) {
                    if !cfg.is_reachable(pred) {
                        continue;
                    }
                    match func.edge_args(edge).get(index) {
                        Some(&arg) => {
                            walk.stack.push(arg);
                            walk.at.push(pred);
                        }
                        None => return Yes,
                    }
                }
            }
            Op::EntryReg if data.reg() != reg && abi.int_args.contains(&data.reg()) => return Yes,
            Op::EntryReg | Op::Undef => {}
            Op::CallDef => calls = true,
            Op::Const => {
                if unused {
                    return Yes;
                }
                let c = func.const_u64(v).unwrap_or(u64::MAX);
                small |= c <= 1;
                match consts {
                    [None, _] => consts[0] = Some(c),
                    [Some(first), None] if first != c => consts[1] = Some(c),
                    _ => {}
                }
            }
            _ if unused => return Yes,
            _ => others = true,
        }
    }
    match consts {
        [Some(_), Some(_)] => Yes,
        [Some(_), None] if calls => SetForCaller::BesideCall,
        [Some(_), None] if small && !others => Yes,
        [Some(_), None] if small => SetForCaller::BesideCall,
        _ => No,
    }
}

/// Whether `value`, still in `reg` at the end of `block`, was there before a call or unknown
/// effect of `block` that changes `reg`: defined outside the block, or before that
/// instruction in it.
fn crosses_call(func: &Function, block: fd_ir::Block, value: Inst, reg: RegId) -> bool {
    let inside = func.inst_block(value) == Some(block) && func.op(value) != Op::Param;
    let mut defined = !inside;
    for inst in func.block_insts(block) {
        if inst == value {
            defined = true;
        } else if defined && matches!(func.op(inst), Op::Call | Op::Unknown) {
            let site = func.site(func.inst(inst).site());
            if site.writes.contains(reg) || site.clobbers.contains(reg) {
                return true;
            }
        }
    }
    false
}

/// Whether, on some path into a returning exit, `reg` holds only what it held anyway: its entry
/// value, what a call left there (clobbered, or the result of a callee that returns nothing), or
/// the result of a tail callee that returns nothing; walked through block parameters (at most 64
/// values; beyond, no).
fn leftover_on_some_path(
    func: &Function,
    cfg: &Cfg,
    ctx: &InterfaceContext,
    reg: RegId,
    walk: &mut Walk,
) -> bool {
    let callee_void = |call: Inst| {
        let target = func.site(func.inst(call).site()).target;
        match ctx
            .callees
            .map_or(Callee::Unknown, |c| c.callee(func.inst_va(call), target, func.op(call) == Op::TailCall))
        {
            Callee::Summary(s, _) => s.known && s.result.kind == ResultKind::Void,
            Callee::Proto(p, _) => p.result.is_none() && !p.noreturn,
            Callee::Opaque(_) | Callee::Unknown => false,
        }
    };
    walk.visited.clear();
    walk.stack.clear();
    for &block in cfg.rpo() {
        let Some(term) = func.terminator(block) else { continue };
        match func.op(term) {
            Op::Return => walk.stack.extend(snapshot_value(func, term, reg)),
            Op::TailCall if callee_void(term) => return true,
            _ => {}
        }
    }
    while let Some(v) = walk.stack.pop() {
        if walk.visited.contains(&v) {
            continue;
        }
        if walk.visited.len() >= 64 {
            return false;
        }
        walk.visited.push(v);
        let data = func.inst(v);
        match data.op {
            Op::EntryReg if data.reg() == reg => return true,
            Op::Undef if data.undef_reason() == UndefReason::Clobber && data.reg() == reg => return true,
            Op::CallDef if data.reg() == reg && callee_void(func.args(v)[0]) => return true,
            Op::Param => {
                let Some(block) = func.inst_block(v) else { return false };
                let Some(index) = func.block_params(block).position(|p| p == v) else { return false };
                for &edge in cfg.pred_edges(block) {
                    match func.edge_args(edge).get(index) {
                        Some(&arg) => walk.stack.push(arg),
                        None => return false,
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// Whether every returning exit gives `reg` (a vector register) a float: computed by a float
/// operation, a constant or a loaded value in its low lane, or the result a callee returns there
/// (a summary's or a prototype's float result); through block parameters (at most 64 values).
fn float_result_at_every_exit(
    func: &Function,
    cfg: &Cfg,
    ctx: &InterfaceContext,
    reg: RegId,
    walk: &mut Walk,
) -> bool {
    let callee_float = |call: Inst| {
        let target = func.site(func.inst(call).site()).target;
        match ctx
            .callees
            .map_or(Callee::Unknown, |c| c.callee(func.inst_va(call), target, func.op(call) == Op::TailCall))
        {
            Callee::Summary(s, _) => {
                s.known && s.result.kind == ResultKind::Value && s.result.reg == Some(reg)
            }
            Callee::Proto(p, _) => {
                p.result.is_some_and(|(r, _, class)| r == reg && class == ValueClass::Float)
            }
            Callee::Opaque(_) | Callee::Unknown => false,
        }
    };
    walk.visited.clear();
    walk.stack.clear();
    for &block in cfg.rpo() {
        let Some(term) = func.terminator(block) else { continue };
        match func.op(term) {
            Op::Return => match snapshot_value(func, term, reg) {
                Some(v) => walk.stack.push(v),
                None => return false,
            },
            Op::TailCall if !callee_float(term) => return false,
            _ => {}
        }
    }
    while let Some(v) = walk.stack.pop() {
        if walk.visited.contains(&v) {
            continue;
        }
        if walk.visited.len() >= 64 {
            return false;
        }
        walk.visited.push(v);
        let data = func.inst(v);
        let float = match data.op {
            Op::Const | Op::ConstWide | Op::Load => true,
            Op::ZExt => {
                walk.stack.push(func.args(v)[0]);
                true
            }
            Op::Insert if data.aux() == 0 => {
                walk.stack.push(func.args(v)[1]);
                true
            }
            Op::CallDef => data.reg() == reg && callee_float(func.args(v)[0]),
            Op::Param => {
                let Some(block) = func.inst_block(v) else { return false };
                let Some(index) = func.block_params(block).position(|p| p == v) else { return false };
                for &edge in cfg.pred_edges(block) {
                    match func.edge_args(edge).get(index) {
                        Some(&arg) => walk.stack.push(arg),
                        None => return false,
                    }
                }
                true
            }
            Op::FAdd
            | Op::FSub
            | Op::FMul
            | Op::FDiv
            | Op::FSqrt
            | Op::FNeg
            | Op::FAbs
            | Op::FMin
            | Op::FMax
            | Op::FRound
            | Op::FMulAdd
            | Op::FConvert
            | Op::SIToF
            | Op::UIToF => data.lane().is_scalar(),
            _ => false,
        };
        if !float {
            return false;
        }
    }
    true
}

/// The width of the value returned in `reg`: the widest of what the exits put there, where a
/// zero or sign extension (or an insertion into a vector register's low lane) counts with its
/// source's width and a constant with the bits it needs (at least 32).
fn result_bits(func: &Function, cfg: &Cfg, abi: &AbiDesc, ctx: &InterfaceContext, reg: RegId, walk: &mut Walk) -> u16 {
    let raw_full = func.isa().reg(reg).map_or(64, |d| d.bits);
    let full = if abi.return_address_bytes == 4 && abi.int_results.contains(&reg) {
        raw_full.min(32)
    } else {
        raw_full
    };
    let mut bits = 0u16;
    walk.visited.clear();
    walk.stack.clear();
    for &block in cfg.rpo() {
        let Some(term) = func.terminator(block) else { continue };
        match func.op(term) {
            Op::Return => {
                if let Some(value) = snapshot_value(func, term, reg) {
                    walk.stack.push(value);
                }
            }
            // A tail call returns what its callee does.
            Op::TailCall => {
                let target = func.site(func.inst(term).site()).target;
                let callee = ctx.callees.map_or(Callee::Unknown, |c| {
                    c.callee(func.inst_va(term), target, func.op(term) == Op::TailCall)
                });
                let tail_bits = match callee {
                    Callee::Summary(s, _) if s.known && s.noreturn => continue,
                    Callee::Summary(s, _) if s.known && s.result.reg == Some(reg) => s.result.bits,
                    Callee::Proto(p, _) if p.noreturn => continue,
                    Callee::Proto(p, _) => p.result.filter(|r| r.0 == reg).map_or(0, |r| r.1),
                    _ => 0,
                };
                if tail_bits == 0 || tail_bits >= full {
                    return full;
                }
                bits = bits.max(tail_bits);
            }
            _ => {}
        }
    }
    // Through block parameters (at most 64 values): the widest leaf. A function that writes
    // only the low part of the register at some exit (`mov al, 1`, `setne al`: a `bool` or `char`
    // result) returns that part: there, its constants count with the bits they need.
    let (mut constants, mut constants_partial) = (0u16, 0u16);
    let mut partial = false;
    while let Some(v) = walk.stack.pop() {
        if walk.visited.contains(&v) {
            continue;
        }
        if walk.visited.len() >= 64 {
            return full;
        }
        walk.visited.push(v);
        if func.op(v) == Op::Param {
            let Some(block) = func.inst_block(v) else { return full };
            let Some(index) = func.block_params(block).position(|p| p == v) else { return full };
            for &edge in cfg.pred_edges(block) {
                match func.edge_args(edge).get(index) {
                    Some(&arg) => walk.stack.push(arg),
                    None => return full,
                }
            }
            continue;
        }
        if let Some(c) = func.const_u64(v).filter(|_| full <= 64) {
            let plain = value_bits(func, ctx, v, full);
            constants = constants.max(plain);
            constants_partial = constants_partial.max(match c {
                _ if plain == full => full,
                0..=0xff => 8,
                0x100..=0xffff => 16,
                _ => plain,
            });
            continue;
        }
        let data = func.inst(v);
        partial |= data.op == Op::Insert && data.aux() == 0 && full <= 64;
        bits = bits.max(value_bits(func, ctx, v, full));
        if bits >= full {
            return full;
        }
    }
    bits = bits.max(if partial { constants_partial } else { constants });
    if bits == 0 { full } else { bits }
}

/// The width of a value returned in a register of `full` bits: an extension counts with its
/// source's width, an insertion into a vector register's low lane with the lane's, a constant
/// that fits 32 bits as 32, a `select` with its wider arm, a call's result with the width the
/// callee's interface gives (a value it returns of fewer bits is extended by the callee: the ABI
/// leaves the upper bits undefined, compilers zero or sign them), anything else as `full`.
fn value_bits(func: &Function, ctx: &InterfaceContext, value: Inst, full: u16) -> u16 {
    let data = func.inst(value);
    let round = |b: u16| match b {
        0..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        33..=64 => 64,
        _ => full,
    };
    match data.op {
        Op::ZExt | Op::SExt => round(func.ty(func.args(value)[0]).bits() as u16),
        // The low part written last: in a vector register a scalar lane, in a general one the
        // byte or word a `bool`/`char` result is written as (`mov al, 1`; the ABI leaves the
        // other bits undefined).
        Op::Insert if data.aux() == 0 => round(func.ty(func.args(value)[1]).bits() as u16),
        // A small number fits an `int`; a larger one may be an address (a PIE image is mapped at
        // small addresses).
        // A string literal's address is an address, however small (a small image).
        Op::Const => match func.const_u64(value) {
            Some(c) if ctx.strings.is_some_and(|s| s.string_at(c).is_some()) => full,
            Some(c) if c < 0x1_0000 || c >= 0xffff_0000 && c >> 32 == 0 => 32,
            _ => full,
        },
        Op::Select => {
            let (a, b) = (func.args(value)[1], func.args(value)[2]);
            value_bits(func, ctx, a, full).max(value_bits(func, ctx, b, full))
        }
        Op::CallDef => {
            let call = func.args(value)[0];
            let target = func.site(func.inst(call).site()).target;
            let callee = ctx.callees.map_or(Callee::Unknown, |c| {
                c.callee(func.inst_va(call), target, func.op(call) == Op::TailCall)
            });
            let bits = match callee {
                Callee::Summary(s, _) if s.known && s.result.reg == Some(data.reg()) => s.result.bits,
                Callee::Proto(p, _) => p.result.filter(|r| r.0 == data.reg()).map_or(0, |r| r.1),
                _ => 0,
            };
            if bits == 0 || bits > full { full } else { round(bits) }
        }
        _ => full,
    }
}

/// Per value: `RETURNED` when it reaches, unchanged through block parameters, a `Return`'s slot
/// of one of `regs` (the ABI's first integer and vector result registers).
fn returned_values(func: &Function, cfg: &Cfg, regs: &[RegId], marks: &mut Vec<u8>, walk: &mut Walk) {
    marks.clear();
    marks.resize(func.num_insts(), 0);
    walk.stack.clear();
    for block in func.blocks() {
        let Some(exit) = func.terminator(block).filter(|&i| func.op(i) == Op::Return) else { continue };
        for &reg in regs {
            if let Some(value) = snapshot_value(func, exit, reg) {
                walk.stack.push(value);
            }
        }
    }
    while let Some(v) = walk.stack.pop() {
        if marks[v.index()] & RETURNED != 0 {
            continue;
        }
        marks[v.index()] |= RETURNED;
        if func.op(v) != Op::Param {
            continue;
        }
        let Some(block) = func.inst_block(v) else { continue };
        let Some(index) = func.block_params(block).position(|p| p == v) else { continue };
        for (&pred, &edge) in cfg.preds(block).iter().zip(cfg.pred_edges(block)) {
            if cfg.is_reachable(pred)
                && let Some(&arg) = func.edge_args(edge).get(index)
            {
                walk.stack.push(arg);
            }
        }
    }
}

const RETURNED: u8 = 1;

/// Which result registers of each call are used.
fn call_results(
    func: &Function,
    abi: &AbiDesc,
    ctx: &InterfaceContext,
    out: &mut Interface,
    marks: &Relevance,
    direct: &[u8],
    // The weak candidate's register and what reaches it at a return (`returned_values`).
    candidate: Option<(RegId, &[u8])>,
) {
    for call in &mut out.calls {
        let callee = ctx
            .callees
            .map_or(Callee::Unknown, |c| c.callee(func.inst_va(call.call), call.target, call.tail));
        let mut candidates = [None, None];
        match callee {
            Callee::Summary(s, _) if s.known => {
                if let (ResultKind::Value, Some(reg)) = (s.result.kind, s.result.reg) {
                    candidates[0] = Some(reg);
                }
            }
            Callee::Proto(p, _) => candidates[0] = p.result.map(|(reg, _, _)| reg),
            _ => {
                candidates = [abi.int_results.first().copied(), abi.vec_results.first().copied()];
            }
        }
        if call.tail {
            call.forwards_result = true;
            call.result_use = [ResultUse::Forwarded; 2];
            continue;
        }
        let mut found = 0;
        let mut cursor = func.next_inst(call.call);
        while let Some(inst) = cursor {
            if func.op(inst) != Op::CallDef {
                break;
            }
            cursor = func.next_inst(inst);
            let reg = func.inst(inst).reg();
            let semantic = marks.marked(inst, SEMANTIC) || marks.marked(inst, LIKELY);
            let used = semantic || marks.marked(inst, RESULT);
            // Left in a weak candidate's register at a return: this function's callers decide.
            let to_candidate = candidate.is_some_and(|(c, returned)| {
                c == reg && returned.get(inst.index()).is_some_and(|&m| m & RETURNED != 0)
            });
            if semantic {
                call.semantic.insert(reg);
                // Proven only when an instruction with an effect uses it directly (or through
                // one pure operation): a merge with other values (a register reused on other
                // paths) proves nothing about this call's result.
                if !marks.marked(inst, SEMANTIC) || direct.get(inst.index()).copied().unwrap_or(0) == 0 {
                    call.likely_use.insert(reg);
                }
            } else if marks.marked(inst, RESULT) {
                call.forwards_result = true;
            }
            // Every possible result register, whatever the callee prints: what a caller may
            // read (return demand).
            let class = if abi.int_results.first() == Some(&reg) {
                Some(0)
            } else if abi.vec_results.first() == Some(&reg) {
                Some(1)
            } else {
                None
            };
            if let Some(class) = class {
                let level = if marks.marked(inst, SEMANTIC) && !call.likely_use.contains(reg) {
                    ResultUse::Semantic
                } else if semantic {
                    ResultUse::Likely
                } else if marks.marked(inst, RESULT) || to_candidate {
                    // Returned unchanged as this function's printed result: its callers decide.
                    ResultUse::Forwarded
                } else {
                    ResultUse::None
                };
                call.result_use[class] = call.result_use[class].max(level);
            }
            if used && candidates.contains(&Some(reg)) && found < 2 {
                call.results[found] = Some(reg);
                found += 1;
            }
        }
        // Primary first.
        if call.results[1] == candidates[0] && candidates[0].is_some() {
            call.results.swap(0, 1);
        }
    }
}

/// Per value: 1 when an instruction with an effect (not an exit, not a block parameter; a call
/// through its target or a proven argument) uses it, 2 when a pure operation the semantic marking
/// reached and such an instruction uses does.
fn direct_uses(
    func: &Function,
    marks: &Relevance,
    out: &Interface,
    slots: &[(RegSet, RegSet)],
    direct: &mut Vec<u8>,
) {
    direct.clear();
    direct.resize(func.num_insts(), 0);
    let effect = |op: Op| !op.is_pure() && !matches!(op, Op::Param | Op::Return | Op::TailCall | Op::Call);
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            if effect(func.op(inst)) {
                for &arg in func.args(inst) {
                    direct[arg.index()] = 1;
                }
            }
        }
    }
    // A call uses its target and the snapshot entries its callee proves it reads.
    for (call, &(semantic, _)) in out.calls.iter().zip(slots) {
        let inst = call.call;
        let regs = func.site_reads(func.inst(inst).site());
        let args = func.args(inst);
        let head = args.len() - regs.len();
        for (i, &arg) in args.iter().enumerate() {
            if i < head || semantic.contains(regs[i - head]) {
                direct[arg.index()] = 1;
            }
        }
    }
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            let op = func.op(inst);
            if op.is_pure() && direct[inst.index()] == 1 && marks.marked(inst, SEMANTIC) {
                for &arg in func.args(inst) {
                    if direct[arg.index()] == 0 {
                        direct[arg.index()] = 2;
                    }
                }
            }
        }
    }
}

/// The parameter list.
#[allow(clippy::too_many_arguments)]
fn params(
    func: &Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    ctx: &InterfaceContext,
    frame: &FrameInfo,
    out: &mut Interface,
    marks: &Relevance,
    forwarded: RegSet,
    likely_from_callees: RegSet,
    summary_reads: RegSet,
    s: &mut PresentScratch,
) {
    let slots = abi.int_args.len() + abi.vec_args.len();
    let mut used = 0u16;
    let mut likely = 0u16;
    let mut maybe = 0u16;
    let mut entry_values = [None; 16];
    for inst in func.block_insts(func.entry()) {
        let data = func.inst(inst);
        if data.op != Op::EntryReg {
            continue;
        }
        let Some(k) = ParamShape::slot_of(abi, data.reg()) else { continue };
        if k >= 16 {
            continue;
        }
        entry_values[k] = Some(inst);
        if marks.marked(inst, SEMANTIC) || marks.marked(inst, RESULT) {
            used |= 1 << k;
        } else if marks.marked(inst, LIKELY) {
            // Passed (moved, or computed into) a `likely` argument of another call.
            used |= 1 << k;
            likely |= 1 << k;
        } else if s.positioned.contains(data.reg()) {
            // Handed on in a call whose stack arguments prove the register positions.
            used |= 1 << k;
            likely |= 1 << k;
        } else if forwarded.contains(data.reg()) || likely_from_callees.contains(data.reg()) {
            // Only left untouched in its own register inside a call's prepared prefix: measured
            // on SQLite, wrong 9 times in 10 as a parameter; not printed, the list is marked
            // incomplete.
            maybe |= 1 << k;
        }
    }
    // Passed-on parameters every direct caller sets (return demand's second pass): `likely`.
    used |= ctx.extra_params;
    likely |= ctx.extra_params;
    // Variadic definition: the register save area (System V) or the homed registers (Win64).
    let ints = abi.int_args.len();
    let variadic = s.variadic;
    if let Some((start, _)) = variadic {
        // The fixed parameters are the integer registers before the first saved one. System V
        // saves the vector registers whole: one whose only use is that save is no parameter.
        for k in start..ints {
            used &= !(1 << k);
            likely &= !(1 << k);
            maybe &= !(1 << k);
        }
        out.variadic = true;
        out.al_guarded = !abi.args_share_positions && al_guarded(func, cfg, abi, &entry_values[ints..slots]);
    }
    // Present: up to the last used slot of each sequence (Win64: of the positions). A slot is
    // `likely` when no proven used slot lies at or above it.
    let mut present = 0u16;
    let mut present_likely = 0u16;
    let mut fill = |range: core::ops::Range<usize>| {
        let mut proven_above = false;
        let mut top_seen = false;
        for k in range.rev() {
            let is_used = used & (1 << k) != 0;
            if is_used {
                top_seen = true;
                proven_above |= likely & (1 << k) == 0;
            }
            if top_seen {
                present |= 1 << k;
                if !proven_above {
                    present_likely |= 1 << k;
                }
            }
        }
    };
    if abi.args_share_positions {
        let n = ints.min(abi.vec_args.len());
        let mut proven_above = false;
        let mut top_seen = false;
        for pos in (0..n).rev() {
            let (int_used, vec_used) = (used & (1 << pos) != 0, used & (1 << (ints + pos)) != 0);
            let k = if vec_used && !int_used { ints + pos } else { pos };
            if int_used || vec_used {
                top_seen = true;
                proven_above |= likely & (1 << k) == 0;
            }
            if top_seen {
                present |= 1 << k;
                if !proven_above {
                    present_likely |= 1 << k;
                }
            }
        }
    } else {
        fill(0..ints);
        fill(ints..slots);
    }
    // A function that reads a stack parameter takes every register position before it (Win64:
    // the four positions; System V: the integer registers): those it does not read are unused
    // parameters, or the declaration would number the first stack parameter as a register one
    // (`f(a1, a2, a3, a4)` for `rcx, rdx, r8, [rsp+0x28]` where a caller's fourth argument goes
    // to `r9`).
    let first = i64::from(abi.return_address_bytes) + i64::from(abi.shadow_space);
    let reads_stack = variadic.is_none()
        && (s.handed_stack != 0
            || frame.inputs.iter().any(|i| i.area == Area::Incoming && i.offset >= first));
    if reads_stack {
        if abi.args_share_positions {
            for pos in 0..ints.min(abi.vec_args.len()) {
                if present & (1 << pos | 1 << (ints + pos)) == 0 {
                    present |= 1 << pos;
                }
            }
        } else {
            present |= ((1u32 << ints.min(16)) - 1) as u16;
        }
    }
    let shape = ParamShape { present, likely: present_likely, ..ParamShape::default() };
    shape.ordered(abi, &mut s.order);
    let widths = widths(func, abi, &s.entry_bits);
    for &k in &s.order {
        let Some(reg) = ParamShape::slot_reg(abi, k) else { continue };
        let is_vec = k >= ints;
        let bits = widths[k].max;
        out.params.push(Param {
            loc: Loc::Reg(reg),
            bits: if bits == 0 { func.isa().reg(reg).map_or(64, |d| d.bits) } else { bits },
            class: if is_vec { ValueClass::Float } else { ValueClass::Int },
            evidence: if present_likely & (1 << k) != 0 { Evidence::Likely } else { Evidence::Proven },
            used: used & (1 << k) != 0,
            name: None,
        });
    }
    // Stack parameters: the incoming slots the function reads.
    let stride: i64 = if abi.return_address_bytes == 4 { 4 } else { 8 };
    let max_bits: u16 = (stride as u16) * 8;
    let top = frame
        .inputs
        .iter()
        .filter(|i| i.area == Area::Incoming && i.offset >= first)
        .map(|i| (i.offset + i64::from(i.size.max(1)) - 1 - first) / stride)
        .chain((s.handed_stack != 0).then(|| i64::from(31 - s.handed_stack.leading_zeros())))
        .max();
    if let Some(top) = top.filter(|_| variadic.is_none()) {
        for slot in 0..=top.min(255) {
            let off = first + stride * slot;
            // The bytes of the slot's word the function reads (an input may cover two words:
            // a 16-byte copy of two parameters).
            let extent = frame
                .inputs
                .iter()
                .filter(|i| i.offset < off + stride && i.offset + i64::from(i.size) > off)
                .map(|i| (i.offset + i64::from(i.size)).min(off + stride) - off)
                .max();
            out.params.push(Param {
                loc: Loc::Stack(off),
                bits: extent.map_or(max_bits, |bytes| ((bytes as u16) * 8).next_power_of_two().clamp(8, max_bits)),
                class: ValueClass::Int,
                evidence: Evidence::Proven,
                used: extent.is_some(),
                name: None,
            });
        }
    }
    out.params_evidence =
        if present_likely != 0 || maybe & !present != 0 { Evidence::Likely } else { Evidence::Proven };
    if let Some((proto, evidence)) = ctx.own {
        apply_own_prototype(abi, &proto, evidence, out, used);
    }
    params_extra(func, abi, summary_reads, out);
}

/// `Interface::params_extra` and where those registers go (`params_extra_why`): the argument
/// registers the summary reads that the printed list leaves out. A variadic function's `...`
/// covers them.
fn params_extra(func: &Function, abi: &AbiDesc, reads: RegSet, out: &mut Interface) {
    if out.variadic {
        return;
    }
    let mut extra = reads.intersection(arg_regs(abi));
    for p in &out.params {
        if let Loc::Reg(reg) = p.loc {
            extra.remove(reg);
        }
    }
    out.params_extra = extra;
    if extra.is_empty() {
        return;
    }
    let mut why = 0u8;
    let mut found = RegSet::EMPTY;
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            let op = func.op(inst);
            if !matches!(op, Op::Call | Op::TailCall | Op::IndirectJump) {
                continue;
            }
            let regs = func.site_reads(func.inst(inst).site());
            let args = func.args(inst);
            let head = args.len() - regs.len().min(args.len());
            for (&reg, &v) in regs.iter().zip(&args[head..]) {
                if extra.contains(reg) && func.op(v) == Op::EntryReg && func.inst(v).reg() == reg {
                    found.insert(reg);
                    why |= match op {
                        Op::IndirectJump => EXTRA_JUMP,
                        Op::TailCall => EXTRA_TAIL_CALL,
                        _ if func.site(func.inst(inst).site()).target.is_none() => EXTRA_INDIRECT_CALL,
                        _ => EXTRA_CALL,
                    };
                }
            }
        }
    }
    if !extra.difference(found).is_empty() {
        why |= EXTRA_OTHER;
    }
    out.params_extra_why = why;
}

/// Records the demanded bits of each argument register's entry value in the marking just
/// finished (`first`: start afresh).
fn record_entry_bits(func: &Function, abi: &AbiDesc, marks: &Relevance, out: &mut [u128; 16], first: bool) {
    if first {
        *out = [0; 16];
    }
    for inst in func.block_insts(func.entry()) {
        let data = func.inst(inst);
        if data.op != Op::EntryReg {
            continue;
        }
        if let Some(k) = ParamShape::slot_of(abi, data.reg()).filter(|&k| k < 16) {
            let bits = func.ty(inst).bits();
            let own = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
            out[k] |= marks.mask(inst) & own;
        }
    }
}

/// Parameter widths from the bits of each entry value that matter: the highest one, rounded up
/// to 8, 16, 32 or 64 (a vector register: 32 is a `float`, 64 a `double`, more a vector).
fn widths(_func: &Function, abi: &AbiDesc, bits: &[u128; 16]) -> [Width; 16] {
    let mut out = [Width::default(); 16];
    let ints = abi.int_args.len();
    for k in 0..16 {
        let top = 128 - bits[k].leading_zeros();
        if top == 0 {
            continue;
        }
        let rounded = match top {
            0..=8 if k < ints => 8,
            0..=16 if k < ints => 16,
            0..=32 => 32,
            33..=64 => 64,
            _ => 128,
        };
        out[k].max = rounded;
    }
    out
}

/// Whether the entry vector registers are used only by stores that execute when `al` (the low
/// byte of the first integer result register) is not zero: the System V `va_start` prologue,
/// `test al, al; je skip; movaps [save], xmm0; …`.
fn al_guarded(func: &Function, cfg: &Cfg, abi: &AbiDesc, entries: &[Option<Inst>]) -> bool {
    let Some(&al) = abi.int_results.first() else { return false };
    let is_al = |v: Inst| {
        let data = func.inst(v);
        let source = match data.op {
            Op::Trunc => func.args(v)[0],
            Op::Extract if data.aux() == 0 => func.args(v)[0],
            _ => return false,
        };
        let inner = func.inst(source);
        func.ty(v).bits() == 8 && inner.op == Op::EntryReg && inner.reg() == al
    };
    // The block runs only when `al` is not zero: its one predecessor branches on `al == 0` (to
    // the other side) or on `al != 0` (to it).
    let guarded = |block: Block| {
        let [pred] = cfg.preds(block) else { return false };
        let Some(term) = func.terminator(*pred) else { return false };
        if func.op(term) != Op::Branch {
            return false;
        }
        let cond = func.args(term)[0];
        let data = func.inst(cond);
        if data.op != Op::ICmp {
            return false;
        }
        let (a, b) = (func.args(cond)[0], func.args(cond)[1]);
        if !(is_al(a) && func.const_u64(b) == Some(0)) {
            return false;
        }
        let mut succs = func.block_succs(*pred);
        let (taken, not_taken) = match (succs.next(), succs.next()) {
            (Some(t), Some(n)) => (func.edge_target(t), func.edge_target(n)),
            _ => return false,
        };
        if taken == not_taken {
            return false;
        }
        match data.int_cc() {
            fd_ir::IntCC::Eq => not_taken == block,
            fd_ir::IntCC::Ne => taken == block,
            _ => false,
        }
    };
    for &entry in entries.iter().flatten() {
        for block in func.blocks() {
            for inst in func.block_insts(block) {
                let args = func.args(inst);
                let mut on_edge = false;
                func.for_each_use(inst, |u| on_edge |= u == entry);
                if !on_edge {
                    continue;
                }
                let only_stored = func.op(inst) == Op::Store && args[1] == entry && args[0] != entry;
                if !only_stored || !guarded(block) {
                    return false;
                }
            }
        }
    }
    true
}

/// The first integer argument slot saved by a `va_start` prologue, when the function has one.
///
/// System V: every integer argument register from slot `k` on is stored, as its entry value, at
/// consecutive 8-byte offsets of one frame area, and the address of the area (or of its first
/// saved register) is used as a value: it goes into the `va_list`. Win64: the same, into the
/// caller's home area (`8 + 8k` from the entry stack pointer).
fn variadic_start(func: &Function, abi: &AbiDesc) -> Option<(usize, i64)> {
    let ints = abi.int_args.len();
    if ints == 0 || ints > 8 {
        return None;
    }
    let sp = func
        .block_insts(func.entry())
        .find(|&i| func.op(i) == Op::EntryReg && func.inst(i).reg() == abi.sp)?;
    let frame_offset = |addr: Inst| -> Option<i64> {
        if addr == sp {
            return Some(0);
        }
        let data = func.inst(addr);
        if data.op != Op::Add || func.args(addr)[0] != sp {
            return None;
        }
        func.const_u64(func.args(addr)[1]).map(|c| c as i64)
    };
    let mut stored: [Option<i64>; 8] = [None; 8];
    let mut vec_stored: [Option<i64>; 8] = [None; 8];
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            if func.op(inst) != Op::Store {
                continue;
            }
            let (addr, value) = (func.args(inst)[0], func.args(inst)[1]);
            let data = func.inst(value);
            if data.op != Op::EntryReg {
                continue;
            }
            let Some(off) = frame_offset(addr) else { continue };
            if let Some(k) = abi.int_args.iter().position(|&r| r == data.reg()) {
                stored[k] = Some(off);
            } else if let Some(k) = abi.vec_args.iter().position(|&r| r == data.reg()).filter(|&k| k < 8) {
                vec_stored[k] = Some(off);
            }
        }
    }
    // The longest run of saved registers ending at the last integer slot.
    let last = stored[ints - 1]?;
    let mut start = ints - 1;
    while start > 0 && stored[start - 1] == Some(last - 8 * (ints - start) as i64) {
        start -= 1;
    }
    let base = last - 8 * (ints - 1) as i64;
    if abi.args_share_positions && base != i64::from(abi.return_address_bytes) {
        return None;
    }
    // System V: either the vector registers follow in the same area, 16 bytes each (gcc and
    // clang save all eight when a float may be read), or the address of the incoming stack area
    // (the `va_list`'s overflow area) is used as a value. Without either, consecutive stores of
    // the integer registers are more likely a structure built from the arguments.
    let rab = i64::from(abi.return_address_bytes);
    let value_use = |wanted: &dyn Fn(i64) -> bool| {
        func.blocks().any(|block| {
            func.block_insts(block).any(|inst| {
                let op = func.op(inst);
                func.args(inst).iter().enumerate().any(|(i, &arg)| {
                    let as_address = op == Op::Load || (op == Op::Store && i == 0);
                    !as_address && frame_offset(arg).is_some_and(wanted)
                })
            })
        })
    };
    if !abi.args_share_positions {
        let vec_base = base + 8 * ints as i64;
        let all = abi.vec_args.len().min(8);
        let vectors = (0..all).all(|k| vec_stored[k] == Some(vec_base + 16 * k as i64));
        if !vectors && !value_use(&|off| off >= rab && off % 8 == 0) {
            return None;
        }
    }
    // The area's address is used as a value (not only as the address of a load or store).
    let first_saved = base + 8 * start as i64;
    // Win64 (MSVC): the prologue homes all four registers, the fixed ones too, and `va_start`
    // takes the address of the home slot after the last fixed parameter (`lea r8, [r11+0x10]`
    // for one fixed parameter). The lowest such address inside the saved run says where the
    // variadic arguments begin; a home slot from there on that the function loads directly is
    // a named parameter (an unoptimised function homes its registers and may take the address
    // of one), so then it is no `va_list`.
    let mut va_first: Option<i64> = None;
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            let op = func.op(inst);
            for (i, &arg) in func.args(inst).iter().enumerate() {
                let as_address = matches!(op, Op::Load) || (op == Op::Store && i == 0);
                if as_address {
                    continue;
                }
                let Some(off) = frame_offset(arg) else { continue };
                if !abi.args_share_positions {
                    if off == first_saved || off == base {
                        return Some((start, base));
                    }
                } else if off >= first_saved && off < base + 8 * ints as i64 && (off - base) % 8 == 0 {
                    va_first = Some(va_first.map_or(off, |low| low.min(off)));
                }
            }
        }
    }
    let va_first = va_first?;
    let loaded = func.blocks().any(|block| {
        func.block_insts(block).any(|inst| {
            func.op(inst) == Op::Load
                && frame_offset(func.args(inst)[0])
                    .is_some_and(|off| off >= va_first && off < base + 8 * ints as i64)
        })
    });
    (!loaded).then_some((((va_first - base) / 8) as usize, base))
}

/// Whether `inst` stores an argument register's entry value into the register save area that
/// starts at entry offset `base` (System V: 6 × 8 integer + 8 × 16 vector bytes; Win64: the home
/// area).
fn saves_argument(func: &Function, abi: &AbiDesc, sp: Option<Inst>, inst: Inst, base: i64) -> bool {
    if func.op(inst) != Op::Store {
        return false;
    }
    let (addr, value) = (func.args(inst)[0], func.args(inst)[1]);
    let data = func.inst(value);
    if data.op != Op::EntryReg || ParamShape::slot_of(abi, data.reg()).is_none() {
        return false;
    }
    let size = if abi.args_share_positions { 8 * abi.int_args.len() as i64 } else { 8 * 6 + 16 * 8 };
    let Some(sp) = sp else { return false };
    let offset = if addr == sp {
        Some(0)
    } else if func.op(addr) == Op::Add && func.args(addr)[0] == sp {
        func.const_u64(func.args(addr)[1]).map(|c| c as i64)
    } else {
        None
    };
    offset.is_some_and(|off| off >= base && off < base + size)
}

/// Replaces the parameter list by the function's own prototype, unless the body uses an argument
/// register the prototype does not declare.
fn apply_own_prototype(abi: &AbiDesc, proto: &Proto, evidence: Evidence, out: &mut Interface, used: u16) {
    let mut declared = 0u16;
    for p in proto.params {
        if let Loc::Reg(reg) = p.loc
            && let Some(k) = ParamShape::slot_of(abi, reg)
        {
            declared |= 1 << k;
        }
    }
    if !proto.variadic && used & !declared != 0 {
        out.notes
            .push("the body reads an argument register its prototype does not declare: prototype not used");
        return;
    }
    out.params.clear();
    for p in proto.params {
        out.params.push(Param {
            loc: p.loc,
            bits: p.bits,
            class: p.class,
            evidence,
            used: true,
            name: Some(p.name),
        });
    }
    out.variadic = proto.variadic;
    out.params_evidence = evidence;
}

/// A value shown at a register position its callee does not read (`Arg::unread`) is one the
/// function computes from what the text names: constants, frame addresses, loads, results of
/// calls and the printed parameters. A value made from another entry register (one the function
/// reads only for this) would name a register the declaration does not have: it passes nothing
/// there (`__noarg`), as before the position was lifted.
fn unread_values_from_parameters(func: &Function, abi: &AbiDesc, out: &mut Interface) {
    let mut params = RegSet::EMPTY;
    for p in &out.params {
        if let Loc::Reg(r) = p.loc {
            params.insert(r);
        }
    }
    let named = |v: Inst| -> bool {
        let mut stack = [Inst::NONE; 16];
        let (mut top, mut seen) = (1usize, 0usize);
        stack[0] = v;
        while top > 0 {
            top -= 1;
            let v = stack[top];
            seen += 1;
            if seen > 32 {
                return false;
            }
            match func.op(v) {
                Op::EntryReg => {
                    let reg = func.inst(v).reg();
                    if reg != abi.sp && !params.contains(reg) {
                        return false;
                    }
                }
                Op::Load | Op::CallDef => {}
                _ if func.const_u64(v).is_some() => {}
                _ if func.is_removable_when_unused(v) && func.op(v) != Op::Param => {
                    for &a in func.args(v) {
                        if top == stack.len() {
                            return false;
                        }
                        stack[top] = a;
                        top += 1;
                    }
                }
                _ => return false,
            }
        }
        true
    };
    for arg in &mut out.args {
        if arg.unread
            && matches!(arg.loc, Loc::Reg(_))
            && let Some(v) = arg.value
            && !named(v)
        {
            arg.value = None;
        }
    }
}

/// The function's own incoming stack slots its tail calls hand on to a callee that reads them
/// (`PresentScratch::handed_stack`): the jumper's parameters, which its callers pass.
fn handed_stack(abi: &AbiDesc, out: &Interface) -> u32 {
    let first = i64::from(abi.return_address_bytes) + i64::from(abi.shadow_space);
    let stride: i64 = if abi.return_address_bytes == 4 { 4 } else { 8 };
    let mut handed = 0u32;
    for call in out.calls.iter().filter(|c| c.tail) {
        for arg in out.call_args(call) {
            if let (None, Some((offset, _)), false) = (arg.value, arg.slot, arg.unread)
                && offset >= first
                && (offset - first) % stride == 0
                && (offset - first) / stride < 32
            {
                handed |= 1 << ((offset - first) / stride);
            }
        }
    }
    handed
}

/// The stack slots below `slots` that the function does not read (`ParamShape::stack_unread`).
fn stack_unread(abi: &AbiDesc, frame: &FrameInfo, slots: u8) -> u32 {
    let first = i64::from(abi.return_address_bytes) + i64::from(abi.shadow_space);
    let stride: i64 = if abi.return_address_bytes == 4 { 4 } else { 8 };
    let mut unread = 0u32;
    for k in 0..u32::from(slots).min(32) {
        let lo = first + stride * i64::from(k);
        if !frame.inputs.iter().any(|i| i.offset < lo + stride && i.offset + i64::from(i.size) > lo) {
            unread |= 1 << k;
        }
    }
    unread
}

/// The compact parameter shape of the printed list.
/// [`likely_read_bits`] of a callee nothing is known about (a guessed list, and the presented
/// list that replaces one, which prints the same): the width the call site wrote, else 0.
fn prepared_width(abi: &AbiDesc, reg: RegId, prepared: Option<u16>) -> u16 {
    likely_read_bits(abi, &Callee::Unknown, reg, prepared).unwrap_or(0)
}

/// The width of the low part the code wrote of a register: `insert(base, part, 0)` of a part of
/// 8 or 16 bits, or the same simplified, `(base & -2^w) | part` with a part of at most `w` bits
/// (a constant, or a zero extension).
fn prepared_low_bits(func: &Function, value: Inst) -> Option<u16> {
    let data = func.inst(value);
    if !data.lane().is_scalar() || func.ty(value).bits() != 64 {
        return None;
    }
    let args = func.args(value);
    match data.op {
        Op::Insert if data.aux() == 0 => {
            let bits = func.ty(args[1]).bits();
            matches!(bits, 8 | 16).then_some(bits as u16)
        }
        Op::Or => {
            let part_bits = |v: Inst| match func.const_u64(v) {
                Some(c) => Some(64 - c.leading_zeros()),
                None => (func.op(v) == Op::ZExt).then(|| func.ty(func.args(v)[0]).bits()),
            };
            for (base, part) in [(args[0], args[1]), (args[1], args[0])] {
                if func.op(base) != Op::And {
                    continue;
                }
                let Some(mask) = func.args(base).iter().find_map(|&m| func.const_u64(m)) else { continue };
                for w in [8u32, 16] {
                    if mask == !((1u64 << w) - 1) && part_bits(part).is_some_and(|b| b <= w) {
                        return Some(w as u16);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn shape_of(abi: &AbiDesc, out: &Interface) -> ParamShape {
    let mut shape =
        ParamShape { variadic: out.variadic, al_guarded: out.al_guarded, ..ParamShape::default() };
    for reg in out.params_extra.iter() {
        if let Some(k) = ParamShape::slot_of(abi, reg).filter(|&k| k < 16) {
            shape.extra |= 1 << k;
        }
    }
    let first = i64::from(abi.return_address_bytes) + i64::from(abi.shadow_space);
    for p in &out.params {
        match p.loc {
            Loc::Reg(reg) => {
                if let Some(k) = ParamShape::slot_of(abi, reg).filter(|&k| k < 16) {
                    shape.present |= 1 << k;
                    if p.evidence == Evidence::Likely {
                        shape.likely |= 1 << k;
                    }
                    let narrow = if p.class == ValueClass::Float { p.bits == 32 } else { p.bits <= 32 };
                    if narrow {
                        shape.narrow |= 1 << k;
                    }
                    if p.class == ValueClass::Float && p.bits == 64 {
                        shape.double |= 1 << k;
                    }
                    if !p.used {
                        shape.unused |= 1 << k;
                    }
                    if p.class == ValueClass::Int {
                        shape.int_widths |=
                            super::width_code((1u128 << p.bits.min(64)) - 1, false) << (2 * k);
                    }
                }
            }
            Loc::Stack(off) => {
                let stride: i64 = if abi.return_address_bytes == 4 { 4 } else { 8 };
                let slot = ((off - first) / stride + 1).clamp(0, 255) as u8;
                shape.stack_slots = shape.stack_slots.max(slot);
            }
        }
    }
    shape
}
