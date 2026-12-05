//! Exits (preserved registers, balance, snapshot narrowing) and call-site stack facts. STACK.md
//! sections 4 and 5.

use fd_core::{DiagCode, Diagnostic};
use fd_ir::{AbiDesc, Cfg, Function, Inst, Op, RegId, RegSet, UndefReason};

use super::classify::Val;
use super::frame::{Balance, CallFrame, ExitFrame, FrameInfo, StackArg};
use super::live::Liveness;
use super::slots::{Scan, SiteKind};

#[derive(Default)]
pub(crate) struct ExitScratch {
    regs: Vec<RegId>,
    operands: Vec<Inst>,
    old_regs: Vec<RegId>,
    old_values: Vec<Inst>,
    visited: Vec<Inst>,
    stack: Vec<Inst>,
    stored: Vec<i64>,
    walk: Vec<(fd_ir::Block, u32, Option<Inst>)>,
    seen: Vec<(fd_ir::Block, u32)>,
    reach: [Reach; MAX_POSITIONS],
}

/// Largest number of values `holds_entry` looks at.
const ENTRY_WALK_LIMIT: usize = 64;

fn class(vals: &[Val], inst: Inst) -> Val {
    vals.get(inst.index()).copied().unwrap_or(Val::None)
}

/// Whether `value` is `EntryReg reg`, directly or through block parameters all of whose arguments
/// are (parameters that only receive each other and that value included). Under a 32-bit ABI,
/// `ZExt(I64, Trunc(I32, EntryReg reg))` from a 32-bit push/pop pair also counts.
fn holds_entry(
    func: &Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    value: Inst,
    reg: RegId,
    scratch: &mut ExitScratch,
) -> bool {
    let is_32 = abi.return_address_bytes == 4;
    scratch.visited.clear();
    scratch.stack.clear();
    scratch.stack.push(value);
    while let Some(v) = scratch.stack.pop() {
        if scratch.visited.contains(&v) {
            continue;
        }
        if scratch.visited.len() >= ENTRY_WALK_LIMIT {
            return false;
        }
        scratch.visited.push(v);
        let data = func.inst(v);
        match data.op {
            Op::EntryReg if data.reg() == reg => {}
            Op::ZExt | Op::Trunc if is_32 => {
                scratch.stack.push(func.args(v)[0]);
            }
            Op::Param => {
                let Some(block) = func.inst_block(v) else { return false };
                let Some(index) = func.block_params(block).position(|p| p == v) else { return false };
                for (&pred, &edge) in cfg.preds(block).iter().zip(cfg.pred_edges(block)) {
                    if !cfg.is_reachable(pred) {
                        continue;
                    }
                    match func.edge_args(edge).get(index) {
                        Some(&arg) => scratch.stack.push(arg),
                        None => return false,
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

/// Whether `value`, found in the callee-saved `reg`'s slot of an exit, is a reload of `reg` from
/// a frame slot of the shape of its saved-register slot (`save_shaped`), directly or through
/// block parameters whose other arguments are such reloads or `EntryReg reg`.
fn reloads_saved(
    func: &Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    scan: &Scan,
    value: Inst,
    reg: RegId,
    scratch: &mut ExitScratch,
) -> bool {
    let is_32 = abi.return_address_bytes == 4;
    scratch.visited.clear();
    scratch.stack.clear();
    scratch.stack.push(value);
    let mut reload = false;
    while let Some(v) = scratch.stack.pop() {
        if scratch.visited.contains(&v) {
            continue;
        }
        if scratch.visited.len() >= ENTRY_WALK_LIMIT {
            return false;
        }
        scratch.visited.push(v);
        let data = func.inst(v);
        match data.op {
            Op::EntryReg if data.reg() == reg => {}
            Op::ZExt | Op::Trunc if is_32 => {
                scratch.stack.push(func.args(v)[0]);
            }
            Op::Load => {
                let saved = scan.access(v).and_then(|a| super::save_shaped(func, abi, scan, a.slot));
                if saved != Some(reg) {
                    return false;
                }
                reload = true;
            }
            Op::Param => {
                let Some(block) = func.inst_block(v) else { return false };
                let Some(index) = func.block_params(block).position(|p| p == v) else { return false };
                for (&pred, &edge) in cfg.preds(block).iter().zip(cfg.pred_edges(block)) {
                    if !cfg.is_reachable(pred) {
                        continue;
                    }
                    match func.edge_args(edge).get(index) {
                        Some(&arg) => scratch.stack.push(arg),
                        None => return false,
                    }
                }
            }
            _ => return false,
        }
    }
    reload
}

/// Narrows the `Return` and `TailCall` snapshots and records `FrameInfo::exits`, `preserved` and
/// `balanced`. `cfg` must describe `func` as it is now (edges unchanged by promotion).
pub(crate) fn narrow_exits(
    func: &mut Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    vals: &[Val],
    scan: &Scan,
    out: &mut FrameInfo,
    scratch: &mut ExitScratch,
) {
    let rab = i64::from(abi.return_address_bytes);
    let mut preserved_everywhere = abi.callee_saved;
    let mut balanced = true;
    let mut has_ijump = false;
    for site in &scan.sites {
        let tail_call = match site.kind {
            SiteKind::Return => false,
            SiteKind::TailCall => true,
            SiteKind::IndirectJump => {
                has_ijump = true;
                continue;
            }
            SiteKind::Call { .. } => continue,
        };
        let inst = site.inst;
        let data = *func.inst(inst);
        let reads = func.site_reads(data.site());
        let args = func.args(inst);
        let head = args.len() - reads.len();
        scratch.regs.clear();
        scratch.operands.clear();
        scratch.operands.extend_from_slice(&args[..head]);
        let mut preserved = RegSet::EMPTY;
        let mut clobbered = RegSet::EMPTY;
        let mut restored = RegSet::EMPTY;
        let mut balance = Balance::Unknown;
        scratch.old_regs.clear();
        scratch.old_regs.extend_from_slice(reads);
        scratch.old_values.clear();
        scratch.old_values.extend_from_slice(&args[head..]);
        for i in 0..scratch.old_regs.len() {
            let (reg, value) = (scratch.old_regs[i], scratch.old_values[i]);
            if reg == abi.sp {
                let expected = if tail_call { 0 } else { rab };
                balance = match class(vals, value) {
                    Val::Frame { base: 0, off } if off == expected => Balance::Balanced,
                    // Win32 stdcall / fastcall / thiscall: `ret imm16` pops callee-cleaned
                    // arguments above the 4-byte return address.
                    Val::Frame { base: 0, off }
                        if rab == 4
                            && !tail_call
                            && off > expected
                            && (off - expected) % 4 == 0
                            && (off - expected) <= 256 =>
                    {
                        Balance::Balanced
                    }
                    Val::Frame { base: 0, off } => Balance::Offset(off - expected),
                    _ => Balance::Unknown,
                };
                if balance == Balance::Balanced {
                    continue;
                }
            } else if abi.callee_saved.contains(reg) && holds_entry(func, cfg, abi, value, reg, scratch) {
                preserved.insert(reg);
                continue;
            } else if abi.callee_saved.contains(reg)
                && reloads_saved(func, cfg, abi, scan, value, reg, scratch)
            {
                restored.insert(reg);
            } else {
                let data = func.inst(value);
                if data.op == Op::Undef && data.undef_reason() == UndefReason::Clobber && data.reg() == reg {
                    clobbered.insert(reg);
                }
            }
            scratch.regs.push(reg);
            scratch.operands.push(value);
        }
        // A callee-saved register the snapshot does not list is not proven at this exit.
        preserved_everywhere = preserved_everywhere.intersection(preserved);
        if balance != Balance::Balanced {
            balanced = false;
            out.diagnostics.push(
                Diagnostic::warning(DiagCode::UnprovenStack, Some(func.inst_va(inst)))
                    .with_message("stack pointer at exit not proven balanced"),
            );
        }
        if scratch.regs.len() != scratch.old_regs.len() {
            let site_id = data.site();
            func.set_site_reads(site_id, &scratch.regs);
            let new = func.variadic(data.op, data.sub, data.ty, &[], &scratch.operands, site_id.as_u32());
            func.replace(inst, new);
        }
        out.premises.reloaded_saves |= !restored.is_empty();
        out.exits.push(ExitFrame { inst, tail_call, balance, preserved, clobbered, restored });
    }
    if out.exits.is_empty() || has_ijump {
        preserved_everywhere = RegSet::EMPTY;
    }
    out.preserved = preserved_everywhere;
    out.balanced = balanced && !out.exits.is_empty();
}

/// Records `FrameInfo::calls` and `stack_args`: the stack pointer at each call and its prepared
/// stack arguments, the store that reaches the call at each argument position (STACK.md
/// section 5).
#[allow(clippy::too_many_arguments)]
pub(crate) fn call_facts(
    func: &Function,
    cfg: &Cfg,
    abi: &AbiDesc,
    scan: &Scan,
    live: &Liveness,
    out: &mut FrameInfo,
    scratch: &mut ExitScratch,
) {
    let shadow = i64::from(abi.shadow_space);
    let rab = i64::from(abi.return_address_bytes);
    let stride: i64 = if rab == 4 { 4 } else { 8 };
    // The entry offsets some store writes exactly: the only positions worth a walk.
    scratch.stored.clear();
    for block in cfg.rpo() {
        for inst in func.block_insts(*block) {
            if func.op(inst) == Op::Store
                && let Some(a) = scan.access(inst)
                && a.base == 0
                && a.size <= stride as u32
            {
                scratch.stored.push(a.lo);
            }
        }
    }
    scratch.stored.sort_unstable();
    scratch.stored.dedup();
    for site in &scan.sites {
        let tail = match site.kind {
            SiteKind::Call { .. } => false,
            // A jump made at the entry stack pointer: the callee's stack arguments are this
            // function's own incoming slots, as if a call were made one return address up.
            SiteKind::TailCall if site.sp.exact() == Some(0) => true,
            _ => continue,
        };
        let call = site.inst;
        let sp = if tail { Some(rab) } else { site.sp.exact() };
        // (No slot is live after a tail call: the area is bounded by the argument positions.)
        let area_end = if tail { rab + shadow + stride * 32 } else { live.area_end(call).unwrap_or(0) };
        let first = out.stack_args.len() as u32;
        // A call whose stack pointer is no frame offset (after a dynamic allocation): its
        // positions are offsets from that stack pointer's value, written by stores addressed
        // from the same value.
        let relative = match sp {
            Some(_) => None,
            None => snapshot_sp(func, abi, call).filter(|_| !tail),
        };
        let locate = Locate { scan, relative };
        let start = match (sp, relative) {
            (Some(sp), _) => Some(sp + shadow),
            (None, Some(_)) => Some(shadow),
            (None, None) => None,
        };
        let mut written = 0u32;
        if let Some(start) = start {
            let mut wanted = 0u32;
            for k in 0..MAX_POSITIONS {
                let lo = start + stride * k as i64;
                if relative.is_some() {
                    wanted |= 1 << k;
                    continue;
                }
                if lo >= area_end {
                    break;
                }
                if scratch.stored.binary_search(&lo).is_ok() {
                    wanted |= 1 << k;
                }
            }
            written = if relative.is_some() { 0 } else { wanted };
            reaching_stores(func, cfg, &locate, call, start, stride, wanted, scratch);
            // Every position written: one the function left alone still holds its own incoming
            // argument (a tail call), or one the callee does not read (a call), so a gap does
            // not end the list.
            for (k, &reach) in scratch.reach.iter().enumerate() {
                if let Reach::Store(store) = reach {
                    let lo = start + stride * k as i64;
                    let size = func.ty(func.args(store)[1]).bits() / 8;
                    let only_argument = relative.is_none() && only_argument(scan, lo);
                    let value = func.args(store)[1];
                    out.stack_args.push(StackArg { offset: lo, size, value, store, only_argument });
                }
            }
        }
        let count = out.stack_args.len() as u32 - first;
        let frame = CallFrame {
            inst: call,
            sp,
            relative: relative.is_some(),
            written,
            args: (first, count),
            area_end,
        };
        if tail {
            out.tail_calls.push(frame);
        } else {
            out.calls.push(frame);
        }
    }
}

/// Whether the slot at entry offset `lo` is never loaded and no escaping frame address points
/// into it (`StackArg::only_argument`).
fn only_argument(scan: &Scan, lo: i64) -> bool {
    let Some(slot) = scan.slot_at(lo).and_then(|i| scan.slots.get(i as usize)) else { return false };
    slot.loads == 0
        && !scan
            .escapes
            .iter()
            .any(|e| e.designates && e.at.is_some_and(|(a, b)| a < slot.hi && b >= slot.lo))
}

/// The stack pointer operand of a call's snapshot.
fn snapshot_sp(func: &Function, abi: &AbiDesc, call: Inst) -> Option<Inst> {
    let regs = func.site_reads(func.inst(call).site());
    let args = func.args(call);
    let head = args.len().checked_sub(regs.len())?;
    regs.iter().position(|&r| r == abi.sp).and_then(|i| args.get(head + i).copied())
}

/// Where a store writes, in the coordinates of one call's argument positions.
struct Locate<'a> {
    scan: &'a Scan,
    /// The call's stack pointer value when the positions are offsets from it.
    relative: Option<Inst>,
}

/// A store's place for [`reaching_stores`].
enum Place {
    /// `[lo, hi)`, exact when the bytes are exactly known.
    At { lo: i64, hi: i64, exact: bool },
    /// Nothing that can write an argument position (see [`reaching_stores`]).
    Elsewhere,
}

impl Locate<'_> {
    fn place(&self, func: &Function, store: Inst) -> Place {
        let size = i64::from(func.ty(func.args(store)[1]).bits() / 8);
        match self.relative {
            None => match self.scan.access(store) {
                Some(a) => Place::At { lo: a.lo, hi: a.hi, exact: a.base == 0 },
                None => Place::Elsewhere,
            },
            Some(sp) => {
                let addr = func.args(store)[0];
                let (sp_base, sp_off) = base_const_offset(func, sp);
                let (addr_base, addr_off) = base_const_offset(func, addr);
                let off = (sp_base == addr_base).then(|| addr_off.wrapping_sub(sp_off));
                match off {
                    Some(lo) => Place::At { lo, hi: lo.saturating_add(size), exact: true },
                    None => Place::Elsewhere,
                }
            }
        }
    }
}

/// Decomposes `inst` into `(base, offset)` by peeling `Add`/`Sub` with integer constants (up to 32
/// steps), so consecutive `push` stores (`sp0 - 4`, `sp0 - 8`, `sp0 - 12`) resolve relative to
/// `sp_call = sp0 - 12` even when `sp0` is `Val::Derived`.
fn base_const_offset(func: &Function, mut inst: Inst) -> (Inst, i64) {
    let mut off = 0i64;
    for _ in 0..32 {
        let args = func.args(inst);
        match func.op(inst) {
            Op::Add if args.len() == 2 => {
                if let Some(c) = func.const_u64(args[1]) {
                    off = off.wrapping_add(c as i64);
                    inst = args[0];
                    continue;
                }
                if let Some(c) = func.const_u64(args[0]) {
                    off = off.wrapping_add(c as i64);
                    inst = args[1];
                    continue;
                }
            }
            Op::Sub if args.len() == 2 => {
                if let Some(c) = func.const_u64(args[1]) {
                    off = off.wrapping_sub(c as i64);
                    inst = args[0];
                    continue;
                }
            }
            _ => {}
        }
        break;
    }
    (inst, off)
}

/// Argument positions looked at per call (the fifth to the twentieth argument on Win64).
const MAX_POSITIONS: usize = 16;
/// Blocks a walk for one call looks at; beyond, its pending positions have no store.
const MAX_WALK_BLOCKS: usize = 64;

/// What reaches a call at one argument position.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Reach {
    /// No store of the function writes the position.
    #[default]
    Nothing,
    /// This store, on every path to the call, with nothing that may write the position after it.
    Store(Inst),
    /// A path from the entry with no store.
    Entry,
    /// A call or unknown effect between a store and the call (P8(a): a callee writes its own
    /// argument area).
    Kill,
    /// A store that covers part of the position, or a store through a frame address whose
    /// offset is not provable.
    Partial,
    /// Different stores on different paths.
    Merge,
    /// The walk's bound.
    Limit,
}

/// Fills `scratch.reach[k]` for the positions `start + 8k` of `wanted` (the others: `Nothing`):
/// a backward walk from `call` over every path, ending on each at the first store to the
/// position, a call or unknown effect, or the entry. Stores through any other address (a pointer
/// that is no frame address, a frame address whose offset is not provable) do not end it: no
/// pointer the program computes reaches the argument positions of a call between the stores
/// that prepare them and the call (P8(a)).
#[allow(clippy::too_many_arguments)]
fn reaching_stores(
    func: &Function,
    cfg: &Cfg,
    locate: &Locate,
    call: Inst,
    start: i64,
    stride: i64,
    wanted: u32,
    scratch: &mut ExitScratch,
) {
    scratch.reach = [Reach::Nothing; MAX_POSITIONS];
    if wanted == 0 {
        return;
    }
    let Some(home) = func.inst_block(call) else { return };
    scratch.walk.clear();
    scratch.seen.clear();
    scratch.walk.push((home, wanted, Some(call)));
    let mut resolved = 0u32;
    let set = |reach: &mut [Reach; MAX_POSITIONS], k: usize, r: Reach| {
        reach[k] = match (reach[k], r) {
            (Reach::Nothing, r) => r,
            (Reach::Store(a), Reach::Store(b)) if a == b => Reach::Store(a),
            (Reach::Store(_), Reach::Store(_)) => Reach::Merge,
            (Reach::Store(_), r) => r,
            (old, _) => old,
        };
    };
    let mut blocks = 0usize;
    while let Some((block, mut pending, from)) = scratch.walk.pop() {
        pending &= !resolved;
        if pending == 0 {
            continue;
        }
        blocks += 1;
        if blocks > MAX_WALK_BLOCKS {
            for k in 0..MAX_POSITIONS {
                if pending & (1 << k) != 0 {
                    set(&mut scratch.reach, k, Reach::Limit);
                    resolved |= 1 << k;
                }
            }
            continue;
        }
        let mut cursor = match from {
            Some(inst) => func.prev_inst(inst),
            None => func.terminator(block),
        };
        while let Some(inst) = cursor {
            if pending == 0 {
                break;
            }
            cursor = func.prev_inst(inst);
            match func.op(inst) {
                Op::Call | Op::Unknown => {
                    for k in 0..MAX_POSITIONS {
                        if pending & (1 << k) != 0 {
                            set(&mut scratch.reach, k, Reach::Kill);
                            resolved |= 1 << k;
                        }
                    }
                    pending = 0;
                }
                Op::Store => {
                    let Place::At { lo: slo, hi: shi, exact } = locate.place(func, inst) else { continue };
                    for k in 0..MAX_POSITIONS {
                        if pending & (1 << k) == 0 {
                            continue;
                        }
                        let lo = start + stride * k as i64;
                        if shi <= lo || slo >= lo + stride {
                            continue;
                        }
                        pending &= !(1 << k);
                        if exact && slo == lo && shi - slo <= stride {
                            set(&mut scratch.reach, k, Reach::Store(inst));
                        } else {
                            set(&mut scratch.reach, k, Reach::Partial);
                            resolved |= 1 << k;
                        }
                    }
                }
                _ => {}
            }
        }
        if pending == 0 {
            continue;
        }
        if block == func.entry() || cfg.preds(block).is_empty() {
            for k in 0..MAX_POSITIONS {
                if pending & (1 << k) != 0 {
                    set(&mut scratch.reach, k, Reach::Entry);
                    resolved |= 1 << k;
                }
            }
            continue;
        }
        for &pred in cfg.preds(block) {
            // A block is walked once per position.
            let i = match scratch.seen.iter().position(|&(b, _)| b == pred) {
                Some(i) => i,
                None => {
                    scratch.seen.push((pred, 0));
                    scratch.seen.len() - 1
                }
            };
            let new = pending & !scratch.seen[i].1;
            scratch.seen[i].1 |= new;
            if new != 0 {
                scratch.walk.push((pred, new, None));
            }
        }
    }
}
