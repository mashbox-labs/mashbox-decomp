//! Stack-frame analysis of one SSA-form function: frame addresses, slots and escapes, promotion of
//! slots to SSA values, saved registers and balance, call-site stack facts, stack inputs, the stack
//! protector. `docs/internals/STACK.md` is the description, with the validity argument this code follows.

mod canary;
mod classify;
mod exits;
mod frame;
mod live;
mod promote;
mod slots;

use fd_ir::{AbiDesc, Cfg, DomTree, Function, Op};

pub use canary::{CanaryFacts, CanarySource};
pub use frame::{
    AlignedBase, Area, Balance, Base, CallFrame, Canary, ExitFrame, FrameInfo, MemoryReason, Premises, Slot,
    SlotKind, StackArg, StackInput,
};

use classify::Classifier;
use slots::{Decision, Scan};

/// How far an escaped frame address may reach (premise P8(c), STACK.md section 2).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum EscapeRule {
    /// Every slot but the saved registers and the canary: after any escape, nothing else is promoted.
    #[default]
    WholeFrame,
    /// Only bytes at or above the lowest floor of the escapes. Not valid for every program (C++
    /// base-subobject pointers, `container_of`); offered to measure what the default costs.
    Floor,
}

/// What the stack analysis is told about the image.
#[derive(Clone, Copy, Default)]
pub struct StackContext<'a> {
    pub canary: CanaryFacts<'a>,
    pub escape_rule: EscapeRule,
}

/// Reusable buffers: one per worker thread.
#[derive(Default)]
pub struct StackScratch {
    pub(crate) cfg: Cfg,
    dom: DomTree,
    classifier: Classifier,
    scan: Scan,
    live: live::Liveness,
    promoter: promote::Promoter,
    canary: canary::CanaryScratch,
    exits: exits::ExitScratch,
}

impl StackScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Counters of one run, summed by the caller over functions.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct StackStats {
    /// Loads and stores at provable frame offsets, by what became of their slot.
    pub accesses_promoted: u32,
    pub accesses_memory: u32,
    /// Through stack-derived addresses without a provable offset.
    pub accesses_unclassified: u32,
    pub slots_promoted: u32,
    pub slots_saved: u32,
    pub slots_memory: u32,
    pub loads_replaced: u32,
    pub stores_removed: u32,
    pub stores_kept: u32,
    pub params_added: u32,
    pub escapes: u32,
    pub canaries: u32,
    /// The function changed (the caller re-simplifies).
    pub changed: bool,
    /// Liveness exceeded its size cut-off and conservative answers were used.
    pub cut_off: bool,
}

/// Analyses the frame of `func` (SSA form, after `fd_opt::optimize`), promotes what is provably
/// safe, narrows the exits, and describes the frame in `out`. The caller re-simplifies when
/// `StackStats::changed` is set.
pub fn analyze_stack(
    func: &mut Function,
    abi: &AbiDesc,
    ctx: &StackContext,
    out: &mut FrameInfo,
    scratch: &mut StackScratch,
) -> StackStats {
    let t = fd_core::phase!("stack.cfg");
    scratch.cfg.compute(func);
    drop(t);
    analyze_stack_with_cfg(func, abi, ctx, out, scratch)
}

/// [`analyze_stack`] when `scratch.cfg` is already the control-flow graph of `func`.
pub(crate) fn analyze_stack_with_cfg(
    func: &mut Function,
    abi: &AbiDesc,
    ctx: &StackContext,
    out: &mut FrameInfo,
    scratch: &mut StackScratch,
) -> StackStats {
    out.clear();
    let mut stats = StackStats::default();
    if func.terminator(func.entry()).is_none() {
        return stats;
    }
    let s = scratch;
    let t = fd_core::phase!("stack.classify");
    s.classifier.run(func, &s.cfg, abi.sp, &mut out.aligned_bases);
    drop(t);
    let t = fd_core::phase!("stack.scan");
    s.scan.run(func, &s.cfg, abi, &s.classifier.vals, &out.aligned_bases);
    s.scan.build_slots();
    drop(t);
    let t = fd_core::phase!("stack.canary");
    if let Some(removed) = canary::remove(func, abi, &ctx.canary, &s.classifier.vals, &s.scan, &mut s.canary)
    {
        let (offset, checks, source, mask) = (removed.offset, removed.checks, removed.source, removed.mask);
        out.canary = Some(Canary { offset, checks, source, mask });
        out.premises.protector = true;
        stats.canaries = 1;
        stats.changed = true;
        s.cfg.compute(func);
        s.classifier.run(func, &s.cfg, abi.sp, &mut out.aligned_bases);
        s.scan.run(func, &s.cfg, abi, &s.classifier.vals, &out.aligned_bases);
        s.scan.build_slots();
    }
    drop(t);
    let shadow = i64::from(abi.shadow_space);
    let t = fd_core::phase!("stack.live");
    s.live.run(func, &s.cfg, &s.scan, shadow);
    drop(t);
    stats.cut_off = s.live.cut_off;
    let entry_loop = !s.cfg.preds(func.entry()).is_empty();
    decide(func, abi, ctx.escape_rule, entry_loop, &mut s.scan, &s.live);
    // Restores through an unclassified address are possible only when the stack pointer itself is
    // lost somewhere: a site whose stack pointer is not a frame offset, an unknown effect on the
    // stack, a call writing the stack pointer. Then the saved-register stores stay.
    let sp_lost = s.scan.escapes.iter().any(|e| e.at.is_none())
        || s.scan.sites.iter().any(|site| {
            site.kind != slots::SiteKind::IndirectJump && !matches!(site.sp, slots::SpAt::Known { .. })
        });
    let promoting =
        s.scan.slots.iter().any(|slot| matches!(slot.decision, Decision::Promote | Decision::Saved(_)));
    if promoting {
        let _t = fd_core::phase!("stack.promote");
        s.live.run_with_sites(func, &s.cfg, &s.scan, shadow, i64::from(abi.return_address_bytes));
        s.dom.compute(func, &s.cfg);
        let inputs = promote::Inputs { abi, scan: &s.scan, live: &s.live, keep_saved_stores: sp_lost };
        let outcome = s.promoter.run(func, &s.cfg, &s.dom, &inputs, &mut out.inputs);
        stats.loads_replaced = outcome.loads_replaced;
        stats.stores_removed = outcome.stores_removed;
        stats.stores_kept = outcome.stores_kept;
        stats.params_added = outcome.params;
        stats.changed |= outcome.loads_replaced + outcome.stores_removed + outcome.params > 0;
    }
    let _t = fd_core::phase!("stack.exits");
    let before = out.exits.len();
    exits::narrow_exits(func, &s.cfg, abi, &s.classifier.vals, &s.scan, out, &mut s.exits);
    stats.changed |= out.exits.len() > before
        && out.exits.iter().any(|e| !e.preserved.is_empty() || e.balance == Balance::Balanced);
    exits::call_facts(func, &s.cfg, abi, &s.scan, &s.live, out, &mut s.exits);
    describe(func, abi, ctx.escape_rule, &s.scan, &s.live, out, &mut stats);
    stats
}

/// The promotion decision of every slot, in the order of STACK.md section 3.
fn decide(
    func: &Function,
    abi: &AbiDesc,
    rule: EscapeRule,
    entry_loop: bool,
    scan: &mut Scan,
    live: &live::Liveness,
) {
    let rab = i64::from(abi.return_address_bytes);
    let any_escape = !scan.escapes.is_empty();
    // The lowest floor; `None` when some escape is unbounded (or there is none).
    let floor = scan.escapes.iter().try_fold(i64::MAX, |low, e| e.floor.map(|f| low.min(f)));
    for i in 0..scan.slots.len() {
        let slot = scan.slots[i];
        let decision = if slot.base != Some(0) {
            Decision::Memory(MemoryReason::Aligned)
        } else if slot.lo < rab && slot.hi > 0 {
            Decision::Memory(MemoryReason::ReturnAddress)
        } else if slot.size() > 64
            || scan.slot_accesses(i as u32).any(|a| a.store && (a.lo, a.hi) != (slot.lo, slot.hi))
        {
            Decision::Memory(MemoryReason::Shape)
        } else if entry_loop {
            Decision::Memory(MemoryReason::EntryLoop)
        } else if live.below_known_sp.get(i).copied().unwrap_or(true) {
            Decision::Memory(MemoryReason::BelowCall)
        } else if let Some(reg) = saved_register(func, abi, scan, i as u32) {
            // A callee does not write a saved-register slot even when it lies in the callee's
            // shadow space (P8(b): Win64 `__chkstk` is called right after the pushes), and a
            // saved-register slot lies above the stack pointer of every call whose stack
            // pointer is not provable (P8(b): the registers are saved before the frame is
            // allocated, and a frame only grows down from there, P8(d)).
            Decision::Saved(reg)
        } else if live.below_shadow.get(i).copied().unwrap_or(true) {
            // (Below a call's stack pointer, proven or not, or inside its shadow space.)
            Decision::Memory(MemoryReason::BelowCall)
        } else if !any_escape {
            Decision::Promote
        } else {
            match (rule, floor) {
                (EscapeRule::Floor, Some(floor)) if slot.hi <= floor => Decision::Promote,
                _ => Decision::Memory(MemoryReason::Escaped),
            }
        };
        scan.slots[i].decision = decision;
    }
}

/// `Some(r)` when every store of the slot writes `EntryReg r` of one callee-saved register `r` of the
/// slot's width, and no escape points into the slot (P8(b)).
fn saved_register(func: &Function, abi: &AbiDesc, scan: &Scan, slot: u32) -> Option<fd_ir::RegId> {
    let reg = save_shaped(func, abi, scan, slot)?;
    let data = &scan.slots[slot as usize];
    let inside = scan
        .escapes
        .iter()
        .any(|e| e.designates && !e.handed_on && e.at.is_some_and(|(lo, hi)| lo < data.hi && hi >= data.lo));
    (!inside).then_some(reg)
}

/// `Some(r)` when the slot has the shape of a saved-register slot: every store of it (there is
/// one) writes `EntryReg r` of one callee-saved register `r` of the slot's width (or a 32-bit
/// truncation of `EntryReg r` under a 32-bit ABI).
pub(crate) fn save_shaped(func: &Function, abi: &AbiDesc, scan: &Scan, slot: u32) -> Option<fd_ir::RegId> {
    let data = scan.slots.get(slot as usize)?;
    let is_32 = abi.return_address_bytes == 4;
    let mut reg = None;
    for access in scan.slot_accesses(slot).filter(|a| a.store) {
        let mut stored = func.args(access.inst)[1];
        if is_32 && func.op(stored) == Op::Trunc && func.ty(stored).bits() == 32 {
            stored = func.args(stored)[0];
        }
        let value = func.inst(stored);
        if value.op != Op::EntryReg
            || (!abi.callee_saved.contains(value.reg()) && abi.link != Some(value.reg()))
            || reg.is_some_and(|r| r != value.reg())
        {
            return None;
        }
        reg = Some(value.reg());
    }
    let reg = reg?;
    let bytes = if is_32 { 4 } else { func.isa().reg(reg).map_or(0, |d| u32::from(d.bits) / 8) };
    (bytes == data.size()).then_some(reg)
}

/// Fills the slot table and the remaining summary fields of `out`.
fn describe(
    func: &Function,
    abi: &AbiDesc,
    rule: EscapeRule,
    scan: &Scan,
    live: &live::Liveness,
    out: &mut FrameInfo,
    stats: &mut StackStats,
) {
    let rab = i64::from(abi.return_address_bytes);
    let shadow = i64::from(abi.shadow_space);
    let mut lowest = 0i64;
    for (i, data) in scan.slots.iter().enumerate() {
        let (base, offset, size) = match data.base {
            Some(0) => (Base::Entry, data.lo, data.size()),
            _ => {
                let base = scan.slot_accesses(i as u32).next().map_or(0, |a| a.base);
                let lo = scan.slot_accesses(i as u32).map(|a| a.off).min().unwrap_or(0);
                let hi = scan.slot_accesses(i as u32).map(|a| a.off + i64::from(a.size)).max().unwrap_or(0);
                (Base::Aligned(base.saturating_sub(1)), lo, (hi - lo) as u32)
            }
        };
        let kind = match data.decision {
            Decision::Promote => SlotKind::Promoted,
            Decision::Saved(reg) => SlotKind::Saved(reg),
            Decision::Memory(reason) => SlotKind::Memory(reason),
        };
        match kind {
            SlotKind::Promoted => stats.slots_promoted += 1,
            SlotKind::Saved(_) => stats.slots_saved += 1,
            _ => stats.slots_memory += 1,
        }
        let accesses = data.loads + data.stores;
        if matches!(kind, SlotKind::Promoted | SlotKind::Saved(_)) {
            stats.accesses_promoted += accesses;
        } else {
            stats.accesses_memory += accesses;
        }
        if data.base == Some(0) {
            lowest = lowest.min(data.lo);
        }
        let area = area(data.lo, rab, shadow);
        let outgoing = false;
        out.slots.push(Slot {
            base,
            offset,
            size,
            kind,
            area,
            loads: data.loads,
            stores: data.stores,
            outgoing,
        });
    }
    if let Some(canary) = out.canary {
        let slot = Slot {
            base: Base::Entry,
            offset: canary.offset,
            size: 8,
            kind: SlotKind::Canary,
            area: area(canary.offset, rab, shadow),
            loads: 0,
            stores: 0,
            outgoing: false,
        };
        let at = out.slots.partition_point(|s| s.base == Base::Entry && s.offset < canary.offset);
        out.slots.insert(at, slot);
    }
    for arg in &out.stack_args {
        let Some(slot) = scan.slot_at(arg.offset) else { continue };
        let lo = scan.slots[slot as usize].lo;
        if let Some(s) = out.slots.iter_mut().find(|s| s.base == Base::Entry && s.offset == lo) {
            s.outgoing = true;
        }
    }
    for site in &scan.sites {
        if let Some(sp) = site.sp.upper() {
            lowest = lowest.min(sp);
        }
    }
    out.frame_size = lowest.unsigned_abs();
    out.dynamic = scan.unclassified > 0
        || scan
            .sites
            .iter()
            .any(|s| !matches!(s.sp, slots::SpAt::Known { .. }) && s.kind != slots::SiteKind::IndirectJump);
    out.escaped = !scan.escapes.is_empty();
    out.escape_floor =
        scan.escapes.iter().try_fold(i64::MAX, |low, e| e.floor.map(|f| low.min(f))).filter(|_| out.escaped);
    out.unclassified_accesses = scan.unclassified;
    stats.accesses_unclassified = scan.unclassified;
    stats.escapes = scan.escapes.len() as u32;
    // Stack inputs that stay memory: incoming slots live at entry (read before any store).
    for (i, data) in scan.slots.iter().enumerate() {
        if data.base != Some(0)
            || data.lo < rab
            || matches!(data.decision, Decision::Promote | Decision::Saved(_))
        {
            continue;
        }
        if live.live_in(func.entry(), i as u32) {
            out.inputs.push(StackInput {
                offset: data.lo,
                size: data.size(),
                area: area(data.lo, rab, shadow),
                load: None,
            });
        }
    }
    out.inputs.sort_unstable_by_key(|input| input.offset);
    let calls = out.calls.iter().any(|c| func.inst_block(c.inst).is_some());
    let promoted = stats.slots_promoted + stats.slots_saved > 0;
    out.premises.call_frame = promoted && calls;
    out.premises.compiler_slots = stats.slots_saved > 0 && (out.escaped || calls);
    out.premises.escape_floor = rule == EscapeRule::Floor && out.escaped && stats.slots_promoted > 0;
}

fn area(lo: i64, rab: i64, shadow: i64) -> Area {
    if lo < 0 {
        Area::Local
    } else if lo < rab {
        Area::ReturnAddress
    } else if lo < rab + shadow {
        Area::Home
    } else {
        Area::Incoming
    }
}
