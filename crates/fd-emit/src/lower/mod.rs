//! Lowering: SSA function + region tree -> [`Ast`].
//!
//! The passes, each linear in the function (`docs/internals/EMIT.md` gives the rules and why they are
//! sound):
//!
//! 1. `classify`: which instructions are needed, how often each value is used, and what each
//!    value becomes: a leaf rebuilt at every use, a part of its only user's expression, or a
//!    variable.
//! 2. `coalesce`: liveness of the values that block parameters connect, at the positions where
//!    the lowered text reads them, and merging of parameters with their arguments when their
//!    live ranges do not intersect.
//! 3. `build`: one walk of the region tree that writes statements, conditions and the parallel
//!    copies of every edge.
//! 4. `vars`: the declared type class of every variable, and the frame layout.

mod build;
mod classify;
mod coalesce;
mod rotate;
mod vars;

use fd_core::{BitSet, IdxVec};
use fd_ir::{AbiDesc, Block, Cfg, DomTree, Function, Inst, Op, UndefReason};
use fd_structure::{NodeId, Regions};

use crate::ast::{Arg, Ast, Case, ExprId, VarId};
use crate::{EmitInput, EmitOptions, EmitStats, Facts};

/// What a value (or a void instruction) becomes in the text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Class {
    /// Not emitted on its own: dead, or a void instruction handled by its region node.
    None,
    /// A constant or a frame address: rebuilt at every use.
    Leaf,
    /// A width cast of a variable that is used several times: rebuilt at every use.
    Cast,
    /// A repeated `EntryReg` of a register: the first one stands for it.
    Alias,
    /// Part of the expression of its only user.
    Inline,
    /// A variable assigned where the instruction stands.
    Var,
    /// A variable assigned by the call, unknown effect or intrinsic it projects.
    Out,
    /// A block parameter: a variable assigned by the copies of the incoming edges.
    Param,
    /// The value of a register at function entry.
    Input,
    /// A statement of its own: store, call, unknown effect, trap check, unused division.
    Stmt,
}

impl Class {
    /// The value lives in a variable.
    #[inline]
    pub fn is_variable(self) -> bool {
        matches!(self, Class::Var | Class::Out | Class::Param | Class::Input)
    }
}

/// The instruction is emitted (or part of something emitted).
pub(crate) const NEEDED: u8 = 1;
/// The value must be a variable: it is used from a block the entry does not reach.
pub(crate) const FORCE_VAR: u8 = 2;
/// The value's expression must be evaluated exactly once and unconditionally: it holds a
/// division that can trap, or a call.
pub(crate) const ONCE: u8 = 4;
/// The value's expression holds a call.
pub(crate) const CALL: u8 = 8;

/// Marks the part (not the base) in `LowerScratch::need_inserts`.
pub(crate) const PART: u32 = 1 << 31;

pub(crate) const NO_SENS: u32 = u32::MAX;
pub(crate) const NO_CAND: u32 = u32::MAX;

/// Deepest expression a value is inlined into; beyond it the value becomes a variable. Bounds
/// the recursion of everything that walks expressions, and the length of a printed line.
pub(crate) const MAX_EXPR_DEPTH: u8 = 12;

/// One entry of a candidate's live range: what the lowered text does with it in one block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LiveEntry {
    pub block: u32,
    /// Position number of the last statement of the block that reads the value; 0 when none.
    pub last_use: u32,
    pub live_out: bool,
    pub live_in: bool,
}

/// Per-thread buffers of the lowering. Nothing in it survives a function.
#[derive(Default)]
pub struct LowerScratch {
    /// Copy nodes of the region tree around the statement being written (`EmitStats::copied`).
    pub(crate) copy_depth: u32,
    // -- per instruction --
    pub(crate) uses: IdxVec<Inst, u32>,
    pub(crate) user: IdxVec<Inst, Inst>,
    pub(crate) class: IdxVec<Inst, Class>,
    pub(crate) flags: IdxVec<Inst, u8>,
    /// Position number: increasing along every block, parameters first.
    pub(crate) num: IdxVec<Inst, u32>,
    /// Number of barrier instructions before this one in its block.
    pub(crate) epoch: IdxVec<Inst, u32>,
    /// Epoch of the earliest load or trapping op in the value's inline expression.
    pub(crate) sens: IdxVec<Inst, u32>,
    pub(crate) depth: IdxVec<Inst, u8>,
    /// The statement an inlined instruction ends up in.
    pub(crate) root: IdxVec<Inst, Inst>,
    pub(crate) cand: IdxVec<Inst, u32>,
    pub(crate) var: IdxVec<Inst, VarId>,
    /// The first `EntryReg` of each register.
    pub(crate) first_entry: Vec<Inst>,
    /// Scratch list of the values one instruction reads.
    pub(crate) block_stack_insts: Vec<Inst>,
    /// Worklist of the needed-instruction marking.
    pub(crate) work: Vec<Inst>,
    /// Stores a call fact says the call's arguments carry (left out of the text).
    pub(crate) removable: BitSet<Inst>,
    /// Per register: how many low bits of its entry value the text reads (`u32::MAX`: all, in
    /// a way no narrower variable can serve), and the width its input variable is declared with
    /// when a parameter fact makes it narrower (0: not narrowed).
    pub(crate) input_bits: Vec<u32>,
    pub(crate) narrow_bits: Vec<u32>,
    /// How many low bits of each value the text reads (`u32::MAX`: more than a narrow width,
    /// or all), and the (argument, parameter) pairs of the edges whose parameter's reads decide.
    pub(crate) need: IdxVec<Inst, u32>,
    pub(crate) need_pairs: Vec<(Inst, Inst)>,
    /// (base or part, insertion, width of the part | `PART` for the part) of the insertions
    /// into the low bits of a variable-like value.
    pub(crate) need_inserts: Vec<(Inst, Inst, u32)>,
    /// (inlined insertion, the parameter it is copied into), sorted.
    pub(crate) insert_params: Vec<(Inst, Inst)>,
    /// The width a variable-like value is declared with when every read of it reads only its
    /// low bits (0: its own width); per variable, the widest read of its values.
    pub(crate) narrow: IdxVec<Inst, u32>,
    pub(crate) var_need: Vec<u32>,
    // -- liveness and coalescing (indexed by candidate) --
    pub(crate) cand_value: Vec<Inst>,
    pub(crate) cand_key: Vec<u64>,
    pub(crate) eff_uses: Vec<(u32, u32, u32)>,
    pub(crate) use_start: Vec<u32>,
    pub(crate) sorted_uses: Vec<(u32, u32)>,
    pub(crate) live_start: Vec<u32>,
    pub(crate) live: Vec<LiveEntry>,
    pub(crate) block_stamp: Vec<u32>,
    pub(crate) block_slot: Vec<u32>,
    pub(crate) block_stack: Vec<Block>,
    pub(crate) dom_pre: IdxVec<Block, u32>,
    pub(crate) dom_last: IdxVec<Block, u32>,
    pub(crate) dom_order: Vec<Block>,
    pub(crate) cand_dom: Vec<(u32, u32)>,
    pub(crate) uf_parent: Vec<u32>,
    pub(crate) class_next: Vec<u32>,
    pub(crate) class_head: Vec<u32>,
    pub(crate) class_size: Vec<u32>,
    pub(crate) class_var: Vec<VarId>,
    pub(crate) walk_stack: Vec<(u32, bool)>,
    pub(crate) merged: Vec<u32>,
    pub(crate) rotate_copies: Vec<(VarId, ExprId)>,
    pub(crate) rotate_skipped: Vec<VarId>,
    // -- building --
    pub(crate) break_count: IdxVec<NodeId, u32>,
    pub(crate) extra_label: BitSet<Block>,
    pub(crate) node_stack: Vec<NodeId>,
    pub(crate) arg_stack: Vec<Arg>,
    pub(crate) shown_stack: Vec<u32>,
    pub(crate) expr_stack: Vec<ExprId>,
    pub(crate) seq_stack: Vec<(VarId, ExprId)>,
    pub(crate) moves: Vec<Move>,
    pub(crate) move_reads: Vec<VarId>,
    pub(crate) read_count: Vec<u32>,
    pub(crate) case_stack: Vec<Case>,
    pub(crate) case_groups: Vec<(u64, u32, u32)>,
    pub(crate) value_stack: Vec<u64>,
    pub(crate) frame_uses: Vec<FrameUse>,
    /// The incoming stack parameters, by offset: each is one C variable (`uint8_t a8`), never
    /// part of another object (`ParamSlot`).
    pub(crate) param_slots: Vec<ParamSlot>,
    /// The frame accesses that touch stack parameter words: start, end, whether a store.
    pub(crate) param_accesses: Vec<(i64, i64, bool)>,
    pub(crate) var_votes: Vec<u8>,
    /// Per variable: how many more conversions `void *` would print than an integer type.
    pub(crate) pointer_votes: Vec<i32>,
    /// Per variable: (uses, uses as a call target).
    pub(crate) code_uses: Vec<(u32, u32)>,
    pub(crate) code_reads: Vec<crate::ExprId>,
    pub(crate) dead: Vec<crate::ast::StmtId>,
    /// The copies of a `do-while`'s way back (`hoisted_test`).
    pub(crate) hoisted: Vec<(VarId, ExprId)>,
    /// Assignments merged into the exit after them (`fuse_returns`).
    pub(crate) fused: Vec<crate::ast::StmtId>,
    /// Variables a narrowed argument or result reads as signed (through a sign extension the
    /// text leaves out).
    pub(crate) signed_reads: Vec<VarId>,
    /// Per site instruction in a block, where its operands start in `operands` (`u32::MAX`:
    /// not there); per operand, whether the text shows it ([`entry_shown`]) and its
    /// [`low_arg`]: asked about every operand by classification, coalescing and building.
    pub(crate) operand_start: IdxVec<Inst, u32>,
    pub(crate) operands: Vec<(bool, Option<LowArg>)>,
}

/// One pending assignment of a parallel copy.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Move {
    pub dst: VarId,
    pub src: ExprId,
    /// The variables `src` reads: a range of `move_reads`.
    pub reads: (u32, u32),
    pub done: bool,
}

/// A use of a frame address: an access of `size` bytes, or (size 0) the address as a value.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct FrameUse {
    pub offset: i64,
    pub size: u32,
}

/// An incoming stack parameter as the text declares it: a scalar of `size` bytes at `offset`
/// (`size` covers the parameter fact's width and every access of the function inside the
/// parameter's stack word), named by parameter fact `param`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ParamSlot {
    pub offset: i64,
    pub size: u32,
    pub param: u32,
}

pub(crate) struct Lower<'a, 's> {
    pub func: &'a Function,
    pub cfg: &'a Cfg,
    pub dom: &'a DomTree,
    pub regions: &'a Regions,
    pub abi: &'a AbiDesc,
    pub facts: Facts<'a>,
    pub names: &'a dyn crate::Names,
    pub opts: EmitOptions,
    pub t: &'s mut LowerScratch,
    pub ast: &'s mut Ast,
    pub stats: &'s mut EmitStats,
}

/// Lowers the function of `input` into `ast`.
pub(crate) fn lower(input: &EmitInput<'_>, t: &mut LowerScratch, ast: &mut Ast, stats: &mut EmitStats) {
    ast.clear();
    // The raw presentation ignores every fact about calls, parameters and results.
    let facts = presented_facts(input);
    let mut lower = Lower {
        func: input.func,
        cfg: input.cfg,
        dom: input.dom,
        regions: input.regions,
        abi: input.abi,
        facts,
        names: input.names,
        opts: input.options,
        t,
        ast,
        stats,
    };
    let t = fd_core::phase!("emit.classify");
    lower.param_slots();
    lower.site_operands();
    lower.classify();
    drop(t);
    let t = fd_core::phase!("emit.coalesce");
    lower.coalesce();
    lower.assign_vars();
    drop(t);
    let t = fd_core::phase!("emit.build");
    lower.build();
    drop(t);
    let _t = fd_core::phase!("emit.finish");
    lower.prune_dead_assigns();
    lower.finish_vars();
}

/// The instructions of `input`'s function that compute something the text prints when it is
/// presented with `facts` (classification only): needed pure operations and loads that are not
/// rebuilt at their uses (constants, frame addresses) and are no copies (block parameters,
/// extensions, truncations, insertions, extractions, concatenations). Sorted.
pub(crate) fn printed_computation(
    input: &EmitInput<'_>,
    facts: Facts<'_>,
    t: &mut LowerScratch,
    ast: &mut Ast,
    out: &mut Vec<Inst>,
) {
    ast.clear();
    let mut stats = EmitStats::default();
    let mut lower = Lower {
        func: input.func,
        cfg: input.cfg,
        dom: input.dom,
        regions: input.regions,
        abi: input.abi,
        facts,
        names: input.names,
        opts: input.options,
        t,
        ast,
        stats: &mut stats,
    };
    lower.param_slots();
    lower.site_operands();
    lower.classify();
    out.clear();
    let func = input.func;
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            let op = func.op(inst);
            let computation = (op.is_pure() || op == Op::Load)
                && !matches!(
                    op,
                    Op::Const
                        | Op::ConstWide
                        | Op::EntryReg
                        | Op::Param
                        | Op::Undef
                        | Op::CallDef
                        | Op::EffectDef
                        | Op::Result
                        | Op::ZExt
                        | Op::SExt
                        | Op::Trunc
                        | Op::Extract
                        | Op::Insert
                        | Op::Concat
                );
            if computation && lower.t.flags[inst] & NEEDED != 0 && lower.t.class[inst] != Class::Leaf {
                out.push(inst);
            }
        }
    }
    out.sort_unstable();
}

impl Lower<'_, '_> {
    /// The value a rebuilt-at-use value stands for: the operand of a `Cast`, the first
    /// `EntryReg` of an `Alias`.
    #[inline]
    pub(crate) fn through(&self, mut value: Inst) -> Inst {
        loop {
            match self.t.class[value] {
                Class::Cast => value = self.func.args(value)[0],
                Class::Alias => {
                    let reg = self.func.inst(value).reg();
                    match self.t.first_entry.get(reg.index()).and_then(|first| first.expand()) {
                        Some(first) if first != value => value = first,
                        _ => return value,
                    }
                }
                _ => return value,
            }
        }
    }

    /// The register whose value a call statement assigns with `=` (`v = f(..)`), and the only
    /// one a call may be inlined for: the first result register of the call's fact, else the
    /// ABI's first integer result register. Other registers the call writes print as
    /// explicit outputs.
    pub(crate) fn primary_reg(&self, call: Inst) -> Option<fd_ir::RegId> {
        match self.facts.call(call) {
            Some(fact) => fact.results.first().copied(),
            None => self.abi.int_results.first().copied(),
        }
    }

    /// Fills `param_slots`: one scalar per stack parameter fact, as wide as the fact's type and
    /// every load or store of the function inside the parameter's stack word (a byte read of an
    /// `int` slot, the half of a 16-byte copy that falls in it), rounded up to a C integer
    /// width. The text declares the parameter with that width and reads parts of it as parts of
    /// its value, so a parameter is never an array (whose name C would read as its address).
    fn param_slots(&mut self) {
        let func = self.func;
        let t = &mut *self.t;
        t.param_slots.clear();
        let Some(params) = self.facts.params else { return };
        let word = if self.abi.return_address_bytes == 4 {
            4
        } else {
            i64::from(func.isa().ptr_bits / 8).max(1)
        };
        for (index, param) in params.iter().enumerate() {
            let crate::ParamLoc::Stack(offset) = param.loc else { continue };
            let declared = match param.ty {
                Some(crate::TypeHint::Int { bits, .. } | crate::TypeHint::Bits(bits)) => {
                    u32::from(bits).div_ceil(8)
                }
                Some(crate::TypeHint::Bool) => 1,
                _ => word as u32,
            };
            t.param_slots.push(ParamSlot {
                offset,
                size: declared.clamp(1, word as u32),
                param: index as u32,
            });
        }
        if t.param_slots.is_empty() {
            return;
        }
        t.param_slots.sort_unstable_by_key(|slot| slot.offset);
        // Two facts at one offset, or overlapping slots: only the first names the location.
        t.param_slots.dedup_by(|b, a| b.offset < a.offset + i64::from(a.size));
        t.param_accesses.clear();
        for block in func.blocks() {
            for inst in func.block_insts(block) {
                let (addr, ty, store) = match func.op(inst) {
                    Op::Load => (func.args(inst)[0], func.ty(inst), false),
                    Op::Store => (func.args(inst)[0], func.ty(func.args(inst)[1]), true),
                    _ => continue,
                };
                let (Some(start), Some(bytes)) = (frame_offset(func, self.abi, addr, 3), ty.bytes()) else {
                    continue;
                };
                let end = start.saturating_add(i64::from(bytes));
                let mut touches = false;
                for slot in t.param_slots.iter_mut() {
                    if start < slot.offset + word && end > slot.offset {
                        let extent = (end.min(slot.offset + word) - slot.offset) as u32;
                        slot.size = slot.size.max(extent);
                        touches = true;
                    }
                }
                if touches {
                    t.param_accesses.push((start, end, store));
                }
            }
        }
        for slot in t.param_slots.iter_mut() {
            slot.size = slot.size.next_power_of_two().min(word as u32);
        }
        // An access the parameters cannot express (a store that spans two of them, a load that
        // reaches past them) leaves the parameters it touches as plain frame locations in the
        // caller's frame (`stack_arg_<n>`): the signature still declares them, the text reads and
        // writes the memory there. Repeated until nothing changes: a parameter left as a frame
        // location can leave an access that was covered before reaching past the others
        // (dav1d's 16-byte load at +0x2b, covered by three parameters until a store across the
        // last two made them frame locations).
        let slots = &mut t.param_slots;
        loop {
            let count = slots.len();
            for &(start, end, store) in &t.param_accesses {
                let touched = |slot: &ParamSlot| start < slot.offset + word && end > slot.offset;
                if !slots.iter().any(touched) {
                    continue;
                }
                // Covered, without a gap, by the slots it touches; a store by one.
                let mut at = start;
                let mut covering = 0;
                for slot in slots.iter().filter(|slot| touched(slot)) {
                    if slot.offset > at || at >= slot.offset + i64::from(slot.size) {
                        break;
                    }
                    at = slot.offset + i64::from(slot.size);
                    covering += 1;
                }
                if at < end || (store && covering > 1) {
                    slots.retain(|slot| !touched(slot));
                }
            }
            if slots.len() == count {
                break;
            }
        }
    }

    /// The parameter slot that holds the byte at `offset`.
    pub(crate) fn param_slot_at(&self, offset: i64) -> Option<ParamSlot> {
        let slots = &self.t.param_slots;
        let index = slots.partition_point(|slot| slot.offset <= offset).checked_sub(1)?;
        let slot = slots[index];
        (offset < slot.offset + i64::from(slot.size)).then_some(slot)
    }

    /// Fills `operand_start` and `operands` for the site instructions in blocks.
    fn site_operands(&mut self) {
        let func = self.func;
        let t = &mut *self.t;
        t.operand_start.reset(func.num_insts(), u32::MAX);
        t.operands.clear();
        for block in func.blocks() {
            for inst in func.block_insts(block).filter(|&inst| func.op(inst).has_site()) {
                t.operand_start[inst] = t.operands.len() as u32;
                for index in 0..func.args(inst).len() {
                    let shown = entry_shown(func, self.abi, &self.facts, self.opts.raw, inst, index);
                    let low = low_arg(func, &self.facts, inst, index);
                    t.operands.push((shown, low));
                }
            }
        }
    }

    /// `entry_shown` and `low_arg` of operand `index` of a site instruction, from the table.
    #[inline]
    fn site_operand(&self, inst: Inst, index: usize) -> Option<(bool, Option<LowArg>)> {
        let start = *self.t.operand_start.get(inst)?;
        if start == u32::MAX || index >= self.func.args(inst).len() {
            return None;
        }
        self.t.operands.get(start as usize + index).copied()
    }

    /// Whether operand `index` of `inst` is printed ([`entry_shown`]).
    #[inline]
    pub(crate) fn shown(&self, inst: Inst, index: usize) -> bool {
        match self.site_operand(inst, index) {
            Some((shown, _)) => shown,
            None => entry_shown(self.func, self.abi, &self.facts, self.opts.raw, inst, index),
        }
    }

    /// [`low_arg`] of operand `index` of `inst`.
    #[inline]
    pub(crate) fn low_arg(&self, inst: Inst, index: usize) -> Option<LowArg> {
        match self.site_operand(inst, index) {
            Some((_, low)) => low,
            None => low_arg(self.func, &self.facts, inst, index),
        }
    }

    /// The value the text reads for operand `index` of `inst`: `None` when the text leaves the
    /// entry out ([`entry_shown`]) or passes a constant for it ([`low_arg`]), the low part's
    /// value when it passes one.
    #[inline]
    pub(crate) fn operand_read(&self, inst: Inst, index: usize) -> Option<Inst> {
        let arg = *self.func.args(inst).get(index)?;
        if !self.func.op(inst).has_site() {
            return Some(arg);
        }
        if !self.shown(inst, index) {
            return None;
        }
        match self.low_arg(inst, index) {
            Some(low) => low.value,
            None => Some(arg),
        }
    }

    /// `value` as an offset from the stack pointer at entry, when it is `EntryReg(sp)` plus or
    /// minus constants.
    pub(crate) fn frame_offset(&self, value: Inst) -> Option<i64> {
        frame_offset(self.func, self.abi, value, 3)
    }
}

/// `value` as an offset from the stack pointer at entry ([`Lower::frame_offset`]).
pub(crate) fn frame_offset_of(func: &Function, abi: &AbiDesc, value: Inst) -> Option<i64> {
    frame_offset(func, abi, value, 3)
}

fn frame_offset(func: &Function, abi: &AbiDesc, value: Inst, fuel: u32) -> Option<i64> {
    let data = func.inst(value);
    match data.op {
        Op::EntryReg => (data.reg() == abi.sp).then_some(0),
        Op::Add | Op::Sub if fuel > 0 && data.lane().is_scalar() => {
            let args = func.args(value);
            let (a, b) = (args[0], args[1]);
            if let Some(k) = func.const_u64(b) {
                let base = frame_offset(func, abi, a, fuel - 1)?;
                let k = k as i64;
                Some(if data.op == Op::Add { base.wrapping_add(k) } else { base.wrapping_sub(k) })
            } else if data.op == Op::Add {
                let k = func.const_u64(a)?;
                Some(frame_offset(func, abi, b, fuel - 1)?.wrapping_add(k as i64))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Whether operand `index` of the site instruction `inst` is printed (a call or exit
/// argument, an input of an unknown effect). The text leaves out the snapshot entries that a
/// fact says are no argument or result, and, in the readable presentation, those that provably
/// carry nothing: what a call left in the register (`undef.clobber` of itself, premise P1), the
/// stack pointer where the call model puts it, and at exits a register that still holds its value
/// at entry where the caller expects it kept. An entry the text leaves out is no use of its value
/// (`docs/internals/EMIT.md`, "Hidden snapshot entries"). Operands that are no snapshot entry (a call's
/// target) are always printed. `facts` are those of the presentation (none when raw).
pub(crate) fn entry_shown(
    func: &Function,
    abi: &AbiDesc,
    facts: &Facts<'_>,
    raw: bool,
    inst: Inst,
    index: usize,
) -> bool {
    let op = func.op(inst);
    let fixed = match op {
        Op::Call | Op::TailCall | Op::IndirectJump => 1,
        Op::Return | Op::Unknown => 0,
        _ => return true,
    };
    if raw || index < fixed {
        return true;
    }
    let Some(&value) = func.args(inst).get(index) else { return true };
    let site = func.inst(inst).site();
    let Some(&reg) = func.site_reads(site).get(index - fixed) else { return true };
    // What a fact says.
    match op {
        Op::Call | Op::TailCall => {
            if let Some(fact) = facts.call(inst) {
                return fact.args.contains(&value);
            }
        }
        Op::Return => {
            if let Some(result) = facts.result {
                return result.regs.contains(&reg);
            }
        }
        _ => {}
    }
    let data = func.inst(value);
    if data.op == Op::Undef && data.undef_reason() == UndefReason::Clobber && data.reg() == reg {
        return false;
    }
    if op == Op::Unknown {
        return true;
    }
    if reg == abi.sp {
        return match (frame_offset(func, abi, value, 3), op) {
            (Some(offset), Op::Return) => offset != i64::from(abi.return_address_bytes),
            (Some(offset), Op::TailCall) => offset != 0,
            (Some(_), _) => false,
            (None, _) => true,
        };
    }
    let unchanged = data.op == Op::EntryReg && data.reg() == reg;
    let preserved = match op {
        // A result register keeps its place even when it returns its entry value.
        Op::Return => abi.int_results.first() != Some(&reg) && abi.vec_results.first() != Some(&reg),
        Op::TailCall | Op::IndirectJump => abi.callee_saved.contains(reg),
        _ => false,
    };
    !(unchanged && preserved)
}

/// What a call passes in an argument register of which the callee reads only the low `bits`
/// bits (`CallFact::narrow`), when that is simpler than the value in the register: the text
/// passes `value` zero-extended (truncated to `bits` first when it is wider), or the constant.
/// So `mov dl, 1` after a call that left something in `rdx` passes `1`, not
/// `(__clobbered_rdx & 0xffffffffffffff00) | 1`. The argument's value then differs from the
/// register's in the bits the callee does not read, which `narrow` states for the AST check.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct LowArg {
    /// `None`: the low bits are the constant `konst`.
    pub value: Option<Inst>,
    pub konst: u64,
    pub bits: u32,
}

/// How a narrow result is declared.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum NarrowKind {
    Unsigned,
    Signed,
    Float,
}

/// The result register and width of a function whose result fact is narrower than its register
/// (`uint8_t f(..)`, `double f(..)` for `xmm0`), and how it is declared.
pub(crate) fn narrow_result(func: &Function, facts: &Facts<'_>) -> Option<(fd_ir::RegId, u32, NarrowKind)> {
    let result = facts.result?;
    let &[reg] = result.regs else { return None };
    let (bits, kind) = match result.ty? {
        crate::TypeHint::Int { bits, signed } => {
            (u32::from(bits), if signed { NarrowKind::Signed } else { NarrowKind::Unsigned })
        }
        crate::TypeHint::Bits(bits) => (u32::from(bits), NarrowKind::Unsigned),
        crate::TypeHint::Float if matches!(result.bits, 32 | 64) => {
            (u32::from(result.bits), NarrowKind::Float)
        }
        _ => return None,
    };
    let reg_bits = func.isa().reg_ty(reg)?.bits();
    let ok = match kind {
        NarrowKind::Float => reg_bits == 128,
        _ => matches!(bits, 8 | 16 | 32) && reg_bits <= 64,
    };
    (ok && bits < reg_bits).then_some((reg, bits, kind))
}

/// The [`LowArg`] of operand `index` of the call or tail call `inst`, if the callee reads only the
/// low bits of its register and those are simpler than the operand; of a `Return`, the low part
/// of the result when the function's result is narrower than its register (always: the text
/// returns that type, which C converts to).
pub(crate) fn low_arg(func: &Function, facts: &Facts<'_>, inst: Inst, index: usize) -> Option<LowArg> {
    if func.op(inst) == Op::Return {
        let (reg, bits, _) = narrow_result(func, facts)?;
        if func.site_reads(func.inst(inst).site()).get(index) != Some(&reg) {
            return None;
        }
        let value = *func.args(inst).get(index)?;
        if func.ty(value).bits() <= bits || !func.inst(value).lane().is_scalar() {
            return None;
        }
        return Some(low_part(func, value, bits, |_| true, |_| true));
    }
    if !matches!(func.op(inst), Op::Call | Op::TailCall) || index == 0 {
        return None;
    }
    let fact = facts.call(inst)?;
    if fact.narrow.is_empty() && fact.narrow_likely.is_empty() {
        return None;
    }
    let reg = *func.site_reads(func.inst(inst).site()).get(index - 1)?;
    let bits = u32::from(fact.narrow.iter().chain(fact.narrow_likely).find(|&&(r, _)| r == reg)?.1);
    let value = *func.args(inst).get(index)?;
    if !matches!(bits, 8 | 16 | 32 | 64)
        || func.ty(value).bits() <= bits
        || !func.inst(value).lane().is_scalar()
    {
        return None;
    }
    let low = low_part(func, value, bits, |_| true, |_| true);
    // Unchanged: kept as it is, except a parameter declared at most that wide (passed on).
    let narrow_param = || {
        let data = func.inst(value);
        data.op == Op::EntryReg
            && facts.params.is_some_and(|params| {
                params.iter().any(|p| {
                    p.loc == crate::ParamLoc::Reg(data.reg())
                        && matches!(p.ty, Some(crate::TypeHint::Int { bits: b, .. } | crate::TypeHint::Bits(b)) if u32::from(b) <= bits)
                })
            })
    };
    (low.value != Some(value) || narrow_param()).then_some(low)
}

fn low_mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

/// The low `bits` bits of `value` (scalar, wider than `bits`): through constants, masks that keep
/// or clear them, `or`/`xor` with a side whose low bits are zero, insertions at bit 0, and
/// extensions and truncations that keep them. The result's `value`, zero-extended or truncated
/// to `bits`, has the same low `bits` bits as `value`. The walk enters a value's operands only
/// when `enter` allows it (its expression is evaluated where the result is), and leaves out an
/// operand only when `drop` allows it (nothing in it must be evaluated).
pub(crate) fn low_part(
    func: &Function,
    mut value: Inst,
    bits: u32,
    enter: impl Fn(Inst) -> bool,
    drop: impl Fn(Inst) -> bool,
) -> LowArg {
    let m = low_mask(bits);
    // The low 64 bits of a constant (of any width: `bits` is at most 64).
    let konst = |v: Inst| func.const_value(v).and_then(|c| c.limbs().first().copied());
    // The low `bits` bits of `v` are provably zero.
    let low_zero = |v: Inst| {
        let data = func.inst(v);
        match data.op {
            _ if konst(v).is_some_and(|c| c & m == 0) => true,
            Op::And if data.lane().is_scalar() => {
                func.args(v).iter().any(|&a| konst(a).is_some_and(|c| c & m == 0))
            }
            Op::Shl if data.lane().is_scalar() => {
                konst(func.args(v)[1]).is_some_and(|k| u64::from(bits) <= k)
            }
            _ => false,
        }
    };
    let width = |v: Inst| func.ty(v).bits();
    'walk: for _ in 0..8 {
        if let Some(c) = konst(value) {
            return LowArg { value: None, konst: c & m, bits };
        }
        let data = *func.inst(value);
        if !data.lane().is_scalar() || !enter(value) {
            break;
        }
        let args = func.args(value);
        // Continue with operand `keep`, leaving out the others.
        let take = |keep: usize| (0..args.len()).all(|i| i == keep || drop(args[i])).then(|| args[keep]);
        let next = match data.op {
            Op::And => {
                let mut next = None;
                for (i, &side) in args.iter().enumerate().take(2) {
                    if let Some(c) = konst(side) {
                        if c & m == m {
                            next = take(1 - i);
                        } else if c & m == 0 && drop(args[1 - i]) {
                            return LowArg { value: None, konst: 0, bits };
                        }
                        break;
                    }
                }
                next
            }
            Op::Or | Op::Xor => (0..2).find(|&i| low_zero(args[i])).and_then(|i| take(1 - i)),
            Op::Insert if data.aux() == 0 && width(args[1]) >= bits => take(1),
            Op::Insert if data.aux() >= bits => take(0),
            // Zero-extended from fewer bits: the whole argument is that extension.
            Op::ZExt if width(args[0]) < bits => return LowArg { value: Some(args[0]), konst: 0, bits },
            Op::ZExt | Op::SExt | Op::Trunc if width(args[0]) >= bits && width(args[0]) <= 64 => {
                Some(args[0])
            }
            Op::Concat if width(args[1]) >= bits => take(1),
            _ => None,
        };
        match next {
            Some(next) => value = next,
            None => break 'walk,
        }
    }
    LowArg { value: Some(value), konst: 0, bits }
}

/// The facts the presentation uses: none about calls, parameters and results when raw.
pub(crate) fn presented_facts<'a>(input: &EmitInput<'a>) -> Facts<'a> {
    if input.options.raw {
        Facts { notes: input.facts.notes, size: input.facts.size, ..Facts::default() }
    } else {
        *input.facts
    }
}

/// Writes into `out` the function of `input` with every snapshot entry the text leaves out
/// ([`entry_shown`]) removed from its site, and without the prepared stack-argument stores the
/// call facts state as arguments: the program the text states. Returns whether anything was
/// removed (otherwise `out` is not touched).
pub(crate) fn narrow(input: &EmitInput<'_>, out: &mut Function) -> bool {
    let func = input.func;
    let facts = presented_facts(input);
    let raw = input.options.raw;
    let hidden = |inst: Inst| {
        (0..func.args(inst).len()).any(|index| !entry_shown(func, input.abi, &facts, raw, inst, index))
    };
    let sites =
        || func.blocks().flat_map(|block| func.block_insts(block)).filter(|&inst| func.op(inst).has_site());
    let low = |inst: Inst| {
        (0..func.args(inst).len()).any(|index| {
            entry_shown(func, input.abi, &facts, raw, inst, index)
                && low_arg(func, &facts, inst, index).is_some()
        })
    };
    let removable = || facts.calls.iter().flat_map(|call| call.removable_stores).copied();
    let is_store = |inst: Inst| inst.index() < func.num_insts() && func.op(inst) == Op::Store;
    if !sites().any(|inst| hidden(inst) || low(inst)) && !removable().any(is_store) {
        return false;
    }
    out.clone_from(func);
    // The prepared stack-argument stores the text states as arguments.
    for store in removable().filter(|&store| is_store(store)) {
        if out.inst_block(store).is_some() {
            out.remove(store);
        }
    }
    let (mut head, mut kept, mut regs) = (Vec::new(), Vec::new(), Vec::new());
    for inst in sites().filter(|&inst| hidden(inst) || low(inst)) {
        let data = *func.inst(inst);
        let site = data.site();
        let fixed = func.args(inst).len() - func.site_reads(site).len();
        head.clear();
        kept.clear();
        regs.clear();
        head.extend_from_slice(&func.args(inst)[..fixed]);
        for (offset, &reg) in func.site_reads(site).iter().enumerate() {
            let index = fixed + offset;
            if !entry_shown(func, input.abi, &facts, raw, inst, index) {
                continue;
            }
            let mut value = func.args(inst)[index];
            // The text passes the low bits the callee reads, zero-extended.
            if let Some(low) = low_arg(func, &facts, inst, index) {
                let (ty, va) = (func.ty(value), func.inst_va(inst));
                let part = out.create_inst(
                    fd_ir::InstData::unary(
                        Op::Trunc,
                        fd_ir::Sub::NONE,
                        fd_ir::Ty::bits_of(low.bits),
                        value,
                        0,
                    ),
                    va,
                );
                out.insert_before(part, inst);
                value = out.create_inst(fd_ir::InstData::unary(Op::ZExt, fd_ir::Sub::NONE, ty, part, 0), va);
                out.insert_before(value, inst);
            }
            kept.push(value);
            regs.push(reg);
        }
        let narrowed = out.variadic(data.op, data.sub, data.ty, &head, &kept, data.aux());
        out.replace(inst, narrowed);
        out.set_site_reads(site, &regs);
    }
    true
}
