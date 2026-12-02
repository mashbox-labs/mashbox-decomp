//! AArch64 (A64) lifter into register-form `fd-ir`.
//!
//! Mirrors `fd-x86`'s lifter interface (`lift`, `lift_with`, `LiftScratch`, `LiftOptions`,
//! `LiftStats`, `CallResolver`, `CallSpec`, `CodeSource`, `CodeSlice`).

use core::fmt;

use fd_core::{BlockEnd, CallSite, DiagCode, Diagnostic, FgBlock, FuncGraph, Va};
use fd_ir::{
    AbiDesc, Block, Builder, FToIMode, FloatCC, Function, Inst as IrInst, IntCC, Lane, MemEffect, MinMaxKind,
    Op as IrOp, RegId, RegSet, RoundMode, SiteData, TrapKind, Ty, UndefReason, UnknownReason,
};

use crate::decode::{
    self, AddrMode, AtomicOp, BitfieldOp, Cond, CondSelOp, Dp1Op, Dp2Op, ExtendKind, FpBinOp, FpMulAddOp,
    FpRoundMode, FpUnOp, FpWidth, Inst, LogOp, MemSize, Mnemonic, MoveWideOp, MulOp, Op, ShiftKind, VecBinOp,
    Width,
};
use crate::flags::{self, BlockFlags};
use crate::regs::{
    self, ALL_GPRS, CF, FPCR, INTRIN_BARRIER, INTRIN_CLS32, INTRIN_CLS64, INTRIN_MRS, INTRIN_MSR,
    INTRIN_RBIT32, INTRIN_RBIT64, INTRIN_SVC, ISA, NF, SP, STATUS_FLAG_SET, TPIDR_EL0, VF, ZF,
};

/// Where the lifter reads code bytes from.
pub trait CodeSource<'c> {
    fn code(&self, va: Va, len: usize) -> Option<&'c [u8]>;
}

impl<'c, F: Fn(Va, usize) -> Option<&'c [u8]>> CodeSource<'c> for F {
    fn code(&self, va: Va, len: usize) -> Option<&'c [u8]> {
        self(va, len)
    }
}

/// A contiguous piece of code at a known address.
#[derive(Clone, Copy, Debug)]
pub struct CodeSlice<'a> {
    pub base: Va,
    pub bytes: &'a [u8],
}

impl<'c> CodeSource<'c> for CodeSlice<'c> {
    fn code(&self, va: Va, len: usize) -> Option<&'c [u8]> {
        let start = usize::try_from(va.checked_offset_from(self.base)?).ok()?;
        self.bytes.get(start..start.checked_add(len)?)
    }
}

/// What is known about one call or tail call, replacing the ABI's defaults.
#[derive(Clone, Copy, Debug)]
pub struct CallSpec<'a> {
    pub reads: &'a [RegId],
    pub writes: RegSet,
    pub clobbers: RegSet,
    pub noreturn: bool,
}

/// Supplies better facts than the ABI for call sites of a function.
pub trait CallResolver {
    fn resolve(&self, site: Va, target: Option<Va>, tail: bool) -> Option<CallSpec<'_>>;
}

/// Lifting options.
#[derive(Clone, Copy, Default)]
pub struct LiftOptions<'r> {
    pub all_flags: bool,
    pub resolver: Option<&'r dyn CallResolver>,
}

impl fmt::Debug for LiftOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiftOptions")
            .field("all_flags", &self.all_flags)
            .field("resolver", &self.resolver.is_some())
            .finish()
    }
}

/// What one call of [`lift`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct LiftStats {
    pub machine_insts: u32,
    pub exact: u32,
    pub intrinsic: u32,
    pub unknown: u32,
    pub ir_insts: u32,
    pub ir_blocks: u32,
}

/// Reusable buffers of the lifter.
pub struct LiftScratch {
    pub diagnostics: Vec<Diagnostic>,
    unlifted: Vec<(Mnemonic, u32)>,
    insts: Vec<Inst>,
    infos: Vec<flags::FlagInfo>,
    live: Vec<u8>,
    blocks: Vec<BlockFlags>,
    stops: Vec<Option<(Va, DiagCode)>>,
    call_reads: Vec<RegId>,
    return_reads: Vec<RegId>,
    tail_reads: Vec<RegId>,
    call_writes: RegSet,
    call_clobbers: RegSet,
    site_reads: Vec<RegId>,
    cases: Vec<(u64, Block)>,
}

impl Default for LiftScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl LiftScratch {
    pub fn new() -> Self {
        LiftScratch {
            diagnostics: Vec::new(),
            unlifted: Vec::new(),
            insts: Vec::new(),
            infos: Vec::new(),
            live: Vec::new(),
            blocks: Vec::new(),
            stops: Vec::new(),
            call_reads: Vec::new(),
            return_reads: Vec::new(),
            tail_reads: Vec::new(),
            call_writes: RegSet::EMPTY,
            call_clobbers: RegSet::EMPTY,
            site_reads: Vec::new(),
            cases: Vec::new(),
        }
    }

    pub fn unlifted(&self) -> &[(Mnemonic, u32)] {
        &self.unlifted
    }

    pub fn clear_unlifted(&mut self) {
        self.unlifted.clear();
    }

    fn count_unlifted(&mut self, mnemonic: Mnemonic) {
        match self.unlifted.binary_search_by_key(&mnemonic, |&(m, _)| m) {
            Ok(at) => self.unlifted[at].1 += 1,
            Err(at) => self.unlifted.insert(at, (mnemonic, 1)),
        }
    }
}

/// All GPRs `x0`..`x30` plus `sp` last, for unresolved indirect jumps.
const INDIRECT_JUMP_READS: [RegId; 32] = ALL_GPRS;

/// Lifts `graph` to register-form IR in `out`.
pub fn lift<'c>(
    graph: &FuncGraph,
    code: &impl CodeSource<'c>,
    abi: &AbiDesc,
    out: &mut Function,
    scratch: &mut LiftScratch,
) -> LiftStats {
    lift_with(graph, code, abi, &LiftOptions::default(), out, scratch)
}

/// [`lift`] with explicit options.
pub fn lift_with<'c>(
    graph: &FuncGraph,
    code: &impl CodeSource<'c>,
    abi: &AbiDesc,
    options: &LiftOptions,
    out: &mut Function,
    scratch: &mut LiftScratch,
) -> LiftStats {
    out.reset(&ISA);
    out.va = graph.entry();
    scratch.diagnostics.clear();
    decode_all(graph, code, scratch);
    if options.all_flags {
        scratch.live.clear();
        scratch.live.resize(scratch.insts.len(), flags::ALL);
    } else {
        flags::liveness(graph, &scratch.infos, &mut scratch.blocks, &mut scratch.live);
    }
    abi.call_reads(&mut scratch.call_reads);
    abi.return_reads(&mut scratch.return_reads);
    abi.tail_call_reads(&mut scratch.tail_reads);
    (scratch.call_writes, scratch.call_clobbers) = crate::abi::call_sets(abi);

    let mut stats = LiftStats::default();
    {
        let mut lifter = Lifter {
            b: Builder::new(out),
            abi,
            scratch,
            resolver: options.resolver,
            ins: Inst { raw: 0, pc: 0, op: Op::Invalid },
            live_flags: 0,
            flag_src: FlagSrc::None,
            selector: None,
            class: Class::Exact,
        };
        for _ in graph.blocks().ids() {
            lifter.b.new_block();
        }
        for id in graph.blocks().ids() {
            lift_block(&mut lifter, graph, id, &mut stats);
        }
    }
    if let Some(entry) = graph.entry_block() {
        out.set_entry(ir_block(entry));
    }
    stats.ir_insts = out.num_live_insts() as u32;
    stats.ir_blocks = out.num_live_blocks() as u32;
    stats
}

#[inline]
fn ir_block(block: FgBlock) -> Block {
    Block::from_u32(block.as_u32())
}

fn decode_all<'c>(graph: &FuncGraph, code: &impl CodeSource<'c>, scratch: &mut LiftScratch) {
    scratch.insts.clear();
    scratch.infos.clear();
    scratch.blocks.clear();
    scratch.stops.clear();
    for block in graph.blocks().as_slice() {
        let first = scratch.insts.len() as u32;
        let len = usize::try_from(block.end.0.saturating_sub(block.start.0)).unwrap_or(usize::MAX);
        let mut stop = None;
        match code.code(block.start, len) {
            None => stop = Some((block.start, DiagCode::Truncated)),
            Some(bytes) => {
                let mut off = 0usize;
                while off < bytes.len() {
                    let pc = block.start.0.wrapping_add(off as u64);
                    let Some(word_bytes) = bytes.get(off..off + 4) else {
                        stop = Some((Va(pc), DiagCode::InvalidInstruction));
                        break;
                    };
                    let raw =
                        u32::from_le_bytes([word_bytes[0], word_bytes[1], word_bytes[2], word_bytes[3]]);
                    let ins = decode::decode(raw, pc);
                    if ins.op == Op::Invalid {
                        stop = Some((Va(pc), DiagCode::InvalidInstruction));
                        break;
                    }
                    scratch.infos.push(flags::FlagInfo::of(&ins));
                    scratch.insts.push(ins);
                    off += 4;
                }
            }
        }
        scratch.stops.push(stop);
        let count = scratch.insts.len() as u32 - first;
        scratch.blocks.push(BlockFlags { first, count, ..BlockFlags::default() });
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Exact,
    Intrinsic,
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Continues,
    Terminated,
}

/// Remembers the operands of the most recent flag-setting instruction in the current block so
/// that `B.cond` / `CSEL` / `CCMP` can fuse directly into `icmp` / `fcmp`.
#[derive(Clone, Copy)]
enum FlagSrc {
    None,
    /// `SUBS(a, b)` -> `res = a - b`.
    Sub {
        a: IrInst,
        b: IrInst,
        res: IrInst,
    },
    /// `ADDS(a, b)` -> `res = a + b`.
    Add {
        res: IrInst,
    },
    /// `ANDS(a, b)` -> `res = a & b` (C=0, V=0).
    Logic {
        res: IrInst,
    },
    /// `FCMP(a, b)`.
    Fp {
        a: IrInst,
        b: IrInst,
    },
}

struct Lifter<'a, 'f> {
    b: Builder<'f>,
    abi: &'a AbiDesc,
    scratch: &'a mut LiftScratch,
    resolver: Option<&'a dyn CallResolver>,
    ins: Inst,
    live_flags: u8,
    flag_src: FlagSrc,
    selector: Option<IrInst>,
    class: Class,
}

fn lift_block(lifter: &mut Lifter<'_, '_>, graph: &FuncGraph, id: FgBlock, stats: &mut LiftStats) {
    let data = *graph.block(id);
    let info = lifter.scratch.blocks[id.index()];
    let stop = lifter.scratch.stops[id.index()];
    lifter.b.switch_to(ir_block(id));
    lifter.flag_src = FlagSrc::None;
    lifter.selector = None;
    let load_va = match data.end_kind {
        BlockEnd::Switch { table } => Some(graph.table(table).load_va),
        _ => None,
    };
    let mut calls = graph.calls(id).iter().peekable();
    let mut terminated = false;

    for offset in 0..info.count {
        let index = (info.first + offset) as usize;
        let ins = lifter.scratch.insts[index];
        let live = lifter.scratch.live[index];
        lifter.ins = ins;
        lifter.live_flags = live;
        lifter.class = Class::Exact;
        lifter.b.set_va(Va(ins.pc));
        stats.machine_insts += 1;

        if load_va == Some(Va(ins.pc)) {
            lifter.capture_selector();
        }
        while calls.next_if(|s| s.va.0 < ins.pc).is_some() {}
        let call = if matches!(ins.op, Op::Bl { .. } | Op::Blr { .. }) {
            calls.next_if(|s| s.va.0 == ins.pc)
        } else {
            None
        };
        let last = offset + 1 == info.count && stop.is_none();
        let outcome =
            if last { lift_last(lifter, graph, id, data.end_kind, call) } else { lift_inner(lifter, call) };
        match lifter.class {
            Class::Exact => stats.exact += 1,
            Class::Intrinsic => stats.intrinsic += 1,
            Class::Unknown => stats.unknown += 1,
        }
        if outcome == Outcome::Terminated {
            terminated = true;
            if !last {
                lifter.scratch.diagnostics.push(
                    Diagnostic::error(DiagCode::GraphMismatch, Some(Va(ins.pc)))
                        .with_message("block continues after terminating instruction"),
                );
            }
            break;
        }
    }

    if terminated {
        return;
    }
    if let Some((at, code)) = stop {
        if data.end_kind != BlockEnd::Invalid || code != DiagCode::InvalidInstruction {
            lifter.scratch.diagnostics.push(Diagnostic::error(code, Some(at)));
        }
        lifter.b.set_va(at);
        lifter.unresolved_jump_to(at.0);
        return;
    }
    lifter.b.set_va(Va(data.end.0.wrapping_sub(4)));
    match (data.end_kind, graph.succs(id).first()) {
        (BlockEnd::Fallthrough, Some(edge)) => {
            lifter.b.jump(ir_block(edge.target));
        }
        (BlockEnd::CondJump | BlockEnd::CondTailCall { .. }, Some(_)) => {
            let next = graph.succs(id).iter().find(|e| e.kind == fd_core::EdgeKind::CondNotTaken);
            match next {
                Some(edge) => {
                    lifter.b.jump(ir_block(edge.target));
                }
                None => lifter.unresolved_jump_to(data.end.0),
            }
        }
        (BlockEnd::Invalid, _) => {
            lifter
                .scratch
                .diagnostics
                .push(Diagnostic::warning(DiagCode::InvalidInstruction, Some(data.end)));
            lifter.unresolved_jump_to(data.end.0);
        }
        (BlockEnd::Trap, _) => {
            lifter.b.trap(TrapKind::Other);
        }
        (BlockEnd::FallOut { target }, _) => {
            let callee = lifter.c(Ty::I64, target.0);
            lifter.tail_call(callee, Some(target));
        }
        _ => lifter.unresolved_jump_to(data.end.0),
    }
}

fn is_cond_branch(op: Op) -> bool {
    matches!(op, Op::BCond { .. } | Op::Cbz { .. } | Op::Tbz { .. })
}

fn is_uncond_branch(op: Op) -> bool {
    matches!(op, Op::B { .. } | Op::Br { .. })
}

fn lift_inner(lifter: &mut Lifter<'_, '_>, call: Option<&CallSite>) -> Outcome {
    match lifter.ins.op {
        Op::Bl { target } => lift_call(lifter, Some(Va(target)), None, call, false),
        Op::Blr { rn, .. } => lift_call(lifter, None, Some(rn), call, false),
        Op::Ret { .. } => lift_ret(lifter),
        Op::B { target } => {
            lifter
                .scratch
                .diagnostics
                .push(Diagnostic::warning(DiagCode::UnresolvedIndirectJump, Some(Va(lifter.ins.pc))));
            lifter.unresolved_jump_to(target);
            Outcome::Terminated
        }
        Op::Br { rn, .. } => {
            lifter
                .scratch
                .diagnostics
                .push(Diagnostic::warning(DiagCode::UnresolvedIndirectJump, Some(Va(lifter.ins.pc))));
            let target = lifter.read_gpr_zr(Width::W64, rn);
            lifter.b.indirect_jump(target, &INDIRECT_JUMP_READS, &[]);
            Outcome::Terminated
        }
        Op::BCond { target, .. } | Op::Cbz { target, .. } | Op::Tbz { target, .. } => {
            lifter.scratch.diagnostics.push(
                Diagnostic::error(DiagCode::GraphMismatch, Some(Va(lifter.ins.pc)))
                    .with_message("conditional branch inside a block"),
            );
            let cond = lifter.branch_cond();
            let taken = lifter.b.new_block();
            let next = lifter.b.new_block();
            lifter.b.branch(cond, taken, next);
            lifter.b.switch_to(taken);
            lifter.unresolved_jump_to(target);
            lifter.b.switch_to(next);
            Outcome::Continues
        }
        _ => {
            lifter.lift_plain();
            Outcome::Continues
        }
    }
}

fn lift_last(
    lifter: &mut Lifter<'_, '_>,
    graph: &FuncGraph,
    id: FgBlock,
    end: BlockEnd,
    call: Option<&CallSite>,
) -> Outcome {
    let op = lifter.ins.op;
    let succs = graph.succs(id);
    match end {
        BlockEnd::Jump if is_uncond_branch(op) && succs.len() == 1 => {
            lifter.b.jump(ir_block(succs[0].target));
            Outcome::Terminated
        }
        BlockEnd::CondJump if is_cond_branch(op) && succs.len() == 2 => {
            let cond = lifter.branch_cond();
            lifter.b.branch(cond, ir_block(succs[0].target), ir_block(succs[1].target));
            Outcome::Terminated
        }
        BlockEnd::CondTailCall { target } if is_cond_branch(op) && succs.len() == 1 => {
            let cond = lifter.branch_cond();
            let taken = lifter.b.new_block();
            lifter.b.branch(cond, taken, ir_block(succs[0].target));
            lifter.b.switch_to(taken);
            let callee = lifter.c(Ty::I64, target.0);
            lifter.tail_call(callee, Some(target));
            Outcome::Terminated
        }
        BlockEnd::CondFallOut { target } if is_cond_branch(op) && succs.len() == 1 => {
            let cond = lifter.branch_cond();
            let not_taken = lifter.b.new_block();
            lifter.b.branch(cond, ir_block(succs[0].target), not_taken);
            lifter.b.switch_to(not_taken);
            let callee = lifter.c(Ty::I64, target.0);
            lifter.tail_call(callee, Some(target));
            Outcome::Terminated
        }
        BlockEnd::Switch { .. } if is_uncond_branch(op) => lift_switch(lifter, graph, id),
        BlockEnd::Return if matches!(op, Op::Ret { .. }) => lift_ret(lifter),
        BlockEnd::TailCall { target } if is_uncond_branch(op) => {
            let (val, direct) = match op {
                Op::B { target: t } => (lifter.c(Ty::I64, t), target.or(Some(Va(t)))),
                Op::Br { rn, .. } => (lifter.read_gpr_zr(Width::W64, rn), target),
                _ => unreachable!(),
            };
            lifter.tail_call(val, direct);
            Outcome::Terminated
        }
        BlockEnd::IndirectJump if is_uncond_branch(op) => {
            lifter
                .scratch
                .diagnostics
                .push(Diagnostic::warning(DiagCode::UnresolvedIndirectJump, Some(Va(lifter.ins.pc))));
            let target = match op {
                Op::B { target: t } => lifter.c(Ty::I64, t),
                Op::Br { rn, .. } => lifter.read_gpr_zr(Width::W64, rn),
                _ => unreachable!(),
            };
            lifter.b.indirect_jump(target, &INDIRECT_JUMP_READS, &[]);
            Outcome::Terminated
        }
        BlockEnd::Trap => {
            let kind = match op {
                Op::Brk { .. } => Some(TrapKind::Breakpoint),
                Op::Hlt { .. } => Some(TrapKind::Halt),
                Op::Udf { .. } => Some(TrapKind::InvalidOpcode),
                _ => None,
            };
            match kind {
                Some(kind) => {
                    lifter.b.trap(kind);
                    Outcome::Terminated
                }
                None => lift_inner(lifter, call),
            }
        }
        BlockEnd::NoReturnCall => match op {
            Op::Bl { target } => lift_call(lifter, Some(Va(target)), None, call, true),
            Op::Blr { rn, .. } => lift_call(lifter, None, Some(rn), call, true),
            _ => lift_inner(lifter, call),
        },
        BlockEnd::Fallthrough | BlockEnd::FallOut { .. } | BlockEnd::Invalid | BlockEnd::Unknown => {
            lift_inner(lifter, call)
        }
        _ => {
            lifter.scratch.diagnostics.push(
                Diagnostic::error(DiagCode::GraphMismatch, Some(Va(lifter.ins.pc)))
                    .with_message("block's last instruction does not match graph end"),
            );
            let outcome = lift_inner(lifter, call);
            if outcome == Outcome::Continues && matches!(end, BlockEnd::Jump) && succs.len() == 1 {
                lifter.b.jump(ir_block(succs[0].target));
                return Outcome::Terminated;
            }
            outcome
        }
    }
}

fn lift_call(
    lifter: &mut Lifter<'_, '_>,
    direct_target: Option<Va>,
    reg_target: Option<u8>,
    site: Option<&CallSite>,
    last_noreturn: bool,
) -> Outcome {
    let target = match (direct_target, reg_target) {
        (Some(va), _) => lifter.c(Ty::I64, va.0),
        (None, Some(rn)) => lifter.read_gpr_zr(Width::W64, rn),
        (None, None) => lifter.b.undef(Ty::I64, UndefReason::Other),
    };
    let direct = site.and_then(|s| s.target).or(direct_target);
    let mut noreturn = site.is_some_and(|s| s.noreturn) || last_noreturn;
    let spec = lifter.resolver.and_then(|r| r.resolve(Va(lifter.ins.pc), direct, false));
    match spec {
        None => {
            let (writes, clobbers) = (lifter.scratch.call_writes, lifter.scratch.call_clobbers);
            let site_data = SiteData::call(direct, noreturn, writes).with_clobbers(clobbers);
            let reads = core::mem::take(&mut lifter.scratch.call_reads);
            lifter.b.call(target, site_data, &reads, &[]);
            lifter.scratch.call_reads = reads;
        }
        Some(spec) => {
            noreturn |= spec.noreturn;
            let flags = STATUS_FLAG_SET.difference(spec.writes);
            // BL/BLR always clobbers LR (x30) unless it is explicitly written.
            let lr = RegSet::from_regs(&[regs::X30]).difference(spec.writes);
            let site_data = SiteData::call(direct, noreturn, spec.writes)
                .with_clobbers(spec.clobbers.difference(spec.writes).union(flags).union(lr));
            let reads = lifter.spec_reads(spec.reads, false);
            lifter.b.call(target, site_data, &reads, &[]);
            lifter.scratch.site_reads = reads;
        }
    }
    lifter.flag_src = FlagSrc::None;
    if noreturn {
        lifter.b.unreachable();
        Outcome::Terminated
    } else {
        Outcome::Continues
    }
}

fn lift_ret(lifter: &mut Lifter<'_, '_>) -> Outcome {
    let reads = core::mem::take(&mut lifter.scratch.return_reads);
    lifter.b.ret(&reads, &[]);
    lifter.scratch.return_reads = reads;
    Outcome::Terminated
}

fn lift_switch(lifter: &mut Lifter<'_, '_>, graph: &FuncGraph, id: FgBlock) -> Outcome {
    let succs = graph.succs(id);
    let Some(selector) = lifter.selector.filter(|_| !succs.is_empty()) else {
        lifter.scratch.diagnostics.push(
            Diagnostic::warning(DiagCode::UnresolvedIndirectJump, Some(Va(lifter.ins.pc)))
                .with_message("jump table without a selector in the block"),
        );
        let target = match lifter.ins.op {
            Op::Br { rn, .. } => lifter.read_gpr_zr(Width::W64, rn),
            Op::B { target } => lifter.c(Ty::I64, target),
            _ => lifter.b.undef(Ty::I64, UndefReason::Other),
        };
        lifter.b.indirect_jump(target, &INDIRECT_JUMP_READS, &[]);
        return Outcome::Terminated;
    };
    let mut cases = core::mem::take(&mut lifter.scratch.cases);
    cases.clear();
    cases.extend(succs.iter().enumerate().map(|(i, edge)| (i as u64, ir_block(edge.target))));
    let bound_proven = match graph.block(id).end_kind {
        BlockEnd::Switch { table } => graph.table(table).bound_proven,
        _ => false,
    };
    let default = lifter.b.new_block();
    lifter.b.switch(selector, &cases, default);
    lifter.scratch.cases = cases;
    lifter.b.switch_to(default);
    if bound_proven {
        lifter.b.unreachable();
    } else {
        lifter.unresolved_jump_undef();
    }
    Outcome::Terminated
}

impl Lifter<'_, '_> {
    #[inline]
    fn c(&mut self, ty: Ty, value: u64) -> IrInst {
        self.b.iconst(ty, value)
    }

    #[inline]
    fn wty(width: Width) -> Ty {
        match width {
            Width::W32 => Ty::I32,
            Width::W64 => Ty::I64,
        }
    }

    #[inline]
    fn fty(width: FpWidth) -> Ty {
        match width {
            FpWidth::F32 => Ty::I32,
            FpWidth::F64 => Ty::I64,
        }
    }

    #[inline]
    fn mty(size: MemSize) -> Ty {
        match size {
            MemSize::B8 => Ty::I8,
            MemSize::H16 => Ty::I16,
            MemSize::W32 => Ty::I32,
            MemSize::X64 => Ty::I64,
            MemSize::Q128 => Ty::I128,
        }
    }

    /// Reads GPR `n` where `31` means `XZR`/`WZR`.
    fn read_gpr_zr(&mut self, width: Width, n: u8) -> IrInst {
        match regs::gpr_zr(n) {
            None => self.c(Self::wty(width), 0),
            Some(reg) => {
                let v = self.b.get_reg(reg);
                match width {
                    Width::W64 => v,
                    Width::W32 => self.b.trunc(Ty::I32, v),
                }
            }
        }
    }

    /// Reads GPR `n` where `31` means `SP`/`WSP`.
    fn read_gpr_sp(&mut self, width: Width, n: u8) -> IrInst {
        let reg = regs::gpr_sp(n);
        let v = self.b.get_reg(reg);
        match width {
            Width::W64 => v,
            Width::W32 => self.b.trunc(Ty::I32, v),
        }
    }

    /// Writes GPR `n` where `31` means `XZR`/`WZR` (discarded). 32-bit writes zero-extend to 64 bits.
    fn write_gpr_zr(&mut self, width: Width, n: u8, val: IrInst) {
        let Some(reg) = regs::gpr_zr(n) else { return };
        let v64 = match width {
            Width::W64 => val,
            Width::W32 => self.b.zext(Ty::I64, val),
        };
        self.b.set_reg(reg, v64);
    }

    /// Writes GPR `n` where `31` means `SP`/`WSP`.
    fn write_gpr_sp(&mut self, width: Width, n: u8, val: IrInst) {
        let reg = regs::gpr_sp(n);
        let v64 = match width {
            Width::W64 => val,
            Width::W32 => self.b.zext(Ty::I64, val),
        };
        self.b.set_reg(reg, v64);
    }

    /// Reads the low `size` bits of vector register `vN`.
    fn read_vec(&mut self, n: u8, size: MemSize) -> IrInst {
        let lo = regs::vec_lo(n);
        match (regs::vec_hi(n), size) {
            (Some(hi), MemSize::Q128) => {
                let v_lo = self.b.get_reg(lo);
                let v_hi = self.b.get_reg(hi);
                self.b.concat(v_hi, v_lo)
            }
            (Some(_), MemSize::X64) => self.b.get_reg(lo),
            (Some(_), _) => {
                let v_lo = self.b.get_reg(lo);
                self.b.trunc(Self::mty(size), v_lo)
            }
            (None, MemSize::Q128) => self.b.get_reg(lo),
            (None, _) => {
                let v = self.b.get_reg(lo);
                self.b.trunc(Self::mty(size), v)
            }
        }
    }

    /// Writes `val` of width `size` into vector register `vN`, zero-extending upper bits (ARM64 rule).
    fn write_vec(&mut self, n: u8, size: MemSize, val: IrInst) {
        let lo = regs::vec_lo(n);
        match (regs::vec_hi(n), size) {
            (Some(hi), MemSize::Q128) => {
                let low64 = self.b.extract(Ty::I64, val, 0);
                let high64 = self.b.extract(Ty::I64, val, 64);
                self.b.set_reg(lo, low64);
                self.b.set_reg(hi, high64);
            }
            (Some(hi), MemSize::X64) => {
                self.b.set_reg(lo, val);
                let zero = self.c(Ty::I64, 0);
                self.b.set_reg(hi, zero);
            }
            (Some(hi), _) => {
                let low64 = self.b.zext(Ty::I64, val);
                self.b.set_reg(lo, low64);
                let zero = self.c(Ty::I64, 0);
                self.b.set_reg(hi, zero);
            }
            (None, MemSize::Q128) => {
                self.b.set_reg(lo, val);
            }
            (None, _) => {
                let v128 = self.b.zext(Ty::I128, val);
                self.b.set_reg(lo, v128);
            }
        }
    }

    fn apply_shift(&mut self, width: Width, val: IrInst, shift: ShiftKind, amount: u8) -> IrInst {
        if amount == 0 {
            return val;
        }
        let amt = self.c(Self::wty(width), u64::from(amount));
        match shift {
            ShiftKind::Lsl => self.b.shl(val, amt),
            ShiftKind::Lsr => self.b.lshr(val, amt),
            ShiftKind::Asr => self.b.ashr(val, amt),
            ShiftKind::Ror => self.b.ror(val, amt),
        }
    }

    fn apply_extend(&mut self, dst_width: Width, rm: u8, extend: ExtendKind, shift: u8) -> IrInst {
        let src_bits = extend.src_bits();
        let src_w = if src_bits == 64 && dst_width == Width::W64 { Width::W64 } else { Width::W32 };
        let raw = self.read_gpr_zr(src_w, rm);
        let narrow = match src_bits {
            8 => self.b.trunc(Ty::I8, raw),
            16 => self.b.trunc(Ty::I16, raw),
            32 => {
                if src_w == Width::W64 {
                    self.b.trunc(Ty::I32, raw)
                } else {
                    raw
                }
            }
            _ => raw,
        };
        let dst_ty = Self::wty(dst_width);
        let extended = if self.b.ty(narrow) == dst_ty {
            narrow
        } else if extend.is_signed() {
            self.b.sext(dst_ty, narrow)
        } else {
            self.b.zext(dst_ty, narrow)
        };
        if shift == 0 {
            extended
        } else {
            let amt = self.c(dst_ty, u64::from(shift));
            self.b.shl(extended, amt)
        }
    }

    fn emit_add_sub_flags(&mut self, width: Width, sub: bool, a: IrInst, b: IrInst, res: IrInst) {
        let live = self.live_flags;
        let ty = Self::wty(width);
        if live & flags::N != 0 {
            let bit = self.b.extract(Ty::I1, res, width.bits() - 1);
            self.b.set_reg(NF, bit);
        }
        if live & flags::Z != 0 {
            let zero = self.c(ty, 0);
            let zf = self.b.icmp(IntCC::Eq, res, zero);
            self.b.set_reg(ZF, zf);
        }
        if live & flags::C != 0 {
            let cf = if sub {
                // ARM64 SUBS: C = NOT borrow = (a >=_u b)
                self.b.icmp(IntCC::Uge, a, b)
            } else {
                let c0 = self.c(Ty::I1, 0);
                self.b.add_carry(a, b, c0)
            };
            self.b.set_reg(CF, cf);
        }
        if live & flags::V != 0 {
            let c0 = self.c(Ty::I1, 0);
            let vf = if sub { self.b.sub_overflow(a, b, c0) } else { self.b.add_overflow(a, b, c0) };
            self.b.set_reg(VF, vf);
        }
        self.flag_src = if sub { FlagSrc::Sub { a, b, res } } else { FlagSrc::Add { res } };
    }

    fn emit_logic_flags(&mut self, width: Width, res: IrInst) {
        let live = self.live_flags;
        let ty = Self::wty(width);
        if live & flags::N != 0 {
            let bit = self.b.extract(Ty::I1, res, width.bits() - 1);
            self.b.set_reg(NF, bit);
        }
        if live & flags::Z != 0 {
            let zero = self.c(ty, 0);
            let zf = self.b.icmp(IntCC::Eq, res, zero);
            self.b.set_reg(ZF, zf);
        }
        if live & flags::C != 0 {
            let z = self.c(Ty::I1, 0);
            self.b.set_reg(CF, z);
        }
        if live & flags::V != 0 {
            let z = self.c(Ty::I1, 0);
            self.b.set_reg(VF, z);
        }
        self.flag_src = FlagSrc::Logic { res };
    }

    fn eval_cond(&mut self, cond: Cond) -> IrInst {
        if matches!(cond, Cond::Al | Cond::Nv) {
            return self.c(Ty::I1, 1);
        }
        // Try fusing directly with the most recent flag-setter in this block.
        match self.flag_src {
            FlagSrc::Sub { a, b, res } => match cond {
                Cond::Eq => return self.b.icmp(IntCC::Eq, a, b),
                Cond::Ne => return self.b.icmp(IntCC::Ne, a, b),
                Cond::Cs => return self.b.icmp(IntCC::Uge, a, b),
                Cond::Cc => return self.b.icmp(IntCC::Ult, a, b),
                Cond::Hi => return self.b.icmp(IntCC::Ugt, a, b),
                Cond::Ls => return self.b.icmp(IntCC::Ule, a, b),
                Cond::Ge => return self.b.icmp(IntCC::Sge, a, b),
                Cond::Lt => return self.b.icmp(IntCC::Slt, a, b),
                Cond::Gt => return self.b.icmp(IntCC::Sgt, a, b),
                Cond::Le => return self.b.icmp(IntCC::Sle, a, b),
                Cond::Mi => {
                    let bits = self.b.ty(res).bits();
                    return self.b.extract(Ty::I1, res, bits - 1);
                }
                Cond::Pl => {
                    let bits = self.b.ty(res).bits();
                    let msb = self.b.extract(Ty::I1, res, bits - 1);
                    return self.b.not(msb);
                }
                _ => {}
            },
            FlagSrc::Add { res } => match cond {
                Cond::Eq => {
                    let z = self.c(self.b.ty(res), 0);
                    return self.b.icmp(IntCC::Eq, res, z);
                }
                Cond::Ne => {
                    let z = self.c(self.b.ty(res), 0);
                    return self.b.icmp(IntCC::Ne, res, z);
                }
                Cond::Mi => {
                    let bits = self.b.ty(res).bits();
                    return self.b.extract(Ty::I1, res, bits - 1);
                }
                Cond::Pl => {
                    let bits = self.b.ty(res).bits();
                    let msb = self.b.extract(Ty::I1, res, bits - 1);
                    return self.b.not(msb);
                }
                _ => {}
            },
            FlagSrc::Logic { res } => {
                let ty = self.b.ty(res);
                let z = self.c(ty, 0);
                match cond {
                    Cond::Eq => return self.b.icmp(IntCC::Eq, res, z),
                    Cond::Ne => return self.b.icmp(IntCC::Ne, res, z),
                    Cond::Mi | Cond::Lt => return self.b.icmp(IntCC::Slt, res, z),
                    Cond::Pl | Cond::Ge => return self.b.icmp(IntCC::Sge, res, z),
                    Cond::Gt => return self.b.icmp(IntCC::Sgt, res, z),
                    Cond::Le => return self.b.icmp(IntCC::Sle, res, z),
                    Cond::Cs | Cond::Hi | Cond::Vs => return self.c(Ty::I1, 0),
                    Cond::Cc | Cond::Ls | Cond::Vc => return self.c(Ty::I1, 1),
                    _ => {}
                }
            }
            FlagSrc::Fp { a, b } => {
                let fcc = match cond {
                    Cond::Eq => Some(FloatCC::Oeq),
                    Cond::Ne => Some(FloatCC::Une),
                    Cond::Cs => Some(FloatCC::Uge),
                    Cond::Cc => Some(FloatCC::Olt),
                    Cond::Mi => Some(FloatCC::Olt),
                    Cond::Pl => Some(FloatCC::Uge),
                    Cond::Vs => Some(FloatCC::Uno),
                    Cond::Vc => Some(FloatCC::Ord),
                    Cond::Hi => Some(FloatCC::Ugt),
                    Cond::Ls => Some(FloatCC::Ole),
                    Cond::Ge => Some(FloatCC::Oge),
                    Cond::Lt => Some(FloatCC::Ult),
                    Cond::Gt => Some(FloatCC::Ogt),
                    Cond::Le => Some(FloatCC::Ule),
                    Cond::Al | Cond::Nv => None,
                };
                if let Some(fcc) = fcc {
                    return self.b.fcmp(fcc, a, b);
                }
            }
            FlagSrc::None => {}
        }

        // General NZCV flag evaluation.
        match cond {
            Cond::Eq => self.b.get_reg(ZF),
            Cond::Ne => {
                let z = self.b.get_reg(ZF);
                self.b.not(z)
            }
            Cond::Cs => self.b.get_reg(CF),
            Cond::Cc => {
                let c = self.b.get_reg(CF);
                self.b.not(c)
            }
            Cond::Mi => self.b.get_reg(NF),
            Cond::Pl => {
                let n = self.b.get_reg(NF);
                self.b.not(n)
            }
            Cond::Vs => self.b.get_reg(VF),
            Cond::Vc => {
                let v = self.b.get_reg(VF);
                self.b.not(v)
            }
            Cond::Hi => {
                let c = self.b.get_reg(CF);
                let z = self.b.get_reg(ZF);
                let nz = self.b.not(z);
                self.b.and(c, nz)
            }
            Cond::Ls => {
                let c = self.b.get_reg(CF);
                let nc = self.b.not(c);
                let z = self.b.get_reg(ZF);
                self.b.or(nc, z)
            }
            Cond::Ge => {
                let n = self.b.get_reg(NF);
                let v = self.b.get_reg(VF);
                self.b.icmp(IntCC::Eq, n, v)
            }
            Cond::Lt => {
                let n = self.b.get_reg(NF);
                let v = self.b.get_reg(VF);
                self.b.icmp(IntCC::Ne, n, v)
            }
            Cond::Gt => {
                let z = self.b.get_reg(ZF);
                let nz = self.b.not(z);
                let n = self.b.get_reg(NF);
                let v = self.b.get_reg(VF);
                let eq = self.b.icmp(IntCC::Eq, n, v);
                self.b.and(nz, eq)
            }
            Cond::Le => {
                let z = self.b.get_reg(ZF);
                let n = self.b.get_reg(NF);
                let v = self.b.get_reg(VF);
                let ne = self.b.icmp(IntCC::Ne, n, v);
                self.b.or(z, ne)
            }
            Cond::Al | Cond::Nv => self.c(Ty::I1, 1),
        }
    }

    fn branch_cond(&mut self) -> IrInst {
        match self.ins.op {
            Op::BCond { cond, .. } => self.eval_cond(cond),
            Op::Cbz { width, non_zero, rt, .. } => {
                let val = self.read_gpr_zr(width, rt);
                let zero = self.c(Self::wty(width), 0);
                self.b.icmp(if non_zero { IntCC::Ne } else { IntCC::Eq }, val, zero)
            }
            Op::Tbz { non_zero, rt, bit, .. } => {
                let val = self.read_gpr_zr(Width::W64, rt);
                let b = self.b.extract(Ty::I1, val, u32::from(bit));
                if non_zero { b } else { self.b.not(b) }
            }
            _ => self.b.undef(Ty::I1, UndefReason::Other),
        }
    }

    fn compute_addr(&mut self, rn: u8, mode: AddrMode) -> (IrInst, Option<IrInst>) {
        let base = self.read_gpr_sp(Width::W64, rn);
        match mode {
            AddrMode::Offset(0) => (base, None),
            AddrMode::Offset(off) => {
                let d = self.c(Ty::I64, off as u64);
                (self.b.add(base, d), None)
            }
            AddrMode::PreIndex(off) => {
                let d = self.c(Ty::I64, off as u64);
                let addr = self.b.add(base, d);
                (addr, Some(addr))
            }
            AddrMode::PostIndex(off) => {
                let d = self.c(Ty::I64, off as u64);
                let next = self.b.add(base, d);
                (base, Some(next))
            }
            AddrMode::RegOffset { rm, extend, shift } => {
                let idx = self.apply_extend(Width::W64, rm, extend, shift);
                (self.b.add(base, idx), None)
            }
        }
    }

    fn capture_selector(&mut self) {
        let idx = match self.ins.op {
            Op::Ldr { mode: AddrMode::RegOffset { rm, extend, .. }, .. } => {
                let w = if matches!(extend, ExtendKind::Uxtw | ExtendKind::Sxtw) {
                    Width::W32
                } else {
                    Width::W64
                };
                Some(self.read_gpr_zr(w, rm))
            }
            Op::AddShift { rm, .. } => Some(self.read_gpr_zr(Width::W64, rm)),
            Op::AddExt { rm, extend, .. } => {
                let w = if matches!(extend, ExtendKind::Uxtw | ExtendKind::Sxtw) {
                    Width::W32
                } else {
                    Width::W64
                };
                Some(self.read_gpr_zr(w, rm))
            }
            _ => None,
        };
        self.selector = idx;
    }

    fn lift_plain(&mut self) {
        match self.ins.op {
            Op::Adr { rd, target } | Op::Adrp { rd, target } => {
                let v = self.c(Ty::I64, target);
                self.write_gpr_zr(Width::W64, rd, v);
            }

            Op::AddImm { width, sub, set_flags, rd, rn, imm } => {
                let a = self.read_gpr_sp(width, rn);
                let b = self.c(Self::wty(width), imm);
                let res = if sub { self.b.sub(a, b) } else { self.b.add(a, b) };
                if set_flags {
                    self.write_gpr_zr(width, rd, res);
                    self.emit_add_sub_flags(width, sub, a, b, res);
                } else {
                    self.write_gpr_sp(width, rd, res);
                }
            }

            Op::AddShift { width, sub, set_flags, rd, rn, rm, shift, amount } => {
                let a = self.read_gpr_zr(width, rn);
                let raw_b = self.read_gpr_zr(width, rm);
                let b = self.apply_shift(width, raw_b, shift, amount);
                let res = if sub { self.b.sub(a, b) } else { self.b.add(a, b) };
                self.write_gpr_zr(width, rd, res);
                if set_flags {
                    self.emit_add_sub_flags(width, sub, a, b, res);
                }
            }

            Op::AddExt { width, sub, set_flags, rd, rn, rm, extend, shift } => {
                let a = self.read_gpr_sp(width, rn);
                let b = self.apply_extend(width, rm, extend, shift);
                let res = if sub { self.b.sub(a, b) } else { self.b.add(a, b) };
                if set_flags {
                    self.write_gpr_zr(width, rd, res);
                    self.emit_add_sub_flags(width, sub, a, b, res);
                } else {
                    self.write_gpr_sp(width, rd, res);
                }
            }

            Op::AddCarry { width, sub, set_flags, rd, rn, rm } => {
                let ty = Self::wty(width);
                let a = self.read_gpr_zr(width, rn);
                let b = self.read_gpr_zr(width, rm);
                let cf = self.b.get_reg(CF);
                let res = if sub {
                    // ARM64 SBC: a - b - !C
                    let borrow = self.b.not(cf);
                    let bw = self.b.zext(ty, borrow);
                    let t = self.b.sub(a, b);
                    self.b.sub(t, bw)
                } else {
                    let cw = self.b.zext(ty, cf);
                    let t = self.b.add(a, b);
                    self.b.add(t, cw)
                };
                self.write_gpr_zr(width, rd, res);
                if set_flags {
                    let live = self.live_flags;
                    if live & flags::N != 0 {
                        let bit = self.b.extract(Ty::I1, res, width.bits() - 1);
                        self.b.set_reg(NF, bit);
                    }
                    if live & flags::Z != 0 {
                        let zero = self.c(ty, 0);
                        let zf = self.b.icmp(IntCC::Eq, res, zero);
                        self.b.set_reg(ZF, zf);
                    }
                    if live & flags::C != 0 {
                        let out_c = if sub {
                            let borrow_in = self.b.not(cf);
                            let borrow_out = self.b.sub_borrow(a, b, borrow_in);
                            self.b.not(borrow_out)
                        } else {
                            self.b.add_carry(a, b, cf)
                        };
                        self.b.set_reg(CF, out_c);
                    }
                    if live & flags::V != 0 {
                        let out_v = if sub {
                            let borrow_in = self.b.not(cf);
                            self.b.sub_overflow(a, b, borrow_in)
                        } else {
                            self.b.add_overflow(a, b, cf)
                        };
                        self.b.set_reg(VF, out_v);
                    }
                    self.flag_src = FlagSrc::None;
                }
            }

            Op::LogImm { width, op, set_flags, rd, rn, imm } => {
                let a = self.read_gpr_zr(width, rn);
                let b = self.c(Self::wty(width), imm);
                let res = match op {
                    LogOp::And => self.b.and(a, b),
                    LogOp::Orr => self.b.or(a, b),
                    LogOp::Eor => self.b.xor(a, b),
                };
                if set_flags {
                    self.write_gpr_zr(width, rd, res);
                    self.emit_logic_flags(width, res);
                } else {
                    self.write_gpr_sp(width, rd, res);
                }
            }

            Op::LogShift { width, op, invert, set_flags, rd, rn, rm, shift, amount } => {
                let a = self.read_gpr_zr(width, rn);
                let raw_b = self.read_gpr_zr(width, rm);
                let shifted = self.apply_shift(width, raw_b, shift, amount);
                let b = if invert { self.b.not(shifted) } else { shifted };
                let res = match op {
                    LogOp::And => self.b.and(a, b),
                    LogOp::Orr => self.b.or(a, b),
                    LogOp::Eor => self.b.xor(a, b),
                };
                self.write_gpr_zr(width, rd, res);
                if set_flags {
                    self.emit_logic_flags(width, res);
                }
            }

            Op::MoveWide { width, op, rd, imm16, shift } => {
                let ty = Self::wty(width);
                let val = match op {
                    MoveWideOp::Movz => self.c(ty, u64::from(imm16) << shift),
                    MoveWideOp::Movn => {
                        let raw = !(u64::from(imm16) << shift);
                        let masked = if width == Width::W32 { raw & 0xffff_ffff } else { raw };
                        self.c(ty, masked)
                    }
                    MoveWideOp::Movk => {
                        let cur = self.read_gpr_zr(width, rd);
                        let part = self.c(Ty::I16, u64::from(imm16));
                        self.b.insert(cur, part, u32::from(shift))
                    }
                };
                self.write_gpr_zr(width, rd, val);
            }

            Op::Bitfield { width, op, rd, rn, immr, imms } => {
                self.lift_bitfield(width, op, rd, rn, immr, imms);
            }

            Op::Extr { width, rd, rn, rm, lsb } => {
                let ty = Self::wty(width);
                let bits = width.bits();
                let res = if rn == rm {
                    let a = self.read_gpr_zr(width, rn);
                    if lsb == 0 {
                        a
                    } else {
                        let amt = self.c(ty, u64::from(lsb));
                        self.b.ror(a, amt)
                    }
                } else {
                    let hi = self.read_gpr_zr(width, rn);
                    let lo = self.read_gpr_zr(width, rm);
                    if lsb == 0 {
                        lo
                    } else {
                        let sh_lo = self.c(ty, u64::from(lsb));
                        let sh_hi = self.c(ty, u64::from(bits - u32::from(lsb)));
                        let p1 = self.b.lshr(lo, sh_lo);
                        let p2 = self.b.shl(hi, sh_hi);
                        self.b.or(p1, p2)
                    }
                };
                self.write_gpr_zr(width, rd, res);
            }

            Op::CondCmpReg { width, add, rn, rm, nzcv, cond } => {
                let b = self.read_gpr_zr(width, rm);
                self.lift_cond_cmp(width, add, rn, b, nzcv, cond);
            }

            Op::CondCmpImm { width, add, rn, imm5, nzcv, cond } => {
                let b = self.c(Self::wty(width), u64::from(imm5));
                self.lift_cond_cmp(width, add, rn, b, nzcv, cond);
            }

            Op::CondSel { width, op, rd, rn, rm, cond } => {
                let c = self.eval_cond(cond);
                let a = self.read_gpr_zr(width, rn);
                let raw_b = self.read_gpr_zr(width, rm);
                let b = match op {
                    CondSelOp::Csel => raw_b,
                    CondSelOp::Csinc => {
                        let one = self.c(Self::wty(width), 1);
                        self.b.add(raw_b, one)
                    }
                    CondSelOp::Csinv => self.b.not(raw_b),
                    CondSelOp::Csneg => self.b.neg(raw_b),
                };
                let res = self.b.select(c, a, b);
                self.write_gpr_zr(width, rd, res);
            }

            Op::Dp2 { width, op, rd, rn, rm } => {
                let ty = Self::wty(width);
                let a = self.read_gpr_zr(width, rn);
                let b = self.read_gpr_zr(width, rm);
                let mask = self.c(ty, u64::from(width.bits() - 1));
                let res = match op {
                    Dp2Op::Udiv => {
                        // AArch64 UDIV by zero returns 0 (does not trap).
                        let zero = self.c(ty, 0);
                        let one = self.c(ty, 1);
                        let is_zero = self.b.icmp(IntCC::Eq, b, zero);
                        let safe_b = self.b.select(is_zero, one, b);
                        let q = self.b.udiv(a, safe_b);
                        self.b.select(is_zero, zero, q)
                    }
                    Dp2Op::Sdiv => {
                        // AArch64 SDIV: div-by-0 -> 0; INT_MIN / -1 -> INT_MIN (no trap).
                        let zero = self.c(ty, 0);
                        let one = self.c(ty, 1);
                        let neg_one = self.c(ty, u64::MAX);
                        let int_min = self.c(ty, 1u64 << (width.bits() - 1));
                        let is_zero = self.b.icmp(IntCC::Eq, b, zero);
                        let is_min = self.b.icmp(IntCC::Eq, a, int_min);
                        let is_neg1 = self.b.icmp(IntCC::Eq, b, neg_one);
                        let is_ovf = self.b.and(is_min, is_neg1);
                        let bad = self.b.or(is_zero, is_ovf);
                        let safe_b = self.b.select(bad, one, b);
                        let q = self.b.sdiv(a, safe_b);
                        let q = self.b.select(is_ovf, int_min, q);
                        self.b.select(is_zero, zero, q)
                    }
                    Dp2Op::Lslv => {
                        let sh = self.b.and(b, mask);
                        self.b.shl(a, sh)
                    }
                    Dp2Op::Lsrv => {
                        let sh = self.b.and(b, mask);
                        self.b.lshr(a, sh)
                    }
                    Dp2Op::Asrv => {
                        let sh = self.b.and(b, mask);
                        self.b.ashr(a, sh)
                    }
                    Dp2Op::Rorv => {
                        let sh = self.b.and(b, mask);
                        self.b.ror(a, sh)
                    }
                };
                self.write_gpr_zr(width, rd, res);
            }

            Op::Dp1 { width, op, rd, rn } => {
                let a = self.read_gpr_zr(width, rn);
                let res = match op {
                    Dp1Op::Clz => self.b.clz(a),
                    Dp1Op::Rev => self.b.bswap(a),
                    Dp1Op::Rev32 => {
                        // Reverse bytes in each 32-bit word of a 64-bit register.
                        let lo = self.b.extract(Ty::I32, a, 0);
                        let hi = self.b.extract(Ty::I32, a, 32);
                        let rlo = self.b.bswap(lo);
                        let rhi = self.b.bswap(hi);
                        self.b.concat(rhi, rlo)
                    }
                    Dp1Op::Rev16 => {
                        // Reverse bytes in each 16-bit halfword.
                        let n = width.bits() / 16;
                        let first = self.b.extract(Ty::I16, a, 0);
                        let mut acc = self.b.bswap(first);
                        for i in 1..n {
                            let h = self.b.extract(Ty::I16, a, i * 16);
                            let part = self.b.bswap(h);
                            acc = self.b.concat(part, acc);
                        }
                        acc
                    }
                    Dp1Op::Rbit => {
                        self.class = Class::Intrinsic;
                        let id = if width == Width::W64 { INTRIN_RBIT64 } else { INTRIN_RBIT32 };
                        let call = self.b.intrinsic(id, &[a]);
                        self.b.result(call, 0)
                    }
                    Dp1Op::Cls => {
                        self.class = Class::Intrinsic;
                        let id = if width == Width::W64 { INTRIN_CLS64 } else { INTRIN_CLS32 };
                        let call = self.b.intrinsic(id, &[a]);
                        self.b.result(call, 0)
                    }
                };
                self.write_gpr_zr(width, rd, res);
            }

            Op::Mul { width, op, rd, rn, rm, ra } => {
                let res = match op {
                    MulOp::Madd => {
                        let n = self.read_gpr_zr(width, rn);
                        let m = self.read_gpr_zr(width, rm);
                        let p = self.b.mul(n, m);
                        if ra == 31 {
                            p
                        } else {
                            let a = self.read_gpr_zr(width, ra);
                            self.b.add(a, p)
                        }
                    }
                    MulOp::Msub => {
                        let n = self.read_gpr_zr(width, rn);
                        let m = self.read_gpr_zr(width, rm);
                        let p = self.b.mul(n, m);
                        if ra == 31 {
                            self.b.neg(p)
                        } else {
                            let a = self.read_gpr_zr(width, ra);
                            self.b.sub(a, p)
                        }
                    }
                    MulOp::Smaddl | MulOp::Smsubl => {
                        let n = self.read_gpr_zr(Width::W32, rn);
                        let m = self.read_gpr_zr(Width::W32, rm);
                        let n64 = self.b.sext(Ty::I64, n);
                        let m64 = self.b.sext(Ty::I64, m);
                        let p = self.b.mul(n64, m64);
                        if ra == 31 {
                            if op == MulOp::Smsubl { self.b.neg(p) } else { p }
                        } else {
                            let a = self.read_gpr_zr(Width::W64, ra);
                            if op == MulOp::Smsubl { self.b.sub(a, p) } else { self.b.add(a, p) }
                        }
                    }
                    MulOp::Umaddl | MulOp::Umsubl => {
                        let n = self.read_gpr_zr(Width::W32, rn);
                        let m = self.read_gpr_zr(Width::W32, rm);
                        let n64 = self.b.zext(Ty::I64, n);
                        let m64 = self.b.zext(Ty::I64, m);
                        let p = self.b.mul(n64, m64);
                        if ra == 31 {
                            if op == MulOp::Umsubl { self.b.neg(p) } else { p }
                        } else {
                            let a = self.read_gpr_zr(Width::W64, ra);
                            if op == MulOp::Umsubl { self.b.sub(a, p) } else { self.b.add(a, p) }
                        }
                    }
                    MulOp::Smulh => {
                        let n = self.read_gpr_zr(Width::W64, rn);
                        let m = self.read_gpr_zr(Width::W64, rm);
                        self.b.mulhis(n, m)
                    }
                    MulOp::Umulh => {
                        let n = self.read_gpr_zr(Width::W64, rn);
                        let m = self.read_gpr_zr(Width::W64, rm);
                        self.b.mulhiu(n, m)
                    }
                };
                self.write_gpr_zr(width, rd, res);
            }

            // --- Loads & stores (GPR) ---
            Op::LdrLit { width, signed, rt, target } => {
                let addr = self.c(Ty::I64, target);
                let val = if signed {
                    let v32 = self.b.load(Ty::I32, addr);
                    self.b.sext(Ty::I64, v32)
                } else {
                    self.b.load(Self::wty(width), addr)
                };
                self.write_gpr_zr(width, rt, val);
            }

            Op::Ldr { size, signed, dest_width, rt, rn, mode } => {
                let (addr, wb) = self.compute_addr(rn, mode);
                let raw = self.b.load(Self::mty(size), addr);
                let dst_ty = Self::wty(dest_width);
                let val = if self.b.ty(raw) == dst_ty {
                    raw
                } else if signed {
                    self.b.sext(dst_ty, raw)
                } else {
                    self.b.zext(dst_ty, raw)
                };
                if let Some(new_base) = wb {
                    self.write_gpr_sp(Width::W64, rn, new_base);
                }
                self.write_gpr_zr(dest_width, rt, val);
            }

            Op::Str { size, rt, rn, mode } => {
                let (addr, wb) = self.compute_addr(rn, mode);
                let src_w = if size == MemSize::X64 { Width::W64 } else { Width::W32 };
                let raw = self.read_gpr_zr(src_w, rt);
                let val = self.b.zext_or_trunc(Self::mty(size), raw);
                self.b.store(addr, val);
                if let Some(new_base) = wb {
                    self.write_gpr_sp(Width::W64, rn, new_base);
                }
            }

            Op::Ldp { width, signed, rt, rt2, rn, mode } => {
                let (addr, wb) = self.compute_addr(rn, mode);
                let elem_ty = if signed || width == Width::W32 { Ty::I32 } else { Ty::I64 };
                let step = if signed || width == Width::W32 { 4u64 } else { 8u64 };
                let v1 = self.b.load(elem_ty, addr);
                let off = self.c(Ty::I64, step);
                let addr2 = self.b.add(addr, off);
                let v2 = self.b.load(elem_ty, addr2);
                let (v1, v2) =
                    if signed { (self.b.sext(Ty::I64, v1), self.b.sext(Ty::I64, v2)) } else { (v1, v2) };
                if let Some(new_base) = wb {
                    self.write_gpr_sp(Width::W64, rn, new_base);
                }
                self.write_gpr_zr(width, rt, v1);
                self.write_gpr_zr(width, rt2, v2);
            }

            Op::Stp { width, rt, rt2, rn, mode } => {
                let (addr, wb) = self.compute_addr(rn, mode);
                let step = if width == Width::W32 { 4u64 } else { 8u64 };
                let v1 = self.read_gpr_zr(width, rt);
                let v2 = self.read_gpr_zr(width, rt2);
                self.b.store(addr, v1);
                let off = self.c(Ty::I64, step);
                let addr2 = self.b.add(addr, off);
                self.b.store(addr2, v2);
                if let Some(new_base) = wb {
                    self.write_gpr_sp(Width::W64, rn, new_base);
                }
            }

            Op::Ldar { size, rt, rn } | Op::Ldxr { size, rt, rn } => {
                let addr = self.read_gpr_sp(Width::W64, rn);
                let raw = self.b.load(Self::mty(size), addr);
                let w = if size == MemSize::X64 { Width::W64 } else { Width::W32 };
                let val = self.b.zext_or_trunc(Self::wty(w), raw);
                self.write_gpr_zr(w, rt, val);
            }

            Op::Stlr { size, rt, rn } => {
                let addr = self.read_gpr_sp(Width::W64, rn);
                let w = if size == MemSize::X64 { Width::W64 } else { Width::W32 };
                let raw = self.read_gpr_zr(w, rt);
                let val = self.b.zext_or_trunc(Self::mty(size), raw);
                self.b.store(addr, val);
            }

            Op::Stxr { size, rs, rt, rn } => {
                let addr = self.read_gpr_sp(Width::W64, rn);
                let w = if size == MemSize::X64 { Width::W64 } else { Width::W32 };
                let raw = self.read_gpr_zr(w, rt);
                let val = self.b.zext_or_trunc(Self::mty(size), raw);
                self.b.store(addr, val);
                let zero = self.c(Ty::I32, 0);
                self.write_gpr_zr(Width::W32, rs, zero);
            }

            Op::Ldxp { width, rt, rt2, rn } => {
                let addr = self.read_gpr_sp(Width::W64, rn);
                let ty = Self::wty(width);
                let step = if width == Width::W64 { 8 } else { 4 };
                let v1 = self.b.load(ty, addr);
                let off = self.c(Ty::I64, step);
                let addr2 = self.b.add(addr, off);
                let v2 = self.b.load(ty, addr2);
                self.write_gpr_zr(width, rt, v1);
                self.write_gpr_zr(width, rt2, v2);
            }

            Op::Stxp { width, rs, rt, rt2, rn } => {
                let addr = self.read_gpr_sp(Width::W64, rn);
                let step = if width == Width::W64 { 8 } else { 4 };
                let v1 = self.read_gpr_zr(width, rt);
                let v2 = self.read_gpr_zr(width, rt2);
                self.b.store(addr, v1);
                let off = self.c(Ty::I64, step);
                let addr2 = self.b.add(addr, off);
                self.b.store(addr2, v2);
                let zero = self.c(Ty::I32, 0);
                self.write_gpr_zr(Width::W32, rs, zero);
            }

            Op::Atomic { op, size, rs, rt, rn } => {
                let addr = self.read_gpr_sp(Width::W64, rn);
                let mty = Self::mty(size);
                let w = if size == MemSize::X64 { Width::W64 } else { Width::W32 };
                let old = self.b.load(mty, addr);
                let arg_raw = self.read_gpr_zr(w, rs);
                let arg = self.b.zext_or_trunc(mty, arg_raw);
                let new_val = match op {
                    AtomicOp::Add => self.b.add(old, arg),
                    AtomicOp::Clr => {
                        let inv = self.b.not(arg);
                        self.b.and(old, inv)
                    }
                    AtomicOp::Eor => self.b.xor(old, arg),
                    AtomicOp::Set => self.b.or(old, arg),
                    AtomicOp::Swp => arg,
                };
                self.b.store(addr, new_val);
                let old_ext = self.b.zext_or_trunc(Self::wty(w), old);
                self.write_gpr_zr(w, rt, old_ext);
            }

            Op::Cas { size, rs, rt, rn } => {
                let addr = self.read_gpr_sp(Width::W64, rn);
                let mty = Self::mty(size);
                let w = if size == MemSize::X64 { Width::W64 } else { Width::W32 };
                let old = self.b.load(mty, addr);
                let exp_raw = self.read_gpr_zr(w, rs);
                let expected = self.b.zext_or_trunc(mty, exp_raw);
                let des_raw = self.read_gpr_zr(w, rt);
                let desired = self.b.zext_or_trunc(mty, des_raw);
                let eq = self.b.icmp(IntCC::Eq, old, expected);
                let stored = self.b.select(eq, desired, old);
                self.b.store(addr, stored);
                let old_ext = self.b.zext_or_trunc(Self::wty(w), old);
                self.write_gpr_zr(w, rs, old_ext);
            }

            Op::Prfm => {}

            // --- Loads & stores (FP / SIMD) ---
            Op::LdrLitFp { size, rt, target } => {
                let addr = self.c(Ty::I64, target);
                let val = self.b.load(Self::mty(size), addr);
                self.write_vec(rt, size, val);
            }

            Op::LdrFp { size, rt, rn, mode } => {
                let (addr, wb) = self.compute_addr(rn, mode);
                let val = self.b.load(Self::mty(size), addr);
                if let Some(new_base) = wb {
                    self.write_gpr_sp(Width::W64, rn, new_base);
                }
                self.write_vec(rt, size, val);
            }

            Op::StrFp { size, rt, rn, mode } => {
                let (addr, wb) = self.compute_addr(rn, mode);
                let val = self.read_vec(rt, size);
                self.b.store(addr, val);
                if let Some(new_base) = wb {
                    self.write_gpr_sp(Width::W64, rn, new_base);
                }
            }

            Op::LdpFp { size, rt, rt2, rn, mode } => {
                let (addr, wb) = self.compute_addr(rn, mode);
                let ty = Self::mty(size);
                let v1 = self.b.load(ty, addr);
                let off = self.c(Ty::I64, u64::from(size.bytes()));
                let addr2 = self.b.add(addr, off);
                let v2 = self.b.load(ty, addr2);
                if let Some(new_base) = wb {
                    self.write_gpr_sp(Width::W64, rn, new_base);
                }
                self.write_vec(rt, size, v1);
                self.write_vec(rt2, size, v2);
            }

            Op::StpFp { size, rt, rt2, rn, mode } => {
                let (addr, wb) = self.compute_addr(rn, mode);
                let v1 = self.read_vec(rt, size);
                let v2 = self.read_vec(rt2, size);
                self.b.store(addr, v1);
                let off = self.c(Ty::I64, u64::from(size.bytes()));
                let addr2 = self.b.add(addr, off);
                self.b.store(addr2, v2);
                if let Some(new_base) = wb {
                    self.write_gpr_sp(Width::W64, rn, new_base);
                }
            }

            // --- Scalar FP ---
            Op::FpUnary { width, op, rd, rn } => {
                let sz = if width == FpWidth::F64 { MemSize::X64 } else { MemSize::W32 };
                let a = self.read_vec(rn, sz);
                let res = match op {
                    FpUnOp::Mov => a,
                    FpUnOp::Abs => self.b.fabs(a),
                    FpUnOp::Neg => self.b.fneg(a),
                    FpUnOp::Sqrt => self.b.fsqrt(a),
                    FpUnOp::RintN => self.b.fround(RoundMode::NearestEven, a),
                    FpUnOp::RintP => self.b.fround(RoundMode::Up, a),
                    FpUnOp::RintM => self.b.fround(RoundMode::Down, a),
                    FpUnOp::RintZ => self.b.fround(RoundMode::TowardZero, a),
                    FpUnOp::RintA => self.b.fround(RoundMode::NearestAway, a),
                    FpUnOp::RintI => self.b.fround(RoundMode::NearestEven, a),
                };
                self.write_vec(rd, sz, res);
            }

            Op::FpBinary { width, op, rd, rn, rm } => {
                let sz = if width == FpWidth::F64 { MemSize::X64 } else { MemSize::W32 };
                let a = self.read_vec(rn, sz);
                let b = self.read_vec(rm, sz);
                let res = match op {
                    FpBinOp::Mul => self.b.fmul(a, b),
                    FpBinOp::Div => self.b.fdiv(a, b),
                    FpBinOp::Add => self.b.fadd(a, b),
                    FpBinOp::Sub => self.b.fsub(a, b),
                    FpBinOp::Max => self.b.fmax(MinMaxKind::Ieee, a, b),
                    FpBinOp::Min => self.b.fmin(MinMaxKind::Ieee, a, b),
                    FpBinOp::MaxNm => self.b.fmax(MinMaxKind::Num, a, b),
                    FpBinOp::MinNm => self.b.fmin(MinMaxKind::Num, a, b),
                    FpBinOp::NMul => {
                        let p = self.b.fmul(a, b);
                        self.b.fneg(p)
                    }
                };
                self.write_vec(rd, sz, res);
            }

            Op::FpMulAdd { width, op, rd, rn, rm, ra } => {
                let sz = if width == FpWidth::F64 { MemSize::X64 } else { MemSize::W32 };
                let n = self.read_vec(rn, sz);
                let m = self.read_vec(rm, sz);
                let a = self.read_vec(ra, sz);
                let res = match op {
                    FpMulAddOp::Fmadd => self.b.fmul_add(n, m, a),
                    FpMulAddOp::Fmsub => {
                        let neg_n = self.b.fneg(n);
                        self.b.fmul_add(neg_n, m, a)
                    }
                    FpMulAddOp::Fnmadd => {
                        let neg_n = self.b.fneg(n);
                        let neg_a = self.b.fneg(a);
                        self.b.fmul_add(neg_n, m, neg_a)
                    }
                    FpMulAddOp::Fnmsub => {
                        let neg_a = self.b.fneg(a);
                        self.b.fmul_add(n, m, neg_a)
                    }
                };
                self.write_vec(rd, sz, res);
            }

            Op::FpCmp { width, rn, rm } => {
                let sz = if width == FpWidth::F64 { MemSize::X64 } else { MemSize::W32 };
                let a = self.read_vec(rn, sz);
                let b = match rm {
                    Some(rm) => self.read_vec(rm, sz),
                    None => self.c(Self::fty(width), 0),
                };
                let live = self.live_flags;
                if live & flags::N != 0 {
                    let nf = self.b.fcmp(FloatCC::Olt, a, b);
                    self.b.set_reg(NF, nf);
                }
                if live & flags::Z != 0 {
                    let zf = self.b.fcmp(FloatCC::Oeq, a, b);
                    self.b.set_reg(ZF, zf);
                }
                if live & flags::C != 0 {
                    let cf = self.b.fcmp(FloatCC::Uge, a, b);
                    self.b.set_reg(CF, cf);
                }
                if live & flags::V != 0 {
                    let vf = self.b.fcmp(FloatCC::Uno, a, b);
                    self.b.set_reg(VF, vf);
                }
                self.flag_src = FlagSrc::Fp { a, b };
            }

            Op::FpCsel { width, rd, rn, rm, cond } => {
                let sz = if width == FpWidth::F64 { MemSize::X64 } else { MemSize::W32 };
                let c = self.eval_cond(cond);
                let a = self.read_vec(rn, sz);
                let b = self.read_vec(rm, sz);
                let res = self.b.select(c, a, b);
                self.write_vec(rd, sz, res);
            }

            Op::FpMovImm { width, rd, bits } => {
                let sz = if width == FpWidth::F64 { MemSize::X64 } else { MemSize::W32 };
                let val = self.c(Self::fty(width), bits);
                self.write_vec(rd, sz, val);
            }

            Op::FpCvt { src, dst, rd, rn } => {
                let src_sz = if src == FpWidth::F64 { MemSize::X64 } else { MemSize::W32 };
                let dst_sz = if dst == FpWidth::F64 { MemSize::X64 } else { MemSize::W32 };
                let a = self.read_vec(rn, src_sz);
                let res = self.b.fconvert(Self::fty(dst), a);
                self.write_vec(rd, dst_sz, res);
            }

            Op::IntToFp { int_width, fp_width, signed, rd, rn } => {
                let a = self.read_gpr_zr(int_width, rn);
                let dst_ty = Self::fty(fp_width);
                let res = if signed { self.b.sitof(dst_ty, a) } else { self.b.uitof(dst_ty, a) };
                let dst_sz = if fp_width == FpWidth::F64 { MemSize::X64 } else { MemSize::W32 };
                self.write_vec(rd, dst_sz, res);
            }

            Op::FpToInt { fp_width, int_width, signed, mode, rd, rn } => {
                let src_sz = if fp_width == FpWidth::F64 { MemSize::X64 } else { MemSize::W32 };
                let a = self.read_vec(rn, src_sz);
                let rmode = match mode {
                    FpRoundMode::Zero => RoundMode::TowardZero,
                    FpRoundMode::NearestEven => RoundMode::NearestEven,
                    FpRoundMode::NearestAway => RoundMode::NearestAway,
                    FpRoundMode::PlusInf => RoundMode::Up,
                    FpRoundMode::MinusInf => RoundMode::Down,
                };
                let fmode = FToIMode::new(rmode, true);
                let dst_ty = Self::wty(int_width);
                let res =
                    if signed { self.b.ftosi(fmode, dst_ty, a) } else { self.b.ftoui(fmode, dst_ty, a) };
                self.write_gpr_zr(int_width, rd, res);
            }

            Op::FmovToGpr { width, rd, rn } => {
                let sz = if width == Width::W64 { MemSize::X64 } else { MemSize::W32 };
                let val = self.read_vec(rn, sz);
                self.write_gpr_zr(width, rd, val);
            }

            Op::FmovFromGpr { width, rd, rn } => {
                let sz = if width == Width::W64 { MemSize::X64 } else { MemSize::W32 };
                let val = self.read_gpr_zr(width, rn);
                self.write_vec(rd, sz, val);
            }

            // --- Common compiler-emitted SIMD ops ---
            Op::VecMovImm { q, rd, val64 } => {
                let lo = self.c(Ty::I64, val64);
                if q {
                    let full = self.b.concat(lo, lo);
                    self.write_vec(rd, MemSize::Q128, full);
                } else {
                    self.write_vec(rd, MemSize::X64, lo);
                }
            }

            Op::VecBin { q, op, rd, rn, rm } => {
                let sz = if q { MemSize::Q128 } else { MemSize::X64 };
                let a = self.read_vec(rn, sz);
                let res = if op == VecBinOp::Orr && rn == rm {
                    a
                } else if op == VecBinOp::Eor && rn == rm {
                    self.c(Self::mty(sz), 0)
                } else {
                    let b = self.read_vec(rm, sz);
                    match op {
                        VecBinOp::And => self.b.and(a, b),
                        VecBinOp::Bic => {
                            let nb = self.b.not(b);
                            self.b.and(a, nb)
                        }
                        VecBinOp::Orr => self.b.or(a, b),
                        VecBinOp::Orn => {
                            let nb = self.b.not(b);
                            self.b.or(a, nb)
                        }
                        VecBinOp::Eor => self.b.xor(a, b),
                    }
                };
                self.write_vec(rd, sz, res);
            }

            Op::VecAddSub { q, sub, elem_bits, rd, rn, rm } => {
                let sz = if q { MemSize::Q128 } else { MemSize::X64 };
                let a = self.read_vec(rn, sz);
                let b = self.read_vec(rm, sz);
                let lane = match elem_bits {
                    8 => Lane::X8,
                    16 => Lane::X16,
                    32 => Lane::X32,
                    _ => Lane::X64,
                };
                let ir_op = if sub { IrOp::Sub } else { IrOp::Add };
                let res = self.b.vbinary(ir_op, lane, a, b);
                self.write_vec(rd, sz, res);
            }

            Op::VecDupGpr { q, elem_bits, rd, rn } => {
                let w = if elem_bits == 64 { Width::W64 } else { Width::W32 };
                let raw = self.read_gpr_zr(w, rn);
                let elem = self.b.zext_or_trunc(Ty::bits_of(u32::from(elem_bits)), raw);
                let total_bits = if q { 128u32 } else { 64u32 };
                let count = total_bits / u32::from(elem_bits);
                let mut acc = elem;
                for _ in 1..count {
                    acc = self.b.concat(elem, acc);
                }
                self.write_vec(rd, if q { MemSize::Q128 } else { MemSize::X64 }, acc);
            }

            Op::VecUmov { width, elem_bits, index, rd, rn } => {
                let v = self.read_vec(rn, MemSize::Q128);
                let lo_bit = u32::from(index) * u32::from(elem_bits);
                let part = self.b.extract(Ty::bits_of(u32::from(elem_bits)), v, lo_bit);
                let val = self.b.zext_or_trunc(Self::wty(width), part);
                self.write_gpr_zr(width, rd, val);
            }

            Op::VecInsGpr { elem_bits, index, rd, rn } => {
                let cur = self.read_vec(rd, MemSize::Q128);
                let w = if elem_bits == 64 { Width::W64 } else { Width::W32 };
                let raw = self.read_gpr_zr(w, rn);
                let elem = self.b.zext_or_trunc(Ty::bits_of(u32::from(elem_bits)), raw);
                let lo_bit = u32::from(index) * u32::from(elem_bits);
                let updated = self.b.insert(cur, elem, lo_bit);
                self.write_vec(rd, MemSize::Q128, updated);
            }

            // --- PAC / Hints / Barriers / System ---
            Op::PacOp { .. } | Op::Hint(_) => {}

            Op::Barrier(kind) => {
                self.class = Class::Intrinsic;
                let k = self.c(Ty::I32, kind as u64);
                self.b.intrinsic(INTRIN_BARRIER, &[k]);
            }

            Op::Svc { imm16 } => {
                self.class = Class::Intrinsic;
                let imm = self.c(Ty::I32, u64::from(imm16));
                self.b.intrinsic(INTRIN_SVC, &[imm]);
            }

            Op::Brk { .. } => {
                let one = self.c(Ty::I1, 1);
                self.b.trap_if(one, TrapKind::Breakpoint);
            }

            Op::Hlt { .. } => {
                let one = self.c(Ty::I1, 1);
                self.b.trap_if(one, TrapKind::Halt);
            }

            Op::Udf { .. } => {
                let one = self.c(Ty::I1, 1);
                self.b.trap_if(one, TrapKind::InvalidOpcode);
            }

            Op::Mrs { rt, sysreg } => {
                if sysreg == 0x5e82 || sysreg == 0x5e83 {
                    // TPIDR_EL0 / TPIDRRO_EL0 (TLS base)
                    let tp = self.b.get_reg(TPIDR_EL0);
                    self.write_gpr_zr(Width::W64, rt, tp);
                } else {
                    self.class = Class::Intrinsic;
                    let id = self.c(Ty::I32, u64::from(sysreg));
                    let call = self.b.intrinsic(INTRIN_MRS, &[id]);
                    let val = self.b.result(call, 0);
                    self.write_gpr_zr(Width::W64, rt, val);
                }
            }

            Op::Msr { rt, sysreg } => {
                if sysreg == 0x5e82 {
                    let val = self.read_gpr_zr(Width::W64, rt);
                    self.b.set_reg(TPIDR_EL0, val);
                } else {
                    self.class = Class::Intrinsic;
                    let id = self.c(Ty::I32, u64::from(sysreg));
                    let val = self.read_gpr_zr(Width::W64, rt);
                    self.b.intrinsic(INTRIN_MSR, &[id, val]);
                }
            }

            Op::Unimplemented(mnem) => {
                self.emit_unknown(mnem);
            }

            Op::Invalid
            | Op::B { .. }
            | Op::Bl { .. }
            | Op::BCond { .. }
            | Op::Cbz { .. }
            | Op::Tbz { .. }
            | Op::Br { .. }
            | Op::Blr { .. }
            | Op::Ret { .. } => {
                self.emit_unknown(Mnemonic::Unknown);
            }
        }
    }

    fn lift_bitfield(&mut self, width: Width, op: BitfieldOp, rd: u8, rn: u8, immr: u8, imms: u8) {
        let bits = width.bits();
        let ty = Self::wty(width);
        let src = self.read_gpr_zr(width, rn);
        let r = u32::from(immr);
        let s = u32::from(imms);

        // Fast-path common aliases (LSL, LSR, ASR, UXTB/H, SXTB/H/W) for clean IR.
        match op {
            BitfieldOp::Ubfm if s == bits - 1 => {
                let res = if r == 0 {
                    src
                } else {
                    let sh = self.c(ty, u64::from(r));
                    self.b.lshr(src, sh)
                };
                self.write_gpr_zr(width, rd, res);
                return;
            }
            BitfieldOp::Ubfm if s + 1 == r => {
                let sh = self.c(ty, u64::from(bits - r));
                let res = self.b.shl(src, sh);
                self.write_gpr_zr(width, rd, res);
                return;
            }
            BitfieldOp::Ubfm if r == 0 && (s == 7 || s == 15 || (bits == 64 && s == 31)) => {
                let narrow = self.b.trunc(Ty::bits_of(s + 1), src);
                let res = self.b.zext(ty, narrow);
                self.write_gpr_zr(width, rd, res);
                return;
            }
            BitfieldOp::Sbfm if s == bits - 1 => {
                let res = if r == 0 {
                    src
                } else {
                    let sh = self.c(ty, u64::from(r));
                    self.b.ashr(src, sh)
                };
                self.write_gpr_zr(width, rd, res);
                return;
            }
            BitfieldOp::Sbfm if r == 0 && (s == 7 || s == 15 || (bits == 64 && s == 31)) => {
                let narrow = self.b.trunc(Ty::bits_of(s + 1), src);
                let res = self.b.sext(ty, narrow);
                self.write_gpr_zr(width, rd, res);
                return;
            }
            _ => {}
        }

        // General ARM64 SBFM / BFM / UBFM semantics.
        let full_mask = if bits == 64 { u64::MAX } else { 0xffff_ffff };
        if s >= r {
            let width_bits = s - r + 1;
            let field_mask = if width_bits == 64 { u64::MAX } else { (1u64 << width_bits) - 1 };
            let shifted = if r == 0 {
                src
            } else {
                let sh = self.c(ty, u64::from(r));
                self.b.lshr(src, sh)
            };
            let mask_c = self.c(ty, field_mask);
            let extracted = self.b.and(shifted, mask_c);
            let res = match op {
                BitfieldOp::Ubfm => extracted,
                BitfieldOp::Sbfm => {
                    if width_bits == bits {
                        extracted
                    } else {
                        let sh = self.c(ty, u64::from(bits - width_bits));
                        let up = self.b.shl(extracted, sh);
                        self.b.ashr(up, sh)
                    }
                }
                BitfieldOp::Bfm => {
                    let dst = self.read_gpr_zr(width, rd);
                    let keep = self.c(ty, (!field_mask) & full_mask);
                    let cleared = self.b.and(dst, keep);
                    self.b.or(cleared, extracted)
                }
            };
            self.write_gpr_zr(width, rd, res);
        } else {
            // s < r: insert low (s + 1) bits of Rn at bit position (bits - r)
            let width_bits = s + 1;
            let lsb = bits - r;
            let src_mask = if width_bits == 64 { u64::MAX } else { (1u64 << width_bits) - 1 };
            let sm = self.c(ty, src_mask);
            let low = self.b.and(src, sm);
            let sh = self.c(ty, u64::from(lsb));
            let placed = self.b.shl(low, sh);
            let res = match op {
                BitfieldOp::Ubfm => placed,
                BitfieldOp::Sbfm => {
                    let top_shift = bits - (lsb + width_bits);
                    if top_shift == 0 {
                        placed
                    } else {
                        let ts = self.c(ty, u64::from(top_shift));
                        let up = self.b.shl(placed, ts);
                        self.b.ashr(up, ts)
                    }
                }
                BitfieldOp::Bfm => {
                    let dst = self.read_gpr_zr(width, rd);
                    let dst_mask = (src_mask << lsb) & full_mask;
                    let keep = self.c(ty, (!dst_mask) & full_mask);
                    let cleared = self.b.and(dst, keep);
                    self.b.or(cleared, placed)
                }
            };
            self.write_gpr_zr(width, rd, res);
        }
    }

    fn lift_cond_cmp(&mut self, width: Width, add: bool, rn: u8, b: IrInst, nzcv: u8, cond: Cond) {
        let cond_val = self.eval_cond(cond);
        let a = self.read_gpr_zr(width, rn);
        let ty = Self::wty(width);
        let sub = !add;
        let res = if sub { self.b.sub(a, b) } else { self.b.add(a, b) };
        let live = self.live_flags;
        if live & flags::N != 0 {
            let cmp_n = self.b.extract(Ty::I1, res, width.bits() - 1);
            let imm_n = self.c(Ty::I1, u64::from((nzcv >> 3) & 1));
            let n = self.b.select(cond_val, cmp_n, imm_n);
            self.b.set_reg(NF, n);
        }
        if live & flags::Z != 0 {
            let zero = self.c(ty, 0);
            let cmp_z = self.b.icmp(IntCC::Eq, res, zero);
            let imm_z = self.c(Ty::I1, u64::from((nzcv >> 2) & 1));
            let z = self.b.select(cond_val, cmp_z, imm_z);
            self.b.set_reg(ZF, z);
        }
        if live & flags::C != 0 {
            let cmp_c = if sub {
                self.b.icmp(IntCC::Uge, a, b)
            } else {
                let c0 = self.c(Ty::I1, 0);
                self.b.add_carry(a, b, c0)
            };
            let imm_c = self.c(Ty::I1, u64::from((nzcv >> 1) & 1));
            let c = self.b.select(cond_val, cmp_c, imm_c);
            self.b.set_reg(CF, c);
        }
        if live & flags::V != 0 {
            let c0 = self.c(Ty::I1, 0);
            let cmp_v = if sub { self.b.sub_overflow(a, b, c0) } else { self.b.add_overflow(a, b, c0) };
            let imm_v = self.c(Ty::I1, u64::from(nzcv & 1));
            let v = self.b.select(cond_val, cmp_v, imm_v);
            self.b.set_reg(VF, v);
        }
        self.flag_src = FlagSrc::None;
    }

    fn emit_unknown(&mut self, mnem: Mnemonic) {
        self.class = Class::Unknown;
        self.scratch.count_unlifted(mnem);
        let raw = self.ins.raw;
        let rd = (raw & 31) as u8;
        let rn = ((raw >> 5) & 31) as u8;
        let rm = ((raw >> 16) & 31) as u8;
        let mut reads = Vec::new();
        let mut writes = RegSet::EMPTY;
        let mem = match mnem {
            Mnemonic::Simd | Mnemonic::Float | Mnemonic::Crypto | Mnemonic::Sve => {
                // Bounded vector operands: never touch SP or unrelated GPRs.
                for r in [rn, rm] {
                    reads.push(regs::vec_lo(r));
                    if let Some(hi) = regs::vec_hi(r) {
                        reads.push(hi);
                    }
                }
                writes.insert(regs::vec_lo(rd));
                if let Some(hi) = regs::vec_hi(rd) {
                    writes.insert(hi);
                }
                reads.push(FPCR);
                if (raw & 0x3f00_0000) == 0x0c00_0000 {
                    // SIMD load/store structure: also reads address base `rn`.
                    reads.push(regs::gpr_sp(rn));
                    MemEffect::ReadWrite
                } else {
                    MemEffect::None
                }
            }
            Mnemonic::Memory | Mnemonic::Atomic => {
                reads.push(regs::gpr_sp(rn));
                if let Some(r) = regs::gpr_zr(rd) {
                    reads.push(r);
                    writes.insert(r);
                }
                if let Some(r) = regs::gpr_zr(rm) {
                    reads.push(r);
                }
                MemEffect::ReadWrite
            }
            _ => {
                if let Some(r) = regs::gpr_zr(rn) {
                    reads.push(r);
                }
                if let Some(r) = regs::gpr_zr(rm) {
                    reads.push(r);
                }
                if let Some(r) = regs::gpr_zr(rd) {
                    writes.insert(r);
                }
                writes = writes.union(STATUS_FLAG_SET);
                reads.push(SP);
                MemEffect::ReadWrite
            }
        };
        reads.sort_unstable();
        reads.dedup();
        let site = SiteData::unknown(UnknownReason::Unlifted, mem, writes);
        self.b.unknown(site, &reads, &[]);
        self.flag_src = FlagSrc::None;
    }

    fn unresolved_jump_to(&mut self, target: u64) {
        let t = self.c(Ty::I64, target);
        self.b.indirect_jump(t, &INDIRECT_JUMP_READS, &[]);
    }

    fn unresolved_jump_undef(&mut self) {
        let t = self.b.undef(Ty::I64, UndefReason::Other);
        self.b.indirect_jump(t, &INDIRECT_JUMP_READS, &[]);
    }

    fn tail_call(&mut self, target: IrInst, direct: Option<Va>) {
        let spec = self.resolver.and_then(|r| r.resolve(Va(self.ins.pc), direct, true));
        match spec {
            None => {
                let reads = core::mem::take(&mut self.scratch.tail_reads);
                self.b.tail_call(target, direct, &reads, &[]);
                self.scratch.tail_reads = reads;
            }
            Some(spec) => {
                let reads = self.spec_reads(spec.reads, true);
                self.b.tail_call(target, direct, &reads, &[]);
                self.scratch.site_reads = reads;
            }
        }
    }

    fn spec_reads(&mut self, reads: &[RegId], tail: bool) -> Vec<RegId> {
        let mut list = core::mem::take(&mut self.scratch.site_reads);
        list.clear();
        let mut seen = RegSet::EMPTY;
        let callee_saved = if tail { self.abi.callee_saved } else { RegSet::EMPTY };
        let sp = self.abi.sp;
        for reg in reads.iter().copied().chain(callee_saved.iter()).chain([sp]) {
            if ISA.reg(reg).is_some() && reg != sp && seen.insert(reg) {
                list.push(reg);
            }
        }
        list.push(sp);
        list
    }
}
