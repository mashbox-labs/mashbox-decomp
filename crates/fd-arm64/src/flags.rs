//! NZCV condition-flag liveness across the blocks of a `FuncGraph`.

use fd_core::{BlockEnd, FuncGraph};

use crate::decode::{Cond, Inst, Op};

pub const N: u8 = 1 << 0;
pub const Z: u8 = 1 << 1;
pub const C: u8 = 1 << 2;
pub const V: u8 = 1 << 3;
pub const ALL: u8 = N | Z | C | V;

#[derive(Clone, Copy, Default)]
pub(crate) struct FlagInfo {
    pub read: u8,
    pub written: u8,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct BlockFlags {
    pub first: u32,
    pub count: u32,
    pub live_in: u8,
    pub live_out: u8,
}

#[inline]
pub const fn cond_flags(cond: Cond) -> u8 {
    match cond {
        Cond::Eq | Cond::Ne => Z,
        Cond::Cs | Cond::Cc => C,
        Cond::Mi | Cond::Pl => N,
        Cond::Vs | Cond::Vc => V,
        Cond::Hi | Cond::Ls => C | Z,
        Cond::Ge | Cond::Lt => N | V,
        Cond::Gt | Cond::Le => Z | N | V,
        Cond::Al | Cond::Nv => 0,
    }
}

impl FlagInfo {
    pub fn of(inst: &Inst) -> FlagInfo {
        match inst.op {
            Op::AddImm { set_flags: true, .. }
            | Op::AddShift { set_flags: true, .. }
            | Op::AddExt { set_flags: true, .. }
            | Op::LogImm { set_flags: true, .. }
            | Op::LogShift { set_flags: true, .. }
            | Op::FpCmp { .. } => FlagInfo { read: 0, written: ALL },

            Op::AddCarry { set_flags, .. } => FlagInfo { read: C, written: if set_flags { ALL } else { 0 } },

            Op::CondCmpReg { cond, .. } | Op::CondCmpImm { cond, .. } => {
                FlagInfo { read: cond_flags(cond), written: ALL }
            }

            Op::BCond { cond, .. } | Op::CondSel { cond, .. } | Op::FpCsel { cond, .. } => {
                FlagInfo { read: cond_flags(cond), written: 0 }
            }

            Op::Bl { .. } | Op::Blr { .. } => FlagInfo { read: 0, written: ALL },
            Op::Unimplemented(_) => FlagInfo { read: ALL, written: ALL },
            _ => FlagInfo::default(),
        }
    }
}

/// Backward liveness of NZCV flags over `graph`.
pub(crate) fn liveness(
    graph: &FuncGraph,
    infos: &[FlagInfo],
    blocks: &mut [BlockFlags],
    live_after: &mut Vec<u8>,
) {
    for b in blocks.iter_mut() {
        b.live_in = 0;
        b.live_out = 0;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for id in graph.blocks().ids().rev() {
            let idx = id.index();
            let mut out = match graph.block(id).end_kind {
                BlockEnd::IndirectJump | BlockEnd::Invalid | BlockEnd::Unknown => ALL,
                _ => 0,
            };
            for edge in graph.succs(id) {
                out |= blocks[edge.target.index()].live_in;
            }
            let b = blocks[idx];
            let mut live = out;
            let start = b.first as usize;
            let end = start + b.count as usize;
            for info in infos[start..end].iter().rev() {
                live = (live & !info.written) | info.read;
            }
            if live != b.live_in || out != b.live_out {
                blocks[idx].live_in = live;
                blocks[idx].live_out = out;
                changed = true;
            }
        }
    }

    live_after.clear();
    live_after.resize(infos.len(), 0);
    for b in blocks.iter() {
        let mut live = b.live_out;
        let start = b.first as usize;
        let end = start + b.count as usize;
        for i in (start..end).rev() {
            live_after[i] = live;
            let info = infos[i];
            live = (live & !info.written) | info.read;
        }
    }
}
