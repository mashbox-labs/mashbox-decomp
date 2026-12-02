//! AArch64 (A64): instruction classification, padding, Mach-O/ELF stub scanning, stack-depth
//! tracking, and jump-table recovery for `fd-discover`.

use fd_arm64::decode::{self, AddrMode, Cond, HintKind, Inst, MemSize, Mnemonic, Op, ShiftKind, Width};
use fd_core::{EntryEncoding, Va};
use fd_image::{Bytes, FuncHint, Image};

use crate::isa::{
    ChainBlock, ChainExit, Cursor, Flow, Isa, JumpProof, RegEffect, RegFact, StackOp, Step, TableProof,
    TargetCheck, Trap,
};
use crate::program::Thunk;

pub(crate) struct Arm64;

/// Straight-line value tracked per GPR for stub/slot and address-operand discovery.
#[derive(Clone, Copy, Default)]
enum RegVal {
    #[default]
    Unknown,
    /// Constant address produced by `adr`, `adrp`, or `adrp + add`.
    Addr(u64),
    /// Value loaded from a constant memory slot (`ldr xN, [xM, #off]` where `xM` holds an `Addr`).
    Slot(u64),
    /// Small integer constant (for argument tracking).
    Const(u64, u64),
}

pub(crate) struct Arm64Cursor<'a> {
    bytes: &'a [u8],
    va: u64,
    pos: usize,
    instr: Inst,
    regs: [RegVal; 31],
    /// Constant slot resolved for the indirect call/branch just decoded.
    call_slot: Option<u64>,
    /// Address materialized by the instruction just decoded (`adr`, `adrp + add`).
    addr_op: Option<u64>,
    after_call: bool,
}

impl Arm64Cursor<'_> {
    fn reset_tracking(&mut self) {
        self.regs = [RegVal::Unknown; 31];
        self.call_slot = None;
        self.addr_op = None;
        self.after_call = false;
    }

    fn clear_caller_saved(&mut self) {
        self.regs[..=18].fill(RegVal::Unknown);
        self.regs[30] = RegVal::Unknown;
    }

    fn get_reg(&self, n: u8) -> RegVal {
        let i = (n & 31) as usize;
        if i < 31 { self.regs[i] } else { RegVal::Unknown }
    }

    fn set_reg(&mut self, n: u8, val: RegVal) {
        let i = (n & 31) as usize;
        if i < 31 {
            self.regs[i] = val;
        }
    }

    fn update_tracking(&mut self) {
        self.call_slot = None;
        self.addr_op = None;
        let pc = self.instr.pc;
        match self.instr.op {
            Op::Adr { rd, target } => {
                self.set_reg(rd, RegVal::Addr(target));
                self.addr_op = Some(target);
            }
            Op::Adrp { rd, target } => {
                self.set_reg(rd, RegVal::Addr(target));
            }
            Op::AddImm { width: Width::W64, sub, set_flags, rd, rn, imm } if rn < 31 => {
                let val = match self.get_reg(rn) {
                    RegVal::Addr(base) => {
                        let addr = if sub { base.wrapping_sub(imm) } else { base.wrapping_add(imm) };
                        self.addr_op = Some(addr);
                        RegVal::Addr(addr)
                    }
                    _ => RegVal::Unknown,
                };
                if !(set_flags && rd == 31) {
                    self.set_reg(rd, val);
                }
            }
            Op::Ldr { size: MemSize::X64, rt, rn, mode: AddrMode::Offset(off), .. } if rn < 31 => {
                let val = match self.get_reg(rn) {
                    RegVal::Addr(base) => RegVal::Slot(base.wrapping_add(off as u64)),
                    _ => RegVal::Unknown,
                };
                self.set_reg(rt, val);
            }
            Op::Ldr { rt, .. } => self.set_reg(rt, RegVal::Unknown),
            Op::LdrLit { width: Width::W64, signed: false, rt, target } => {
                self.set_reg(rt, RegVal::Slot(target));
            }
            Op::LdrLit { rt, .. } => self.set_reg(rt, RegVal::Unknown),
            Op::Ldp { rt, rt2, .. } => {
                self.set_reg(rt, RegVal::Unknown);
                self.set_reg(rt2, RegVal::Unknown);
            }
            Op::MoveWide { op: decode::MoveWideOp::Movz, rd, imm16, shift, .. } => {
                self.set_reg(rd, RegVal::Const(u64::from(imm16) << shift, pc));
            }
            Op::MoveWide { width, op: decode::MoveWideOp::Movn, rd, imm16, shift } => {
                let mut v = !(u64::from(imm16) << shift);
                if width == Width::W32 {
                    v &= 0xffff_ffff;
                }
                self.set_reg(rd, RegVal::Const(v, pc));
            }
            Op::LogImm { op: decode::LogOp::Orr, set_flags: false, rd, rn: 31, imm, .. } => {
                self.set_reg(rd, RegVal::Const(imm, pc));
            }
            Op::LogShift {
                op: decode::LogOp::Orr,
                invert: false,
                set_flags: false,
                rd,
                rn: 31,
                rm,
                shift: ShiftKind::Lsl,
                amount: 0,
                ..
            } => {
                let v = if rm == 31 { RegVal::Const(0, pc) } else { self.get_reg(rm) };
                self.set_reg(rd, v);
            }
            Op::Br { rn, .. } | Op::Blr { rn, .. } => {
                if let RegVal::Slot(slot) = self.get_reg(rn) {
                    self.call_slot = Some(slot);
                }
            }
            Op::AddImm { rd, set_flags, .. }
            | Op::AddExt { rd, set_flags, .. }
            | Op::LogImm { rd, set_flags, .. } => {
                if !(set_flags && rd == 31) {
                    self.set_reg(rd, RegVal::Unknown);
                }
            }
            Op::AddShift { rd, .. }
            | Op::AddCarry { rd, .. }
            | Op::LogShift { rd, .. }
            | Op::MoveWide { rd, .. }
            | Op::Bitfield { rd, .. }
            | Op::Extr { rd, .. }
            | Op::CondSel { rd, .. }
            | Op::Dp2 { rd, .. }
            | Op::Dp1 { rd, .. }
            | Op::Mul { rd, .. }
            | Op::FpToInt { rd, .. }
            | Op::FmovToGpr { rd, .. }
            | Op::VecUmov { rd, .. } => {
                self.set_reg(rd, RegVal::Unknown);
            }
            Op::Ldar { rt, .. } | Op::Ldxr { rt, .. } | Op::Mrs { rt, .. } => {
                self.set_reg(rt, RegVal::Unknown);
            }
            Op::Stxr { rs, .. } | Op::Stxp { rs, .. } | Op::Cas { rs, .. } => {
                self.set_reg(rs, RegVal::Unknown);
            }
            Op::Ldxp { rt, rt2, .. } => {
                self.set_reg(rt, RegVal::Unknown);
                self.set_reg(rt2, RegVal::Unknown);
            }
            Op::Atomic { rt, .. } => self.set_reg(rt, RegVal::Unknown),
            Op::PacOp { .. }
            | Op::Hint(_)
            | Op::Barrier(_)
            | Op::Prfm
            | Op::Str { .. }
            | Op::Stp { .. }
            | Op::Stlr { .. }
            | Op::StrFp { .. }
            | Op::StpFp { .. }
            | Op::LdrFp { .. }
            | Op::LdpFp { .. }
            | Op::LdrLitFp { .. }
            | Op::FpUnary { .. }
            | Op::FpBinary { .. }
            | Op::FpMulAdd { .. }
            | Op::FpCmp { .. }
            | Op::FpCsel { .. }
            | Op::FpMovImm { .. }
            | Op::FpCvt { .. }
            | Op::IntToFp { .. }
            | Op::FmovFromGpr { .. }
            | Op::VecMovImm { .. }
            | Op::VecBin { .. }
            | Op::VecAddSub { .. }
            | Op::VecDupGpr { .. }
            | Op::VecInsGpr { .. }
            | Op::CondCmpReg { .. }
            | Op::CondCmpImm { .. }
            | Op::Msr { .. }
            | Op::B { .. }
            | Op::BCond { .. }
            | Op::Cbz { .. }
            | Op::Tbz { .. }
            | Op::Ret { .. }
            | Op::Svc { .. }
            | Op::Brk { .. }
            | Op::Hlt { .. }
            | Op::Udf { .. }
            | Op::Bl { .. } => {}
            Op::Unimplemented(_) | Op::Invalid => {
                self.regs = [RegVal::Unknown; 31];
            }
        }
    }
}

impl Cursor for Arm64Cursor<'_> {
    fn seek(&mut self, offset: usize) {
        self.pos = offset.min(self.bytes.len());
        self.instr = Inst { raw: 0, pc: self.va.wrapping_add(self.pos as u64), op: Op::Invalid };
        self.reset_tracking();
    }

    #[inline]
    fn step(&mut self) -> Step {
        if std::mem::take(&mut self.after_call) {
            self.clear_caller_saved();
        }
        let pc = self.va.wrapping_add(self.pos as u64);
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            self.instr = Inst { raw: 0, pc, op: Op::Invalid };
            return Step { len: 0, flow: Flow::Invalid };
        };
        let raw = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
        let instr = decode::decode(raw, pc);
        self.instr = instr;
        if instr.op == Op::Invalid {
            return Step { len: 0, flow: Flow::Invalid };
        }
        self.pos += 4;
        let flow = match instr.op {
            Op::B { target } => Flow::Jump(target),
            Op::Bl { target } => Flow::Call(target),
            Op::BCond { target, .. } | Op::Cbz { target, .. } | Op::Tbz { target, .. } => {
                Flow::CondJump(target)
            }
            Op::Br { .. } => Flow::JumpIndirect,
            Op::Blr { .. } => Flow::CallIndirect,
            Op::Ret { .. } => Flow::Return,
            Op::Brk { .. } | Op::Hlt { .. } => Flow::Trap(Trap::Break),
            Op::Udf { .. } => Flow::Trap(Trap::Undefined),
            _ => Flow::Next,
        };
        self.update_tracking();
        if matches!(flow, Flow::Call(_) | Flow::CallIndirect) {
            self.after_call = true;
        }
        Step { len: 4, flow }
    }

    fn constant_slot(&self) -> Option<u64> {
        self.call_slot
    }

    fn register_slot(&self) -> Option<u64> {
        self.call_slot
    }

    fn address_operand(&self, _immediates: bool) -> Option<u64> {
        self.addr_op
    }

    fn suspicious(&self, _relaxed: bool) -> bool {
        matches!(self.instr.op, Op::Invalid | Op::Udf { .. } | Op::Unimplemented(Mnemonic::Sve))
    }

    fn argument_constant(&self, index: usize) -> Option<(u64, u64)> {
        if index >= 8 {
            return None;
        }
        match self.regs[index] {
            RegVal::Const(v, at) => Some((v, at)),
            _ => None,
        }
    }

    fn set_result(&mut self, value: u64) {
        self.clear_caller_saved();
        self.regs[0] = RegVal::Const(value, self.instr.pc);
        self.after_call = false;
    }

    fn stack_op(&mut self) -> Option<StackOp> {
        match self.instr.op {
            // sub sp, sp, #imm  /  add sp, sp, #imm
            Op::AddImm { width: Width::W64, sub, set_flags: false, rd: 31, rn: 31, imm } => {
                let d = i32::try_from(imm).ok()?;
                Some(StackOp::Grow(if sub { d } else { d.checked_neg()? }))
            }
            // add x29, sp, #imm  (mov x29, sp is imm == 0)
            Op::AddImm { width: Width::W64, sub: false, set_flags: false, rd: 29, rn: 31, imm } => {
                let d = i32::try_from(imm).ok()?;
                Some(StackOp::SetFrame(d))
            }
            // add sp, x29, #imm  /  sub sp, x29, #imm  (mov sp, x29 is imm == 0)
            Op::AddImm { width: Width::W64, sub, set_flags: false, rd: 31, rn: 29, imm } => {
                let d = i32::try_from(imm).ok()?;
                Some(StackOp::FromFrame(if sub { d.checked_neg()? } else { d }))
            }
            // Write to sp from anything else
            Op::AddImm { set_flags: false, rd: 31, .. }
            | Op::AddExt { set_flags: false, rd: 31, .. }
            | Op::LogImm { set_flags: false, rd: 31, .. } => Some(StackOp::Lost),
            // Pre-/post-indexed STP/LDP/STR/LDR on sp
            Op::Stp { rn: 31, mode: AddrMode::PreIndex(off) | AddrMode::PostIndex(off), .. }
            | Op::StpFp { rn: 31, mode: AddrMode::PreIndex(off) | AddrMode::PostIndex(off), .. }
            | Op::Str { rn: 31, mode: AddrMode::PreIndex(off) | AddrMode::PostIndex(off), .. }
            | Op::StrFp { rn: 31, mode: AddrMode::PreIndex(off) | AddrMode::PostIndex(off), .. } => {
                let grow = i32::try_from(-off).ok()?;
                Some(StackOp::Grow(grow))
            }
            Op::Ldp { rt, rt2, rn: 31, mode: AddrMode::PreIndex(off) | AddrMode::PostIndex(off), .. } => {
                let grow = i32::try_from(-off).ok()?;
                if rt == 29 || rt2 == 29 { Some(StackOp::PopFrame(grow)) } else { Some(StackOp::Grow(grow)) }
            }
            Op::LdpFp { rn: 31, mode: AddrMode::PreIndex(off) | AddrMode::PostIndex(off), .. } => {
                let grow = i32::try_from(-off).ok()?;
                Some(StackOp::Grow(grow))
            }
            Op::Ldr { rt, rn: 31, mode: AddrMode::PreIndex(off) | AddrMode::PostIndex(off), .. } => {
                let grow = i32::try_from(-off).ok()?;
                if rt == 29 { Some(StackOp::PopFrame(grow)) } else { Some(StackOp::Grow(grow)) }
            }
            Op::LdrFp { rn: 31, mode: AddrMode::PreIndex(off) | AddrMode::PostIndex(off), .. } => {
                let grow = i32::try_from(-off).ok()?;
                Some(StackOp::Grow(grow))
            }
            // Writes to frame pointer x29
            Op::Ldp { rt: 29, .. }
            | Op::Ldp { rt2: 29, .. }
            | Op::Ldr { rt: 29, .. }
            | Op::LdrLit { rt: 29, .. }
            | Op::AddImm { rd: 29, .. }
            | Op::AddShift { rd: 29, .. }
            | Op::AddExt { rd: 29, .. }
            | Op::LogImm { rd: 29, .. }
            | Op::LogShift { rd: 29, .. }
            | Op::MoveWide { rd: 29, .. }
            | Op::Bitfield { rd: 29, .. }
            | Op::CondSel { rd: 29, .. }
            | Op::Adr { rd: 29, .. }
            | Op::Adrp { rd: 29, .. } => Some(StackOp::ClobberFrame),
            _ => None,
        }
    }
}

/// Decodes an ARM64/arm64e/ELF import stub starting at `bytes[off..]` (loaded at `va + off`),
/// returning the constant memory slot address it loads and jumps to, if any.
fn match_stub(bytes: &[u8], va: u64) -> Option<u64> {
    let word = |i: usize| -> Option<u32> {
        let s = bytes.get(i * 4..i * 4 + 4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let mut i = 0usize;
    // Optional BTI / PACIBSP prefix
    if let Some(w) = word(0)
        && matches!(decode::decode(w, va).op, Op::Hint(HintKind::Bti | HintKind::Pacibsp | HintKind::Paciasp))
    {
        i = 1;
    }
    let adrp = decode::decode(word(i)?, va.wrapping_add((i * 4) as u64));
    let Op::Adrp { rd: base_reg, target: mut addr } = adrp.op else { return None };
    i += 1;
    let mut next = decode::decode(word(i)?, va.wrapping_add((i * 4) as u64));
    // Optional `add xN, xN, #off` (arm64e __auth_stubs)
    if let Op::AddImm { width: Width::W64, sub: false, set_flags: false, rd, rn, imm } = next.op
        && rd == base_reg
        && rn == base_reg
    {
        addr = addr.wrapping_add(imm);
        i += 1;
        next = decode::decode(word(i)?, va.wrapping_add((i * 4) as u64));
    }
    // `ldr xM, [xN, #off]`
    let Op::Ldr {
        size: MemSize::X64, signed: false, rt: target_reg, rn, mode: AddrMode::Offset(off), ..
    } = next.op
    else {
        return None;
    };
    if rn != base_reg {
        return None;
    }
    let slot = addr.wrapping_add(off as u64);
    i += 1;
    let after = decode::decode(word(i)?, va.wrapping_add((i * 4) as u64));
    // ELF PLT has `add x16, x16, #lo12` between `ldr x17, [x16, #off]` and `br x17`
    let br = match after.op {
        Op::AddImm { width: Width::W64, sub: false, set_flags: false, rd, rn, .. }
            if rd == base_reg && rn == base_reg =>
        {
            i += 1;
            decode::decode(word(i)?, va.wrapping_add((i * 4) as u64))
        }
        _ => after,
    };
    match br.op {
        Op::Br { rn, .. } if rn == target_reg => Some(slot),
        _ => None,
    }
}

impl Isa for Arm64 {
    type Cursor<'a> = Arm64Cursor<'a>;

    fn cursor<'a>(bytes: &'a [u8], va: u64) -> Self::Cursor<'a> {
        Arm64Cursor {
            bytes,
            va,
            pos: 0,
            instr: Inst { raw: 0, pc: va, op: Op::Invalid },
            regs: [RegVal::Unknown; 31],
            call_slot: None,
            addr_op: None,
            after_call: false,
        }
    }

    fn padding_len(bytes: &[u8]) -> usize {
        let mut off = 0usize;
        while let Some(s) = bytes.get(off..off + 4) {
            let raw = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let is_pad = raw == 0
                || raw == 0xd503_201f // NOP
                || (raw & 0xffe0_001f) == 0xd420_0000; // BRK #imm
            if !is_pad {
                break;
            }
            off += 4;
        }
        off
    }

    fn is_function_fill(_before: u8) -> bool {
        false
    }

    fn is_hotpatch_nop(_bytes: &[u8]) -> bool {
        false
    }

    fn scan_slot_jumps(bytes: &[u8], va: u64, from: usize, to: usize, found: &mut dyn FnMut(usize, u64)) {
        let mut off = (from + 3) & !3;
        let limit = to.min(bytes.len());
        while off + 12 <= limit {
            if let Some(slot) = match_stub(&bytes[off..limit], va.wrapping_add(off as u64)) {
                found(off, slot);
            }
            off += 4;
        }
    }

    fn resolve_jump<'a>(
        image: &Image,
        code: &dyn Fn(u32, u32) -> Option<(&'a [u8], u64)>,
        chain: &[ChainBlock],
        facts: &dyn Fn(u8) -> RegFact,
        check: &mut dyn TargetCheck,
    ) -> JumpProof {
        resolve_arm64_jump(image, code, chain, facts, check)
    }

    fn block_effect(bytes: &[u8], va: u64, reg: u8, _win64: bool) -> RegEffect {
        let mut effect = RegEffect::Keep;
        let mut off = 0usize;
        while let Some(s) = bytes.get(off..off + 4) {
            let pc = va.wrapping_add(off as u64);
            let raw = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let ins = decode::decode(raw, pc);
            if ins.op == Op::Invalid {
                return RegEffect::Set(RegFact::Unknown);
            }
            match ins.op {
                Op::Bl { .. } | Op::Blr { .. } => {
                    if reg <= 18 || reg == 30 {
                        effect = RegEffect::Set(RegFact::Unknown);
                    }
                }
                Op::Adr { rd, target } | Op::Adrp { rd, target } if rd == reg => {
                    effect = RegEffect::Set(RegFact::Const(target));
                }
                Op::MoveWide { op: decode::MoveWideOp::Movz, rd, imm16, shift, .. } if rd == reg => {
                    effect = RegEffect::Set(RegFact::Const(u64::from(imm16) << shift));
                }
                Op::LogImm { op: decode::LogOp::Orr, set_flags: false, rd, rn: 31, imm, .. } if rd == reg => {
                    effect = RegEffect::Set(RegFact::Const(imm));
                }
                Op::Ldr { size, signed: false, rt, .. } if rt == reg => {
                    effect = RegEffect::Set(match size {
                        MemSize::B8 => RegFact::Zext(8),
                        MemSize::H16 => RegFact::Zext(16),
                        MemSize::W32 => RegFact::Zext(32),
                        _ => RegFact::Unknown,
                    });
                }
                Op::Bitfield { op: decode::BitfieldOp::Ubfm, rd, immr: 0, imms, .. }
                    if rd == reg && imms < 63 =>
                {
                    effect = RegEffect::Set(RegFact::Zext(imms + 1));
                }
                Op::AddImm { width, rd, set_flags, .. } if rd == reg && !(set_flags && rd == 31) => {
                    effect = RegEffect::Set(if width == Width::W32 {
                        RegFact::Zext(32)
                    } else {
                        RegFact::Unknown
                    });
                }
                Op::AddShift { width, rd, .. }
                | Op::AddExt { width, rd, .. }
                | Op::AddCarry { width, rd, .. }
                | Op::LogShift { width, rd, .. }
                | Op::MoveWide { width, rd, .. }
                | Op::Bitfield { width, rd, .. }
                | Op::Extr { width, rd, .. }
                | Op::CondSel { width, rd, .. }
                | Op::Dp2 { width, rd, .. }
                | Op::Dp1 { width, rd, .. }
                | Op::Mul { width, rd, .. }
                | Op::FpToInt { int_width: width, rd, .. }
                | Op::FmovToGpr { width, rd, .. }
                | Op::VecUmov { width, rd, .. }
                    if rd == reg =>
                {
                    effect = RegEffect::Set(if width == Width::W32 {
                        RegFact::Zext(32)
                    } else {
                        RegFact::Unknown
                    });
                }
                Op::LogImm { width, rd, set_flags, .. } if rd == reg && !(set_flags && rd == 31) => {
                    effect = RegEffect::Set(if width == Width::W32 {
                        RegFact::Zext(32)
                    } else {
                        RegFact::Unknown
                    });
                }
                Op::Ldr { rt, .. }
                | Op::LdrLit { rt, .. }
                | Op::Ldar { rt, .. }
                | Op::Ldxr { rt, .. }
                | Op::Mrs { rt, .. }
                | Op::Atomic { rt, .. }
                    if rt == reg =>
                {
                    effect = RegEffect::Set(RegFact::Unknown);
                }
                Op::Ldp { rt, rt2, .. } | Op::Ldxp { rt, rt2, .. } if rt == reg || rt2 == reg => {
                    effect = RegEffect::Set(RegFact::Unknown);
                }
                Op::Stxr { rs, .. } | Op::Stxp { rs, .. } | Op::Cas { rs, .. } if rs == reg => {
                    effect = RegEffect::Set(RegFact::Unknown);
                }
                _ => {}
            }
            off += 4;
        }
        effect
    }

    fn unwind_depth(_image: &Image, _hint: &FuncHint) -> Option<(u32, i32)> {
        None
    }

    fn thunk_shape(bytes: &[u8], va: u64) -> Option<Thunk> {
        if bytes.len() == 4 {
            let raw = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if let Op::B { target } = decode::decode(raw, va).op {
                return Some(Thunk::Jump { target: Va(target) });
            }
        }
        None
    }
}

/// Abstract value for AArch64 switch jump-table recovery over a straight-line chain of blocks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sym {
    Unknown,
    /// Constant address or integer.
    Const(u64),
    /// Value of register `r` (at chain entry or after an untracked op).
    Reg(u8),
    /// Loaded table entry: `table[index]` where `index` had optional proven upper bound `bound`.
    Entry {
        table_va: u64,
        load_va: u64,
        bound: Option<u64>,
        size: u8,
        signed: bool,
        shift: u8,
    },
    /// `base + (entry << shift)`.
    Target {
        table_va: u64,
        load_va: u64,
        bound: Option<u64>,
        size: u8,
        signed: bool,
        shift: u8,
        base: u64,
    },
}

fn resolve_arm64_jump<'a>(
    image: &Image,
    code: &dyn Fn(u32, u32) -> Option<(&'a [u8], u64)>,
    chain: &[ChainBlock],
    facts: &dyn Fn(u8) -> RegFact,
    check: &mut dyn TargetCheck,
) -> JumpProof {
    let unresolved = |table_like: bool, settled: bool| JumpProof::Unresolved {
        table_like,
        needs: 0,
        settled,
        pointer: false,
    };

    let mut regs = [Sym::Unknown; 31];
    for r in 0..31u8 {
        regs[r as usize] = match facts(r) {
            RegFact::Const(c) => Sym::Const(c),
            _ => Sym::Reg(r),
        };
    }
    // Upper bound on index register `r` proven by `cmp r, #N; b.hi/b.hs/b.ls/...` along the chain.
    let mut upper_bound: [Option<u64>; 31] = [None; 31];
    // Last `cmp rn, #imm` in the current block: `(rn, imm)`.
    let mut last_cmp: Option<(u8, u64)> = None;
    let mut branch_reg: Option<u8> = None;

    for (bi, blk) in chain.iter().enumerate() {
        let Some((bytes, va)) = code(blk.start, blk.end) else {
            return unresolved(false, true);
        };
        let is_last = bi + 1 == chain.len();
        let mut off = 0usize;
        while let Some(s) = bytes.get(off..off + 4) {
            let pc = va.wrapping_add(off as u64);
            let raw = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let ins = decode::decode(raw, pc);
            off += 4;
            match ins.op {
                Op::Adr { rd, target } | Op::Adrp { rd, target } if rd < 31 => {
                    regs[rd as usize] = Sym::Const(target);
                }
                Op::AddImm { width: Width::W64, sub, set_flags: false, rd, rn, imm }
                    if rd < 31 && rn < 31 =>
                {
                    regs[rd as usize] = match regs[rn as usize] {
                        Sym::Const(base) => {
                            Sym::Const(if sub { base.wrapping_sub(imm) } else { base.wrapping_add(imm) })
                        }
                        _ => Sym::Reg(rd),
                    };
                }
                Op::AddImm { sub: true, set_flags: true, rd, rn, imm, .. } if rn < 31 => {
                    // `cmp rn, #imm` (or `subs rd, rn, #imm`)
                    last_cmp = Some((rn, imm));
                    if rd < 31 {
                        regs[rd as usize] = Sym::Reg(rd);
                    }
                }
                Op::AddImm { set_flags: true, .. }
                | Op::AddShift { set_flags: true, .. }
                | Op::AddExt { set_flags: true, .. }
                | Op::LogImm { set_flags: true, .. }
                | Op::LogShift { set_flags: true, .. } => {
                    last_cmp = None;
                }
                Op::MoveWide { op: decode::MoveWideOp::Movz, rd, imm16, shift, .. } if rd < 31 => {
                    regs[rd as usize] = Sym::Const(u64::from(imm16) << shift);
                }
                Op::LogShift {
                    op: decode::LogOp::Orr,
                    invert: false,
                    set_flags: false,
                    rd,
                    rn: 31,
                    rm,
                    shift: ShiftKind::Lsl,
                    amount: 0,
                    ..
                } if rd < 31 && rm < 31 => {
                    regs[rd as usize] = regs[rm as usize];
                    upper_bound[rd as usize] = upper_bound[rm as usize];
                }
                // Bitfield `ubfx`/`uxtw`/`lsl` preserving bounds or shifting table entry
                Op::Bitfield { op: decode::BitfieldOp::Ubfm, rd, rn, immr, imms, .. }
                    if rd < 31 && rn < 31 =>
                {
                    if immr == 0 && (imms == 7 || imms == 15 || imms == 31) {
                        let mask_bound = (1u64 << (imms + 1)) - 1;
                        regs[rd as usize] = regs[rn as usize];
                        upper_bound[rd as usize] =
                            Some(upper_bound[rn as usize].map_or(mask_bound, |b| b.min(mask_bound)));
                    } else {
                        regs[rd as usize] = Sym::Reg(rd);
                        upper_bound[rd as usize] = None;
                    }
                }
                // Table load: `ldr[b|h|sb|sh|sw|x] rt, [rn, rm, extend #shift]`
                Op::Ldr { size, signed, rt, rn, mode: AddrMode::RegOffset { rm, shift, .. }, .. }
                    if rt < 31 && rn < 31 && rm < 31 =>
                {
                    let expected_shift = size.scale();
                    if let Sym::Const(table_va) = regs[rn as usize]
                        && (shift == expected_shift || size == MemSize::B8)
                    {
                        let bound = upper_bound[rm as usize].or_else(|| match regs[rm as usize] {
                            Sym::Reg(orig) => upper_bound[orig as usize],
                            _ => None,
                        });
                        regs[rt as usize] = Sym::Entry {
                            table_va,
                            load_va: pc,
                            bound,
                            size: size.bytes() as u8,
                            signed,
                            shift: 0,
                        };
                    } else {
                        regs[rt as usize] = Sym::Reg(rt);
                    }
                    upper_bound[rt as usize] = None;
                }
                // Constant slot load: `ldr rt, [rn, #off]` where rn is constant
                Op::Ldr {
                    size: MemSize::X64, signed: false, rt, rn, mode: AddrMode::Offset(off), ..
                } if rt < 31 && rn < 31 => {
                    if let Sym::Const(base) = regs[rn as usize] {
                        let slot = base.wrapping_add(off as u64);
                        if image.mapping_at(slot).is_some_and(|m| !m.perm.writable())
                            && let Bytes::Mapped(b) = image.bytes_at(slot, 8)
                        {
                            let target = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                            regs[rt as usize] = Sym::Const(target);
                        } else {
                            regs[rt as usize] = Sym::Reg(rt);
                        }
                    } else {
                        regs[rt as usize] = Sym::Reg(rt);
                    }
                    upper_bound[rt as usize] = None;
                }
                // `add rd, rn, rm [, lsl #sh]` -> target = base + (entry << sh)
                Op::AddShift {
                    width: Width::W64,
                    sub: false,
                    set_flags: false,
                    rd,
                    rn,
                    rm,
                    shift: ShiftKind::Lsl,
                    amount,
                } if rd < 31 && rn < 31 && rm < 31 => {
                    let combined = match (regs[rn as usize], regs[rm as usize]) {
                        (Sym::Const(base), Sym::Entry { table_va, load_va, bound, size, signed, shift }) => {
                            Some(Sym::Target {
                                table_va,
                                load_va,
                                bound,
                                size,
                                signed,
                                shift: shift.saturating_add(amount),
                                base,
                            })
                        }
                        (Sym::Entry { table_va, load_va, bound, size, signed, shift }, Sym::Const(base))
                            if amount == 0 =>
                        {
                            Some(Sym::Target { table_va, load_va, bound, size, signed, shift, base })
                        }
                        _ => None,
                    };
                    regs[rd as usize] = combined.unwrap_or(Sym::Reg(rd));
                    upper_bound[rd as usize] = None;
                }
                Op::AddExt { width: Width::W64, sub: false, set_flags: false, rd, rn, rm, shift, .. }
                    if rd < 31 && rn < 31 && rm < 31 =>
                {
                    let combined = match (regs[rn as usize], regs[rm as usize]) {
                        (
                            Sym::Const(base),
                            Sym::Entry { table_va, load_va, bound, size, signed, shift: s0 },
                        ) => Some(Sym::Target {
                            table_va,
                            load_va,
                            bound,
                            size,
                            signed,
                            shift: s0.saturating_add(shift),
                            base,
                        }),
                        _ => None,
                    };
                    regs[rd as usize] = combined.unwrap_or(Sym::Reg(rd));
                    upper_bound[rd as usize] = None;
                }
                // Spectre-v1 / bounds-clamp pattern: `cmp xN, #imm; csel xD, xN, xzr, ls/lo`
                Op::CondSel { op: decode::CondSelOp::Csel, rd, rn, rm: 31, cond, .. }
                    if rd < 31 && rn < 31 =>
                {
                    regs[rd as usize] = regs[rn as usize];
                    let clamped = last_cmp.filter(|&(c_rn, _)| c_rn == rn).and_then(|(_, imm)| match cond {
                        Cond::Ls => imm.checked_add(1),
                        Cond::Cc => Some(imm),
                        _ => None,
                    });
                    upper_bound[rd as usize] = match (upper_bound[rn as usize], clamped) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                }
                // Branch bounds check at block end
                Op::BCond { cond, .. } if !is_last => {
                    if let Some((rn, imm)) = last_cmp {
                        let effective = match blk.exit {
                            ChainExit::Taken => cond,
                            ChainExit::NotTaken => cond.invert(),
                            ChainExit::Plain => Cond::Al,
                        };
                        let bound = match effective {
                            // `rn <=_u imm` -> at most `imm + 1` entries (`0..=imm`)
                            Cond::Ls => imm.checked_add(1),
                            // `rn <_u imm` -> at most `imm` entries (`0..imm`)
                            Cond::Cc => Some(imm),
                            _ => None,
                        };
                        if let Some(count) = bound {
                            let cur = upper_bound[rn as usize];
                            upper_bound[rn as usize] = Some(cur.map_or(count, |c| c.min(count)));
                        }
                    }
                }
                Op::Br { rn, .. } if is_last => {
                    branch_reg = Some(rn);
                }
                Op::Bl { .. } | Op::Blr { .. } => {
                    for r in 0..=18 {
                        regs[r] = Sym::Reg(r as u8);
                        upper_bound[r] = None;
                    }
                    last_cmp = None;
                }
                _ => {
                    // Conservatively clear any destination register we didn't model above.
                    if let Some(d) = dest_gpr(ins.op)
                        && d < 31
                    {
                        regs[d as usize] = Sym::Reg(d);
                        upper_bound[d as usize] = None;
                    }
                }
            }
        }
    }

    let Some(br_reg) = branch_reg else {
        return unresolved(false, true);
    };
    if br_reg >= 31 {
        return unresolved(false, true);
    }

    match regs[br_reg as usize] {
        Sym::Const(target) if check.plausible_target(target, false) => JumpProof::Constant(target),
        Sym::Entry { table_va, load_va, bound, size: 8, signed: false, shift: 0 } => {
            read_table(image, table_va, load_va, EntryEncoding::absolute(8), bound, check)
        }
        Sym::Target { table_va, load_va, bound, size, signed, shift, base } => {
            let entry = EntryEncoding { size, signed, shift, base: Va(base) };
            read_table(image, table_va, load_va, entry, bound, check)
        }
        _ => unresolved(false, true),
    }
}

fn read_table(
    image: &Image,
    table_va: u64,
    load_va: u64,
    entry: EntryEncoding,
    proven_count: Option<u64>,
    check: &mut dyn TargetCheck,
) -> JumpProof {
    const MAX_TABLE: usize = 4096;
    if image.mapping_at(table_va).is_none_or(|m| m.perm.writable()) {
        return JumpProof::Unresolved { table_like: true, needs: 0, settled: true, pointer: false };
    }
    let (limit, truncated) = match proven_count {
        Some(n) if n > 0 && n <= MAX_TABLE as u64 => (n as usize, false),
        None if check.unproven_tables() => {
            let cap = check
                .next_table(table_va)
                .map(|next| next.saturating_sub(table_va) / u64::from(entry.size))
                .unwrap_or(MAX_TABLE as u64)
                .min(MAX_TABLE as u64) as usize;
            (cap, true)
        }
        _ => return JumpProof::Unresolved { table_like: true, needs: 0, settled: true, pointer: false },
    };
    let mut targets = Vec::with_capacity(limit.min(64));
    for i in 0..limit {
        let addr = table_va.wrapping_add(i as u64 * u64::from(entry.size));
        let Bytes::Mapped(bytes) = image.bytes_at(addr, u64::from(entry.size)) else {
            if truncated {
                break;
            }
            return JumpProof::Unresolved { table_like: true, needs: 0, settled: true, pointer: false };
        };
        let mut raw = 0u64;
        for (bi, &b) in bytes.iter().enumerate() {
            raw |= u64::from(b) << (bi * 8);
        }
        let target = entry.decode(raw).0;
        if !check.plausible_target(target, truncated) {
            if truncated {
                break;
            }
            return JumpProof::Unresolved { table_like: true, needs: 0, settled: true, pointer: false };
        }
        targets.push(target);
    }
    if targets.len() < 2 {
        return JumpProof::Unresolved { table_like: true, needs: 0, settled: true, pointer: false };
    }
    let byte_len = targets.len() as u64 * u64::from(entry.size);
    JumpProof::Table(TableProof {
        table_va,
        entry,
        load_va,
        targets,
        truncated,
        extent: [(table_va, byte_len), (0, 0)],
        needs: 0,
    })
}

fn dest_gpr(op: Op) -> Option<u8> {
    match op {
        Op::Adr { rd, .. }
        | Op::Adrp { rd, .. }
        | Op::AddImm { rd, .. }
        | Op::AddShift { rd, .. }
        | Op::AddExt { rd, .. }
        | Op::AddCarry { rd, .. }
        | Op::LogImm { rd, .. }
        | Op::LogShift { rd, .. }
        | Op::MoveWide { rd, .. }
        | Op::Bitfield { rd, .. }
        | Op::Extr { rd, .. }
        | Op::CondSel { rd, .. }
        | Op::Dp2 { rd, .. }
        | Op::Dp1 { rd, .. }
        | Op::Mul { rd, .. }
        | Op::FpToInt { rd, .. }
        | Op::FmovToGpr { rd, .. }
        | Op::VecUmov { rd, .. } => Some(rd),
        Op::LdrLit { rt, .. }
        | Op::Ldr { rt, .. }
        | Op::Ldar { rt, .. }
        | Op::Ldxr { rt, .. }
        | Op::Atomic { rt, .. }
        | Op::Mrs { rt, .. } => Some(rt),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(insns: &[u32]) -> Vec<u8> {
        insns.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn classifies_arm64_control_flow() {
        // nop; bl +0x10; b -0x4; b.eq +0x8; cbz x0, +0x8; ret; retab; br x16; blr x8; brk #1
        let code = words(&[
            0xd503_201f,
            0x9400_0004,
            0x17ff_ffff,
            0x5400_0040,
            0xb400_0040,
            0xd65f_03c0,
            0xd65f_0fff,
            0xd61f_0200,
            0xd63f_0100,
            0xd420_0020,
        ]);
        let mut c = Arm64::cursor(&code, 0x1000);
        let mut got = Vec::new();
        for _ in 0..10 {
            let s = c.step();
            got.push((s.len, s.flow));
        }
        assert_eq!(
            got,
            [
                (4, Flow::Next),
                (4, Flow::Call(0x1014)),
                (4, Flow::Jump(0x1004)),
                (4, Flow::CondJump(0x1014)),
                (4, Flow::CondJump(0x1018)),
                (4, Flow::Return),
                (4, Flow::Return),
                (4, Flow::JumpIndirect),
                (4, Flow::CallIndirect),
                (4, Flow::Trap(Trap::Break)),
            ]
        );
    }

    #[test]
    fn matches_macho_arm64_and_arm64e_stubs() {
        // Classic arm64 stub: adrp x16, +3 pages; ldr x16, [x16, #0x18]; br x16
        let stub = words(&[0x9000_0010 | (3 << 29), 0xf940_0210 | (3 << 10), 0xd61f_0200]);
        assert_eq!(match_stub(&stub, 0x1_0000_1ff4), Some(0x1_0000_4018));

        // arm64e auth stub: adrp x17, +1 page; add x17, x17, #0x28; ldr x16, [x17]; braa x16, x17
        let auth_stub =
            words(&[0x9000_0011 | (1 << 29), 0x9100_0231 | (0x28 << 10), 0xf940_0230, 0xd71f_0a11]);
        assert_eq!(match_stub(&auth_stub, 0x1_0000_2000), Some(0x1_0000_3028));
    }
}
