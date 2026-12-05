//! Proof of what an x86-64 indirect jump does, from the straight-line chain of blocks that leads
//! to it.
//!
//! The chain is replayed forward over a small symbolic domain: 64-bit values built from opaque
//! symbols, constants, zero/sign extensions, sums, shifts and memory loads. Conditional jumps on
//! the chain add upper bounds to the value they compared. At the jump the target must have one of
//! the shapes below; otherwise nothing is claimed.
//!
//! - `[T + i*8]`: 8-byte absolute entries.
//! - `B + ext(load_n[T + i*n])`: n-byte entries relative to a constant `B` (gcc/clang PIC tables
//!   with `B == T`, MSVC image-relative tables with `B` the image base).
//! - either of them with `i = zext(load_k[T2 + j*k])`, k = 1 or 2: a two-level table.
//!
//! The index (`i`, or `j` for a two-level table) needs an unsigned upper bound: from a compare
//! and conditional jump on the chain, from a mask, or from a zero extension. The table bytes
//! must be file-backed and not writable.

use fd_core::{EntryEncoding, Va};
use fd_image::{Abi, Bytes, Image, SectionKind};
use iced_x86::{
    ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register,
};

use crate::isa::{ChainBlock, ChainExit, JumpProof, RegFact, TableProof, TargetCheck};
use crate::x86::{call_preserves, gpr_number, written_fact};

/// Largest table accepted. Above it the jump stays unresolved.
const MAX_ENTRIES: u64 = 1 << 16;
/// Most entries read from a table whose selector has no bound at all, and fewest entries such
/// a table must have to be believed.
const MAX_UNPROVEN_ENTRIES: u64 = 1024;
const MIN_UNPROVEN_ENTRIES: usize = 3;
/// Nodes one replay may create before every new value degrades to a symbol.
const MAX_NODES: usize = 4096;

type V = u16;
/// An address read as "entry `index` of the table at a constant address": `(table, index, log2
/// of the entry distance)`.
type TableView = (u64, V, u8);
/// The value of a memory operand's address, and its table view when it has one.
type Address = (V, Option<TableView>);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Node {
    /// An unknown value; `Sym(n)` nodes are all different.
    Sym(u16),
    Const(u64),
    /// The low `bits` of the value, zero-extended.
    ZExt(u8, V),
    /// The low `bits` of the value, sign-extended.
    SExt(u8, V),
    /// Value plus a non-zero constant.
    Add(V, u64),
    Sum(V, V),
    Shl(V, u8),
    /// The `size` bytes at address `addr`, zero-extended, read by the instruction at `va`.
    /// `view` is the address read as "entry `index` of the table at a constant address, entries
    /// `1 << shift` bytes apart", when the memory operand has that form.
    Load {
        addr: V,
        size: u8,
        va: u64,
        serial: u16,
        view: Option<(u64, V, u8)>,
    },
}

/// A constant plus up to two shifted terms.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct Affine {
    c: u64,
    terms: [(V, u8); 2],
    len: u8,
}

impl Affine {
    fn terms(&self) -> &[(V, u8)] {
        &self.terms[..usize::from(self.len)]
    }
}

struct Slot {
    addr: Affine,
    size: u8,
    value: V,
}

#[derive(Clone, Copy)]
struct Fact {
    value: V,
    max: u64,
    /// Established by a compare-and-branch on the chain (not by a mask).
    guard: bool,
}

struct Machine<'f> {
    nodes: Vec<Node>,
    /// Current value of each general register; `NO_VALUE` until first read or written.
    regs: [V; 16],
    /// The symbol standing for a register's value at the chain start, if it was read.
    initial: [V; 16],
    facts: Vec<Fact>,
    slots: Vec<Slot>,
    /// `(lhs, rhs, width)` of the compare that set the current flags.
    flags: Option<(V, u64, u32)>,
    serial: u16,
    /// The node arena filled up: values are no longer distinguishable and nothing is proven.
    overflow: bool,
    info: InstructionInfoFactory,
    reg_facts: &'f dyn Fn(u8) -> RegFact,
    win64: bool,
    /// What calls on the chain returned in `rax` (code pointers a switch never jumps through).
    returned: Vec<V>,
}

const NO_VALUE: V = V::MAX;

fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1 << bits) - 1 }
}

impl Machine<'_> {
    fn node(&self, v: V) -> Node {
        self.nodes.get(usize::from(v)).copied().unwrap_or(Node::Sym(u16::MAX))
    }

    fn fresh(&mut self) -> V {
        self.serial = self.serial.wrapping_add(1);
        self.push(Node::Sym(self.serial))
    }

    fn push(&mut self, node: Node) -> V {
        if self.nodes.len() >= MAX_NODES {
            self.overflow = true;
            return 0;
        }
        self.nodes.push(node);
        (self.nodes.len() - 1) as V
    }

    /// The node equal to `node`, creating it if needed. Equal structure means equal value.
    fn intern(&mut self, node: Node) -> V {
        match self.nodes.iter().position(|n| *n == node) {
            Some(at) => at as V,
            None => self.push(node),
        }
    }

    fn constant(&mut self, c: u64) -> V {
        self.intern(Node::Const(c))
    }

    fn zext(&mut self, bits: u32, v: V) -> V {
        if bits >= 64 {
            return v;
        }
        match self.node(v) {
            Node::Const(c) => self.constant(c & mask(bits)),
            Node::ZExt(inner, _) if u32::from(inner) <= bits => v,
            Node::ZExt(_, x) => self.zext(bits, x),
            // The low bits of a sign extension are those of its source (`movsxd r10, r8d`, then
            // `cmp r10d, 15`: the compared value is `r8d`).
            Node::SExt(inner, x) if u32::from(inner) >= bits => self.zext(bits, x),
            Node::Load { size, .. } if u32::from(size) * 8 <= bits => v,
            _ => self.intern(Node::ZExt(bits as u8, v)),
        }
    }

    fn sext(&mut self, bits: u32, v: V) -> V {
        if bits >= 64 {
            return v;
        }
        match self.node(v) {
            Node::Const(c) => {
                let unused = 64 - bits;
                self.constant(((c << unused) as i64 >> unused) as u64)
            }
            // A value zero-extended from fewer bits is not negative at this width.
            Node::ZExt(inner, _) if u32::from(inner) < bits => v,
            Node::Load { size, .. } if u32::from(size) * 8 < bits => v,
            _ => self.intern(Node::SExt(bits as u8, v)),
        }
    }

    fn add_const(&mut self, v: V, c: u64) -> V {
        if c == 0 {
            return v;
        }
        match self.node(v) {
            Node::Const(k) => self.constant(k.wrapping_add(c)),
            Node::Add(x, k) => self.add_const(x, k.wrapping_add(c)),
            _ => self.intern(Node::Add(v, c)),
        }
    }

    fn add(&mut self, a: V, b: V) -> V {
        match (self.node(a), self.node(b)) {
            (Node::Const(c), _) => self.add_const(b, c),
            (_, Node::Const(c)) => self.add_const(a, c),
            (Node::Add(x, c), _) => {
                let sum = self.add(x, b);
                self.add_const(sum, c)
            }
            (_, Node::Add(y, c)) => {
                let sum = self.add(a, y);
                self.add_const(sum, c)
            }
            _ => self.intern(Node::Sum(a.min(b), a.max(b))),
        }
    }

    fn shl(&mut self, v: V, n: u32) -> V {
        if n == 0 {
            return v;
        }
        if n >= 64 {
            return self.constant(0);
        }
        match self.node(v) {
            Node::Const(c) => self.constant(c << n),
            Node::Add(x, c) => {
                let shifted = self.shl(x, n);
                self.add_const(shifted, c << n)
            }
            Node::Shl(x, m) => self.shl(x, n + u32::from(m)),
            _ => self.intern(Node::Shl(v, n as u8)),
        }
    }

    /// `v` as a constant plus shifted terms, when it has at most two terms.
    fn affine(&self, v: V) -> Option<Affine> {
        fn walk(m: &Machine<'_>, v: V, shift: u32, out: &mut Affine) -> bool {
            match m.node(v) {
                Node::Const(c) => out.c = out.c.wrapping_add(c.checked_shl(shift).unwrap_or(0)),
                Node::Add(x, c) => {
                    out.c = out.c.wrapping_add(c.checked_shl(shift).unwrap_or(0));
                    return walk(m, x, shift, out);
                }
                Node::Sum(a, b) => return walk(m, a, shift, out) && walk(m, b, shift, out),
                Node::Shl(x, n) => return walk(m, x, shift + u32::from(n), out),
                _ => {
                    if out.len == 2 || shift >= 64 {
                        return false;
                    }
                    out.terms[usize::from(out.len)] = (v, shift as u8);
                    out.len += 1;
                }
            }
            true
        }
        let mut out = Affine::default();
        if !walk(self, v, 0, &mut out) {
            return None;
        }
        let len = usize::from(out.len);
        out.terms[..len].sort_unstable();
        Some(out)
    }

    /// The proven unsigned maximum of `v`, and whether a guard on the chain established it. A
    /// bound carried through an extension, an addition or a shift from a guarded value is
    /// guarded too (`cmp ecx, 29; ja default; movsxd rax, ecx`: the guard bounds `rax`).
    fn bound(&self, v: V) -> Option<(u64, bool)> {
        let structural = match self.node(v) {
            Node::Const(c) => Some((c, false)),
            Node::ZExt(bits, x) => {
                let cap = mask(u32::from(bits));
                Some(self.bound(x).filter(|&(m, _)| m <= cap).unwrap_or((cap, false)))
            }
            Node::SExt(bits, x) => {
                // Not negative at `bits` wide: the extension changes nothing.
                self.bound(x).filter(|&(m, _)| m <= mask(u32::from(bits) - 1))
            }
            Node::Load { size, .. } if size < 8 => Some((mask(u32::from(size) * 8), false)),
            Node::Add(x, c) if c < 1 << 63 => self.bound(x).and_then(|(m, g)| Some((m.checked_add(c)?, g))),
            Node::Shl(x, n) => {
                self.bound(x).and_then(|(m, g)| Some((m.checked_mul(1u64.checked_shl(u32::from(n))?)?, g)))
            }
            _ => None,
        };
        let fact = self.facts.iter().filter(|f| f.value == v).min_by_key(|f| (f.max, !f.guard));
        match (structural, fact) {
            (Some((s, _)), Some(f)) if f.max < s => Some((f.max, f.guard)),
            (Some((s, g)), Some(f)) if f.max == s => Some((s, g || f.guard)),
            (Some(s), _) => Some(s),
            (None, Some(f)) => Some((f.max, f.guard)),
            (None, None) => None,
        }
    }

    fn reg(&mut self, number: u8) -> V {
        let slot = usize::from(number & 15);
        if self.regs[slot] == NO_VALUE {
            let symbol = self.fresh();
            self.initial[slot] = symbol;
            self.regs[slot] = match (self.reg_facts)(number) {
                RegFact::Const(c) => self.constant(c),
                RegFact::Zext(bits) => self.zext(u32::from(bits), symbol),
                RegFact::Unknown => symbol,
            };
        }
        self.regs[slot]
    }

    fn read(&mut self, register: Register) -> V {
        let Some(number) = gpr_number(register) else { return self.fresh() };
        let high_byte = matches!(register, Register::AH | Register::BH | Register::CH | Register::DH);
        if high_byte {
            return self.fresh();
        }
        let full = self.reg(number);
        self.zext(register.size() as u32 * 8, full)
    }

    fn write(&mut self, register: Register, value: V) {
        let Some(number) = gpr_number(register) else { return };
        self.regs[usize::from(number)] = match register.size() {
            8 => value,
            4 => self.zext(32, value),
            // A write of 8 or 16 bits keeps the rest of the register: not modelled.
            _ => self.fresh(),
        };
    }

    fn kill(&mut self, number: u8) {
        self.regs[usize::from(number & 15)] = self.fresh();
    }

    /// The address of the instruction's memory operand, and that address as an entry of a table
    /// at a constant address (see [`Node::Load`]).
    fn address(&mut self, instr: &Instruction) -> Option<Address> {
        if matches!(instr.segment_prefix(), Register::FS | Register::GS) {
            return None;
        }
        if instr.is_ip_rel_memory_operand() {
            return Some((self.constant(instr.ip_rel_memory_address()), None));
        }
        let (base, index) = (instr.memory_base(), instr.memory_index());
        let displacement = instr.memory_displacement64();
        let shift = instr.memory_index_scale().trailing_zeros();
        let mut sum = self.constant(displacement);
        let mut values = [None, None];
        for (slot, (register, shift)) in [(base, 0), (index, shift)].into_iter().enumerate() {
            if register == Register::None {
                continue;
            }
            if !register.is_gpr() {
                return None;
            }
            let value = self.read(register);
            values[slot] = Some((value, register.size() == 8));
            let scaled = self.shl(value, shift);
            sum = self.add(sum, scaled);
        }
        if values.iter().flatten().any(|&(_, wide)| !wide) {
            // 32-bit addressing: the sum wraps at 32 bits; no table is recognised.
            return Some((self.zext(32, sum), None));
        }
        let constant = |m: &Self, v: V| match m.node(v) {
            Node::Const(c) => Some(c),
            _ => None,
        };
        // An index in the base register: `[idx*4 + table]` computed beforehand, or a byte table.
        let unscaled = |m: &Self, table: u64, v: V| match m.node(v) {
            Node::Shl(inner, by) => (table, inner, by),
            _ => (table, v, 0),
        };
        let view = match (values[0], values[1]) {
            (None, Some((index, _))) => Some((displacement, index, shift as u8)),
            (Some((base, _)), Some((index, _))) => match (constant(self, base), constant(self, index)) {
                (Some(table), _) => Some((table.wrapping_add(displacement), index, shift as u8)),
                (None, Some(table)) if shift == 0 => {
                    Some(unscaled(self, table.wrapping_add(displacement), base))
                }
                _ => None,
            },
            (Some((base, _)), None) if constant(self, base).is_none() => {
                Some(unscaled(self, displacement, base))
            }
            _ => None,
        };
        Some((sum, view))
    }

    fn load(&mut self, address: Option<Address>, size: usize, va: u64) -> V {
        let (Some((addr, view)), 1 | 2 | 4 | 8) = (address, size) else { return self.fresh() };
        let Some(affine) = self.affine(addr) else { return self.fresh() };
        if let Some(slot) = self.slots.iter().find(|s| s.addr == affine && usize::from(s.size) == size) {
            return slot.value;
        }
        self.serial = self.serial.wrapping_add(1);
        let value = self.push(Node::Load { addr, size: size as u8, va, serial: self.serial, view });
        // Remember it, so that reading the same location again gives the same value until
        // something may have written there.
        self.slots.push(Slot { addr: affine, size: size as u8, value });
        value
    }

    fn store(&mut self, addr: Option<V>, size: usize, value: V) {
        let Some(affine) = addr.and_then(|a| self.affine(a)) else {
            self.slots.clear();
            return;
        };
        // Two locations are known to be distinct when they differ by a constant, or (premise P6,
        // applied without an escape check) when one is a frame slot at a constant offset from the
        // stack pointer and the other is addressed without the stack pointer.
        let sp = self.initial[4];
        let frame_slot = |a: &Affine| sp != NO_VALUE && a.terms() == [(sp, 0)];
        let uses_sp = |a: &Affine| a.terms().iter().any(|&(term, _)| term == sp);
        self.slots.retain(|s| {
            let apart = s.addr.terms() == affine.terms() && {
                let distance = s.addr.c.wrapping_sub(affine.c) as i64;
                distance >= size as i64 || -distance >= i64::from(s.size)
            };
            apart || (frame_slot(&affine) && !uses_sp(&s.addr)) || (frame_slot(&s.addr) && !uses_sp(&affine))
        });
        if matches!(size, 1 | 2 | 4 | 8) {
            let value = self.zext(size as u32 * 8, value);
            self.slots.push(Slot { addr: affine, size: size as u8, value });
        }
    }

    /// The value of operand `op`, read at the instruction's operand width.
    fn operand(&mut self, instr: &Instruction, op: u32) -> V {
        match instr.op_kind(op) {
            OpKind::Register => self.read(instr.op_register(op)),
            OpKind::Memory => {
                let addr = self.address(instr);
                self.load(addr, instr.memory_size().size(), instr.ip())
            }
            OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64 => self.constant(instr.immediate(op)),
            _ => self.fresh(),
        }
    }

    /// Width in bits of operand 0.
    fn width(&self, instr: &Instruction) -> u32 {
        match instr.op0_kind() {
            OpKind::Register => instr.op0_register().size() as u32 * 8,
            OpKind::Memory => instr.memory_size().size() as u32 * 8,
            _ => 64,
        }
    }

    /// Stores `value` into operand 0 (a register or memory).
    fn assign(&mut self, instr: &Instruction, value: V) {
        match instr.op0_kind() {
            OpKind::Register => self.write(instr.op0_register(), value),
            OpKind::Memory => {
                let addr = self.address(instr).map(|(addr, _)| addr);
                self.store(addr, instr.memory_size().size(), value);
            }
            _ => {}
        }
    }

    fn step(&mut self, instr: &Instruction) {
        use Mnemonic as M;
        let dest_reg = instr.op0_kind() == OpKind::Register && gpr_number(instr.op0_register()).is_some();
        match instr.mnemonic() {
            M::Nop | M::Endbr64 | M::Prefetch | M::Prefetchw | M::Prefetcht0 | M::Prefetchnta => {}
            M::Mov if instr.op_count() == 2 && (dest_reg || instr.op0_kind() == OpKind::Memory) => {
                let value = self.operand(instr, 1);
                self.assign(instr, value);
            }
            M::Movzx | M::Movsx | M::Movsxd if dest_reg => {
                let bits = match instr.op1_kind() {
                    OpKind::Register => instr.op1_register().size() as u32 * 8,
                    _ => instr.memory_size().size() as u32 * 8,
                };
                let source = self.operand(instr, 1);
                let value = if instr.mnemonic() == M::Movzx {
                    self.zext(bits, source)
                } else {
                    self.sext(bits, source)
                };
                self.write(instr.op0_register(), value);
            }
            M::Lea if dest_reg => {
                let value = match self.address(instr) {
                    Some((address, _)) => address,
                    None => self.fresh(),
                };
                self.write(instr.op0_register(), value);
            }
            M::Add | M::Sub | M::Cmp if dest_reg || (instr.mnemonic() == M::Cmp && instr.op_count() == 2) => {
                let width = self.width(instr);
                let left = self.operand(instr, 0);
                let right = self.operand(instr, 1);
                let constant = match self.node(right) {
                    Node::Const(c) => Some(c & mask(width)),
                    _ => None,
                };
                self.flags = match (instr.mnemonic(), constant) {
                    (M::Cmp | M::Sub, Some(c)) => Some((left, c, width)),
                    _ => None,
                };
                let result = match (instr.mnemonic(), constant) {
                    (M::Cmp, _) => return,
                    (M::Add, _) => self.add(left, right),
                    (_, Some(c)) => self.add_const(left, c.wrapping_neg()),
                    (_, None) => self.fresh(),
                };
                let result = self.zext(width, result);
                self.write(instr.op0_register(), result);
            }
            M::And if dest_reg && is_immediate(instr.op1_kind()) => {
                let width = self.width(instr);
                let keep = instr.immediate(1) & mask(width);
                let source = self.read(instr.op0_register());
                let value = if keep & keep.wrapping_add(1) == 0 {
                    // A low-bit mask is a zero extension.
                    self.zext(keep.count_ones(), source)
                } else {
                    let value = self.fresh();
                    self.facts.push(Fact { value, max: keep, guard: false });
                    value
                };
                self.flags = None;
                self.write(instr.op0_register(), value);
            }
            M::Shl if dest_reg && is_immediate(instr.op1_kind()) => {
                let width = self.width(instr);
                let source = self.read(instr.op0_register());
                let shifted = self.shl(source, instr.immediate(1) as u32 & (width - 1).max(31));
                let value = self.zext(width, shifted);
                self.flags = None;
                self.write(instr.op0_register(), value);
            }
            M::Shr if dest_reg && is_immediate(instr.op1_kind()) => {
                let source = self.read(instr.op0_register());
                let value = self.fresh();
                if let Some((max, _)) = self.bound(source) {
                    self.facts.push(Fact { value, max: max >> (instr.immediate(1) & 63), guard: false });
                }
                self.flags = None;
                self.write(instr.op0_register(), value);
            }
            M::Xor
                if dest_reg
                    && instr.op1_kind() == OpKind::Register
                    && instr.op0_register() == instr.op1_register() =>
            {
                let zero = self.constant(0);
                self.flags = None;
                self.write(instr.op0_register(), zero);
            }
            M::Cdqe => {
                let low = self.read(Register::EAX);
                let value = self.sext(32, low);
                self.write(Register::RAX, value);
            }
            M::Push if instr.op_count() == 1 => {
                let value = self.operand(instr, 0);
                let sp = self.reg(4);
                let sp = self.add_const(sp, 8u64.wrapping_neg());
                self.regs[4] = sp;
                self.store(Some(sp), 8, value);
            }
            M::Pop if dest_reg && instr.op0_register().size() == 8 => {
                let sp = self.reg(4);
                let value = self.load(Some((sp, None)), 8, instr.ip());
                self.regs[4] = self.add_const(sp, 8);
                self.write(instr.op0_register(), value);
            }
            _ => self.unmodelled(instr),
        }
    }

    /// Forgets everything the instruction may write.
    fn unmodelled(&mut self, instr: &Instruction) {
        let near_call = matches!(instr.flow_control(), FlowControl::Call | FlowControl::IndirectCall);
        if near_call {
            for number in 0..16 {
                if !call_preserves(number, self.win64) {
                    self.kill(number);
                }
            }
            self.returned.push(self.regs[0]);
            self.slots.clear();
            self.flags = None;
            return;
        }
        let info = self.info.info(instr);
        // Per register: written, and written on every execution.
        let mut written = [(false, true); 16];
        for used in info.used_registers() {
            let access = used.access();
            let writes = !matches!(
                access,
                OpAccess::None | OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess
            );
            if let (true, Some(number)) = (writes, gpr_number(used.register())) {
                let always = matches!(access, OpAccess::Write | OpAccess::ReadWrite);
                let entry = &mut written[usize::from(number)];
                *entry = (true, entry.1 && always);
            }
        }
        let memory_written = info.used_memory().iter().any(|m| {
            !matches!(
                m.access(),
                OpAccess::None | OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess
            )
        });
        for (number, &(_, always)) in written.iter().enumerate().filter(|(_, w)| w.0) {
            // The value is unknown, but what is known about its width survives.
            let fresh = self.fresh();
            let fact = if always { written_fact(instr, number as u8) } else { RegFact::Unknown };
            self.regs[number] = match fact {
                RegFact::Const(c) => self.constant(c),
                RegFact::Zext(bits) => self.zext(u32::from(bits), fresh),
                RegFact::Unknown => fresh,
            };
        }
        if memory_written {
            self.slots.clear();
        }
        if instr.rflags_modified() != 0 {
            self.flags = None;
        }
    }

    /// Records what the conditional jump `instr` says about the compared value on the edge that
    /// the chain follows.
    fn guard(&mut self, instr: &Instruction, taken: bool) {
        let Some((value, c, width)) = self.flags else { return };
        use ConditionCode as C;
        // The relation `value REL c` that holds on the followed edge, as (unsigned, strict).
        let (unsigned, strict) = match (instr.condition_code(), taken) {
            (C::a, false) | (C::be, true) => (true, false),
            (C::ae, false) | (C::b, true) => (true, true),
            (C::g, false) | (C::le, true) => (false, false),
            (C::ge, false) | (C::l, true) => (false, true),
            (C::e, true) | (C::ne, false) => (true, false),
            _ => return,
        };
        if !unsigned {
            // A signed bound is an unsigned one only for a value known not to be negative.
            let sign_max = mask(width - 1);
            let non_negative = self.bound(value).is_some_and(|(m, _)| m <= sign_max);
            if !non_negative || c > sign_max {
                return;
            }
        }
        let max = if strict { c.checked_sub(1) } else { Some(c) };
        if let Some(max) = max {
            self.facts.push(Fact { value, max, guard: true });
            // `movsx r14, byte [rbx]; cmp r14d, 33; ja`: the low half is not negative, so the
            // sign extension it was cut from has the same value.
            if let Node::ZExt(bits, wide) = self.node(value)
                && let Node::SExt(from, _) = self.node(wide)
                && from <= bits
                && max <= mask(u32::from(bits) - 1)
            {
                self.facts.push(Fact { value: wide, max, guard: true });
            }
        }
    }

    /// Registers whose unknown value at the chain start `v` depends on.
    fn needs(&self, v: V, out: &mut u32, depth: u32) {
        if depth > 32 {
            return;
        }
        match self.node(v) {
            Node::Sym(_) => {
                if let Some(number) = self.initial.iter().position(|&s| s == v) {
                    *out |= 1 << number;
                }
            }
            Node::Const(_) => {}
            Node::ZExt(_, x) | Node::SExt(_, x) | Node::Add(x, _) | Node::Shl(x, _) => {
                self.needs(x, out, depth + 1)
            }
            Node::Sum(a, b) => {
                self.needs(a, out, depth + 1);
                self.needs(b, out, depth + 1);
            }
            Node::Load { addr, .. } => self.needs(addr, out, depth + 1),
        }
    }

    /// Whether `v` has the shape of a code pointer and of nothing else a switch is made of:
    /// - the value a register other than the stack pointer had at the chain start;
    /// - eight bytes loaded from a constant address (a global or an import slot);
    /// - eight bytes loaded from a register plus a displacement (a field of an object, a stack
    ///   slot), where the displacement does not hold a code address (so it is no table of code
    ///   pointers indexed by a pre-scaled register);
    /// - entry `i` of an array of eight-byte entries whose first entries are null or entries
    ///   of functions, at least one of them: an array of function pointers (the targets of a
    ///   switch or a computed goto are inside the function);
    /// - what a call on the chain returned (`GetProcAddress`, a lookup of a handler);
    /// - eight bytes loaded from a register plus an index register scaled by 8 plus a
    ///   displacement that holds no code address, where nothing on the chain bounds the index:
    ///   entry `i` of an array of function pointers in an object (SDL's
    ///   `cvt->filters[++cvt->filter_index](cvt, format)`). A switch's index is bounded before
    ///   its dispatch.
    fn pointer_shape(&self, image: &Image, v: V, check: &dyn TargetCheck) -> bool {
        if self.initial.contains(&v) {
            return v != self.initial[4];
        }
        if self.returned.contains(&v) {
            return true;
        }
        let Node::Load { addr, size: 8, .. } = self.node(v) else { return false };
        if let Some(load) = self.table_load(v) {
            const LOOK: u64 = 8;
            let mut functions = 0;
            for i in 0..LOOK {
                match load.table.checked_add(8 * i).and_then(|at| image.read_pointer(at)) {
                    Some(0) => {}
                    Some(entry) if check.function_entry(entry) => functions += 1,
                    _ => return false,
                }
            }
            return functions > 0;
        }
        match self.affine(addr) {
            Some(a) if a.len == 0 => image.mapping_at(a.c).is_some(),
            Some(a) if a.len == 1 => {
                let (base, shift) = a.terms()[0];
                shift == 0 && self.object_base(base) && !may_hold_code_pointers(image, a.c)
            }
            Some(a) if a.len == 2 => {
                let ((base, _), (index, _)) = match a.terms() {
                    &[x @ (_, 0), y @ (_, 3)] | &[y @ (_, 3), x @ (_, 0)] => (x, y),
                    _ => return false,
                };
                self.object_base(base) && self.bound(index).is_none() && !may_hold_code_pointers(image, a.c)
            }
            _ => false,
        }
    }

    /// Whether `v` may be the address of an object (or of a stack slot): a register's value at
    /// the chain start or a loaded value.
    fn object_base(&self, v: V) -> bool {
        matches!(self.node(v), Node::Sym(_) | Node::Load { .. })
    }

    /// Whether a load of an entry of a table at a constant, mapped address feeds `v`.
    fn table_like(&self, image: &Image, v: V, depth: u32) -> bool {
        if depth > 32 {
            return false;
        }
        match self.node(v) {
            Node::Sym(_) | Node::Const(_) => false,
            Node::ZExt(_, x) | Node::SExt(_, x) | Node::Add(x, _) | Node::Shl(x, _) => {
                self.table_like(image, x, depth + 1)
            }
            Node::Sum(a, b) => self.table_like(image, a, depth + 1) || self.table_like(image, b, depth + 1),
            Node::Load { view, .. } => {
                let mapped = |table: u64| image.mapping_at(table).is_some();
                self.table_load(v).is_some_and(|load| mapped(load.table))
                    || view.is_some_and(|(_, index, _)| self.table_like(image, index, depth + 1))
            }
        }
    }
}

fn is_immediate(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64
    )
}

/// A table of `size`-byte entries at a constant address, indexed by `index`.
#[derive(Clone, Copy)]
struct TableLoad {
    table: u64,
    size: u8,
    index: V,
    va: u64,
}

impl Machine<'_> {
    /// `v` as a load of entry `index` of a constant table whose entries are as far apart as
    /// they are wide.
    fn table_load(&self, v: V) -> Option<TableLoad> {
        let Node::Load { size, va, view: Some((table, index, shift)), .. } = self.node(v) else {
            return None;
        };
        (1u32.checked_shl(shift.into()) == Some(size.into())).then_some(TableLoad { table, size, index, va })
    }

    /// `v` as an extended table entry: the load and whether the entry is sign-extended.
    fn extended_load(&self, v: V) -> Option<(TableLoad, bool)> {
        match self.node(v) {
            Node::Load { .. } => Some((self.table_load(v)?, false)),
            Node::SExt(bits, x) | Node::ZExt(bits, x) => {
                let load = self.table_load(x)?;
                let signed = matches!(self.node(v), Node::SExt(..));
                (u32::from(bits) == u32::from(load.size) * 8).then_some((load, signed))
            }
            _ => None,
        }
    }
}

impl Machine<'_> {
    /// The value of `v` when it is an (extended) load of fewer than 8 bytes from a constant
    /// address in non-writable memory.
    fn constant_entry(&self, image: &Image, v: V) -> Option<u64> {
        let (inner, bits, signed) = match self.node(v) {
            Node::SExt(bits, x) => (x, u32::from(bits), true),
            Node::ZExt(bits, x) => (x, u32::from(bits), false),
            _ => (v, 64, false),
        };
        let Node::Load { addr, size, .. } = self.node(inner) else { return None };
        let affine = self.affine(addr).filter(|a| a.len == 0 && size < 8)?;
        let raw = read_entry(image, affine.c, size, 0)?;
        let unused = 64 - bits.min(u32::from(size) * 8);
        Some(if signed { ((raw << unused) as i64 >> unused) as u64 } else { raw << unused >> unused })
    }
}

/// Reads entry `i` of a table of unsigned `size`-byte values in non-writable memory.
fn read_entry(image: &Image, table: u64, size: u8, i: u64) -> Option<u64> {
    let at = table.checked_add(i.checked_mul(u64::from(size))?)?;
    if image.mapping_at(at)?.perm.writable() {
        return None;
    }
    let Bytes::Mapped(bytes) = image.bytes_at(at, u64::from(size)) else { return None };
    let mut raw = [0u8; 8];
    raw.get_mut(..bytes.len())?.copy_from_slice(bytes);
    Some(u64::from_le_bytes(raw))
}

/// Reads entry `i` of a table of absolute code pointers. In an image with relocations a pointer
/// is a pointer slot; without them it is its raw bytes.
fn read_pointer_entry(image: &Image, table: u64, i: u64) -> Option<u64> {
    let at = table.checked_add(i.checked_mul(8)?)?;
    if image.mapping_at(at)?.perm.writable() {
        return None;
    }
    if image.pointer_slots().is_empty() { read_entry(image, table, 8, i) } else { image.pointer_slot(at) }
}

pub(crate) fn resolve<'a>(
    image: &Image,
    code: &dyn Fn(u32, u32) -> Option<(&'a [u8], u64)>,
    chain: &[ChainBlock],
    facts: &dyn Fn(u8) -> RegFact,
    check: &mut dyn TargetCheck,
) -> JumpProof {
    let unresolved = JumpProof::Unresolved { table_like: false, needs: 0, settled: false, pointer: false };
    let mut m = Machine {
        nodes: vec![Node::Sym(0)],
        regs: [NO_VALUE; 16],
        initial: [NO_VALUE; 16],
        facts: Vec::new(),
        slots: Vec::new(),
        flags: None,
        serial: 0,
        overflow: false,
        info: InstructionInfoFactory::new(),
        reg_facts: facts,
        win64: matches!(image.abi(), Abi::Win64 | Abi::Win32),
        returned: Vec::new(),
    };
    let bitness = image.arch().bitness();
    let mut instr = Instruction::default();
    let mut target = None;
    for (i, block) in chain.iter().enumerate() {
        let Some((bytes, va)) = code(block.start, block.end) else { return unresolved };
        let mut decoder = Decoder::with_ip(bitness, bytes, va, DecoderOptions::NONE);
        while decoder.can_decode() {
            decoder.decode_out(&mut instr);
            if instr.is_invalid() {
                return unresolved;
            }
            let last = !decoder.can_decode();
            if last && i + 1 == chain.len() {
                if !instr.is_jmp_near_indirect() {
                    return unresolved;
                }
                target = Some(m.operand(&instr, 0));
            } else if last && instr.flow_control() == FlowControl::ConditionalBranch {
                match block.exit {
                    ChainExit::Taken => m.guard(&instr, true),
                    ChainExit::NotTaken => m.guard(&instr, false),
                    ChainExit::Plain => {}
                }
            } else if last && instr.flow_control() == FlowControl::UnconditionalBranch {
                // A direct jump to the next block of the chain changes no value.
            } else {
                m.step(&instr);
            }
        }
    }
    match target {
        Some(target) if !m.overflow => classify(&m, image, target, check),
        _ => unresolved,
    }
}

fn classify(m: &Machine<'_>, image: &Image, target: V, check: &mut dyn TargetCheck) -> JumpProof {
    let mut needs = 0;
    m.needs(target, &mut needs, 0);
    // A pointer read through a register, without an index register, from a place that is no
    // table: no knowledge about that register turns it into one of the shapes recognised here.
    let settled = match m.node(target) {
        Node::Load { addr, size: 8, .. } => {
            m.table_load(target).is_none()
                && m.affine(addr).is_some_and(|a| a.len == 1 && a.terms()[0].1 == 0)
        }
        _ => false,
    };
    let table_like = m.table_like(image, target, 0);
    let pointer = m.pointer_shape(image, target, &*check);
    let unresolved = JumpProof::Unresolved { table_like, needs, settled, pointer };

    // The entry load and how its value becomes an address.
    let (load, encoding) = match m.node(target) {
        Node::Const(c) => return JumpProof::Constant(c),
        Node::Load { addr, size: 8, .. } => match m.affine(addr) {
            // One pointer at a constant address.
            Some(affine) if affine.len == 0 => {
                let writable = image.mapping_at(affine.c).is_none_or(|map| map.perm.writable());
                return match image.read_pointer(affine.c) {
                    Some(pointer) if !writable && is_pointer(image, affine.c) => JumpProof::Constant(pointer),
                    _ => unresolved,
                };
            }
            _ => match m.table_load(target) {
                Some(load) => (load, EntryEncoding::absolute(8)),
                None => return unresolved,
            },
        },
        _ => {
            let Some(affine) = m.affine(target) else { return unresolved };
            let &[(entry, shift)] = affine.terms() else { return unresolved };
            let Some((load, signed)) = m.extended_load(entry) else {
                // An entry read at a constant address: on this path the index is a constant, and
                // so is the target.
                return match m.constant_entry(image, entry) {
                    Some(value) => JumpProof::Constant(affine.c.wrapping_add(value << shift)),
                    None => unresolved,
                };
            };
            if load.size == 8 {
                return unresolved;
            }
            (load, EntryEncoding { size: load.size, signed, shift, base: Va(affine.c) })
        }
    };

    // A two-level table: the index is itself an entry of a table of small integers.
    let stripped = match m.node(load.index) {
        Node::ZExt(_, x) => x,
        _ => load.index,
    };
    // (Not when the code checks the entry it read: `switch (class_of[c])` with a guard on the
    // class is a one-level table whose index happens to come from a byte array.)
    let index_guarded = m.bound(load.index).is_some_and(|(_, guarded)| guarded);
    let first_level = m.table_load(stripped).filter(|first| {
        !index_guarded
            && first.size <= 2
            && m.bound(first.index).is_some()
            && image.mapping_at(first.table).is_some_and(|map| !map.perm.writable())
    });
    let selector = first_level.map_or(load.index, |first| first.index);
    // Without any bound on the selector the table can still be read up to where its entries
    // stop being plausible (heuristic, see `TableProof::truncated`).
    let (max, guarded) = match m.bound(selector) {
        Some((max, guarded)) if max < MAX_ENTRIES => (max, guarded),
        Some((_, true)) => return unresolved,
        _ if first_level.is_none() && check.unproven_tables() => (MAX_UNPROVEN_ENTRIES - 1, false),
        _ => return unresolved,
    };
    if !guarded && !check.unproven_tables() {
        // Still exact when every value the mask or zero extension allows has a plausible entry.
        let complete = (0..=max).all(|i| {
            let raw = if encoding.size == 8 {
                read_pointer_entry(image, load.table, i)
            } else {
                read_entry(image, load.table, encoding.size, i)
            };
            raw.is_some_and(|raw| check.plausible_target(encoding.decode(raw).0, false))
        });
        if !complete {
            return unresolved;
        }
    }

    let end = if guarded { None } else { check.next_table(load.table) };
    let mut targets = Vec::with_capacity(max as usize + 1);
    // Highest entry of the target table that a selector value reads.
    let mut last_entry = 0;
    for i in 0..=max {
        let at = load.table.wrapping_add(i.wrapping_mul(u64::from(encoding.size)));
        if first_level.is_none() && end.is_some_and(|end| at >= end) {
            break;
        }
        let entry_index = match first_level {
            Some(first) => read_entry(image, first.table, first.size, i),
            None => Some(i),
        };
        last_entry = last_entry.max(entry_index.unwrap_or(0));
        let raw = entry_index.and_then(|k| {
            if encoding.size == 8 {
                read_pointer_entry(image, load.table, k)
            } else {
                read_entry(image, load.table, encoding.size, k)
            }
        });
        let target = raw.map(|raw| encoding.decode(raw).0).filter(|&va| check.plausible_target(va, !guarded));
        match target {
            Some(va) => targets.push(va),
            // A guard proves every entry is used: one bad entry refutes our reading of the code.
            None if guarded => return unresolved,
            None => break,
        }
    }
    let truncated = targets.len() as u64 != max + 1;
    if truncated && targets.len() < MIN_UNPROVEN_ENTRIES {
        return unresolved;
    }
    let size = u64::from(encoding.size);
    let extent = match first_level {
        Some(first) => [
            (load.table, (last_entry + 1) * size),
            (first.table, targets.len() as u64 * u64::from(first.size)),
        ],
        None => [(load.table, targets.len() as u64 * size), (0, 0)],
    };
    // What the bound would rest on: the registers whose value at the chain start the selector
    // depends on, when a guard on the chain bounded a value that depends on one of them too (a
    // narrower view of the selector, `cmp edi, 5` for `rdi`): only then can a fact about such
    // a register at the chain start turn the guard into a bound.
    let mut bound_needs = 0;
    if truncated {
        let mut guarded = 0;
        m.facts.iter().filter(|f| f.guard).for_each(|f| m.needs(f.value, &mut guarded, 0));
        if guarded != 0 {
            m.needs(selector, &mut bound_needs, 0);
            if bound_needs & guarded == 0 {
                bound_needs = 0;
            }
        }
    }
    JumpProof::Table(TableProof {
        table_va: load.table,
        entry: encoding,
        load_va: first_level.map_or(load.va, |first| first.va),
        targets,
        truncated,
        extent,
        needs: bound_needs,
    })
}

/// Whether `va` may be the start of a table of code pointers: it holds a code address and lies
/// in a section of code or data (or the image has no sections). The ELF header of a PIE, at
/// small addresses that are also structure offsets, holds the entry address but is no table.
fn may_hold_code_pointers(image: &Image, va: u64) -> bool {
    let code = |target: u64| image.mapping_at(target).is_some_and(|map| map.perm.executable());
    if !image.read_pointer(va).is_some_and(code) {
        return false;
    }
    match image.section_at(va) {
        Some(section) => {
            matches!(section.kind, SectionKind::Code | SectionKind::ReadOnlyData | SectionKind::Data)
        }
        None => image.sections().len() == 0,
    }
}

/// Whether the 8 bytes at `va` hold an address: always in an image without relocations, only
/// at a pointer slot in one with them.
fn is_pointer(image: &Image, va: u64) -> bool {
    image.pointer_slots().is_empty() || image.is_pointer_slot(va)
}
