//! The lifting context: the builder, the instruction being lifted, the register cache of the
//! current block, and the helpers every semantics module uses (operands, sub-registers,
//! effective addresses, flags, conditions, bounded unknown effects).

use fd_core::{DiagCode, Diagnostic, Va};
use fd_ir::{
    AbiDesc, Block, Builder, FloatCC, Inst, IntCC, MemEffect, RegId, RegSet, SiteData, Ty, UndefReason,
    UnknownReason,
};
use iced_x86::{ConditionCode, CpuidFeature, Instruction, Mnemonic, OpAccess, OpKind, Register, RflagsBits};

use crate::flags::{self, FlagClass};
use crate::lift::{Class, LiftScratch};
use crate::regs::{self, GprLoc, NUM_REGS};

/// "This instruction form has no exact semantics here": the driver discards what was emitted for
/// it and emits a bounded `Unknown` instead.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bail;

pub(crate) type R<T = ()> = Result<T, Bail>;

/// Where the current flags came from, when one earlier instruction of the block defines them in
/// a form a condition can test directly (see [`flags`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FlagSrc {
    None,
    /// Flags of `a - b`.
    Sub {
        a: Inst,
        b: Inst,
    },
    /// CF = OF = 0; ZF, SF, PF from `r`.
    Logic {
        r: Inst,
    },
    /// ZF, SF, PF from `r`.
    Result {
        r: Inst,
    },
    /// CF = `c` (1 bit).
    Carry {
        c: Inst,
    },
    /// Flags of a scalar float comparison of `a` with `b`.
    FCmp {
        a: Inst,
        b: Inst,
    },
}

impl FlagSrc {
    pub(crate) fn class(self) -> Option<FlagClass> {
        Some(match self {
            FlagSrc::None => return None,
            FlagSrc::Sub { .. } => FlagClass::Sub,
            FlagSrc::Logic { .. } => FlagClass::Logic,
            FlagSrc::Result { .. } => FlagClass::Result,
            FlagSrc::Carry { .. } => FlagClass::Carry,
            FlagSrc::FCmp { .. } => FlagClass::FCmp,
        })
    }
}

pub(crate) struct Lifter<'a, 'f> {
    pub b: Builder<'f>,
    pub abi: &'a AbiDesc,
    pub scratch: &'a mut LiftScratch,
    /// The instruction being lifted.
    pub ins: Instruction,
    /// Flags live after it (a `flags` mask).
    pub live: u8,
    /// It is a condition reader fused with `flag_src`.
    fused: bool,
    pub flag_src: FlagSrc,
    /// `flag_src` when the current instruction started, restored if it is rolled back: an
    /// instruction that becomes `Unknown` without touching flags leaves the source valid.
    flag_src_before: FlagSrc,
    /// Current value of each register in the current IR block, when known.
    cache: [Inst; NUM_REGS],
    /// For each general-purpose root: a value known to equal its low bits, and how many (0 when
    /// none). Saves the `trunc` of re-reading `eax` after `mov eax, ...` or in `test eax, eax`.
    low: [(u8, Inst); 16],
    /// The effective address of the instruction's memory operand, once computed.
    ea: Inst,
    /// Number of IR instructions before the current machine instruction.
    pub inst_mark: usize,
    pub class_of_last: Class,
    /// The selector of the block's jump table, captured at the table load.
    pub selector: Option<Inst>,
    pub resolver: Option<&'a dyn crate::lift::CallResolver>,
    /// `LiftOptions::through_rax`.
    pub through_rax: &'a [Va],
    /// Decoder bitness (32 for x86, 64 for x86-64).
    pub bitness: u32,
}

impl<'a, 'f> Lifter<'a, 'f> {
    pub(crate) fn new(b: Builder<'f>, abi: &'a AbiDesc, scratch: &'a mut LiftScratch) -> Self {
        Lifter {
            b,
            abi,
            scratch,
            ins: Instruction::default(),
            live: 0,
            fused: false,
            flag_src: FlagSrc::None,
            flag_src_before: FlagSrc::None,
            cache: [Inst::NONE; NUM_REGS],
            low: [(0, Inst::NONE); 16],
            ea: Inst::NONE,
            inst_mark: 0,
            class_of_last: Class::Exact,
            selector: None,
            resolver: None,
            through_rax: &[],
            bitness: 64,
        }
    }

    /// Makes `block` current. Register values are only reused inside one IR block. The flag
    /// source survives: a synthetic block of an instruction is dominated by what came before it
    /// in the same graph block, and the liveness pass fuses across such an instruction.
    pub(crate) fn start_block(&mut self, block: Block) {
        self.b.switch_to(block);
        self.forget_registers();
    }

    pub(crate) fn forget_registers(&mut self) {
        self.cache = [Inst::NONE; NUM_REGS];
        self.low = [(0, Inst::NONE); 16];
    }

    /// Forgets the value of one register (something outside the lifter's sight wrote it).
    fn forget(&mut self, reg: RegId) {
        self.cache[reg.index()] = Inst::NONE;
        if let Some(low) = self.low.get_mut(reg.index()) {
            *low = (0, Inst::NONE);
        }
    }

    /// Starts lifting `ins`; `live` is its liveness byte.
    pub(crate) fn begin(&mut self, ins: Instruction, live: u8) {
        self.ins = ins;
        self.live = live & flags::ALL;
        self.fused = live & flags::FUSED != 0;
        self.ea = Inst::NONE;
        self.inst_mark = self.mark();
        self.class_of_last = Class::Exact;
        self.b.set_va(Va(ins.ip()));
        if live & flags::RESETS != 0 {
            self.flag_src = FlagSrc::None;
        }
        self.flag_src_before = self.flag_src;
    }

    pub(crate) fn mark(&self) -> usize {
        self.b.func().num_insts()
    }

    /// Removes every IR instruction emitted since `mark`. Only valid while no block was created
    /// since, which holds for every semantics function up to the point it can still bail.
    pub(crate) fn rollback(&mut self, mark: usize) {
        for index in (mark..self.b.func().num_insts()).rev() {
            let inst = Inst::from_u32(index as u32);
            if self.b.func().inst_block(inst).is_some() {
                self.b.func_mut().remove(inst);
            }
        }
        self.forget_registers();
        self.flag_src = self.flag_src_before;
        self.ea = Inst::NONE;
    }

    // ---- constants and small helpers ----

    /// The constant `value` truncated to `ty` (at most 64 bits wide).
    #[inline]
    pub(crate) fn c(&mut self, ty: Ty, value: u64) -> Inst {
        self.b.iconst(ty, value)
    }

    /// Zero-extends or truncates to `ty`.
    #[inline]
    pub(crate) fn zx(&mut self, ty: Ty, v: Inst) -> Inst {
        self.b.zext_or_trunc(ty, v)
    }

    /// Sign-extends to `ty` (or returns `v` when it already has that type).
    #[inline]
    pub(crate) fn sx(&mut self, ty: Ty, v: Inst) -> Inst {
        if self.b.ty(v) == ty { v } else { self.b.sext(ty, v) }
    }

    /// The most significant bit of `v`.
    #[inline]
    pub(crate) fn msb(&mut self, v: Inst) -> Inst {
        let bits = self.b.ty(v).bits();
        self.b.extract(Ty::I1, v, bits - 1)
    }

    #[inline]
    pub(crate) fn bit(&mut self, v: Inst, index: u32) -> Inst {
        self.b.extract(Ty::I1, v, index)
    }

    pub(crate) fn is_zero(&mut self, v: Inst) -> Inst {
        let zero = self.zero_like(v);
        self.b.icmp(IntCC::Eq, v, zero)
    }

    pub(crate) fn is_nonzero(&mut self, v: Inst) -> Inst {
        let zero = self.zero_like(v);
        self.b.icmp(IntCC::Ne, v, zero)
    }

    /// A zero of the type of `v` (any width).
    pub(crate) fn zero_like(&mut self, v: Inst) -> Inst {
        let ty = self.b.ty(v);
        self.b.iconst(ty, 0)
    }

    // ---- registers ----

    /// The current value of root register `reg`.
    #[inline]
    pub(crate) fn get(&mut self, reg: RegId) -> Inst {
        let cached = self.cache[reg.index()];
        if cached.is_some() {
            return cached;
        }
        let value = self.b.get_reg(reg);
        self.cache[reg.index()] = value;
        value
    }

    #[inline]
    pub(crate) fn set(&mut self, reg: RegId, value: Inst) {
        self.b.set_reg(reg, value);
        self.cache[reg.index()] = value;
        if let Some(low) = self.low.get_mut(reg.index()) {
            *low = (0, Inst::NONE);
        }
    }

    pub(crate) fn read_loc(&mut self, loc: GprLoc) -> Inst {
        if loc.lo == 0 && loc.bits < 64 {
            let (bits, value) = self.low[loc.root.index() & 15];
            if bits == loc.bits {
                return value;
            }
        }
        let root = self.get(loc.root);
        match (loc.bits, loc.lo) {
            (64, _) => root,
            (bits, 0) => {
                let value = self.b.trunc(Ty::bits_of(u32::from(bits)), root);
                self.low[loc.root.index() & 15] = (bits, value);
                value
            }
            (bits, lo) => self.b.extract(Ty::bits_of(u32::from(bits)), root, u32::from(lo)),
        }
    }

    /// Writes a general-purpose register of any width: a 32-bit write zero-extends into the root,
    /// 8- and 16-bit writes replace their bits only.
    pub(crate) fn write_loc(&mut self, loc: GprLoc, value: Inst) {
        debug_assert_eq!(self.b.ty(value).bits(), u32::from(loc.bits));
        let new = match loc.bits {
            64 => value,
            32 => self.b.zext(Ty::I64, value),
            _ => {
                let root = self.get(loc.root);
                self.b.insert(root, value, u32::from(loc.lo))
            }
        };
        self.set(loc.root, new);
        if loc.lo == 0 && loc.bits < 64 {
            self.low[loc.root.index() & 15] = (loc.bits, value);
        }
    }

    pub(crate) fn read_gpr(&mut self, reg: Register) -> R<Inst> {
        let loc = regs::gpr_loc(reg).ok_or(Bail)?;
        Ok(self.read_loc(loc))
    }

    pub(crate) fn write_gpr(&mut self, reg: Register, value: Inst) -> R {
        let loc = regs::gpr_loc(reg).ok_or(Bail)?;
        if self.b.ty(value).bits() != u32::from(loc.bits) {
            return Err(Bail);
        }
        self.write_loc(loc, value);
        Ok(())
    }

    // ---- memory ----

    /// `base + index * scale + displacement` of the memory operand as a 64-bit sum, before the
    /// truncation of 32-bit addressing and without a segment base.
    fn address_sum(&mut self) -> R<Inst> {
        let ins = self.ins;
        let (base, index) = (ins.memory_base(), ins.memory_index());
        if base == Register::RIP || base == Register::EIP {
            return Ok(self.c(Ty::I64, ins.memory_displacement64()));
        }
        let mut sum = None;
        if base != Register::None {
            let loc = regs::gpr_loc(base).filter(|loc| loc.bits >= 32).ok_or(Bail)?;
            sum = Some(self.get(loc.root));
        }
        if index != Register::None {
            // A vector index (gathers) or `al` (`xlat`) is not a plain address.
            let loc = regs::gpr_loc(index).filter(|loc| loc.bits >= 32).ok_or(Bail)?;
            let mut scaled = self.get(loc.root);
            let shift = ins.memory_index_scale().trailing_zeros();
            if shift != 0 {
                let count = self.c(Ty::I8, u64::from(shift));
                scaled = self.b.shl(scaled, count);
            }
            sum = Some(match sum {
                Some(sum) => self.b.add(sum, scaled),
                None => scaled,
            });
        }
        let raw_disp = ins.memory_displacement64();
        let displacement = if self.bitness == 32 && sum.is_some() {
            // In 32-bit mode, iced-x86 zero-extends negative 32-bit displacements (e.g. [ebp-4]
            // -> 0xffff_fffc). Sign-extend stack/frame offsets and small negative displacements so
            // 64-bit IR pointer arithmetic computes `base - 4` instead of `base + 0xffff_fffc`.
            let d32 = raw_disp as u32;
            let frame_base = matches!(base, Register::EBP | Register::ESP);
            if frame_base || d32 >= 0xFFFF_0000 {
                (d32 as i32) as i64 as u64
            } else {
                u64::from(d32)
            }
        } else {
            raw_disp
        };
        Ok(match sum {
            Some(sum) if displacement == 0 => sum,
            Some(sum) => {
                let displacement = self.c(Ty::I64, displacement);
                self.b.add(sum, displacement)
            }
            None => self.c(Ty::I64, displacement),
        })
    }

    /// Applies 32-bit address-size truncation (in 64-bit mode) and the FS/GS base to an address sum.
    fn finish_address(&mut self, mut addr: Inst) -> Inst {
        let ins = self.ins;
        if self.bitness != 32 && (ins.memory_base().is_gpr32() || ins.memory_index().is_gpr32()) {
            let low = self.b.trunc(Ty::I32, addr);
            addr = self.b.zext(Ty::I64, low);
        }
        let base = match ins.memory_segment() {
            Register::FS => regs::FS_BASE,
            Register::GS => regs::GS_BASE,
            _ => return addr,
        };
        let base = self.get(base);
        self.b.add(addr, base)
    }

    /// The effective address of the memory operand (computed once per instruction).
    pub(crate) fn ea(&mut self) -> R<Inst> {
        if self.ea.is_none() {
            let sum = self.address_sum()?;
            self.ea = self.finish_address(sum);
        }
        Ok(self.ea)
    }

    /// The address computation of the memory operand without its segment base (`lea`).
    pub(crate) fn ea_without_segment(&mut self) -> R<Inst> {
        let ins = self.ins;
        let mut addr = self.address_sum()?;
        if self.bitness != 32 && (ins.memory_base().is_gpr32() || ins.memory_index().is_gpr32()) {
            let low = self.b.trunc(Ty::I32, addr);
            addr = self.b.zext(Ty::I64, low);
        }
        Ok(addr)
    }

    /// The effective address with `extra` (64 bits) added before address-size truncation.
    pub(crate) fn ea_plus(&mut self, extra: Inst) -> R<Inst> {
        let sum = self.address_sum()?;
        let sum = self.b.add(sum, extra);
        Ok(self.finish_address(sum))
    }

    /// The address `xlat` reads: `rbx + zero-extended al`, in the instruction's address size.
    pub(crate) fn xlat_address(&mut self) -> R<Inst> {
        let base = regs::gpr_loc(self.ins.memory_base()).filter(|loc| loc.bits >= 32).ok_or(Bail)?;
        if self.ins.memory_index() != Register::AL {
            return Err(Bail);
        }
        let table = self.get(base.root);
        let al = self.read_gpr(Register::AL)?;
        let index = self.b.zext(Ty::I64, al);
        let sum = self.b.add(table, index);
        Ok(self.finish_address(sum))
    }

    /// The type of the memory operand.
    pub(crate) fn mem_ty(&self) -> R<Ty> {
        Ty::new(self.ins.memory_size().size() as u32 * 8).ok_or(Bail)
    }

    pub(crate) fn load_mem(&mut self, ty: Ty) -> R<Inst> {
        let addr = self.ea()?;
        Ok(self.b.load(ty, addr))
    }

    pub(crate) fn store_mem(&mut self, value: Inst) -> R {
        let addr = self.ea()?;
        self.b.store(addr, value);
        Ok(())
    }

    // ---- operands ----

    pub(crate) fn is_mem(&self, operand: u32) -> bool {
        self.ins.op_kind(operand) == OpKind::Memory
    }

    pub(crate) fn is_reg(&self, operand: u32) -> bool {
        self.ins.op_kind(operand) == OpKind::Register
    }

    /// Width in bits of a general-purpose register or memory operand.
    pub(crate) fn op_bits(&self, operand: u32) -> R<u32> {
        match self.ins.op_kind(operand) {
            OpKind::Register => {
                regs::gpr_loc(self.ins.op_register(operand)).map(|loc| u32::from(loc.bits)).ok_or(Bail)
            }
            OpKind::Memory => Ok(self.mem_ty()?.bits()),
            _ => Err(Bail),
        }
    }

    /// The value of an integer operand: a general-purpose register, the memory operand, or an
    /// immediate (of the width its encoding extends it to).
    pub(crate) fn read(&mut self, operand: u32) -> R<Inst> {
        let ins = self.ins;
        let imm_ty = match ins.op_kind(operand) {
            OpKind::Register => return self.read_gpr(ins.op_register(operand)),
            OpKind::Memory => {
                let ty = self.mem_ty()?;
                return self.load_mem(ty);
            }
            OpKind::Immediate8 | OpKind::Immediate8_2nd => Ty::I8,
            OpKind::Immediate16 | OpKind::Immediate8to16 => Ty::I16,
            OpKind::Immediate32 | OpKind::Immediate8to32 => Ty::I32,
            OpKind::Immediate64 | OpKind::Immediate8to64 | OpKind::Immediate32to64 => Ty::I64,
            _ => return Err(Bail),
        };
        Ok(self.c(imm_ty, ins.immediate(operand)))
    }

    /// Writes an integer operand: a general-purpose register or the memory operand.
    pub(crate) fn write(&mut self, operand: u32, value: Inst) -> R {
        match self.ins.op_kind(operand) {
            OpKind::Register => self.write_gpr(self.ins.op_register(operand), value),
            OpKind::Memory => {
                if self.b.ty(value) != self.mem_ty()? {
                    return Err(Bail);
                }
                self.store_mem(value)
            }
            _ => Err(Bail),
        }
    }

    // ---- flags ----

    #[inline]
    pub(crate) fn want(&self, flags: u8) -> bool {
        self.live & flags != 0
    }

    /// Writes one flag (a `flags` mask bit) when it is live.
    #[inline]
    pub(crate) fn set_flag(&mut self, flag: u8, value: Inst) {
        if self.live & flag != 0 {
            self.set(flag_reg(flag), value);
        }
    }

    pub(crate) fn set_flag_const(&mut self, flag: u8, value: bool) {
        if self.live & flag != 0 {
            let value = self.c(Ty::I1, u64::from(value));
            self.set(flag_reg(flag), value);
        }
    }

    /// Makes every live flag of `mask` architecturally undefined.
    pub(crate) fn undef_flags(&mut self, mask: u8) {
        let mut rest = mask & self.live;
        while rest != 0 {
            let flag = rest.isolate_lowest_one();
            rest &= !flag;
            let value = self.b.undef(Ty::I1, UndefReason::Flag);
            self.set(flag_reg(flag), value);
        }
    }

    /// Makes undefined every live flag iced lists as undefined for the current instruction.
    pub(crate) fn undef_flags_of_instruction(&mut self) {
        self.undef_flags(flags::mask(self.ins.rflags_undefined()));
    }

    /// ZF, SF and PF of a result.
    pub(crate) fn flags_zsp(&mut self, r: Inst) {
        if self.want(flags::ZF) {
            let v = self.is_zero(r);
            self.set(regs::ZF, v);
        }
        if self.want(flags::SF) {
            let v = self.msb(r);
            self.set(regs::SF, v);
        }
        if self.want(flags::PF) {
            let v = self.b.parity(r);
            self.set(regs::PF, v);
        }
    }

    /// AF of `a + b` or `a - b` with result `r`: the carry out of bit 3.
    pub(crate) fn flag_af(&mut self, a: Inst, b: Inst, r: Inst) {
        if self.want(flags::AF) {
            let x = self.b.xor(a, b);
            let x = self.b.xor(x, r);
            let v = self.bit(x, 4);
            self.set(regs::AF, v);
        }
    }

    /// The condition `cc` as a 1-bit value, from the fused flag source or the flag registers.
    pub(crate) fn condition(&mut self, cc: ConditionCode) -> R<Inst> {
        use ConditionCode as C;
        let (test, negate) = match cc {
            C::None => return Err(Bail),
            C::o => (Test::O, false),
            C::no => (Test::O, true),
            C::b => (Test::B, false),
            C::ae => (Test::B, true),
            C::e => (Test::E, false),
            C::ne => (Test::E, true),
            C::be => (Test::Be, false),
            C::a => (Test::Be, true),
            C::s => (Test::S, false),
            C::ns => (Test::S, true),
            C::p => (Test::P, false),
            C::np => (Test::P, true),
            C::l => (Test::L, false),
            C::ge => (Test::L, true),
            C::le => (Test::Le, false),
            C::g => (Test::Le, true),
        };
        if self.fused
            && let Some(value) = self.fused_condition(test, negate)
        {
            return Ok(value);
        }
        let value = match test {
            Test::O => self.get(regs::OF),
            Test::B => self.get(regs::CF),
            Test::E => self.get(regs::ZF),
            Test::S => self.get(regs::SF),
            Test::P => self.get(regs::PF),
            Test::Be => {
                let (cf, zf) = (self.get(regs::CF), self.get(regs::ZF));
                self.b.or(cf, zf)
            }
            Test::L => {
                let (sf, of) = (self.get(regs::SF), self.get(regs::OF));
                self.b.xor(sf, of)
            }
            Test::Le => {
                let (sf, of) = (self.get(regs::SF), self.get(regs::OF));
                let less = self.b.xor(sf, of);
                let zf = self.get(regs::ZF);
                self.b.or(zf, less)
            }
        };
        Ok(if negate { self.b.not(value) } else { value })
    }

    /// The condition computed from the operands of the instruction that set the flags, when that
    /// instruction's flag source allows it.
    fn fused_condition(&mut self, test: Test, negate: bool) -> Option<Inst> {
        let pick = |yes: IntCC, no: IntCC| if negate { no } else { yes };
        let direct = match self.flag_src {
            FlagSrc::None => return None,
            FlagSrc::Sub { a, b } => match test {
                Test::B => self.b.icmp(pick(IntCC::Ult, IntCC::Uge), a, b),
                Test::E => self.b.icmp(pick(IntCC::Eq, IntCC::Ne), a, b),
                Test::Be => self.b.icmp(pick(IntCC::Ule, IntCC::Ugt), a, b),
                Test::L => self.b.icmp(pick(IntCC::Slt, IntCC::Sge), a, b),
                Test::Le => self.b.icmp(pick(IntCC::Sle, IntCC::Sgt), a, b),
                Test::O => {
                    let zero = self.c(Ty::I1, 0);
                    let v = self.b.sub_overflow(a, b, zero);
                    return Some(self.negate_if(v, negate));
                }
                Test::S | Test::P => {
                    let r = self.b.sub(a, b);
                    let v = if test == Test::S { self.msb(r) } else { self.b.parity(r) };
                    return Some(self.negate_if(v, negate));
                }
            },
            FlagSrc::Logic { r } => {
                let zero = self.zero_like(r);
                match test {
                    Test::O | Test::B => self.c(Ty::I1, u64::from(negate)),
                    Test::E | Test::Be => self.b.icmp(pick(IntCC::Eq, IntCC::Ne), r, zero),
                    Test::S | Test::L => self.b.icmp(pick(IntCC::Slt, IntCC::Sge), r, zero),
                    Test::Le => self.b.icmp(pick(IntCC::Sle, IntCC::Sgt), r, zero),
                    Test::P => {
                        let v = self.b.parity(r);
                        return Some(self.negate_if(v, negate));
                    }
                }
            }
            FlagSrc::Result { r } => {
                let zero = self.zero_like(r);
                match test {
                    Test::E => self.b.icmp(pick(IntCC::Eq, IntCC::Ne), r, zero),
                    Test::S => self.b.icmp(pick(IntCC::Slt, IntCC::Sge), r, zero),
                    Test::P => {
                        let v = self.b.parity(r);
                        return Some(self.negate_if(v, negate));
                    }
                    _ => return None,
                }
            }
            FlagSrc::Carry { c } => match test {
                Test::B => return Some(self.negate_if(c, negate)),
                _ => return None,
            },
            FlagSrc::FCmp { a, b } => {
                let pick = |yes: FloatCC, no: FloatCC| if negate { no } else { yes };
                match test {
                    Test::B => self.b.fcmp(pick(FloatCC::Ult, FloatCC::Oge), a, b),
                    Test::E | Test::Le => self.b.fcmp(pick(FloatCC::Ueq, FloatCC::One), a, b),
                    Test::Be => self.b.fcmp(pick(FloatCC::Ule, FloatCC::Ogt), a, b),
                    Test::P => self.b.fcmp(pick(FloatCC::Uno, FloatCC::Ord), a, b),
                    // OF = SF = 0.
                    Test::O | Test::S | Test::L => self.c(Ty::I1, u64::from(negate)),
                }
            }
        };
        Some(direct)
    }

    fn negate_if(&mut self, value: Inst, negate: bool) -> Inst {
        if negate { self.b.not(value) } else { value }
    }

    // ---- unknown effects ----

    /// Emits the current instruction as an `Unknown` effect bounded by iced's access sets: it
    /// reads and writes only the roots (and flags, and memory) the decoder says it may.
    pub(crate) fn unknown_effect(&mut self) {
        let ins = self.ins;
        let (mut reads, mut writes) = (RegSet::EMPTY, RegSet::EMPTY);
        let mut mem = MemEffect::None;
        let info = self.scratch.info.info(&ins);
        for used in info.used_registers() {
            match used.access() {
                OpAccess::Read | OpAccess::CondRead => regs::add_roots(used.register(), &mut reads),
                OpAccess::Write | OpAccess::CondWrite => {
                    regs::add_roots(used.register(), &mut writes);
                    // A write of part of a root depends on the rest of it.
                    if !writes_whole_root(used.register()) {
                        regs::add_roots(used.register(), &mut reads);
                    }
                }
                OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                    regs::add_roots(used.register(), &mut reads);
                    regs::add_roots(used.register(), &mut writes);
                }
                OpAccess::None | OpAccess::NoMemAccess => {}
            }
        }
        for used in info.used_memory() {
            let effect = match used.access() {
                OpAccess::Read | OpAccess::CondRead => MemEffect::Read,
                OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                    MemEffect::ReadWrite
                }
                OpAccess::None | OpAccess::NoMemAccess => MemEffect::None,
            };
            if effect == MemEffect::ReadWrite || mem == MemEffect::None {
                mem = effect;
            }
            // Address registers are in `used_registers`; a segment base is not always.
            regs::add_roots(used.segment(), &mut reads);
        }
        add_flags(ins.rflags_read(), &mut reads);
        add_flags(ins.rflags_modified(), &mut writes);
        let (reason, extra_reads, extra_writes, state_mem) = special_state(&ins);
        reads = reads.union(extra_reads);
        writes = writes.union(extra_writes);
        if state_mem == MemEffect::ReadWrite || mem == MemEffect::None {
            mem = if state_mem == MemEffect::None { mem } else { state_mem };
        }

        self.scratch.regs.clear();
        self.scratch.regs.extend(reads.iter());
        let regs = core::mem::take(&mut self.scratch.regs);
        self.b.unknown(SiteData::unknown(reason, mem, writes), &regs, &[]);
        self.scratch.regs = regs;
        for reg in writes.iter() {
            self.forget(reg);
        }
        self.class_of_last = Class::Unknown;
        self.scratch.count_unlifted(ins.mnemonic());
        self.scratch.diagnostics.push(Diagnostic::warning(DiagCode::UnliftedInstruction, Some(Va(ins.ip()))));
    }
}

/// The tests the sixteen condition codes are built from (each code is one of them or its
/// negation).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Test {
    O,
    B,
    E,
    Be,
    S,
    P,
    L,
    Le,
}

#[inline]
fn flag_reg(flag: u8) -> RegId {
    regs::STATUS_FLAGS[(flag.trailing_zeros() as usize).min(5)]
}

fn add_flags(iced_bits: u32, set: &mut RegSet) {
    let mut rest = flags::mask(iced_bits);
    while rest != 0 {
        let flag = rest.isolate_lowest_one();
        rest &= !flag;
        set.insert(flag_reg(flag));
    }
    if iced_bits & RflagsBits::DF != 0 {
        set.insert(regs::DF);
    }
}

/// Whether a write to `reg` replaces its whole root (so the old value is not an input).
fn writes_whole_root(reg: Register) -> bool {
    reg.is_gpr64() || reg.is_gpr32() || reg.is_ymm() || reg.is_zmm() || reg.is_mm() || reg.is_k()
}

/// State iced's register lists do not name: the x87 environment, MXCSR, the state images of
/// `fxsave` and friends, and the registers system calls use. Returns the reason of the effect and
/// what to add to its read set, write set and memory effect.
fn special_state(ins: &Instruction) -> (UnknownReason, RegSet, RegSet, MemEffect) {
    use Mnemonic as M;
    use regs::*;
    let none = RegSet::EMPTY;
    let vectors = XMM_ALL.union(YMM_HI_ALL).union(RegSet::from_regs(&[MXCSR, AVX512]));
    match ins.mnemonic() {
        M::Syscall | M::Sysenter | M::Int | M::Int1 | M::Into => {
            // Linux passes rdi rsi rdx r10 r8 r9, Windows r10 rdx r8 r9 and the stack.
            let reads = RegSet::from_regs(&[RAX, RDI, RSI, RDX, R10, R8, R9, RSP]);
            let writes = RegSet::from_regs(&[RAX, RCX, R11]);
            return (UnknownReason::Syscall, reads, writes, MemEffect::ReadWrite);
        }
        M::In | M::Out | M::Insb | M::Insw | M::Insd | M::Outsb | M::Outsw | M::Outsd => {
            return (UnknownReason::Io, none, none, MemEffect::None);
        }
        M::Fxsave
        | M::Fxsave64
        | M::Xsave
        | M::Xsave64
        | M::Xsavec
        | M::Xsavec64
        | M::Xsaveopt
        | M::Xsaveopt64
        | M::Xsaves
        | M::Xsaves64 => {
            return (UnknownReason::Unlifted, X87_ALL.union(vectors), none, MemEffect::ReadWrite);
        }
        M::Fxrstor | M::Fxrstor64 | M::Xrstor | M::Xrstor64 | M::Xrstors | M::Xrstors64 => {
            return (UnknownReason::Unlifted, none, X87_ALL.union(vectors), MemEffect::Read);
        }
        M::Ldmxcsr | M::Vldmxcsr => {
            return (UnknownReason::Unlifted, none, RegSet::from_regs(&[MXCSR]), MemEffect::Read);
        }
        M::Emms | M::Femms => {
            return (UnknownReason::Unlifted, none, RegSet::from_regs(&[FPSW, FPTW]), MemEffect::None);
        }
        _ => {}
    }
    let reason = if ins.is_privileged() { UnknownReason::Privileged } else { UnknownReason::Unlifted };
    let features = ins.cpuid_features();
    let x87 =
        features.iter().any(|f| matches!(f, CpuidFeature::FPU | CpuidFeature::FPU287 | CpuidFeature::FPU387));
    if x87 || features.contains(&CpuidFeature::CMOV) && uses_st(ins) {
        // The stack top is not tracked: any x87 instruction may touch any of the x87 state.
        return (reason, X87_ALL, X87_ALL, MemEffect::None);
    }
    let touches_mm =
        (0..ins.op_count()).any(|i| ins.op_kind(i) == OpKind::Register && ins.op_register(i).is_mm());
    if touches_mm {
        // An MMX write also resets the stack top and the tag word.
        return (reason, none, RegSet::from_regs(&[FPSW, FPTW]), MemEffect::None);
    }
    (reason, none, none, MemEffect::None)
}

fn uses_st(ins: &Instruction) -> bool {
    (0..ins.op_count()).any(|i| ins.op_kind(i) == OpKind::Register && ins.op_register(i).is_st())
}
