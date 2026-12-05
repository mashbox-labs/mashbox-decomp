//! Semantics of the general-purpose (integer) instructions.

use fd_ir::{Inst, IntCC, Op, TrapKind, Ty, UndefReason};
use iced_x86::{Code, Mnemonic as M, OpKind, Register};

use crate::cx::{Bail, FlagSrc, Lifter, R};
use crate::flags::{self, AF, CF, OF, PF, SF, ZF};
use crate::intrinsics;
use crate::lift::Class;
use crate::regs::{self, RAX, RBP, RBX, RCX, RDX, RSP};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shift {
    Shl,
    Shr,
    Sar,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BitOp {
    Test,
    Set,
    Reset,
    Complement,
}

/// The accumulator of `bits` bits.
fn acc(bits: u32) -> Register {
    match bits {
        8 => Register::AL,
        16 => Register::AX,
        32 => Register::EAX,
        _ => Register::RAX,
    }
}

/// The data register (`dx` family) of `bits` bits.
fn data(bits: u32) -> Register {
    match bits {
        16 => Register::DX,
        32 => Register::EDX,
        _ => Register::RDX,
    }
}

impl Lifter<'_, '_> {
    /// Lifts the current instruction exactly, or bails.
    pub(crate) fn exec(&mut self) -> R {
        let ins = self.ins;
        match ins.mnemonic() {
            M::Mov => {
                if self.bitness == 32
                    && ins.op0_kind() == OpKind::Register
                    && ins.op1_kind() == OpKind::Register
                    && ins.op0_register().is_gpr32()
                    && ins.op1_register().is_gpr32()
                    && let (Some(dst), Some(src)) =
                        (regs::gpr_loc(ins.op0_register()), regs::gpr_loc(ins.op1_register()))
                {
                    let v = self.get(src.root);
                    self.set(dst.root, v);
                    return Ok(());
                }
                let v = self.read(1)?;
                self.write(0, v)
            }
            M::Lea => self.lea(),
            M::Movzx => self.extend(false),
            M::Movsx | M::Movsxd => self.extend(true),
            M::Add => self.add(false),
            M::Adc => self.add(true),
            M::Sub => self.sub(false, true),
            M::Sbb => self.sub(true, true),
            M::Cmp => self.sub(false, false),
            M::Inc => self.inc_dec(true),
            M::Dec => self.inc_dec(false),
            M::Neg => self.neg(),
            M::Not => {
                let a = self.read(0)?;
                let r = self.b.not(a);
                self.write(0, r)
            }
            M::And => self.logic(Op::And, true),
            M::Or => self.logic(Op::Or, true),
            M::Xor => self.logic(Op::Xor, true),
            M::Test => self.logic(Op::And, false),
            M::Push => self.push(),
            M::Pop => self.pop(),
            M::Leave if matches!(ins.code(), Code::Leaveq | Code::Leaved) => self.leave(),
            M::Enter if matches!(ins.code(), Code::Enterq_imm16_imm8 | Code::Enterd_imm16_imm8) => {
                self.enter()
            }
            M::Xchg => {
                let (a, b) = (self.read(0)?, self.read(1)?);
                self.write(0, b)?;
                self.write(1, a)
            }
            M::Xadd => {
                let (a, b) = self.read2()?;
                let r = self.b.add(a, b);
                self.write(1, a)?;
                self.write(0, r)?;
                self.flags_add(a, b, r, None, true);
                Ok(())
            }
            M::Cmpxchg => self.cmpxchg(),
            M::Cmpxchg8b | M::Cmpxchg16b => self.cmpxchg_wide(),
            M::Imul if ins.op_count() == 1 => self.mul_wide(true),
            M::Imul => self.imul(),
            M::Mul => self.mul_wide(false),
            M::Div => self.div(false),
            M::Idiv => self.div(true),
            M::Shl | M::Sal => self.shift(Shift::Shl),
            M::Shr => self.shift(Shift::Shr),
            M::Sar => self.shift(Shift::Sar),
            M::Rol => self.rotate(true),
            M::Ror => self.rotate(false),
            M::Rcl => self.rotate_through_carry(true),
            M::Rcr => self.rotate_through_carry(false),
            M::Shld => self.shift_double(true),
            M::Shrd => self.shift_double(false),
            M::Bt => self.bit_op(BitOp::Test),
            M::Bts => self.bit_op(BitOp::Set),
            M::Btr => self.bit_op(BitOp::Reset),
            M::Btc => self.bit_op(BitOp::Complement),
            M::Bsf => self.bit_scan(false),
            M::Bsr => self.bit_scan(true),
            M::Tzcnt => self.count_zeros(Op::Ctz),
            M::Lzcnt => self.count_zeros(Op::Clz),
            M::Popcnt => {
                let s = self.read(1)?;
                let r = self.b.popcnt(s);
                self.write(0, r)?;
                if self.want(ZF) {
                    let z = self.is_zero(s);
                    self.set(regs::ZF, z);
                }
                for flag in [CF, OF, SF, AF, PF] {
                    self.set_flag_const(flag, false);
                }
                Ok(())
            }
            M::Bswap => {
                let a = self.read(0)?;
                let ty = self.b.ty(a);
                // The 16-bit form is architecturally undefined.
                let r = if ty == Ty::I16 { self.b.undef(ty, UndefReason::Value) } else { self.b.bswap(a) };
                self.write(0, r)
            }
            M::Movbe => {
                let v = self.read(1)?;
                let r = self.b.bswap(v);
                self.write(0, r)
            }
            M::Cbw | M::Cwde | M::Cdqe => {
                let (from, to) = match ins.mnemonic() {
                    M::Cbw => (Register::AL, Register::AX),
                    M::Cwde => (Register::AX, Register::EAX),
                    _ => (Register::EAX, Register::RAX),
                };
                let v = self.read_gpr(from)?;
                let ty = Ty::bits_of(to.size() as u32 * 8);
                let r = self.b.sext(ty, v);
                self.write_gpr(to, r)
            }
            M::Cwd | M::Cdq | M::Cqo => {
                let bits = match ins.mnemonic() {
                    M::Cwd => 16,
                    M::Cdq => 32,
                    _ => 64,
                };
                let v = self.read_gpr(acc(bits))?;
                let count = self.c(Ty::I8, u64::from(bits - 1));
                let r = self.b.ashr(v, count);
                self.write_gpr(data(bits), r)
            }
            M::Lahf => self.lahf(),
            M::Sahf => {
                let ah = self.read_gpr(Register::AH)?;
                for (flag, index) in [(CF, 0), (PF, 2), (AF, 4), (ZF, 6), (SF, 7)] {
                    if self.want(flag) {
                        let v = self.bit(ah, index);
                        self.set_flag(flag, v);
                    }
                }
                Ok(())
            }
            M::Clc => {
                self.set_flag_const(CF, false);
                Ok(())
            }
            M::Stc => {
                self.set_flag_const(CF, true);
                Ok(())
            }
            M::Cmc => {
                if self.want(CF) {
                    let cf = self.get(regs::CF);
                    let v = self.b.not(cf);
                    self.set(regs::CF, v);
                }
                Ok(())
            }
            M::Cld | M::Std => {
                let v = self.c(Ty::I1, u64::from(ins.mnemonic() == M::Std));
                self.set(regs::DF, v);
                Ok(())
            }
            M::Nop | M::Endbr64 | M::Endbr32 => Ok(()),
            // Hints: the address is not accessed and cannot fault.
            M::Prefetch
            | M::Prefetchw
            | M::Prefetchwt1
            | M::Prefetchnta
            | M::Prefetcht0
            | M::Prefetcht1
            | M::Prefetcht2 => Ok(()),
            // Cache-line flushes change no modelled state (the fault of a bad address is not
            // modelled, like that of any unused read).
            M::Clflush | M::Clflushopt => Ok(()),
            M::Xlatb => {
                let addr = self.xlat_address()?;
                let v = self.b.load(Ty::I8, addr);
                self.write_gpr(Register::AL, v)
            }
            M::Pause => self.plain_intrinsic(intrinsics::PAUSE),
            M::Lfence => self.plain_intrinsic(intrinsics::LFENCE),
            M::Mfence => self.plain_intrinsic(intrinsics::MFENCE),
            M::Sfence => self.plain_intrinsic(intrinsics::SFENCE),
            M::Cpuid => {
                let (a, c) = (self.read_gpr(Register::EAX)?, self.read_gpr(Register::ECX)?);
                let call = self.intrinsic(intrinsics::CPUID, &[a, c]);
                let results = [0, 1, 2, 3].map(|k| self.b.result(call, k));
                for (reg, v) in
                    [Register::EAX, Register::EBX, Register::ECX, Register::EDX].into_iter().zip(results)
                {
                    self.write_gpr(reg, v)?;
                }
                Ok(())
            }
            M::Rdtsc | M::Rdtscp => {
                let with_aux = ins.mnemonic() == M::Rdtscp;
                let id = if with_aux { intrinsics::RDTSCP } else { intrinsics::RDTSC };
                let call = self.intrinsic(id, &[]);
                let (lo, hi) = (self.b.result(call, 0), self.b.result(call, 1));
                let aux = with_aux.then(|| self.b.result(call, 2));
                self.write_gpr(Register::EAX, lo)?;
                self.write_gpr(Register::EDX, hi)?;
                match aux {
                    Some(aux) => self.write_gpr(Register::ECX, aux),
                    None => Ok(()),
                }
            }
            M::Xgetbv => {
                let c = self.read_gpr(Register::ECX)?;
                let call = self.intrinsic(intrinsics::XGETBV, &[c]);
                let (lo, hi) = (self.b.result(call, 0), self.b.result(call, 1));
                self.write_gpr(Register::EAX, lo)?;
                self.write_gpr(Register::EDX, hi)
            }
            M::Rdrand | M::Rdseed => {
                let id = if ins.mnemonic() == M::Rdrand { intrinsics::RDRAND } else { intrinsics::RDSEED };
                let ty = Ty::bits_of(self.op_bits(0)?);
                let call = self.intrinsic(id, &[]);
                let (bits, ok) = (self.b.result(call, 0), self.b.result(call, 1));
                let v = self.zx(ty, bits);
                self.write(0, v)?;
                self.set_flag(CF, ok);
                for flag in [OF, SF, ZF, AF, PF] {
                    self.set_flag_const(flag, false);
                }
                Ok(())
            }
            M::Crc32 => {
                let (crc, data) = (self.read(0)?, self.read(1)?);
                let id = match self.b.ty(data).bits() {
                    8 => intrinsics::CRC32_8,
                    16 => intrinsics::CRC32_16,
                    32 => intrinsics::CRC32_32,
                    _ => intrinsics::CRC32_64,
                };
                let ty = self.b.ty(crc);
                let crc = self.zx(Ty::I32, crc);
                let call = self.intrinsic(id, &[crc, data]);
                let r = self.b.result(call, 0);
                let r = self.zx(ty, r);
                self.write(0, r)
            }
            M::Andn => {
                let (a, b) = (self.read(1)?, self.read(2)?);
                let na = self.b.not(a);
                let r = self.b.and(na, b);
                self.write(0, r)?;
                self.flags_bmi(r, None)
            }
            M::Bextr => {
                let (s, control) = (self.read(1)?, self.read(2)?);
                let ty = self.b.ty(s);
                let start = self.b.trunc(Ty::I8, control);
                let len = self.b.extract(Ty::I8, control, 8);
                let shifted = self.b.lshr(s, start);
                let one = self.c(ty, 1);
                let high = self.b.shl(one, len);
                let mask = self.b.sub(high, one);
                let r = self.b.and(shifted, mask);
                self.write(0, r)?;
                self.flags_bmi(r, None)
            }
            M::Bzhi => {
                let (s, index) = (self.read(1)?, self.read(2)?);
                let ty = self.b.ty(s);
                let n = self.b.trunc(Ty::I8, index);
                let one = self.c(ty, 1);
                let high = self.b.shl(one, n);
                let mask = self.b.sub(high, one);
                let masked = self.b.and(s, mask);
                let width = self.c(Ty::I8, u64::from(ty.bits()));
                let keep = self.b.icmp(IntCC::Uge, n, width);
                let r = self.b.select(keep, s, masked);
                self.write(0, r)?;
                self.flags_bmi(r, Some(keep))
            }
            M::Blsi | M::Blsr | M::Blsmsk => {
                let s = self.read(1)?;
                let one = self.c(self.b.ty(s), 1);
                let r = match ins.mnemonic() {
                    M::Blsi => {
                        let n = self.b.neg(s);
                        self.b.and(n, s)
                    }
                    M::Blsr => {
                        let d = self.b.sub(s, one);
                        self.b.and(d, s)
                    }
                    _ => {
                        let d = self.b.sub(s, one);
                        self.b.xor(d, s)
                    }
                };
                self.write(0, r)?;
                let cf = if ins.mnemonic() == M::Blsi { self.is_nonzero(s) } else { self.is_zero(s) };
                self.flags_bmi(r, Some(cf))
            }
            M::Pdep | M::Pext => {
                let (s, mask) = (self.read(1)?, self.read(2)?);
                let ty = self.b.ty(s);
                let (s, mask) = (self.zx(Ty::I64, s), self.zx(Ty::I64, mask));
                let id = if ins.mnemonic() == M::Pdep { intrinsics::PDEP } else { intrinsics::PEXT };
                let call = self.intrinsic(id, &[s, mask]);
                let r = self.b.result(call, 0);
                let r = self.zx(ty, r);
                self.write(0, r)
            }
            M::Mulx => {
                let s = self.read(2)?;
                let bits = self.b.ty(s).bits();
                let d = self.read_gpr(data(bits))?;
                let lo = self.b.mul(d, s);
                let hi = self.b.mulhiu(d, s);
                // When both destinations are the same register it receives the high half.
                self.write(1, lo)?;
                self.write(0, hi)
            }
            M::Rorx => {
                let (s, count) = (self.read(1)?, self.read(2)?);
                let r = self.b.ror(s, count);
                self.write(0, r)
            }
            M::Sarx | M::Shlx | M::Shrx => {
                let (s, count) = (self.read(1)?, self.read(2)?);
                let bits = self.b.ty(s).bits();
                let count = self.b.trunc(Ty::I8, count);
                let mask = self.c(Ty::I8, u64::from(bits - 1));
                let count = self.b.and(count, mask);
                let r = match ins.mnemonic() {
                    M::Sarx => self.b.ashr(s, count),
                    M::Shlx => self.b.shl(s, count),
                    _ => self.b.lshr(s, count),
                };
                self.write(0, r)
            }
            M::Movsb
            | M::Movsw
            | M::Movsq
            | M::Stosb
            | M::Stosw
            | M::Stosd
            | M::Stosq
            | M::Lodsb
            | M::Lodsw
            | M::Lodsd
            | M::Lodsq
            | M::Scasb
            | M::Scasw
            | M::Scasd
            | M::Scasq
            | M::Cmpsb
            | M::Cmpsw
            | M::Cmpsq => self.string(),
            M::Movsd | M::Cmpsd if ins.is_string_instruction() => self.string(),
            _ if flags::condition_of(&ins).is_some() => self.conditional(),
            _ => self.exec_vector(),
        }
    }

    /// Two integer operands of the same width.
    fn read2(&mut self) -> R<(Inst, Inst)> {
        let (a, b) = (self.read(0)?, self.read(1)?);
        if self.b.ty(a) == self.b.ty(b) { Ok((a, b)) } else { Err(Bail) }
    }

    pub(crate) fn intrinsic(&mut self, id: u32, args: &[Inst]) -> Inst {
        self.class_of_last = Class::Intrinsic;
        self.b.intrinsic(id, args)
    }

    fn plain_intrinsic(&mut self, id: u32) -> R {
        self.intrinsic(id, &[]);
        Ok(())
    }

    /// `setcc` and `cmovcc`.
    fn conditional(&mut self) -> R {
        let cond = self.condition(self.ins.condition_code())?;
        if self.ins.op_count() == 1 {
            let v = self.b.zext(Ty::I8, cond);
            return self.write(0, v);
        }
        // `cmov` always reads its source and always writes its destination (a 32-bit destination
        // is zero-extended even when the condition is false).
        let (old, new) = self.read2()?;
        let v = self.b.select(cond, new, old);
        self.write(0, v)
    }

    fn lea(&mut self) -> R {
        let bits = self.op_bits(0)?;
        // A segment override does not apply to `lea`: only the address computation is used.
        let addr = self.ea_without_segment()?;
        if self.bitness == 32
            && bits == 32
            && self.ins.op0_kind() == OpKind::Register
            && let Some(loc) = regs::gpr_loc(self.ins.op0_register())
        {
            self.set(loc.root, addr);
            return Ok(());
        }
        let v = self.zx(Ty::bits_of(bits), addr);
        self.write(0, v)
    }

    fn extend(&mut self, signed: bool) -> R {
        let ty = Ty::bits_of(self.op_bits(0)?);
        let v = self.read(1)?;
        let r = match (self.b.ty(v) == ty, signed) {
            (true, _) => v,
            (false, true) => self.b.sext(ty, v),
            (false, false) => self.b.zext(ty, v),
        };
        self.write(0, r)
    }

    fn add(&mut self, with_carry: bool) -> R {
        if self.bitness == 32
            && !with_carry
            && self.ins.op0_kind() == OpKind::Register
            && self.ins.op0_register() == Register::ESP
            && matches!(self.ins.op1_kind(), OpKind::Immediate8to32 | OpKind::Immediate32)
        {
            let imm = (self.ins.immediate(1) as u32 as i32) as i64 as u64;
            let sp = self.get(RSP);
            let delta = self.c(Ty::I64, imm);
            let r64 = self.b.add(sp, delta);
            self.set(RSP, r64);
            let a32 = self.b.trunc(Ty::I32, sp);
            let b32 = self.c(Ty::I32, imm);
            let r32 = self.b.trunc(Ty::I32, r64);
            if self.live != 0 {
                self.flags_add(a32, b32, r32, None, true);
            }
            self.flag_src = FlagSrc::Result { r: r32 };
            return Ok(());
        }
        let (a, b) = self.read2()?;
        let carry = with_carry.then(|| self.get(regs::CF));
        let mut r = self.b.add(a, b);
        if let Some(carry) = carry {
            let carry = self.zx(self.b.ty(a), carry);
            r = self.b.add(r, carry);
        }
        self.write(0, r)?;
        self.flags_add(a, b, r, carry, true);
        self.flag_src = FlagSrc::Result { r };
        Ok(())
    }

    fn flags_add(&mut self, a: Inst, b: Inst, r: Inst, carry: Option<Inst>, with_cf: bool) {
        if self.want(CF | OF) {
            let carry = carry.unwrap_or_else(|| self.c(Ty::I1, 0));
            if with_cf && self.want(CF) {
                let v = self.b.add_carry(a, b, carry);
                self.set(regs::CF, v);
            }
            if self.want(OF) {
                let v = self.b.add_overflow(a, b, carry);
                self.set(regs::OF, v);
            }
        }
        self.flag_af(a, b, r);
        self.flags_zsp(r);
    }

    fn flags_sub(&mut self, a: Inst, b: Inst, r: Inst, borrow: Option<Inst>, with_cf: bool) {
        if self.want(CF | OF) {
            let borrow = borrow.unwrap_or_else(|| self.c(Ty::I1, 0));
            if with_cf && self.want(CF) {
                let v = self.b.sub_borrow(a, b, borrow);
                self.set(regs::CF, v);
            }
            if self.want(OF) {
                let v = self.b.sub_overflow(a, b, borrow);
                self.set(regs::OF, v);
            }
        }
        self.flag_af(a, b, r);
        self.flags_zsp(r);
    }

    /// `sub`, `sbb` and `cmp` (which does not store).
    fn sub(&mut self, with_borrow: bool, store: bool) -> R {
        if self.bitness == 32
            && !with_borrow
            && store
            && self.ins.op0_kind() == OpKind::Register
            && self.ins.op0_register() == Register::ESP
            && matches!(self.ins.op1_kind(), OpKind::Immediate8to32 | OpKind::Immediate32)
        {
            let imm = (self.ins.immediate(1) as u32 as i32) as i64 as u64;
            let sp = self.get(RSP);
            let delta = self.c(Ty::I64, imm);
            let r64 = self.b.sub(sp, delta);
            self.set(RSP, r64);
            let a32 = self.b.trunc(Ty::I32, sp);
            let b32 = self.c(Ty::I32, imm);
            let r32 = self.b.trunc(Ty::I32, r64);
            if self.live != 0 {
                self.flags_sub(a32, b32, r32, None, true);
            }
            self.flag_src = FlagSrc::Sub { a: a32, b: b32 };
            return Ok(());
        }
        let (a, b) = self.read2()?;
        let borrow = with_borrow.then(|| self.get(regs::CF));
        // A fused `cmp` whose flags are dead needs no subtraction at all.
        let needed = store || self.want(AF | ZF | SF | PF);
        let r = if needed {
            let mut r = self.b.sub(a, b);
            if let Some(borrow) = borrow {
                let borrow = self.zx(self.b.ty(a), borrow);
                r = self.b.sub(r, borrow);
            }
            if store {
                self.write(0, r)?;
            }
            self.flags_sub(a, b, r, borrow, true);
            r
        } else {
            let r = a;
            if self.want(CF | OF) {
                self.flags_sub(a, b, r, borrow, true);
            }
            r
        };
        self.flag_src = if with_borrow { FlagSrc::Result { r } } else { FlagSrc::Sub { a, b } };
        Ok(())
    }

    /// Flags of `a - b` when nothing is stored (`scas`, `cmps`).
    pub(crate) fn compare_flags(&mut self, a: Inst, b: Inst) {
        if self.live != 0 {
            let r = self.b.sub(a, b);
            self.flags_sub(a, b, r, None, true);
        }
    }

    fn inc_dec(&mut self, inc: bool) -> R {
        let a = self.read(0)?;
        let one = self.c(self.b.ty(a), 1);
        let r = if inc { self.b.add(a, one) } else { self.b.sub(a, one) };
        self.write(0, r)?;
        // CF is not touched.
        if inc {
            self.flags_add(a, one, r, None, false);
        } else {
            self.flags_sub(a, one, r, None, false);
        }
        self.flag_src = FlagSrc::Result { r };
        Ok(())
    }

    fn neg(&mut self) -> R {
        let a = self.read(0)?;
        let zero = self.zero_like(a);
        let r = self.b.neg(a);
        self.write(0, r)?;
        self.flags_sub(zero, a, r, None, true);
        self.flag_src = FlagSrc::Sub { a: zero, b: a };
        Ok(())
    }

    fn logic(&mut self, op: Op, store: bool) -> R {
        if self.bitness == 32
            && store
            && op == Op::And
            && self.ins.op0_kind() == OpKind::Register
            && self.ins.op0_register() == Register::ESP
            && matches!(self.ins.op1_kind(), OpKind::Immediate8to32 | OpKind::Immediate32)
        {
            let mask = (self.ins.immediate(1) as u32 as i32) as i64 as u64;
            let sp = self.get(RSP);
            let rhs = self.c(Ty::I64, mask);
            let r64 = self.b.and(sp, rhs);
            self.set(RSP, r64);
            let r32 = self.b.trunc(Ty::I32, r64);
            self.set_flag_const(CF, false);
            self.set_flag_const(OF, false);
            self.undef_flags(AF);
            self.flags_zsp(r32);
            self.flag_src = FlagSrc::Logic { r: r32 };
            return Ok(());
        }
        let (a, b) = self.read2()?;
        let r = self.b.binary(op, a, b);
        if store {
            self.write(0, r)?;
        }
        self.set_flag_const(CF, false);
        self.set_flag_const(OF, false);
        self.undef_flags(AF);
        self.flags_zsp(r);
        self.flag_src = FlagSrc::Logic { r };
        Ok(())
    }

    /// Flags of the BMI instructions: ZF and SF from the result, OF clear, CF as given (clear
    /// when `None`), and whatever iced lists as undefined or cleared.
    fn flags_bmi(&mut self, r: Inst, cf: Option<Inst>) -> R {
        if self.want(ZF) {
            let v = self.is_zero(r);
            self.set(regs::ZF, v);
        }
        if self.want(SF) {
            let v = self.msb(r);
            self.set(regs::SF, v);
        }
        match cf {
            Some(cf) => self.set_flag(CF, cf),
            None => self.set_flag_const(CF, false),
        }
        self.set_flag_const(OF, false);
        let cleared = flags::mask(self.ins.rflags_cleared());
        for flag in [ZF, SF, PF, AF] {
            if cleared & flag != 0 {
                self.set_flag_const(flag, false);
            }
        }
        self.undef_flags_of_instruction();
        Ok(())
    }

    // ---- stack ----

    pub(crate) fn push_value(&mut self, value: Inst) {
        let bytes = u64::from(self.b.ty(value).bits() / 8);
        let sp = self.get(RSP);
        let size = self.c(Ty::I64, bytes);
        let sp = self.b.sub(sp, size);
        self.b.store(sp, value);
        self.set(RSP, sp);
    }

    fn push(&mut self) -> R {
        // The operand is read before RSP changes (`push rsp` stores the old value).
        let value = self.read(0)?;
        if !matches!(self.b.ty(value).bits(), 16 | 32 | 64) {
            return Err(Bail);
        }
        self.push_value(value);
        Ok(())
    }

    fn pop(&mut self) -> R {
        let bits = self.op_bits(0)?;
        if !matches!(bits, 16 | 32 | 64) {
            return Err(Bail);
        }
        let sp = self.get(RSP);
        let value = self.b.load(Ty::bits_of(bits), sp);
        let size = self.c(Ty::I64, u64::from(bits / 8));
        let sp = self.b.add(sp, size);
        self.set(RSP, sp);
        // A memory destination is addressed with the incremented RSP; `pop rsp` keeps the value.
        self.write(0, value)
    }

    fn leave(&mut self) -> R {
        let bp = self.get(RBP);
        let is_32 = self.ins.code() == Code::Leaved;
        let saved = if is_32 {
            let v = self.b.load(Ty::I32, bp);
            self.b.zext(Ty::I64, v)
        } else {
            self.b.load(Ty::I64, bp)
        };
        let step = self.c(Ty::I64, if is_32 { 4 } else { 8 });
        let sp = self.b.add(bp, step);
        self.set(RSP, sp);
        self.set(RBP, saved);
        Ok(())
    }

    fn enter(&mut self) -> R {
        let level = u32::from(self.ins.immediate8_2nd() & 31);
        let mut bp = self.get(RBP);
        self.push_value(bp);
        let frame = self.get(RSP);
        if level > 0 {
            // Copy the enclosing frame pointers, then push the new one.
            let eight = self.c(Ty::I64, 8);
            for _ in 1..level {
                bp = self.b.sub(bp, eight);
                let link = self.b.load(Ty::I64, bp);
                self.push_value(link);
            }
            self.push_value(frame);
        }
        self.set(RBP, frame);
        let sp = self.get(RSP);
        let size = self.c(Ty::I64, u64::from(self.ins.immediate16()));
        let sp = self.b.sub(sp, size);
        self.set(RSP, sp);
        Ok(())
    }

    fn lahf(&mut self) -> R {
        // SF:ZF:0:AF:0:PF:1:CF
        let mut value = self.c(Ty::I8, 2);
        for (reg, index) in [(regs::CF, 0), (regs::PF, 2), (regs::AF, 4), (regs::ZF, 6), (regs::SF, 7)] {
            let flag = self.get(reg);
            let flag = self.b.zext(Ty::I8, flag);
            let flag = if index == 0 {
                flag
            } else {
                let count = self.c(Ty::I8, index);
                self.b.shl(flag, count)
            };
            value = self.b.or(value, flag);
        }
        self.write_gpr(Register::AH, value)
    }

    // ---- exchange ----

    fn cmpxchg(&mut self) -> R {
        let (dest, src) = self.read2()?;
        let bits = self.b.ty(dest).bits();
        let accumulator = regs::gpr_loc(acc(bits)).ok_or(Bail)?;
        let a = self.read_loc(accumulator);
        let equal = self.b.icmp(IntCC::Eq, a, dest);
        // A memory destination is always written (with its old value when the comparison fails);
        // a register destination only on success, so a failed 32-bit form keeps its upper half.
        if self.is_mem(0) {
            let stored = self.b.select(equal, src, dest);
            self.store_mem(stored)?;
        } else {
            let loc = regs::gpr_loc(self.ins.op0_register()).ok_or(Bail)?;
            let old = self.get(loc.root);
            self.write_loc(loc, src);
            let written = self.get(loc.root);
            let root = self.b.select(equal, written, old);
            self.set(loc.root, root);
        }
        // The accumulator is written only when the comparison fails: a 32-bit one keeps the upper
        // half of RAX on success.
        let old_root = self.get(RAX);
        let loaded = match bits {
            64 => dest,
            32 => self.b.zext(Ty::I64, dest),
            _ => self.b.insert(old_root, dest, 0),
        };
        let new_root = self.b.select(equal, old_root, loaded);
        self.set(RAX, new_root);
        let r = self.b.sub(a, dest);
        self.flags_sub(a, dest, r, None, true);
        Ok(())
    }

    /// `cmpxchg8b` / `cmpxchg16b`.
    fn cmpxchg_wide(&mut self) -> R {
        let ty = self.mem_ty()?;
        let half = ty.bits() / 2;
        if !matches!(half, 32 | 64) || !self.is_mem(0) {
            return Err(Bail);
        }
        let half_ty = Ty::bits_of(half);
        let m = self.load_mem(ty)?;
        let (hi, lo) = (self.read_gpr(data(half))?, self.read_gpr(acc(half))?);
        let expected = self.b.concat(hi, lo);
        let equal = self.b.icmp(IntCC::Eq, m, expected);
        let (c, b) = (self.get(RCX), self.get(RBX));
        let (c, b) = (self.zx(half_ty, c), self.zx(half_ty, b));
        let replacement = self.b.concat(c, b);
        let stored = self.b.select(equal, replacement, m);
        self.store_mem(stored)?;
        // RDX:RAX receive the memory value only on failure (32-bit halves then zero-extend).
        for (root, offset) in [(RAX, 0), (RDX, half)] {
            let old = self.get(root);
            let part = self.b.extract(half_ty, m, offset);
            let part = self.zx(Ty::I64, part);
            let new = self.b.select(equal, old, part);
            self.set(root, new);
        }
        self.set_flag(ZF, equal);
        Ok(())
    }

    // ---- multiplication and division ----

    /// One-operand `mul` / `imul`: the double-width product of the accumulator and the operand.
    fn mul_wide(&mut self, signed: bool) -> R {
        let s = self.read(0)?;
        let ty = self.b.ty(s);
        let bits = ty.bits();
        let a = self.read_gpr(acc(bits))?;
        let overflow = if bits == 8 {
            let (a, s) = if signed {
                (self.b.sext(Ty::I16, a), self.b.sext(Ty::I16, s))
            } else {
                (self.b.zext(Ty::I16, a), self.b.zext(Ty::I16, s))
            };
            let product = self.b.mul(a, s);
            self.write_gpr(Register::AX, product)?;
            if !self.want(CF | OF) {
                None
            } else if signed {
                let low = self.b.trunc(Ty::I8, product);
                let low = self.b.sext(Ty::I16, low);
                Some(self.b.icmp(IntCC::Ne, low, product))
            } else {
                let high = self.b.extract(Ty::I8, product, 8);
                Some(self.is_nonzero(high))
            }
        } else {
            let lo = self.b.mul(a, s);
            let hi = if signed { self.b.mulhis(a, s) } else { self.b.mulhiu(a, s) };
            self.write_gpr(acc(bits), lo)?;
            self.write_gpr(data(bits), hi)?;
            if !self.want(CF | OF) {
                None
            } else if signed {
                let count = self.c(Ty::I8, u64::from(bits - 1));
                let sign = self.b.ashr(lo, count);
                Some(self.b.icmp(IntCC::Ne, hi, sign))
            } else {
                Some(self.is_nonzero(hi))
            }
        };
        if let Some(overflow) = overflow {
            self.set_flag(CF, overflow);
            self.set_flag(OF, overflow);
        }
        self.undef_flags_of_instruction();
        Ok(())
    }

    /// Two- and three-operand `imul`: the truncated signed product.
    fn imul(&mut self) -> R {
        let (a, b) = if self.ins.op_count() == 3 { (self.read(1)?, self.read(2)?) } else { self.read2()? };
        if self.b.ty(a) != self.b.ty(b) {
            return Err(Bail);
        }
        let r = self.b.mul(a, b);
        self.write(0, r)?;
        if self.want(CF | OF) {
            let hi = self.b.mulhis(a, b);
            let count = self.c(Ty::I8, u64::from(self.b.ty(a).bits() - 1));
            let sign = self.b.ashr(r, count);
            let overflow = self.b.icmp(IntCC::Ne, hi, sign);
            self.set_flag(CF, overflow);
            self.set_flag(OF, overflow);
        }
        self.undef_flags_of_instruction();
        Ok(())
    }

    /// `div` / `idiv`: a double-width dividend, `#DE` when the divisor is zero (the IR division
    /// traps) or the quotient does not fit (`trapif`).
    fn div(&mut self, signed: bool) -> R {
        let s = self.read(0)?;
        let ty = self.b.ty(s);
        let bits = ty.bits();
        let wide = Ty::bits_of(bits * 2);
        let dividend = if bits == 8 {
            self.read_gpr(Register::AX)?
        } else {
            let (hi, lo) = (self.read_gpr(data(bits))?, self.read_gpr(acc(bits))?);
            self.b.concat(hi, lo)
        };
        let divisor = if signed { self.b.sext(wide, s) } else { self.b.zext(wide, s) };
        let quotient = if signed { self.b.sdiv(dividend, divisor) } else { self.b.udiv(dividend, divisor) };
        let low = self.b.trunc(ty, quotient);
        let fits = if signed { self.b.sext(wide, low) } else { self.b.zext(wide, low) };
        let overflow = self.b.icmp(IntCC::Ne, fits, quotient);
        self.b.trap_if(overflow, TrapKind::DivideError);
        let remainder = if signed { self.b.srem(dividend, divisor) } else { self.b.urem(dividend, divisor) };
        let remainder = self.b.trunc(ty, remainder);
        if bits == 8 {
            let ax = self.b.concat(remainder, low);
            self.write_gpr(Register::AX, ax)?;
        } else {
            self.write_gpr(acc(bits), low)?;
            self.write_gpr(data(bits), remainder)?;
        }
        self.undef_flags_of_instruction();
        Ok(())
    }

    // ---- shifts and rotates ----

    /// The count of a shift or rotate: `Ok(Ok(n))` for an immediate (masked), `Ok(Err(v))` for
    /// `cl` (masked, 8 bits).
    fn shift_count(&mut self, operand: u32, bits: u32) -> R<Result<u32, Inst>> {
        if let Some(count) = flags::immediate_count(&self.ins, operand, bits) {
            return Ok(Ok(count));
        }
        if !(self.is_reg(operand) && self.ins.op_register(operand) == Register::CL) {
            return Err(Bail);
        }
        let cl = self.read_gpr(Register::CL)?;
        let mask = self.c(Ty::I8, if bits == 64 { 63 } else { 31 });
        Ok(Err(self.b.and(cl, mask)))
    }

    /// A shift or rotate by a zero immediate: nothing changes, except that a 32-bit register
    /// destination is still written, which clears the upper half of its root.
    fn zero_count(&mut self, a: Inst) -> R {
        if self.is_reg(0) && self.b.ty(a) == Ty::I32 {
            self.write(0, a)?;
        }
        Ok(())
    }

    /// Writes `flag` as `new`, or leaves it alone when `unchanged` (a zero count) holds.
    fn set_flag_unless(&mut self, flag: u8, unchanged: Inst, new: Inst) {
        if self.want(flag) {
            let reg = regs::STATUS_FLAGS[flag.trailing_zeros() as usize];
            let old = self.get(reg);
            let v = self.b.select(unchanged, old, new);
            self.set(reg, v);
        }
    }

    fn undef_flag(&mut self) -> Inst {
        self.b.undef(Ty::I1, UndefReason::Flag)
    }

    fn shift(&mut self, kind: Shift) -> R {
        let a = self.read(0)?;
        let ty = self.b.ty(a);
        let bits = ty.bits();
        let apply = |l: &mut Self, count: Inst| match kind {
            Shift::Shl => l.b.shl(a, count),
            Shift::Shr => l.b.lshr(a, count),
            Shift::Sar => l.b.ashr(a, count),
        };
        match self.shift_count(1, bits)? {
            Ok(0) => self.zero_count(a),
            Ok(count) => {
                let amount = self.c(Ty::I8, u64::from(count));
                let r = apply(self, amount);
                self.write(0, r)?;
                let cf = if self.want(CF | OF) {
                    Some(match kind {
                        // CF of a logical shift by the operand width or more is undefined.
                        Shift::Shl | Shift::Shr if count >= bits => self.undef_flag(),
                        Shift::Shl => self.bit(a, bits - count),
                        Shift::Shr => self.bit(a, count - 1),
                        Shift::Sar => self.bit(a, (count - 1).min(bits - 1)),
                    })
                } else {
                    None
                };
                if let Some(cf) = cf {
                    self.set_flag(CF, cf);
                    if self.want(OF) {
                        let of = match kind {
                            _ if count != 1 => self.undef_flag(),
                            Shift::Shl => {
                                let top = self.msb(r);
                                self.b.xor(top, cf)
                            }
                            Shift::Shr => self.msb(a),
                            Shift::Sar => self.c(Ty::I1, 0),
                        };
                        self.set_flag(OF, of);
                    }
                }
                self.undef_flags(AF);
                self.flags_zsp(r);
                Ok(())
            }
            Err(count) => {
                let r = apply(self, count);
                self.write(0, r)?;
                if self.live == 0 {
                    return Ok(());
                }
                let unchanged = self.is_zero(count);
                if self.want(CF | OF) {
                    let one = self.c(Ty::I8, 1);
                    let cf = match kind {
                        Shift::Shl => {
                            let width = self.c(Ty::I8, u64::from(bits));
                            let back = self.b.sub(width, count);
                            let moved = self.b.lshr(a, back);
                            self.b.trunc(Ty::I1, moved)
                        }
                        Shift::Shr | Shift::Sar => {
                            let less = self.b.sub(count, one);
                            let moved =
                                if kind == Shift::Shr { self.b.lshr(a, less) } else { self.b.ashr(a, less) };
                            self.b.trunc(Ty::I1, moved)
                        }
                    };
                    // Only 8- and 16-bit operands can be shifted by their width or more.
                    let cf = if bits < 32 && kind != Shift::Sar {
                        let width = self.c(Ty::I8, u64::from(bits));
                        let out = self.b.icmp(IntCC::Uge, count, width);
                        let undef = self.undef_flag();
                        self.b.select(out, undef, cf)
                    } else {
                        cf
                    };
                    self.set_flag_unless(CF, unchanged, cf);
                    if self.want(OF) {
                        let of = match kind {
                            Shift::Shl => {
                                let top = self.msb(r);
                                self.b.xor(top, cf)
                            }
                            Shift::Shr => self.msb(a),
                            Shift::Sar => self.c(Ty::I1, 0),
                        };
                        let single = self.b.icmp(IntCC::Eq, count, one);
                        let undef = self.undef_flag();
                        let of = self.b.select(single, of, undef);
                        self.set_flag_unless(OF, unchanged, of);
                    }
                }
                if self.want(AF) {
                    let undef = self.undef_flag();
                    self.set_flag_unless(AF, unchanged, undef);
                }
                if self.want(ZF) {
                    let v = self.is_zero(r);
                    self.set_flag_unless(ZF, unchanged, v);
                }
                if self.want(SF) {
                    let v = self.msb(r);
                    self.set_flag_unless(SF, unchanged, v);
                }
                if self.want(PF) {
                    let v = self.b.parity(r);
                    self.set_flag_unless(PF, unchanged, v);
                }
                Ok(())
            }
        }
    }

    /// OF of a rotate by one: for `rol`/`rcl` the top bit of the result differs from the new CF,
    /// for `ror`/`rcr` the two top bits of the result differ.
    fn rotate_overflow(&mut self, left: bool, r: Inst, cf: Inst) -> Inst {
        let top = self.msb(r);
        if left {
            self.b.xor(top, cf)
        } else {
            let bits = self.b.ty(r).bits();
            let next = self.bit(r, bits - 2);
            self.b.xor(top, next)
        }
    }

    /// Writes CF and OF of a rotate. `single` says whether the count is one (OF is defined only
    /// then); `unchanged` is the zero-count test of a variable rotate.
    fn rotate_flags(
        &mut self,
        left: bool,
        r: Inst,
        cf: Inst,
        single: Result<bool, Inst>,
        unchanged: Option<Inst>,
    ) {
        match unchanged {
            Some(unchanged) => self.set_flag_unless(CF, unchanged, cf),
            None => self.set_flag(CF, cf),
        }
        if !self.want(OF) {
            return;
        }
        let of = match single {
            Ok(false) => self.undef_flag(),
            Ok(true) => self.rotate_overflow(left, r, cf),
            Err(single) => {
                let of = self.rotate_overflow(left, r, cf);
                let undef = self.undef_flag();
                self.b.select(single, of, undef)
            }
        };
        match unchanged {
            Some(unchanged) => self.set_flag_unless(OF, unchanged, of),
            None => self.set_flag(OF, of),
        }
    }

    fn rotate(&mut self, left: bool) -> R {
        let a = self.read(0)?;
        let bits = self.b.ty(a).bits();
        let count = self.shift_count(1, bits)?;
        let amount = match count {
            Ok(0) => return self.zero_count(a),
            Ok(count) => self.c(Ty::I8, u64::from(count)),
            Err(count) => count,
        };
        // The IR rotates by the count modulo the width, as the CPU does after masking.
        let r = if left { self.b.rol(a, amount) } else { self.b.ror(a, amount) };
        self.write(0, r)?;
        if !self.want(CF | OF) {
            return Ok(());
        }
        let cf = if left { self.bit(r, 0) } else { self.msb(r) };
        match count {
            Ok(count) => self.rotate_flags(left, r, cf, Ok(count == 1), None),
            Err(count) => {
                let unchanged = self.is_zero(count);
                let one = self.c(Ty::I8, 1);
                let single = self.b.icmp(IntCC::Eq, count, one);
                self.rotate_flags(left, r, cf, Err(single), Some(unchanged));
            }
        }
        Ok(())
    }

    /// `rcl` / `rcr`: a rotate of the operand extended by CF on top.
    fn rotate_through_carry(&mut self, left: bool) -> R {
        let a = self.read(0)?;
        let ty = self.b.ty(a);
        let bits = ty.bits();
        let count = self.shift_count(1, bits)?;
        let amount = match count {
            Ok(0) => return self.zero_count(a),
            Ok(count) => self.c(Ty::I8, u64::from(count)),
            Err(count) => count,
        };
        let carry = self.get(regs::CF);
        let wide = self.b.concat(carry, a);
        // A rotate of `bits + 1` bits by the count modulo `bits + 1`.
        let rotated = if left { self.b.rol(wide, amount) } else { self.b.ror(wide, amount) };
        let r = self.b.trunc(ty, rotated);
        self.write(0, r)?;
        if !self.want(CF | OF) {
            return Ok(());
        }
        let cf = self.b.extract(Ty::I1, rotated, bits);
        match count {
            Ok(count) => self.rotate_flags(left, r, cf, Ok(count == 1), None),
            Err(count) => {
                let unchanged = self.is_zero(count);
                let one = self.c(Ty::I8, 1);
                let single = self.b.icmp(IntCC::Eq, count, one);
                self.rotate_flags(left, r, cf, Err(single), Some(unchanged));
            }
        }
        Ok(())
    }

    fn shift_double(&mut self, left: bool) -> R {
        let (a, b) = self.read2()?;
        let ty = self.b.ty(a);
        let bits = ty.bits();
        let count = self.shift_count(2, bits)?;
        let amount = match count {
            Ok(0) => return self.zero_count(a),
            Ok(count) if count > bits => {
                // A 16-bit operand shifted by more than 16: result and flags are undefined.
                let r = self.b.undef(ty, UndefReason::Value);
                self.write(0, r)?;
                self.undef_flags(flags::ALL);
                return Ok(());
            }
            Ok(count) => self.c(Ty::I8, u64::from(count)),
            Err(count) => count,
        };
        let width = self.c(Ty::I8, u64::from(bits));
        let one = self.c(Ty::I8, 1);
        let (mut r, mut cf) = if left {
            let wide = self.b.concat(a, b);
            let shifted = self.b.shl(wide, amount);
            let r = self.b.extract(ty, shifted, bits);
            let back = self.b.sub(width, amount);
            let moved = self.b.lshr(a, back);
            (r, self.b.trunc(Ty::I1, moved))
        } else {
            let wide = self.b.concat(b, a);
            let shifted = self.b.lshr(wide, amount);
            let r = self.b.trunc(ty, shifted);
            let less = self.b.sub(amount, one);
            let moved = self.b.lshr(a, less);
            (r, self.b.trunc(Ty::I1, moved))
        };
        let top_changed = |l: &mut Self, r: Inst| {
            let (new, old) = (l.msb(r), l.msb(a));
            l.b.xor(new, old)
        };
        match count {
            Ok(count) => {
                self.write(0, r)?;
                self.set_flag(CF, cf);
                if self.want(OF) {
                    let of = if count == 1 { top_changed(self, r) } else { self.undef_flag() };
                    self.set_flag(OF, of);
                }
                self.undef_flags(AF);
                self.flags_zsp(r);
            }
            Err(count) => {
                // Only a 16-bit operand can be shifted by more than its width.
                let beyond = (bits == 16).then(|| self.b.icmp(IntCC::Ugt, count, width));
                if let Some(beyond) = beyond {
                    let undef = self.b.undef(ty, UndefReason::Value);
                    r = self.b.select(beyond, undef, r);
                    let undef = self.undef_flag();
                    cf = self.b.select(beyond, undef, cf);
                }
                self.write(0, r)?;
                if self.live == 0 {
                    return Ok(());
                }
                let unchanged = self.is_zero(count);
                self.set_flag_unless(CF, unchanged, cf);
                if self.want(OF) {
                    let of = top_changed(self, r);
                    let single = self.b.icmp(IntCC::Eq, count, one);
                    let undef = self.undef_flag();
                    let of = self.b.select(single, of, undef);
                    self.set_flag_unless(OF, unchanged, of);
                }
                if self.want(AF) {
                    let undef = self.undef_flag();
                    self.set_flag_unless(AF, unchanged, undef);
                }
                let defined = |l: &mut Self, v: Inst| match beyond {
                    Some(beyond) => {
                        let undef = l.undef_flag();
                        l.b.select(beyond, undef, v)
                    }
                    None => v,
                };
                if self.want(ZF) {
                    let v = self.is_zero(r);
                    let v = defined(self, v);
                    self.set_flag_unless(ZF, unchanged, v);
                }
                if self.want(SF) {
                    let v = self.msb(r);
                    let v = defined(self, v);
                    self.set_flag_unless(SF, unchanged, v);
                }
                if self.want(PF) {
                    let v = self.b.parity(r);
                    let v = defined(self, v);
                    self.set_flag_unless(PF, unchanged, v);
                }
            }
        }
        Ok(())
    }

    // ---- bit tests and scans ----

    fn bit_op(&mut self, op: BitOp) -> R {
        let bits = self.op_bits(0)?;
        let ty = Ty::bits_of(bits);
        let offset = self.read(1)?;
        let (value, addr) = if self.is_mem(0) && self.is_reg(1) {
            // A register offset addresses the bit string that starts at the operand: the word
            // accessed is `floor(offset / bits)` words away (signed).
            let wide = self.sx(Ty::I64, offset);
            let word_shift = self.c(Ty::I8, u64::from(bits.trailing_zeros()));
            let word = self.b.ashr(wide, word_shift);
            let byte_shift = self.c(Ty::I8, u64::from((bits / 8).trailing_zeros()));
            let displacement = self.b.shl(word, byte_shift);
            let addr = self.ea_plus(displacement)?;
            (self.b.load(ty, addr), Some(addr))
        } else if self.is_mem(0) {
            let addr = self.ea()?;
            (self.b.load(ty, addr), Some(addr))
        } else {
            (self.read(0)?, None)
        };
        let offset = self.zx(ty, offset);
        let mask = self.c(ty, u64::from(bits - 1));
        let index = self.b.and(offset, mask);
        let moved = self.b.lshr(value, index);
        let cf = self.b.trunc(Ty::I1, moved);
        if op != BitOp::Test {
            let one = self.c(ty, 1);
            let selected = self.b.shl(one, index);
            let r = match op {
                BitOp::Set => self.b.or(value, selected),
                BitOp::Complement => self.b.xor(value, selected),
                _ => {
                    let others = self.b.not(selected);
                    self.b.and(value, others)
                }
            };
            match addr {
                Some(addr) => {
                    self.b.store(addr, r);
                }
                None => self.write(0, r)?,
            }
        }
        self.set_flag(CF, cf);
        self.undef_flags_of_instruction();
        self.flag_src = FlagSrc::Carry { c: cf };
        Ok(())
    }

    /// `bsf` / `bsr`. A zero source leaves the destination unchanged: Intel documents it as
    /// undefined, AMD as unchanged, and both leave the whole 64-bit register alone even in the
    /// 32-bit form (measured, see docs/internals/TESTKIT.md).
    fn bit_scan(&mut self, reverse: bool) -> R {
        let s = self.read(1)?;
        let ty = self.b.ty(s);
        let bits = ty.bits();
        let zero = self.is_zero(s);
        let index = if reverse {
            let leading = self.b.clz(s);
            let top = self.c(ty, u64::from(bits - 1));
            self.b.sub(top, leading)
        } else {
            self.b.ctz(s)
        };
        let loc = regs::gpr_loc(self.ins.op0_register()).ok_or(Bail)?;
        let old = self.get(loc.root);
        let new = match bits {
            64 => index,
            32 => self.b.zext(Ty::I64, index),
            _ => self.b.insert(old, index, 0),
        };
        let v = self.b.select(zero, old, new);
        self.set(loc.root, v);
        self.set_flag(ZF, zero);
        self.undef_flags_of_instruction();
        Ok(())
    }

    /// `tzcnt` / `lzcnt`.
    fn count_zeros(&mut self, op: Op) -> R {
        let s = self.read(1)?;
        let r = self.b.unary(op, s);
        self.write(0, r)?;
        if self.want(CF) {
            let v = self.is_zero(s);
            self.set(regs::CF, v);
        }
        if self.want(ZF) {
            let v = self.is_zero(r);
            self.set(regs::ZF, v);
        }
        self.undef_flags_of_instruction();
        Ok(())
    }

    // ---- conditional jumps ----

    /// The condition under which the current conditional jump is taken, with the side effects of
    /// the `loop` family (the count register is decremented without touching the flags).
    pub(crate) fn jump_condition(&mut self) -> R<Inst> {
        let ins = self.ins;
        let counter = |code: Code| match code {
            Code::Loop_rel8_64_RCX
            | Code::Loope_rel8_64_RCX
            | Code::Loopne_rel8_64_RCX
            | Code::Jrcxz_rel8_64 => Some(Register::RCX),
            Code::Loop_rel8_64_ECX
            | Code::Loope_rel8_64_ECX
            | Code::Loopne_rel8_64_ECX
            | Code::Jecxz_rel8_64
            | Code::Loop_rel8_32_ECX
            | Code::Loope_rel8_32_ECX
            | Code::Loopne_rel8_32_ECX
            | Code::Jecxz_rel8_32 => Some(Register::ECX),
            _ => None,
        };
        match ins.mnemonic() {
            M::Jrcxz | M::Jecxz => {
                let count = self.read_gpr(counter(ins.code()).ok_or(Bail)?)?;
                Ok(self.is_zero(count))
            }
            M::Loop | M::Loope | M::Loopne => {
                let reg = counter(ins.code()).ok_or(Bail)?;
                let count = self.read_gpr(reg)?;
                let one = self.c(self.b.ty(count), 1);
                let count = self.b.sub(count, one);
                self.write_gpr(reg, count)?;
                let more = self.is_nonzero(count);
                Ok(match ins.mnemonic() {
                    M::Loop => more,
                    M::Loope => {
                        let zf = self.get(regs::ZF);
                        self.b.and(more, zf)
                    }
                    _ => {
                        let zf = self.get(regs::ZF);
                        let clear = self.b.not(zf);
                        self.b.and(more, clear)
                    }
                })
            }
            _ => self.condition(ins.condition_code()),
        }
    }
}
