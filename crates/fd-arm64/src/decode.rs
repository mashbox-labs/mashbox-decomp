//! Pure-Rust AArch64 (A64) 32-bit fixed-width instruction decoder.
//!
//! Decodes ARMv8-A, ARMv8.3-A (PAC), and ARMv8.5-A (BTI) instructions into a compact [`Inst`]
//! representation used by discovery, disassembly formatting, and IR lifting. Unrecognized
//! encodings decode to [`Op::Unimplemented`] (never panicking).

/// A decoded A64 instruction at `pc`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Inst {
    pub raw: u32,
    pub pc: u64,
    pub op: Op,
}

/// Operand register width (32-bit `W` or 64-bit `X`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Width {
    W32,
    W64,
}

impl Width {
    #[inline]
    pub const fn from_sf(sf: u32) -> Width {
        if sf != 0 { Width::W64 } else { Width::W32 }
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            Width::W32 => 32,
            Width::W64 => 64,
        }
    }
}

/// AArch64 4-bit condition code (`EQ`..`NV`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum Cond {
    Eq = 0x0,
    Ne = 0x1,
    Cs = 0x2,
    Cc = 0x3,
    Mi = 0x4,
    Pl = 0x5,
    Vs = 0x6,
    Vc = 0x7,
    Hi = 0x8,
    Ls = 0x9,
    Ge = 0xa,
    Lt = 0xb,
    Gt = 0xc,
    Le = 0xd,
    Al = 0xe,
    Nv = 0xf,
}

impl Cond {
    #[inline]
    pub const fn from_u8(v: u8) -> Cond {
        match v & 0xf {
            0x0 => Cond::Eq,
            0x1 => Cond::Ne,
            0x2 => Cond::Cs,
            0x3 => Cond::Cc,
            0x4 => Cond::Mi,
            0x5 => Cond::Pl,
            0x6 => Cond::Vs,
            0x7 => Cond::Vc,
            0x8 => Cond::Hi,
            0x9 => Cond::Ls,
            0xa => Cond::Ge,
            0xb => Cond::Lt,
            0xc => Cond::Gt,
            0xd => Cond::Le,
            0xe => Cond::Al,
            _ => Cond::Nv,
        }
    }

    #[inline]
    pub const fn invert(self) -> Cond {
        Cond::from_u8((self as u8) ^ 1)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Cond::Eq => "eq",
            Cond::Ne => "ne",
            Cond::Cs => "hs",
            Cond::Cc => "lo",
            Cond::Mi => "mi",
            Cond::Pl => "pl",
            Cond::Vs => "vs",
            Cond::Vc => "vc",
            Cond::Hi => "hi",
            Cond::Ls => "ls",
            Cond::Ge => "ge",
            Cond::Lt => "lt",
            Cond::Gt => "gt",
            Cond::Le => "le",
            Cond::Al => "al",
            Cond::Nv => "nv",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

impl ShiftKind {
    pub const fn name(self) -> &'static str {
        match self {
            ShiftKind::Lsl => "lsl",
            ShiftKind::Lsr => "lsr",
            ShiftKind::Asr => "asr",
            ShiftKind::Ror => "ror",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ExtendKind {
    Uxtb,
    Uxth,
    Uxtw,
    Uxtx,
    Sxtb,
    Sxth,
    Sxtw,
    Sxtx,
}

impl ExtendKind {
    pub const fn from_u8(v: u8) -> ExtendKind {
        match v & 7 {
            0 => ExtendKind::Uxtb,
            1 => ExtendKind::Uxth,
            2 => ExtendKind::Uxtw,
            3 => ExtendKind::Uxtx,
            4 => ExtendKind::Sxtb,
            5 => ExtendKind::Sxth,
            6 => ExtendKind::Sxtw,
            _ => ExtendKind::Sxtx,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            ExtendKind::Uxtb => "uxtb",
            ExtendKind::Uxth => "uxth",
            ExtendKind::Uxtw => "uxtw",
            ExtendKind::Uxtx => "uxtx",
            ExtendKind::Sxtb => "sxtb",
            ExtendKind::Sxth => "sxth",
            ExtendKind::Sxtw => "sxtw",
            ExtendKind::Sxtx => "sxtx",
        }
    }

    #[inline]
    pub const fn is_signed(self) -> bool {
        matches!(self, ExtendKind::Sxtb | ExtendKind::Sxth | ExtendKind::Sxtw | ExtendKind::Sxtx)
    }

    #[inline]
    pub const fn src_bits(self) -> u32 {
        match self {
            ExtendKind::Uxtb | ExtendKind::Sxtb => 8,
            ExtendKind::Uxth | ExtendKind::Sxth => 16,
            ExtendKind::Uxtw | ExtendKind::Sxtw => 32,
            ExtendKind::Uxtx | ExtendKind::Sxtx => 64,
        }
    }
}

/// Memory access size in bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MemSize {
    B8,
    H16,
    W32,
    X64,
    Q128,
}

impl MemSize {
    #[inline]
    pub const fn bytes(self) -> u32 {
        match self {
            MemSize::B8 => 1,
            MemSize::H16 => 2,
            MemSize::W32 => 4,
            MemSize::X64 => 8,
            MemSize::Q128 => 16,
        }
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.bytes() * 8
    }

    #[inline]
    pub const fn scale(self) -> u8 {
        match self {
            MemSize::B8 => 0,
            MemSize::H16 => 1,
            MemSize::W32 => 2,
            MemSize::X64 => 3,
            MemSize::Q128 => 4,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AddrMode {
    /// `[Xn, #off]` (no writeback).
    Offset(i64),
    /// `[Xn, #off]!` (pre-indexed writeback).
    PreIndex(i64),
    /// `[Xn], #off` (post-indexed writeback).
    PostIndex(i64),
    /// `[Xn, Xm/Wm, extend #shift]`.
    RegOffset { rm: u8, extend: ExtendKind, shift: u8 },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LogOp {
    And,
    Orr,
    Eor,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MoveWideOp {
    Movn,
    Movz,
    Movk,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BitfieldOp {
    Sbfm,
    Bfm,
    Ubfm,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CondSelOp {
    Csel,
    Csinc,
    Csinv,
    Csneg,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Dp2Op {
    Udiv,
    Sdiv,
    Lslv,
    Lsrv,
    Asrv,
    Rorv,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Dp1Op {
    Rbit,
    Rev16,
    Rev32,
    Rev,
    Clz,
    Cls,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MulOp {
    Madd,
    Msub,
    Smaddl,
    Smsubl,
    Smulh,
    Umaddl,
    Umsubl,
    Umulh,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AtomicOp {
    Add,
    Clr,
    Eor,
    Set,
    Swp,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpWidth {
    F32,
    F64,
}

impl FpWidth {
    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            FpWidth::F32 => 32,
            FpWidth::F64 => 64,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpUnOp {
    Mov,
    Abs,
    Neg,
    Sqrt,
    RintN,
    RintP,
    RintM,
    RintZ,
    RintA,
    RintI,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpBinOp {
    Mul,
    Div,
    Add,
    Sub,
    Max,
    Min,
    MaxNm,
    MinNm,
    NMul,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpMulAddOp {
    Fmadd,
    Fmsub,
    Fnmadd,
    Fnmsub,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpRoundMode {
    NearestEven,
    PlusInf,
    MinusInf,
    Zero,
    NearestAway,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum HintKind {
    Nop,
    Yield,
    Wfe,
    Wfi,
    Sev,
    Sevl,
    Paciasp,
    Pacibsp,
    Autiasp,
    Autibsp,
    Xpaclri,
    Bti,
    Csdb,
    Other(u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BarrierKind {
    Clrex,
    Dsb,
    Dmb,
    Isb,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum VecBinOp {
    And,
    Bic,
    Orr,
    Orn,
    Eor,
}

/// Coarse mnemonic category for unlifted-instruction accounting.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Mnemonic {
    Unknown,
    Simd,
    Float,
    Crypto,
    System,
    Atomic,
    Sve,
    Memory,
    Pac,
    Branch,
    DataProc,
}

impl Mnemonic {
    pub const fn name(self) -> &'static str {
        match self {
            Mnemonic::Unknown => "unknown",
            Mnemonic::Simd => "simd",
            Mnemonic::Float => "fp",
            Mnemonic::Crypto => "crypto",
            Mnemonic::System => "sys",
            Mnemonic::Atomic => "atomic",
            Mnemonic::Sve => "sve",
            Mnemonic::Memory => "mem",
            Mnemonic::Pac => "pac",
            Mnemonic::Branch => "branch",
            Mnemonic::DataProc => "dp",
        }
    }
}

/// Decoded A64 operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    // --- PC-relative addressing ---
    Adr {
        rd: u8,
        target: u64,
    },
    Adrp {
        rd: u8,
        target: u64,
    },

    // --- Add / Subtract ---
    AddImm {
        width: Width,
        sub: bool,
        set_flags: bool,
        rd: u8,
        rn: u8,
        imm: u64,
    },
    AddShift {
        width: Width,
        sub: bool,
        set_flags: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        shift: ShiftKind,
        amount: u8,
    },
    AddExt {
        width: Width,
        sub: bool,
        set_flags: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        extend: ExtendKind,
        shift: u8,
    },
    AddCarry {
        width: Width,
        sub: bool,
        set_flags: bool,
        rd: u8,
        rn: u8,
        rm: u8,
    },

    // --- Logical ---
    LogImm {
        width: Width,
        op: LogOp,
        set_flags: bool,
        rd: u8,
        rn: u8,
        imm: u64,
    },
    LogShift {
        width: Width,
        op: LogOp,
        invert: bool,
        set_flags: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        shift: ShiftKind,
        amount: u8,
    },

    // --- Move wide, bitfield, extract ---
    MoveWide {
        width: Width,
        op: MoveWideOp,
        rd: u8,
        imm16: u16,
        shift: u8,
    },
    Bitfield {
        width: Width,
        op: BitfieldOp,
        rd: u8,
        rn: u8,
        immr: u8,
        imms: u8,
    },
    Extr {
        width: Width,
        rd: u8,
        rn: u8,
        rm: u8,
        lsb: u8,
    },

    // --- Conditional compare & select ---
    CondCmpReg {
        width: Width,
        add: bool,
        rn: u8,
        rm: u8,
        nzcv: u8,
        cond: Cond,
    },
    CondCmpImm {
        width: Width,
        add: bool,
        rn: u8,
        imm5: u8,
        nzcv: u8,
        cond: Cond,
    },
    CondSel {
        width: Width,
        op: CondSelOp,
        rd: u8,
        rn: u8,
        rm: u8,
        cond: Cond,
    },

    // --- Multiply, divide, variable shifts, 1-source bit ops ---
    Dp2 {
        width: Width,
        op: Dp2Op,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Dp1 {
        width: Width,
        op: Dp1Op,
        rd: u8,
        rn: u8,
    },
    Mul {
        width: Width,
        op: MulOp,
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
    },

    // --- Branches & calls ---
    B {
        target: u64,
    },
    Bl {
        target: u64,
    },
    BCond {
        cond: Cond,
        target: u64,
    },
    Cbz {
        width: Width,
        non_zero: bool,
        rt: u8,
        target: u64,
    },
    Tbz {
        non_zero: bool,
        rt: u8,
        bit: u8,
        target: u64,
    },
    Br {
        rn: u8,
        pac: bool,
    },
    Blr {
        rn: u8,
        pac: bool,
    },
    Ret {
        rn: u8,
        pac: bool,
    },

    // --- Loads & stores (GPR) ---
    LdrLit {
        width: Width,
        signed: bool,
        rt: u8,
        target: u64,
    },
    Ldr {
        size: MemSize,
        signed: bool,
        dest_width: Width,
        rt: u8,
        rn: u8,
        mode: AddrMode,
    },
    Str {
        size: MemSize,
        rt: u8,
        rn: u8,
        mode: AddrMode,
    },
    Ldp {
        width: Width,
        signed: bool,
        rt: u8,
        rt2: u8,
        rn: u8,
        mode: AddrMode,
    },
    Stp {
        width: Width,
        rt: u8,
        rt2: u8,
        rn: u8,
        mode: AddrMode,
    },
    Ldar {
        size: MemSize,
        rt: u8,
        rn: u8,
    },
    Stlr {
        size: MemSize,
        rt: u8,
        rn: u8,
    },
    Ldxr {
        size: MemSize,
        rt: u8,
        rn: u8,
    },
    Stxr {
        size: MemSize,
        rs: u8,
        rt: u8,
        rn: u8,
    },
    Ldxp {
        width: Width,
        rt: u8,
        rt2: u8,
        rn: u8,
    },
    Stxp {
        width: Width,
        rs: u8,
        rt: u8,
        rt2: u8,
        rn: u8,
    },
    Atomic {
        op: AtomicOp,
        size: MemSize,
        rs: u8,
        rt: u8,
        rn: u8,
    },
    Cas {
        size: MemSize,
        rs: u8,
        rt: u8,
        rn: u8,
    },
    Prfm,

    // --- Loads & stores (FP / SIMD) ---
    LdrLitFp {
        size: MemSize,
        rt: u8,
        target: u64,
    },
    LdrFp {
        size: MemSize,
        rt: u8,
        rn: u8,
        mode: AddrMode,
    },
    StrFp {
        size: MemSize,
        rt: u8,
        rn: u8,
        mode: AddrMode,
    },
    LdpFp {
        size: MemSize,
        rt: u8,
        rt2: u8,
        rn: u8,
        mode: AddrMode,
    },
    StpFp {
        size: MemSize,
        rt: u8,
        rt2: u8,
        rn: u8,
        mode: AddrMode,
    },

    // --- Scalar FP ---
    FpUnary {
        width: FpWidth,
        op: FpUnOp,
        rd: u8,
        rn: u8,
    },
    FpBinary {
        width: FpWidth,
        op: FpBinOp,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    FpMulAdd {
        width: FpWidth,
        op: FpMulAddOp,
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
    },
    FpCmp {
        width: FpWidth,
        rn: u8,
        rm: Option<u8>,
    },
    FpCsel {
        width: FpWidth,
        rd: u8,
        rn: u8,
        rm: u8,
        cond: Cond,
    },
    FpMovImm {
        width: FpWidth,
        rd: u8,
        bits: u64,
    },
    FpCvt {
        src: FpWidth,
        dst: FpWidth,
        rd: u8,
        rn: u8,
    },
    IntToFp {
        int_width: Width,
        fp_width: FpWidth,
        signed: bool,
        rd: u8,
        rn: u8,
    },
    FpToInt {
        fp_width: FpWidth,
        int_width: Width,
        signed: bool,
        mode: FpRoundMode,
        rd: u8,
        rn: u8,
    },
    FmovToGpr {
        width: Width,
        rd: u8,
        rn: u8,
    },
    FmovFromGpr {
        width: Width,
        rd: u8,
        rn: u8,
    },

    // --- Common compiler-emitted SIMD ops ---
    VecMovImm {
        q: bool,
        rd: u8,
        val64: u64,
    },
    VecBin {
        q: bool,
        op: VecBinOp,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    VecAddSub {
        q: bool,
        sub: bool,
        elem_bits: u8,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    VecDupGpr {
        q: bool,
        elem_bits: u8,
        rd: u8,
        rn: u8,
    },
    VecUmov {
        width: Width,
        elem_bits: u8,
        index: u8,
        rd: u8,
        rn: u8,
    },
    VecInsGpr {
        elem_bits: u8,
        index: u8,
        rd: u8,
        rn: u8,
    },

    // --- PAC data/pointer sign & auth (treated transparently in C) ---
    PacOp {
        rd: u8,
    },

    // --- System, hints, barriers, traps ---
    Hint(HintKind),
    Barrier(BarrierKind),
    Svc {
        imm16: u16,
    },
    Brk {
        imm16: u16,
    },
    Hlt {
        imm16: u16,
    },
    Udf {
        imm16: u16,
    },
    Mrs {
        rt: u8,
        sysreg: u16,
    },
    Msr {
        rt: u8,
        sysreg: u16,
    },

    /// Valid or reserved encoding not yet given exact semantics.
    Unimplemented(Mnemonic),
    /// Invalid / unallocated encoding (e.g. `0x0000_0000`).
    Invalid,
}

/// Sign-extends the low `bits` of `val` (1 <= bits <= 63).
#[inline]
pub const fn sign_extend(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val as u64) << shift) as i64 >> shift
}

/// Decodes an ARM64 bitmask immediate `(N, immr, imms)` for 32-bit (`sf == 0`) or 64-bit (`sf == 1`).
pub fn decode_bitmask(sf: u32, n: u32, immr: u32, imms: u32) -> Option<u64> {
    if sf == 0 && n != 0 {
        return None;
    }
    let combined = (n << 6) | (!imms & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let levels = (1u32 << len) - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let esize = 1u32 << len;
    let welem = (1u64 << (s + 1)) - 1;
    let emask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
    let rot = r & (esize - 1);
    let elem = if rot == 0 { welem } else { ((welem >> rot) | (welem.wrapping_shl(esize - rot))) & emask };
    let mut result = elem;
    let mut size = esize;
    while size < 64 {
        result |= result << size;
        size *= 2;
    }
    if sf == 0 {
        result &= 0xffff_ffff;
    }
    Some(result)
}

/// Decodes an 8-bit AArch64 floating-point immediate (`VFPExpandImm`) into IEEE 754 bit patterns.
pub fn decode_fp_imm8(imm8: u8, width: FpWidth) -> u64 {
    let sign = u64::from((imm8 >> 7) & 1);
    let b6 = u64::from((imm8 >> 6) & 1);
    let rest_exp = u64::from((imm8 >> 4) & 3);
    let frac = u64::from(imm8 & 0xf);
    let not_b6 = b6 ^ 1;
    match width {
        FpWidth::F32 => {
            let rep = if b6 != 0 { 0x1fu64 } else { 0 };
            let exp = (not_b6 << 7) | (rep << 2) | rest_exp;
            (sign << 31) | (exp << 23) | (frac << 19)
        }
        FpWidth::F64 => {
            let rep = if b6 != 0 { 0xffu64 } else { 0 };
            let exp = (not_b6 << 10) | (rep << 2) | rest_exp;
            (sign << 63) | (exp << 52) | (frac << 48)
        }
    }
}

/// Decodes one 32-bit little-endian A64 instruction at `pc`.
pub fn decode(raw: u32, pc: u64) -> Inst {
    let op = decode_op(raw, pc);
    Inst { raw, pc, op }
}

fn decode_op(raw: u32, pc: u64) -> Op {
    // 0x0000_0000 is UDF #0 in ARMv8; keep it distinct from random data only as Udf(0) or Invalid?
    // Real macOS/ELF padding uses 0x0000_0000 or UDF #0 (`0x0000_0000` is permanently UNDEFINED).
    if raw == 0 {
        return Op::Invalid;
    }
    let op0 = (raw >> 25) & 0xf;
    match op0 {
        0b0000 => {
            if (raw >> 16) == 0 {
                Op::Udf { imm16: (raw & 0xffff) as u16 }
            } else {
                Op::Invalid
            }
        }
        0b0010 => Op::Unimplemented(Mnemonic::Sve),
        0b0001 | 0b0011 => Op::Invalid,
        0b1000 | 0b1001 => decode_dp_imm(raw, pc),
        0b1010 | 0b1011 => decode_branch_sys(raw, pc),
        0b0100 | 0b0110 | 0b1100 | 0b1110 => decode_ldst(raw, pc),
        0b0101 | 0b1101 => decode_dp_reg(raw),
        0b0111 | 0b1111 => decode_fp_simd(raw),
        _ => Op::Invalid,
    }
}

fn decode_dp_imm(raw: u32, pc: u64) -> Op {
    let op0 = (raw >> 23) & 7;
    let sf = (raw >> 31) & 1;
    let rd = (raw & 31) as u8;
    let rn = ((raw >> 5) & 31) as u8;
    match op0 {
        0b000 | 0b001 => {
            // PC-rel addressing: ADR / ADRP
            let immlo = (raw >> 29) & 3;
            let immhi = (raw >> 5) & 0x7_ffff;
            let imm21 = sign_extend((immhi << 2) | immlo, 21);
            if sf == 0 {
                Op::Adr { rd, target: pc.wrapping_add(imm21 as u64) }
            } else {
                Op::Adrp { rd, target: (pc & !0xfff).wrapping_add((imm21 << 12) as u64) }
            }
        }
        0b010 => {
            // Add/subtract (immediate)
            let sub = ((raw >> 30) & 1) != 0;
            let set_flags = ((raw >> 29) & 1) != 0;
            let sh = (raw >> 22) & 1;
            let imm12 = u64::from((raw >> 10) & 0xfff);
            let imm = if sh != 0 { imm12 << 12 } else { imm12 };
            Op::AddImm { width: Width::from_sf(sf), sub, set_flags, rd, rn, imm }
        }
        0b011 => Op::Unimplemented(Mnemonic::DataProc), // ADDG / SUBG (MTE)
        0b100 => {
            // Logical (immediate)
            let opc = (raw >> 29) & 3;
            let n = (raw >> 22) & 1;
            let immr = (raw >> 16) & 0x3f;
            let imms = (raw >> 10) & 0x3f;
            let Some(imm) = decode_bitmask(sf, n, immr, imms) else {
                return Op::Invalid;
            };
            let (op, set_flags) = match opc {
                0 => (LogOp::And, false),
                1 => (LogOp::Orr, false),
                2 => (LogOp::Eor, false),
                _ => (LogOp::And, true),
            };
            Op::LogImm { width: Width::from_sf(sf), op, set_flags, rd, rn, imm }
        }
        0b101 => {
            // Move wide (immediate)
            let opc = (raw >> 29) & 3;
            let hw = ((raw >> 21) & 3) as u8;
            if sf == 0 && hw >= 2 {
                return Op::Invalid;
            }
            let op = match opc {
                0 => MoveWideOp::Movn,
                2 => MoveWideOp::Movz,
                3 => MoveWideOp::Movk,
                _ => return Op::Invalid,
            };
            let imm16 = ((raw >> 5) & 0xffff) as u16;
            Op::MoveWide { width: Width::from_sf(sf), op, rd, imm16, shift: hw * 16 }
        }
        0b110 => {
            // Bitfield
            let opc = (raw >> 29) & 3;
            let n = (raw >> 22) & 1;
            let immr = ((raw >> 16) & 0x3f) as u8;
            let imms = ((raw >> 10) & 0x3f) as u8;
            if n != sf || (sf == 0 && (immr >= 32 || imms >= 32)) {
                return Op::Invalid;
            }
            let op = match opc {
                0 => BitfieldOp::Sbfm,
                1 => BitfieldOp::Bfm,
                2 => BitfieldOp::Ubfm,
                _ => return Op::Invalid,
            };
            Op::Bitfield { width: Width::from_sf(sf), op, rd, rn, immr, imms }
        }
        _ => {
            // Extract (op0 == 0b111)
            let op21 = (raw >> 29) & 3;
            let n = (raw >> 22) & 1;
            let o0 = (raw >> 21) & 1;
            let rm = ((raw >> 16) & 31) as u8;
            let imms = ((raw >> 10) & 0x3f) as u8;
            if op21 != 0 || o0 != 0 || n != sf || (sf == 0 && imms >= 32) {
                return Op::Invalid;
            }
            Op::Extr { width: Width::from_sf(sf), rd, rn, rm, lsb: imms }
        }
    }
}

fn decode_branch_sys(raw: u32, pc: u64) -> Op {
    let op0 = (raw >> 29) & 7;
    let bit25 = (raw >> 25) & 1;
    let bit24 = (raw >> 24) & 1;
    match (op0, bit25) {
        (0b000, _) => {
            // B imm26
            let imm = sign_extend(raw & 0x03ff_ffff, 26) * 4;
            Op::B { target: pc.wrapping_add(imm as u64) }
        }
        (0b100, _) => {
            // BL imm26
            let imm = sign_extend(raw & 0x03ff_ffff, 26) * 4;
            Op::Bl { target: pc.wrapping_add(imm as u64) }
        }
        (0b001 | 0b101, 0) => {
            // CBZ / CBNZ
            let width = Width::from_sf((raw >> 31) & 1);
            let non_zero = bit24 != 0;
            let imm = sign_extend((raw >> 5) & 0x7_ffff, 19) * 4;
            let rt = (raw & 31) as u8;
            Op::Cbz { width, non_zero, rt, target: pc.wrapping_add(imm as u64) }
        }
        (0b001 | 0b101, 1) => {
            // TBZ / TBNZ
            let non_zero = bit24 != 0;
            let bit = ((((raw >> 31) & 1) << 5) | ((raw >> 19) & 0x1f)) as u8;
            let imm = sign_extend((raw >> 5) & 0x3fff, 14) * 4;
            let rt = (raw & 31) as u8;
            Op::Tbz { non_zero, rt, bit, target: pc.wrapping_add(imm as u64) }
        }
        (0b010, 0) if bit24 == 0 => {
            // B.cond / BC.cond
            let imm = sign_extend((raw >> 5) & 0x7_ffff, 19) * 4;
            let cond = Cond::from_u8((raw & 0xf) as u8);
            Op::BCond { cond, target: pc.wrapping_add(imm as u64) }
        }
        (0b110, 0) if bit24 == 0 => {
            // Exception generation (0xd4xx_xxxx)
            let opc = (raw >> 21) & 7;
            let op2 = (raw >> 2) & 7;
            let ll = raw & 3;
            let imm16 = ((raw >> 5) & 0xffff) as u16;
            if op2 != 0 {
                return Op::Invalid;
            }
            match (opc, ll) {
                (0, 1) => Op::Svc { imm16 },
                (1, 0) => Op::Brk { imm16 },
                (2, 0) => Op::Hlt { imm16 },
                (0, 2 | 3) => Op::Unimplemented(Mnemonic::System), // HVC / SMC
                _ => Op::Invalid,
            }
        }
        (0b110, 0) => {
            // System instructions (0xd5xx_xxxx, bit24 == 1)
            // Hints: 0xd503_201f mask 0xffff_f01f
            if (raw & 0xffff_f01f) == 0xd503_201f {
                let crm = ((raw >> 8) & 0xf) as u8;
                let op2 = ((raw >> 5) & 7) as u8;
                let kind = match (crm, op2) {
                    (0, 0) => HintKind::Nop,
                    (0, 1) => HintKind::Yield,
                    (0, 2) => HintKind::Wfe,
                    (0, 3) => HintKind::Wfi,
                    (0, 4) => HintKind::Sev,
                    (0, 5) => HintKind::Sevl,
                    (0, 7) => HintKind::Xpaclri,
                    (2, 4) => HintKind::Csdb,
                    (3, 1) => HintKind::Paciasp,
                    (3, 3) => HintKind::Pacibsp,
                    (3, 5) => HintKind::Autiasp,
                    (3, 7) => HintKind::Autibsp,
                    (4, _) => HintKind::Bti,
                    _ => HintKind::Other((crm << 3) | op2),
                };
                return Op::Hint(kind);
            }
            // Barriers: 0xd503_301f mask 0xffff_f01f
            if (raw & 0xffff_f01f) == 0xd503_301f {
                let op2 = (raw >> 5) & 7;
                return match op2 {
                    2 => Op::Barrier(BarrierKind::Clrex),
                    4 => Op::Barrier(BarrierKind::Dsb),
                    5 => Op::Barrier(BarrierKind::Dmb),
                    6 => Op::Barrier(BarrierKind::Isb),
                    _ => Op::Unimplemented(Mnemonic::System),
                };
            }
            // MRS / MSR (register)
            if (raw & 0xfff0_0000) == 0xd530_0000 {
                let sysreg = ((raw >> 5) & 0x7fff) as u16;
                let rt = (raw & 31) as u8;
                return Op::Mrs { rt, sysreg };
            }
            if (raw & 0xfff0_0000) == 0xd510_0000 {
                let sysreg = ((raw >> 5) & 0x7fff) as u16;
                let rt = (raw & 31) as u8;
                return Op::Msr { rt, sysreg };
            }
            // Other system instructions (SYS, SYSL, DC, IC, AT, TLBI, MSR imm)
            if (raw & 0xffc0_0000) == 0xd500_0000 {
                return Op::Unimplemented(Mnemonic::System);
            }
            Op::Invalid
        }
        (0b110, 1) => {
            // Unconditional branch (register)
            let opc = (raw >> 21) & 0xf;
            let op2 = (raw >> 16) & 0x1f;
            let op3 = (raw >> 10) & 0x3f;
            let rn = ((raw >> 5) & 31) as u8;
            let op4 = (raw & 0x1f) as u8;
            if op2 != 0x1f {
                return Op::Invalid;
            }
            match (opc, op3, op4) {
                (0, 0, 0) => Op::Br { rn, pac: false },
                (1, 0, 0) => Op::Blr { rn, pac: false },
                (2, 0, 0) => Op::Ret { rn, pac: false },
                // PAC branch/call/ret variants
                (0, 2 | 3, 31) => Op::Br { rn, pac: true }, // BRAAZ / BRABZ
                (1, 2 | 3, 31) => Op::Blr { rn, pac: true }, // BLRAAZ / BLRABZ
                (2, 2 | 3, 31) if rn == 31 => Op::Ret { rn: 30, pac: true }, // RETAA / RETAB
                (8, 2 | 3, _) => Op::Br { rn, pac: true },  // BRAA / BRAB
                (9, 2 | 3, _) => Op::Blr { rn, pac: true }, // BLRAA / BLRAB
                (4, 0 | 2 | 3, 0 | 31) => Op::Unimplemented(Mnemonic::System), // ERET / ERETAA / ERETAB
                _ => Op::Unimplemented(Mnemonic::Branch),
            }
        }
        _ => Op::Invalid,
    }
}

fn decode_ldst(raw: u32, pc: u64) -> Op {
    let rt = (raw & 31) as u8;
    let rn = ((raw >> 5) & 31) as u8;

    // 1. Load register (literal): bits 29..27 == 011, bit 25 == 0, bit 24 == 0 -> (raw & 0x3b00_0000) == 0x1800_0000
    if (raw & 0x3b00_0000) == 0x1800_0000 {
        let opc = (raw >> 30) & 3;
        let v = (raw >> 26) & 1;
        let imm = sign_extend((raw >> 5) & 0x7_ffff, 19) * 4;
        let target = pc.wrapping_add(imm as u64);
        if v == 0 {
            return match opc {
                0 => Op::LdrLit { width: Width::W32, signed: false, rt, target },
                1 => Op::LdrLit { width: Width::W64, signed: false, rt, target },
                2 => Op::LdrLit { width: Width::W64, signed: true, rt, target },
                _ => Op::Prfm,
            };
        } else {
            let size = match opc {
                0 => MemSize::W32,
                1 => MemSize::X64,
                2 => MemSize::Q128,
                _ => return Op::Invalid,
            };
            return Op::LdrLitFp { size, rt, target };
        }
    }

    // 2. Load/store pair (NP, Post, Offset, Pre): (raw & 0x3a00_0000) == 0x2800_0000
    if (raw & 0x3a00_0000) == 0x2800_0000 {
        let opc = (raw >> 30) & 3;
        let v = (raw >> 26) & 1;
        let kind = (raw >> 23) & 3;
        let load = ((raw >> 22) & 1) != 0;
        let imm7 = sign_extend((raw >> 15) & 0x7f, 7);
        let rt2 = ((raw >> 10) & 31) as u8;
        if v == 0 {
            if opc == 3 {
                return Op::Invalid;
            }
            if opc == 1 && !load {
                // STGP (MTE)
                return Op::Unimplemented(Mnemonic::Memory);
            }
            let (width, signed, scale) = match opc {
                0 => (Width::W32, false, 2),
                1 => (Width::W64, true, 2), // LDPSW
                _ => (Width::W64, false, 3),
            };
            let off = imm7 << scale;
            let mode = match kind {
                0 | 2 => AddrMode::Offset(off),
                1 => AddrMode::PostIndex(off),
                _ => AddrMode::PreIndex(off),
            };
            return if load {
                Op::Ldp { width, signed, rt, rt2, rn, mode }
            } else {
                Op::Stp { width, rt, rt2, rn, mode }
            };
        } else {
            let size = match opc {
                0 => MemSize::W32,
                1 => MemSize::X64,
                2 => MemSize::Q128,
                _ => return Op::Invalid,
            };
            let off = imm7 << size.scale();
            let mode = match kind {
                0 | 2 => AddrMode::Offset(off),
                1 => AddrMode::PostIndex(off),
                _ => AddrMode::PreIndex(off),
            };
            return if load {
                Op::LdpFp { size, rt, rt2, rn, mode }
            } else {
                Op::StpFp { size, rt, rt2, rn, mode }
            };
        }
    }

    // 3. Load/store register (unsigned imm, unscaled, pre/post, reg offset, PAC, LSE atomics)
    if (raw & 0x3a00_0000) == 0x3800_0000 {
        let size_bits = (raw >> 30) & 3;
        let v = (raw >> 26) & 1;
        let bit24 = (raw >> 24) & 1;
        let opc = (raw >> 22) & 3;

        // Unsigned immediate (bit 24 == 1)
        if bit24 == 1 {
            let imm12 = i64::from((raw >> 10) & 0xfff);
            return decode_ldst_single(v, size_bits, opc, rt, rn, |scale| AddrMode::Offset(imm12 << scale));
        }

        let bit21 = (raw >> 21) & 1;
        let op2 = (raw >> 10) & 3;

        if bit21 == 0 {
            let imm9 = sign_extend((raw >> 12) & 0x1ff, 9);
            let mode = match op2 {
                0b00 => AddrMode::Offset(imm9),
                0b01 => AddrMode::PostIndex(imm9),
                0b11 => AddrMode::PreIndex(imm9),
                _ => return Op::Unimplemented(Mnemonic::Memory), // LDTR/STTR
            };
            return decode_ldst_single(v, size_bits, opc, rt, rn, |_| mode);
        }

        // bit21 == 1:
        if op2 == 0b10 {
            // Register offset
            let rm = ((raw >> 16) & 31) as u8;
            let option = ((raw >> 13) & 7) as u8;
            let s = ((raw >> 12) & 1) != 0;
            if !matches!(option, 2 | 3 | 6 | 7) {
                return Op::Invalid;
            }
            let extend = ExtendKind::from_u8(option);
            return decode_ldst_single(v, size_bits, opc, rt, rn, |scale| AddrMode::RegOffset {
                rm,
                extend,
                shift: if s { scale } else { 0 },
            });
        }

        // PAC LDRAA / LDRAB: size=3, V=0, opc=0|2 (bit 23 = M, bit 22 = S), bit 10 = 1
        if v == 0 && size_bits == 3 && (op2 & 1) == 1 {
            let s_bit = (raw >> 22) & 1;
            let imm9 = (raw >> 12) & 0x1ff;
            let imm10 = sign_extend((s_bit << 9) | imm9, 10) * 8;
            let writeback = (op2 & 2) != 0;
            let mode = if writeback { AddrMode::PreIndex(imm10) } else { AddrMode::Offset(imm10) };
            return Op::Ldr { size: MemSize::X64, signed: false, dest_width: Width::W64, rt, rn, mode };
        }

        // LSE Atomics: V=0, bit24=0, bit21=1, op2=0b00
        if v == 0 && op2 == 0b00 && (raw & 0x0000_8000) == 0 {
            let opc_at = (raw >> 12) & 7;
            let rs = ((raw >> 16) & 31) as u8;
            let size = match size_bits {
                0 => MemSize::B8,
                1 => MemSize::H16,
                2 => MemSize::W32,
                _ => MemSize::X64,
            };
            let op = match (opc, opc_at) {
                (0..=3, 0) => AtomicOp::Add,
                (0..=3, 1) => AtomicOp::Clr,
                (0..=3, 2) => AtomicOp::Eor,
                (0..=3, 3) => AtomicOp::Set,
                (0..=3, _) if (raw >> 12) & 0xf == 8 => AtomicOp::Swp,
                _ => return Op::Unimplemented(Mnemonic::Atomic),
            };
            return Op::Atomic { op, size, rs, rt, rn };
        }

        return Op::Unimplemented(Mnemonic::Memory);
    }

    // 4. Load/store exclusive, ordered (LDAR/STLR), and CAS: (raw & 0x3f00_0000) == 0x0800_0000
    if (raw & 0x3f00_0000) == 0x0800_0000 {
        let size_bits = (raw >> 30) & 3;
        let size = match size_bits {
            0 => MemSize::B8,
            1 => MemSize::H16,
            2 => MemSize::W32,
            _ => MemSize::X64,
        };
        let o2 = (raw >> 23) & 1;
        let l = (raw >> 22) & 1;
        let o1 = (raw >> 21) & 1;
        let rs = ((raw >> 16) & 31) as u8;
        let o0 = (raw >> 15) & 1;
        let rt2 = ((raw >> 10) & 31) as u8;
        return match (o2, o1, l, o0) {
            (1, 0, 1, 1) => Op::Ldar { size, rt, rn },
            (1, 0, 0, 1) => Op::Stlr { size, rt, rn },
            (0, 0, 1, _) => Op::Ldxr { size, rt, rn },
            (0, 0, 0, _) => Op::Stxr { size, rs, rt, rn },
            (0, 1, 1, _) if size_bits >= 2 => {
                Op::Ldxp { width: if size_bits == 3 { Width::W64 } else { Width::W32 }, rt, rt2, rn }
            }
            (0, 1, 0, _) if size_bits >= 2 => {
                Op::Stxp { width: if size_bits == 3 { Width::W64 } else { Width::W32 }, rs, rt, rt2, rn }
            }
            (1, 1, _, _) => Op::Cas { size, rs, rt, rn },
            _ => Op::Unimplemented(Mnemonic::Atomic),
        };
    }

    // Advanced SIMD load/store structures (LD1/ST1/LD2/ST2...)
    if (raw & 0x3f00_0000) == 0x0c00_0000 {
        return Op::Unimplemented(Mnemonic::Simd);
    }

    Op::Unimplemented(Mnemonic::Memory)
}

fn decode_ldst_single(
    v: u32,
    size_bits: u32,
    opc: u32,
    rt: u8,
    rn: u8,
    make_mode: impl FnOnce(u8) -> AddrMode,
) -> Op {
    if v == 0 {
        let size = match size_bits {
            0 => MemSize::B8,
            1 => MemSize::H16,
            2 => MemSize::W32,
            _ => MemSize::X64,
        };
        let mode = make_mode(size.scale());
        match (size_bits, opc) {
            (_, 0) => Op::Str { size, rt, rn, mode },
            (_, 1) => Op::Ldr {
                size,
                signed: false,
                dest_width: if size_bits == 3 { Width::W64 } else { Width::W32 },
                rt,
                rn,
                mode,
            },
            (0..=2, 2) => Op::Ldr { size, signed: true, dest_width: Width::W64, rt, rn, mode },
            (0 | 1, 3) => Op::Ldr { size, signed: true, dest_width: Width::W32, rt, rn, mode },
            (3, 2) => Op::Prfm,
            _ => Op::Invalid,
        }
    } else {
        let (size, load) = match (size_bits, opc) {
            (0, 0) => (MemSize::B8, false),
            (0, 1) => (MemSize::B8, true),
            (0, 2) => (MemSize::Q128, false),
            (0, 3) => (MemSize::Q128, true),
            (1, 0) => (MemSize::H16, false),
            (1, 1) => (MemSize::H16, true),
            (2, 0) => (MemSize::W32, false),
            (2, 1) => (MemSize::W32, true),
            (3, 0) => (MemSize::X64, false),
            (3, 1) => (MemSize::X64, true),
            _ => return Op::Invalid,
        };
        let mode = make_mode(size.scale());
        if load { Op::LdrFp { size, rt, rn, mode } } else { Op::StrFp { size, rt, rn, mode } }
    }
}

fn decode_dp_reg(raw: u32) -> Op {
    let sf = (raw >> 31) & 1;
    let width = Width::from_sf(sf);
    let op0 = (raw >> 30) & 1;
    let op1 = (raw >> 28) & 1;
    let op2 = (raw >> 21) & 0xf;
    let rd = (raw & 31) as u8;
    let rn = ((raw >> 5) & 31) as u8;
    let rm = ((raw >> 16) & 31) as u8;

    if op1 == 0 {
        if (op2 & 8) == 0 {
            // Logical (shifted register)
            let opc = (raw >> 29) & 3;
            let shift = match (raw >> 22) & 3 {
                0 => ShiftKind::Lsl,
                1 => ShiftKind::Lsr,
                2 => ShiftKind::Asr,
                _ => ShiftKind::Ror,
            };
            let invert = ((raw >> 21) & 1) != 0;
            let amount = ((raw >> 10) & 0x3f) as u8;
            if sf == 0 && amount >= 32 {
                return Op::Invalid;
            }
            let (op, set_flags) = match opc {
                0 => (LogOp::And, false),
                1 => (LogOp::Orr, false),
                2 => (LogOp::Eor, false),
                _ => (LogOp::And, true),
            };
            return Op::LogShift { width, op, invert, set_flags, rd, rn, rm, shift, amount };
        }
        let sub = op0 != 0;
        let set_flags = ((raw >> 29) & 1) != 0;
        if (op2 & 1) == 0 {
            // Add/subtract (shifted register)
            let shift = match (raw >> 22) & 3 {
                0 => ShiftKind::Lsl,
                1 => ShiftKind::Lsr,
                2 => ShiftKind::Asr,
                _ => return Op::Invalid,
            };
            let amount = ((raw >> 10) & 0x3f) as u8;
            if sf == 0 && amount >= 32 {
                return Op::Invalid;
            }
            return Op::AddShift { width, sub, set_flags, rd, rn, rm, shift, amount };
        } else {
            // Add/subtract (extended register)
            if ((raw >> 22) & 3) != 0 {
                return Op::Invalid;
            }
            let extend = ExtendKind::from_u8(((raw >> 13) & 7) as u8);
            let shift = ((raw >> 10) & 7) as u8;
            if shift > 4 {
                return Op::Invalid;
            }
            return Op::AddExt { width, sub, set_flags, rd, rn, rm, extend, shift };
        }
    }

    // op1 == 1
    match op2 {
        0 => {
            // Add/subtract (with carry)
            if ((raw >> 10) & 0x3f) != 0 {
                return Op::Unimplemented(Mnemonic::DataProc);
            }
            let sub = op0 != 0;
            let set_flags = ((raw >> 29) & 1) != 0;
            Op::AddCarry { width, sub, set_flags, rd, rn, rm }
        }
        2 => {
            // Conditional compare
            if ((raw >> 29) & 1) != 1 || ((raw >> 10) & 1) != 0 || ((raw >> 4) & 1) != 0 {
                return Op::Invalid;
            }
            let add = op0 == 0;
            let cond = Cond::from_u8(((raw >> 12) & 0xf) as u8);
            let nzcv = (raw & 0xf) as u8;
            if ((raw >> 11) & 1) == 0 {
                Op::CondCmpReg { width, add, rn, rm, nzcv, cond }
            } else {
                Op::CondCmpImm { width, add, rn, imm5: rm, nzcv, cond }
            }
        }
        4 => {
            // Conditional select
            if ((raw >> 29) & 1) != 0 {
                return Op::Invalid;
            }
            let cond = Cond::from_u8(((raw >> 12) & 0xf) as u8);
            let op2_sel = (raw >> 10) & 3;
            let op = match (op0, op2_sel) {
                (0, 0) => CondSelOp::Csel,
                (0, 1) => CondSelOp::Csinc,
                (1, 0) => CondSelOp::Csinv,
                (1, 1) => CondSelOp::Csneg,
                _ => return Op::Invalid,
            };
            Op::CondSel { width, op, rd, rn, rm, cond }
        }
        6 => {
            if ((raw >> 29) & 1) != 0 {
                return Op::Invalid;
            }
            if op0 == 0 {
                // Data-processing (2 source)
                let opcode = (raw >> 10) & 0x3f;
                let op = match opcode {
                    2 => Dp2Op::Udiv,
                    3 => Dp2Op::Sdiv,
                    8 => Dp2Op::Lslv,
                    9 => Dp2Op::Lsrv,
                    10 => Dp2Op::Asrv,
                    11 => Dp2Op::Rorv,
                    _ => return Op::Unimplemented(Mnemonic::DataProc),
                };
                Op::Dp2 { width, op, rd, rn, rm }
            } else {
                // Data-processing (1 source)
                let opcode2 = (raw >> 16) & 0x1f;
                let opcode = (raw >> 10) & 0x3f;
                if opcode2 == 0 {
                    let op = match (sf, opcode) {
                        (_, 0) => Dp1Op::Rbit,
                        (_, 1) => Dp1Op::Rev16,
                        (0, 2) => Dp1Op::Rev,
                        (1, 2) => Dp1Op::Rev32,
                        (1, 3) => Dp1Op::Rev,
                        (_, 4) => Dp1Op::Clz,
                        (_, 5) => Dp1Op::Cls,
                        _ => return Op::Unimplemented(Mnemonic::DataProc),
                    };
                    Op::Dp1 { width, op, rd, rn }
                } else if opcode2 == 1 && sf == 1 {
                    // PAC 1-source instructions (PACIA/PACIB/PACDA/PACDB/AUT*/XPAC*)
                    Op::PacOp { rd }
                } else {
                    Op::Unimplemented(Mnemonic::DataProc)
                }
            }
        }
        8..=15 => {
            // Data-processing (3 source)
            if ((raw >> 29) & 3) != 0 {
                return Op::Invalid;
            }
            let op31 = (raw >> 21) & 7;
            let o0 = (raw >> 15) & 1;
            let ra = ((raw >> 10) & 31) as u8;
            let op = match (sf, op31, o0) {
                (_, 0, 0) => MulOp::Madd,
                (_, 0, 1) => MulOp::Msub,
                (1, 1, 0) => MulOp::Smaddl,
                (1, 1, 1) => MulOp::Smsubl,
                (1, 2, 0) => MulOp::Smulh,
                (1, 5, 0) => MulOp::Umaddl,
                (1, 5, 1) => MulOp::Umsubl,
                (1, 6, 0) => MulOp::Umulh,
                _ => return Op::Invalid,
            };
            Op::Mul { width, op, rd, rn, rm, ra }
        }
        _ => Op::Unimplemented(Mnemonic::DataProc),
    }
}

fn decode_fp_simd(raw: u32) -> Op {
    let rd = (raw & 31) as u8;
    let rn = ((raw >> 5) & 31) as u8;
    let rm = ((raw >> 16) & 31) as u8;

    // Scalar FP: bits 29..28 == 0b01 and bit 24 == 1 (i.e. (raw & 0x5f00_0000) == 0x1e00_0000 or 0x1f00_0000)
    if (raw & 0x5f00_0000) == 0x1e00_0000 {
        let sf = (raw >> 31) & 1;
        let ftype = (raw >> 22) & 3;
        let fp_width = match ftype {
            0 => FpWidth::F32,
            1 => FpWidth::F64,
            _ => return Op::Unimplemented(Mnemonic::Float),
        };
        let bit21 = (raw >> 21) & 1;
        if bit21 == 0 {
            return Op::Unimplemented(Mnemonic::Float);
        }
        let op_low = (raw >> 10) & 0x3f;

        // Conversion between FP and integer: bits 15..10 == 0
        if op_low == 0 {
            let rmode = (raw >> 19) & 3;
            let opcode = (raw >> 16) & 7;
            let int_width = Width::from_sf(sf);
            return match (rmode, opcode) {
                (0, 2) => Op::IntToFp { int_width, fp_width, signed: true, rd, rn },
                (0, 3) => Op::IntToFp { int_width, fp_width, signed: false, rd, rn },
                (0, 6) if (sf == 0 && ftype == 0) || (sf == 1 && ftype == 1) => {
                    Op::FmovToGpr { width: int_width, rd, rn }
                }
                (0, 7) if (sf == 0 && ftype == 0) || (sf == 1 && ftype == 1) => {
                    Op::FmovFromGpr { width: int_width, rd, rn }
                }
                (0..=3, 0 | 1) => {
                    let mode = match rmode {
                        0 => FpRoundMode::NearestEven,
                        1 => FpRoundMode::PlusInf,
                        2 => FpRoundMode::MinusInf,
                        _ => FpRoundMode::Zero,
                    };
                    Op::FpToInt { fp_width, int_width, signed: opcode == 0, mode, rd, rn }
                }
                (0, 4 | 5) => Op::FpToInt {
                    fp_width,
                    int_width,
                    signed: opcode == 4,
                    mode: FpRoundMode::NearestAway,
                    rd,
                    rn,
                },
                _ => Op::Unimplemented(Mnemonic::Float),
            };
        }

        if sf != 0 {
            return Op::Unimplemented(Mnemonic::Float);
        }

        // FP data-processing (1 source): bits 14..10 == 0b10000
        if (op_low & 0x1f) == 0b10000 {
            let opcode = (raw >> 15) & 0x3f;
            return match opcode {
                0 => Op::FpUnary { width: fp_width, op: FpUnOp::Mov, rd, rn },
                1 => Op::FpUnary { width: fp_width, op: FpUnOp::Abs, rd, rn },
                2 => Op::FpUnary { width: fp_width, op: FpUnOp::Neg, rd, rn },
                3 => Op::FpUnary { width: fp_width, op: FpUnOp::Sqrt, rd, rn },
                4 if fp_width == FpWidth::F64 => Op::FpCvt { src: FpWidth::F64, dst: FpWidth::F32, rd, rn },
                5 if fp_width == FpWidth::F32 => Op::FpCvt { src: FpWidth::F32, dst: FpWidth::F64, rd, rn },
                8 => Op::FpUnary { width: fp_width, op: FpUnOp::RintN, rd, rn },
                9 => Op::FpUnary { width: fp_width, op: FpUnOp::RintP, rd, rn },
                10 => Op::FpUnary { width: fp_width, op: FpUnOp::RintM, rd, rn },
                11 => Op::FpUnary { width: fp_width, op: FpUnOp::RintZ, rd, rn },
                12 => Op::FpUnary { width: fp_width, op: FpUnOp::RintA, rd, rn },
                14 | 15 => Op::FpUnary { width: fp_width, op: FpUnOp::RintI, rd, rn },
                _ => Op::Unimplemented(Mnemonic::Float),
            };
        }

        // FP compare: bits 13..10 == 0b1000
        if (op_low & 0xf) == 0b1000 && ((raw >> 14) & 3) == 0 {
            let is_zero = ((raw >> 3) & 1) != 0;
            return Op::FpCmp { width: fp_width, rn, rm: if is_zero { None } else { Some(rm) } };
        }

        // FP immediate: bits 12..10 == 0b100 and bits 9..5 == 0
        if (op_low & 7) == 0b100 && rn == 0 {
            let imm8 = ((raw >> 13) & 0xff) as u8;
            return Op::FpMovImm { width: fp_width, rd, bits: decode_fp_imm8(imm8, fp_width) };
        }

        // FP conditional select: bits 11..10 == 0b11
        if (op_low & 3) == 0b11 {
            let cond = Cond::from_u8(((raw >> 12) & 0xf) as u8);
            return Op::FpCsel { width: fp_width, rd, rn, rm, cond };
        }

        // FP data-processing (2 source): bits 11..10 == 0b10
        if (op_low & 3) == 0b10 {
            let opcode = (raw >> 12) & 0xf;
            let op = match opcode {
                0 => FpBinOp::Mul,
                1 => FpBinOp::Div,
                2 => FpBinOp::Add,
                3 => FpBinOp::Sub,
                4 => FpBinOp::Max,
                5 => FpBinOp::Min,
                6 => FpBinOp::MaxNm,
                7 => FpBinOp::MinNm,
                8 => FpBinOp::NMul,
                _ => return Op::Unimplemented(Mnemonic::Float),
            };
            return Op::FpBinary { width: fp_width, op, rd, rn, rm };
        }

        return Op::Unimplemented(Mnemonic::Float);
    }

    // Scalar FP 3-source (FMADD/FMSUB/FNMADD/FNMSUB): (raw & 0xff20_0000) == 0x1f00_0000
    if (raw & 0xff20_0000) == 0x1f00_0000 {
        let ftype = (raw >> 22) & 3;
        let fp_width = match ftype {
            0 => FpWidth::F32,
            1 => FpWidth::F64,
            _ => return Op::Unimplemented(Mnemonic::Float),
        };
        let o1 = (raw >> 21) & 1;
        let o0 = (raw >> 15) & 1;
        let ra = ((raw >> 10) & 31) as u8;
        let op = match (o1, o0) {
            (0, 0) => FpMulAddOp::Fmadd,
            (0, 1) => FpMulAddOp::Fmsub,
            (1, 0) => FpMulAddOp::Fnmadd,
            _ => FpMulAddOp::Fnmsub,
        };
        return Op::FpMulAdd { width: fp_width, op, rd, rn, rm, ra };
    }

    // Common compiler-emitted Advanced SIMD instructions:
    // 1. MOVI (modified immediate, e.g. MOVI vD.2d, #0 / MOVI dD, #0 / MOVI vD.4s, #imm / MOVI vD.16b, #imm)
    // Encoding: 0 Q op 0111100000 a b c cmode 01 d e f g h Rd
    if (raw & 0x9ff8_0c00) == 0x0f00_0400 {
        let q = ((raw >> 30) & 1) != 0;
        let op = (raw >> 29) & 1;
        let cmode = (raw >> 12) & 0xf;
        let abc = (raw >> 16) & 7;
        let defgh = (raw >> 5) & 0x1f;
        let imm8 = (abc << 5) | defgh;
        let val64 = match (op, cmode) {
            // 64-bit byte-mask immediate (MOVI dD, #imm / MOVI vD.2d, #imm): each bit expands to 0x00 or 0xff
            (1, 0b1110) => {
                let mut v = 0u64;
                for i in 0..8 {
                    if (imm8 >> i) & 1 != 0 {
                        v |= 0xffu64 << (i * 8);
                    }
                }
                Some(v)
            }
            // 8-bit splat (MOVI vD.8b/16b, #imm8)
            (0, 0b1110) => Some(u64::from_ne_bytes([imm8 as u8; 8])),
            // 32-bit shifted splat (cmode = 0,2,4,6)
            (0, 0 | 2 | 4 | 6) => {
                let shift = (cmode >> 1) * 8;
                let w = u64::from(imm8) << shift;
                Some(w | (w << 32))
            }
            // 16-bit shifted splat (cmode = 8, 10)
            (0, 8 | 10) => {
                let shift = ((cmode - 8) >> 1) * 8;
                let h = u64::from(imm8) << shift;
                Some(h | (h << 16) | (h << 32) | (h << 48))
            }
            _ => None,
        };
        if let Some(val64) = val64 {
            return Op::VecMovImm { q, rd, val64 };
        }
    }

    // 2. Advanced SIMD three-same bitwise: AND / BIC / ORR (MOV) / ORN / EOR
    // Encoding: 0 Q U 01110 size 1 Rm 00011 1 Rn Rd
    if (raw & 0x9f20_fc00) == 0x0e20_1c00 {
        let q = ((raw >> 30) & 1) != 0;
        let u = (raw >> 29) & 1;
        let size = (raw >> 22) & 3;
        let op = match (u, size) {
            (0, 0) => Some(VecBinOp::And),
            (0, 1) => Some(VecBinOp::Bic),
            (0, 2) => Some(VecBinOp::Orr),
            (0, 3) => Some(VecBinOp::Orn),
            (1, 0) => Some(VecBinOp::Eor),
            _ => None,
        };
        if let Some(op) = op {
            return Op::VecBin { q, op, rd, rn, rm };
        }
    }

    // 2b. Advanced SIMD three-same integer ADD / SUB: 0 Q U 01110 size 1 Rm 10000 1 Rn Rd
    if (raw & 0x9f20_fc00) == 0x0e20_8400 {
        let q = ((raw >> 30) & 1) != 0;
        let sub = ((raw >> 29) & 1) != 0;
        let size = (raw >> 22) & 3;
        if q || size < 3 {
            return Op::VecAddSub { q, sub, elem_bits: (8u32 << size) as u8, rd, rn, rm };
        }
    }

    // 3. DUP (general): 0 Q 0 01110000 imm5 0 0001 1 Rn Rd
    if (raw & 0xbfe0_fc00) == 0x0e00_0c00 {
        let q = ((raw >> 30) & 1) != 0;
        let imm5 = (raw >> 16) & 0x1f;
        if imm5 != 0 {
            let tz = imm5.trailing_zeros();
            if tz <= 3 && (q || tz < 3) {
                return Op::VecDupGpr { q, elem_bits: (8u32 << tz) as u8, rd, rn };
            }
        }
    }

    // 4. UMOV: 0 Q 0 01110000 imm5 0 0111 1 Rn Rd
    if (raw & 0xbfe0_fc00) == 0x0e00_3c00 {
        let q = ((raw >> 30) & 1) != 0;
        let imm5 = (raw >> 16) & 0x1f;
        if imm5 != 0 {
            let tz = imm5.trailing_zeros();
            if tz <= 3 {
                let width = if q && tz == 3 { Width::W64 } else { Width::W32 };
                let index = (imm5 >> (tz + 1)) as u8;
                return Op::VecUmov { width, elem_bits: (8u32 << tz) as u8, index, rd, rn };
            }
        }
    }

    // 5. INS (general): 0 1 0 01110000 imm5 0 0011 1 Rn Rd
    if (raw & 0xffe0_fc00) == 0x4e00_1c00 {
        let imm5 = (raw >> 16) & 0x1f;
        if imm5 != 0 {
            let tz = imm5.trailing_zeros();
            if tz <= 3 {
                let index = (imm5 >> (tz + 1)) as u8;
                return Op::VecInsGpr { elem_bits: (8u32 << tz) as u8, index, rd, rn };
            }
        }
    }

    // Crypto AES/SHA
    if ((raw & 0xff00_0000) == 0x4e00_0000 || (raw & 0xff00_0000) == 0x5e00_0000) && ((raw >> 10) & 3) == 0 {
        return Op::Unimplemented(Mnemonic::Crypto);
    }

    Op::Unimplemented(Mnemonic::Simd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmask_immediates_match_arm_spec() {
        // N=1, immr=0, imms=0 -> 0x1
        assert_eq!(decode_bitmask(1, 1, 0, 0), Some(1));
        // N=1, immr=0, imms=7 -> 0xff
        assert_eq!(decode_bitmask(1, 1, 0, 7), Some(0xff));
        // N=0, immr=0, imms=0 -> 0x5555_5555_5555_5555? Wait: N=0, imms=0 -> combined=0x3f -> len=5 (esize=32), s=0 -> 1 bit every 32 bits
        assert_eq!(decode_bitmask(1, 0, 0, 0), Some(0x0000_0001_0000_0001));
        assert_eq!(decode_bitmask(0, 0, 0, 0), Some(0x0000_0001));
        // 0xffff_ffff_ffff_fff0: N=1, s=59 (60 ones), r=60 (rot right 60 = shift left 4)
        assert_eq!(decode_bitmask(1, 1, 60, 59), Some(!0xfu64));
        // Invalid: all ones (s == levels)
        assert_eq!(decode_bitmask(1, 1, 0, 63), None);
        // Invalid: 32-bit with N=1
        assert_eq!(decode_bitmask(0, 1, 0, 0), None);
    }

    #[test]
    fn fp_imm8_decoding() {
        // 0x70 = +1.0 (sign=0, b6=1, rest=3, frac=0 -> exp=0x7f in f32)
        assert_eq!(f32::from_bits(decode_fp_imm8(0x70, FpWidth::F32) as u32), 1.0);
        assert_eq!(f64::from_bits(decode_fp_imm8(0x70, FpWidth::F64)), 1.0);
        // 0x00 = +2.0
        assert_eq!(f32::from_bits(decode_fp_imm8(0x00, FpWidth::F32) as u32), 2.0);
        // 0xf0 = -1.0
        assert_eq!(f64::from_bits(decode_fp_imm8(0xf0, FpWidth::F64)), -1.0);
        // 0x60 = +0.5
        assert_eq!(f32::from_bits(decode_fp_imm8(0x60, FpWidth::F32) as u32), 0.5);
    }

    #[test]
    fn decodes_core_instructions() {
        // adrp x16, +3 pages at 0x1_0000_1ff4 -> 0x1_0000_4000
        let ins = decode(0x9000_0010 | (3 << 29), 0x1_0000_1ff4);
        assert_eq!(ins.op, Op::Adrp { rd: 16, target: 0x1_0000_4000 });
        // pacibsp = 0xd503237f
        assert_eq!(decode(0xd503_237f, 0x1000).op, Op::Hint(HintKind::Pacibsp));
        // retab = 0xd65f0fff
        assert_eq!(decode(0xd65f_0fff, 0x1000).op, Op::Ret { rn: 30, pac: true });
        // ret = 0xd65f03c0
        assert_eq!(decode(0xd65f_03c0, 0x1000).op, Op::Ret { rn: 30, pac: false });
        // stp x29, x30, [sp, #-0x20]! = 0xa9be7bfd
        assert_eq!(
            decode(0xa9be_7bfd, 0x1000).op,
            Op::Stp { width: Width::W64, rt: 29, rt2: 30, rn: 31, mode: AddrMode::PreIndex(-0x20) }
        );
        // ldp x29, x30, [sp], #0x20 = 0xa8c27bfd
        assert_eq!(
            decode(0xa8c2_7bfd, 0x1000).op,
            Op::Ldp {
                width: Width::W64,
                signed: false,
                rt: 29,
                rt2: 30,
                rn: 31,
                mode: AddrMode::PostIndex(0x20)
            }
        );
        // bl +0x10 at 0x1000 -> 0x1010 = 0x94000004
        assert_eq!(decode(0x9400_0004, 0x1000).op, Op::Bl { target: 0x1010 });
        // movi v0.2d, #0 = 0x4f00e400
        assert_eq!(decode(0x4f00_e400, 0x1000).op, Op::VecMovImm { q: true, rd: 0, val64: 0 });
    }
}
