//! Human-readable AArch64 assembly formatter (standard ARMv8 / LLVM syntax with canonical aliases).

use std::fmt::Write;

use crate::decode::*;

fn reg_zr(w: Width, r: u8) -> &'static str {
    const X: [&str; 32] = [
        "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15",
        "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28", "x29",
        "x30", "xzr",
    ];
    const W: [&str; 32] = [
        "w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "w10", "w11", "w12", "w13", "w14", "w15",
        "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26", "w27", "w28", "w29",
        "w30", "wzr",
    ];
    match w {
        Width::W64 => X[(r & 31) as usize],
        Width::W32 => W[(r & 31) as usize],
    }
}

fn reg_sp(w: Width, r: u8) -> &'static str {
    if (r & 31) == 31 {
        match w {
            Width::W64 => "sp",
            Width::W32 => "wsp",
        }
    } else {
        reg_zr(w, r)
    }
}

fn fp_reg(size: MemSize, r: u8) -> String {
    let prefix = match size {
        MemSize::B8 => 'b',
        MemSize::H16 => 'h',
        MemSize::W32 => 's',
        MemSize::X64 => 'd',
        MemSize::Q128 => 'q',
    };
    format!("{prefix}{}", r & 31)
}

fn fp_w_reg(w: FpWidth, r: u8) -> String {
    let prefix = match w {
        FpWidth::F32 => 's',
        FpWidth::F64 => 'd',
    };
    format!("{prefix}{}", r & 31)
}

fn fmt_addr(out: &mut String, rn: u8, mode: AddrMode) {
    let base = reg_sp(Width::W64, rn);
    match mode {
        AddrMode::Offset(0) => {
            let _ = write!(out, "[{base}]");
        }
        AddrMode::Offset(off) => {
            if off < 0 {
                let _ = write!(out, "[{base}, #{off}]");
            } else {
                let _ = write!(out, "[{base}, #{off:#x}]");
            }
        }
        AddrMode::PreIndex(off) => {
            if off < 0 {
                let _ = write!(out, "[{base}, #{off}]!");
            } else {
                let _ = write!(out, "[{base}, #{off:#x}]!");
            }
        }
        AddrMode::PostIndex(off) => {
            if off < 0 {
                let _ = write!(out, "[{base}], #{off}");
            } else {
                let _ = write!(out, "[{base}], #{off:#x}");
            }
        }
        AddrMode::RegOffset { rm, extend, shift } => {
            let rm_name = if matches!(extend, ExtendKind::Uxtw | ExtendKind::Sxtw) {
                reg_zr(Width::W32, rm)
            } else {
                reg_zr(Width::W64, rm)
            };
            if extend == ExtendKind::Uxtx && shift == 0 {
                let _ = write!(out, "[{base}, {rm_name}]");
            } else if extend == ExtendKind::Uxtx {
                let _ = write!(out, "[{base}, {rm_name}, lsl #{shift}]");
            } else if shift == 0 {
                let _ = write!(out, "[{base}, {rm_name}, {}]", extend.name());
            } else {
                let _ = write!(out, "[{base}, {rm_name}, {} #{shift}]", extend.name());
            }
        }
    }
}

fn pad_mnem(out: &mut String, mnem: &str) {
    out.push_str(mnem);
    let pad = 8usize.saturating_sub(mnem.len()).max(1);
    for _ in 0..pad {
        out.push(' ');
    }
}

/// Formats one decoded instruction into `out`.
pub fn format_inst(inst: &Inst, out: &mut String) {
    match inst.op {
        Op::Adr { rd, target } => {
            pad_mnem(out, "adr");
            let _ = write!(out, "{}, {target:#x}", reg_zr(Width::W64, rd));
        }
        Op::Adrp { rd, target } => {
            pad_mnem(out, "adrp");
            let _ = write!(out, "{}, {target:#x}", reg_zr(Width::W64, rd));
        }
        Op::AddImm { width, sub, set_flags, rd, rn, imm } => {
            if !sub && !set_flags && imm == 0 && (rd == 31 || rn == 31) {
                pad_mnem(out, "mov");
                let _ = write!(out, "{}, {}", reg_sp(width, rd), reg_sp(width, rn));
            } else if set_flags && rd == 31 {
                pad_mnem(out, if sub { "cmp" } else { "cmn" });
                let _ = write!(out, "{}, #{imm:#x}", reg_sp(width, rn));
            } else {
                let mnem = match (sub, set_flags) {
                    (false, false) => "add",
                    (false, true) => "adds",
                    (true, false) => "sub",
                    (true, true) => "subs",
                };
                pad_mnem(out, mnem);
                let dst = if set_flags { reg_zr(width, rd) } else { reg_sp(width, rd) };
                let _ = write!(out, "{dst}, {}, #{imm:#x}", reg_sp(width, rn));
            }
        }
        Op::AddShift { width, sub, set_flags, rd, rn, rm, shift, amount } => {
            if set_flags && rd == 31 {
                pad_mnem(out, if sub { "cmp" } else { "cmn" });
                let _ = write!(out, "{}, {}", reg_zr(width, rn), reg_zr(width, rm));
            } else if sub && rn == 31 {
                pad_mnem(out, if set_flags { "negs" } else { "neg" });
                let _ = write!(out, "{}, {}", reg_zr(width, rd), reg_zr(width, rm));
            } else {
                let mnem = match (sub, set_flags) {
                    (false, false) => "add",
                    (false, true) => "adds",
                    (true, false) => "sub",
                    (true, true) => "subs",
                };
                pad_mnem(out, mnem);
                let _ = write!(out, "{}, {}, {}", reg_zr(width, rd), reg_zr(width, rn), reg_zr(width, rm));
            }
            if amount != 0 {
                let _ = write!(out, ", {} #{amount}", shift.name());
            }
        }
        Op::AddExt { width, sub, set_flags, rd, rn, rm, extend, shift } => {
            let rm_w = if matches!(extend, ExtendKind::Uxtx | ExtendKind::Sxtx) && width == Width::W64 {
                Width::W64
            } else {
                Width::W32
            };
            if set_flags && rd == 31 {
                pad_mnem(out, if sub { "cmp" } else { "cmn" });
                let _ = write!(out, "{}, {}, {}", reg_sp(width, rn), reg_zr(rm_w, rm), extend.name());
            } else {
                let mnem = match (sub, set_flags) {
                    (false, false) => "add",
                    (false, true) => "adds",
                    (true, false) => "sub",
                    (true, true) => "subs",
                };
                pad_mnem(out, mnem);
                let dst = if set_flags { reg_zr(width, rd) } else { reg_sp(width, rd) };
                let _ = write!(out, "{dst}, {}, {}, {}", reg_sp(width, rn), reg_zr(rm_w, rm), extend.name());
            }
            if shift != 0 {
                let _ = write!(out, " #{shift}");
            }
        }
        Op::AddCarry { width, sub, set_flags, rd, rn, rm } => {
            let mnem = match (sub, set_flags) {
                (false, false) => "adc",
                (false, true) => "adcs",
                (true, false) => "sbc",
                (true, true) => "sbcs",
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, {}, {}", reg_zr(width, rd), reg_zr(width, rn), reg_zr(width, rm));
        }
        Op::LogImm { width, op, set_flags, rd, rn, imm } => {
            if set_flags && rd == 31 {
                pad_mnem(out, "tst");
                let _ = write!(out, "{}, #{imm:#x}", reg_zr(width, rn));
            } else if op == LogOp::Orr && !set_flags && rn == 31 {
                pad_mnem(out, "mov");
                let _ = write!(out, "{}, #{imm:#x}", reg_sp(width, rd));
            } else {
                let mnem = match (op, set_flags) {
                    (LogOp::And, false) => "and",
                    (LogOp::And, true) => "ands",
                    (LogOp::Orr, _) => "orr",
                    (LogOp::Eor, _) => "eor",
                };
                pad_mnem(out, mnem);
                let dst = if set_flags { reg_zr(width, rd) } else { reg_sp(width, rd) };
                let _ = write!(out, "{dst}, {}, #{imm:#x}", reg_zr(width, rn));
            }
        }
        Op::LogShift { width, op, invert, set_flags, rd, rn, rm, shift, amount } => {
            if op == LogOp::Orr && !invert && !set_flags && rn == 31 && shift == ShiftKind::Lsl && amount == 0
            {
                pad_mnem(out, "mov");
                let _ = write!(out, "{}, {}", reg_zr(width, rd), reg_zr(width, rm));
                return;
            }
            if op == LogOp::Orr && invert && !set_flags && rn == 31 {
                pad_mnem(out, "mvn");
                let _ = write!(out, "{}, {}", reg_zr(width, rd), reg_zr(width, rm));
            } else if op == LogOp::And && !invert && set_flags && rd == 31 {
                pad_mnem(out, "tst");
                let _ = write!(out, "{}, {}", reg_zr(width, rn), reg_zr(width, rm));
            } else {
                let mnem = match (op, invert, set_flags) {
                    (LogOp::And, false, false) => "and",
                    (LogOp::And, true, false) => "bic",
                    (LogOp::And, false, true) => "ands",
                    (LogOp::And, true, true) => "bics",
                    (LogOp::Orr, false, _) => "orr",
                    (LogOp::Orr, true, _) => "orn",
                    (LogOp::Eor, false, _) => "eor",
                    (LogOp::Eor, true, _) => "eon",
                };
                pad_mnem(out, mnem);
                let _ = write!(out, "{}, {}, {}", reg_zr(width, rd), reg_zr(width, rn), reg_zr(width, rm));
            }
            if amount != 0 {
                let _ = write!(out, ", {} #{amount}", shift.name());
            }
        }
        Op::MoveWide { width, op, rd, imm16, shift } => {
            let mnem = match op {
                MoveWideOp::Movn => "movn",
                MoveWideOp::Movz => "mov",
                MoveWideOp::Movk => "movk",
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, #{imm16:#x}", reg_zr(width, rd));
            if shift != 0 {
                let _ = write!(out, ", lsl #{shift}");
            }
        }
        Op::Bitfield { width, op, rd, rn, immr, imms } => {
            let max_bit = (width.bits() - 1) as u8;
            match op {
                BitfieldOp::Ubfm if imms == max_bit => {
                    pad_mnem(out, "lsr");
                    let _ = write!(out, "{}, {}, #{immr}", reg_zr(width, rd), reg_zr(width, rn));
                }
                BitfieldOp::Ubfm if immr == 0 && imms == 7 => {
                    pad_mnem(out, "uxtb");
                    let _ = write!(out, "{}, {}", reg_zr(width, rd), reg_zr(Width::W32, rn));
                }
                BitfieldOp::Ubfm if immr == 0 && imms == 15 => {
                    pad_mnem(out, "uxth");
                    let _ = write!(out, "{}, {}", reg_zr(width, rd), reg_zr(Width::W32, rn));
                }
                BitfieldOp::Ubfm if imms + 1 == immr => {
                    pad_mnem(out, "lsl");
                    let sh = width.bits() as u8 - immr;
                    let _ = write!(out, "{}, {}, #{sh}", reg_zr(width, rd), reg_zr(width, rn));
                }
                BitfieldOp::Sbfm if imms == max_bit => {
                    pad_mnem(out, "asr");
                    let _ = write!(out, "{}, {}, #{immr}", reg_zr(width, rd), reg_zr(width, rn));
                }
                BitfieldOp::Sbfm if immr == 0 && imms == 7 => {
                    pad_mnem(out, "sxtb");
                    let _ = write!(out, "{}, {}", reg_zr(width, rd), reg_zr(Width::W32, rn));
                }
                BitfieldOp::Sbfm if immr == 0 && imms == 15 => {
                    pad_mnem(out, "sxth");
                    let _ = write!(out, "{}, {}", reg_zr(width, rd), reg_zr(Width::W32, rn));
                }
                BitfieldOp::Sbfm if width == Width::W64 && immr == 0 && imms == 31 => {
                    pad_mnem(out, "sxtw");
                    let _ = write!(out, "{}, {}", reg_zr(Width::W64, rd), reg_zr(Width::W32, rn));
                }
                _ => {
                    let mnem = match op {
                        BitfieldOp::Sbfm => "sbfm",
                        BitfieldOp::Bfm => "bfm",
                        BitfieldOp::Ubfm => "ubfm",
                    };
                    pad_mnem(out, mnem);
                    let _ = write!(out, "{}, {}, #{immr}, #{imms}", reg_zr(width, rd), reg_zr(width, rn));
                }
            }
        }
        Op::Extr { width, rd, rn, rm, lsb } => {
            if rn == rm {
                pad_mnem(out, "ror");
                let _ = write!(out, "{}, {}, #{lsb}", reg_zr(width, rd), reg_zr(width, rn));
            } else {
                pad_mnem(out, "extr");
                let _ = write!(
                    out,
                    "{}, {}, {}, #{lsb}",
                    reg_zr(width, rd),
                    reg_zr(width, rn),
                    reg_zr(width, rm)
                );
            }
        }
        Op::CondCmpReg { width, add, rn, rm, nzcv, cond } => {
            pad_mnem(out, if add { "ccmn" } else { "ccmp" });
            let _ = write!(out, "{}, {}, #{nzcv:#x}, {}", reg_zr(width, rn), reg_zr(width, rm), cond.name());
        }
        Op::CondCmpImm { width, add, rn, imm5, nzcv, cond } => {
            pad_mnem(out, if add { "ccmn" } else { "ccmp" });
            let _ = write!(out, "{}, #{imm5:#x}, #{nzcv:#x}, {}", reg_zr(width, rn), cond.name());
        }
        Op::CondSel { width, op, rd, rn, rm, cond } => {
            if op == CondSelOp::Csinc && rn == 31 && rm == 31 && !matches!(cond, Cond::Al | Cond::Nv) {
                pad_mnem(out, "cset");
                let _ = write!(out, "{}, {}", reg_zr(width, rd), cond.invert().name());
            } else if op == CondSelOp::Csinv && rn == 31 && rm == 31 && !matches!(cond, Cond::Al | Cond::Nv) {
                pad_mnem(out, "csetm");
                let _ = write!(out, "{}, {}", reg_zr(width, rd), cond.invert().name());
            } else {
                let mnem = match op {
                    CondSelOp::Csel => "csel",
                    CondSelOp::Csinc => "csinc",
                    CondSelOp::Csinv => "csinv",
                    CondSelOp::Csneg => "csneg",
                };
                pad_mnem(out, mnem);
                let _ = write!(
                    out,
                    "{}, {}, {}, {}",
                    reg_zr(width, rd),
                    reg_zr(width, rn),
                    reg_zr(width, rm),
                    cond.name()
                );
            }
        }
        Op::Dp2 { width, op, rd, rn, rm } => {
            let mnem = match op {
                Dp2Op::Udiv => "udiv",
                Dp2Op::Sdiv => "sdiv",
                Dp2Op::Lslv => "lsl",
                Dp2Op::Lsrv => "lsr",
                Dp2Op::Asrv => "asr",
                Dp2Op::Rorv => "ror",
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, {}, {}", reg_zr(width, rd), reg_zr(width, rn), reg_zr(width, rm));
        }
        Op::Dp1 { width, op, rd, rn } => {
            let mnem = match op {
                Dp1Op::Rbit => "rbit",
                Dp1Op::Rev16 => "rev16",
                Dp1Op::Rev32 => "rev32",
                Dp1Op::Rev => "rev",
                Dp1Op::Clz => "clz",
                Dp1Op::Cls => "cls",
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, {}", reg_zr(width, rd), reg_zr(width, rn));
        }
        Op::Mul { width, op, rd, rn, rm, ra } => match op {
            MulOp::Madd if ra == 31 => {
                pad_mnem(out, "mul");
                let _ = write!(out, "{}, {}, {}", reg_zr(width, rd), reg_zr(width, rn), reg_zr(width, rm));
            }
            MulOp::Msub if ra == 31 => {
                pad_mnem(out, "mneg");
                let _ = write!(out, "{}, {}, {}", reg_zr(width, rd), reg_zr(width, rn), reg_zr(width, rm));
            }
            MulOp::Smaddl if ra == 31 => {
                pad_mnem(out, "smull");
                let _ = write!(
                    out,
                    "{}, {}, {}",
                    reg_zr(Width::W64, rd),
                    reg_zr(Width::W32, rn),
                    reg_zr(Width::W32, rm)
                );
            }
            MulOp::Umaddl if ra == 31 => {
                pad_mnem(out, "umull");
                let _ = write!(
                    out,
                    "{}, {}, {}",
                    reg_zr(Width::W64, rd),
                    reg_zr(Width::W32, rn),
                    reg_zr(Width::W32, rm)
                );
            }
            MulOp::Smulh | MulOp::Umulh => {
                pad_mnem(out, if op == MulOp::Smulh { "smulh" } else { "umulh" });
                let _ = write!(
                    out,
                    "{}, {}, {}",
                    reg_zr(Width::W64, rd),
                    reg_zr(Width::W64, rn),
                    reg_zr(Width::W64, rm)
                );
            }
            _ => {
                let (mnem, src_w) = match op {
                    MulOp::Madd => ("madd", width),
                    MulOp::Msub => ("msub", width),
                    MulOp::Smaddl => ("smaddl", Width::W32),
                    MulOp::Smsubl => ("smsubl", Width::W32),
                    MulOp::Umaddl => ("umaddl", Width::W32),
                    MulOp::Umsubl => ("umsubl", Width::W32),
                    MulOp::Smulh | MulOp::Umulh => unreachable!(),
                };
                pad_mnem(out, mnem);
                let _ = write!(
                    out,
                    "{}, {}, {}, {}",
                    reg_zr(width, rd),
                    reg_zr(src_w, rn),
                    reg_zr(src_w, rm),
                    reg_zr(width, ra)
                );
            }
        },
        Op::B { target } => {
            pad_mnem(out, "b");
            let _ = write!(out, "{target:#x}");
        }
        Op::Bl { target } => {
            pad_mnem(out, "bl");
            let _ = write!(out, "{target:#x}");
        }
        Op::BCond { cond, target } => {
            let mnem = format!("b.{}", cond.name());
            pad_mnem(out, &mnem);
            let _ = write!(out, "{target:#x}");
        }
        Op::Cbz { width, non_zero, rt, target } => {
            pad_mnem(out, if non_zero { "cbnz" } else { "cbz" });
            let _ = write!(out, "{}, {target:#x}", reg_zr(width, rt));
        }
        Op::Tbz { non_zero, rt, bit, target } => {
            pad_mnem(out, if non_zero { "tbnz" } else { "tbz" });
            let w = if bit >= 32 { Width::W64 } else { Width::W32 };
            let _ = write!(out, "{}, #{bit}, {target:#x}", reg_zr(w, rt));
        }
        Op::Br { rn, pac } => {
            pad_mnem(out, if pac { "braa" } else { "br" });
            out.push_str(reg_zr(Width::W64, rn));
        }
        Op::Blr { rn, pac } => {
            pad_mnem(out, if pac { "blraa" } else { "blr" });
            out.push_str(reg_zr(Width::W64, rn));
        }
        Op::Ret { rn, pac } => {
            if pac {
                out.push_str("retab");
            } else if rn == 30 {
                out.push_str("ret");
            } else {
                pad_mnem(out, "ret");
                out.push_str(reg_zr(Width::W64, rn));
            }
        }
        Op::LdrLit { width, signed, rt, target } => {
            pad_mnem(out, if signed { "ldrsw" } else { "ldr" });
            let _ = write!(out, "{}, {target:#x}", reg_zr(width, rt));
        }
        Op::Ldr { size, signed, dest_width, rt, rn, mode } => {
            let mnem = match (size, signed) {
                (MemSize::B8, false) => "ldrb",
                (MemSize::B8, true) => "ldrsb",
                (MemSize::H16, false) => "ldrh",
                (MemSize::H16, true) => "ldrsh",
                (MemSize::W32, true) => "ldrsw",
                _ => "ldr",
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, ", reg_zr(dest_width, rt));
            fmt_addr(out, rn, mode);
        }
        Op::Str { size, rt, rn, mode } => {
            let (mnem, w) = match size {
                MemSize::B8 => ("strb", Width::W32),
                MemSize::H16 => ("strh", Width::W32),
                MemSize::W32 => ("str", Width::W32),
                _ => ("str", Width::W64),
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, ", reg_zr(w, rt));
            fmt_addr(out, rn, mode);
        }
        Op::Ldp { width, signed, rt, rt2, rn, mode } => {
            pad_mnem(out, if signed { "ldpsw" } else { "ldp" });
            let _ = write!(out, "{}, {}, ", reg_zr(width, rt), reg_zr(width, rt2));
            fmt_addr(out, rn, mode);
        }
        Op::Stp { width, rt, rt2, rn, mode } => {
            pad_mnem(out, "stp");
            let _ = write!(out, "{}, {}, ", reg_zr(width, rt), reg_zr(width, rt2));
            fmt_addr(out, rn, mode);
        }
        Op::Ldar { size, rt, rn } => {
            let (mnem, w) = match size {
                MemSize::B8 => ("ldarb", Width::W32),
                MemSize::H16 => ("ldarh", Width::W32),
                MemSize::W32 => ("ldar", Width::W32),
                _ => ("ldar", Width::W64),
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, [{}]", reg_zr(w, rt), reg_sp(Width::W64, rn));
        }
        Op::Stlr { size, rt, rn } => {
            let (mnem, w) = match size {
                MemSize::B8 => ("stlrb", Width::W32),
                MemSize::H16 => ("stlrh", Width::W32),
                MemSize::W32 => ("stlr", Width::W32),
                _ => ("stlr", Width::W64),
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, [{}]", reg_zr(w, rt), reg_sp(Width::W64, rn));
        }
        Op::Ldxr { size, rt, rn } => {
            let w = if size == MemSize::X64 { Width::W64 } else { Width::W32 };
            pad_mnem(out, "ldxr");
            let _ = write!(out, "{}, [{}]", reg_zr(w, rt), reg_sp(Width::W64, rn));
        }
        Op::Stxr { size, rs, rt, rn } => {
            let w = if size == MemSize::X64 { Width::W64 } else { Width::W32 };
            pad_mnem(out, "stxr");
            let _ =
                write!(out, "{}, {}, [{}]", reg_zr(Width::W32, rs), reg_zr(w, rt), reg_sp(Width::W64, rn));
        }
        Op::Ldxp { width, rt, rt2, rn } => {
            pad_mnem(out, "ldxp");
            let _ =
                write!(out, "{}, {}, [{}]", reg_zr(width, rt), reg_zr(width, rt2), reg_sp(Width::W64, rn));
        }
        Op::Stxp { width, rs, rt, rt2, rn } => {
            pad_mnem(out, "stxp");
            let _ = write!(
                out,
                "{}, {}, {}, [{}]",
                reg_zr(Width::W32, rs),
                reg_zr(width, rt),
                reg_zr(width, rt2),
                reg_sp(Width::W64, rn)
            );
        }
        Op::Atomic { op, size, rs, rt, rn } => {
            let mnem = match op {
                AtomicOp::Add => "ldadd",
                AtomicOp::Clr => "ldclr",
                AtomicOp::Eor => "ldeor",
                AtomicOp::Set => "ldset",
                AtomicOp::Swp => "swp",
            };
            let w = if size == MemSize::X64 { Width::W64 } else { Width::W32 };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, {}, [{}]", reg_zr(w, rs), reg_zr(w, rt), reg_sp(Width::W64, rn));
        }
        Op::Cas { size, rs, rt, rn } => {
            let w = if size == MemSize::X64 { Width::W64 } else { Width::W32 };
            pad_mnem(out, "cas");
            let _ = write!(out, "{}, {}, [{}]", reg_zr(w, rs), reg_zr(w, rt), reg_sp(Width::W64, rn));
        }
        Op::Prfm => out.push_str("prfm"),
        Op::LdrLitFp { size, rt, target } => {
            pad_mnem(out, "ldr");
            let _ = write!(out, "{}, {target:#x}", fp_reg(size, rt));
        }
        Op::LdrFp { size, rt, rn, mode } => {
            pad_mnem(out, "ldr");
            let _ = write!(out, "{}, ", fp_reg(size, rt));
            fmt_addr(out, rn, mode);
        }
        Op::StrFp { size, rt, rn, mode } => {
            pad_mnem(out, "str");
            let _ = write!(out, "{}, ", fp_reg(size, rt));
            fmt_addr(out, rn, mode);
        }
        Op::LdpFp { size, rt, rt2, rn, mode } => {
            pad_mnem(out, "ldp");
            let _ = write!(out, "{}, {}, ", fp_reg(size, rt), fp_reg(size, rt2));
            fmt_addr(out, rn, mode);
        }
        Op::StpFp { size, rt, rt2, rn, mode } => {
            pad_mnem(out, "stp");
            let _ = write!(out, "{}, {}, ", fp_reg(size, rt), fp_reg(size, rt2));
            fmt_addr(out, rn, mode);
        }
        Op::FpUnary { width, op, rd, rn } => {
            let mnem = match op {
                FpUnOp::Mov => "fmov",
                FpUnOp::Abs => "fabs",
                FpUnOp::Neg => "fneg",
                FpUnOp::Sqrt => "fsqrt",
                FpUnOp::RintN => "frintn",
                FpUnOp::RintP => "frintp",
                FpUnOp::RintM => "frintm",
                FpUnOp::RintZ => "frintz",
                FpUnOp::RintA => "frinta",
                FpUnOp::RintI => "frinti",
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, {}", fp_w_reg(width, rd), fp_w_reg(width, rn));
        }
        Op::FpBinary { width, op, rd, rn, rm } => {
            let mnem = match op {
                FpBinOp::Mul => "fmul",
                FpBinOp::Div => "fdiv",
                FpBinOp::Add => "fadd",
                FpBinOp::Sub => "fsub",
                FpBinOp::Max => "fmax",
                FpBinOp::Min => "fmin",
                FpBinOp::MaxNm => "fmaxnm",
                FpBinOp::MinNm => "fminnm",
                FpBinOp::NMul => "fnmul",
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, {}, {}", fp_w_reg(width, rd), fp_w_reg(width, rn), fp_w_reg(width, rm));
        }
        Op::FpMulAdd { width, op, rd, rn, rm, ra } => {
            let mnem = match op {
                FpMulAddOp::Fmadd => "fmadd",
                FpMulAddOp::Fmsub => "fmsub",
                FpMulAddOp::Fnmadd => "fnmadd",
                FpMulAddOp::Fnmsub => "fnmsub",
            };
            pad_mnem(out, mnem);
            let _ = write!(
                out,
                "{}, {}, {}, {}",
                fp_w_reg(width, rd),
                fp_w_reg(width, rn),
                fp_w_reg(width, rm),
                fp_w_reg(width, ra)
            );
        }
        Op::FpCmp { width, rn, rm } => {
            pad_mnem(out, "fcmp");
            match rm {
                Some(rm) => {
                    let _ = write!(out, "{}, {}", fp_w_reg(width, rn), fp_w_reg(width, rm));
                }
                None => {
                    let _ = write!(out, "{}, #0.0", fp_w_reg(width, rn));
                }
            }
        }
        Op::FpCsel { width, rd, rn, rm, cond } => {
            pad_mnem(out, "fcsel");
            let _ = write!(
                out,
                "{}, {}, {}, {}",
                fp_w_reg(width, rd),
                fp_w_reg(width, rn),
                fp_w_reg(width, rm),
                cond.name()
            );
        }
        Op::FpMovImm { width, rd, bits } => {
            pad_mnem(out, "fmov");
            match width {
                FpWidth::F32 => {
                    let _ = write!(out, "{}, #{}", fp_w_reg(width, rd), f32::from_bits(bits as u32));
                }
                FpWidth::F64 => {
                    let _ = write!(out, "{}, #{}", fp_w_reg(width, rd), f64::from_bits(bits));
                }
            }
        }
        Op::FpCvt { src, dst, rd, rn } => {
            pad_mnem(out, "fcvt");
            let _ = write!(out, "{}, {}", fp_w_reg(dst, rd), fp_w_reg(src, rn));
        }
        Op::IntToFp { int_width, fp_width, signed, rd, rn } => {
            pad_mnem(out, if signed { "scvtf" } else { "ucvtf" });
            let _ = write!(out, "{}, {}", fp_w_reg(fp_width, rd), reg_zr(int_width, rn));
        }
        Op::FpToInt { fp_width, int_width, signed, mode, rd, rn } => {
            let mnem = match (mode, signed) {
                (FpRoundMode::Zero, true) => "fcvtzs",
                (FpRoundMode::Zero, false) => "fcvtzu",
                (FpRoundMode::NearestEven, true) => "fcvtns",
                (FpRoundMode::NearestEven, false) => "fcvtnu",
                (FpRoundMode::PlusInf, true) => "fcvtps",
                (FpRoundMode::PlusInf, false) => "fcvtpu",
                (FpRoundMode::MinusInf, true) => "fcvtms",
                (FpRoundMode::MinusInf, false) => "fcvtmu",
                (FpRoundMode::NearestAway, true) => "fcvtas",
                (FpRoundMode::NearestAway, false) => "fcvtau",
            };
            pad_mnem(out, mnem);
            let _ = write!(out, "{}, {}", reg_zr(int_width, rd), fp_w_reg(fp_width, rn));
        }
        Op::FmovToGpr { width, rd, rn } => {
            pad_mnem(out, "fmov");
            let fw = if width == Width::W64 { FpWidth::F64 } else { FpWidth::F32 };
            let _ = write!(out, "{}, {}", reg_zr(width, rd), fp_w_reg(fw, rn));
        }
        Op::FmovFromGpr { width, rd, rn } => {
            pad_mnem(out, "fmov");
            let fw = if width == Width::W64 { FpWidth::F64 } else { FpWidth::F32 };
            let _ = write!(out, "{}, {}", fp_w_reg(fw, rd), reg_zr(width, rn));
        }
        Op::VecMovImm { q, rd, val64 } => {
            pad_mnem(out, "movi");
            let suffix = if q { ".2d" } else { "" };
            if q {
                let _ = write!(out, "v{rd}{suffix}, #{val64:#x}");
            } else {
                let _ = write!(out, "d{rd}, #{val64:#x}");
            }
        }
        Op::VecBin { q, op, rd, rn, rm } => {
            let arr = if q { "16b" } else { "8b" };
            if op == VecBinOp::Orr && rn == rm {
                pad_mnem(out, "mov");
                let _ = write!(out, "v{rd}.{arr}, v{rn}.{arr}");
            } else {
                let mnem = match op {
                    VecBinOp::And => "and",
                    VecBinOp::Bic => "bic",
                    VecBinOp::Orr => "orr",
                    VecBinOp::Orn => "orn",
                    VecBinOp::Eor => "eor",
                };
                pad_mnem(out, mnem);
                let _ = write!(out, "v{rd}.{arr}, v{rn}.{arr}, v{rm}.{arr}");
            }
        }
        Op::VecAddSub { q, sub, elem_bits, rd, rn, rm } => {
            pad_mnem(out, if sub { "sub" } else { "add" });
            let arr = match (q, elem_bits) {
                (false, 8) => "8b",
                (true, 8) => "16b",
                (false, 16) => "4h",
                (true, 16) => "8h",
                (false, 32) => "2s",
                (true, 32) => "4s",
                _ => "2d",
            };
            let _ = write!(out, "v{rd}.{arr}, v{rn}.{arr}, v{rm}.{arr}");
        }
        Op::VecDupGpr { q, elem_bits, rd, rn } => {
            pad_mnem(out, "dup");
            let (arr, w) = match (q, elem_bits) {
                (false, 8) => ("8b", Width::W32),
                (true, 8) => ("16b", Width::W32),
                (false, 16) => ("4h", Width::W32),
                (true, 16) => ("8h", Width::W32),
                (false, 32) => ("2s", Width::W32),
                (true, 32) => ("4s", Width::W32),
                _ => ("2d", Width::W64),
            };
            let _ = write!(out, "v{rd}.{arr}, {}", reg_zr(w, rn));
        }
        Op::VecUmov { width, elem_bits, index, rd, rn } => {
            pad_mnem(out, "umov");
            let elem = match elem_bits {
                8 => 'b',
                16 => 'h',
                32 => 's',
                _ => 'd',
            };
            let _ = write!(out, "{}, v{rn}.{elem}[{index}]", reg_zr(width, rd));
        }
        Op::VecInsGpr { elem_bits, index, rd, rn } => {
            pad_mnem(out, "ins");
            let (elem, w) = match elem_bits {
                8 => ('b', Width::W32),
                16 => ('h', Width::W32),
                32 => ('s', Width::W32),
                _ => ('d', Width::W64),
            };
            let _ = write!(out, "v{rd}.{elem}[{index}], {}", reg_zr(w, rn));
        }
        Op::PacOp { rd } => {
            pad_mnem(out, "pac");
            out.push_str(reg_zr(Width::W64, rd));
        }
        Op::Hint(kind) => {
            let name = match kind {
                HintKind::Nop => "nop",
                HintKind::Yield => "yield",
                HintKind::Wfe => "wfe",
                HintKind::Wfi => "wfi",
                HintKind::Sev => "sev",
                HintKind::Sevl => "sevl",
                HintKind::Paciasp => "paciasp",
                HintKind::Pacibsp => "pacibsp",
                HintKind::Autiasp => "autiasp",
                HintKind::Autibsp => "autibsp",
                HintKind::Xpaclri => "xpaclri",
                HintKind::Bti => "bti",
                HintKind::Csdb => "csdb",
                HintKind::Other(_) => "hint",
            };
            out.push_str(name);
        }
        Op::Barrier(kind) => {
            let name = match kind {
                BarrierKind::Clrex => "clrex",
                BarrierKind::Dsb => "dsb",
                BarrierKind::Dmb => "dmb",
                BarrierKind::Isb => "isb",
            };
            out.push_str(name);
        }
        Op::Svc { imm16 } => {
            pad_mnem(out, "svc");
            let _ = write!(out, "#{imm16:#x}");
        }
        Op::Brk { imm16 } => {
            pad_mnem(out, "brk");
            let _ = write!(out, "#{imm16:#x}");
        }
        Op::Hlt { imm16 } => {
            pad_mnem(out, "hlt");
            let _ = write!(out, "#{imm16:#x}");
        }
        Op::Udf { imm16 } => {
            pad_mnem(out, "udf");
            let _ = write!(out, "#{imm16:#x}");
        }
        Op::Mrs { rt, sysreg } => {
            pad_mnem(out, "mrs");
            match sysreg {
                0x5e82 => {
                    let _ = write!(out, "{}, tpidr_el0", reg_zr(Width::W64, rt));
                }
                0x5e83 => {
                    let _ = write!(out, "{}, tpidrro_el0", reg_zr(Width::W64, rt));
                }
                _ => {
                    let _ = write!(out, "{}, sreg_{sysreg:#x}", reg_zr(Width::W64, rt));
                }
            }
        }
        Op::Msr { rt, sysreg } => {
            pad_mnem(out, "msr");
            let _ = write!(out, "sreg_{sysreg:#x}, {}", reg_zr(Width::W64, rt));
        }
        Op::Unimplemented(m) => {
            pad_mnem(out, m.name());
            let _ = write!(out, ".word {:#010x}", inst.raw);
        }
        Op::Invalid => {
            pad_mnem(out, ".word");
            let _ = write!(out, "{:#010x}", inst.raw);
        }
    }
}

/// Short mnemonic label for an unlifted instruction word (used in `__unknown("...", ...)`).
pub fn mnemonic_name(raw: u32) -> &'static str {
    let inst = decode(raw, 0);
    match inst.op {
        Op::Unimplemented(m) => m.name(),
        Op::Invalid => "invalid",
        _ => "arm64",
    }
}
