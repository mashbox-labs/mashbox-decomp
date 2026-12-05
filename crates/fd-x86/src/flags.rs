//! Which status flags each instruction must produce: backward liveness of the six status flags
//! over a function, from iced's per-instruction flag sets, and the *fusion* of a condition with
//! the instruction that set the flags it tests.
//!
//! A flag is computed by the lifter only when it is live after the instruction. A conditional
//! instruction (`jcc`, `setcc`, `cmovcc`) whose flags all come from one earlier instruction of the
//! same block is *fused*: it tests that instruction's operands directly (`cmp a, b; jl` becomes
//! `slt a, b`) and counts as reading no flag at all.
//!
//! The direction flag is not part of this: it is always written (`cld`, `std`) and read from its
//! register root (premise P3).

use fd_core::{FgBlock, FuncGraph};
use iced_x86::{ConditionCode, Instruction, Mnemonic, OpKind, RflagsBits};

pub(crate) const CF: u8 = 1;
pub(crate) const PF: u8 = 2;
pub(crate) const AF: u8 = 4;
pub(crate) const ZF: u8 = 8;
pub(crate) const SF: u8 = 16;
pub(crate) const OF: u8 = 32;
pub(crate) const ALL: u8 = 63;
/// Set in an instruction's liveness byte when it is a fused condition reader.
pub(crate) const FUSED: u8 = 64;

/// iced's `RflagsBits` restricted to the status flags, as a lifter flag mask.
#[inline]
pub(crate) fn mask(iced_bits: u32) -> u8 {
    const TABLE: [u8; 64] = {
        let mut table = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            let bits = i as u32;
            let mut m = 0;
            if bits & RflagsBits::OF != 0 {
                m |= OF;
            }
            if bits & RflagsBits::SF != 0 {
                m |= SF;
            }
            if bits & RflagsBits::ZF != 0 {
                m |= ZF;
            }
            if bits & RflagsBits::AF != 0 {
                m |= AF;
            }
            if bits & RflagsBits::CF != 0 {
                m |= CF;
            }
            if bits & RflagsBits::PF != 0 {
                m |= PF;
            }
            table[i] = m;
            i += 1;
        }
        table
    };
    TABLE[(iced_bits & 63) as usize]
}

/// What kind of flag-setting instruction a condition can be fused with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FlagClass {
    /// All six flags are those of `a - b` (`cmp`, `sub`, `neg`).
    Sub,
    /// CF = OF = 0, ZF SF PF from the result (`test`, `and`, `or`, `xor`).
    Logic,
    /// ZF SF PF from the result; the other flags are something else (`add`, `inc`, `dec`, ...).
    Result,
    /// CF is one bit of an operand (`bt`, `bts`, `btr`, `btc`).
    Carry,
    /// A scalar float comparison (`comiss`, `ucomisd`, ...).
    FCmp,
}

/// The fusion class of a flag-setting instruction. The lifter's semantics of these mnemonics
/// record the matching flag source whenever they lift the instruction.
pub(crate) fn flag_class(mnemonic: Mnemonic) -> Option<FlagClass> {
    use Mnemonic as M;
    Some(match mnemonic {
        M::Cmp | M::Sub | M::Neg => FlagClass::Sub,
        M::Test | M::And | M::Or | M::Xor => FlagClass::Logic,
        M::Add | M::Adc | M::Sbb | M::Inc | M::Dec => FlagClass::Result,
        M::Bt | M::Bts | M::Btr | M::Btc => FlagClass::Carry,
        M::Comiss | M::Comisd | M::Ucomiss | M::Ucomisd => FlagClass::FCmp,
        M::Vcomiss | M::Vcomisd | M::Vucomiss | M::Vucomisd => FlagClass::FCmp,
        _ => return None,
    })
}

/// The condition a `jcc`, `setcc` or `cmovcc` tests; `None` for everything else (the `loop`
/// family and `jrcxz` included: they are not pure flag tests).
#[inline]
pub(crate) fn condition_of(ins: &Instruction) -> Option<ConditionCode> {
    let cc = ins.condition_code();
    if cc == ConditionCode::None || matches!(ins.mnemonic(), Mnemonic::Loope | Mnemonic::Loopne) {
        return None;
    }
    Some(cc)
}

/// The count of a shift or rotate when it is an immediate, already masked as the CPU masks it.
pub(crate) fn immediate_count(ins: &Instruction, operand: u32, bits: u32) -> Option<u32> {
    (ins.op_kind(operand) == OpKind::Immediate8)
        .then(|| u32::from(ins.immediate8()) & if bits == 64 { 63 } else { 31 })
}

fn operand_bits(ins: &Instruction) -> u32 {
    match ins.op0_kind() {
        OpKind::Register => ins.op0_register().size() as u32 * 8,
        _ => ins.memory_size().size() as u32 * 8,
    }
}

/// A near `call` that transfers control (not the `call $+5` idiom, which only pushes).
pub(crate) fn is_real_call(ins: &Instruction) -> bool {
    ins.mnemonic() == Mnemonic::Call && !is_call_next(ins)
}

/// `call` to the next instruction: the position-independent-code idiom for reading RIP.
pub(crate) fn is_call_next(ins: &Instruction) -> bool {
    ins.mnemonic() == Mnemonic::Call
        && matches!(ins.op0_kind(), OpKind::NearBranch64 | OpKind::NearBranch32)
        && ins.near_branch_target() == ins.next_ip()
}

/// Flags an instruction reads and flags it certainly overwrites.
///
/// The second set must not over-approximate: a flag is only in it when the IR the lifter emits
/// for the instruction does not depend on the flag's previous value. Shifts and rotates by `cl`
/// (or by a zero immediate) and repeated string comparisons leave the flags alone when their
/// count is zero, so they overwrite nothing for this purpose.
pub(crate) fn effect(ins: &Instruction) -> (u8, u8) {
    use Mnemonic as M;
    let read = mask(ins.rflags_read());
    let modified = mask(ins.rflags_modified());
    let kill = match ins.mnemonic() {
        M::Shl | M::Sal | M::Shr | M::Sar | M::Rol | M::Ror | M::Rcl | M::Rcr => {
            match immediate_count(ins, 1, operand_bits(ins)) {
                Some(count) if count != 0 => modified,
                _ => 0,
            }
        }
        M::Shld | M::Shrd => match immediate_count(ins, 2, operand_bits(ins)) {
            Some(count) if count != 0 => modified,
            _ => 0,
        },
        M::Cmpsb | M::Cmpsw | M::Cmpsd | M::Cmpsq | M::Scasb | M::Scasw | M::Scasd | M::Scasq
            if ins.has_rep_prefix() || ins.has_repne_prefix() =>
        {
            0
        }
        // The callee reads no flag and returns with all of them changed (both ABIs).
        M::Call if !is_call_next(ins) => return (0, ALL),
        _ => modified,
    };
    (read, kill)
}

/// What liveness needs to know about one instruction, computed once when it is decoded.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct FlagInfo {
    /// Flags read.
    read: u8,
    /// Flags certainly overwritten.
    kill: u8,
    /// [`READER`] and the condition code of a `jcc` / `setcc` / `cmovcc`; or [`WRITER`] and the
    /// fusion class (0 for none) of an instruction that changes flags; or 0.
    role: u8,
}

const READER: u8 = 0x80;
const WRITER: u8 = 0x40;

impl FlagInfo {
    pub(crate) fn of(ins: &Instruction) -> FlagInfo {
        let (read, kill) = effect(ins);
        let role = if let Some(cc) = condition_of(ins) {
            READER | cc as u8
        } else if ins.rflags_modified() != 0 || ins.mnemonic() == Mnemonic::Call {
            WRITER
                | match flag_class(ins.mnemonic()) {
                    None => 0,
                    Some(FlagClass::Sub) => 1,
                    Some(FlagClass::Logic) => 2,
                    Some(FlagClass::Result) => 3,
                    Some(FlagClass::Carry) => 4,
                    Some(FlagClass::FCmp) => 5,
                }
        } else {
            0
        };
        FlagInfo { read, kill, role }
    }

    /// Whether a reader with this info can be fused with a writer of role `writer`.
    fn fuses_with(self, writer: u8) -> bool {
        let cc = self.role & 0x1f;
        match writer & 0x1f {
            1 | 2 | 5 => true,
            // e ne s ns p np
            3 => matches!(cc, 5 | 6 | 9 | 10 | 11 | 12),
            // b ae
            4 => matches!(cc, 3 | 4),
            _ => false,
        }
    }
}

/// Set in an instruction's liveness byte when it changes flags, so that the flag source
/// recorded by an earlier instruction is no longer current.
pub(crate) const RESETS: u8 = 128;

/// Per graph block: where its instructions are in the decoded list, and its flag summary.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct BlockFlags {
    pub first: u32,
    pub count: u32,
    /// Flags read before being overwritten in the block.
    pub used: u8,
    /// Flags certainly overwritten in the block.
    pub killed: u8,
    pub live_in: u8,
}

/// Fills `live[i]` with the flags live after instruction `i`, plus [`FUSED`] for fused readers
/// and [`RESETS`] for flag writers.
pub(crate) fn liveness(graph: &FuncGraph, infos: &[FlagInfo], blocks: &mut [BlockFlags], live: &mut Vec<u8>) {
    live.clear();
    live.resize(infos.len(), 0);

    // Fusion first: it removes flag reads. Then the local summaries.
    for block in blocks.iter_mut() {
        let range = block.first as usize..(block.first + block.count) as usize;
        let mut writer = 0;
        for i in range.clone() {
            let info = infos[i];
            if info.role & READER != 0 {
                if info.fuses_with(writer) {
                    live[i] = FUSED;
                }
            } else if info.role & WRITER != 0 {
                writer = info.role;
                live[i] = RESETS;
            }
        }
        let (mut used, mut killed) = (0, 0);
        for i in range.rev() {
            if live[i] != FUSED {
                used = infos[i].read | (used & !infos[i].kill);
                killed |= infos[i].kill;
            }
        }
        block.used = used;
        block.killed = killed;
        block.live_in = used;
    }

    // Fixpoint over the blocks, last address first (most edges go forward).
    let live_out = |blocks: &[BlockFlags], id: FgBlock| {
        let succs = graph.succs(id).iter();
        succs.fold(0, |acc, edge| acc | blocks.get(edge.target.index()).map_or(ALL, |b| b.live_in))
    };
    loop {
        let mut changed = false;
        for index in (0..blocks.len()).rev() {
            let out = live_out(blocks, FgBlock::from_u32(index as u32));
            let block = &mut blocks[index];
            let live_in = block.used | (out & !block.killed);
            if live_in != block.live_in {
                block.live_in = live_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for index in 0..blocks.len() {
        let mut current = live_out(blocks, FgBlock::from_u32(index as u32));
        let block = blocks[index];
        for i in (block.first as usize..(block.first + block.count) as usize).rev() {
            let fused = live[i] == FUSED;
            live[i] |= current;
            if !fused {
                current = infos[i].read | (current & !infos[i].kill);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use fd_core::{BlockEnd, EdgeKind, FuncGraphBuilder, Va};
    use iced_x86::{Decoder, DecoderOptions};

    use super::*;

    fn decode(bytes: &[u8]) -> Vec<Instruction> {
        Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE).iter().collect()
    }

    fn one(bytes: &[u8]) -> Instruction {
        decode(bytes)[0]
    }

    #[test]
    fn iced_flag_bits_map_to_the_lifter_masks() {
        assert_eq!(mask(RflagsBits::CF), CF);
        assert_eq!(mask(RflagsBits::OF | RflagsBits::ZF), OF | ZF);
        assert_eq!(mask(RflagsBits::DF | RflagsBits::IF | RflagsBits::AC), 0);
        let all = RflagsBits::OF
            | RflagsBits::SF
            | RflagsBits::ZF
            | RflagsBits::AF
            | RflagsBits::CF
            | RflagsBits::PF;
        assert_eq!(mask(all), ALL);
    }

    #[test]
    fn only_certain_writes_kill() {
        assert_eq!(effect(&one(&[0x48, 0x01, 0xD8])), (0, ALL)); // add rax, rbx
        assert_eq!(effect(&one(&[0x48, 0x11, 0xD8])), (CF, ALL)); // adc rax, rbx
        assert_eq!(effect(&one(&[0x48, 0xFF, 0xC0])), (0, ALL & !CF)); // inc rax
        assert_eq!(effect(&one(&[0x0F, 0x9C, 0xC0])), (SF | OF, 0)); // setl al
        // A shift by a non-zero immediate writes its flags; by zero or by `cl` it may not.
        assert_eq!(effect(&one(&[0x48, 0xC1, 0xE0, 0x03])), (0, ALL)); // shl rax, 3
        assert_eq!(effect(&one(&[0x48, 0xD1, 0xE0])), (0, ALL)); // shl rax, 1
        assert_eq!(effect(&one(&[0x48, 0xC1, 0xE0, 0x40])), (0, 0)); // shl rax, 0x40: masked to 0
        assert_eq!(effect(&one(&[0x48, 0xD3, 0xE0])), (0, 0)); // shl rax, cl
        assert_eq!(effect(&one(&[0xC1, 0xC0, 0x05])).1, CF | OF); // rol eax, 5
        assert_eq!(effect(&one(&[0xD3, 0xD0])), (CF, 0)); // rcl eax, cl
        assert_eq!(effect(&one(&[0x0F, 0xA5, 0xD8])), (0, 0)); // shld eax, ebx, cl
        assert_eq!(effect(&one(&[0x0F, 0xA4, 0xD8, 0x04])), (0, ALL)); // shld eax, ebx, 4
        // A repeated comparison with a zero count compares nothing.
        assert_eq!(effect(&one(&[0xA6])).1, ALL); // cmpsb
        assert_eq!(effect(&one(&[0xF3, 0xA6])).1, 0); // repe cmpsb
        assert_eq!(effect(&one(&[0xF2, 0xAE])).1, 0); // repne scasb
        assert_eq!(effect(&one(&[0xF3, 0xA4])), (0, 0)); // rep movsb
        // A call: flags dead before, all changed after. `call $+5` is only a push.
        assert_eq!(effect(&one(&[0xE8, 0x10, 0x00, 0x00, 0x00])), (0, ALL));
        assert_eq!(effect(&one(&[0xFF, 0xD0])), (0, ALL)); // call rax
        assert_eq!(effect(&one(&[0xE8, 0x00, 0x00, 0x00, 0x00])), (0, 0));
        assert!(is_call_next(&one(&[0xE8, 0x00, 0x00, 0x00, 0x00])) && !is_real_call(&one(&[0xC3])));
    }

    #[test]
    fn conditions_and_fusion_classes() {
        assert_eq!(condition_of(&one(&[0x7C, 0x00])), Some(ConditionCode::l)); // jl
        assert_eq!(condition_of(&one(&[0x0F, 0x94, 0xC0])), Some(ConditionCode::e)); // sete
        assert_eq!(condition_of(&one(&[0x48, 0x0F, 0x47, 0xC3])), Some(ConditionCode::a)); // cmova
        assert_eq!(condition_of(&one(&[0xE1, 0x00])), None); // loope reads ZF but is no pure test
        assert_eq!(condition_of(&one(&[0xE3, 0x00])), None); // jrcxz
        assert_eq!(condition_of(&one(&[0x90])), None);

        let fuses = |writer: &[u8], reader: &[u8]| {
            FlagInfo::of(&one(reader)).fuses_with(FlagInfo::of(&one(writer)).role)
        };
        let (jl, je, jb, js, jo) = ([0x7C, 0], [0x74, 0], [0x72, 0], [0x78, 0], [0x70, 0]);
        let cmp = [0x48, 0x39, 0xD8];
        let test = [0x48, 0x85, 0xC0];
        let add = [0x48, 0x01, 0xD8];
        let bt = [0x48, 0x0F, 0xA3, 0xD8];
        let ucomisd = [0x66, 0x0F, 0x2E, 0xC1];
        let shl = [0x48, 0xC1, 0xE0, 0x03];
        for reader in [&jl, &je, &jb, &js, &jo] {
            assert!(fuses(&cmp, reader) && fuses(&test, reader) && fuses(&ucomisd, reader));
            assert!(!fuses(&shl, reader), "shifts are no flag source");
            assert!(!fuses(&[0xE8, 0, 0, 0, 0x10], reader), "nor is a call");
        }
        assert!(
            fuses(&add, &je)
                && fuses(&add, &js)
                && !fuses(&add, &jl)
                && !fuses(&add, &jb)
                && !fuses(&add, &jo)
        );
        assert!(fuses(&bt, &jb) && !fuses(&bt, &je) && !fuses(&bt, &jl));
        assert_eq!(FlagInfo::of(&one(&[0x90])).role, 0);
    }

    /// Two blocks: `add; test` falls into `sete; jae`, whose targets read nothing.
    #[test]
    fn liveness_over_blocks() {
        let bytes = [
            0x48, 0x01, 0xF7, // 0x1000 add rdi, rsi
            0x48, 0x85, 0xD2, // 0x1003 test rdx, rdx
            0x0F, 0x94, 0xC0, // 0x1006 sete al
            0x73, 0x00, // 0x1009 jae 0x100b
            0xC3, // 0x100b ret
        ];
        let insts = decode(&bytes);
        let infos: Vec<FlagInfo> = insts.iter().map(FlagInfo::of).collect();
        let mut b = FuncGraphBuilder::new();
        let mut graph = FuncGraph::new();
        b.begin(Va(0x1000));
        let first = b.block(Va(0x1000), Va(0x1006), BlockEnd::Fallthrough);
        let second = b.block(Va(0x1006), Va(0x100b), BlockEnd::CondJump);
        b.block(Va(0x100b), Va(0x100c), BlockEnd::Return);
        b.edge(first, EdgeKind::Fallthrough, Va(0x1006));
        b.edge(second, EdgeKind::CondTaken, Va(0x100b));
        b.edge(second, EdgeKind::CondNotTaken, Va(0x100b));
        b.finish(&mut graph).unwrap();
        let mut blocks = [
            BlockFlags { first: 0, count: 2, ..BlockFlags::default() },
            BlockFlags { first: 2, count: 2, ..BlockFlags::default() },
            BlockFlags { first: 4, count: 1, ..BlockFlags::default() },
        ];
        let mut live = Vec::new();
        liveness(&graph, &infos, &mut blocks, &mut live);
        // The readers are in another block than `test`, so they are not fused and ZF and CF
        // are live across the edge; `add`'s flags are all overwritten by `test`.
        assert_eq!(live, [RESETS, RESETS | ZF | CF, CF, 0, 0]);
        assert_eq!(blocks[1].live_in, ZF | CF);
        assert_eq!((blocks[0].used, blocks[0].killed), (0, ALL));

        // As one block the readers fuse with `test` and no flag is live anywhere.
        let mut one_block = [BlockFlags { first: 0, count: 4, ..BlockFlags::default() }, blocks[2]];
        let mut b = FuncGraphBuilder::new();
        b.begin(Va(0x1000));
        let head = b.block(Va(0x1000), Va(0x100b), BlockEnd::CondJump);
        b.block(Va(0x100b), Va(0x100c), BlockEnd::Return);
        b.edge(head, EdgeKind::CondTaken, Va(0x100b));
        b.edge(head, EdgeKind::CondNotTaken, Va(0x100b));
        b.finish(&mut graph).unwrap();
        liveness(&graph, &infos, &mut one_block, &mut live);
        assert_eq!(live, [RESETS, RESETS, FUSED, FUSED, 0]);
    }

    /// A flag live around a loop stays live through the fixpoint.
    #[test]
    fn liveness_reaches_a_fixpoint_over_a_loop() {
        let bytes = [
            0x48, 0x39, 0xF7, // 0x1000 cmp rdi, rsi
            0x48, 0x8D, 0x40, 0x01, // 0x1003 lea rax, [rax+1]
            0xE2, 0xFA, // 0x1007 loop 0x1003
            0x0F, 0x9C, 0xC0, // 0x1009 setl al
            0xC3, // 0x100c ret
        ];
        let insts = decode(&bytes);
        let infos: Vec<FlagInfo> = insts.iter().map(FlagInfo::of).collect();
        let mut b = FuncGraphBuilder::new();
        let mut graph = FuncGraph::new();
        b.begin(Va(0x1000));
        let entry = b.block(Va(0x1000), Va(0x1003), BlockEnd::Fallthrough);
        let body = b.block(Va(0x1003), Va(0x1009), BlockEnd::CondJump);
        b.block(Va(0x1009), Va(0x100d), BlockEnd::Return);
        b.edge(entry, EdgeKind::Fallthrough, Va(0x1003));
        b.edge(body, EdgeKind::CondTaken, Va(0x1003));
        b.edge(body, EdgeKind::CondNotTaken, Va(0x1009));
        b.finish(&mut graph).unwrap();
        let mut blocks = [
            BlockFlags { first: 0, count: 1, ..BlockFlags::default() },
            BlockFlags { first: 1, count: 2, ..BlockFlags::default() },
            BlockFlags { first: 3, count: 2, ..BlockFlags::default() },
        ];
        let mut live = Vec::new();
        liveness(&graph, &infos, &mut blocks, &mut live);
        // `setl` is in another block than `cmp`: SF and OF are live through the loop body.
        assert_eq!(live, [RESETS | SF | OF, SF | OF, SF | OF, 0, 0]);
    }
}
