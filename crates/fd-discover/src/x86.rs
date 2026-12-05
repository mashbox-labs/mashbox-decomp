//! x86-64: instruction classification over `iced-x86`, padding, slot-jump scanning and the
//! register effects used by the jump-table prover (which lives in [`crate::x86_tables`]).

use fd_core::Va;
use fd_image::{Bytes, FuncHint, HintFlags, HintSource, Image};
use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, InstructionInfoOptions,
    Mnemonic, OpAccess, OpKind, Register,
};

use crate::isa::{
    ChainBlock, Cursor, Flow, Isa, JumpProof, RegEffect, RegFact, StackOp, Step, TargetCheck, Trap,
};
use crate::program::Thunk;

pub(crate) struct X86<const BITNESS: u32 = 64>;

pub(crate) struct X86Cursor<'a> {
    decoder: Decoder<'a>,
    va: u64,
    instr: Instruction,
    /// `lea r11, [rsp+n]` was decoded since the last `seek` and `r11` not written since: its
    /// writes are `StackOp::ClobberScratch`.
    scratch: bool,
    /// A register loaded from a constant address (`mov r64, [rip+x]`) since the last `seek`, not
    /// written since, and the address.
    loaded: Option<(Register, u64)>,
    /// What [`Cursor::register_slot`] answers for the instruction just decoded.
    call_slot: Option<u64>,
    /// The constants `rax`, `rcx` and `rdx` hold, as far as the straight-line decode since the
    /// last `seek` shows (before the instruction just decoded when it is a call or a jump).
    constants: [Option<(u64, u64)>; 3],
    /// Most recent 2 pushed values on 32-bit x86 (`pushed[0]` = `[esp+0]`, `pushed[1]` = `[esp+4]`)
    /// so `GetCurrentProcess -> push eax -> TerminateProcess` and `RaiseException` are recognised.
    pushed: [Option<(u64, u64)>; 2],
    bitness: u32,
    /// The instruction just decoded is a call: the next decode forgets the constants, unless
    /// the caller said what the call returned.
    after_call: bool,
}

/// `rax`, `rcx`, `rdx` as indexes of [`X86Cursor::constants`].
fn tracked(register: Register) -> Option<usize> {
    match register.full_register() {
        Register::RAX => Some(0),
        Register::RCX => Some(1),
        Register::RDX => Some(2),
        _ => None,
    }
}

impl X86Cursor<'_> {
    /// Keeps [`X86Cursor::constants`] up to date after a decode. Only instructions without
    /// implicit register operands keep what is known: anything else forgets everything. A
    /// call is applied at the next decode, so that its own arguments can be read after it.
    #[inline]
    fn track_constants(&mut self) {
        let instr = &self.instr;
        let mnemonic = instr.mnemonic();
        if self.bitness == 32 && mnemonic == Mnemonic::Push {
            let at = instr.ip();
            let val = match instr.op0_kind() {
                OpKind::Register => tracked(instr.op0_register()).and_then(|s| self.constants[s]),
                OpKind::Immediate8to32 | OpKind::Immediate32 => {
                    Some(((instr.immediate(0) as u32 as i32) as i64 as u64, at))
                }
                _ => None,
            };
            self.pushed = [val, self.pushed[0]];
            return;
        }
        if self.constants == [None; 3] && !matches!(mnemonic, Mnemonic::Mov | Mnemonic::Xor | Mnemonic::Or) {
            return;
        }
        let dest = (instr.op0_kind() == OpKind::Register).then(|| instr.op0_register());
        let slot = dest.and_then(tracked);
        let at = instr.ip();
        let narrow = |register: Register, value: u64| match register.size() {
            8 => Some(value),
            4 => Some(value & 0xffff_ffff),
            _ => None,
        };
        match mnemonic {
            Mnemonic::Mov => {
                let Some(slot) = slot else { return };
                let register = instr.op0_register();
                self.constants[slot] = match instr.op1_kind() {
                    OpKind::Immediate32 | OpKind::Immediate64 | OpKind::Immediate32to64 => {
                        narrow(register, instr.immediate(1)).map(|value| (value, at))
                    }
                    OpKind::Register if instr.op1_register().size() == register.size() => {
                        tracked(instr.op1_register())
                            .and_then(|from| self.constants[from])
                            .and_then(|(value, set)| narrow(register, value).map(|value| (value, set)))
                    }
                    _ => None,
                };
            }
            Mnemonic::Xor if slot.is_some() && instr.op1_kind() == OpKind::Register => {
                let register = instr.op0_register();
                let zero = if instr.op1_register() == register { narrow(register, 0) } else { None };
                self.constants[slot.unwrap_or(0)] = zero.map(|value| (value, at));
            }
            Mnemonic::Or if slot.is_some() && instr.op0_register().size() == 8 => {
                let all_ones = instr.op1_kind() == OpKind::Immediate8to64 && instr.immediate(1) == u64::MAX;
                self.constants[slot.unwrap_or(0)] = all_ones.then_some((u64::MAX, at));
            }
            Mnemonic::Lea
            | Mnemonic::Movzx
            | Mnemonic::Movsx
            | Mnemonic::Movsxd
            | Mnemonic::Xor
            | Mnemonic::Or
            | Mnemonic::And
            | Mnemonic::Add
            | Mnemonic::Sub => {
                if let Some(slot) = slot {
                    self.constants[slot] = None;
                }
            }
            Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Push | Mnemonic::Nop => {}
            _ => self.constants = [None; 3],
        }
    }

    /// Keeps [`X86Cursor::loaded`] and [`X86Cursor::call_slot`] up to date after a decode.
    #[inline]
    fn track_loads(&mut self) {
        let instr = &self.instr;
        self.call_slot = None;
        let flow = instr.flow_control();
        if matches!(flow, FlowControl::IndirectCall | FlowControl::IndirectBranch)
            && instr.op0_kind() == OpKind::Register
            && let Some((register, slot)) = self.loaded
            && instr.op0_register() == register
        {
            self.call_slot = Some(slot);
        }
        if instr.mnemonic() == Mnemonic::Mov
            && instr.op0_kind() == OpKind::Register
            && (instr.op0_register().is_gpr64() || instr.op0_register().is_gpr32())
            && instr.op1_kind() == OpKind::Memory
            && let Some(slot) = constant_address(instr)
        {
            self.loaded = Some((instr.op0_register(), slot));
            return;
        }
        let Some((register, _)) = self.loaded else { return };
        let writes =
            |i: u32| instr.op_kind(i) == OpKind::Register && instr.op_register(i).full_register() == register;
        let reads_only =
            matches!(instr.mnemonic(), Mnemonic::Push | Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Bt);
        let exchange = matches!(instr.mnemonic(), Mnemonic::Xchg | Mnemonic::Xadd) && writes(1);
        if matches!(flow, FlowControl::Call | FlowControl::IndirectCall)
            || (writes(0) && !reads_only && !matches!(flow, FlowControl::IndirectBranch))
            || exchange
        {
            self.loaded = None;
        }
    }
}

impl Cursor for X86Cursor<'_> {
    fn seek(&mut self, offset: usize) {
        // An offset past the end leaves the decoder where it is; `step` then reports `Invalid`
        // because the caller never asks for an address outside the range.
        if self.decoder.set_position(offset).is_ok() {
            self.decoder.set_ip(self.va.wrapping_add(offset as u64));
        }
        self.scratch = false;
        self.loaded = None;
        self.constants = [None; 3];
        self.pushed = [None; 2];
        self.after_call = false;
    }

    #[inline]
    fn step(&mut self) -> Step {
        if std::mem::take(&mut self.after_call) {
            self.constants = [None; 3];
            self.pushed = [None; 2];
        }
        self.decoder.decode_out(&mut self.instr);
        let instr = &self.instr;
        if instr.is_invalid() {
            return Step { len: 0, flow: Flow::Invalid };
        }
        let flow = match instr.flow_control() {
            FlowControl::Next => match instr.code() {
                Code::Hlt => Flow::Trap(Trap::Break),
                _ => Flow::Next,
            },
            FlowControl::Call if instr.is_call_near() => Flow::Call(instr.near_branch_target()),
            // syscall, sysenter, vmcall...: they return to the next instruction.
            FlowControl::Call => Flow::Next,
            FlowControl::IndirectCall => Flow::CallIndirect,
            FlowControl::UnconditionalBranch if instr.is_jmp_short_or_near() => {
                Flow::Jump(instr.near_branch_target())
            }
            FlowControl::UnconditionalBranch => Flow::Stop,
            FlowControl::IndirectBranch => Flow::JumpIndirect,
            FlowControl::ConditionalBranch => Flow::CondJump(instr.near_branch_target()),
            FlowControl::Return if instr.mnemonic() == Mnemonic::Ret => Flow::Return,
            FlowControl::Return => Flow::Stop,
            FlowControl::Interrupt => match instr.code() {
                Code::Int3 | Code::Int1 => Flow::Trap(Trap::Break),
                // `int 0x29` is the Windows fail-fast interrupt; elsewhere it faults.
                Code::Int_imm8 if instr.immediate8() == 0x29 => Flow::Trap(Trap::Undefined),
                _ => Flow::Next,
            },
            FlowControl::XbeginXabortXend if instr.mnemonic() == Mnemonic::Xbegin => {
                Flow::CondJump(instr.near_branch_target())
            }
            FlowControl::XbeginXabortXend => Flow::Next,
            FlowControl::Exception => Flow::Trap(Trap::Undefined),
        };
        let len = instr.len() as u32;
        self.track_loads();
        match flow {
            Flow::Call(_) | Flow::CallIndirect => self.after_call = true,
            Flow::Next => self.track_constants(),
            // Any other transfer: the decode goes on at an address a `seek` names, or on the
            // not-taken side, where the registers hold what they held.
            _ => {}
        }
        Step { len, flow }
    }

    fn argument_constant(&self, index: usize) -> Option<(u64, u64)> {
        if self.bitness == 32 {
            return self.pushed.get(index).copied().flatten();
        }
        // `rcx`, `rdx`: the convention of a PE's imports.
        self.constants.get(index + 1).copied().flatten()
    }

    fn set_result(&mut self, value: u64) {
        self.constants = [Some((value, self.instr.ip())), None, None];
        self.pushed = [None; 2];
        self.after_call = false;
    }

    fn register_slot(&self) -> Option<u64> {
        self.call_slot
    }

    fn constant_slot(&self) -> Option<u64> {
        let instr = &self.instr;
        if instr.op0_kind() != OpKind::Memory
            || !(instr.is_jmp_near_indirect() || instr.is_call_near_indirect())
        {
            return None;
        }
        constant_address(instr)
    }

    #[inline]
    fn address_operand(&self, immediates: bool) -> Option<u64> {
        let instr = &self.instr;
        if instr.is_ip_rel_memory_operand() {
            return (instr.mnemonic() == Mnemonic::Lea).then(|| instr.ip_rel_memory_address());
        }
        if !immediates || !matches!(instr.mnemonic(), Mnemonic::Mov | Mnemonic::Push) {
            return None;
        }
        let last = instr.op_count().checked_sub(1)?;
        match instr.op_kind(last) {
            OpKind::Immediate32 | OpKind::Immediate64 | OpKind::Immediate32to64 => {
                Some(instr.immediate(last))
            }
            _ => None,
        }
    }

    fn suspicious(&self, relaxed: bool) -> bool {
        let instr = &self.instr;
        use Mnemonic as M;
        match instr.mnemonic() {
            M::In | M::Out | M::Insb | M::Insw | M::Insd | M::Outsb | M::Outsw | M::Outsd => true,
            M::Hlt | M::Cli | M::Sti | M::Iret | M::Iretd | M::Iretq | M::Retf => true,
            M::Lgdt | M::Lidt | M::Lldt | M::Ltr | M::Lmsw | M::Clts | M::Invlpg | M::Invd | M::Wbinvd => {
                true
            }
            M::Wrmsr | M::Rdmsr | M::Sysret | M::Sysretq | M::Sysexit | M::Sysexitq | M::Swapgs => true,
            M::Vmcall | M::Vmlaunch | M::Vmresume | M::Vmxoff | M::Vmmcall => true,
            M::Int | M::Into | M::Int1 => true,
            M::Jmp | M::Call => instr.is_jmp_far_indirect() || instr.is_call_far_indirect(),
            M::Mov => {
                let special = |r: Register| r.is_cr() || r.is_dr() || r.is_segment_register();
                (0..instr.op_count())
                    .any(|i| instr.op_kind(i) == OpKind::Register && special(instr.op_register(i)))
            }
            // `00 xx`, a two-byte `add [reg], reg8`: what zero bytes and small data decode to
            // (`00 00` is `add [rax], al`). Real code has it too (libpng's `add [rdx], al`):
            // `relaxed` accepts it except as `00 00`.
            M::Add
                if instr.code() == Code::Add_rm8_r8 && instr.len() == 2 && instr.memory_displ_size() == 0 =>
            {
                !relaxed
                    || (instr.op0_kind() == OpKind::Memory
                        && matches!(instr.memory_base(), Register::RAX | Register::EAX)
                        && instr.memory_index() == Register::None
                        && instr.op1_register() == Register::AL)
            }
            _ => false,
        }
    }

    #[inline]
    fn stack_op(&mut self) -> Option<StackOp> {
        let instr = &self.instr;
        let names_r11 = |i: u32| {
            instr.op_kind(i) == OpKind::Register && instr.op_register(i).full_register() == Register::R11
        };
        if names_r11(0)
            && !matches!(instr.mnemonic(), Mnemonic::Push | Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Bt)
        {
            // MSVC's epilogue of a frame with saved vector registers: `lea r11, [rsp+n]`, the
            // restores through `r11`, `mov rsp, r11`.
            if instr.mnemonic() == Mnemonic::Lea
                && instr.op0_register() == Register::R11
                && instr.memory_base() == Register::RSP
                && instr.memory_index() == Register::None
                && let Ok(n) = i32::try_from(instr.memory_displacement64() as i64)
            {
                self.scratch = true;
                return Some(StackOp::SetScratch(n));
            }
            if std::mem::take(&mut self.scratch) {
                return Some(match stack_op(instr) {
                    None => StackOp::ClobberScratch,
                    // Writes `r11` and the stack pointer or the frame register: not followed.
                    Some(_) => StackOp::Lost,
                });
            }
        } else if self.scratch
            && (matches!(instr.flow_control(), FlowControl::Call | FlowControl::IndirectCall)
                || (matches!(instr.mnemonic(), Mnemonic::Xchg | Mnemonic::Xadd) && names_r11(1)))
        {
            self.scratch = false;
            return Some(match stack_op(instr) {
                None => StackOp::ClobberScratch,
                Some(_) => StackOp::Lost,
            });
        }
        if instr.mnemonic() == Mnemonic::Mov
            && instr.op0_kind() == OpKind::Register
            && instr.op0_register() == Register::RSP
            && names_r11(1)
            && instr.op1_register() == Register::R11
        {
            return Some(StackOp::FromScratch);
        }
        stack_op(instr)
    }
}

/// Whether instructions with this code move the stack pointer or may write a register named by
/// their second operand: the ones [`stack_op`] must look at even when their first operand is no
/// part of `rsp` or `rbp`. One bit per `Code`, built once.
fn implicit_stack_codes() -> &'static [u64] {
    static TABLE: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        use Mnemonic as M;
        let mut bits = vec![0u64; Code::values().len().div_ceil(64)];
        for code in Code::values() {
            let relevant = matches!(
                code.mnemonic(),
                M::Push
                    | M::Pushf
                    | M::Pushfd
                    | M::Pushfq
                    | M::Pop
                    | M::Popf
                    | M::Popfd
                    | M::Popfq
                    | M::Leave
                    | M::Enter
                    | M::Xchg
                    | M::Xadd
            );
            if relevant {
                bits[code as usize / 64] |= 1 << (code as usize % 64);
            }
        }
        bits
    })
}

/// What `instr` does to `rsp` and `rbp` (see [`StackOp`]). Only the forms compilers use for
/// frames are understood; any other write of `rsp` is [`StackOp::Lost`], of `rbp`
/// [`StackOp::ClobberFrame`].
fn stack_op(instr: &Instruction) -> Option<StackOp> {
    use Mnemonic as M;
    let register = |i: u32| (instr.op_kind(i) == OpKind::Register).then(|| instr.op_register(i));
    let full = |i: u32| register(i).map(Register::full_register);
    // Most instructions neither name `rsp` or `rbp` first nor move the stack pointer.
    let code = instr.code() as usize;
    let implicit = implicit_stack_codes().get(code / 64).is_some_and(|word| word >> (code % 64) & 1 != 0);
    if !implicit && !matches!(full(0), Some(Register::RSP | Register::RBP)) {
        return None;
    }
    match instr.mnemonic() {
        // `push rsp` stores the old value: a push like any other.
        M::Push | M::Pushf | M::Pushfd | M::Pushfq => Some(StackOp::Grow(-instr.stack_pointer_increment())),
        M::Popf | M::Popfd | M::Popfq => Some(StackOp::Grow(-instr.stack_pointer_increment())),
        M::Pop => Some(match full(0) {
            Some(Register::RSP) => StackOp::Lost,
            Some(Register::RBP) => StackOp::PopFrame(-instr.stack_pointer_increment()),
            _ => StackOp::Grow(-instr.stack_pointer_increment()),
        }),
        M::Leave if matches!(instr.code(), Code::Leaveq | Code::Leaved) => Some(StackOp::Leave),
        M::Enter
            if matches!(instr.code(), Code::Enterq_imm16_imm8 | Code::Enterd_imm16_imm8)
                && instr.immediate8_2nd() == 0 =>
        {
            Some(StackOp::Enter(i32::from(instr.immediate16())))
        }
        M::Leave | M::Enter => Some(StackOp::Lost),
        // Calls return with the stack pointer where it was (P4); a return or jump ends the path.
        M::Call | M::Ret | M::Jmp => None,
        // Read their first operand only.
        M::Cmp | M::Test | M::Bt | M::Nop => None,
        M::Xchg | M::Xadd => {
            let (a, b) = (full(0), full(1));
            if a == Some(Register::RSP) || b == Some(Register::RSP) {
                Some(StackOp::Lost)
            } else if a == Some(Register::RBP) || b == Some(Register::RBP) {
                Some(StackOp::ClobberFrame)
            } else {
                None
            }
        }
        mnemonic => match full(0)? {
            Register::RSP => Some(rsp_write(instr, mnemonic, register(0), register(1))),
            Register::RBP => Some(rbp_write(instr, mnemonic, register(0), register(1))),
            _ => None,
        },
    }
}

/// `instr` writes its first operand, a part of `rsp` / `esp`.
fn rsp_write(
    instr: &Instruction,
    mnemonic: Mnemonic,
    dest: Option<Register>,
    src: Option<Register>,
) -> StackOp {
    let is_32 = dest == Some(Register::ESP);
    if dest != Some(Register::RSP) && !is_32 {
        // A narrower write merges: not a frame operation.
        return StackOp::Lost;
    }
    let constant = |value: i64| i32::try_from(value).ok();
    let op = match mnemonic {
        Mnemonic::Sub | Mnemonic::Add
            if matches!(
                instr.op1_kind(),
                OpKind::Immediate8to64
                    | OpKind::Immediate32to64
                    | OpKind::Immediate8to32
                    | OpKind::Immediate32
            ) =>
        {
            let raw = if is_32 {
                (instr.immediate(1) as u32 as i32) as i64
            } else {
                instr.immediate(1) as i64
            };
            let n = constant(raw);
            if mnemonic == Mnemonic::Sub {
                n.map(StackOp::Grow)
            } else {
                n.and_then(i32::checked_neg).map(StackOp::Grow)
            }
        }
        Mnemonic::Lea if instr.memory_index() == Register::None => {
            let raw = if is_32 {
                (instr.memory_displacement64() as u32 as i32) as i64
            } else {
                instr.memory_displacement64() as i64
            };
            let disp = constant(raw);
            match instr.memory_base() {
                Register::RSP | Register::ESP => disp.and_then(i32::checked_neg).map(StackOp::Grow),
                Register::RBP | Register::EBP => disp.map(StackOp::FromFrame),
                _ => None,
            }
        }
        Mnemonic::Mov if matches!(src, Some(Register::RBP | Register::EBP)) => Some(StackOp::FromFrame(0)),
        _ => None,
    };
    op.unwrap_or(StackOp::Lost)
}

/// `instr` writes its first operand, a part of `rbp` / `ebp`.
fn rbp_write(
    instr: &Instruction,
    mnemonic: Mnemonic,
    dest: Option<Register>,
    src: Option<Register>,
) -> StackOp {
    let is_32 = dest == Some(Register::EBP);
    if dest != Some(Register::RBP) && !is_32 {
        return StackOp::ClobberFrame;
    }
    match mnemonic {
        Mnemonic::Mov if matches!(src, Some(Register::RSP | Register::ESP)) => StackOp::SetFrame(0),
        Mnemonic::Lea
            if matches!(instr.memory_base(), Register::RSP | Register::ESP)
                && instr.memory_index() == Register::None =>
        {
            let raw = if is_32 {
                (instr.memory_displacement64() as u32 as i32) as i64
            } else {
                instr.memory_displacement64() as i64
            };
            i32::try_from(raw).map_or(StackOp::ClobberFrame, StackOp::SetFrame)
        }
        _ => StackOp::ClobberFrame,
    }
}

/// The stack the unwind codes of a Win64 `UNWIND_INFO` describe: the sum of the pushes and
/// allocations. `None` when the frame is not fixed by them: a frame register (the stack pointer
/// is then recovered from it), a machine frame, a code this decoder does not know (version 2
/// epilogue codes), or a truncated array.
fn win64_frame_size(codes: &[u8]) -> Option<i32> {
    const PUSH_NONVOL: u8 = 0;
    const ALLOC_LARGE: u8 = 1;
    const ALLOC_SMALL: u8 = 2;
    const SAVE_NONVOL: u8 = 4;
    const SAVE_NONVOL_FAR: u8 = 5;
    const SAVE_XMM128: u8 = 8;
    const SAVE_XMM128_FAR: u8 = 9;
    let slot = |i: usize| -> Option<u32> {
        let bytes = codes.get(2 * i..2 * i + 2)?;
        Some(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])))
    };
    let mut size: u32 = 0;
    let mut i = 0;
    while i < codes.len() / 2 {
        let code = slot(i)?;
        let (op, info) = ((code >> 8) as u8 & 0xf, code >> 12);
        let (bytes, slots) = match op {
            PUSH_NONVOL => (8, 1),
            ALLOC_LARGE if info == 0 => (slot(i + 1)? * 8, 2),
            ALLOC_LARGE if info == 1 => (slot(i + 1)? | slot(i + 2)? << 16, 3),
            ALLOC_SMALL => (info * 8 + 8, 1),
            SAVE_NONVOL | SAVE_XMM128 => (0, 2),
            SAVE_NONVOL_FAR | SAVE_XMM128_FAR => (0, 3),
            _ => return None,
        };
        size = size.checked_add(bytes)?;
        i += slots;
    }
    i32::try_from(size).ok()
}

/// The address of the instruction's memory operand when no register takes part in it.
fn constant_address(instr: &Instruction) -> Option<u64> {
    if instr.is_ip_rel_memory_operand() {
        return Some(instr.ip_rel_memory_address());
    }
    let plain = instr.memory_base() == Register::None
        && instr.memory_index() == Register::None
        && instr.segment_prefix() == Register::None;
    plain.then(|| instr.memory_displacement64())
}

/// The number (0 = rax ... 15 = r15) of the 64-bit register `reg` is part of.
pub(crate) fn gpr_number(reg: Register) -> Option<u8> {
    let full = reg.full_register();
    full.is_gpr64().then(|| full.number() as u8)
}

/// Whether a call preserves general register `number` under the image's ABI (premise P1).
pub(crate) fn call_preserves(number: u8, win64: bool) -> bool {
    // rbx, rsp, rbp, r12-r15; Win64 adds rsi and rdi.
    matches!(number, 3 | 4 | 5 | 12..=15) || (win64 && matches!(number, 6 | 7))
}

fn writes(access: OpAccess) -> bool {
    matches!(access, OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite)
}

impl<const BITNESS: u32> Isa for X86<BITNESS> {
    type Cursor<'a> = X86Cursor<'a>;

    fn cursor<'a>(bytes: &'a [u8], va: u64) -> X86Cursor<'a> {
        X86Cursor {
            decoder: Decoder::with_ip(BITNESS, bytes, va, DecoderOptions::NONE),
            va,
            instr: Instruction::default(),
            scratch: false,
            loaded: None,
            call_slot: None,
            constants: [None; 3],
            pushed: [None; 2],
            bitness: BITNESS,
            after_call: false,
        }
    }

    fn padding_len(bytes: &[u8]) -> usize {
        match bytes {
            [] => 0,
            [fill @ (0xCC | 0x00), ..] => bytes.iter().take_while(|b| *b == fill).count(),
            [0x90, ..] => 1,
            _ => {
                let window = bytes.get(..15).unwrap_or(bytes);
                let instr = Decoder::new(BITNESS, window, DecoderOptions::NONE).decode();
                let filler = match instr.mnemonic() {
                    Mnemonic::Nop | Mnemonic::Ud2 => true,
                    // `lea reg, [reg+0]`, the assembler's older multi-byte padding.
                    Mnemonic::Lea => {
                        instr.memory_base() == instr.op0_register()
                            && instr.memory_index() == Register::None
                            && instr.memory_displacement64() == 0
                            && instr.op0_register().is_gpr64()
                    }
                    _ => false,
                };
                if filler && !instr.is_invalid() { instr.len() } else { 0 }
            }
        }
    }

    fn is_function_fill(before: u8) -> bool {
        before == 0xCC
    }

    fn is_hotpatch_nop(bytes: &[u8]) -> bool {
        bytes.starts_with(&[0x66, 0x90])
    }

    fn scan_slot_jumps(bytes: &[u8], va: u64, from: usize, to: usize, found: &mut dyn FnMut(usize, u64)) {
        // `FF 25 disp32`: jmp qword ptr [rip+disp32], optionally after `endbr64`.
        const ENDBR64: [u8; 4] = [0xF3, 0x0F, 0x1E, 0xFA];
        for at in from..to.min(bytes.len().saturating_sub(5)) {
            if bytes[at] == 0xFF && bytes[at + 1] == 0x25 {
                let disp = i32::from_le_bytes([bytes[at + 2], bytes[at + 3], bytes[at + 4], bytes[at + 5]]);
                let slot = va.wrapping_add(at as u64 + 6).wrapping_add_signed(i64::from(disp));
                found(at, slot);
                if at >= 4 && bytes[at - 4..at] == ENDBR64 {
                    found(at - 4, slot);
                }
            }
        }
    }

    fn resolve_jump<'a>(
        image: &Image,
        code: &dyn Fn(u32, u32) -> Option<(&'a [u8], u64)>,
        chain: &[ChainBlock],
        facts: &dyn Fn(u8) -> RegFact,
        check: &mut dyn TargetCheck,
    ) -> JumpProof {
        crate::x86_tables::resolve(image, code, chain, facts, check)
    }

    fn thunk_shape(bytes: &[u8], va: u64) -> Option<Thunk> {
        let mut decoder = Decoder::with_ip(BITNESS, bytes, va, DecoderOptions::NONE);
        let mut code = [Instruction::default(); 3];
        let mut len = 0;
        while decoder.can_decode() {
            let slot = code.get_mut(len)?;
            *slot = decoder.decode();
            len += 1;
        }
        let direct = |j: &Instruction| {
            matches!(
                j.code(),
                Code::Jmp_rel32_64 | Code::Jmp_rel8_64 | Code::Jmp_rel32_32 | Code::Jmp_rel8_32
            )
            .then(|| Va(j.near_branch_target()))
        };
        match &code[..len] {
            [j] if (j.code() == Code::Jmp_rm64
                && j.op0_kind() == OpKind::Register
                && j.op0_register() == Register::RAX)
                || (j.code() == Code::Jmp_rm32
                    && j.op0_kind() == OpKind::Register
                    && j.op0_register() == Register::EAX) =>
            {
                Some(Thunk::JumpRax)
            }
            [j] => direct(j).map(|target| Thunk::Jump { target }),
            [adjust, j]
                if adjust.op0_kind() == OpKind::Register && adjust.op0_register() == Register::RCX =>
            {
                let target = direct(j)?;
                let delta = match (adjust.mnemonic(), adjust.op1_kind()) {
                    (Mnemonic::Add, OpKind::Immediate8to64 | OpKind::Immediate32to64) => {
                        adjust.immediate32() as i32
                    }
                    (Mnemonic::Sub, OpKind::Immediate8to64 | OpKind::Immediate32to64) => {
                        (adjust.immediate32() as i32).checked_neg()?
                    }
                    (Mnemonic::Lea, OpKind::Memory)
                        if adjust.memory_base() == Register::RCX
                            && adjust.memory_index() == Register::None =>
                    {
                        i32::try_from(adjust.memory_displacement64() as i64).ok()?
                    }
                    _ => return None,
                };
                Some(Thunk::ThisAdjust { target, delta })
            }
            [load, j]
                if load.code() == Code::Mov_r64_rm64
                    && load.op0_register() == Register::RAX
                    && load.op1_kind() == OpKind::Memory
                    && load.memory_base() == Register::RCX
                    && load.memory_index() == Register::None
                    && load.memory_displacement64() == 0
                    && j.code() == Code::Jmp_rm64
                    && j.op0_kind() == OpKind::Memory
                    && j.memory_base() == Register::RAX
                    && j.memory_index() == Register::None
                    && j.segment_prefix() == Register::None =>
            {
                let offset = u32::try_from(j.memory_displacement64()).ok()?;
                Some(Thunk::VirtualCall { offset })
            }
            _ => None,
        }
    }

    fn unwind_depth(image: &Image, hint: &FuncHint) -> Option<(u32, i32)> {
        if hint.source != HintSource::Pdata || hint.flags.contains(HintFlags::CHAINED) {
            return None;
        }
        let record = image.unwind_info(hint)?.record;
        let Bytes::Mapped(header) = image.bytes_at(record, 4) else { return None };
        let Bytes::Mapped(codes) = image.bytes_at(record.checked_add(4)?, 2 * u64::from(header[2])) else {
            return None;
        };
        Some((u32::from(header[1]), win64_frame_size(codes)?))
    }

    fn block_effect(bytes: &[u8], va: u64, reg: u8, win64: bool) -> RegEffect {
        let mut decoder = Decoder::with_ip(BITNESS, bytes, va, DecoderOptions::NONE);
        let mut factory = InstructionInfoFactory::new();
        let mut instr = Instruction::default();
        let mut effect = RegEffect::Keep;
        while decoder.can_decode() {
            decoder.decode_out(&mut instr);
            if instr.is_invalid() {
                return RegEffect::Set(RegFact::Unknown);
            }
            if instr.is_call_near() || instr.is_call_near_indirect() || instr.is_call_far_indirect() {
                if !call_preserves(reg, win64) {
                    effect = RegEffect::Set(RegFact::Unknown);
                }
                continue;
            }
            let info = factory.info_options(&instr, InstructionInfoOptions::NO_MEMORY_USAGE);
            let mut written = None;
            for used in info.used_registers() {
                if writes(used.access()) && gpr_number(used.register()) == Some(reg) {
                    // A conditional write leaves the value unknown.
                    let always = matches!(used.access(), OpAccess::Write | OpAccess::ReadWrite);
                    written = Some(always && written.unwrap_or(true));
                }
            }
            if let Some(always) = written {
                effect = RegEffect::Set(if always { written_fact(&instr, reg) } else { RegFact::Unknown });
            }
        }
        effect
    }
}

/// What is known about general register `reg` after `instr` wrote it unconditionally.
pub(crate) fn written_fact(instr: &Instruction, reg: u8) -> RegFact {
    // Only a write through the destination operand of the whole 32- or 64-bit register is
    // understood; an implicit or partial write leaves the value unknown.
    let dest = instr.op0_register();
    let explicit = instr.op0_kind() == OpKind::Register && gpr_number(dest) == Some(reg);
    if !explicit || !(dest.is_gpr64() || dest.is_gpr32()) {
        return RegFact::Unknown;
    }
    match instr.mnemonic() {
        Mnemonic::Lea if instr.is_ip_rel_memory_operand() && dest.is_gpr64() => {
            RegFact::Const(instr.ip_rel_memory_address())
        }
        Mnemonic::Mov
            if matches!(
                instr.op1_kind(),
                OpKind::Immediate64 | OpKind::Immediate32to64 | OpKind::Immediate32
            ) =>
        {
            RegFact::Const(instr.immediate(1))
        }
        Mnemonic::Xor if instr.op1_kind() == OpKind::Register && instr.op1_register() == dest => {
            RegFact::Const(0)
        }
        Mnemonic::Movzx => RegFact::Zext(match instr.op1_kind() {
            OpKind::Register => instr.op1_register().size() as u8 * 8,
            _ => instr.memory_size().size() as u8 * 8,
        }),
        // `bsf`/`bsr` with a zero source leave the whole register as it was.
        Mnemonic::Bsf | Mnemonic::Bsr => RegFact::Unknown,
        // Any other write of a 32-bit register clears the upper half.
        _ if dest.is_gpr32() => RegFact::Zext(32),
        _ => RegFact::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flows(bytes: &[u8]) -> Vec<(u32, Flow)> {
        let mut cursor = X86::cursor(bytes, 0x1000);
        let mut out = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            let step = cursor.step();
            out.push((step.len, step.flow));
            if step.len == 0 {
                break;
            }
            at += step.len as usize;
        }
        out
    }

    /// The constants the argument registers hold at the last instruction of `bytes` (a call or
    /// a jump), after `result` was given for every earlier call.
    fn arguments(bytes: &[u8], result: Option<u64>) -> [Option<u64>; 2] {
        let mut cursor = X86::cursor(bytes, 0x1000);
        let mut at = 0;
        loop {
            let step = cursor.step();
            at += step.len as usize;
            if at >= bytes.len() || step.len == 0 {
                return [0, 1].map(|i| cursor.argument_constant(i).map(|c| c.0));
            }
            if let (Flow::Call(_) | Flow::CallIndirect, Some(value)) = (step.flow, result) {
                cursor.set_result(value);
            }
        }
    }

    /// The arguments that decide whether `RaiseException` and `TerminateProcess` return
    /// (DISCOVERY.md, "noreturn"): constants set by plain moves, kept across instructions
    /// without implicit operands, forgotten at anything else.
    #[test]
    fn argument_constants() {
        // mov edx, 1; mov [rsp+0x28], rdi; lea r9, [rsp+0x28]; mov ecx, 0xe06d7363;
        // lea r8d, [rdx+3]; call [rip+0]: `_CxxThrowException`'s call of RaiseException.
        let throw = [
            0xba, 1, 0, 0, 0, 0x48, 0x89, 0x7c, 0x24, 0x28, 0x4c, 0x8d, 0x4c, 0x24, 0x28, 0xb9, 0x63, 0x73,
            0x6d, 0xe0, 0x44, 0x8d, 0x42, 0x03, 0xff, 0x15, 0, 0, 0, 0,
        ];
        assert_eq!(arguments(&throw, None), [Some(0xe06d_7363), Some(1)]);
        // call [rip+0] (GetCurrentProcess); mov rcx, rax; mov edx, 0xc0000417; add rsp, 0x28;
        // jmp [rip+0]: `_invoke_watson`'s jump to TerminateProcess.
        let watson = [
            0xff, 0x15, 0, 0, 0, 0, 0x48, 0x8b, 0xc8, 0xba, 0x17, 0x04, 0x00, 0xc0, 0x48, 0x83, 0xc4, 0x28,
            0x48, 0xff, 0x25, 0, 0, 0, 0,
        ];
        assert_eq!(arguments(&watson, Some(u64::MAX)), [Some(u64::MAX), Some(0xc000_0417)]);
        // The same without knowing what the call returned.
        assert_eq!(arguments(&watson, None), [None, Some(0xc000_0417)]);
        // or rcx, -1; xor edx, edx; call rax.
        assert_eq!(
            arguments(&[0x48, 0x83, 0xc9, 0xff, 0x33, 0xd2, 0xff, 0xd0], None),
            [Some(u64::MAX), Some(0)]
        );
        // mov edx, 1; add edx, eax; call rax: a computation is no constant.
        assert_eq!(arguments(&[0xba, 1, 0, 0, 0, 0x03, 0xd0, 0xff, 0xd0], None), [None, None]);
        // mov edx, 1; cdq; call rax: an instruction with implicit operands forgets everything.
        assert_eq!(arguments(&[0xba, 1, 0, 0, 0, 0x99, 0xff, 0xd0], None), [None, None]);
        // mov edx, 1; call rax; call rax: a call leaves nothing.
        assert_eq!(arguments(&[0xba, 1, 0, 0, 0, 0xff, 0xd0, 0xff, 0xd0], None), [None, None]);
        // mov dl, 1; call rax: a partial write is not followed.
        assert_eq!(arguments(&[0xb2, 1, 0xff, 0xd0], None), [None, None]);
    }

    #[test]
    fn classifies_control_flow() {
        // nop; call +0; jmp -2; jne +0; ret; int3; ud2; hlt; jmp rax; call [rip+0]; syscall;
        // int 0x29; int 0x80; retf
        let bytes: &[u8] = &[
            0x90, 0xE8, 0, 0, 0, 0, 0xEB, 0xFE, 0x75, 0x00, 0xC3, 0xCC, 0x0F, 0x0B, 0xF4, 0xFF, 0xE0, 0xFF,
            0x15, 0, 0, 0, 0, 0x0F, 0x05, 0xCD, 0x29, 0xCD, 0x80, 0xCB,
        ];
        let got = flows(bytes);
        let want = [
            (1, Flow::Next),
            (5, Flow::Call(0x1006)),
            (2, Flow::Jump(0x1006)),
            (2, Flow::CondJump(0x100a)),
            (1, Flow::Return),
            (1, Flow::Trap(Trap::Break)),
            (2, Flow::Trap(Trap::Undefined)),
            (1, Flow::Trap(Trap::Break)),
            (2, Flow::JumpIndirect),
            (6, Flow::CallIndirect),
            (2, Flow::Next),
            (2, Flow::Trap(Trap::Undefined)),
            (2, Flow::Next),
            (1, Flow::Stop),
        ];
        assert_eq!(got, want);
        // An undecodable byte in 64-bit mode.
        assert_eq!(flows(&[0x06]), [(0, Flow::Invalid)]);
        // A truncated instruction.
        assert_eq!(flows(&[0xE8, 0x00]), [(0, Flow::Invalid)]);
    }

    #[test]
    fn operands_of_interest() {
        // call [rip+0x10] at 0x1000 -> slot 0x1016
        let mut c = X86::cursor(&[0xFF, 0x15, 0x10, 0, 0, 0], 0x1000);
        c.step();
        assert_eq!(c.constant_slot(), Some(0x1016));
        // jmp [rax*8+0x4000] is not a constant slot.
        let mut c = X86::cursor(&[0xFF, 0x24, 0xC5, 0x00, 0x40, 0x00, 0x00], 0x1000);
        c.step();
        assert_eq!(c.constant_slot(), None);
        // lea rax, [rip+0x20] at 0x1000 -> 0x1027
        let mut c = X86::cursor(&[0x48, 0x8D, 0x05, 0x20, 0, 0, 0], 0x1000);
        c.step();
        assert_eq!(c.address_operand(false), Some(0x1027));
        // mov edi, 0x401000
        let mut c = X86::cursor(&[0xBF, 0x00, 0x10, 0x40, 0x00], 0x1000);
        c.step();
        assert_eq!(c.address_operand(false), None);
        assert_eq!(c.address_operand(true), Some(0x401000));
        assert!(!c.suspicious(false));
        // out dx, al; add [rax], al
        let mut c = X86::cursor(&[0xEE, 0x00, 0x00], 0x1000);
        c.step();
        assert!(c.suspicious(false) && c.suspicious(true));
        c.step();
        assert!(c.suspicious(false) && c.suspicious(true));
        // add [rdx], al: real code (libpng's `png_do_read_intrapixel`)
        let mut c = X86::cursor(&[0x00, 0x02], 0x1000);
        c.step();
        assert!(c.suspicious(false) && !c.suspicious(true));
        // seek
        let mut c = X86::cursor(&[0x90, 0xC3], 0x1000);
        c.seek(1);
        assert_eq!(c.step().flow, Flow::Return);
    }

    #[test]
    fn padding() {
        assert_eq!(X86::padding_len(&[0xCC, 0xCC, 0xCC, 0x55]), 3);
        assert_eq!(X86::padding_len(&[0x00, 0x00, 0x55]), 2);
        assert_eq!(X86::padding_len(&[0x90, 0x90]), 1);
        assert_eq!(X86::padding_len(&[0x66, 0x90, 0x55]), 2);
        assert_eq!(X86::padding_len(&[0x0F, 0x1F, 0x44, 0x00, 0x00, 0x55]), 5);
        assert_eq!(X86::padding_len(&[0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0, 0, 0, 0, 0x55]), 10);
        assert_eq!(X86::padding_len(&[0x0F, 0x0B]), 2);
        assert_eq!(X86::padding_len(&[0x48, 0x8D, 0x76, 0x00]), 4); // lea rsi,[rsi+0]
        assert_eq!(X86::padding_len(&[0x48, 0x8D, 0x77, 0x00]), 0); // lea rsi,[rdi+0]
        assert_eq!(X86::padding_len(&[0x55]), 0);
        assert_eq!(X86::padding_len(&[]), 0);
    }

    #[test]
    fn slot_jump_scan() {
        let mut bytes = vec![0x90, 0xFF, 0x25, 0x10, 0x00, 0x00, 0x00, 0xFF, 0x25];
        bytes.extend_from_slice(&(-0x100i32).to_le_bytes());
        let mut found = Vec::new();
        X86::scan_slot_jumps(&bytes, 0x2000, 0, bytes.len(), &mut |at, slot| found.push((at, slot)));
        assert_eq!(found, [(1, 0x2017), (7, 0x200d - 0x100)]);
        found.clear();
        X86::scan_slot_jumps(&bytes, 0x2000, 2, 8, &mut |at, slot| found.push((at, slot)));
        assert_eq!(found, [(7, 0x200d - 0x100)]);
        // endbr64; jmp [rip+0]
        let thunk = [0xF3, 0x0F, 0x1E, 0xFA, 0xFF, 0x25, 0, 0, 0, 0];
        found.clear();
        X86::scan_slot_jumps(&thunk, 0x3000, 0, thunk.len(), &mut |at, slot| found.push((at, slot)));
        assert_eq!(found, [(4, 0x300a), (0, 0x300a)]);
    }

    #[test]
    fn stack_ops() {
        use StackOp::*;
        let op = |bytes: &[u8]| {
            let mut cursor = X86::cursor(bytes, 0x1000);
            assert_eq!(cursor.step().len as usize, bytes.len(), "{bytes:02x?}");
            cursor.stack_op()
        };
        assert_eq!(op(&[0x53]), Some(Grow(8))); // push rbx
        assert_eq!(op(&[0x66, 0x53]), Some(Grow(2))); // push bx
        assert_eq!(op(&[0x6A, 0x01]), Some(Grow(8))); // push 1
        assert_eq!(op(&[0xFF, 0x37]), Some(Grow(8))); // push [rdi]
        assert_eq!(op(&[0x9C]), Some(Grow(8))); // pushfq
        assert_eq!(op(&[0x5B]), Some(Grow(-8))); // pop rbx
        assert_eq!(op(&[0x5D]), Some(PopFrame(-8))); // pop rbp
        assert_eq!(op(&[0x5C]), Some(Lost)); // pop rsp
        assert_eq!(op(&[0x48, 0x83, 0xEC, 0x28]), Some(Grow(0x28))); // sub rsp, 0x28
        assert_eq!(op(&[0x48, 0x81, 0xC4, 0x08, 0x02, 0, 0]), Some(Grow(-0x208))); // add rsp, 0x208
        assert_eq!(op(&[0x48, 0x83, 0xC4, 0xF0]), Some(Grow(0x10))); // add rsp, -0x10
        assert_eq!(op(&[0x48, 0x8D, 0x64, 0x24, 0x08]), Some(Grow(-8))); // lea rsp, [rsp+8]
        assert_eq!(op(&[0x48, 0x8D, 0x65, 0xE8]), Some(FromFrame(-0x18))); // lea rsp, [rbp-0x18]
        assert_eq!(op(&[0x48, 0x89, 0xEC]), Some(FromFrame(0))); // mov rsp, rbp
        assert_eq!(op(&[0x48, 0x89, 0xE5]), Some(SetFrame(0))); // mov rbp, rsp
        assert_eq!(op(&[0x48, 0x8D, 0xAC, 0x24, 0x80, 0, 0, 0]), Some(SetFrame(0x80))); // lea rbp, [rsp+0x80]
        assert_eq!(op(&[0xC9]), Some(Leave));
        assert_eq!(op(&[0xC8, 0x20, 0x00, 0x00]), Some(Enter(0x20))); // enter 0x20, 0
        assert_eq!(op(&[0xC8, 0x20, 0x00, 0x01]), Some(Lost)); // enter 0x20, 1
        assert_eq!(op(&[0x48, 0x83, 0xE4, 0xF0]), Some(Lost)); // and rsp, -16
        assert_eq!(op(&[0x48, 0x29, 0xC4]), Some(Lost)); // sub rsp, rax
        assert_eq!(op(&[0x89, 0xC4]), Some(Lost)); // mov esp, eax
        assert_eq!(op(&[0x48, 0x94]), Some(Lost)); // xchg rsp, rax
        assert_eq!(op(&[0x48, 0x87, 0xE0]), Some(Lost)); // xchg rax, rsp
        assert_eq!(op(&[0x48, 0x8B, 0x6C, 0x24, 0x08]), Some(ClobberFrame)); // mov rbp, [rsp+8]
        assert_eq!(op(&[0x89, 0xC5]), Some(ClobberFrame)); // mov ebp, eax
        assert_eq!(op(&[0x48, 0x8D, 0x6C, 0x8C, 0x08]), Some(ClobberFrame)); // lea rbp, [rsp+rcx*4+8]
        // Neither: a call (P4), a store through rsp, a compare, a multi-byte nop on rbp.
        assert_eq!(op(&[0xE8, 0, 0, 0, 0]), None);
        assert_eq!(op(&[0x48, 0x89, 0x5C, 0x24, 0x08]), None); // mov [rsp+8], rbx
        assert_eq!(op(&[0x48, 0x39, 0xE0]), None); // cmp rax, rsp
        assert_eq!(op(&[0x48, 0x3B, 0x24, 0x24]), None); // cmp rsp, [rsp]
        assert_eq!(op(&[0x0F, 0x1F, 0xC5]), None); // nop ebp
        assert_eq!(op(&[0x48, 0x89, 0xD8]), None); // mov rax, rbx
        assert_eq!(op(&[0x4C, 0x89, 0xDC]), Some(FromScratch)); // mov rsp, r11
    }

    /// MSVC's epilogue through `r11`: the scratch register is set from the stack pointer and
    /// restores it; any write of `r11` in between (a call) is a clobber, but only after a set.
    #[test]
    fn scratch_register_epilogue() {
        use StackOp::*;
        let ops = |code: &[&[u8]]| {
            let bytes: Vec<u8> = code.concat();
            let mut cursor = X86::cursor(&bytes, 0x1000);
            cursor.seek(0);
            let mut out = Vec::new();
            for instr in code {
                assert_eq!(cursor.step().len as usize, instr.len());
                out.push(cursor.stack_op());
            }
            out
        };
        const LEA: &[u8] = &[0x4C, 0x8D, 0x5C, 0x24, 0x50]; // lea r11, [rsp+0x50]
        const LOAD: &[u8] = &[0x49, 0x8B, 0x5B, 0x10]; // mov rbx, [r11+0x10]
        const MOV_RSP: &[u8] = &[0x4C, 0x89, 0xDC]; // mov rsp, r11
        const CALL: &[u8] = &[0xE8, 0, 0, 0, 0];
        const MOV_R11: &[u8] = &[0x49, 0x89, 0xC3]; // mov r11, rax
        assert_eq!(ops(&[LEA, LOAD, MOV_RSP]), [Some(SetScratch(0x50)), None, Some(FromScratch)]);
        assert_eq!(
            ops(&[LEA, CALL, MOV_RSP]),
            [Some(SetScratch(0x50)), Some(ClobberScratch), Some(FromScratch)]
        );
        assert_eq!(ops(&[LEA, MOV_R11, CALL]), [Some(SetScratch(0x50)), Some(ClobberScratch), None]);
        assert_eq!(ops(&[MOV_R11, CALL]), [None, None]);
    }

    #[test]
    fn win64_unwind_codes() {
        let slots = |codes: &[u16]| codes.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>();
        let code = |op: u16, info: u16| op << 8 | info << 12;
        // push rbx; sub rsp, 0x20
        assert_eq!(win64_frame_size(&slots(&[0x05 | code(2, 3), 0x01 | code(0, 3)])), Some(0x28));
        // gcc's cold part: save rbx at [rsp+0x20], 0x28 allocated
        assert_eq!(win64_frame_size(&slots(&[code(4, 3), 4, code(2, 4)])), Some(0x28));
        // large allocations: 0x1000 (scaled by 8), 0x12345 (unscaled)
        assert_eq!(win64_frame_size(&slots(&[code(1, 0), 0x200])), Some(0x1000));
        assert_eq!(win64_frame_size(&slots(&[code(1, 1), 0x2345, 0x1])), Some(0x12345));
        // xmm saves take 2 and 3 slots and no stack
        assert_eq!(win64_frame_size(&slots(&[code(8, 6), 1, code(9, 7), 0, 0, code(2, 0)])), Some(8));
        assert_eq!(win64_frame_size(&[]), Some(0));
        // A frame register, a machine frame, a truncated array: not known.
        assert_eq!(win64_frame_size(&slots(&[code(3, 0), code(2, 3)])), None);
        assert_eq!(win64_frame_size(&slots(&[code(10, 0)])), None);
        assert_eq!(win64_frame_size(&slots(&[code(1, 0)])), None);
        assert_eq!(win64_frame_size(&slots(&[code(1, 1), 0xFFFF, 0xFFFF])), None);
    }

    #[test]
    fn block_effects() {
        let effect = |bytes: &[u8], reg, win64| X86::block_effect(bytes, 0x1000, reg, win64);
        // lea r13, [rip+0x100]
        let lea = [0x4C, 0x8D, 0x2D, 0x00, 0x01, 0x00, 0x00];
        assert_eq!(effect(&lea, 13, false), RegEffect::Set(RegFact::Const(0x1107)));
        assert_eq!(effect(&lea, 12, false), RegEffect::Keep);
        // mov eax, ebx: zero-extends rax
        assert_eq!(effect(&[0x89, 0xD8], 0, false), RegEffect::Set(RegFact::Zext(32)));
        // mov al, bl: partial
        assert_eq!(effect(&[0x88, 0xD8], 0, false), RegEffect::Set(RegFact::Unknown));
        // mov ecx, 7 ; xor edx, edx
        assert_eq!(effect(&[0xB9, 7, 0, 0, 0], 1, false), RegEffect::Set(RegFact::Const(7)));
        assert_eq!(effect(&[0x31, 0xD2], 2, false), RegEffect::Set(RegFact::Const(0)));
        // call rax: clobbers rdi on SysV, keeps it on Win64, keeps r13 on both
        assert_eq!(effect(&[0xFF, 0xD0], 7, false), RegEffect::Set(RegFact::Unknown));
        assert_eq!(effect(&[0xFF, 0xD0], 7, true), RegEffect::Keep);
        assert_eq!(effect(&[0xFF, 0xD0], 13, false), RegEffect::Keep);
        // pop r13 writes it; mul rcx writes rax and rdx implicitly
        assert_eq!(effect(&[0x41, 0x5D], 13, false), RegEffect::Set(RegFact::Unknown));
        assert_eq!(effect(&[0x48, 0xF7, 0xE1], 2, false), RegEffect::Set(RegFact::Unknown));
        // cmovne eax, ebx clears the upper half whether it moves or not; cmovne rax, rbx may
        // leave any value
        assert_eq!(effect(&[0x0F, 0x45, 0xC3], 0, false), RegEffect::Set(RegFact::Zext(32)));
        assert_eq!(effect(&[0x48, 0x0F, 0x45, 0xC3], 0, false), RegEffect::Set(RegFact::Unknown));
        // movzx r12d, byte ptr [rdi]; dec edi; bsf eax, ecx
        assert_eq!(effect(&[0x44, 0x0F, 0xB6, 0x27], 12, false), RegEffect::Set(RegFact::Zext(8)));
        assert_eq!(effect(&[0xFF, 0xCF], 7, false), RegEffect::Set(RegFact::Zext(32)));
        assert_eq!(effect(&[0x0F, 0xBC, 0xC1], 0, false), RegEffect::Set(RegFact::Unknown));
        // a later instruction overrides an earlier one: mov ecx,7 ; add rcx, 1
        assert_eq!(
            effect(&[0xB9, 7, 0, 0, 0, 0x48, 0x83, 0xC1, 0x01], 1, false),
            RegEffect::Set(RegFact::Unknown)
        );
    }
}
