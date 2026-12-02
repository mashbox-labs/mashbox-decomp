//! Pure-Rust AArch64 (A64) decoder, assembly formatter, ABI descriptors, and lifter into `fd-ir`.

pub mod abi;
pub mod decode;
mod flags;
pub mod fmt;
mod lift;
pub mod regs;

pub use abi::{AAPCS64, DARWIN, call_sets};
pub use decode::{AddrMode, Cond, ExtendKind, Inst, MemSize, Mnemonic, Op, ShiftKind, Width, decode};
pub use fmt::{format_inst, mnemonic_name};
pub use lift::{
    CallResolver, CallSpec, CodeSlice, CodeSource, LiftOptions, LiftScratch, LiftStats, lift, lift_with,
};
pub use regs::ISA;
