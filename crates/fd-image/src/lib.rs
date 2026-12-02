//! Binary loaders: PE32+ x86-64, ELF64 x86-64 and Mach-O arm64 files become one [`Image`].
//!
//! An `Image` is a zero-copy view of the file plus compact tables built once at load: mappings,
//! sections, symbols, imports with their slots and stubs, exports, relocated pointer slots,
//! function hints from unwind tables, entry points, debug-file pointers and TLS. Malformed input
//! never panics: a file either loads, possibly with [`LoadWarning`]s for the optional tables that
//! had to be skipped, or is refused with a [`LoadError`].
//!
//! `docs/internals/IMAGE.md` is the normative description of the data model and of each format's rules.

// The only unsafe code is the memory map in `Image::open`.
#![deny(unsafe_code)]

mod build;
mod eh_frame;
mod elf;
mod elf_rel;
mod image;
mod macho;
mod macho_fixups;
mod map;
mod msvc_eh;
mod pe;
mod read;
mod toolchain;
mod types;

pub use image::Image;
pub use types::*;
