//! The emitter's name resolver (`fd_emit::Names`) on top of the pipeline's [`Names`], the
//! reserved words of the C text, and the C names of vtables.
//!
//! Every name returned is a C identifier that cannot be mistaken for a name the emitter
//! generates: the session's name table gives each name its identifier (`names.rs`,
//! `docs/internals/NAMES.md`), and an identifier that [`is_reserved`] gets a trailing `_`. Functions
//! without a name and imports by ordinal only get `None` (the emitter prints its own
//! `sub_<hex>` / `&g_<hex>`).
//!
//! Reserved: C keywords and the type names of the dialect; the names of the emitter's locals,
//! inputs and frame objects (`v<n>`, `a<n>`, registers, `local_*`, `stack_arg_*`, `shadow_*`,
//! `ret_addr`), its address forms (`sub_<hex>`, `g_<hex>`); the markers and helpers of
//! `fd_prelude.h`; the `vtable_` names.

use std::cell::RefCell;
use std::collections::HashSet;

use fd_core::Va;
use fd_data::View;
use fd_data::index::Statics;
use fd_data::vtables::class_name;
use fd_discover::Program;
use fd_image::{Bytes, Image, SectionKind};
use fd_ir::{Function, Op};
use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};

use crate::data::DataCtx;
use crate::names::{FuncName, Names};

/// `name` unless it is reserved: then with `_` after it (`v1_`, `rdi_`), and, for a reserved
/// prefix that a suffix does not change (`local_x`, `fd_init`), `x_` before it.
pub(crate) fn unreserved(mut name: String) -> String {
    if is_reserved(&name) {
        name.push('_');
    }
    if is_reserved(&name) {
        name.insert_str(0, "x_");
    }
    name
}

/// A C identifier that is not reserved.
pub(crate) fn usable(name: &str) -> bool {
    is_identifier(name) && !is_reserved(name)
}

fn is_identifier(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes.next().is_some_and(|first| first == b'_' || first.is_ascii_alphabetic())
        && bytes.all(|byte| byte == b'_' || byte.is_ascii_alphanumeric())
}

/// Whether `name` (an identifier) could be read as something the emitter or the prelude
/// defines: a keyword or type, a local, input or frame object name, an address form, a marker,
/// a helper.
pub(crate) fn is_reserved(name: &str) -> bool {
    const WORDS: &[&str] = &[
        // C17 keywords and what <stdbool.h>, <stdint.h> and the prelude add.
        "auto",
        "break",
        "case",
        "char",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "enum",
        "extern",
        "float",
        "for",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "register",
        "restrict",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "struct",
        "switch",
        "typedef",
        "union",
        "unsigned",
        "void",
        "volatile",
        "while",
        "bool",
        "true",
        "false",
        "NULL",
        "int8_t",
        "int16_t",
        "int32_t",
        "int64_t",
        "int128_t",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "uint128_t",
        "v128_t",
        "v256_t",
        "v512_t",
        "fn_t",
        "INT8_MIN",
        "INT16_MIN",
        "INT32_MIN",
        "INT64_MIN",
        "INT8_MAX",
        "INT16_MAX",
        "INT32_MAX",
        "INT64_MAX",
        "UINT8_MAX",
        "UINT16_MAX",
        "UINT32_MAX",
        "UINT64_MAX",
        // Frame objects, markers and helpers of the emitter and the prelude.
        "ret_addr",
        "sext",
        "u128",
        "insert128",
        "store_w",
        "as_f32",
        "as_f64",
        "as_u32",
        "as_u64",
        "__unknown",
        "__indirect_jump",
        "__trap",
        "__unreachable",
        "__regs",
        "__regs_t",
        "__tailcall",
        "VCALL",
        "VTCALL",
        // The emitter's name of a method's first parameter.
        "this",
    ];
    /// Helper families of the prelude: `<stem><width>` and `<stem>_w`.
    const FAMILIES: &[&str] = &[
        "shl",
        "lshr",
        "ashr",
        "rol",
        "ror",
        "umin",
        "umax",
        "smin",
        "smax",
        "addsat_u",
        "subsat_u",
        "addsat_s",
        "subsat_s",
        "truncsat_u",
        "truncsat_s",
        "truncsat_su",
        "clz",
        "ctz",
        "popcnt",
        "bswap",
        "parity",
        "mulhi_u",
        "mulhi_s",
        "add_carry_u",
        "adc_carry_u",
        "sub_borrow_u",
        "sbb_borrow_u",
        "add_overflow_s",
        "adc_overflow_s",
        "sub_overflow_s",
        "sbb_overflow_s",
    ];
    const PREFIXES: &[&str] = &[
        "local_",
        "stack_arg_",
        "shadow_",
        "__undef",
        "__clobbered_",
        "__fd_",
        "vtable_",
        "fd_",
        "FD_",
        "v_",
        "f32_",
        "f64_",
    ];
    let numbered = |prefix: &str, digits: fn(u8) -> bool| {
        name.strip_prefix(prefix).is_some_and(|rest| !rest.is_empty() && rest.bytes().all(digits))
    };
    let decimal = |b: u8| b.is_ascii_digit();
    let hex = |b: u8| b.is_ascii_hexdigit();
    // The words and register names, sorted once: this runs for every name of the image.
    static EXACT: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    let exact = EXACT.get_or_init(|| {
        let mut all: Vec<&'static str> = WORDS.to_vec();
        all.extend(fd_x86::ISA.regs.iter().map(|reg| reg.name));
        all.extend(fd_arm64::ISA.regs.iter().map(|reg| reg.name));
        all.sort_unstable();
        all
    });
    let family_like = name.ends_with(|c: char| c.is_ascii_digit()) || name.ends_with("_w");
    exact.binary_search(&name).is_ok()
        || PREFIXES.iter().any(|prefix| name.starts_with(prefix))
        || numbered("v", decimal)
        || numbered("a", decimal)
        || numbered("sub_", hex)
        || numbered("g_", hex)
        || (family_like
            && FAMILIES.iter().any(|stem| numbered(stem, decimal) || name.strip_prefix(stem) == Some("_w")))
}

thread_local! {
    /// One formatter per thread, made on first use (`IntelFormatter` is not `Send`, so a
    /// worker cannot own one; pool threads live for the whole run).
    static FORMATTER: RefCell<Option<IntelFormatter>> = const { RefCell::new(None) };
}

/// The mnemonics of the unknown effects of one function, formatted by iced (prefixes included:
/// `rep stosb`). Owned by a worker and refilled per function.
#[derive(Debug, Default)]
pub(crate) struct Mnemonics {
    text: String,
    /// Sorted by address: (address, start, end) in `text`.
    sites: Vec<(Va, u32, u32)>,
}

impl Mnemonics {
    pub(crate) fn fill(&mut self, func: &Function, image: &Image) {
        self.text.clear();
        self.sites.clear();
        let mut instruction = iced_x86::Instruction::default();
        for block in func.blocks() {
            for inst in func.block_insts(block) {
                if func.op(inst) != Op::Unknown {
                    continue;
                }
                let va = func.inst_va(inst);
                if image.arch() == fd_image::Arch::Aarch64 {
                    let bytes = match image.bytes_at(va.0, 4) {
                        Bytes::Mapped(bytes) => bytes,
                        _ => continue,
                    };
                    let raw = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    let start = self.text.len() as u32;
                    self.text.push_str(fd_arm64::mnemonic_name(raw));
                    self.sites.push((va, start, self.text.len() as u32));
                    continue;
                }
                let bytes = match image.bytes_at(va.0, 15) {
                    Bytes::Mapped(bytes) => bytes,
                    _ => match image.bytes_from(va.0) {
                        Some(bytes) => &bytes[..bytes.len().min(15)],
                        None => continue,
                    },
                };
                let mut decoder = Decoder::with_ip(image.arch().bitness(), bytes, va.0, DecoderOptions::NONE);
                if !decoder.can_decode() {
                    continue;
                }
                decoder.decode_out(&mut instruction);
                if instruction.is_invalid() {
                    continue;
                }
                let start = self.text.len() as u32;
                FORMATTER.with(|formatter| {
                    let mut formatter = formatter.borrow_mut();
                    formatter
                        .get_or_insert_with(IntelFormatter::new)
                        .format_mnemonic(&instruction, &mut self.text);
                });
                self.sites.push((va, start, self.text.len() as u32));
            }
        }
        self.sites.sort_unstable_by_key(|&(va, ..)| va);
    }

    fn get(&self, va: Va) -> Option<&str> {
        let index = self.sites.binary_search_by_key(&va, |&(site, ..)| site).ok()?;
        let &(_, start, end) = self.sites.get(index)?;
        self.text.get(start as usize..end as usize)
    }
}

/// The demangled class names of the vtables (from RTTI or a `_ZTV` symbol) and their C names,
/// by address point.
#[derive(Debug, Default)]
pub(crate) struct Classes {
    /// (address point, class, `vtable_<class identifier>`), sorted.
    tables: Vec<(u64, Box<str>, Box<str>)>,
}

impl Classes {
    /// Every table with evidence and a class name: `vtable_` and the class's identifier
    /// (`vtable_Separator`, `vtable_Godot__Node`); a secondary table adds its offset
    /// (`vtable_Rect_16`); a name an earlier table (by address) has gets the address.
    pub(crate) fn build(view: &View<'_>, statics: &Statics) -> Classes {
        let mut demangler = fd_names::Demangler::new();
        let mut taken = HashSet::new();
        let mut tables = Vec::new();
        for table in statics.vtables.tables.iter().filter(|t| !t.evidence.is_empty()) {
            let Some(bytes) = class_name(view, table.class) else { continue };
            // A `_ZTV` symbol's name is `_ZTV` and the class's mangled type.
            let Some(class) = demangler.rtti_class(bytes) else { continue };
            let full: Box<str> = class.full.into();
            let mut ident = format!("vtable_{}", class.ident);
            if table.offset_to_top != 0 {
                ident.push_str(&format!("_{}", table.offset_to_top.unsigned_abs()));
            }
            if !taken.insert(ident.clone()) {
                ident.push_str(&format!("_{:x}", table.va));
                taken.insert(ident.clone());
            }
            tables.push((table.va, full, ident.into_boxed_str()));
        }
        tables.sort_unstable_by_key(|t| t.0);
        Classes { tables }
    }

    fn get(&self, va: u64) -> Option<&(u64, Box<str>, Box<str>)> {
        let i = self.tables.binary_search_by_key(&va, |t| t.0).ok()?;
        self.tables.get(i)
    }

    /// The demangled class of the table whose address point is `va`.
    pub(crate) fn class(&self, va: u64) -> Option<&str> {
        self.get(va).map(|t| &*t.1)
    }

    /// The C name of the table whose address point is `va`.
    pub(crate) fn ident(&self, va: u64) -> Option<&str> {
        self.get(va).map(|t| &*t.2)
    }
}

/// `fd_emit::Names` for one function.
pub(crate) struct EmitNames<'a> {
    pub names: Names<'a>,
    pub image: &'a Image,
    pub program: &'a Program,
    pub classes: &'a Classes,
    pub mnemonics: &'a Mnemonics,
    pub data: DataCtx<'a>,
    /// The addresses the function uses (`fd_data::scan_function`), by address.
    pub uses: &'a [fd_data::Use],
    /// The class layouts' vtable types (CLASSES.md part 2).
    pub class_types: &'a crate::classtypes::ClassTypes,
    /// Project register/constant `#define` map (`defs.jsonl`) for inline constant comments.
    pub defs: Option<&'a fd_project::DefTable>,
}

impl fd_emit::Names for EmitNames<'_> {
    fn function_name(&self, va: Va) -> Option<&str> {
        let id = self.program.function_at(va)?;
        if let FuncName::Sub(_) = self.names.function(id) {
            return None;
        }
        self.names.function_name(id).forms.map(|f| f.ident)
    }

    fn import_name(&self, va: Va) -> Option<&str> {
        let import = self
            .names
            .import_slot(va)
            .or_else(|| self.image.import_by_stub(va.0).map(crate::names::ImportName::of))?;
        self.names.import_ident(import)
    }

    fn import_at(&self, site: Va) -> Option<&str> {
        self.names.import_ident(self.names.import_at(site)?)
    }

    /// The data symbol at `va`, else the name of the vtable whose address point it is.
    fn data_name(&self, va: Va) -> Option<&str> {
        match self.names.data_ident(va) {
            Some(name) => Some(name),
            None => self.classes.ident(va.0),
        }
    }

    fn string_literal(&self, va: Va) -> Option<&[u8]> {
        // The data index's runs, in read-only data sections only: bytes of code that happen to
        // look like text are not a string.
        if self.program.function_at(va).is_some() {
            return None;
        }
        let view = self.data.view;
        let text = match self.data.statics.string_literal(view, va.0) {
            Some(text) => text,
            // A shorter string that this function uses as an address (`fd_data::scan`'s evidence).
            None => {
                if self.uses.binary_search_by_key(&va.0, |u| u.va).is_err() {
                    return None;
                }
                match fd_data::index::string_at(view, va.0) {
                    Some((len, fd_data::Encoding::Utf8)) if fd_data::index::read_only_data(view, va.0) => {
                        view.bytes_from(va.0).get(..len as usize)?
                    }
                    _ => return None,
                }
            }
        };
        // Split packed non-NUL-terminated string blobs (e.g. Rust `&str` literals) when this
        // function also references an interior address within the same run.
        let end = va.0 + text.len() as u64;
        let next_idx = self.uses.partition_point(|u| u.va <= va.0);
        let interior: Vec<u64> =
            self.uses[next_idx..].iter().take_while(|u| u.va < end).map(|u| u.va).collect();
        let text = if let Some(&next_va) = interior.first() {
            let span = (next_va - va.0) as usize;
            let prev_is_space = span > 0 && text[span - 1].is_ascii_whitespace();
            if span >= fd_data::strings::MIN_REFERENCED as usize && (interior.len() >= 2 || !prev_is_space) {
                &text[..span]
            } else {
                text
            }
        } else {
            text
        };
        (!fd_data::index::used_as_table(self.uses, va.0, text.len(), fd_data::Encoding::Utf8)).then_some(text)
    }

    /// The target of a thunk that is a plain `jmp` (DISCOVERY.md, *Roles*).
    fn forwards_to(&self, va: Va) -> Option<Va> {
        match self.program.function_at(va).map(|f| self.program.function(f).thunk()) {
            Some(Some(fd_discover::Thunk::Jump { target })) => Some(target),
            _ => None,
        }
    }

    /// A UTF-16LE string of the data index that this function uses as an address, in read-only
    /// data (the emitter prints `u"..."`).
    fn wide_literal(&self, va: Va) -> Option<&[u8]> {
        if self.program.function_at(va).is_some() || self.uses.binary_search_by_key(&va.0, |u| u.va).is_err()
        {
            return None;
        }
        let view = self.data.view;
        match fd_data::index::string_at(view, va.0) {
            Some((len, fd_data::Encoding::Utf16))
                if fd_data::index::read_only_data(view, va.0)
                    && !fd_data::index::used_as_table(
                        self.uses,
                        va.0,
                        len as usize,
                        fd_data::Encoding::Utf16,
                    ) =>
            {
                view.bytes_from(va.0).get(..len as usize)
            }
            _ => None,
        }
    }

    /// `Code` for a function entry; `Data` for an address in a data section that this function
    /// uses as an address (`fd_data::scan`: an access, or a value its instruction materialises as
    /// an address), except inside a named object (the emitter has no `name + offset` form).
    fn address_kind(&self, va: Va) -> fd_emit::AddressKind {
        if self.program.function_at(va).is_some() {
            return fd_emit::AddressKind::Code;
        }
        if self.uses.binary_search_by_key(&va.0, |u| u.va).is_err() {
            return fd_emit::AddressKind::Unknown;
        }
        let view = self.data.view;
        let data = view.section_at(va.0).is_some_and(|s| {
            matches!(s.kind, SectionKind::ReadOnlyData | SectionKind::Data | SectionKind::Bss)
        });
        let inside_named = view.symbol_containing(va.0).is_some_and(|s| s.va != va.0);
        if data && !inside_named { fd_emit::AddressKind::Data } else { fd_emit::AddressKind::Unknown }
    }

    /// A constant address the code loads from or stores to: the same answer as
    /// [`address_kind`](Self::address_kind), whose evidence (the function's uses) includes every
    /// such access, so that the emitter's `&g_<hex>` names exactly the globals of the index (and
    /// of `globals.h`).
    fn accessed_address(&self, va: Va) -> fd_emit::AddressKind {
        self.address_kind(va)
    }

    /// A global this function indexes (`fd_data::RefKinds::INDEXED`) is declared as a byte
    /// array in `globals.h`, whatever other functions do with it.
    fn byte_array(&self, va: Va) -> bool {
        self.data_name(va).is_none()
            && self.address_kind(va) == fd_emit::AddressKind::Data
            && self
                .uses
                .binary_search_by_key(&va.0, |u| u.va)
                .is_ok_and(|i| self.uses[i].kinds.contains(fd_data::RefKinds::INDEXED))
    }

    fn mnemonic(&self, va: Va) -> Option<&str> {
        self.mnemonics.get(va)
    }

    fn vtable_slot(&self, table: u32, slot: u32) -> Option<&str> {
        self.class_types.slot_name(fd_classes::ClassId(table), slot)
    }

    fn class_type(&self, class: u32) -> Option<&str> {
        let name = self.class_types.tag(fd_classes::ClassId(class));
        (!name.is_empty()).then_some(name)
    }

    fn vtable_type(&self, table: u32) -> Option<&str> {
        let name = self.class_types.vtbl(fd_classes::ClassId(table));
        (!name.is_empty()).then_some(name)
    }

    fn constant_comment(&self, value: u64) -> Option<&str> {
        self.defs?.comment_for(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifiers_and_reserved_names() {
        for name in
            ["main", "_ZN4core3fmt5write17h", "__libc_start_main", "sqlite3_open", "value", "subtract"]
        {
            assert!(usable(name), "{name}");
        }
        for name in [
            "foo.cold",
            "memcpy@plt",
            "3d",
            "",
            "v1",
            "a12",
            "rdi",
            "xmm0",
            "local_18",
            "stack_arg_8",
            "ret_addr",
            "sub_401000",
            "g_14000a0c0",
            "int",
            "uint64_t",
            "shl32",
            "clz_w",
            "parity8",
            "sext",
            "__undef64",
            "__clobbered_rax",
            "__trap",
            "v_add32x4",
            "f64_to_i32_trunc",
        ] {
            assert!(!usable(name), "{name}");
        }
        assert_eq!(unreserved("v1".to_string()), "v1_");
        assert_eq!(unreserved("local_counter".to_string()), "x_local_counter_");
        assert_eq!(unreserved("main".to_string()), "main");
        // Not the emitter's forms: no digits, or not hex.
        for name in ["v", "a1b", "sub_main", "g_xyz", "shl", "shlx"] {
            assert!(usable(name), "{name}");
        }
    }
}
