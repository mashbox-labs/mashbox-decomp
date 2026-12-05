//! PE32 (x86) and PE32+ (x86-64) loader.
//!
//! Only the headers and the section table are required. Every data directory is optional and
//! parsed on its own: a broken one (packers routinely leave stale or deliberately wrong
//! directories) costs a warning and that table, nothing else. All directory contents are read
//! through the address map, the way the Windows loader finds them.

use std::cell::Cell;

use crate::build::{
    Builder, ExportRow, IMPORT_DELAY, ImportRow, NO_ADDR, NO_INDEX, Name, SectionRow, SymbolRow,
};
use crate::msvc_eh;
use crate::read::{self, le16, le32, le64};
use crate::types::*;

const IMAGE_FILE_MACHINE_I386: u16 = 0x014c;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const PE32_MAGIC: u16 = 0x10b;
const PE32_PLUS_MAGIC: u16 = 0x20b;
const IMAGE_SUBSYSTEM_NATIVE: u16 = 1;

const SECTION_SIZE: usize = 40;
const SCN_CNT_CODE: u32 = 0x20;
const SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const SCN_MEM_READ: u32 = 0x4000_0000;
const SCN_MEM_WRITE: u32 = 0x8000_0000;

const DIR_EXPORT: usize = 0;
const DIR_IMPORT: usize = 1;
const DIR_RESOURCE: usize = 2;
const DIR_EXCEPTION: usize = 3;
const DIR_BASERELOC: usize = 5;
const DIR_DEBUG: usize = 6;
const DIR_TLS: usize = 9;
const DIR_LOAD_CONFIG: usize = 10;
const DIR_IAT: usize = 12;
const DIR_DELAY_IMPORT: usize = 13;
const DIR_COUNT: usize = 16;

const REL_BASED_HIGHLOW: u16 = 3;
const REL_BASED_DIR64: u16 = 10;

const UNW_FLAG_EHANDLER: u8 = 1;
const UNW_FLAG_UHANDLER: u8 = 2;
const UNW_FLAG_CHAININFO: u8 = 4;
/// Longest chain of `UNW_FLAG_CHAININFO` entries followed to find the primary entry.
const MAX_UNWIND_CHAIN: u32 = 32;

const DEBUG_TYPE_CODEVIEW: u32 = 2;

const COFF_SYMBOL_SIZE: usize = 18;
const SYM_CLASS_EXTERNAL: u8 = 2;
const SYM_CLASS_STATIC: u8 = 3;
const SYM_CLASS_LABEL: u8 = 6;

#[derive(Clone, Copy, Default)]
struct Dir {
    rva: u32,
    size: u32,
}

struct Pe {
    base: u64,
    is_pe32: bool,
    dirs: [Dir; DIR_COUNT],
    /// Import thunks that may still be read. Thunk tables of a well-formed file are disjoint,
    /// so all of them together are smaller than the file; descriptors crafted to share one
    /// long table would otherwise cost descriptors x thunks.
    thunk_budget: Cell<u64>,
    /// `(VirtualAddress, executable)` per section, for COFF symbols.
    sections: Vec<(u32, bool)>,
}

impl Pe {
    fn va(&self, rva: u32) -> u64 {
        self.base.wrapping_add(rva as u64)
    }

    /// The directory, when present.
    fn dir(&self, index: usize) -> Option<Dir> {
        self.dirs.get(index).copied().filter(|d| d.rva != 0 && d.size != 0)
    }
}

/// A table error: the table is dropped (or cut short) with this warning.
type Parsed = Result<(), (&'static str, u64)>;

/// Parser of one optional table.
type TableLoader = fn(&mut Builder<'_>, &Pe) -> Parsed;

pub(crate) fn load(data: &[u8]) -> Result<Builder<'_>, LoadError> {
    let malformed = |what, at| LoadError::Malformed { what, at };
    let unsupported = |found: String| LoadError::Unsupported { found };
    let pe_off = read::u32(data, 0x3c).map(u64::from);
    let signature = pe_off.and_then(|off| read::slice(data, off, 4));
    let pe_off = match (pe_off, signature) {
        (Some(off), Some(b"PE\0\0")) => off,
        _ => {
            return Err(unsupported("MZ executable without a PE header (DOS or 16-bit Windows)".to_string()));
        }
    };
    let coff_off = pe_off + 4;
    let coff = read::slice(data, coff_off, 20).ok_or(malformed("COFF header truncated", coff_off))?;
    let (machine, section_count, opt_size) = (le16(coff, 0), le16(coff, 2), le16(coff, 16));
    let opt_off = coff_off + 20;
    let magic = read::u16(data, opt_off).ok_or(malformed("optional header missing", opt_off))?;
    let (is_pe32, arch, abi) = match (magic, machine) {
        (PE32_PLUS_MAGIC, IMAGE_FILE_MACHINE_AMD64) => (false, Arch::X86_64, Abi::Win64),
        (PE32_MAGIC, IMAGE_FILE_MACHINE_I386) => (true, Arch::X86, Abi::Win32),
        (PE32_PLUS_MAGIC, _) => {
            return Err(unsupported(format!("PE32+ image for {}", machine_name(machine))));
        }
        (PE32_MAGIC, _) => {
            return Err(unsupported(format!("PE32 (32-bit) image for {}", machine_name(machine))));
        }
        _ => return Err(malformed("unknown optional header magic", opt_off)),
    };
    // The fixed part of the optional header ends where the data directories begin:
    // 96 bytes for PE32, 112 bytes for PE32+.
    let fixed_opt_len: u64 = if is_pe32 { 96 } else { 112 };
    let opt =
        read::slice(data, opt_off, fixed_opt_len).ok_or(malformed("optional header truncated", opt_off))?;
    let entry_rva = le32(opt, 16);
    let base = if is_pe32 { le32(opt, 28) as u64 } else { le64(opt, 24) };
    let (section_align, headers_size, subsystem) = (le32(opt, 32), le32(opt, 60), le16(opt, 68));
    let dir_count = if is_pe32 { le32(opt, 92) } else { le32(opt, 108) };

    let mut b = Builder::new(data, Format::Pe, arch, abi);
    b.t.image_base = base;
    b.t.pe_subsystem = Some(subsystem);
    let thunk_budget = Cell::new(data.len() as u64 / 4 + 16);
    let mut pe =
        Pe { base, is_pe32, dirs: [Dir::default(); DIR_COUNT], thunk_budget, sections: Vec::new() };
    let (dir_entries, _) =
        read::records(data, opt_off + fixed_opt_len, (dir_count as u64).min(DIR_COUNT as u64), 8);
    for (dir, entry) in pe.dirs.iter_mut().zip(dir_entries) {
        *dir = Dir { rva: le32(entry, 0), size: le32(entry, 4) };
    }

    let section_table = opt_off + opt_size as u64;
    load_sections(&mut b, &mut pe, section_table, section_count, section_align, headers_size);

    if entry_rva != 0 {
        // The loader jumps there whatever the section flags say (packers rely on it), so a
        // mapped entry point is kept and only flagged.
        let entry = pe.va(entry_rva);
        match b.t.map.find(entry).map(|m| m.perm.executable()) {
            Some(executable) => {
                b.entry(entry, EntryKind::Main);
                if !executable {
                    b.warn(Table::Entries, "entry point is not in executable memory", entry);
                }
            }
            None => b.warn(Table::Entries, "entry point is not mapped", entry),
        }
    }

    let tables: [(Table, TableLoader); 9] = [
        (Table::Relocations, load_relocations),
        (Table::Imports, load_imports),
        (Table::Imports, load_delay_imports),
        (Table::Exports, load_exports),
        (Table::Unwind, load_pdata),
        (Table::FunctionStarts, load_config),
        (Table::Tls, load_tls),
        (Table::Debug, load_debug),
        (Table::DataInCode, directories_in_code),
    ];
    for (table, parse) in tables {
        if let Err((what, at)) = parse(&mut b, &pe) {
            b.warn(table, what, at);
        }
        if table == Table::Relocations {
            // Later tables read pointers (TLS callbacks) through the relocated view.
            b.sort_pointer_slots();
        }
    }
    let (symbols_off, symbol_count) = (le32(coff, 8), le32(coff, 12));
    if symbols_off != 0 && symbol_count != 0 {
        load_coff_symbols(&mut b, &pe, symbols_off as u64, symbol_count as u64);
    }
    if subsystem == IMAGE_SUBSYSTEM_NATIVE && entry_rva != 0 {
        let entry = pe.va(entry_rva);
        if b.t.map.find(entry).is_some() && !b.t.symbols.iter().any(|s| s.va == entry) {
            let name = b.arena_name("DriverEntry");
            b.t.symbols.push(SymbolRow {
                va: entry,
                size: 0,
                name,
                kind: SymbolKind::Function,
                binding: Binding::Global,
                source: SymbolSource::Synthetic,
            });
        }
    }
    Ok(b)
}

fn machine_name(machine: u16) -> String {
    let name = match machine {
        0x014c => "x86",
        0x0200 => "Itanium",
        0x01c0 | 0x01c4 => "ARM",
        0x8664 => "x86-64",
        0xaa64 => "ARM64",
        other => return format!("machine {other:#06x}"),
    };
    name.to_string()
}

// ---- sections and mappings ---------------------------------------------------------------------

fn load_sections(
    b: &mut Builder<'_>,
    pe: &mut Pe,
    table: u64,
    count: u16,
    section_align: u32,
    headers_size: u32,
) {
    let data = b.data;
    let (headers, clamped) = read::records(data, table, count as u64, SECTION_SIZE);
    if clamped {
        b.warn(Table::Sections, "section table truncated", table);
    }
    // The COFF string table (long section names, symbol names) follows the symbol table.
    let coff_strings = read::u32(data, 0x3c).and_then(|pe_off| {
        let symbols = read::u32(data, pe_off as u64 + 12)? as u64;
        let count = read::u32(data, pe_off as u64 + 16)? as u64;
        (symbols != 0).then(|| symbols + count * COFF_SYMBOL_SIZE as u64)
    });

    let mut raw = Vec::with_capacity(headers.len() + 1);
    let mut lowest_rva = u32::MAX;
    for (index, sh) in headers.enumerate() {
        let name_off = table + (index * SECTION_SIZE) as u64;
        let (virtual_size, rva, raw_size, raw_ptr, flags) =
            (le32(sh, 8), le32(sh, 12), le32(sh, 16), le32(sh, 20), le32(sh, 36));
        // The loader takes the memory size from VirtualSize and falls back to the raw size; only
        // min(raw, memory) bytes come from the file, the rest is zero-fill.
        let mem_size = if virtual_size != 0 { virtual_size } else { raw_size };
        let file_size = if raw_ptr == 0 { 0 } else { raw_size.min(mem_size) };
        // With page-aligned sections the loader rounds the raw pointer down to a 512-byte sector.
        let file_off = if section_align >= 0x1000 { raw_ptr & !0x1ff } else { raw_ptr };
        let executable = flags & (SCN_MEM_EXECUTE | SCN_CNT_CODE) != 0;
        let mut perm = Perm::NONE;
        for (bit, p) in [(SCN_MEM_READ, Perm::R), (SCN_MEM_WRITE, Perm::W), (SCN_MEM_EXECUTE, Perm::X)] {
            if flags & bit != 0 {
                perm = perm.union(p);
            }
        }
        if flags & SCN_CNT_CODE != 0 {
            // Some linkers mark code sections with the content flag only.
            perm = perm.union(Perm::X);
        }
        let kind = if executable {
            SectionKind::Code
        } else if flags & SCN_MEM_DISCARDABLE != 0 || !perm.readable() {
            SectionKind::Other
        } else if file_size == 0 {
            SectionKind::Bss
        } else if perm.writable() {
            SectionKind::Data
        } else {
            SectionKind::ReadOnlyData
        };
        let va = pe.va(rva);
        let name = section_name(b, name_off, coff_strings);
        b.t.sections.push(SectionRow {
            name,
            segment: Name::EMPTY,
            va,
            size: mem_size as u64,
            file_off: file_off as u64,
            file_size: file_size as u64,
            flags: flags as u64,
            kind,
            perm,
            addressable: true,
        });
        pe.sections.push((rva, perm.executable()));
        if mem_size != 0 {
            lowest_rva = lowest_rva.min(rva);
            raw.push(Mapping {
                va,
                mem_size: mem_size as u64,
                file_off: file_off as u64,
                file_size: file_size as u64,
                perm,
            });
        }
    }
    // The headers are mapped read-only at the image base, up to the first section.
    let headers_mem = headers_size.min(lowest_rva) as u64;
    if headers_mem != 0 {
        let mapping = Mapping {
            va: pe.base,
            mem_size: headers_mem,
            file_off: 0,
            file_size: headers_mem,
            perm: Perm::R,
        };
        raw.push(mapping);
    }
    b.set_mappings(raw);
}

/// A section name: 8 bytes in place, or `/<decimal offset>` into the COFF string table.
fn section_name(b: &mut Builder<'_>, off: u64, coff_strings: Option<u64>) -> Name {
    let inline = b.fixed_name(off, 8);
    let text = b.name_bytes(inline);
    let long =
        text.strip_prefix(b"/").and_then(|digits| std::str::from_utf8(digits).ok()?.parse::<u64>().ok());
    let name = match (long, coff_strings) {
        (Some(str_off), Some(strings)) => {
            b.cstr_in(strings.saturating_add(str_off), u64::MAX).unwrap_or(inline)
        }
        _ => inline,
    };
    if b.name_bytes(name) == b".debug_info" {
        b.t.debug.has_dwarf = true;
    }
    name
}

// ---- base relocations --------------------------------------------------------------------------

fn load_relocations(b: &mut Builder<'_>, pe: &Pe) -> Parsed {
    let Some(dir) = pe.dir(DIR_BASERELOC) else { return Ok(()) };
    let start = pe.va(dir.rva);
    let table =
        b.va_slice(start, dir.size as u64).ok_or(("base relocation directory is not file-backed", start))?;
    let mut pos = 0usize;
    let mut unreadable = 0u32;
    while let Some(block) = table.get(pos..).filter(|rest| rest.len() >= 8) {
        let (page_rva, block_size) = (le32(block, 0), le32(block, 4) as usize);
        if block_size == 0 {
            break; // zero padding ends the table
        }
        let entries = block
            .get(8..block_size)
            .ok_or(("base relocation block leaves its directory", start + pos as u64))?;
        for entry in entries.as_chunks::<2>().0.iter().map(|&e| u16::from_le_bytes(e)) {
            let kind = entry >> 12;
            let slot = pe.va(page_rva).wrapping_add((entry & 0xfff) as u64);
            if !pe.is_pe32 && kind == REL_BASED_DIR64 {
                match b.va_slice(slot, 8) {
                    Some(bytes) => b.t.pointer_slots.push(PointerSlot { slot, target: le64(bytes, 0) }),
                    None => unreadable += 1,
                }
            } else if pe.is_pe32 && kind == REL_BASED_HIGHLOW {
                match b.va_slice(slot, 4) {
                    Some(bytes) => {
                        b.t.pointer_slots.push(PointerSlot { slot, target: le32(bytes, 0) as u64 })
                    }
                    None => unreadable += 1,
                }
            }
        }
        pos += block_size.max(8);
    }
    if unreadable > 0 {
        return Err(("base relocations outside file-backed memory skipped", start));
    }
    Ok(())
}

// ---- imports -----------------------------------------------------------------------------------

/// Reads one thunk array (import lookup table) and pushes an import per entry; the slots are the
/// entries of the address table at `iat`.
fn load_thunks(b: &mut Builder<'_>, pe: &Pe, library: Name, lookup: u64, iat: u64, flags: u8) -> Parsed {
    let stride: u64 = if pe.is_pe32 { 4 } else { 8 };
    let mut index = 0u64;
    loop {
        match pe.thunk_budget.get().checked_sub(1) {
            Some(left) => pe.thunk_budget.set(left),
            None => return Err(("more import thunks than the file can hold", lookup)),
        }
        let thunk_va = lookup.wrapping_add(index * stride);
        let thunk = if pe.is_pe32 {
            b.va_u32(thunk_va).map(u64::from)
        } else {
            b.va_u64(thunk_va)
        }
        .ok_or(("import lookup table leaves the image", thunk_va))?;
        if thunk == 0 {
            break;
        }
        let slot = iat.wrapping_add(index * stride);
        index += 1;
        let mut row = ImportRow::new(library, Name::EMPTY, slot);
        row.flags = flags;
        let is_ordinal = if pe.is_pe32 { thunk >> 31 != 0 } else { thunk >> 63 != 0 };
        if is_ordinal {
            row.ordinal = (thunk & 0xffff) as u32;
        } else {
            // The low 31 bits are the RVA of a hint (u16) followed by the name.
            let name_va = pe.va(thunk as u32 & 0x7fff_ffff).wrapping_add(2);
            match b.cstr_va(name_va) {
                Some(name) if !name.is_empty() => {
                    b.data_in_code(
                        name_va.wrapping_sub(2),
                        b.name_bytes(name).len() as u64 + 3,
                        DataKind::PeDirectory,
                    );
                    row.name = name;
                }
                _ => {
                    b.warn(Table::Imports, "import name is not a readable string", thunk_va);
                    continue;
                }
            }
        }
        b.t.imports.push(row);
    }
    let bytes = (index + 1) * stride;
    b.data_in_code(lookup, bytes, DataKind::PeDirectory);
    b.data_in_code(iat, bytes, DataKind::PeDirectory);
    Ok(())
}

fn library_name(b: &mut Builder<'_>, va: u64) -> Name {
    match b.cstr_va(va) {
        Some(name) => {
            b.data_in_code(va, b.name_bytes(name).len() as u64 + 1, DataKind::PeDirectory);
            b.t.libraries.push(name);
            name
        }
        None => {
            b.warn(Table::Imports, "import library name is not a readable string", va);
            Name::EMPTY
        }
    }
}

fn load_imports(b: &mut Builder<'_>, pe: &Pe) -> Parsed {
    let Some(dir) = pe.dir(DIR_IMPORT) else { return Ok(()) };
    let max_descriptors = b.data.len() as u64 / 20 + 1;
    for index in 0..max_descriptors {
        let va = pe.va(dir.rva).wrapping_add(index * 20);
        let d = b.va_slice(va, 20).ok_or(("import descriptor outside file-backed memory", va))?;
        let (lookup_rva, name_rva, iat_rva) = (le32(d, 0), le32(d, 12), le32(d, 16));
        // The loader stops at a descriptor without a name or address table.
        if name_rva == 0 || iat_rva == 0 {
            return Ok(());
        }
        let library = library_name(b, pe.va(name_rva));
        // Without a lookup table (old Borland linkers, some packers) the unbound address table
        // holds the same thunks.
        let lookup = if lookup_rva != 0 { lookup_rva } else { iat_rva };
        if let Err((what, at)) = load_thunks(b, pe, library, pe.va(lookup), pe.va(iat_rva), 0) {
            b.warn(Table::Imports, what, at);
        }
    }
    Err(("import directory has no terminator", pe.va(dir.rva)))
}

fn load_delay_imports(b: &mut Builder<'_>, pe: &Pe) -> Parsed {
    let Some(dir) = pe.dir(DIR_DELAY_IMPORT) else { return Ok(()) };
    let max_descriptors = b.data.len() as u64 / 32 + 1;
    for index in 0..max_descriptors {
        let va = pe.va(dir.rva).wrapping_add(index * 32);
        let d = b.va_slice(va, 32).ok_or(("delay-import descriptor outside file-backed memory", va))?;
        let (attributes, name, iat, names) = (le32(d, 0), le32(d, 4), le32(d, 12), le32(d, 16));
        if name == 0 || iat == 0 {
            return Ok(());
        }
        // Bit 0 says the fields are RVAs. Without it (Visual C++ 6) they are 32-bit virtual
        // addresses, which a 64-bit image cannot use.
        if attributes & 1 == 0 {
            return Err(("delay-import descriptor uses virtual addresses", va));
        }
        let library = library_name(b, pe.va(name));
        if names == 0 {
            b.warn(Table::Imports, "delay-import descriptor without a name table", va);
            continue;
        }
        if let Err((what, at)) = load_thunks(b, pe, library, pe.va(names), pe.va(iat), IMPORT_DELAY) {
            b.warn(Table::Imports, what, at);
        }
    }
    Err(("delay-import directory has no terminator", pe.va(dir.rva)))
}

// ---- exports -----------------------------------------------------------------------------------

fn load_exports(b: &mut Builder<'_>, pe: &Pe) -> Parsed {
    let Some(dir) = pe.dir(DIR_EXPORT) else { return Ok(()) };
    let dir_va = pe.va(dir.rva);
    let header = b.va_slice(dir_va, 40).ok_or(("export directory is not file-backed", dir_va))?;
    let (ordinal_base, function_count, name_count) = (le32(header, 16), le32(header, 20), le32(header, 24));
    let (functions_va, names_va, ordinals_va) =
        (pe.va(le32(header, 28)), pe.va(le32(header, 32)), pe.va(le32(header, 36)));

    let functions = b
        .va_slice(functions_va, function_count as u64 * 4)
        .ok_or(("export address table is not file-backed", functions_va))?;
    let function_rva = |index: usize| functions.get(index * 4..index * 4 + 4).map(|e| le32(e, 0));
    // A function RVA inside the export directory is a forwarder string, not code.
    let is_forwarder = |rva: u32| rva >= dir.rva && rva - dir.rva < dir.size;
    let export = |b: &mut Builder<'_>, name: Name, index: usize, rva: u32| {
        let ordinal = ordinal_base.wrapping_add(index as u32);
        let va = pe.va(rva);
        if is_forwarder(rva) {
            let forwarder = b.cstr_va(va).unwrap_or(Name::EMPTY);
            b.t.exports.push(ExportRow {
                name,
                forwarder: Some(forwarder),
                va: NO_ADDR,
                ordinal,
                kind: SymbolKind::Other,
            });
            return;
        }
        // The export table does not type its entries; code sections hold functions.
        let kind = if b.t.map.is_executable(va) { SymbolKind::Function } else { SymbolKind::Object };
        b.t.exports.push(ExportRow { name, forwarder: None, va, ordinal, kind });
        if !name.is_empty() {
            b.t.symbols.push(SymbolRow {
                va,
                size: 0,
                name,
                kind,
                binding: Binding::Global,
                source: SymbolSource::PeExport,
            });
        }
    };

    let mut named = vec![false; function_count as usize];
    let mut result = Ok(());
    if name_count != 0 {
        let names = b.va_slice(names_va, name_count as u64 * 4);
        let ordinals = b.va_slice(ordinals_va, name_count as u64 * 2);
        match (names, ordinals) {
            (Some(names), Some(ordinals)) => {
                for (name_rva, index) in names.as_chunks::<4>().0.iter().zip(ordinals.as_chunks::<2>().0) {
                    let (name_va, index) = (pe.va(le32(name_rva, 0)), le16(index, 0) as usize);
                    let (Some(name), Some(rva)) = (b.cstr_va(name_va), function_rva(index)) else {
                        result = Err(("export with an unreadable name or ordinal skipped", name_va));
                        continue;
                    };
                    if rva == 0 {
                        continue;
                    }
                    if let Some(flag) = named.get_mut(index) {
                        *flag = true;
                    }
                    export(b, name, index, rva);
                }
            }
            _ => result = Err(("export name tables are not file-backed", names_va)),
        }
    }
    for (index, _) in named.iter().enumerate().filter(|&(_, &named)| !named) {
        match function_rva(index) {
            Some(rva) if rva != 0 => export(b, Name::EMPTY, index, rva),
            _ => {}
        }
    }
    result
}

// ---- exception directory -----------------------------------------------------------------------

struct Unwind {
    va: u64,
    flags: u8,
    version: u8,
    prolog_size: u8,
    code_count: u8,
    frame_reg: u8,
    frame_offset: u8,
    /// Address of what follows the unwind codes: the chained `RUNTIME_FUNCTION` or the handler RVA.
    trailer: u64,
}

fn read_unwind(b: &Builder<'_>, pe: &Pe, unwind_rva: u32) -> Option<Unwind> {
    let va = pe.va(unwind_rva);
    let header = b.va_slice(va, 4)?;
    let code_count = header[2] as u64;
    // The code array is padded to an even number of 2-byte slots.
    let trailer = va.checked_add(4 + 2 * ((code_count + 1) & !1))?;
    Some(Unwind {
        va,
        flags: header[0] >> 3,
        version: header[0] & 7,
        prolog_size: header[1],
        code_count: header[2],
        frame_reg: header[3] & 0xf,
        frame_offset: (header[3] >> 4) * 16,
        trailer,
    })
}

/// Follows `UNW_FLAG_CHAININFO` links to the primary entry and returns its start address.
fn chain_root(b: &Builder<'_>, pe: &Pe, first: &Unwind) -> Option<u64> {
    let mut trailer = first.trailer;
    for _ in 0..MAX_UNWIND_CHAIN {
        let parent = b.va_slice(trailer, 12)?;
        let (begin, unwind_rva) = (le32(parent, 0), le32(parent, 8));
        let unwind = read_unwind(b, pe, unwind_rva)?;
        if unwind.flags & UNW_FLAG_CHAININFO == 0 {
            return Some(pe.va(begin));
        }
        trailer = unwind.trailer;
    }
    None
}

fn load_pdata(b: &mut Builder<'_>, pe: &Pe) -> Parsed {
    if pe.is_pe32 {
        return Ok(());
    }
    let Some(dir) = pe.dir(DIR_EXCEPTION) else { return Ok(()) };
    let table_va = pe.va(dir.rva);
    // A directory longer than its section is common in packed files: read what is there.
    let avail = b.t.map.tail(b.data, table_va).ok_or(("exception directory is not file-backed", table_va))?;
    let table = avail.get(..(dir.size as usize).min(avail.len())).unwrap_or(avail);
    let truncated = table.len() < dir.size as usize;
    b.t.hints.reserve(table.len() / 12);
    b.t.unwind.reserve(table.len() / 12);

    let (mut bad_ranges, mut bad_unwind) = (0u32, 0u32);
    let mut records = Vec::new();
    for entry in table.as_chunks::<12>().0 {
        let (begin, end, mut unwind_rva) = (le32(entry, 0), le32(entry, 4), le32(entry, 8));
        if begin == 0 && end == 0 {
            continue; // padding
        }
        let start = pe.va(begin);
        if begin >= end || !b.t.map.is_executable(start) {
            bad_ranges += 1;
            continue;
        }
        if unwind_rva & 1 != 0 {
            // An odd value points at another RUNTIME_FUNCTION whose unwind data this entry shares.
            unwind_rva = b.va_u32(pe.va(unwind_rva & !1).wrapping_add(8)).unwrap_or(0);
        }
        let mut hint = FuncHint {
            start,
            end: pe.va(end),
            source: HintSource::Pdata,
            flags: HintFlags::NONE,
            unwind: NO_INDEX,
        };
        let Some(unwind) = read_unwind(b, pe, unwind_rva) else {
            bad_unwind += 1;
            b.t.hints.push(hint);
            continue;
        };
        b.data_in_code(unwind.va, unwind.trailer - unwind.va, DataKind::PeDirectory);
        let mut info = UnwindInfo {
            record: unwind.va,
            handler: 0,
            lsda: 0,
            chain_root: 0,
            prolog_size: unwind.prolog_size,
            frame_reg: (unwind.frame_reg != 0).then_some(unwind.frame_reg),
            frame_offset: unwind.frame_offset,
            version: unwind.version,
        };
        if unwind.prolog_size == 0 && unwind.code_count > 0 {
            // Unwind codes that apply before any instruction of the range has run.
            hint.flags = hint.flags.union(HintFlags::FRAME_AT_START);
        }
        if unwind.flags & UNW_FLAG_CHAININFO != 0 {
            hint.flags = hint.flags.union(HintFlags::CHAINED);
            match chain_root(b, pe, &unwind) {
                Some(root) => info.chain_root = root,
                None => bad_unwind += 1,
            }
        } else if unwind.flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) != 0 {
            match b.va_u32(unwind.trailer) {
                Some(handler_rva) => {
                    hint.flags = hint.flags.union(HintFlags::HANDLER);
                    info.handler = pe.va(handler_rva);
                    info.lsda = unwind.trailer.wrapping_add(4);
                }
                None => bad_unwind += 1,
            }
        }
        if info.handler != 0 {
            records.push(msvc_eh::Record { start, handler: info.handler, data: info.lsda });
        }
        b.hint_with_unwind(hint, info);
    }
    msvc_eh::analyse(b, &mut records);
    if truncated {
        b.warn(Table::Unwind, "exception directory extends past its section", table_va);
    }
    if bad_unwind > 0 {
        b.warn(Table::Unwind, "unwind info unreadable for some functions", table_va);
    }
    if bad_ranges > 0 {
        return Err(("runtime function entries outside executable memory skipped", table_va));
    }
    Ok(())
}

// ---- load configuration: stack cookie, Control Flow Guard ----------------------------------------

fn load_config(b: &mut Builder<'_>, pe: &Pe) -> Parsed {
    let Some(dir) = pe.dir(DIR_LOAD_CONFIG) else { return Ok(()) };
    let va = pe.va(dir.rva);
    // The structure grew with every Windows release; its first field is the size present.
    let size = b.va_u32(va).ok_or(("load configuration is not file-backed", va))? as u64;
    let (cookie_off, check_off, dispatch_off, table_off, count_off, flags_off, word): (
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
    ) = if pe.is_pe32 {
        (0x3c, 0x48, 0x4c, 0x50, 0x54, 0x58, 4)
    } else {
        (0x58, 0x70, 0x78, 0x80, 0x88, 0x90, 8)
    };
    let field = |b: &Builder<'_>, off: u64| {
        if off + word <= size {
            if pe.is_pe32 {
                b.va_u32(va.wrapping_add(off)).map(u64::from)
            } else {
                b.va_u64(va.wrapping_add(off))
            }
        } else {
            None
        }
    };
    b.t.security_cookie = field(b, cookie_off).filter(|&cookie| cookie != 0);
    // GuardCFCheckFunctionPointer, GuardCFDispatchFunctionPointer.
    b.t.guard_slots = [field(b, check_off), field(b, dispatch_off)].map(|slot| slot.filter(|&s| s != 0));

    let (Some(table), Some(count)) = (field(b, table_off), field(b, count_off)) else { return Ok(()) };
    if table == 0 || count == 0 {
        return Ok(());
    }
    let guard_flags = if flags_off + 4 <= size { b.va_u32(va.wrapping_add(flags_off)).unwrap_or(0) } else { 0 };
    // Each entry is an RVA followed by 0..15 bytes of metadata, as the flags say.
    let stride = 4 + (guard_flags >> 28) as u64;
    let avail = b.t.map.tail(b.data, table).ok_or(("guard function table is not file-backed", table))?;
    let (entries, clamped) = read::records(avail, 0, count, stride as usize);
    b.t.hints.reserve(entries.len());
    for entry in entries {
        let target = pe.va(le32(entry, 0));
        if b.t.map.is_executable(target) {
            b.hint(target, 0, HintSource::CfGuard, HintFlags::NONE);
        }
    }
    b.data_in_code(table, count.saturating_mul(stride), DataKind::PeDirectory);
    if clamped { Err(("guard function table truncated", table)) } else { Ok(()) }
}

// ---- TLS ---------------------------------------------------------------------------------------

fn load_tls(b: &mut Builder<'_>, pe: &Pe) -> Parsed {
    let Some(dir) = pe.dir(DIR_TLS) else { return Ok(()) };
    let va = pe.va(dir.rva);
    let (start, end, index, callbacks, zero_fill, characteristics) = if pe.is_pe32 {
        let d = b.va_slice(va, 24).ok_or(("TLS directory is not file-backed", va))?;
        (
            le32(d, 0) as u64,
            le32(d, 4) as u64,
            le32(d, 8) as u64,
            le32(d, 12) as u64,
            le32(d, 16) as u64,
            le32(d, 20),
        )
    } else {
        let d = b.va_slice(va, 40).ok_or(("TLS directory is not file-backed", va))?;
        (le64(d, 0), le64(d, 8), le64(d, 16), le64(d, 24), le32(d, 32) as u64, le32(d, 36))
    };
    let template_size = end.checked_sub(start).ok_or(("TLS template ends before it starts", va))?;
    // Alignment is the section-alignment nibble: 2^(n - 1) bytes.
    let align = match (characteristics >> 20) & 0xf {
        0 => 0,
        n => 1u64 << (n - 1),
    };
    b.t.tls = Some(Tls {
        template_va: start,
        template_size,
        mem_size: template_size.saturating_add(zero_fill),
        align,
        index_va: (index != 0).then_some(index),
    });
    if callbacks == 0 {
        return Ok(());
    }
    // A null-terminated array of function addresses.
    let stride: u64 = if pe.is_pe32 { 4 } else { 8 };
    let max = b.data.len() as u64 / stride + 1;
    for i in 0..max {
        let slot = callbacks.wrapping_add(i * stride);
        let target = if pe.is_pe32 {
            b.va_u32(slot).map(u64::from)
        } else {
            b.va_pointer(slot)
        }
        .ok_or(("TLS callback array leaves the image", slot))?;
        if target == 0 {
            return Ok(());
        }
        if b.t.map.is_executable(target) {
            b.entry(target, EntryKind::TlsCallback);
        } else {
            b.warn(Table::Tls, "TLS callback is not in executable memory", slot);
        }
    }
    Err(("TLS callback array has no terminator", callbacks))
}

// ---- debug directory ---------------------------------------------------------------------------

fn load_debug(b: &mut Builder<'_>, pe: &Pe) -> Parsed {
    let Some(dir) = pe.dir(DIR_DEBUG) else { return Ok(()) };
    let va = pe.va(dir.rva);
    let table = b.va_slice(va, dir.size as u64).ok_or(("debug directory is not file-backed", va))?;
    for entry in table.as_chunks::<28>().0 {
        let (kind, size, rva, file_off) =
            (le32(entry, 12), le32(entry, 16), le32(entry, 20), le32(entry, 24));
        if kind != DEBUG_TYPE_CODEVIEW {
            continue;
        }
        // The record is addressed twice; the file pointer also works when it is not mapped.
        let off = if file_off != 0 { Some(file_off as u64) } else { b.t.map.file_offset(pe.va(rva)) };
        let off = off.ok_or(("CodeView record is not in the file", va))?;
        let record =
            read::slice(b.data, off, size as u64).ok_or(("CodeView record is not in the file", off))?;
        if !record.starts_with(b"RSDS") || record.len() < 24 {
            continue; // an older NB10 record: no GUID
        }
        let guid: [u8; 16] =
            record.get(4..20).and_then(|g| g.try_into().ok()).ok_or(("CodeView record truncated", off))?;
        let age = le32(record, 20);
        let path =
            b.cstr_in(off + 24, off + size as u64).ok_or(("CodeView PDB path is not terminated", off))?;
        b.t.debug.codeview = Some((path, guid, age));
        return Ok(());
    }
    Ok(())
}

// ---- directories living in code sections -------------------------------------------------------

/// Old linkers and packers merge `.idata`, `.edata` or `.pdata` into `.text`; the bytes of those
/// directories must not be decoded as instructions.
fn directories_in_code(b: &mut Builder<'_>, pe: &Pe) -> Parsed {
    let dirs = [
        DIR_EXPORT,
        DIR_IMPORT,
        DIR_RESOURCE,
        DIR_EXCEPTION,
        DIR_BASERELOC,
        DIR_DEBUG,
        DIR_TLS,
        DIR_LOAD_CONFIG,
        DIR_IAT,
        DIR_DELAY_IMPORT,
    ];
    for index in dirs {
        if let Some(dir) = pe.dir(index) {
            b.data_in_code(pe.va(dir.rva), dir.size as u64, DataKind::PeDirectory);
        }
    }
    Ok(())
}

// ---- COFF symbol table -------------------------------------------------------------------------

/// The COFF symbol table that mingw (GNU ld) keeps in linked images.
fn load_coff_symbols(b: &mut Builder<'_>, pe: &Pe, table: u64, count: u64) {
    let data = b.data;
    let (records, clamped) = read::records(data, table, count, COFF_SYMBOL_SIZE);
    if clamped {
        b.warn(Table::Symbols, "COFF symbol table truncated", table);
    }
    let strings = table.saturating_add(count.saturating_mul(COFF_SYMBOL_SIZE as u64));
    let strings_end = strings.saturating_add(read::u32(data, strings).unwrap_or(0) as u64);
    b.t.symbols.reserve(records.len() / 2);

    let mut aux = 0u8;
    let mut bad_names = 0u32;
    for (index, rec) in records.enumerate() {
        if aux > 0 {
            aux -= 1; // auxiliary records belong to the symbol before them
            continue;
        }
        aux = rec[17];
        let (value, section, kind, class) = (le32(rec, 8), le16(rec, 12), le16(rec, 14), rec[16]);
        // Section numbers are 1-based; 0, -1 and -2 mean undefined, absolute and debug.
        let Some(&(section_rva, executable)) =
            (section as usize).checked_sub(1).and_then(|i| pe.sections.get(i))
        else {
            continue;
        };
        let binding = match class {
            SYM_CLASS_EXTERNAL => Binding::Global,
            SYM_CLASS_STATIC | SYM_CLASS_LABEL => Binding::Local,
            _ => continue,
        };
        if class == SYM_CLASS_STATIC && aux > 0 && kind == 0 && value == 0 {
            continue; // a section symbol
        }
        let rec_off = table + (index * COFF_SYMBOL_SIZE) as u64;
        let name = if le32(rec, 0) == 0 {
            // Long name: offset into the string table.
            b.cstr_in(strings.saturating_add(le32(rec, 4) as u64), strings_end)
        } else {
            Some(b.fixed_name(rec_off, 8))
        };
        let Some(name) = name.filter(|n| !n.is_empty()) else {
            bad_names += 1;
            continue;
        };
        // The only type information COFF keeps is "function" (derived type 2).
        let kind = if (kind >> 4) & 3 == 2 {
            SymbolKind::Function
        } else if executable {
            SymbolKind::Other
        } else {
            SymbolKind::Object
        };
        let va = pe.va(section_rva).wrapping_add(value as u64);
        b.t.symbols.push(SymbolRow { va, size: 0, name, kind, binding, source: SymbolSource::PeCoff });
    }
    if bad_names > 0 {
        b.warn(Table::Symbols, "COFF symbols with unreadable names skipped", table);
    }
}
