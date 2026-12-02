//! ELF64 x86-64 little-endian loader (`ET_EXEC` and `ET_DYN`).
//!
//! What the dynamic loader itself uses is read through the program headers and the dynamic segment
//! (mappings, dynamic symbols, relocations, initialisers), so a file without section headers still
//! loads with its imports. Section headers add what only they describe: section names, `.symtab`,
//! the PLT sections, `.gnu_debuglink`.

use crate::build::{
    Builder, ExportRow, IMPORT_COPY, IMPORT_WEAK, ImportRow, NO_INDEX, Name, SectionRow, SymbolRow,
};
use crate::eh_frame;
use crate::read::{self, le16, le32, le64};
use crate::types::*;

const EHDR_SIZE: u64 = 64;
const PHDR_SIZE: usize = 56;
const SHDR_SIZE: usize = 64;
const SYM_SIZE: usize = 24;
const RELA_SIZE: usize = 24;

const ET_REL: u16 = 1;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const ET_CORE: u16 = 4;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_NOTE: u32 = 4;
const PT_TLS: u32 = 7;
const PT_GNU_EH_FRAME: u32 = 0x6474_e550;
const PT_GNU_RELRO: u32 = 0x6474_e552;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_NOTE: u32 = 7;
const SHT_NOBITS: u32 = 8;
const SHT_DYNSYM: u32 = 11;
const SHT_INIT_ARRAY: u32 = 14;
const SHT_FINI_ARRAY: u32 = 15;
const SHT_PREINIT_ARRAY: u32 = 16;
const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const SHF_TLS: u64 = 0x400;

const SHN_UNDEF: u16 = 0;
const SHN_ABS: u16 = 0xfff1;
const SHN_COMMON: u16 = 0xfff2;

const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STT_SECTION: u8 = 3;
const STT_FILE: u8 = 4;
const STT_COMMON: u8 = 5;
const STT_TLS: u8 = 6;
const STT_GNU_IFUNC: u8 = 10;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STB_GNU_UNIQUE: u8 = 10;

const DT_NULL: u64 = 0;
const DT_NEEDED: u64 = 1;
const DT_PLTRELSZ: u64 = 2;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_STRSZ: u64 = 10;
const DT_INIT: u64 = 12;
const DT_FINI: u64 = 13;
const DT_JMPREL: u64 = 23;
const DT_INIT_ARRAY: u64 = 25;
const DT_FINI_ARRAY: u64 = 26;
const DT_INIT_ARRAYSZ: u64 = 27;
const DT_FINI_ARRAYSZ: u64 = 28;
const DT_PREINIT_ARRAY: u64 = 32;
const DT_PREINIT_ARRAYSZ: u64 = 33;
const DT_RELRSZ: u64 = 35;
const DT_RELR: u64 = 36;
const DT_GNU_HASH: u64 = 0x6fff_fef5;
const DT_VERSYM: u64 = 0x6fff_fff0;
const DT_VERNEED: u64 = 0x6fff_fffe;
const DT_VERNEEDNUM: u64 = 0x6fff_ffff;

const R_X86_64_64: u32 = 1;
const R_X86_64_COPY: u32 = 5;
const R_X86_64_GLOB_DAT: u32 = 6;
const R_X86_64_JUMP_SLOT: u32 = 7;
const R_X86_64_RELATIVE: u32 = 8;
const R_X86_64_IRELATIVE: u32 = 37;

const R_AARCH64_ABS64: u32 = 257;
const R_AARCH64_COPY: u32 = 1024;
const R_AARCH64_GLOB_DAT: u32 = 1025;
const R_AARCH64_JUMP_SLOT: u32 = 1026;
const R_AARCH64_RELATIVE: u32 = 1027;
const R_AARCH64_IRELATIVE: u32 = 1032;

const NT_GNU_BUILD_ID: u32 = 3;

/// A byte range of the file.
#[derive(Clone, Copy, Default)]
pub(crate) struct Span {
    pub(crate) off: u64,
    pub(crate) size: u64,
}

impl Span {
    pub(crate) fn end(self) -> u64 {
        self.off.saturating_add(self.size)
    }
}

/// A range of the address space.
#[derive(Clone, Copy, Default)]
struct VaRange {
    va: u64,
    size: u64,
}

impl VaRange {
    fn contains(self, va: u64) -> bool {
        va >= self.va && va - self.va < self.size
    }
}

/// A symbol table and its string table.
#[derive(Clone, Copy, Default)]
struct SymTab {
    syms: Span,
    strs: Span,
}

impl SymTab {
    fn count(self) -> u64 {
        self.syms.size / SYM_SIZE as u64
    }
}

struct Sym {
    name: u32,
    kind: u8,
    bind: u8,
    visibility: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

impl Sym {
    fn parse(rec: &[u8]) -> Sym {
        Sym {
            name: le32(rec, 0),
            kind: rec[4] & 0xf,
            bind: rec[4] >> 4,
            visibility: rec[5] & 3,
            shndx: le16(rec, 6),
            value: le64(rec, 8),
            size: le64(rec, 16),
        }
    }

    fn is_defined(&self) -> bool {
        self.shndx != SHN_UNDEF
    }
}

/// What the section headers contribute beyond the section list.
#[derive(Default)]
struct SectionInfo {
    symtab: Option<SymTab>,
    dynsym: Option<(u64, SymTab)>,
    plt: Vec<VaRange>,
    eh_frame: Option<VaRange>,
    init_array: Option<VaRange>,
    fini_array: Option<VaRange>,
    preinit_array: Option<VaRange>,
    debuglink: Option<Span>,
    notes: Vec<Span>,
    /// Allocated `SHT_RELA` sections, for images without a dynamic segment.
    rela: Vec<Span>,
}

/// The dynamic segment, addresses as stored (virtual).
#[derive(Default)]
struct Dynamic {
    present: bool,
    strtab: u64,
    strsz: u64,
    symtab: u64,
    hash: u64,
    gnu_hash: u64,
    rela: VaRange,
    jmprel: VaRange,
    relr: VaRange,
    init: u64,
    fini: u64,
    init_array: VaRange,
    fini_array: VaRange,
    preinit_array: VaRange,
    versym: u64,
    verneed: u64,
    verneednum: u64,
}

/// Version requirements: version index -> (library, version name).
#[derive(Default)]
struct Versions {
    versym: Option<u64>,
    needs: Vec<(u16, Name, Name)>,
}

struct Segments {
    dynamic: Option<Span>,
    eh_frame_hdr: Option<VaRange>,
    notes: Vec<Span>,
}

pub(crate) fn load(data: &[u8]) -> Result<Builder<'_>, LoadError> {
    let header = read::slice(data, 0, EHDR_SIZE)
        .ok_or(LoadError::Malformed { what: "ELF header truncated", at: data.len() as u64 })?;
    let (arch, kind) = check_supported(header)?;
    if kind == ET_REL {
        return crate::elf_rel::load(data, header);
    }
    let mut b = Builder::new(data, Format::Elf, arch, Abi::SysV);

    let segments = load_segments(&mut b, header)?;
    let sections = load_sections(&mut b, header);
    let dynamic = parse_dynamic(&mut b, segments.dynamic);
    let dynsym = locate_dynsym(&mut b, &dynamic, &sections);

    for &needed in &dynamic_needed(&b, segments.dynamic) {
        if let Some(name) = b.cstr_in(dynsym.strs.off.saturating_add(needed), dynsym.strs.end()) {
            b.t.libraries.push(name);
        }
    }

    let versions = parse_versions(&mut b, &dynamic, dynsym);
    load_relocations(&mut b, &dynamic, &sections, dynsym, &versions);
    b.sort_pointer_slots();
    b.index_import_slots();

    if let Some(symtab) = sections.symtab {
        load_symbols(&mut b, symtab, SymbolSource::ElfSymtab);
    }
    load_symbols(&mut b, dynsym, SymbolSource::ElfDynsym);
    for plt in &sections.plt {
        scan_plt(&mut b, *plt);
    }
    load_entries(&mut b, le64(header, 24), &dynamic, &sections);
    load_eh_frame(&mut b, &segments, &sections);
    load_debug(&mut b, &segments, &sections);
    Ok(b)
}

fn check_supported(header: &[u8]) -> Result<(Arch, u16), LoadError> {
    let unsupported = |found: String| Err(LoadError::Unsupported { found });
    let (class, encoding) = (header[4], header[5]);
    let machine_field =
        if encoding == 2 { u16::from_be_bytes([header[18], header[19]]) } else { le16(header, 18) };
    let machine = machine_name(machine_field);
    match (class, encoding) {
        (2, 1) => {}
        (1, _) => return unsupported(format!("ELF32 ({machine})")),
        (2, 2) => return unsupported(format!("big-endian ELF64 ({machine})")),
        _ => return Err(LoadError::Malformed { what: "invalid ELF class or data encoding", at: 4 }),
    }
    let arch = match machine_field {
        EM_X86_64 => Arch::X86_64,
        EM_AARCH64 => Arch::Aarch64,
        _ => return unsupported(format!("ELF64 for {machine}")),
    };
    match le16(header, 16) {
        kind @ (ET_EXEC | ET_DYN) => Ok((arch, kind)),
        ET_REL if arch == Arch::X86_64 => Ok((arch, ET_REL)),
        ET_REL => unsupported(format!("ELF64 {machine} relocatable object (ET_REL), not a linked image")),
        ET_CORE => unsupported(format!("ELF64 {machine} core dump (ET_CORE)")),
        other => unsupported(format!("ELF64 {machine} file of type {other:#x}")),
    }
}

fn machine_name(machine: u16) -> String {
    let name = match machine {
        3 => "x86",
        8 => "MIPS",
        20 => "PowerPC",
        21 => "PowerPC64",
        40 => "ARM",
        62 => "x86-64",
        183 => "AArch64",
        243 => "RISC-V",
        258 => "LoongArch",
        other => return format!("machine {other}"),
    };
    name.to_string()
}

// ---- segments and mappings ---------------------------------------------------------------------

fn load_segments(b: &mut Builder<'_>, header: &[u8]) -> Result<Segments, LoadError> {
    let data = b.data;
    let (phoff, phentsize) = (le64(header, 32), le16(header, 54) as usize);
    let mut phnum = le16(header, 56) as u64;
    if phnum == 0xffff {
        // PN_XNUM: the real count is in the first section header.
        let shoff = le64(header, 40);
        phnum = read::u32(data, shoff.saturating_add(44)).map_or(0, u64::from);
    }
    if phentsize < PHDR_SIZE {
        return Err(LoadError::Malformed { what: "program header entries are too small", at: 54 });
    }
    let (phdrs, clamped) = read::records(data, phoff, phnum, phentsize);
    if clamped {
        b.warn(Table::Headers, "program header table truncated", phoff);
    }

    let mut raw = Vec::new();
    let mut segments = Segments { dynamic: None, eh_frame_hdr: None, notes: Vec::new() };
    let mut relro: Option<VaRange> = None;
    let mut base = u64::MAX;
    for ph in phdrs {
        let (kind, flags) = (le32(ph, 0), le32(ph, 4));
        let (offset, vaddr, filesz, memsz) = (le64(ph, 8), le64(ph, 16), le64(ph, 32), le64(ph, 40));
        match kind {
            PT_LOAD => {
                if filesz > memsz {
                    b.warn(Table::Mappings, "segment file size exceeds its memory size", offset);
                }
                let mut perm = Perm::NONE;
                for (bit, p) in [(PF_R, Perm::R), (PF_W, Perm::W), (PF_X, Perm::X)] {
                    if flags & bit != 0 {
                        perm = perm.union(p);
                    }
                }
                base = base.min(vaddr & !0xfff);
                raw.push(Mapping { va: vaddr, mem_size: memsz, file_off: offset, file_size: filesz, perm });
            }
            PT_DYNAMIC => segments.dynamic = Some(Span { off: offset, size: filesz }),
            PT_NOTE => segments.notes.push(Span { off: offset, size: filesz }),
            PT_GNU_EH_FRAME => segments.eh_frame_hdr = Some(VaRange { va: vaddr, size: memsz }),
            PT_GNU_RELRO => relro = Some(VaRange { va: vaddr, size: memsz }),
            PT_TLS => {
                b.t.tls = Some(Tls {
                    template_va: vaddr,
                    template_size: filesz.min(memsz),
                    mem_size: memsz,
                    align: le64(ph, 48),
                    index_va: None,
                });
            }
            _ => {}
        }
    }
    if raw.is_empty() {
        return Err(LoadError::Malformed { what: "no PT_LOAD segment", at: phoff });
    }
    if let Some(relro) = relro {
        // The loader protects whole pages: the range ends at the last page boundary inside it.
        let end = relro.va.saturating_add(relro.size) & !0xfff;
        raw = split_relro(raw, relro.va, end);
    }
    b.t.image_base = base;
    b.set_mappings(raw);
    Ok(segments)
}

/// Marks `[start, end)` of the writable mappings as read-only after relocation.
fn split_relro(raw: Vec<Mapping>, start: u64, end: u64) -> Vec<Mapping> {
    let mut out = Vec::with_capacity(raw.len() + 2);
    for m in raw {
        let m_end = m.va.saturating_add(m.mem_size);
        let (from, to) = (start.max(m.va), end.min(m_end));
        if from >= to || !m.perm.writable() {
            out.push(m);
            continue;
        }
        let relro = m.perm.without(Perm::W).union(Perm::RELRO);
        let pieces = [(m.va, from, m.perm), (from, to, relro), (to, m_end, m.perm)];
        for (lo, hi, perm) in pieces {
            if lo < hi {
                let skip = lo - m.va;
                out.push(Mapping {
                    va: lo,
                    mem_size: hi - lo,
                    file_off: m.file_off.saturating_add(skip),
                    file_size: m.file_size.min(m.mem_size).saturating_sub(skip).min(hi - lo),
                    perm,
                });
            }
        }
    }
    out
}

// ---- sections ----------------------------------------------------------------------------------

fn load_sections(b: &mut Builder<'_>, header: &[u8]) -> SectionInfo {
    let data = b.data;
    let mut info = SectionInfo::default();
    let (shoff, shentsize) = (le64(header, 40), le16(header, 58) as usize);
    if shoff == 0 {
        return info;
    }
    if shentsize < SHDR_SIZE {
        b.warn(Table::Sections, "section header entries are too small", 58);
        return info;
    }
    let Some(first) = read::slice(data, shoff, SHDR_SIZE as u64) else {
        b.warn(Table::Sections, "section header table outside the file", shoff);
        return info;
    };
    // Counts that do not fit the 16-bit header fields live in section 0.
    let shnum = match le16(header, 60) {
        0 => le64(first, 32),
        n => n as u64,
    };
    let shstrndx = match le16(header, 62) {
        0xffff => le32(first, 40) as u64,
        n => n as u64,
    };
    let (shdrs, clamped) = read::records(data, shoff, shnum, shentsize);
    if clamped {
        b.warn(Table::Sections, "section header table truncated", shoff);
    }
    let shdr_at = |index: u64| {
        let off = shoff.checked_add(index.checked_mul(shentsize as u64)?)?;
        if index < shnum { read::slice(data, off, SHDR_SIZE as u64) } else { None }
    };
    let span_of = |sh: &[u8]| Span { off: le64(sh, 24), size: le64(sh, 32) };
    let names = shdr_at(shstrndx).map(span_of).unwrap_or_default();

    b.t.sections.reserve(shdrs.len());
    for sh in shdrs.skip(1) {
        let (kind, flags) = (le32(sh, 4), le64(sh, 8));
        let (addr, span, link) = (le64(sh, 16), span_of(sh), le32(sh, 40) as u64);
        let name =
            b.cstr_in(names.off.saturating_add(le32(sh, 0) as u64), names.end()).unwrap_or(Name::EMPTY);
        let va_range = VaRange { va: addr, size: span.size };
        let strs = || shdr_at(link).map(span_of).unwrap_or_default();
        match kind {
            SHT_SYMTAB => info.symtab = Some(SymTab { syms: span, strs: strs() }),
            SHT_DYNSYM => info.dynsym = Some((addr, SymTab { syms: span, strs: strs() })),
            SHT_NOTE => info.notes.push(span),
            SHT_INIT_ARRAY => info.init_array = Some(va_range),
            SHT_FINI_ARRAY => info.fini_array = Some(va_range),
            SHT_PREINIT_ARRAY => info.preinit_array = Some(va_range),
            SHT_RELA if flags & SHF_ALLOC != 0 => info.rela.push(span),
            _ => {}
        }
        let executable = flags & SHF_EXECINSTR != 0;
        match b.name_bytes(name) {
            b".plt" | b".plt.sec" | b".plt.got" | b".plt.bnd" if executable && kind == SHT_PROGBITS => {
                info.plt.push(va_range);
            }
            b".eh_frame" if flags & SHF_ALLOC != 0 && kind != SHT_NOBITS => info.eh_frame = Some(va_range),
            b".gnu_debuglink" => info.debuglink = Some(span),
            b".debug_info" | b".zdebug_info" => b.t.debug.has_dwarf = true,
            _ => {}
        }
        if flags & SHF_ALLOC == 0 {
            continue;
        }
        let nobits = kind == SHT_NOBITS;
        let tls = flags & SHF_TLS != 0;
        let section_kind = if tls {
            SectionKind::Other
        } else if executable {
            SectionKind::Code
        } else if nobits {
            SectionKind::Bss
        } else if flags & SHF_WRITE != 0 {
            if matches!(kind, SHT_PROGBITS | SHT_INIT_ARRAY | SHT_FINI_ARRAY | SHT_PREINIT_ARRAY) {
                SectionKind::Data
            } else {
                SectionKind::Other
            }
        } else if kind == SHT_PROGBITS {
            SectionKind::ReadOnlyData
        } else {
            SectionKind::Other
        };
        let mut perm = Perm::R;
        if flags & SHF_WRITE != 0 {
            perm = perm.union(Perm::W);
        }
        if executable {
            perm = perm.union(Perm::X);
        }
        b.t.sections.push(SectionRow {
            name,
            segment: Name::EMPTY,
            va: addr,
            size: span.size,
            file_off: span.off,
            file_size: if nobits { 0 } else { span.size },
            flags,
            kind: section_kind,
            perm,
            // `.tbss` occupies no address space: its address range belongs to whatever follows
            // the TLS template.
            addressable: !(tls && nobits),
        });
    }
    info
}

// ---- dynamic segment ---------------------------------------------------------------------------

fn dynamic_entries(data: &[u8], span: Option<Span>) -> impl Iterator<Item = (u64, u64)> + '_ {
    let span = span.unwrap_or_default();
    let (entries, _) = read::records(data, span.off, span.size / 16, 16);
    entries.map(|e| (le64(e, 0), le64(e, 8))).take_while(|&(tag, _)| tag != DT_NULL)
}

fn parse_dynamic(b: &mut Builder<'_>, span: Option<Span>) -> Dynamic {
    let mut d = Dynamic { present: span.is_some(), ..Dynamic::default() };
    for (tag, value) in dynamic_entries(b.data, span) {
        match tag {
            DT_STRTAB => d.strtab = value,
            DT_STRSZ => d.strsz = value,
            DT_SYMTAB => d.symtab = value,
            DT_HASH => d.hash = value,
            DT_GNU_HASH => d.gnu_hash = value,
            DT_RELA => d.rela.va = value,
            DT_RELASZ => d.rela.size = value,
            DT_JMPREL => d.jmprel.va = value,
            DT_PLTRELSZ => d.jmprel.size = value,
            DT_RELR => d.relr.va = value,
            DT_RELRSZ => d.relr.size = value,
            DT_INIT => d.init = value,
            DT_FINI => d.fini = value,
            DT_INIT_ARRAY => d.init_array.va = value,
            DT_INIT_ARRAYSZ => d.init_array.size = value,
            DT_FINI_ARRAY => d.fini_array.va = value,
            DT_FINI_ARRAYSZ => d.fini_array.size = value,
            DT_PREINIT_ARRAY => d.preinit_array.va = value,
            DT_PREINIT_ARRAYSZ => d.preinit_array.size = value,
            DT_VERSYM => d.versym = value,
            DT_VERNEED => d.verneed = value,
            DT_VERNEEDNUM => d.verneednum = value,
            _ => {}
        }
    }
    if let Some(span) = span
        && read::slice(b.data, span.off, span.size).is_none()
    {
        b.warn(Table::Dynamic, "dynamic segment truncated", span.off);
    }
    d
}

/// String-table offsets of the `DT_NEEDED` entries, in order.
fn dynamic_needed(b: &Builder<'_>, span: Option<Span>) -> Vec<u64> {
    dynamic_entries(b.data, span).filter(|&(tag, _)| tag == DT_NEEDED).map(|(_, value)| value).collect()
}

/// Finds the dynamic symbol table. The dynamic segment gives its address but not its size, which
/// comes from the section header when one matches, else from the hash tables.
fn locate_dynsym(b: &mut Builder<'_>, d: &Dynamic, sections: &SectionInfo) -> SymTab {
    if !d.present || d.symtab == 0 {
        return sections.dynsym.map(|(_, tab)| tab).unwrap_or_default();
    }
    let (Some(sym_off), Some(str_off)) = (b.t.map.file_offset(d.symtab), b.t.map.file_offset(d.strtab))
    else {
        b.warn(Table::Dynamic, "dynamic symbol or string table is not file-backed", d.symtab);
        return SymTab::default();
    };
    let str_avail = b.t.map.tail(b.data, d.strtab).map_or(0, |t| t.len() as u64);
    let strs = Span { off: str_off, size: if d.strsz != 0 { d.strsz.min(str_avail) } else { str_avail } };
    let count = match sections.dynsym {
        Some((addr, tab)) if addr == d.symtab => Some(tab.count()),
        _ => None,
    }
    .or_else(|| sysv_hash_symbol_count(b, d.hash))
    .or_else(|| gnu_hash_symbol_count(b, d.gnu_hash))
    .or_else(|| {
        // No table says how many symbols there are; linkers put the strings right after them.
        d.strtab.checked_sub(d.symtab).map(|bytes| bytes / SYM_SIZE as u64)
    });
    let Some(count) = count else {
        b.warn(Table::Dynamic, "cannot size the dynamic symbol table", d.symtab);
        return SymTab::default();
    };
    let avail = b.t.map.tail(b.data, d.symtab).map_or(0, |t| t.len() as u64);
    SymTab { syms: Span { off: sym_off, size: count.saturating_mul(SYM_SIZE as u64).min(avail) }, strs }
}

fn sysv_hash_symbol_count(b: &Builder<'_>, hash: u64) -> Option<u64> {
    if hash == 0 {
        return None;
    }
    // nbucket, nchain: one chain entry per symbol.
    b.va_u32(hash.checked_add(4)?).map(u64::from)
}

fn gnu_hash_symbol_count(b: &Builder<'_>, hash: u64) -> Option<u64> {
    if hash == 0 {
        return None;
    }
    let table = b.t.map.tail(b.data, hash)?;
    let (nbuckets, symoffset, bloom_size) =
        (read::u32(table, 0)? as u64, read::u32(table, 4)? as u64, read::u32(table, 8)? as u64);
    let buckets = 16 + bloom_size * 8;
    let chains = buckets + nbuckets * 4;
    let (bucket_entries, clamped) = read::records(table, buckets, nbuckets, 4);
    if clamped {
        return None;
    }
    let last_chain_start = bucket_entries.map(|e| le32(e, 0) as u64).max().unwrap_or(0);
    if last_chain_start < symoffset {
        return Some(symoffset);
    }
    // The chain of the highest bucket ends at the entry with the low bit set: the last symbol.
    let mut index = last_chain_start;
    loop {
        let entry = read::u32(table, chains.checked_add((index - symoffset).checked_mul(4)?)?)?;
        if entry & 1 != 0 {
            return Some(index + 1);
        }
        index += 1;
    }
}

fn parse_versions(b: &mut Builder<'_>, d: &Dynamic, dynsym: SymTab) -> Versions {
    let mut versions = Versions::default();
    if d.versym == 0 || d.verneed == 0 {
        return versions;
    }
    versions.versym = b.t.map.file_offset(d.versym);
    let Some(table) = b.t.map.tail(b.data, d.verneed) else {
        b.warn(Table::Imports, "version requirements are not file-backed", d.verneed);
        return versions;
    };
    // Version indices are 15 bits, so a valid chain has fewer records than that; the cap also
    // bounds a chain whose `next` offsets are crafted to revisit records.
    let mut budget = 1u32 << 15;
    let mut need_off = 0u64;
    let name_at = |b: &mut Builder<'_>, off: u32| {
        b.cstr_in(dynsym.strs.off.saturating_add(off as u64), dynsym.strs.end())
    };
    for _ in 0..d.verneednum {
        let Some(need) = read::slice(table, need_off, 16) else {
            b.warn(Table::Imports, "invalid version-need chain", d.verneed.saturating_add(need_off));
            break;
        };
        let (count, file, aux, next) = (le16(need, 2), le32(need, 4), le32(need, 8), le32(need, 12));
        let library = name_at(b, file).unwrap_or(Name::EMPTY);
        let mut aux_off = need_off.saturating_add(aux as u64);
        for _ in 0..count {
            let Some(rec) = read::slice(table, aux_off, 16) else {
                b.warn(Table::Imports, "invalid version-need chain", d.verneed.saturating_add(aux_off));
                break;
            };
            if budget == 0 {
                b.warn(Table::Imports, "version-need chain too long", d.verneed);
                return versions;
            }
            budget -= 1;
            let (index, name, aux_next) = (le16(rec, 6) & 0x7fff, le32(rec, 8), le32(rec, 12));
            let version = name_at(b, name).unwrap_or(Name::EMPTY);
            versions.needs.push((index, library, version));
            if aux_next == 0 {
                break;
            }
            aux_off = aux_off.saturating_add(aux_next as u64);
        }
        if next == 0 {
            break;
        }
        need_off = need_off.saturating_add(next as u64);
    }
    versions.needs.sort_by_key(|&(index, _, _)| index);
    versions
}

impl Versions {
    /// Library and version an undefined dynamic symbol is required from.
    fn of_symbol(&self, data: &[u8], symbol: u64) -> Option<(Name, Name)> {
        let entry = read::u16(data, self.versym?.checked_add(symbol.checked_mul(2)?)?)? & 0x7fff;
        if entry < 2 {
            return None; // 0 local, 1 global: unversioned
        }
        let i = self.needs.binary_search_by_key(&entry, |&(index, _, _)| index).ok()?;
        self.needs.get(i).map(|&(_, library, version)| (library, version))
    }
}

// ---- relocations and imports -------------------------------------------------------------------

fn load_relocations(
    b: &mut Builder<'_>,
    d: &Dynamic,
    sections: &SectionInfo,
    dynsym: SymTab,
    versions: &Versions,
) {
    if d.present {
        for table in [d.rela, d.jmprel] {
            if table.size == 0 {
                continue;
            }
            match b.t.map.file_offset(table.va) {
                Some(off) => load_rela(b, Span { off, size: table.size }, dynsym, versions),
                None => b.warn(Table::Relocations, "relocation table is not file-backed", table.va),
            }
        }
        if d.relr.size != 0 {
            match b.t.map.file_offset(d.relr.va) {
                Some(off) => load_relr(b, Span { off, size: d.relr.size }),
                None => b.warn(Table::Relocations, "RELR table is not file-backed", d.relr.va),
            }
        }
    } else {
        // A static executable: its only run-time relocations are the IRELATIVE ones of `.rela.plt`.
        for &table in &sections.rela {
            load_rela(b, table, dynsym, versions);
        }
    }
}

fn load_rela(b: &mut Builder<'_>, table: Span, dynsym: SymTab, versions: &Versions) {
    let data = b.data;
    let (relocs, clamped) = read::records(data, table.off, table.size / RELA_SIZE as u64, RELA_SIZE);
    if clamped {
        b.warn(Table::Relocations, "relocation table truncated", table.off);
    }
    let is_arm64 = b.t.arch == Arch::Aarch64;
    let (r_rel, r_irel, r_abs64, r_glob, r_jmp, r_copy) = if is_arm64 {
        (
            R_AARCH64_RELATIVE,
            R_AARCH64_IRELATIVE,
            R_AARCH64_ABS64,
            R_AARCH64_GLOB_DAT,
            R_AARCH64_JUMP_SLOT,
            R_AARCH64_COPY,
        )
    } else {
        (
            R_X86_64_RELATIVE,
            R_X86_64_IRELATIVE,
            R_X86_64_64,
            R_X86_64_GLOB_DAT,
            R_X86_64_JUMP_SLOT,
            R_X86_64_COPY,
        )
    };
    for rela in relocs {
        let (slot, info, addend) = (le64(rela, 0), le64(rela, 8), le64(rela, 16));
        let (kind, symbol) = (info as u32, info >> 32);
        if kind == r_rel {
            b.t.pointer_slots.push(PointerSlot { slot, target: addend });
        } else if kind == r_irel {
            b.t.ifunc_slots.push(PointerSlot { slot, target: addend });
            if b.t.map.is_executable(addend) {
                b.hint(addend, 0, HintSource::IfuncResolver, HintFlags::NONE);
            }
        } else if kind == r_abs64 || kind == r_glob || kind == r_jmp || kind == r_copy {
            let sym = symbol
                .checked_mul(SYM_SIZE as u64)
                .filter(|&off| symbol != 0 && off < dynsym.syms.size)
                .and_then(|off| read::slice(data, dynsym.syms.off.checked_add(off)?, SYM_SIZE as u64));
            let Some(sym) = sym.map(Sym::parse) else {
                b.warn(
                    Table::Relocations,
                    "relocation names a symbol outside the dynamic symbol table",
                    slot,
                );
                continue;
            };
            symbol_relocation(
                b,
                kind == r_abs64,
                kind == r_copy,
                slot,
                addend,
                symbol,
                &sym,
                dynsym,
                versions,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn symbol_relocation(
    b: &mut Builder<'_>,
    is_abs64: bool,
    is_copy: bool,
    slot: u64,
    addend: u64,
    symbol: u64,
    sym: &Sym,
    dynsym: SymTab,
    versions: &Versions,
) {
    if sym.kind == STT_TLS {
        return;
    }
    if is_abs64 && sym.is_defined() {
        // A pointer to a symbol of this image. Another module could interpose it; like every
        // static tool we take the local definition.
        b.t.pointer_slots.push(PointerSlot { slot, target: sym.value.wrapping_add(addend) });
        return;
    }
    let Some(name) = b.cstr_in(dynsym.strs.off.saturating_add(sym.name as u64), dynsym.strs.end()) else {
        b.warn(Table::Imports, "import name outside the dynamic string table", slot);
        return;
    };
    let mut row = ImportRow::new(Name::EMPTY, name, slot);
    if is_abs64 {
        row.addend = addend as i64;
    }
    if let Some((library, version)) = versions.of_symbol(b.data, symbol) {
        row.library = library;
        row.version = version;
    }
    if sym.bind == STB_WEAK {
        row.flags |= IMPORT_WEAK;
    }
    if is_copy {
        row.flags |= IMPORT_COPY;
    } else if sym.is_defined() && sym.kind != STT_GNU_IFUNC {
        row.defined_at = sym.value;
    }
    b.t.imports.push(row);
}

/// `DT_RELR`: a compact list of addresses that hold relative pointers. The addend is the value
/// already stored at each address.
fn load_relr(b: &mut Builder<'_>, table: Span) {
    let (entries, clamped) = read::records(b.data, table.off, table.size / 8, 8);
    if clamped {
        b.warn(Table::Relocations, "RELR table truncated", table.off);
    }
    let mut next = 0u64;
    for entry in entries.map(|e| le64(e, 0)) {
        if entry & 1 == 0 {
            relr_slot(b, entry);
            next = entry.wrapping_add(8);
            continue;
        }
        // A bitmap: bit i (1..=63) marks the word at `next + 8 * (i - 1)`.
        let mut bits = entry >> 1;
        let mut slot = next;
        while bits != 0 {
            if bits & 1 != 0 {
                relr_slot(b, slot);
            }
            bits >>= 1;
            slot = slot.wrapping_add(8);
        }
        next = next.wrapping_add(63 * 8);
    }
}

fn relr_slot(b: &mut Builder<'_>, slot: u64) {
    match b.va_slice(slot, 8) {
        Some(bytes) => b.t.pointer_slots.push(PointerSlot { slot, target: le64(bytes, 0) }),
        None => b.warn(Table::Relocations, "RELR entry outside file-backed memory", slot),
    }
}

// ---- symbols and exports -----------------------------------------------------------------------

fn load_symbols(b: &mut Builder<'_>, tab: SymTab, source: SymbolSource) {
    let data = b.data;
    let (syms, clamped) = read::records(data, tab.syms.off, tab.count(), SYM_SIZE);
    if clamped {
        b.warn(Table::Symbols, "symbol table truncated", tab.syms.off);
    }
    b.t.symbols.reserve(syms.len());
    for rec in syms {
        let sym = Sym::parse(rec);
        if matches!(sym.shndx, SHN_UNDEF | SHN_ABS | SHN_COMMON) || sym.name == 0 {
            continue;
        }
        let kind = match sym.kind {
            STT_FUNC | STT_GNU_IFUNC => SymbolKind::Function,
            STT_OBJECT | STT_COMMON => SymbolKind::Object,
            STT_SECTION | STT_FILE => continue,
            _ => SymbolKind::Other,
        };
        let Some(name) = b.cstr_in(tab.strs.off.saturating_add(sym.name as u64), tab.strs.end()) else {
            b.warn(Table::Symbols, "symbol name outside its string table", tab.syms.off);
            continue;
        };
        let binding = match sym.bind {
            STB_GLOBAL | STB_GNU_UNIQUE => Binding::Global,
            STB_WEAK => Binding::Weak,
            _ => Binding::Local,
        };
        let row = SymbolRow { va: sym.value, size: sym.size, name, kind, binding, source };
        if sym.kind == STT_TLS {
            b.t.tls_symbols.push(row);
            continue;
        }
        // Default or protected visibility on a non-local dynamic symbol: other modules can bind it.
        if source == SymbolSource::ElfDynsym && binding != Binding::Local && matches!(sym.visibility, 0 | 3) {
            b.t.exports.push(ExportRow { name, forwarder: None, va: sym.value, ordinal: NO_INDEX, kind });
        }
        b.t.symbols.push(row);
    }
}

// ---- PLT stubs ---------------------------------------------------------------------------------

/// Finds the callable stub of each import in one PLT section.
///
/// Every PLT flavour (`.plt` of a lazy-binding image, `.plt.sec` of an IBT image, `.plt.got`, the
/// MPX `.plt.bnd`) has entries of 8 or 16 bytes, aligned to their size, that are
/// `[endbr64] [bnd] jmp qword ptr [rip + disp32]` followed by padding or by the lazy-binding
/// `push; jmp`. An entry is a stub exactly when its jump goes through the slot of an import.
/// Entries that fail either test (the PLT0 header, IBT `.plt` entries, IRELATIVE entries) are not
/// stubs.
fn scan_plt(b: &mut Builder<'_>, section: VaRange) {
    let Some(mapped) = b.t.map.tail(b.data, section.va) else { return };
    let len = usize::try_from(section.size).map_or(mapped.len(), |n| n.min(mapped.len()));
    let Some(bytes) = mapped.get(..len) else { return };
    if b.t.arch == Arch::Aarch64 {
        scan_plt_arm64(b, section.va, bytes);
        return;
    }
    const ENDBR64: [u8; 4] = [0xf3, 0x0f, 0x1e, 0xfa];
    for (index, entry) in bytes.chunks(8).enumerate() {
        let entry_off = index * 8;
        let mut at = entry_off;
        if entry.starts_with(&ENDBR64) {
            at += 4;
        }
        if bytes.get(at) == Some(&0xf2) {
            at += 1;
        }
        if bytes.get(at..at + 2) != Some(&[0xff, 0x25]) {
            continue;
        }
        let Some(disp) = read::u32(bytes, at as u64 + 2) else { continue };
        let next_insn = section.va.wrapping_add(at as u64 + 6);
        let slot = next_insn.wrapping_add(disp as i32 as u64);
        if let Some(import) = b.t.import_index_by_slot(slot) {
            b.stub(section.va.wrapping_add(entry_off as u64), import);
        }
    }
}

/// Scans an AArch64 ELF `.plt` for `[bti c]; adrp x16, page; ldr x17, [x16, #off]; add x16, ...; br x17` stubs.
fn scan_plt_arm64(b: &mut Builder<'_>, base: u64, bytes: &[u8]) {
    let mut off = 0usize;
    while off + 12 <= bytes.len() {
        let entry_va = base.wrapping_add(off as u64);
        let Some(w0) = read::u32(bytes, off as u64) else { break };
        // Optional BTI c (`0xd503245f`) prefix
        let adrp_off = if (w0 & 0xffff_ff3f) == 0xd503_241f { off + 4 } else { off };
        let Some(adrp) = read::u32(bytes, adrp_off as u64) else { break };
        if (adrp & 0x9f00_0000) == 0x9000_0000 {
            let reg = adrp & 0x1f;
            let adrp_va = base.wrapping_add(adrp_off as u64);
            let imm21 = (((adrp >> 5) & 0x7_ffff) << 2) | ((adrp >> 29) & 3);
            let page_delta = (((imm21 << 11) as i32) >> 11) as i64 * 4096;
            let page = (adrp_va & !0xfff).wrapping_add(page_delta as u64);
            if let Some(ldr) = read::u32(bytes, adrp_off as u64 + 4)
                && (ldr & 0xffc0_0000) == 0xf940_0000
                && ((ldr >> 5) & 0x1f) == reg
            {
                let slot = page.wrapping_add(u64::from((ldr >> 10) & 0xfff) * 8);
                if let Some(import) = b.t.import_index_by_slot(slot) {
                    b.stub(entry_va, import);
                    off = adrp_off + 12;
                    continue;
                }
            }
        }
        off += 4;
    }
}

// ---- entry points ------------------------------------------------------------------------------

fn load_entries(b: &mut Builder<'_>, entry: u64, d: &Dynamic, sections: &SectionInfo) {
    if b.t.map.is_executable(entry) {
        b.entry(entry, EntryKind::Main);
    }
    for (va, kind) in [(d.init, EntryKind::Init), (d.fini, EntryKind::Fini)] {
        if va != 0 && b.t.map.is_executable(va) {
            b.entry(va, kind);
        }
    }
    let pick = |dynamic: VaRange, section: Option<VaRange>| {
        if d.present && dynamic.size != 0 { dynamic } else { section.unwrap_or_default() }
    };
    let arrays = [
        (pick(d.preinit_array, sections.preinit_array), EntryKind::PreinitArray),
        (pick(d.init_array, sections.init_array), EntryKind::InitArray),
        (pick(d.fini_array, sections.fini_array), EntryKind::FiniArray),
    ];
    for (array, kind) in arrays {
        let mut va = array.va;
        for _ in 0..(array.size / 8).min(b.max_pointers()) {
            // Unreadable means the array left the image: no later element is readable either.
            let Some(target) = b.va_pointer(va) else {
                b.warn(Table::Entries, "initialiser array outside the image", va);
                break;
            };
            // 0 and -1 are the conventional "no function" fillers.
            if b.t.map.is_executable(target) {
                b.entry(target, kind);
            }
            va = va.wrapping_add(8);
        }
    }
}

// ---- unwind tables -----------------------------------------------------------------------------

fn load_eh_frame(b: &mut Builder<'_>, segments: &Segments, sections: &SectionInfo) {
    let hdr = segments.eh_frame_hdr.filter(|h| h.size != 0);
    // Without a section header the table's extent is unknown: it runs to its terminator.
    let (start, size, bounded) = match (sections.eh_frame, hdr) {
        (Some(section), _) => (section.va, section.size, true),
        (None, Some(hdr)) => match eh_frame::start_from_hdr(b, hdr.va) {
            Some(start) => (start, u64::MAX, false),
            None => {
                b.warn(Table::Unwind, "cannot locate .eh_frame from .eh_frame_hdr", hdr.va);
                return;
            }
        },
        (None, None) => return,
    };
    let Some(mapped) = b.t.map.tail(b.data, start) else {
        b.warn(Table::Unwind, ".eh_frame is not file-backed", start);
        return;
    };
    let table = mapped.get(..usize::try_from(size).unwrap_or(usize::MAX).min(mapped.len())).unwrap_or(mapped);
    let datarel = hdr.map_or(0, |h| h.va);
    let first = b.t.hints.len();
    eh_frame::parse(b, table, start, datarel, bounded);
    for hint in b.t.hints.get_mut(first..).unwrap_or(&mut []) {
        if sections.plt.iter().any(|plt| plt.contains(hint.start)) {
            hint.flags = hint.flags.union(HintFlags::STUBS);
        }
    }
}

// ---- debug pointers ----------------------------------------------------------------------------

fn load_debug(b: &mut Builder<'_>, segments: &Segments, sections: &SectionInfo) {
    let data = b.data;
    for notes in segments.notes.iter().chain(&sections.notes) {
        if b.t.debug.build_id.is_some() {
            break;
        }
        b.t.debug.build_id = find_build_id(data, *notes);
    }
    if let Some(link) = sections.debuglink
        && let Some(name) = b.cstr_in(link.off, link.end())
    {
        // The CRC follows the name, aligned to 4 bytes.
        let name_len = b.name_bytes(name).len() as u64;
        let crc_off = link.off.saturating_add((name_len + 1 + 3) & !3);
        match read::u32(data, crc_off).filter(|_| crc_off.saturating_add(4) <= link.end()) {
            Some(crc) => b.t.debug.debuglink = Some((name, crc)),
            None => b.warn(Table::Debug, ".gnu_debuglink truncated", link.off),
        }
    }
}

/// File range of the `NT_GNU_BUILD_ID` descriptor among the notes in `span`.
pub(crate) fn find_build_id(data: &[u8], span: Span) -> Option<(u64, u64)> {
    let notes = read::slice(data, span.off, span.size)?;
    let mut pos = 0u64;
    while let Some(note) = read::slice(notes, pos, 12) {
        let (namesz, descsz, kind) = (le32(note, 0) as u64, le32(note, 4) as u64, le32(note, 8));
        let name_off = pos + 12;
        let desc_off = name_off.checked_add((namesz + 3) & !3)?;
        let desc = read::slice(notes, desc_off, descsz)?;
        if kind == NT_GNU_BUILD_ID
            && read::slice(notes, name_off, namesz) == Some(b"GNU\0")
            && !desc.is_empty()
        {
            return Some((span.off + desc_off, descsz));
        }
        pos = desc_off.checked_add((descsz + 3) & !3)?;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn builder(data: &[u8], mappings: Vec<Mapping>) -> Builder<'_> {
        let mut b = Builder::new(data, Format::Elf, Arch::X86_64, Abi::SysV);
        b.set_mappings(mappings);
        b
    }

    fn map(va: u64, mem_size: u64, file_off: u64, file_size: u64, perm: Perm) -> Mapping {
        Mapping { va, mem_size, file_off, file_size, perm }
    }

    #[test]
    fn relro_splits_writable_mappings_only() {
        let rw = Perm::R.union(Perm::W);
        let raw = vec![map(0x1000, 0x1000, 0x1000, 0x1000, Perm::R), map(0x3d00, 0x1400, 0x2d00, 0x400, rw)];
        // RELRO 0x3d00..0x4000: the first 0x300 bytes of the data segment.
        let split = split_relro(raw.clone(), 0x3d00, 0x4000);
        let relro = Perm::R.union(Perm::RELRO);
        assert_eq!(
            split,
            [
                map(0x1000, 0x1000, 0x1000, 0x1000, Perm::R),
                map(0x3d00, 0x300, 0x2d00, 0x300, relro),
                map(0x4000, 0x1100, 0x3000, 0x100, rw),
            ]
        );
        // A range in the middle gives three pieces; file bytes and zero-fill stay where they were.
        let split = split_relro(raw.clone(), 0x3e00, 0x4200);
        assert_eq!(
            split[1..],
            [
                map(0x3d00, 0x100, 0x2d00, 0x100, rw),
                map(0x3e00, 0x400, 0x2e00, 0x300, relro),
                map(0x4200, 0xf00, 0x3200, 0, rw)
            ]
        );
        // Outside every writable mapping: nothing changes.
        assert_eq!(split_relro(raw.clone(), 0x1000, 0x2000), raw);
        assert_eq!(split_relro(raw.clone(), 0x8000, 0x9000), raw);
        assert_eq!(split_relro(raw.clone(), 0x4000, 0x4000), raw);
    }

    #[test]
    fn build_id_among_notes() {
        let mut notes = Vec::new();
        let mut note = |name: &[u8], kind: u32, desc: &[u8]| {
            notes.extend((name.len() as u32).to_le_bytes());
            notes.extend((desc.len() as u32).to_le_bytes());
            notes.extend(kind.to_le_bytes());
            notes.extend(name);
            notes.resize(notes.len().next_multiple_of(4), 0);
            notes.extend(desc);
            notes.resize(notes.len().next_multiple_of(4), 0);
        };
        note(b"GNU\0", 1, &[0; 16]); // ABI tag
        note(b"Go\0\0", 3, b"not gnu"); // same type, other owner
        note(b"GNU\0", 3, &[0xaa, 0xbb, 0xcc]);
        let span = Span { off: 0, size: notes.len() as u64 };
        let (off, len) = find_build_id(&notes, span).expect("build id");
        assert_eq!(&notes[off as usize..(off + len) as usize], [0xaa, 0xbb, 0xcc]);
        // Shifted in the file, truncated, and absent.
        let mut shifted = vec![0u8; 5];
        shifted.extend(&notes);
        assert_eq!(find_build_id(&shifted, Span { off: 5, size: notes.len() as u64 }), Some((off + 5, len)));
        assert_eq!(find_build_id(&notes, Span { off: 0, size: notes.len() as u64 - 4 }), None);
        assert_eq!(find_build_id(&notes, Span { off: 0, size: u64::MAX }), None);
        assert_eq!(find_build_id(&notes[..32], Span { off: 0, size: 32 }), None);
    }

    /// A PLT image at 0x1000 with imports whose slots are at 0x4000, 0x4008, ...
    fn plt_stubs(code: &[u8], slots: u64) -> Vec<(u64, u32)> {
        let mut b =
            builder(code, vec![map(0x1000, code.len() as u64, 0, code.len() as u64, Perm::R.union(Perm::X))]);
        for i in 0..slots {
            b.t.imports.push(ImportRow::new(Name::EMPTY, Name::EMPTY, 0x4000 + 8 * i));
        }
        b.index_import_slots();
        scan_plt(&mut b, VaRange { va: 0x1000, size: code.len() as u64 });
        b.t.import_stubs.clone()
    }

    /// `jmp [rip + disp]` reaching `slot` from an instruction that ends at `end`.
    fn jmp(end: u64, slot: u64) -> Vec<u8> {
        let mut insn = vec![0xff, 0x25];
        insn.extend((slot.wrapping_sub(end) as u32).to_le_bytes());
        insn
    }

    #[test]
    fn plt_flavours() {
        // Classic lazy PLT: PLT0 (push GOT+8; jmp [GOT+16]), then `jmp [slot]; push n; jmp PLT0`.
        let mut classic = vec![0xff, 0x35, 0, 0, 0, 0];
        classic.extend(jmp(0x100c, 0x3ff8));
        classic.extend([0x0f, 0x1f, 0x40, 0x00]);
        for i in 0..2u64 {
            classic.extend(jmp(0x1016 + 16 * i, 0x4000 + 8 * i));
            classic.extend([0x68, i as u8, 0, 0, 0, 0xe9, 0, 0, 0, 0]);
        }
        assert_eq!(plt_stubs(&classic, 2), [(0x1010, 0), (0x1020, 1)]);

        // IBT `.plt`: `endbr64; push n; bnd jmp PLT0`: nothing jumps through a slot.
        let ibt_lazy = [0xf3, 0x0f, 0x1e, 0xfa, 0x68, 0, 0, 0, 0, 0xf2, 0xe9, 0xe1, 0xff, 0xff, 0xff, 0x90];
        assert_eq!(plt_stubs(&ibt_lazy, 2), []);

        // IBT `.plt.sec`: `endbr64; bnd jmp [slot]; nop` and the form without `bnd`.
        let mut sec = vec![0xf3, 0x0f, 0x1e, 0xfa, 0xf2];
        sec.extend(jmp(0x100b, 0x4000));
        sec.extend([0x0f, 0x1f, 0x44, 0x00, 0x00]);
        sec.extend([0xf3, 0x0f, 0x1e, 0xfa]);
        sec.extend(jmp(0x101a, 0x4008));
        sec.extend([0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00]);
        assert_eq!(plt_stubs(&sec, 2), [(0x1000, 0), (0x1010, 1)]);

        // `.plt.got`: 8-byte entries `jmp [slot]; xchg ax, ax`.
        let mut got = jmp(0x1006, 0x4008);
        got.extend([0x66, 0x90]);
        got.extend(jmp(0x100e, 0x4000));
        got.extend([0x66, 0x90]);
        assert_eq!(plt_stubs(&got, 2), [(0x1000, 1), (0x1008, 0)]);

        // MPX `.plt.bnd`: `bnd jmp [slot]`.
        let mut bnd = vec![0xf2];
        bnd.extend(jmp(0x1007, 0x4000));
        bnd.push(0x90);
        assert_eq!(plt_stubs(&bnd, 1), [(0x1000, 0)]);

        // A jump through something that is not an import slot (an IRELATIVE entry), a jump that
        // is not at the start of an entry, and a truncated entry are not stubs.
        let mut other = jmp(0x1006, 0x4010);
        other.extend([0x66, 0x90, 0x90]);
        other.extend(jmp(0x100f, 0x4000));
        other.extend([0x90, 0xff, 0x25, 0x00]);
        assert_eq!(plt_stubs(&other, 2), []);
        assert_eq!(plt_stubs(&[], 1), []);
    }

    #[test]
    fn relr_addresses_and_bitmaps() {
        // Memory 0x1000..0x1400 backed by the file after the 4 RELR words.
        let mut data = Vec::new();
        // An address, a bitmap covering the next 63 words (bits 1 and 3 -> words 0 and 2), a
        // second bitmap for the 63 words after those (bit 1 -> word 63), a new address.
        for word in [0x1000u64, 0b1011, 0b11, 0x1300] {
            data.extend(word.to_le_bytes());
        }
        for i in 0..0x80u64 {
            data.extend((0x7000 + i).to_le_bytes());
        }
        let mut b = builder(&data, vec![map(0x1000, 0x400, 32, 0x400, Perm::R.union(Perm::W))]);
        load_relr(&mut b, Span { off: 0, size: 32 });
        let slots: Vec<_> = b.t.pointer_slots.iter().map(|p| (p.slot, p.target)).collect();
        let word = |slot: u64| (slot, 0x7000 + (slot - 0x1000) / 8);
        assert_eq!(slots, [word(0x1000), word(0x1008), word(0x1018), word(0x1008 + 63 * 8), word(0x1300)]);
        assert!(b.t.warnings.is_empty());

        // A table running past the file, and an entry outside file-backed memory.
        let mut b = builder(&data, vec![map(0x1000, 0x400, 32, 0x400, Perm::R)]);
        load_relr(&mut b, Span { off: (data.len() - 16) as u64, size: 64 });
        let warnings: Vec<_> = b.t.warnings.iter().map(|w| w.what).collect();
        assert_eq!(warnings, ["RELR table truncated", "RELR entry outside file-backed memory"]);
    }

    #[test]
    fn dynamic_symbol_count_from_hash_tables() {
        // GNU hash: nbuckets 2, symoffset 3, bloom size 1; buckets [3, 5]; chains for symbols
        // 3..=6 with the end-of-chain bit on 4 and 6.
        let mut data = Vec::new();
        for word in [2u32, 3, 1, 0] {
            data.extend(word.to_le_bytes());
        }
        data.extend(0u64.to_le_bytes());
        for word in [3u32, 5, 0x10, 0x11, 0x20, 0x21] {
            data.extend(word.to_le_bytes());
        }
        let len = data.len() as u64;
        let b = builder(&data, vec![map(0x1000, len, 0, len, Perm::R)]);
        assert_eq!(gnu_hash_symbol_count(&b, 0x1000), Some(7));
        assert_eq!(gnu_hash_symbol_count(&b, 0), None);
        assert_eq!(gnu_hash_symbol_count(&b, 0x5000), None);
        // All buckets empty: only the symbols below symoffset exist.
        let mut empty = data.clone();
        empty[24..32].fill(0);
        assert_eq!(
            gnu_hash_symbol_count(&builder(&empty, vec![map(0x1000, len, 0, len, Perm::R)]), 0x1000),
            Some(3)
        );
        // A chain without an end bit runs off the table.
        let mut endless = data.clone();
        endless[len as usize - 4] = 0x20;
        assert_eq!(
            gnu_hash_symbol_count(&builder(&endless, vec![map(0x1000, len, 0, len, Perm::R)]), 0x1000),
            None
        );
        // A bucket count larger than the table.
        let mut huge = data.clone();
        huge[..4].fill(0xff);
        assert_eq!(
            gnu_hash_symbol_count(&builder(&huge, vec![map(0x1000, len, 0, len, Perm::R)]), 0x1000),
            None
        );
        // SysV hash: nbucket, nchain.
        let sysv = [1u32.to_le_bytes(), 9u32.to_le_bytes()].concat();
        assert_eq!(
            sysv_hash_symbol_count(&builder(&sysv, vec![map(0x1000, 8, 0, 8, Perm::R)]), 0x1000),
            Some(9)
        );
    }

    #[test]
    fn version_need_chains() {
        // Strings: "\0libc.so.6\0GLIBC_2.2.5\0GLIBC_2.34\0libm.so.6\0GLIBC_2.29\0"
        let strings = b"\0libc.so.6\0GLIBC_2.2.5\0GLIBC_2.34\0libm.so.6\0GLIBC_2.29\0";
        let mut data = strings.to_vec();
        data.resize(0x80, 0);
        let need = |data: &mut Vec<u8>, count: u16, file: u32, next: u32| {
            for field in [1u16, count] {
                data.extend(field.to_le_bytes());
            }
            for field in [file, 16, next] {
                data.extend(field.to_le_bytes());
            }
        };
        let aux = |data: &mut Vec<u8>, index: u16, name: u32, next: u32| {
            data.extend(0u32.to_le_bytes());
            data.extend(0u16.to_le_bytes());
            data.extend(index.to_le_bytes());
            data.extend(name.to_le_bytes());
            data.extend(next.to_le_bytes());
        };
        need(&mut data, 2, 1, 48);
        aux(&mut data, 2, 11, 16);
        aux(&mut data, 0x8003, 23, 0); // hidden bit set on the index
        need(&mut data, 1, 34, 0);
        aux(&mut data, 4, 44, 0);
        // Version table: symbol 1 -> 2, symbol 2 -> 4, symbol 3 -> 1 (global), symbol 4 -> 0x8003.
        let versym = data.len() as u64;
        for entry in [0u16, 2, 4, 1, 0x8003] {
            data.extend(entry.to_le_bytes());
        }
        let len = data.len() as u64;
        let d = Dynamic { versym: 0x1000 + versym, verneed: 0x1080, verneednum: 2, ..Dynamic::default() };
        let dynsym = SymTab { syms: Span::default(), strs: Span { off: 0, size: strings.len() as u64 } };
        let mut b = builder(&data, vec![map(0x1000, len, 0, len, Perm::R)]);
        let versions = parse_versions(&mut b, &d, dynsym);
        assert!(b.t.warnings.is_empty(), "{:?}", b.t.warnings);
        let of = |symbol: u64| {
            versions.of_symbol(&data, symbol).map(|(library, version)| {
                let text = |name| String::from_utf8_lossy(b.name_bytes(name)).into_owned();
                (text(library), text(version))
            })
        };
        let pair = |library: &str, version: &str| Some((library.to_string(), version.to_string()));
        assert_eq!(of(1), pair("libc.so.6", "GLIBC_2.2.5"));
        assert_eq!(of(2), pair("libm.so.6", "GLIBC_2.29"));
        assert_eq!(of(3), None, "index 1 is the unversioned global");
        assert_eq!(of(4), pair("libc.so.6", "GLIBC_2.34"));
        assert_eq!(of(0), None);
        assert_eq!(of(5), None, "past the version table");

        // A chain whose links leave the table: what was read before the break is kept.
        let mut broken = data.clone();
        broken[0x80 + 12..0x80 + 16].copy_from_slice(&0x7000u32.to_le_bytes());
        let mut b = builder(&broken, vec![map(0x1000, len, 0, len, Perm::R)]);
        let versions = parse_versions(&mut b, &d, dynsym);
        assert_eq!(b.t.warnings.iter().map(|w| w.what).collect::<Vec<_>>(), ["invalid version-need chain"]);
        assert_eq!(versions.needs.len(), 2);
    }
}
