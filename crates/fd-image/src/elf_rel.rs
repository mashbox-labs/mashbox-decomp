//! ELF64 x86-64 little-endian relocatable object (`ET_REL`) loader, including Linux `.ko` kernel
//! modules and plain `.o` object files.
//!
//! Relocatable objects have no program headers and every `SHF_ALLOC` section starts at address 0.
//! This loader assigns deterministic, page-aligned synthetic virtual addresses starting at
//! [`BASE_VA`], materialises the file-backed `SHF_ALLOC` sections into a single contiguous buffer,
//! synthesises `.got`, `.plt`, `.extern`, and `.common` regions for external/common symbols,
//! applies `SHT_RELA` relocations into the copied bytes, and populates the standard [`Builder`]
//! tables so every downstream stage (`fd-discover`, `fd-x86`, `fd-pipeline`) treats the module
//! identically to a linked ELF image.

use std::collections::HashMap;

use crate::build::{Builder, IMPORT_COPY, IMPORT_WEAK, ImportRow, Name, SectionRow, SymbolRow};
use crate::eh_frame;
use crate::elf::{Span, find_build_id};
use crate::read::{self, le16, le32, le64};
use crate::types::*;

const SHDR_SIZE: usize = 64;
const SYM_SIZE: usize = 24;
const RELA_SIZE: usize = 24;

/// Synthetic load base: 256 MiB.
///
/// Keeping all synthetic virtual addresses inside `[0x1000_0000, 0x7fff_ffff]` ensures that
/// 32-bit unsigned (`R_X86_64_32`), 32-bit signed (`R_X86_64_32S`, used by Linux `-mcmodel=kernel`
/// code), and 32-bit PC-relative (`R_X86_64_PC32` / `R_X86_64_PLT32` / `GOTPCREL*`) relocations
/// all fit without sign-extension or range overflow.
const BASE_VA: u64 = 0x1000_0000;
const PAGE_SIZE: u64 = 0x1000;
const MAX_SECTION_ALIGN: u64 = 1 << 20;
const EXTERN_DEFAULT_SLOT: u64 = 64;
const MAX_EXTERN_SLOT: u64 = 4096;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_RELA: u32 = 4;
const SHT_NOTE: u32 = 7;
const SHT_NOBITS: u32 = 8;
const SHT_INIT_ARRAY: u32 = 14;
const SHT_FINI_ARRAY: u32 = 15;
const SHT_PREINIT_ARRAY: u32 = 16;
const SHT_SYMTAB_SHNDX: u32 = 18;

const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const SHF_TLS: u64 = 0x400;

const SHN_UNDEF: u32 = 0;
const SHN_ABS: u32 = 0xfff1;
const SHN_COMMON: u32 = 0xfff2;
const SHN_XINDEX: u32 = 0xffff;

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

const R_X86_64_NONE: u32 = 0;
const R_X86_64_64: u32 = 1;
const R_X86_64_PC32: u32 = 2;
const R_X86_64_PLT32: u32 = 4;
const R_X86_64_GOTPCREL: u32 = 9;
const R_X86_64_32: u32 = 10;
const R_X86_64_32S: u32 = 11;
const R_X86_64_16: u32 = 12;
const R_X86_64_PC16: u32 = 13;
const R_X86_64_8: u32 = 14;
const R_X86_64_PC8: u32 = 15;
const R_X86_64_PC64: u32 = 24;
const R_X86_64_GOTPCRELX: u32 = 41;
const R_X86_64_REX_GOTPCRELX: u32 = 42;

struct RawSection {
    name: Name,
    kind: u32,
    flags: u64,
    file_off: u64,
    size: u64,
    link: u32,
    align: u64,
}

#[derive(Clone, Copy)]
struct AllocSection {
    va: u64,
    size: u64,
    buf_off: u64,
    buf_len: u64,
    is_nobits: bool,
    is_exec: bool,
}

struct RawSym {
    name_off: u32,
    kind: u8,
    bind: u8,
    shndx: u32,
    value: u64,
    size: u64,
}

struct RelaTable {
    target_sec: usize,
    span: Span,
}

#[derive(Default)]
struct SymUsage {
    /// Needs an executable PLT stub + GOT slot (external callable symbol).
    needs_plt: bool,
    /// Needs a GOT slot (GOTPCREL* reference, or backing a PLT stub).
    needs_got: bool,
    /// Needs an `.extern` data address (undefined symbol referenced directly without PLT).
    needs_extern: bool,
}

fn align_up(value: u64, align: u64) -> Option<u64> {
    let a = if align <= 1 {
        1
    } else if align.is_power_of_two() {
        align
    } else {
        align.next_power_of_two()
    };
    let mask = a - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

pub(crate) fn load<'d>(data: &'d [u8], header: &'d [u8]) -> Result<Builder<'d>, LoadError> {
    let mut b = Builder::new(data, Format::Elf, Arch::X86_64, Abi::SysV);
    b.t.is_relocatable_object = true;
    b.t.image_base = BASE_VA;

    let (shoff, shentsize) = (le64(header, 40), le16(header, 58) as usize);
    if shoff == 0 {
        return Err(LoadError::Malformed { what: "ET_REL object has no section headers", at: 40 });
    }
    if shentsize < SHDR_SIZE {
        return Err(LoadError::Malformed { what: "section header entries are too small", at: 58 });
    }
    let first = read::slice(data, shoff, SHDR_SIZE as u64)
        .ok_or(LoadError::Malformed { what: "section header table outside the file", at: shoff })?;
    let shnum = match le16(header, 60) {
        0 => le64(first, 32),
        n => n as u64,
    };
    let shstrndx = match le16(header, 62) {
        0xffff => le32(first, 40) as u64,
        n => n as u64,
    };
    let (shdr_iter, clamped) = read::records(data, shoff, shnum, shentsize);
    if clamped {
        b.warn(Table::Sections, "section header table truncated", shoff);
    }
    let shdrs_raw: Vec<&[u8]> = shdr_iter.collect();
    if shdrs_raw.len() <= 1 {
        return Err(LoadError::Malformed { what: "ET_REL object has no sections", at: shoff });
    }

    let span_of = |sh: &[u8]| Span { off: le64(sh, 24), size: le64(sh, 32) };
    let shstr = shdrs_raw.get(shstrndx as usize).map(|sh| span_of(sh)).unwrap_or_default();

    let mut sections: Vec<RawSection> = Vec::with_capacity(shdrs_raw.len());
    let mut symtab_idx: Option<usize> = None;
    let mut symtab_shndx_span: Option<Span> = None;
    let mut rela_tables: Vec<RelaTable> = Vec::new();
    let mut modinfo_span: Option<Span> = None;
    let mut debuglink_span: Option<Span> = None;
    let mut note_spans: Vec<Span> = Vec::new();
    let mut eh_frame_sec: Option<usize> = None;
    let mut init_array_sec: Option<usize> = None;
    let mut fini_array_sec: Option<usize> = None;
    let mut preinit_array_sec: Option<usize> = None;

    for (idx, sh) in shdrs_raw.iter().enumerate() {
        let name_off = le32(sh, 0) as u64;
        let kind = le32(sh, 4);
        let flags = le64(sh, 8);
        let file_off = le64(sh, 24);
        let size = le64(sh, 32);
        let link = le32(sh, 40);
        let info = le32(sh, 44);
        let align = le64(sh, 48);
        let name = if idx == 0 {
            Name::EMPTY
        } else {
            b.cstr_in(shstr.off.saturating_add(name_off), shstr.end()).unwrap_or(Name::EMPTY)
        };
        if idx > 0 {
            match kind {
                SHT_SYMTAB => symtab_idx = Some(idx),
                SHT_SYMTAB_SHNDX => symtab_shndx_span = Some(Span { off: file_off, size }),
                SHT_RELA => rela_tables
                    .push(RelaTable { target_sec: info as usize, span: Span { off: file_off, size } }),
                SHT_NOTE => note_spans.push(Span { off: file_off, size }),
                SHT_INIT_ARRAY if flags & SHF_ALLOC != 0 => init_array_sec = Some(idx),
                SHT_FINI_ARRAY if flags & SHF_ALLOC != 0 => fini_array_sec = Some(idx),
                SHT_PREINIT_ARRAY if flags & SHF_ALLOC != 0 => preinit_array_sec = Some(idx),
                _ => {}
            }
            match b.name_bytes(name) {
                b".modinfo" => modinfo_span = Some(Span { off: file_off, size }),
                b".gnu_debuglink" => debuglink_span = Some(Span { off: file_off, size }),
                b".eh_frame" if flags & SHF_ALLOC != 0 && kind != SHT_NOBITS => eh_frame_sec = Some(idx),
                _ => {}
            }
        }
        sections.push(RawSection { name, kind, flags, file_off, size, link, align });
    }

    // Parse `.symtab` once so section layout (SHN_COMMON), relocation pre-scan, relocation
    // application, and symbol registration share the same resolved records.
    let (syms, strtab_span) = match symtab_idx {
        Some(idx) => {
            let sym_sec = &sections[idx];
            let strs = sections
                .get(sym_sec.link as usize)
                .map(|s| Span { off: s.file_off, size: s.size })
                .unwrap_or_default();
            let parsed =
                parse_symtab(&mut b, Span { off: sym_sec.file_off, size: sym_sec.size }, symtab_shndx_span);
            (parsed, strs)
        }
        None => (Vec::new(), Span::default()),
    };

    // ---- Step 1: assign synthetic VAs and copy SHF_ALLOC file-backed sections -----------------

    let mut alloc: Vec<Option<AllocSection>> = vec![None; sections.len()];
    let mut mapped = Vec::<u8>::new();
    let mut raw_mappings = Vec::<Mapping>::new();
    let mut next_va = BASE_VA;

    // Estimate backing buffer size bounded by the file size to avoid repeated reallocations.
    let est_bytes: usize = sections
        .iter()
        .skip(1)
        .filter(|s| s.flags & SHF_ALLOC != 0 && s.kind != SHT_NOBITS && s.flags & SHF_TLS == 0)
        .map(|s| usize::try_from(s.size).unwrap_or(0).min(data.len()))
        .fold(0usize, |acc, n| acc.saturating_add(n))
        .min(data.len());
    mapped.reserve(est_bytes);

    for (idx, sec) in sections.iter().enumerate().skip(1) {
        if sec.flags & SHF_ALLOC == 0 {
            continue;
        }
        let nobits = sec.kind == SHT_NOBITS;
        let tls = sec.flags & SHF_TLS != 0;
        let executable = sec.flags & SHF_EXECINSTR != 0;
        let perm = section_perm(sec.flags);
        let section_kind = classify_section(sec.kind, sec.flags);

        if tls && nobits {
            b.t.sections.push(SectionRow {
                name: sec.name,
                segment: Name::EMPTY,
                va: next_va,
                size: sec.size,
                file_off: sec.file_off,
                file_size: 0,
                flags: sec.flags,
                kind: section_kind,
                perm,
                addressable: false,
            });
            continue;
        }

        let align = sec.align.clamp(PAGE_SIZE, MAX_SECTION_ALIGN);
        let Some(va) = align_up(next_va, align) else {
            b.warn(Table::Sections, "synthetic address space exhausted", sec.file_off);
            break;
        };
        let Some(end_va) = va.checked_add(sec.size) else {
            b.warn(Table::Sections, "section size overflows synthetic address space", sec.file_off);
            continue;
        };

        let (buf_off, buf_len) = if nobits || sec.size == 0 {
            (0, 0)
        } else {
            let off = mapped.len() as u64;
            let avail = usize::try_from(sec.file_off).ok().and_then(|start| data.get(start..)).unwrap_or(&[]);
            let want = usize::try_from(sec.size).unwrap_or(usize::MAX).min(avail.len());
            if (want as u64) < sec.size {
                b.warn(Table::Sections, "allocated section truncated in file", sec.file_off);
            }
            mapped.extend_from_slice(&avail[..want]);
            (off, want as u64)
        };

        alloc[idx] = Some(AllocSection {
            va,
            size: sec.size,
            buf_off,
            buf_len,
            is_nobits: nobits,
            is_exec: executable,
        });

        b.t.sections.push(SectionRow {
            name: sec.name,
            segment: Name::EMPTY,
            va,
            size: sec.size,
            file_off: sec.file_off,
            file_size: if nobits { 0 } else { buf_len },
            flags: sec.flags,
            kind: section_kind,
            perm,
            addressable: true,
        });

        if sec.size > 0 {
            raw_mappings.push(Mapping {
                va,
                mem_size: sec.size,
                file_off: buf_off,
                file_size: if nobits { 0 } else { buf_len },
                perm,
            });
            next_va = align_up(end_va, PAGE_SIZE).unwrap_or(end_va);
        }
    }

    if raw_mappings.is_empty() {
        return Err(LoadError::Malformed { what: "ET_REL object has no allocated sections", at: shoff });
    }

    // ---- Step 2: lay out SHN_COMMON symbols into a synthetic `.common` BSS mapping ------------

    let mut common_vas: HashMap<usize, u64> = HashMap::new();
    let mut common_size: u64 = 0;
    let common_base = align_up(next_va, PAGE_SIZE).unwrap_or(next_va);
    for (sym_idx, sym) in syms.iter().enumerate() {
        if sym.shndx != SHN_COMMON {
            continue;
        }
        // In ET_REL, `st_value` of a COMMON symbol is its required alignment.
        let align = sym.value.clamp(1, MAX_SECTION_ALIGN);
        let size = sym.size.max(1);
        let Some(off) = align_up(common_size, align) else { continue };
        let Some(end) = off.checked_add(size) else { continue };
        let Some(va) = common_base.checked_add(off) else { continue };
        common_vas.insert(sym_idx, va);
        common_size = end;
    }
    if common_size > 0 {
        let perm = Perm::R.union(Perm::W);
        let common_name = b.arena_name(".common");
        b.t.sections.push(SectionRow {
            name: common_name,
            segment: Name::EMPTY,
            va: common_base,
            size: common_size,
            file_off: 0,
            file_size: 0,
            flags: SHF_ALLOC | SHF_WRITE,
            kind: SectionKind::Bss,
            perm,
            addressable: true,
        });
        raw_mappings.push(Mapping {
            va: common_base,
            mem_size: common_size,
            file_off: 0,
            file_size: 0,
            perm,
        });
        next_va = align_up(common_base.saturating_add(common_size), PAGE_SIZE)
            .unwrap_or_else(|| common_base.saturating_add(common_size));
    }

    // ---- Step 3: pre-scan SHF_ALLOC relocations to size synthetic `.got`, `.plt`, `.extern` ---

    // Keep only relocation tables targeting file-backed SHF_ALLOC sections.
    let active_relas: Vec<RelaTable> = rela_tables
        .into_iter()
        .filter(|r| alloc.get(r.target_sec).and_then(|s| *s).is_some_and(|s| !s.is_nobits && s.buf_len > 0))
        .collect();

    let mut usage: HashMap<usize, SymUsage> = HashMap::new();
    let mut usage_order: Vec<usize> = Vec::new();
    for rela_tab in &active_relas {
        let Some(target) = alloc[rela_tab.target_sec] else { continue };
        let (records, clamped) =
            read::records(data, rela_tab.span.off, rela_tab.span.size / RELA_SIZE as u64, RELA_SIZE);
        if clamped {
            b.warn(Table::Relocations, "relocation table truncated", rela_tab.span.off);
        }
        for rec in records {
            let r_offset = le64(rec, 0);
            let r_info = le64(rec, 8);
            let r_type = r_info as u32;
            let sym_idx = (r_info >> 32) as usize;
            let Some(sym) = syms.get(sym_idx) else { continue };
            if r_type == R_X86_64_NONE {
                continue;
            }
            let is_got = matches!(r_type, R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX);
            if sym.shndx == SHN_UNDEF {
                if sym_idx == 0 {
                    continue;
                }
                let entry = usage.entry(sym_idx).or_insert_with(|| {
                    usage_order.push(sym_idx);
                    SymUsage::default()
                });
                if is_got {
                    entry.needs_got = true;
                }
                let is_direct_call_or_jmp = target.is_exec
                    && r_offset >= 1
                    && r_offset < target.buf_len
                    && matches!(mapped.get((target.buf_off + r_offset - 1) as usize), Some(0xe8 | 0xe9));
                if r_type == R_X86_64_PLT32
                    || sym.kind == STT_FUNC
                    || (r_type == R_X86_64_PC32 && is_direct_call_or_jmp)
                {
                    entry.needs_plt = true;
                    entry.needs_got = true;
                } else if !is_got {
                    entry.needs_extern = true;
                }
            } else if is_got {
                let entry = usage.entry(sym_idx).or_insert_with(|| {
                    usage_order.push(sym_idx);
                    SymUsage::default()
                });
                entry.needs_got = true;
            }
        }
    }

    // ---- Step 4: lay out synthetic `.got`, `.plt`, and `.extern` ------------------------------

    let mut sym_got_va: HashMap<usize, u64> = HashMap::new();
    let mut sym_plt_va: HashMap<usize, u64> = HashMap::new();
    let mut sym_extern_va: HashMap<usize, u64> = HashMap::new();
    let mut sym_import_idx: HashMap<usize, u32> = HashMap::new();

    // 4a. `.got`
    let got_syms: Vec<usize> =
        usage_order.iter().copied().filter(|idx| usage.get(idx).is_some_and(|u| u.needs_got)).collect();
    let got_va = align_up(next_va, PAGE_SIZE).unwrap_or(next_va);
    if !got_syms.is_empty() {
        let got_size = (got_syms.len() as u64).saturating_mul(8);
        let got_buf_off = mapped.len() as u64;
        mapped.resize(mapped.len() + got_size as usize, 0);
        for (slot_i, &sym_idx) in got_syms.iter().enumerate() {
            let slot_va = got_va + (slot_i as u64) * 8;
            sym_got_va.insert(sym_idx, slot_va);
            let sym = &syms[sym_idx];
            if sym.shndx == SHN_UNDEF {
                let name = sym_name(&mut b, sym, strtab_span);
                let mut row = ImportRow::new(Name::EMPTY, name, slot_va);
                if sym.bind == STB_WEAK {
                    row.flags |= IMPORT_WEAK;
                }
                let imp_idx = b.t.imports.len() as u32;
                b.t.imports.push(row);
                sym_import_idx.insert(sym_idx, imp_idx);
            } else if let Some(target_va) = resolve_defined_sym(sym_idx, sym, &alloc, &common_vas) {
                let off = (got_buf_off + (slot_i as u64) * 8) as usize;
                mapped[off..off + 8].copy_from_slice(&target_va.to_le_bytes());
                b.t.pointer_slots.push(PointerSlot { slot: slot_va, target: target_va });
            }
        }
        let perm = Perm::R.union(Perm::RELRO);
        let got_name = b.arena_name(".got");
        b.t.sections.push(SectionRow {
            name: got_name,
            segment: Name::EMPTY,
            va: got_va,
            size: got_size,
            file_off: 0,
            file_size: got_size,
            flags: SHF_ALLOC | SHF_WRITE,
            kind: SectionKind::Data,
            perm,
            addressable: true,
        });
        raw_mappings.push(Mapping {
            va: got_va,
            mem_size: got_size,
            file_off: got_buf_off,
            file_size: got_size,
            perm,
        });
        next_va = align_up(got_va.saturating_add(got_size), PAGE_SIZE)
            .unwrap_or_else(|| got_va.saturating_add(got_size));
    }

    // 4b. `.plt` (8-byte stubs: `ff 25 <disp32>; 66 90`)
    let plt_syms: Vec<usize> =
        usage_order.iter().copied().filter(|idx| usage.get(idx).is_some_and(|u| u.needs_plt)).collect();
    if !plt_syms.is_empty() {
        let plt_va = align_up(next_va, PAGE_SIZE).unwrap_or(next_va);
        let plt_size = (plt_syms.len() as u64).saturating_mul(8);
        let plt_buf_off = mapped.len() as u64;
        mapped.reserve(plt_size as usize);
        for (stub_i, &sym_idx) in plt_syms.iter().enumerate() {
            let stub_va = plt_va + (stub_i as u64) * 8;
            let slot_va = sym_got_va[&sym_idx];
            let disp = slot_va.wrapping_sub(stub_va.wrapping_add(6)) as i32;
            let disp_bytes = disp.to_le_bytes();
            mapped.extend_from_slice(&[
                0xff,
                0x25,
                disp_bytes[0],
                disp_bytes[1],
                disp_bytes[2],
                disp_bytes[3],
                0x66,
                0x90,
            ]);
            sym_plt_va.insert(sym_idx, stub_va);
            if let Some(&imp_idx) = sym_import_idx.get(&sym_idx) {
                b.stub(stub_va, imp_idx);
            }
        }
        let perm = Perm::R.union(Perm::X);
        let plt_name = b.arena_name(".plt");
        b.t.sections.push(SectionRow {
            name: plt_name,
            segment: Name::EMPTY,
            va: plt_va,
            size: plt_size,
            file_off: 0,
            file_size: plt_size,
            flags: SHF_ALLOC | SHF_EXECINSTR,
            kind: SectionKind::Code,
            perm,
            addressable: true,
        });
        raw_mappings.push(Mapping {
            va: plt_va,
            mem_size: plt_size,
            file_off: plt_buf_off,
            file_size: plt_size,
            perm,
        });
        next_va = align_up(plt_va.saturating_add(plt_size), PAGE_SIZE)
            .unwrap_or_else(|| plt_va.saturating_add(plt_size));
    }

    // 4c. `.extern` (synthetic BSS slots for undefined non-callable external objects)
    let extern_syms: Vec<usize> = usage_order
        .iter()
        .copied()
        .filter(|idx| usage.get(idx).is_some_and(|u| u.needs_extern && !u.needs_plt))
        .collect();
    if !extern_syms.is_empty() {
        let extern_va = align_up(next_va, PAGE_SIZE).unwrap_or(next_va);
        let mut cur_off = 0u64;
        for &sym_idx in &extern_syms {
            let sym = &syms[sym_idx];
            let slot_size = if sym.size == 0 {
                EXTERN_DEFAULT_SLOT
            } else {
                sym.size.clamp(8, MAX_EXTERN_SLOT).next_multiple_of(8)
            };
            let Some(va) = extern_va.checked_add(cur_off) else { break };
            cur_off = cur_off.saturating_add(slot_size);
            sym_extern_va.insert(sym_idx, va);
            let name = sym_name(&mut b, sym, strtab_span);
            if !name.is_empty() {
                b.t.symbols.push(SymbolRow {
                    va,
                    size: slot_size,
                    name,
                    kind: SymbolKind::Object,
                    binding: binding_of(sym.bind),
                    source: SymbolSource::ElfSymtab,
                });
                if !sym_import_idx.contains_key(&sym_idx) {
                    let mut row = ImportRow::new(Name::EMPTY, name, va);
                    row.flags |= IMPORT_COPY;
                    if sym.bind == STB_WEAK {
                        row.flags |= IMPORT_WEAK;
                    }
                    b.t.imports.push(row);
                }
            }
        }
        if cur_off > 0 {
            let perm = Perm::R.union(Perm::W);
            let ext_name = b.arena_name(".extern");
            b.t.sections.push(SectionRow {
                name: ext_name,
                segment: Name::EMPTY,
                va: extern_va,
                size: cur_off,
                file_off: 0,
                file_size: 0,
                flags: SHF_ALLOC | SHF_WRITE,
                kind: SectionKind::Bss,
                perm,
                addressable: true,
            });
            raw_mappings.push(Mapping { va: extern_va, mem_size: cur_off, file_off: 0, file_size: 0, perm });
        }
    }

    // ---- Step 5: apply SHT_RELA relocations into `mapped` -------------------------------------

    for rela_tab in &active_relas {
        let Some(target) = alloc[rela_tab.target_sec] else { continue };
        let (records, _) =
            read::records(data, rela_tab.span.off, rela_tab.span.size / RELA_SIZE as u64, RELA_SIZE);
        for rec in records {
            let r_offset = le64(rec, 0);
            let r_info = le64(rec, 8);
            let r_addend = le64(rec, 16) as i64;
            let r_type = r_info as u32;
            let sym_idx = (r_info >> 32) as usize;
            if r_type == R_X86_64_NONE {
                continue;
            }
            let Some(sym) = syms.get(sym_idx) else {
                b.warn(Table::Relocations, "relocation references symbol outside .symtab", r_offset);
                continue;
            };
            let patch_va = target.va.wrapping_add(r_offset);
            let Some(patch_buf_off) =
                target.buf_off.checked_add(r_offset).and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };

            // Lower Linux kernel return thunk (`jmp __x86_return_thunk`) and retpoline thunks
            // (`call/jmp __x86_indirect_thunk_<reg>`) the way the Linux kernel module loader does.
            if target.is_exec
                && sym.shndx == SHN_UNDEF
                && matches!(r_type, R_X86_64_PLT32 | R_X86_64_PC32)
                && r_addend == -4
                && r_offset >= 1
                && r_offset.saturating_add(4) <= target.buf_len
                && let Some(sym_bytes) = sym_name_bytes(data, sym, strtab_span)
                && try_patch_kernel_thunk(&mut mapped, patch_buf_off, sym_bytes)
            {
                continue;
            }

            let is_got = matches!(r_type, R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX);
            let resolved = if is_got {
                sym_got_va.get(&sym_idx).copied()
            } else if sym.shndx == SHN_UNDEF {
                sym_plt_va
                    .get(&sym_idx)
                    .or_else(|| sym_extern_va.get(&sym_idx))
                    .or_else(|| sym_got_va.get(&sym_idx))
                    .copied()
            } else {
                resolve_defined_sym(sym_idx, sym, &alloc, &common_vas)
            };
            let Some(s_va) = resolved else {
                // Relocation targeting a non-allocated section (e.g. discarded metadata): skip cleanly.
                continue;
            };

            let a = r_addend as u64;
            match r_type {
                R_X86_64_64 => {
                    let val = s_va.wrapping_add(a);
                    if write_bytes(&mut mapped, target, r_offset, &val.to_le_bytes()) {
                        b.t.pointer_slots.push(PointerSlot { slot: patch_va, target: val });
                    }
                }
                R_X86_64_PC32
                | R_X86_64_PLT32
                | R_X86_64_GOTPCREL
                | R_X86_64_GOTPCRELX
                | R_X86_64_REX_GOTPCRELX => {
                    let val = s_va.wrapping_add(a).wrapping_sub(patch_va) as u32;
                    write_bytes(&mut mapped, target, r_offset, &val.to_le_bytes());
                }
                R_X86_64_32 => {
                    let full = s_va.wrapping_add(a);
                    let val = full as u32;
                    if write_bytes(&mut mapped, target, r_offset, &val.to_le_bytes()) && target.is_exec {
                        b.t.pointer_slots.push(PointerSlot { slot: patch_va, target: full });
                    }
                }
                R_X86_64_32S => {
                    let full = s_va.wrapping_add(a);
                    let val = (full as i64 as i32) as u32;
                    if write_bytes(&mut mapped, target, r_offset, &val.to_le_bytes()) && target.is_exec {
                        b.t.pointer_slots.push(PointerSlot { slot: patch_va, target: full });
                    }
                }
                R_X86_64_PC64 => {
                    let val = s_va.wrapping_add(a).wrapping_sub(patch_va);
                    write_bytes(&mut mapped, target, r_offset, &val.to_le_bytes());
                }
                R_X86_64_16 => {
                    let val = s_va.wrapping_add(a) as u16;
                    write_bytes(&mut mapped, target, r_offset, &val.to_le_bytes());
                }
                R_X86_64_PC16 => {
                    let val = s_va.wrapping_add(a).wrapping_sub(patch_va) as u16;
                    write_bytes(&mut mapped, target, r_offset, &val.to_le_bytes());
                }
                R_X86_64_8 => {
                    let val = s_va.wrapping_add(a) as u8;
                    write_bytes(&mut mapped, target, r_offset, &[val]);
                }
                R_X86_64_PC8 => {
                    let val = s_va.wrapping_add(a).wrapping_sub(patch_va) as u8;
                    write_bytes(&mut mapped, target, r_offset, &[val]);
                }
                _ => {
                    b.warn(Table::Relocations, "unsupported relocation type in ET_REL", patch_va);
                }
            }
        }
    }

    // Install mappings and relocated buffer before registering symbols, entries, and unwind info.
    b.t.mapped = Some(mapped);
    b.set_mappings(raw_mappings);
    b.sort_pointer_slots();
    b.index_import_slots();

    // ---- Step 6: register defined symbols and kernel entry points -----------------------------

    let mut init_entry: Option<u64> = None;
    let mut fini_entry: Option<u64> = None;

    b.t.symbols.reserve(syms.len());
    for (sym_idx, sym) in syms.iter().enumerate() {
        if sym.name_off == 0 || matches!(sym.shndx, SHN_UNDEF | SHN_ABS) {
            continue;
        }
        if matches!(sym.kind, STT_SECTION | STT_FILE) {
            continue;
        }
        let Some(va) = resolve_defined_sym(sym_idx, sym, &alloc, &common_vas) else {
            continue;
        };
        let name = sym_name(&mut b, sym, strtab_span);
        if name.is_empty() {
            continue;
        }
        let mut kind = match sym.kind {
            STT_FUNC | STT_GNU_IFUNC => SymbolKind::Function,
            STT_OBJECT | STT_COMMON => SymbolKind::Object,
            _ => SymbolKind::Other,
        };
        // Linux `CONFIG_CALL_PADDING` emits 16-byte NOP sleds as `STT_FUNC` symbols named
        // `__pfx_<fn>` immediately before every function. Keep the symbol for reference, but
        // do not classify pure-NOP call-padding prefixes as separate functions.
        if kind == SymbolKind::Function && is_nop_prefix_symbol(&b, name, va, sym.size) {
            kind = SymbolKind::Other;
        }
        let row = SymbolRow {
            va,
            size: sym.size,
            name,
            kind,
            binding: binding_of(sym.bind),
            source: SymbolSource::ElfSymtab,
        };
        if sym.kind == STT_TLS {
            b.t.tls_symbols.push(row);
            continue;
        }
        if kind == SymbolKind::Function && b.t.map.is_executable(va) {
            match b.name_bytes(name) {
                b"init_module" => init_entry = Some(va),
                b"cleanup_module" => fini_entry = Some(va),
                _ => {}
            }
        }
        b.t.symbols.push(row);
    }

    if let Some(va) = init_entry {
        b.entry(va, EntryKind::Main);
    }
    if let Some(va) = fini_entry {
        b.entry(va, EntryKind::Fini);
    }
    for (sec_opt, kind) in [
        (preinit_array_sec, EntryKind::PreinitArray),
        (init_array_sec, EntryKind::InitArray),
        (fini_array_sec, EntryKind::FiniArray),
    ] {
        if let Some(sec_idx) = sec_opt
            && let Some(sec) = alloc[sec_idx]
        {
            load_init_array(&mut b, sec.va, sec.size, kind);
        }
    }

    // ---- Step 7: `.eh_frame`, `.modinfo`, build ID, `.gnu_debuglink` --------------------------

    if let Some(sec_idx) = eh_frame_sec
        && let Some(sec) = alloc[sec_idx]
        && let Some(bytes) = b.mapped_slice(sec.va, sec.size).map(|s| s.to_vec())
    {
        eh_frame::parse(&mut b, &bytes, sec.va, 0, true);
    }
    if let Some(span) = modinfo_span {
        parse_modinfo(&mut b, span);
    }
    for span in note_spans {
        if b.t.debug.build_id.is_some() {
            break;
        }
        b.t.debug.build_id = find_build_id(data, span);
    }
    if let Some(link) = debuglink_span
        && let Some(name) = b.cstr_in(link.off, link.end())
    {
        let name_len = b.name_bytes(name).len() as u64;
        let crc_off = link.off.saturating_add((name_len + 1 + 3) & !3);
        match read::u32(data, crc_off).filter(|_| crc_off.saturating_add(4) <= link.end()) {
            Some(crc) => b.t.debug.debuglink = Some((name, crc)),
            None => b.warn(Table::Debug, ".gnu_debuglink truncated", link.off),
        }
    }

    Ok(b)
}

fn parse_symtab(b: &mut Builder<'_>, symtab: Span, shndx_span: Option<Span>) -> Vec<RawSym> {
    let data = b.data;
    let count = symtab.size / SYM_SIZE as u64;
    let (records, clamped) = read::records(data, symtab.off, count, SYM_SIZE);
    if clamped {
        b.warn(Table::Symbols, "symbol table truncated", symtab.off);
    }
    let shndx_bytes = shndx_span.and_then(|s| read::slice(data, s.off, s.size));
    let mut syms = Vec::with_capacity(records.len());
    for (idx, rec) in records.enumerate() {
        let mut shndx = le16(rec, 6) as u32;
        if shndx == SHN_XINDEX {
            shndx = shndx_bytes
                .and_then(|bytes| read::u32(bytes, (idx as u64).saturating_mul(4)))
                .unwrap_or(SHN_UNDEF);
        }
        syms.push(RawSym {
            name_off: le32(rec, 0),
            kind: rec[4] & 0xf,
            bind: rec[4] >> 4,
            shndx,
            value: le64(rec, 8),
            size: le64(rec, 16),
        });
    }
    syms
}

fn resolve_defined_sym(
    sym_idx: usize,
    sym: &RawSym,
    alloc: &[Option<AllocSection>],
    common_vas: &HashMap<usize, u64>,
) -> Option<u64> {
    match sym.shndx {
        SHN_UNDEF => None,
        SHN_ABS => Some(sym.value),
        SHN_COMMON => common_vas.get(&sym_idx).copied(),
        sec_idx => alloc.get(sec_idx as usize)?.map(|sec| sec.va.wrapping_add(sym.value)),
    }
}

fn write_bytes(mapped: &mut [u8], target: AllocSection, r_offset: u64, bytes: &[u8]) -> bool {
    let Some(end_rel) = r_offset.checked_add(bytes.len() as u64) else { return false };
    if end_rel > target.buf_len {
        return false;
    }
    let Some(start) = target.buf_off.checked_add(r_offset).and_then(|v| usize::try_from(v).ok()) else {
        return false;
    };
    let Some(dst) = mapped.get_mut(start..start + bytes.len()) else { return false };
    dst.copy_from_slice(bytes);
    true
}

/// Lowers Linux kernel `__x86_return_thunk` and `__x86_indirect_thunk_<reg>` call/jump sites to
/// the native x86-64 instructions that the kernel patches in at module load time.
fn try_patch_kernel_thunk(mapped: &mut [u8], patch_buf_off: usize, sym_name: &[u8]) -> bool {
    let Some(insn_start) = patch_buf_off.checked_sub(1) else { return false };
    let Some(slot) = mapped.get_mut(insn_start..patch_buf_off + 4) else { return false };
    let opcode = slot[0];
    if sym_name == b"__x86_return_thunk" && opcode == 0xe9 {
        // `jmp __x86_return_thunk` -> `ret; nop; nop; nop; nop`
        slot.copy_from_slice(&[0xc3, 0x90, 0x90, 0x90, 0x90]);
        return true;
    }
    if let Some(reg_name) = sym_name.strip_prefix(b"__x86_indirect_thunk_")
        && matches!(opcode, 0xe8 | 0xe9)
        && let Some(reg) = x86_reg_code(reg_name)
    {
        let modrm = (if opcode == 0xe8 { 0xd0 } else { 0xe0 }) | (reg & 7);
        if reg < 8 {
            slot.copy_from_slice(&[0xff, modrm, 0x90, 0x90, 0x90]);
        } else {
            slot.copy_from_slice(&[0x41, 0xff, modrm, 0x90, 0x90]);
        }
        return true;
    }
    false
}

fn x86_reg_code(name: &[u8]) -> Option<u8> {
    match name {
        b"rax" => Some(0),
        b"rcx" => Some(1),
        b"rdx" => Some(2),
        b"rbx" => Some(3),
        b"rsp" => Some(4),
        b"rbp" => Some(5),
        b"rsi" => Some(6),
        b"rdi" => Some(7),
        b"r8" => Some(8),
        b"r9" => Some(9),
        b"r10" => Some(10),
        b"r11" => Some(11),
        b"r12" => Some(12),
        b"r13" => Some(13),
        b"r14" => Some(14),
        b"r15" => Some(15),
        _ => None,
    }
}

fn is_nop_prefix_symbol(b: &Builder<'_>, name: Name, va: u64, size: u64) -> bool {
    if !b.name_bytes(name).starts_with(b"__pfx_") || size == 0 || size > 32 {
        return false;
    }
    b.mapped_slice(va, size).is_some_and(|bytes| bytes.iter().all(|&byte| byte == 0x90))
}

fn sym_name(b: &mut Builder<'_>, sym: &RawSym, strtab: Span) -> Name {
    if sym.name_off == 0 {
        return Name::EMPTY;
    }
    b.cstr_in(strtab.off.saturating_add(sym.name_off as u64), strtab.end()).unwrap_or(Name::EMPTY)
}

fn sym_name_bytes<'a>(data: &'a [u8], sym: &RawSym, strtab: Span) -> Option<&'a [u8]> {
    if sym.name_off == 0 {
        return None;
    }
    let start = strtab.off.checked_add(sym.name_off as u64)?;
    let end = strtab.end().min(data.len() as u64);
    let bytes = read::slice(data, start, end.checked_sub(start)?)?;
    let len = read::cstr_len(bytes)?;
    bytes.get(..len)
}

fn binding_of(bind: u8) -> Binding {
    match bind {
        STB_GLOBAL | STB_GNU_UNIQUE => Binding::Global,
        STB_WEAK => Binding::Weak,
        _ => Binding::Local,
    }
}

fn section_perm(flags: u64) -> Perm {
    let mut perm = Perm::R;
    if flags & SHF_WRITE != 0 {
        perm = perm.union(Perm::W);
    }
    if flags & SHF_EXECINSTR != 0 {
        perm = perm.union(Perm::X);
    }
    perm
}

fn classify_section(kind: u32, flags: u64) -> SectionKind {
    let executable = flags & SHF_EXECINSTR != 0;
    let nobits = kind == SHT_NOBITS;
    let tls = flags & SHF_TLS != 0;
    if tls {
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
    }
}

fn load_init_array(b: &mut Builder<'_>, base: u64, size: u64, kind: EntryKind) {
    let mut va = base;
    for _ in 0..(size / 8).min(b.max_pointers()) {
        let Some(target) = b.va_pointer(va) else {
            b.warn(Table::Entries, "initialiser array outside the image", va);
            break;
        };
        if b.t.map.is_executable(target) {
            b.entry(target, kind);
        }
        va = va.wrapping_add(8);
    }
}

fn parse_modinfo(b: &mut Builder<'_>, span: Span) {
    let Some(bytes) = read::slice(b.data, span.off, span.size) else {
        b.warn(Table::Sections, ".modinfo section truncated", span.off);
        return;
    };
    let mut pos = 0usize;
    while pos < bytes.len() {
        let start = pos;
        while pos < bytes.len() && bytes[pos] != 0 {
            pos += 1;
        }
        let entry = &bytes[start..pos];
        if pos < bytes.len() {
            pos += 1; // skip NUL separator
        }
        if entry.is_empty() {
            continue;
        }
        let Some(eq) = entry.iter().position(|&c| c == b'=') else {
            continue;
        };
        if eq == 0 {
            continue;
        }
        let key_off = span.off.saturating_add(start as u64);
        let val_off = key_off.saturating_add((eq + 1) as u64);
        let key = b.name_ref(key_off, &entry[..eq]);
        let val = b.name_ref(val_off, &entry[eq + 1..]);
        b.t.modinfo.push((key, val));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_rounds_to_power_of_two() {
        assert_eq!(align_up(0x1000, 0x1000), Some(0x1000));
        assert_eq!(align_up(0x1001, 0x1000), Some(0x2000));
        assert_eq!(align_up(0x1001, 0), Some(0x1001));
        assert_eq!(align_up(0x1001, 3), Some(0x1004));
        assert_eq!(align_up(u64::MAX, 0x1000), None);
    }

    #[test]
    fn kernel_thunk_lowering() {
        let mut buf = [0xe9, 0x00, 0x00, 0x00, 0x00];
        assert!(try_patch_kernel_thunk(&mut buf, 1, b"__x86_return_thunk"));
        assert_eq!(buf, [0xc3, 0x90, 0x90, 0x90, 0x90]);

        let mut call_rax = [0xe8, 0x00, 0x00, 0x00, 0x00];
        assert!(try_patch_kernel_thunk(&mut call_rax, 1, b"__x86_indirect_thunk_rax"));
        assert_eq!(call_rax, [0xff, 0xd0, 0x90, 0x90, 0x90]);

        let mut jmp_r12 = [0xe9, 0x00, 0x00, 0x00, 0x00];
        assert!(try_patch_kernel_thunk(&mut jmp_r12, 1, b"__x86_indirect_thunk_r12"));
        assert_eq!(jmp_r12, [0x41, 0xff, 0xe4, 0x90, 0x90]);

        // Unrelated symbol or non-call/jmp opcode is left untouched.
        let mut other = [0xe8, 0x11, 0x22, 0x33, 0x44];
        assert!(!try_patch_kernel_thunk(&mut other, 1, b"_printk"));
        assert_eq!(other, [0xe8, 0x11, 0x22, 0x33, 0x44]);
    }

    #[test]
    fn modinfo_parses_nul_separated_pairs() {
        let data = b"license=GPL\0version=1.2.3\0\0no_equals\0=empty_key\0depends=mhi\0";
        let mut b = Builder::new(data, Format::Elf, Arch::X86_64, Abi::SysV);
        parse_modinfo(&mut b, Span { off: 0, size: data.len() as u64 });
        let t = b.finish();
        let pairs: Vec<(&str, &str)> =
            t.modinfo.iter().map(|&(k, v)| (t.name(data, k), t.name(data, v))).collect();
        assert_eq!(pairs, [("license", "GPL"), ("version", "1.2.3"), ("depends", "mhi")]);
    }

    #[test]
    fn truncated_et_rel_is_rejected_without_panic() {
        let mut hdr = vec![0u8; 64];
        hdr[..4].copy_from_slice(b"\x7fELF");
        hdr[4] = 2; // ELFCLASS64
        hdr[5] = 1; // ELFDATA2LSB
        hdr[6] = 1; // EV_CURRENT
        hdr[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        hdr[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        let err = crate::Image::parse(hdr).unwrap_err();
        assert!(matches!(err, LoadError::Malformed { .. }));
    }
}
