//! Hardware, GPU, FPGA, and kernel driver navigation primitives:
//! - [`BlockIndex`]: `O(log B)` lookup from any code address to its owning function.
//! - [`ConstIndex`] / [`search_const`]: indexed search over instruction immediates,
//!   displacements, and folded read-only scalar operands.
//! - [`BytePattern`] / [`search_bytes`]: masked byte-pattern (AOB) scanner over mapped sections.
//! - [`read_mem`]: raw memory inspector with symbol/function/string pointer resolution (`ptrs`).
//! - [`hw_scan`]: one-shot driver & hardware surface map (API touchpoints, MMIO offset clusters,
//!   IOCTL/dispatch command candidates, and candidate dispatch / PCI ID data tables).

use std::fmt::Write as _;

use fd_core::Va;
use fd_discover::{FuncId, Program};
use fd_image::{Bytes, Format, Image, SectionKind};
use iced_x86::{
    Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter, MemorySize, Mnemonic, OpKind, Register,
};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::json::JsonWriter;
use crate::session::Session;

/// Maximum bytes [`read_mem`] returns in one call.
pub const READ_MEM_MAX: usize = 4096;
/// Default bytes [`read_mem`] returns.
pub const READ_MEM_DEFAULT: usize = 64;
/// Maximum byte-pattern matches collected before flagging `truncated`.
pub const MAX_BYTE_MATCHES: usize = 100_000;
/// Maximum pattern length for [`BytePattern`].
pub const MAX_PATTERN_BYTES: usize = 4096;

// ============================================================================
// BlockIndex: O(log B) address -> owning function
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct BlockSpan {
    start: u64,
    end: u64,
    func: FuncId,
}

/// Sorted list of all discovered basic blocks for fast `va -> FuncId` lookup.
#[derive(Debug)]
pub struct BlockIndex {
    spans: Vec<BlockSpan>,
    max_len: u64,
}

impl BlockIndex {
    pub fn build(program: &Program) -> BlockIndex {
        let mut spans = Vec::with_capacity(program.stats().blocks as usize);
        let mut max_len = 0u64;
        for f in program.functions() {
            let id = f.id();
            for (start, end) in f.block_ranges() {
                if end.0 > start.0 {
                    let len = end.0 - start.0;
                    if len > max_len {
                        max_len = len;
                    }
                    spans.push(BlockSpan { start: start.0, end: end.0, func: id });
                }
            }
        }
        spans.sort_unstable_by_key(|s| (s.start, s.end, s.func.as_u32()));
        BlockIndex { spans, max_len }
    }

    /// The function whose basic block contains `va`, if any.
    pub fn owner(&self, va: u64) -> Option<FuncId> {
        let pos = self.spans.partition_point(|s| s.start <= va);
        let mut i = pos;
        while i > 0 {
            i -= 1;
            let span = self.spans[i];
            if va < span.end {
                return Some(span.func);
            }
            if va.saturating_sub(span.start) >= self.max_len {
                break;
            }
        }
        None
    }
}

// ============================================================================
// ConstIndex & search_const
// ============================================================================

/// How a constant appeared in an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum ConstKind {
    /// Immediate operand (or folded read-only scalar memory operand).
    Imm = 0,
    /// Non-dereferencing displacement (e.g. `lea rax, [rdi + 0x10200c]`).
    Disp = 1,
    /// Memory-access displacement (e.g. `mov eax, [rdi + 0x10200c]`).
    MemDisp = 2,
}

impl ConstKind {
    pub const fn name(self) -> &'static str {
        match self {
            ConstKind::Imm => "imm",
            ConstKind::Disp => "disp",
            ConstKind::MemDisp => "mem_disp",
        }
    }

    pub fn parse(s: &str) -> Option<ConstKind> {
        match s {
            "imm" => Some(ConstKind::Imm),
            "disp" => Some(ConstKind::Disp),
            "mem_disp" => Some(ConstKind::MemDisp),
            _ => None,
        }
    }
}

/// One indexed constant occurrence inside a discovered function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstEntry {
    pub value: u64,
    pub insn_addr: u64,
    pub func: FuncId,
    pub kind: ConstKind,
    pub insn_len: u8,
}

/// Whole-program index of instruction immediates and displacements, sorted by `value`.
#[derive(Debug)]
pub struct ConstIndex {
    entries: Vec<ConstEntry>,
}

/// Read-only non-writable data ranges for cheap scalar constant folding.
fn rodata_ranges(image: &Image) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = image
        .sections()
        .filter(|s| {
            s.kind == SectionKind::ReadOnlyData
                && s.size > 0
                && s.file_size > 0
                && s.perm.readable()
                && !s.perm.writable()
                && !is_metadata_section(s.name)
        })
        .map(|s| (s.va, s.va.saturating_add(s.file_size.min(s.size))))
        .collect();
    ranges.sort_unstable();
    ranges
}

fn in_ranges(ranges: &[(u64, u64)], va: u64, width: u64) -> bool {
    let end = match va.checked_add(width) {
        Some(e) => e,
        None => return false,
    };
    let pos = ranges.partition_point(|&(start, _)| start <= va);
    pos > 0 && end <= ranges[pos - 1].1
}

impl ConstIndex {
    pub fn build(image: &Image, program: &Program, pool: &rayon::ThreadPool) -> ConstIndex {
        let ro_ranges = rodata_ranges(image);
        let n = program.num_functions();
        let per_func: Vec<Vec<ConstEntry>> = pool.install(|| {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let id = FuncId::from_u32(i as u32);
                    let func = program.function(id);
                    let mut out = Vec::new();
                    let mut insn = Instruction::default();
                    for (start, end) in func.block_ranges() {
                        let len = end.0.saturating_sub(start.0);
                        if len == 0 {
                            continue;
                        }
                        let bytes = match image.bytes_at(start.0, len) {
                            Bytes::Mapped(b) => b,
                            _ => continue,
                        };
                        let mut decoder = Decoder::with_ip(image.arch().bitness(), bytes, start.0, DecoderOptions::NONE);
                        while decoder.can_decode() {
                            decoder.decode_out(&mut insn);
                            if insn.is_invalid() {
                                continue;
                            }
                            extract_insn_consts(image, &ro_ranges, id, &insn, &mut out);
                        }
                    }
                    out
                })
                .collect()
        });
        let total: usize = per_func.iter().map(Vec::len).sum();
        let mut entries = Vec::with_capacity(total);
        for v in per_func {
            entries.extend(v);
        }
        pool.install(|| {
            entries.par_sort_unstable_by_key(|e| (e.value, e.insn_addr, e.func.as_u32(), e.kind as u8));
        });
        entries.dedup();
        ConstIndex { entries }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// All entries with `min <= value <= max`, in `(value, insn_addr)` order.
    pub fn range(&self, min: u64, max: u64) -> &[ConstEntry] {
        if min > max {
            return &[];
        }
        let lo = self.entries.partition_point(|e| e.value < min);
        let hi = self.entries.partition_point(|e| e.value <= max);
        &self.entries[lo..hi]
    }
}

fn extract_insn_consts(
    image: &Image,
    ro_ranges: &[(u64, u64)],
    func: FuncId,
    insn: &Instruction,
    out: &mut Vec<ConstEntry>,
) {
    let addr = insn.ip();
    let insn_len = insn.len().min(255) as u8;
    let push = |out: &mut Vec<ConstEntry>, value: u64, kind: ConstKind| {
        out.push(ConstEntry { value, insn_addr: addr, func, kind, insn_len });
    };

    for op_idx in 0..insn.op_count() {
        match insn.op_kind(op_idx) {
            OpKind::Immediate8 => push(out, u64::from(insn.immediate8()), ConstKind::Imm),
            OpKind::Immediate8_2nd => push(out, u64::from(insn.immediate8_2nd()), ConstKind::Imm),
            OpKind::Immediate16 => push(out, u64::from(insn.immediate16()), ConstKind::Imm),
            OpKind::Immediate32 => push(out, u64::from(insn.immediate32()), ConstKind::Imm),
            OpKind::Immediate64 => push(out, insn.immediate64(), ConstKind::Imm),
            OpKind::Immediate8to16 => push(out, u64::from(insn.immediate8to16() as u16), ConstKind::Imm),
            OpKind::Immediate8to32 => push(out, u64::from(insn.immediate8to32() as u32), ConstKind::Imm),
            OpKind::Immediate8to64 => push(out, insn.immediate8to64() as u64, ConstKind::Imm),
            OpKind::Immediate32to64 => {
                let v = insn.immediate32to64();
                push(out, v as u64, ConstKind::Imm);
                if v < 0 {
                    // Also index the unsigned 32-bit form so searching 0xc020462a finds
                    // sign-extended 64-bit comparisons against 0xffffffffc020462a.
                    push(out, u64::from(v as u32), ConstKind::Imm);
                }
            }
            OpKind::Memory => {
                let base = insn.memory_base();
                if matches!(base, Register::RIP | Register::EIP) {
                    let mnem = insn.mnemonic();
                    if !matches!(mnem, Mnemonic::Lea | Mnemonic::Call | Mnemonic::Jmp) {
                        let target = insn.memory_displacement64();
                        if let Some(val) = fold_rodata_scalar(image, ro_ranges, target, insn.memory_size()) {
                            push(out, val, ConstKind::Imm);
                        }
                    }
                } else if insn.memory_displ_size() > 0 {
                    let disp = insn.memory_displacement64();
                    if disp != 0 {
                        let kind = if insn.mnemonic() == Mnemonic::Lea {
                            ConstKind::Disp
                        } else {
                            ConstKind::MemDisp
                        };
                        push(out, disp, kind);
                    }
                }
            }
            _ => {}
        }
    }
}

fn fold_rodata_scalar(image: &Image, ro_ranges: &[(u64, u64)], target: u64, size: MemorySize) -> Option<u64> {
    let width = match size {
        MemorySize::UInt16 | MemorySize::Int16 => 2u64,
        MemorySize::UInt32 | MemorySize::Int32 | MemorySize::DwordOffset => 4u64,
        MemorySize::UInt64 | MemorySize::Int64 | MemorySize::QwordOffset => 8u64,
        _ => return None,
    };
    if !in_ranges(ro_ranges, target, width) || image.import_by_slot(target).is_some() {
        return None;
    }
    let val = match width {
        2 => u64::from(image.read_u16(target)?),
        4 => u64::from(image.read_u32(target)?),
        8 => image.read_u64(target)?,
        _ => return None,
    };
    (val != 0).then_some(val)
}

/// Formats a single instruction at `addr` in clean Intel syntax (`0x...` hex).
pub fn format_insn(image: &Image, addr: u64, len: u8) -> String {
    let bytes = match image.bytes_at(addr, u64::from(len).max(1)) {
        Bytes::Mapped(b) => b,
        _ => return String::new(),
    };
    let mut decoder = Decoder::with_ip(image.arch().bitness(), bytes, addr, DecoderOptions::NONE);
    if !decoder.can_decode() {
        return String::new();
    }
    let mut insn = Instruction::default();
    decoder.decode_out(&mut insn);
    let mut fmt = IntelFormatter::new();
    let opts = fmt.options_mut();
    opts.set_hex_prefix("0x");
    opts.set_hex_suffix("");
    opts.set_uppercase_hex(false);
    opts.set_space_after_operand_separator(true);
    let mut out = String::new();
    fmt.format(&insn, &mut out);
    out
}

/// Parameters for [`search_const`].
pub struct ConstQuery<'a> {
    pub min: u64,
    pub max: u64,
    pub func: Option<FuncId>,
    pub name_lower: Option<&'a str>,
    pub kind: Option<ConstKind>,
    pub cursor: usize,
    pub limit: usize,
}

/// One formatted row returned by [`search_const`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstHit {
    pub func: FuncId,
    pub func_addr: Va,
    pub name: String,
    pub insn_addr: Va,
    pub value: u64,
    pub kind: ConstKind,
    pub disasm: String,
}

/// Paged result of [`search_const`].
#[derive(Clone, Debug)]
pub struct ConstSearchResult {
    pub hits: Vec<ConstHit>,
    pub total: usize,
    pub next: Option<String>,
}

/// Queries the session's constant index with optional function/name/kind filtering and paging.
pub fn search_const(session: &Session, query: &ConstQuery<'_>) -> ConstSearchResult {
    let index = session.const_index();
    let slice = index.range(query.min, query.max);
    let names = session.names();
    let program = session.program();
    let image = session.image();

    // Fast path when no secondary filters are active: slice directly in O(1).
    let (total, page_entries): (usize, Vec<ConstEntry>) =
        if query.func.is_none() && query.name_lower.is_none() && query.kind.is_none() {
            let total = slice.len();
            let start = query.cursor.min(total);
            let end = (start + query.limit).min(total);
            (total, slice[start..end].to_vec())
        } else {
            // Optional precomputed name filter cache (only checks functions actually seen in slice).
            let mut name_cache: FxHashMap<FuncId, bool> = FxHashMap::default();
            let mut filtered = Vec::new();
            for &entry in slice {
                if let Some(want_func) = query.func
                    && entry.func != want_func
                {
                    continue;
                }
                if let Some(want_kind) = query.kind
                    && entry.kind != want_kind
                {
                    continue;
                }
                if let Some(lower) = query.name_lower {
                    let matched = *name_cache.entry(entry.func).or_insert_with(|| {
                        names.function(entry.func).to_string().to_lowercase().contains(lower)
                            || names.function_name(entry.func).forms.is_some_and(|n| {
                                [n.full, n.short, n.ident].iter().any(|t| t.to_lowercase().contains(lower))
                            })
                    });
                    if !matched {
                        continue;
                    }
                }
                filtered.push(entry);
            }
            let total = filtered.len();
            let start = query.cursor.min(total);
            let end = (start + query.limit).min(total);
            (total, filtered[start..end].to_vec())
        };

    let start = query.cursor.min(total);
    let end = (start + query.limit).min(total);
    let next = (end < total).then(|| end.to_string());

    let hits = page_entries
        .into_iter()
        .map(|e| ConstHit {
            func: e.func,
            func_addr: program.function(e.func).entry(),
            name: names.function(e.func).to_string(),
            insn_addr: Va(e.insn_addr),
            value: e.value,
            kind: e.kind,
            disasm: format_insn(image, e.insn_addr, e.insn_len),
        })
        .collect();

    ConstSearchResult { hits, total, next }
}

// ============================================================================
// BytePattern & search_bytes
// ============================================================================

/// Compiled IDA/Ghidra-style masked byte pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytePattern {
    pub bytes: Vec<u8>,
    pub masks: Vec<u8>,
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_byte_pair(a: u8, b: u8) -> Option<(u8, u8)> {
    let (hi_val, hi_mask) =
        if a == b'?' || a == b'*' || a == b'.' { (0u8, 0x00u8) } else { (hex_nibble(a)? << 4, 0xf0u8) };
    let (lo_val, lo_mask) =
        if b == b'?' || b == b'*' || b == b'.' { (0u8, 0x00u8) } else { (hex_nibble(b)?, 0x0fu8) };
    Some((hi_val | lo_val, hi_mask | lo_mask))
}

impl BytePattern {
    /// Parses `"48 8B 05 ?? ?? ?? ?? 81"`, `"48 8b 05 ? ? ? ?"`, `"4? ?b"`, or `"488b05????81"`.
    pub fn parse(input: &str) -> Result<BytePattern, String> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err("pattern is empty".to_string());
        }
        let mut bytes = Vec::new();
        let mut masks = Vec::new();

        if trimmed.bytes().any(|b| b.is_ascii_whitespace() || b == b',') {
            for tok in trimmed.split(|c: char| c.is_ascii_whitespace() || c == ',').filter(|t| !t.is_empty())
            {
                let tok = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")).unwrap_or(tok);
                let tb = tok.as_bytes();
                let (val, mask) = match tb {
                    [b'?'] | [b'*'] | [b'.'] => (0x00, 0x00),
                    [a, b] => parse_byte_pair(*a, *b).ok_or_else(|| {
                        format!(
                            "invalid byte token `{tok}` (use hex like 48, ??, ?, or nibble wildcards like 4?)"
                        )
                    })?,
                    _ => {
                        return Err(format!(
                            "invalid byte token `{tok}` (expected 2 hex digits or wildcard `?`/`??`)"
                        ));
                    }
                };
                bytes.push(val);
                masks.push(mask);
            }
        } else {
            let s = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")).unwrap_or(trimmed);
            let sb = s.as_bytes();
            if !sb.len().is_multiple_of(2) {
                return Err(format!(
                    "compact hex pattern must have an even number of characters (got {})",
                    sb.len()
                ));
            }
            for &[a, b] in sb.as_chunks::<2>().0 {
                let (val, mask) = parse_byte_pair(a, b)
                    .ok_or_else(|| format!("invalid hex byte `{}{}` in pattern", a as char, b as char))?;
                bytes.push(val);
                masks.push(mask);
            }
        }

        if bytes.is_empty() {
            return Err("pattern is empty".to_string());
        }
        if bytes.len() > MAX_PATTERN_BYTES {
            return Err(format!("pattern too long ({} bytes, max {MAX_PATTERN_BYTES})", bytes.len()));
        }
        if masks.iter().all(|&m| m == 0) {
            return Err("pattern must contain at least one non-wildcard byte".to_string());
        }
        Ok(BytePattern { bytes, masks })
    }

    #[inline]
    fn matches(&self, window: &[u8]) -> bool {
        debug_assert_eq!(window.len(), self.bytes.len());
        for i in 0..self.bytes.len() {
            if (window[i] & self.masks[i]) != self.bytes[i] {
                return false;
            }
        }
        true
    }
}

/// One hit from [`search_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteHit {
    pub address: Va,
    pub section: Option<String>,
    pub function: Option<(Va, String)>,
    pub matched_hex: String,
}

/// Paged result of [`search_bytes`].
#[derive(Clone, Debug)]
pub struct ByteSearchResult {
    pub hits: Vec<ByteHit>,
    pub total: usize,
    pub truncated: bool,
    pub next: Option<String>,
}

/// Scans mapped sections (or mappings if sectionless) for `pattern`.
pub fn search_bytes(
    session: &Session,
    pattern: &BytePattern,
    section_filter: Option<&str>,
    exec_only: bool,
    cursor: usize,
    limit: usize,
) -> ByteSearchResult {
    let image = session.image();
    let pat_len = pattern.bytes.len();
    let exact_anchor = pattern.masks.iter().position(|&m| m == 0xff);
    let mut raw_hits: Vec<(u64, Option<String>)> = Vec::new();
    let mut truncated = false;

    // Collect scannable regions as `(va, section_name, slice)`.
    let mut regions: Vec<(u64, Option<String>, &[u8])> = Vec::new();
    if image.sections().len() > 0 {
        for sec in image.sections() {
            if sec.va == 0 || sec.size == 0 || sec.file_size == 0 || !sec.perm.readable() {
                continue;
            }
            if exec_only && !sec.perm.executable() {
                continue;
            }
            if let Some(want) = section_filter
                && sec.name != want
            {
                continue;
            }
            let len = sec.file_size.min(sec.size);
            let slice = match image.bytes_at(sec.va, len) {
                Bytes::Mapped(b) | Bytes::MappedThenZero(b) => b,
                _ => continue,
            };
            regions.push((sec.va, Some(sec.name.to_string()), slice));
        }
    } else if section_filter.is_none() {
        for m in image.mappings() {
            if !m.perm.readable() || m.file_size == 0 {
                continue;
            }
            if exec_only && !m.perm.executable() {
                continue;
            }
            let slice = match image.bytes_at(m.va, m.file_size) {
                Bytes::Mapped(b) | Bytes::MappedThenZero(b) => b,
                _ => continue,
            };
            regions.push((m.va, None, slice));
        }
    }

    'scan: for (base_va, sec_name, data) in regions {
        if data.len() < pat_len {
            continue;
        }
        let max_start = data.len() - pat_len;
        if let Some(anchor) = exact_anchor {
            let anchor_byte = pattern.bytes[anchor];
            let mut pos = 0usize;
            while pos <= max_start {
                let Some(rel) =
                    data[pos + anchor..=max_start + anchor].iter().position(|&b| b == anchor_byte)
                else {
                    break;
                };
                let start = pos + rel;
                if pattern.matches(&data[start..start + pat_len]) {
                    if raw_hits.len() >= MAX_BYTE_MATCHES {
                        truncated = true;
                        break 'scan;
                    }
                    raw_hits.push((base_va + start as u64, sec_name.clone()));
                }
                pos = start + 1;
            }
        } else {
            for start in 0..=max_start {
                if pattern.matches(&data[start..start + pat_len]) {
                    if raw_hits.len() >= MAX_BYTE_MATCHES {
                        truncated = true;
                        break 'scan;
                    }
                    raw_hits.push((base_va + start as u64, sec_name.clone()));
                }
            }
        }
    }

    let total = raw_hits.len();
    let start = cursor.min(total);
    let end = (start + limit).min(total);
    let next = (end < total).then(|| end.to_string());

    let blocks = session.block_index();
    let program = session.program();
    let names = session.names();
    let hits = raw_hits[start..end]
        .iter()
        .map(|(va, sec)| {
            let function = blocks.owner(*va).map(|fid| {
                let entry = program.function(fid).entry();
                (entry, names.function(fid).to_string())
            });
            let matched = match image.bytes_at(*va, pat_len as u64) {
                Bytes::Mapped(b) | Bytes::MappedThenZero(b) => format_hex_bytes(b),
                _ => String::new(),
            };
            ByteHit { address: Va(*va), section: sec.clone(), function, matched_hex: matched }
        })
        .collect();

    ByteSearchResult { hits, total, truncated, next }
}

pub fn format_hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub fn ascii_preview(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| if (0x20..=0x7e).contains(&b) { b as char } else { '.' }).collect()
}

// ============================================================================
// read_mem: Raw Memory & Data-Table Inspector
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemFormat {
    Hex,
    U8,
    U16,
    U32,
    U64,
    Ptrs,
    Ascii,
    Utf16,
}

impl MemFormat {
    pub fn parse(s: &str) -> Option<MemFormat> {
        match s {
            "hex" => Some(MemFormat::Hex),
            "u8" => Some(MemFormat::U8),
            "u16" => Some(MemFormat::U16),
            "u32" => Some(MemFormat::U32),
            "u64" => Some(MemFormat::U64),
            "ptrs" => Some(MemFormat::Ptrs),
            "ascii" => Some(MemFormat::Ascii),
            "utf16" => Some(MemFormat::Utf16),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            MemFormat::Hex => "hex",
            MemFormat::U8 => "u8",
            MemFormat::U16 => "u16",
            MemFormat::U32 => "u32",
            MemFormat::U64 => "u64",
            MemFormat::Ptrs => "ptrs",
            MemFormat::Ascii => "ascii",
            MemFormat::Utf16 => "utf16",
        }
    }
}

/// One resolved 64-bit pointer slot for `read_mem(format="ptrs")`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtrSlot {
    pub slot: Va,
    pub target: Option<Va>,
    pub kind: &'static str,
    pub name: Option<String>,
    pub string: Option<String>,
    pub section: Option<String>,
}

/// Result of [`read_mem`].
#[derive(Clone, Debug)]
pub struct ReadMemResult {
    pub address: Va,
    pub section: Option<String>,
    pub perms: String,
    pub bytes: Vec<u8>,
    pub format: MemFormat,
    pub ascii: String,
    pub ptrs: Vec<PtrSlot>,
    pub text: Option<String>,
}

fn string_preview_at(session: &Session, view: &fd_data::View<'_>, va: u64) -> Option<String> {
    let names = session.names();
    if let Some(lit) = names.string_literal(Va(va))
        && let Ok(s) = std::str::from_utf8(lit)
    {
        return Some(truncate_str(s, 120));
    }
    if let Some((len, enc)) = fd_data::index::string_at(view, va) {
        let bytes = view.bytes_from(va).get(..len as usize)?;
        let s: String = fd_data::strings::chars(bytes, enc).take(120).collect();
        if !s.is_empty() {
            return Some(s);
        }
    }
    None
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

/// Reads up to `length` mapped bytes starting at `va` and formats them according to `format`.
pub fn read_mem(
    session: &Session,
    va: u64,
    length: usize,
    format: MemFormat,
) -> Result<ReadMemResult, String> {
    let image = session.image();
    let length = length.clamp(1, READ_MEM_MAX);
    let mapping =
        image.mapping_at(va).ok_or_else(|| format!("address {va:#x} is not mapped in the image"))?;
    let avail = mapping.end().saturating_sub(va).min(length as u64);
    let mut bytes = Vec::with_capacity(avail as usize);
    match image.bytes_at(va, avail) {
        Bytes::Mapped(slice) => bytes.extend_from_slice(slice),
        Bytes::MappedThenZero(slice) => {
            bytes.extend_from_slice(slice);
            bytes.resize(avail as usize, 0);
        }
        Bytes::ZeroFill => bytes.resize(avail as usize, 0),
        Bytes::Truncated => {
            return Err(format!("address {va:#x} lies past the end of a truncated file"));
        }
        Bytes::Unmapped => {
            return Err(format!("address {va:#x} is not mapped in the image"));
        }
    }

    let section = image.section_at(va).map(|s| s.name.to_string());
    let perms = mapping.perm.to_string();
    let ascii = ascii_preview(&bytes);

    let mut ptrs = Vec::new();
    let mut text = None;

    match format {
        MemFormat::Ptrs => {
            let program = session.program();
            let names = session.names();
            let blocks = session.block_index();
            let view = session.view();
            for (idx, &chunk) in bytes.as_chunks::<8>().0.iter().enumerate() {
                let slot_va = va + (idx as u64) * 8;
                if let Some(imp) = image.import_by_slot(slot_va) {
                    let imp_name = if imp.library.is_empty() {
                        crate::names::ImportName::of(imp).to_string()
                    } else {
                        format!("{}!{}", imp.library, crate::names::ImportName::of(imp))
                    };
                    ptrs.push(PtrSlot {
                        slot: Va(slot_va),
                        target: imp.defined_at.map(Va),
                        kind: "import",
                        name: Some(imp_name),
                        string: None,
                        section: None,
                    });
                    continue;
                }
                let raw = u64::from_le_bytes(chunk);
                let target = image.read_pointer(slot_va).unwrap_or(raw);
                if target == 0 {
                    ptrs.push(PtrSlot {
                        slot: Va(slot_va),
                        target: Some(Va(0)),
                        kind: "null",
                        name: None,
                        string: None,
                        section: None,
                    });
                    continue;
                }
                let tsec = image.section_at(target).map(|s| s.name.to_string());
                if let Some(fid) = program.function_at(Va(target)) {
                    ptrs.push(PtrSlot {
                        slot: Va(slot_va),
                        target: Some(Va(target)),
                        kind: "function",
                        name: Some(names.function(fid).to_string()),
                        string: None,
                        section: tsec,
                    });
                } else if let Some(sym) =
                    names.data(Va(target)).or_else(|| image.symbol_at(target).map(|s| s.name))
                {
                    let str_prev = string_preview_at(session, &view, target);
                    ptrs.push(PtrSlot {
                        slot: Va(slot_va),
                        target: Some(Va(target)),
                        kind: "symbol",
                        name: Some(sym.to_string()),
                        string: str_prev,
                        section: tsec,
                    });
                } else if let Some(str_prev) = string_preview_at(session, &view, target) {
                    ptrs.push(PtrSlot {
                        slot: Va(slot_va),
                        target: Some(Va(target)),
                        kind: "string",
                        name: None,
                        string: Some(str_prev),
                        section: tsec,
                    });
                } else if let Some(fid) = blocks.owner(target) {
                    let entry = program.function(fid).entry().0;
                    let off = target.saturating_sub(entry);
                    ptrs.push(PtrSlot {
                        slot: Va(slot_va),
                        target: Some(Va(target)),
                        kind: "code",
                        name: Some(format!("{}+{off:#x}", names.function(fid))),
                        string: None,
                        section: tsec,
                    });
                } else if image.mapping_at(target).is_some() {
                    ptrs.push(PtrSlot {
                        slot: Va(slot_va),
                        target: Some(Va(target)),
                        kind: "data",
                        name: None,
                        string: None,
                        section: tsec,
                    });
                } else {
                    ptrs.push(PtrSlot {
                        slot: Va(slot_va),
                        target: Some(Va(target)),
                        kind: "raw",
                        name: None,
                        string: None,
                        section: None,
                    });
                }
            }
        }
        MemFormat::Ascii => {
            let slice = match bytes.iter().position(|&b| b == 0) {
                Some(nul) => &bytes[..nul],
                None => &bytes[..],
            };
            text = Some(String::from_utf8_lossy(slice).into_owned());
        }
        MemFormat::Utf16 => {
            let units: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .take_while(|&u| u != 0)
                .collect();
            let decoded: String =
                char::decode_utf16(units).map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER)).collect();
            text = Some(decoded);
        }
        _ => {}
    }

    Ok(ReadMemResult { address: Va(va), section, perms, bytes, format, ascii, ptrs, text })
}

/// Writes [`ReadMemResult`] fields into an already-open JSON object on `j`.
pub fn write_read_mem_json(j: &mut JsonWriter, r: &ReadMemResult) {
    j.str_field("address", &r.address.to_string());
    match &r.section {
        Some(s) => j.str_field("section", s),
        None => j.null_field("section"),
    }
    j.str_field("perms", &r.perms);
    j.u64_field("bytes_read", r.bytes.len() as u64);
    j.str_field("format", r.format.name());
    match r.format {
        MemFormat::Hex => {
            j.str_field("hex", &format_hex_bytes(&r.bytes));
        }
        MemFormat::U8 => {
            j.array_field("values");
            for &b in &r.bytes {
                j.u64_element(u64::from(b));
            }
            j.end_array();
        }
        MemFormat::U16 => {
            j.array_field("values");
            for &c in r.bytes.as_chunks::<2>().0 {
                j.u64_element(u64::from(u16::from_le_bytes(c)));
            }
            j.end_array();
        }
        MemFormat::U32 => {
            j.array_field("values");
            for &c in r.bytes.as_chunks::<4>().0 {
                j.u64_element(u64::from(u32::from_le_bytes(c)));
            }
            j.end_array();
        }
        MemFormat::U64 => {
            j.array_field("values");
            for &c in r.bytes.as_chunks::<8>().0 {
                let v = u64::from_le_bytes(c);
                j.str_element(&format!("{v:#x}"));
            }
            j.end_array();
        }
        MemFormat::Ptrs => {
            j.array_field("ptrs");
            for p in &r.ptrs {
                j.begin_object();
                j.str_field("slot", &p.slot.to_string());
                match p.target {
                    Some(t) => j.str_field("target", &t.to_string()),
                    None => j.null_field("target"),
                }
                j.str_field("kind", p.kind);
                match &p.name {
                    Some(n) => j.str_field("name", n),
                    None => j.null_field("name"),
                }
                if let Some(s) = &p.string {
                    j.str_field("string", s);
                }
                match &p.section {
                    Some(s) => j.str_field("section", s),
                    None => j.null_field("section"),
                }
                j.end_object();
            }
            j.end_array();
        }
        MemFormat::Ascii | MemFormat::Utf16 => {
            j.str_field("text", r.text.as_deref().unwrap_or(""));
        }
    }
    j.str_field("ascii", &r.ascii);
}

// ============================================================================
// hw_scan: One-Shot Driver & Hardware Surface Map
// ============================================================================

/// Default per-category item cap for [`hw_scan`].
pub const HW_SCAN_DEFAULT_LIMIT: usize = 25;
pub const HW_SCAN_MAX_LIMIT: usize = 200;

/// Hardware/driver API touchpoint grouped by category.
#[derive(Clone, Debug)]
pub struct ApiTouchpoint {
    pub category: &'static str,
    pub api: String,
    pub library: String,
    pub call_count: usize,
    pub callers: Vec<(Va, String)>,
}

/// Function accessing a cluster of large non-stack register/MMIO displacements (`[reg + 0x1000..0xFFFFFF]`).
#[derive(Clone, Debug)]
pub struct MmioCluster {
    pub func: FuncId,
    pub address: Va,
    pub name: String,
    pub min_offset: u64,
    pub max_offset: u64,
    pub distinct_offsets: usize,
    pub access_count: usize,
    pub reads: usize,
    pub writes: usize,
    pub sample_offsets: Vec<u64>,
}

/// One IOCTL / command code observed in a dispatch function.
#[derive(Clone, Debug)]
pub struct IoctlCode {
    pub value: u32,
    pub insn_addr: Va,
    pub decoded: Option<String>,
}

/// Function containing candidate IOCTL / command-code dispatch logic.
#[derive(Clone, Debug)]
pub struct IoctlCandidate {
    pub func: FuncId,
    pub address: Va,
    pub name: String,
    pub kind: &'static str,
    pub count: usize,
    pub codes: Vec<IoctlCode>,
}

/// Candidate dispatch / function-pointer / PCI-ID table in `.rodata`/`.data`.
#[derive(Clone, Debug)]
pub struct DataTableCandidate {
    pub address: Va,
    pub section: String,
    pub name: Option<String>,
    pub kind: &'static str,
    pub entries: usize,
    pub stride: usize,
    pub sample: Vec<String>,
}

/// Full structured report of [`hw_scan`].
#[derive(Clone, Debug)]
pub struct HwScanReport {
    pub api_touchpoints: Vec<ApiTouchpoint>,
    pub mmio_clusters: Vec<MmioCluster>,
    pub ioctl_candidates: Vec<IoctlCandidate>,
    pub data_tables: Vec<DataTableCandidate>,
    pub total_api_touchpoints: usize,
    pub total_mmio_clusters: usize,
    pub total_ioctl_candidates: usize,
    pub total_data_tables: usize,
}

/// Classifies an imported or external API symbol into a hardware/driver category.
pub fn classify_hw_api(raw: &str) -> Option<&'static str> {
    // Strip common symbol decorations (`__imp_`, leading `_`, ELF `@GLIBC_...`).
    let s = raw.split('@').next().unwrap_or(raw);
    let s = s.strip_prefix("__imp_").unwrap_or(s);
    let s = s.trim_start_matches('_');
    if s.is_empty() {
        return None;
    }

    const MMIO_PREFIXES: &[&str] = &[
        "ioremap",
        "devm_ioremap",
        "iounmap",
        "devm_iounmap",
        "pci_iomap",
        "pci_iounmap",
        "pcim_iomap",
        "ioread",
        "iowrite",
        "MmMapIoSpace",
        "MmUnmapIoSpace",
        "MmMapLockedPages",
        "READ_REGISTER_",
        "WRITE_REGISTER_",
        "READ_PORT_",
        "WRITE_PORT_",
        "HalTranslateBusAddress",
    ];
    const MMIO_EXACTS: &[&str] = &[
        "readb", "readw", "readl", "readq", "writeb", "writew", "writel", "writeq", "mmap", "mmap64",
        "munmap", "inb", "outb", "inw", "outw", "inl", "outl",
    ];
    if MMIO_EXACTS.contains(&s) || MMIO_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return Some("mmio");
    }

    const PCI_PREFIXES: &[&str] = &[
        "pci_",
        "pcie_",
        "pcim_",
        "HalGetBusData",
        "HalSetBusData",
        "HalAssignSlotResources",
        "IoGetDeviceProperty",
        "IoSetDeviceProperty",
        "IoRegisterDeviceInterface",
        "IoGetDeviceInterfaces",
        "IoSetDeviceInterfaceState",
        "IoOpenDeviceRegistryKey",
        "IoReportResource",
        "IoInvalidateDeviceRelations",
        "IoRegisterPlugPlayNotification",
        "PoRequestPowerIrp",
        "PoCallDriver",
        "PoStartNextPowerIrp",
        "PoRegisterPowerSettingCallback",
        "WdfFdo",
        "WdfPdo",
        "WdfBus",
        "WdfCmResourceList",
        "WdfDeviceCreate",
        "WdfDriverCreate",
        "WdfVersionBind",
    ];
    if PCI_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return Some("pci");
    }

    const DMA_PREFIXES: &[&str] = &[
        "dma_",
        "dmam_",
        "swiotlb_",
        "iommu_",
        "IoGetDmaAdapter",
        "HalAllocateCommonBuffer",
        "HalFreeCommonBuffer",
        "MmAllocateContiguousMemory",
        "MmFreeContiguousMemory",
        "MmAllocatePagesForMdl",
        "MmFreePagesFromMdl",
        "MmGetPhysicalAddress",
        "MmGetSystemAddressForMdl",
        "IoAllocateMdl",
        "IoFreeMdl",
        "MmProbeAndLockPages",
        "MmUnlockPages",
        "WdfDma",
        "WdfCommonBuffer",
    ];
    if DMA_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return Some("dma");
    }

    const IRQ_PREFIXES: &[&str] = &[
        "request_irq",
        "request_threaded_irq",
        "devm_request_irq",
        "devm_request_threaded_irq",
        "free_irq",
        "enable_irq",
        "disable_irq",
        "IoConnectInterrupt",
        "IoDisconnectInterrupt",
        "KeSynchronizeExecution",
        "KeAcquireInterruptSpinLock",
        "KeReleaseInterruptSpinLock",
        "KeInsertQueueDpc",
        "KeInitializeDpc",
        "WdfInterrupt",
    ];
    if IRQ_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return Some("irq");
    }

    const IOCTL_PREFIXES: &[&str] = &[
        "drmIoctl",
        "drmCommand",
        "DeviceIoControl",
        "NtDeviceIoControlFile",
        "ZwDeviceIoControlFile",
        "IoBuildDeviceIoControlRequest",
        "IoCallDriver",
        "IofCallDriver",
        "IoCompleteRequest",
        "IofCompleteRequest",
        "IoCreateDevice",
        "IoCreateSymbolicLink",
        "IoDeleteDevice",
        "IoDeleteSymbolicLink",
        "IoAllocateIrp",
        "IoFreeIrp",
        "IoCancelIrp",
        "WdfIoQueue",
        "WdfRequest",
    ];
    const IOCTL_EXACTS: &[&str] = &["ioctl", "unlocked_ioctl", "compat_ioctl"];
    if IOCTL_EXACTS.contains(&s) || IOCTL_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return Some("ioctl");
    }

    const FW_PREFIXES: &[&str] = &[
        "request_firmware",
        "release_firmware",
        "firmware_request",
        "ZwOpenFile",
        "ZwCreateFile",
        "ZwReadFile",
        "ZwWriteFile",
        "NtOpenFile",
        "NtCreateFile",
        "CreateFileA",
        "CreateFileW",
        "CreateFile2",
        "ZwLoadDriver",
        "ZwQuerySystemInformation",
        "ZwOpenKey",
        "ZwQueryValueKey",
        "RtlQueryRegistryValues",
        "WdfRegistry",
    ];
    if FW_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return Some("firmware");
    }

    const BOUNDARY_PREFIXES: &[&str] = &[
        "copy_from_user",
        "copy_to_user",
        "ProbeForRead",
        "ProbeForWrite",
        "MmIsAddressValid",
        "SeSinglePrivilegeCheck",
        "SeCaptureSubjectContext",
    ];
    const BOUNDARY_EXACTS: &[&str] = &["get_user", "put_user"];
    if BOUNDARY_EXACTS.contains(&s) || BOUNDARY_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return Some("user_boundary");
    }

    const GPU_PREFIXES: &[&str] = &[
        "cuInit",
        "cuCtx",
        "cuMem",
        "cuModule",
        "cuLaunch",
        "cuDevice",
        "cuStream",
        "cuEvent",
        "cuGraph",
        "cudaMalloc",
        "cudaMemcpy",
        "cudaLaunch",
        "cudaFree",
        "vkCreate",
        "vkQueue",
        "vkCmd",
        "vkAllocateMemory",
        "vkMapMemory",
        "drmOpen",
        "drmMode",
        "drmPrime",
        "clCreate",
        "clEnqueue",
        "hipMalloc",
        "hipLaunch",
        "D3DKMT",
        "Dxgk",
        "NvAPI_",
        "rm_ioctl",
        "nv_register_",
        "os_map_kernel_space",
    ];
    if GPU_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return Some("gpu_accel");
    }

    None
}

fn is_metadata_section(name: &str) -> bool {
    matches!(
        name,
        ".pdata"
            | ".idata"
            | ".rsrc"
            | ".reloc"
            | "GFIDS"
            | ".eh_frame"
            | ".eh_frame_hdr"
            | ".gcc_except_table"
            | ".dynsym"
            | ".dynstr"
            | ".got"
            | ".got.plt"
            | ".plt"
            | ".plt.got"
            | ".plt.sec"
            | ".init_array"
            | ".fini_array"
            | ".preinit_array"
            | ".ctors"
            | ".dtors"
            | ".dynamic"
            | ".hash"
            | ".gnu.hash"
            | ".gnu.version"
            | ".gnu.version_r"
            | ".note"
            | ".interp"
    ) || name.starts_with(".rela")
        || name.starts_with(".rel.")
        || name.starts_with(".debug")
        || name.starts_with(".note.")
}

fn is_known_pci_vendor(vid: u32) -> bool {
    matches!(
        vid,
        0x10de // NVIDIA
            | 0x1002 // AMD / ATI
            | 0x1022 // AMD
            | 0x8086 // Intel
            | 0x10ee // Xilinx
            | 0x1172 // Altera
            | 0x14e4 // Broadcom
            | 0x15b3 // Mellanox
            | 0x1af4 // VirtIO
            | 0x1d0f // AWS
            | 0x1ae0 // Google
            | 0x1414 // Microsoft
            | 0x10ec // Realtek
            | 0x1912 // Renesas
            | 0x1234 // QEMU
            | 0x15ad // VMware
            | 0x1b36 // RedHat
            | 0x144d // Samsung
            | 0x1c5c // SK Hynix
            | 0x1987 // Phison
            | 0x1000 // LSI / Broadcom
            | 0x9005 // Adaptec
            | 0x10b5 // PLX
            | 0x11ab // Marvell
            | 0x168c // Qualcomm / Atheros
            | 0x17cb // Qualcomm
            | 0x106b // Apple
    )
}

fn decode_linux_ioctl(val: u32) -> Option<String> {
    let dir = val >> 30;
    if dir == 0 {
        return None;
    }
    let size = (val >> 16) & 0x3fff;
    let magic = ((val >> 8) & 0xff) as u8;
    let nr = val & 0xff;
    if !(1..=0x4000).contains(&size) {
        return None;
    }
    if !(0x21..=0x7e).contains(&magic) {
        return None;
    }
    // High-precision filter: magic should be ASCII alphanumeric or common symbol,
    // and avoid typical bitmasks like 0xffff / 0xc000xxxx.
    if !magic.is_ascii_alphanumeric() && !matches!(magic, b'_' | b'-') {
        return None;
    }
    let dir_name = match dir {
        1 => "_IOW",
        2 => "_IOR",
        3 => "_IOWR",
        _ => return None,
    };
    Some(format!("{dir_name}('{}', {nr:#x}, {size})", magic as char))
}

fn decode_win_ctl_code(val: u32) -> Option<(u16, String)> {
    let dev = ((val >> 16) & 0xffff) as u16;
    let access = (val >> 14) & 0x3;
    let func = (val >> 2) & 0xfff;
    let method = val & 0x3;
    let valid_dev = (0x0001..=0x0060).contains(&dev) || (0x8000..=0x9fff).contains(&dev);
    if !valid_dev {
        return None;
    }
    // Exclude common NTSTATUS_WAIT / STATUS_GUARD / plain power-of-two sizes (`0x00010000`, etc.).
    if func == 0 && access == 0 && method == 0 {
        return None;
    }
    if dev == 0x8000 && func < 0x200 {
        return None;
    }
    let method_name = match method {
        0 => "BUFFERED",
        1 => "IN_DIRECT",
        2 => "OUT_DIRECT",
        _ => "NEITHER",
    };
    Some((dev, format!("CTL_CODE(dev={dev:#x}, fn={func:#x}, {method_name}, access={access})")))
}

fn collect_api_touchpoints(session: &Session, limit: usize) -> (Vec<ApiTouchpoint>, usize) {
    let image = session.image();
    let program = session.program();
    let blocks = session.block_index();
    let names = session.names();

    // Key: (category, api_name, library) -> (call_count, set of caller FuncIds)
    let mut map: FxHashMap<(&'static str, String, String), (usize, FxHashSet<FuncId>)> = FxHashMap::default();

    // 1. Direct import sites (`call [rip+iat]` / `jmp [rip+iat]` / PLT calls).
    for (site, imp_idx) in program.import_sites() {
        let Some(imp) = image.import_by_index(imp_idx) else { continue };
        let Some(cat) = classify_hw_api(imp.name) else { continue };
        let entry = map
            .entry((cat, imp.name.to_string(), imp.library.to_string()))
            .or_insert_with(|| (0, FxHashSet::default()));
        if let Some(owner) = blocks.owner(site.0) {
            if program.function(owner).thunk_import().is_some() {
                // Attribute calls through the thunk to its real callers.
                for edge in program.callers(owner) {
                    entry.0 += 1;
                    entry.1.insert(edge.function());
                }
            } else {
                entry.0 += 1;
                entry.1.insert(owner);
            }
        }
    }

    // 2. Import thunks and tiny PLT/external stubs whose callers may not appear in import_sites.
    for f in program.functions() {
        let id = f.id();
        if let Some(imp_idx) = f.thunk_import() {
            let Some(imp) = image.import_by_index(imp_idx) else { continue };
            let Some(cat) = classify_hw_api(imp.name) else { continue };
            let entry = map
                .entry((cat, imp.name.to_string(), imp.library.to_string()))
                .or_insert_with(|| (0, FxHashSet::default()));
            for edge in program.callers(id) {
                if entry.1.insert(edge.function()) {
                    entry.0 += 1;
                }
            }
        } else if let Some(raw) = f.name()
            && f.code_size() <= 32
            && let Some(cat) = classify_hw_api(raw)
        {
            let entry =
                map.entry((cat, raw.to_string(), String::new())).or_insert_with(|| (0, FxHashSet::default()));
            for edge in program.callers(id) {
                if entry.1.insert(edge.function()) {
                    entry.0 += 1;
                }
            }
        }
    }

    // 3. Also surface matching imported APIs even if called only indirectly (0 direct sites).
    for imp in image.imports() {
        if let Some(cat) = classify_hw_api(imp.name) {
            map.entry((cat, imp.name.to_string(), imp.library.to_string()))
                .or_insert_with(|| (0, FxHashSet::default()));
        }
    }

    let mut items: Vec<ApiTouchpoint> = map
        .into_iter()
        .map(|((category, api, library), (call_count, caller_set))| {
            let mut caller_ids: Vec<FuncId> = caller_set.into_iter().collect();
            caller_ids.sort_unstable();
            let callers = caller_ids
                .into_iter()
                .take(12)
                .map(|fid| (program.function(fid).entry(), names.function(fid).to_string()))
                .collect();
            ApiTouchpoint { category, api, library, call_count, callers }
        })
        .collect();

    items.sort_unstable_by(|a, b| {
        b.call_count
            .cmp(&a.call_count)
            .then_with(|| a.category.cmp(b.category))
            .then_with(|| a.api.cmp(&b.api))
    });
    let total = items.len();
    items.truncate(limit);
    (items, total)
}

fn scan_code_mmio_and_ioctls(
    session: &Session,
    limit: usize,
) -> (Vec<MmioCluster>, usize, Vec<IoctlCandidate>, usize) {
    let image = session.image();
    let program = session.program();
    let names = session.names();
    let format = image.format();
    let n = program.num_functions();

    struct FuncScan {
        mmio: Option<MmioCluster>,
        ioctl: Option<IoctlCandidate>,
    }

    let per_func: Vec<FuncScan> = session.pool().install(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let id = FuncId::from_u32(i as u32);
                let func = program.function(id);

                let mut mmio_offsets: Vec<u64> = Vec::new();
                let mut mmio_reads = 0usize;
                let mut mmio_writes = 0usize;

                let mut linux_codes: Vec<(u32, u64, String)> = Vec::new();
                let mut win_codes: Vec<(u32, u16, u64, String)> = Vec::new();
                let mut cmp_consts: Vec<(u32, u64)> = Vec::new();

                let mut insn = Instruction::default();
                for (start, end) in func.block_ranges() {
                    let len = end.0.saturating_sub(start.0);
                    if len == 0 {
                        continue;
                    }
                    let bytes = match image.bytes_at(start.0, len) {
                        Bytes::Mapped(b) => b,
                        _ => continue,
                    };
                    let mut decoder = Decoder::with_ip(image.arch().bitness(), bytes, start.0, DecoderOptions::NONE);
                    while decoder.can_decode() {
                        decoder.decode_out(&mut insn);
                        if insn.is_invalid() {
                            continue;
                        }
                        let mnem = insn.mnemonic();

                        // 1. MMIO / register offset cluster: `[reg + 0x1000..=0xFFFFFF]`.
                        if mnem != Mnemonic::Lea && insn.segment_prefix() == Register::None {
                            let base = insn.memory_base();
                            if !matches!(
                                base,
                                Register::None
                                    | Register::RIP
                                    | Register::EIP
                                    | Register::RSP
                                    | Register::ESP
                                    | Register::RBP
                                    | Register::EBP
                            ) && insn.memory_displ_size() > 0
                            {
                                let disp = insn.memory_displacement64() as i64;
                                if (0x1000..=0x00ff_ffff).contains(&disp) {
                                    // Skip MSVC PE64 image-base-relative switch jump table loads
                                    // (`mov reg, [r_imgbase + idx*4 + rdata_rva]`).
                                    let is_pe_rva_table = format == Format::Pe
                                        && insn.memory_index() != Register::None
                                        && image
                                            .section_at(image.image_base().wrapping_add(disp as u64))
                                            .is_some_and(|s| s.kind == SectionKind::ReadOnlyData);
                                    let has_mem = !is_pe_rva_table
                                        && (0..insn.op_count()).any(|k| insn.op_kind(k) == OpKind::Memory);
                                    if has_mem {
                                        mmio_offsets.push(disp as u64);
                                        if insn.op0_kind() == OpKind::Memory {
                                            mmio_writes += 1;
                                        } else {
                                            mmio_reads += 1;
                                        }
                                    }
                                }
                            }
                        }

                        // 2. IOCTL / command-code candidates in `cmp` / `sub` / `mov`.
                        let is_cmp_like = matches!(mnem, Mnemonic::Cmp | Mnemonic::Sub);
                        let is_mov_like = matches!(mnem, Mnemonic::Mov);
                        if is_cmp_like || is_mov_like {
                            for op_idx in 0..insn.op_count() {
                                let imm32 = match insn.op_kind(op_idx) {
                                    OpKind::Immediate32 => Some(insn.immediate32()),
                                    OpKind::Immediate32to64 => Some(insn.immediate32to64() as u32),
                                    OpKind::Immediate64 => {
                                        let v = insn.immediate64();
                                        (v <= u64::from(u32::MAX)).then_some(v as u32)
                                    }
                                    _ => None,
                                };
                                let Some(val) = imm32 else { continue };
                                if format != Format::Pe
                                    && let Some(dec) = decode_linux_ioctl(val)
                                {
                                    linux_codes.push((val, insn.ip(), dec));
                                }
                                if format == Format::Pe
                                    && is_cmp_like
                                    && let Some((dev, dec)) = decode_win_ctl_code(val)
                                {
                                    win_codes.push((val, dev, insn.ip(), dec));
                                }
                                if is_cmp_like
                                    && val >= 0x100
                                    && !matches!(
                                        val,
                                        0xffff | 0xffff_ffff | 0x7fff_ffff | 0x8000_0000 | 0xdead_beef
                                    )
                                    && !(format == Format::Pe && (0xc000_0000..=0xc0ff_ffff).contains(&val))
                                {
                                    cmp_consts.push((val, insn.ip()));
                                }
                            }
                        }
                    }
                }

                let mmio = if !mmio_offsets.is_empty() {
                    let access_count = mmio_offsets.len();
                    mmio_offsets.sort_unstable();
                    mmio_offsets.dedup();
                    let min_offset = mmio_offsets[0];
                    let max_offset = *mmio_offsets.last().unwrap_or(&min_offset);
                    let distinct_offsets = mmio_offsets.len();
                    mmio_offsets.truncate(12);
                    Some(MmioCluster {
                        func: id,
                        address: func.entry(),
                        name: String::new(), // populated after truncation/sorting
                        min_offset,
                        max_offset,
                        distinct_offsets,
                        access_count,
                        reads: mmio_reads,
                        writes: mmio_writes,
                        sample_offsets: mmio_offsets,
                    })
                } else {
                    None
                };

                let ioctl = build_ioctl_candidate(id, func.entry(), linux_codes, win_codes, cmp_consts);
                FuncScan { mmio, ioctl }
            })
            .collect()
    });

    let mut mmio_clusters: Vec<MmioCluster> = per_func.iter().filter_map(|s| s.mmio.clone()).collect();
    mmio_clusters.sort_unstable_by(|a, b| {
        b.distinct_offsets
            .cmp(&a.distinct_offsets)
            .then_with(|| b.access_count.cmp(&a.access_count))
            .then_with(|| a.address.cmp(&b.address))
    });
    let total_mmio = mmio_clusters.len();
    mmio_clusters.truncate(limit);
    for c in &mut mmio_clusters {
        c.name = names.function(c.func).to_string();
    }

    let mut ioctl_candidates: Vec<IoctlCandidate> = per_func.into_iter().filter_map(|s| s.ioctl).collect();
    ioctl_candidates.sort_unstable_by(|a, b| {
        // Prefer decoded Linux/Windows IOCTLs before generic dispatch clusters.
        let rank = |k: &str| match k {
            "linux_ioctl" | "win_ctl_code" => 0u8,
            _ => 1u8,
        };
        rank(a.kind)
            .cmp(&rank(b.kind))
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.address.cmp(&b.address))
    });
    let total_ioctl = ioctl_candidates.len();
    ioctl_candidates.truncate(limit);
    for c in &mut ioctl_candidates {
        c.name = names.function(c.func).to_string();
    }

    (mmio_clusters, total_mmio, ioctl_candidates, total_ioctl)
}

fn build_ioctl_candidate(
    func: FuncId,
    address: Va,
    mut linux_codes: Vec<(u32, u64, String)>,
    mut win_codes: Vec<(u32, u16, u64, String)>,
    mut cmp_consts: Vec<(u32, u64)>,
) -> Option<IoctlCandidate> {
    if !linux_codes.is_empty() {
        linux_codes.sort_unstable_by_key(|c| (c.0, c.1));
        linux_codes.dedup_by_key(|c| c.0);
        let count = linux_codes.len();
        let codes = linux_codes
            .into_iter()
            .take(16)
            .map(|(v, addr, dec)| IoctlCode { value: v, insn_addr: Va(addr), decoded: Some(dec) })
            .collect();
        return Some(IoctlCandidate {
            func,
            address,
            name: String::new(),
            kind: "linux_ioctl",
            count,
            codes,
        });
    }

    if !win_codes.is_empty() {
        win_codes.sort_unstable_by_key(|c| (c.0, c.2));
        win_codes.dedup_by_key(|c| c.0);
        // Require either >= 2 distinct CTL_CODEs, or a high-confidence custom device type (0x22, 0x2a, >=0x8000).
        let strong_single = win_codes.iter().any(|&(v, dev, _, _)| {
            let fn_code = (v >> 2) & 0xfff;
            (dev == 0x22 || dev == 0x2a || dev >= 0x8000) && fn_code >= 0x100
        });
        if win_codes.len() >= 2 || strong_single {
            let count = win_codes.len();
            let codes = win_codes
                .into_iter()
                .take(16)
                .map(|(v, _, addr, dec)| IoctlCode { value: v, insn_addr: Va(addr), decoded: Some(dec) })
                .collect();
            return Some(IoctlCandidate {
                func,
                address,
                name: String::new(),
                kind: "win_ctl_code",
                count,
                codes,
            });
        }
    }

    if cmp_consts.len() >= 4 {
        cmp_consts.sort_unstable_by_key(|c| (c.0, c.1));
        cmp_consts.dedup_by_key(|c| c.0);
        if cmp_consts.len() >= 4 {
            let count = cmp_consts.len();
            let codes = cmp_consts
                .into_iter()
                .take(16)
                .map(|(v, addr)| IoctlCode { value: v, insn_addr: Va(addr), decoded: None })
                .collect();
            return Some(IoctlCandidate {
                func,
                address,
                name: String::new(),
                kind: "dispatch_cluster",
                count,
                codes,
            });
        }
    }

    None
}

fn scan_data_tables(session: &Session, limit: usize) -> (Vec<DataTableCandidate>, usize) {
    let image = session.image();
    let program = session.program();
    let names = session.names();
    let view = session.view();
    let statics = session.statics(&view);
    // Only exclude tables proven to be C++ vtables by symbol/RTTI/MSVC metadata; keep C callback
    // and driver dispatch tables (which `Vtables` also tracks as evidence-free candidates).
    let cxx_vtable_addrs: FxHashSet<u64> = statics
        .vtables
        .tables
        .iter()
        .filter(|t| {
            use fd_data::vtables::Evidence;
            t.evidence.contains(Evidence::SYMBOL)
                || t.evidence.contains(Evidence::RTTI)
                || t.evidence.contains(Evidence::MSVC)
        })
        .map(|t| t.va)
        .collect();

    let mut tables: Vec<DataTableCandidate> = Vec::new();

    for sec in image.sections() {
        if !matches!(sec.kind, SectionKind::ReadOnlyData | SectionKind::Data) {
            continue;
        }
        if sec.va == 0 || sec.size == 0 || sec.file_size == 0 || is_metadata_section(sec.name) {
            continue;
        }
        let len = sec.file_size.min(sec.size);
        let data = match image.bytes_at(sec.va, len) {
            Bytes::Mapped(b) | Bytes::MappedThenZero(b) => b,
            _ => continue,
        };

        // 1. Function-pointer / dispatch tables (runs of >= 3 function pointers, allowing sparse NULLs).
        let aligned_start = (sec.va + 7) & !7;
        let sec_end = sec.va + data.len() as u64;
        let mut va = aligned_start;
        while va + 8 <= sec_end {
            let ptr = image.read_pointer(va).unwrap_or(0);
            if ptr == 0 || program.function_at(Va(ptr)).is_none() {
                va += 8;
                continue;
            }
            let table_start = va;
            let mut entries = 0usize;
            let mut func_ptrs = 0usize;
            let mut nulls_in_row = 0usize;
            let mut sample: Vec<String> = Vec::new();
            let mut last_func_va = va;

            while va + 8 <= sec_end {
                let p = image.read_pointer(va).unwrap_or(0);
                if let Some(fid) = (p != 0).then(|| program.function_at(Va(p))).flatten() {
                    func_ptrs += 1;
                    nulls_in_row = 0;
                    last_func_va = va;
                    if sample.len() < 6 {
                        sample.push(names.function(fid).to_string());
                    }
                    entries += 1;
                    va += 8;
                } else if p == 0 && nulls_in_row < 2 {
                    nulls_in_row += 1;
                    entries += 1;
                    va += 8;
                } else {
                    break;
                }
            }
            // Trim trailing NULL slots.
            let trimmed_entries = ((last_func_va - table_start) / 8 + 1) as usize;
            let _ = entries;
            if func_ptrs >= 3 && !cxx_vtable_addrs.contains(&table_start) {
                let sym = names
                    .data(Va(table_start))
                    .or_else(|| image.symbol_at(table_start).map(|s| s.name))
                    .map(str::to_string);
                tables.push(DataTableCandidate {
                    address: Va(table_start),
                    section: sec.name.to_string(),
                    name: sym,
                    kind: "func_ptr_table",
                    entries: trimmed_entries,
                    stride: 8,
                    sample,
                });
            }
        }

        // 2. Linux `struct pci_device_id` tables (32-byte stride: u32 vendor, device, subvendor, subdevice, class, mask, u64 data).
        let mut off = 0usize;
        while off + 32 <= data.len() {
            if is_valid_linux_pci_id(&data[off..off + 32]) {
                let start_off = off;
                let mut count = 0usize;
                let mut sample = Vec::new();
                while off + 32 <= data.len() && is_valid_linux_pci_id(&data[off..off + 32]) {
                    let vid = u32::from_le_bytes(data[off..off + 4].try_into().unwrap_or([0; 4]));
                    let did = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap_or([0; 4]));
                    if sample.len() < 6 {
                        if did == 0xffff_ffff {
                            sample.push(format!("{vid:04x}:*"));
                        } else {
                            sample.push(format!("{vid:04x}:{did:04x}"));
                        }
                    }
                    count += 1;
                    off += 32;
                }
                let has_zero_sentinel = off + 32 <= data.len() && data[off..off + 32].iter().all(|&b| b == 0);
                if count >= 3 || (count >= 2 && has_zero_sentinel) {
                    let tva = sec.va + start_off as u64;
                    let sym = names
                        .data(Va(tva))
                        .or_else(|| image.symbol_at(tva).map(|s| s.name))
                        .map(str::to_string);
                    tables.push(DataTableCandidate {
                        address: Va(tva),
                        section: sec.name.to_string(),
                        name: sym,
                        kind: "pci_id_table",
                        entries: count,
                        stride: 32,
                        sample,
                    });
                }
            } else {
                off += 8;
            }
        }

        // 3. Compact 16-bit `(vid, did)` PCI tables (e.g., Windows PCI quirk/hack tables, stride 4/8/16).
        for stride in [4usize, 8, 16] {
            let mut off = 0usize;
            while off + stride <= data.len() {
                if is_valid_compact_pci_id(&data[off..off + 4]) {
                    let start_off = off;
                    let mut count = 0usize;
                    let mut sample = Vec::new();
                    while off + stride <= data.len() && is_valid_compact_pci_id(&data[off..off + 4]) {
                        let vid = u16::from_le_bytes([data[off], data[off + 1]]);
                        let did = u16::from_le_bytes([data[off + 2], data[off + 3]]);
                        if sample.len() < 6 {
                            sample.push(format!("{vid:04x}:{did:04x}"));
                        }
                        count += 1;
                        off += stride;
                    }
                    if count >= 4 {
                        let tva = sec.va + start_off as u64;
                        let overlaps = tables.iter().any(|t| {
                            t.kind == "pci_id_table"
                                && tva >= t.address.0
                                && tva < t.address.0 + (t.entries * t.stride) as u64
                        });
                        if !overlaps {
                            let sym = names
                                .data(Va(tva))
                                .or_else(|| image.symbol_at(tva).map(|s| s.name))
                                .map(str::to_string);
                            tables.push(DataTableCandidate {
                                address: Va(tva),
                                section: sec.name.to_string(),
                                name: sym,
                                kind: "pci_id_table",
                                entries: count,
                                stride,
                                sample,
                            });
                        }
                    }
                } else {
                    off += 4;
                }
            }
        }
    }

    tables.sort_unstable_by(|a, b| {
        let rank = |k: &str| if k == "pci_id_table" { 0u8 } else { 1u8 };
        rank(a.kind)
            .cmp(&rank(b.kind))
            .then_with(|| b.entries.cmp(&a.entries))
            .then_with(|| a.address.cmp(&b.address))
    });
    let total = tables.len();
    tables.truncate(limit);
    (tables, total)
}

fn is_valid_linux_pci_id(entry: &[u8]) -> bool {
    if entry.len() < 32 {
        return false;
    }
    let vid = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
    let did = u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]);
    let subvid = u32::from_le_bytes([entry[8], entry[9], entry[10], entry[11]]);
    let subdid = u32::from_le_bytes([entry[12], entry[13], entry[14], entry[15]]);
    let class = u32::from_le_bytes([entry[16], entry[17], entry[18], entry[19]]);
    is_known_pci_vendor(vid)
        && (did == 0xffff_ffff || (1..=0xfffe).contains(&did))
        && (subvid == 0xffff_ffff || subvid <= 0xffff)
        && (subdid == 0xffff_ffff || subdid <= 0xffff)
        && class <= 0x00ff_ffff
}

fn is_valid_compact_pci_id(pair: &[u8]) -> bool {
    if pair.len() < 4 {
        return false;
    }
    // Reject printable ASCII strings masquerading as VID:DID pairs.
    if pair.iter().all(|&b| (0x20..=0x7e).contains(&b)) {
        return false;
    }
    let vid = u16::from_le_bytes([pair[0], pair[1]]);
    let did = u16::from_le_bytes([pair[2], pair[3]]);
    is_known_pci_vendor(u32::from(vid)) && (1..=0xfffe).contains(&did)
}

/// Runs the one-shot hardware / GPU / FPGA / kernel driver surface scan.
pub fn hw_scan(session: &Session, limit: usize) -> HwScanReport {
    let limit = limit.clamp(1, HW_SCAN_MAX_LIMIT);
    let (api_touchpoints, total_api_touchpoints) = collect_api_touchpoints(session, limit);
    let (mmio_clusters, total_mmio_clusters, ioctl_candidates, total_ioctl_candidates) =
        scan_code_mmio_and_ioctls(session, limit);
    let (data_tables, total_data_tables) = scan_data_tables(session, limit);

    HwScanReport {
        api_touchpoints,
        mmio_clusters,
        ioctl_candidates,
        data_tables,
        total_api_touchpoints,
        total_mmio_clusters,
        total_ioctl_candidates,
        total_data_tables,
    }
}

/// Writes [`HwScanReport`] fields into an already-open JSON object on `j`.
pub fn write_hw_scan_json(j: &mut JsonWriter, report: &HwScanReport) {
    let categories: FxHashSet<&str> = report.api_touchpoints.iter().map(|a| a.category).collect();
    j.object_field("summary");
    j.u64_field("api_categories", categories.len() as u64);
    j.u64_field("api_touchpoints", report.total_api_touchpoints as u64);
    j.u64_field("mmio_functions", report.total_mmio_clusters as u64);
    j.u64_field("ioctl_functions", report.total_ioctl_candidates as u64);
    j.u64_field("data_tables", report.total_data_tables as u64);
    j.end_object();

    j.array_field("api_touchpoints");
    for a in &report.api_touchpoints {
        j.begin_object();
        j.str_field("category", a.category);
        j.str_field("api", &a.api);
        if a.library.is_empty() {
            j.null_field("library");
        } else {
            j.str_field("library", &a.library);
        }
        j.u64_field("call_count", a.call_count as u64);
        j.array_field("callers");
        for (va, name) in &a.callers {
            j.begin_object();
            j.str_field("address", &va.to_string());
            j.str_field("name", name);
            j.end_object();
        }
        j.end_array();
        j.end_object();
    }
    j.end_array();

    j.array_field("mmio_clusters");
    for m in &report.mmio_clusters {
        j.begin_object();
        j.str_field("function", &m.address.to_string());
        j.str_field("name", &m.name);
        j.str_field("min_offset", &format!("{:#x}", m.min_offset));
        j.str_field("max_offset", &format!("{:#x}", m.max_offset));
        j.u64_field("distinct_offsets", m.distinct_offsets as u64);
        j.u64_field("access_count", m.access_count as u64);
        j.u64_field("reads", m.reads as u64);
        j.u64_field("writes", m.writes as u64);
        j.array_field("sample_offsets");
        for &off in &m.sample_offsets {
            j.str_element(&format!("{off:#x}"));
        }
        j.end_array();
        j.end_object();
    }
    j.end_array();

    j.array_field("ioctl_candidates");
    for c in &report.ioctl_candidates {
        j.begin_object();
        j.str_field("function", &c.address.to_string());
        j.str_field("name", &c.name);
        j.str_field("kind", c.kind);
        j.u64_field("count", c.count as u64);
        j.array_field("codes");
        for code in &c.codes {
            j.begin_object();
            j.str_field("value", &format!("{:#x}", code.value));
            j.str_field("insn_addr", &code.insn_addr.to_string());
            match &code.decoded {
                Some(d) => j.str_field("decoded", d),
                None => j.null_field("decoded"),
            }
            j.end_object();
        }
        j.end_array();
        j.end_object();
    }
    j.end_array();

    j.array_field("data_tables");
    for t in &report.data_tables {
        j.begin_object();
        j.str_field("address", &t.address.to_string());
        j.str_field("section", &t.section);
        match &t.name {
            Some(n) => j.str_field("name", n),
            None => j.null_field("name"),
        }
        j.str_field("kind", t.kind);
        j.u64_field("entries", t.entries as u64);
        j.u64_field("stride", t.stride as u64);
        j.array_field("sample");
        for s in &t.sample {
            j.str_element(s);
        }
        j.end_array();
        j.end_object();
    }
    j.end_array();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_pattern_parsing_and_matching() {
        let p = BytePattern::parse("48 8B 05 ?? ?? ?? ?? 81").expect("parse");
        assert_eq!(p.bytes.len(), 8);
        assert_eq!(p.masks, vec![0xff, 0xff, 0xff, 0, 0, 0, 0, 0xff]);
        assert!(p.matches(&[0x48, 0x8b, 0x05, 0x12, 0x34, 0x56, 0x78, 0x81]));
        assert!(!p.matches(&[0x48, 0x8b, 0x05, 0x12, 0x34, 0x56, 0x78, 0x82]));

        let p2 = BytePattern::parse("48 8b 05 ? ? ? ?").expect("single-question");
        assert_eq!(p2.masks, vec![0xff, 0xff, 0xff, 0, 0, 0, 0]);

        let p3 = BytePattern::parse("4? ?b").expect("nibble wildcards");
        assert_eq!(p3.bytes, vec![0x40, 0x0b]);
        assert_eq!(p3.masks, vec![0xf0, 0x0f]);
        assert!(p3.matches(&[0x48, 0x8b]));
        assert!(!p3.matches(&[0x58, 0x8b]));

        let p4 = BytePattern::parse("488b05????????81").expect("compact");
        assert_eq!(p4, p);

        assert!(BytePattern::parse("").is_err());
        assert!(BytePattern::parse("?? ??").is_err());
        assert!(BytePattern::parse("48 ZZ").is_err());
        assert!(BytePattern::parse("488").is_err());
    }

    #[test]
    fn ioctl_decoders() {
        assert_eq!(decode_linux_ioctl(0xc020_462a), Some("_IOWR('F', 0x2a, 32)".to_string()));
        assert_eq!(decode_linux_ioctl(0xc000_000d), None); // Windows NTSTATUS rejected
        assert_eq!(
            decode_win_ctl_code(0x0022_2004),
            Some((0x22, "CTL_CODE(dev=0x22, fn=0x801, BUFFERED, access=0)".to_string()))
        );
        assert_eq!(decode_win_ctl_code(0x0001_0000), None);
        assert_eq!(decode_win_ctl_code(0xc000_000d), None);
    }

    #[test]
    fn hw_api_classifier() {
        assert_eq!(classify_hw_api("MmMapIoSpace"), Some("mmio"));
        assert_eq!(classify_hw_api("__imp_MmMapIoSpaceEx"), Some("mmio"));
        assert_eq!(classify_hw_api("ioremap_wc"), Some("mmio"));
        assert_eq!(classify_hw_api("HalGetBusDataByOffset"), Some("pci"));
        assert_eq!(classify_hw_api("pci_enable_device"), Some("pci"));
        assert_eq!(classify_hw_api("dma_alloc_coherent"), Some("dma"));
        assert_eq!(classify_hw_api("request_threaded_irq"), Some("irq"));
        assert_eq!(classify_hw_api("DeviceIoControl"), Some("ioctl"));
        assert_eq!(classify_hw_api("ioctl@GLIBC_2.2.5"), Some("ioctl"));
        assert_eq!(classify_hw_api("request_firmware"), Some("firmware"));
        assert_eq!(classify_hw_api("_copy_from_user"), Some("user_boundary"));
        assert_eq!(classify_hw_api("cuLaunchKernel"), Some("gpu_accel"));
        assert_eq!(classify_hw_api("memcpy"), None);
    }

    #[test]
    fn compiled_elf_hw_ops_end_to_end() {
        if !fd_testkit::cc::cc_available() {
            return;
        }
        let src = r#"
#include <stdint.h>
#include <stddef.h>

typedef uint32_t (*op_fn)(volatile uint8_t *);

static uint32_t op_read_bar(volatile uint8_t *bar) {
    uint32_t a = *(volatile uint32_t *)(bar + 0x10200c);
    uint32_t b = *(volatile uint32_t *)(bar + 0x102010);
    *(volatile uint32_t *)(bar + 0x102020) = a ^ b ^ 0x10de;
    return a + b;
}

static uint32_t op_status(volatile uint8_t *bar) {
    return *(volatile uint32_t *)(bar + 0x104000);
}

static uint32_t op_reset(volatile uint8_t *bar) {
    *(volatile uint32_t *)(bar + 0x104004) = 0x20c2;
    return 0;
}

struct pci_dev_id {
    uint32_t vendor;
    uint32_t device;
    uint32_t subvendor;
    uint32_t subdevice;
    uint32_t class_code;
    uint32_t class_mask;
    uint64_t driver_data;
};

__attribute__((used))
const struct pci_dev_id gpu_pci_ids[] = {
    { 0x10de, 0x20c2, 0xffffffff, 0xffffffff, 0x030200, 0xffffff, 1 },
    { 0x10de, 0x20b0, 0xffffffff, 0xffffffff, 0x030200, 0xffffff, 2 },
    { 0x10de, 0x2684, 0xffffffff, 0xffffffff, 0x030000, 0xffffff, 3 },
    { 0, 0, 0, 0, 0, 0, 0 },
};

__attribute__((used))
const op_fn gpu_ops_table[] = {
    op_read_bar,
    op_status,
    op_reset,
};

__attribute__((noinline))
uint32_t dispatch_ioctl(volatile uint8_t *bar, uint32_t cmd) {
    switch (cmd) {
        case 0xc020462a: return gpu_ops_table[0](bar);
        case 0xc020462b: return gpu_ops_table[1](bar);
        case 0xc020462c: return gpu_ops_table[2](bar);
        default: return 0xbad00001;
    }
}

int main(int argc, char **argv) {
    volatile uint8_t *bar = (volatile uint8_t *)argv;
    return (int)dispatch_ioctl(bar, (uint32_t)argc + 0xc0204629) + (int)gpu_pci_ids[0].device;
}
"#;
        let path = fd_testkit::cc::compile_c(src, &["-O2"]).expect("compile hw fixture");
        let session = crate::open(&path, &crate::Options::default()).expect("open session");

        // 1. search_const exact MMIO offset 0x10200c
        let r = search_const(
            &session,
            &ConstQuery {
                min: 0x10200c,
                max: 0x10200c,
                func: None,
                name_lower: None,
                kind: None,
                cursor: 0,
                limit: 50,
            },
        );
        assert!(r.total >= 1, "expected hit for 0x10200c");
        assert!(r.hits.iter().any(|h| h.kind == ConstKind::MemDisp && h.disasm.contains("0x10200c")));

        // 2. search_const range 0x100000..=0x10ffff
        let range = search_const(
            &session,
            &ConstQuery {
                min: 0x100000,
                max: 0x10ffff,
                func: None,
                name_lower: None,
                kind: Some(ConstKind::MemDisp),
                cursor: 0,
                limit: 50,
            },
        );
        assert!(range.total >= 4, "expected >= 4 MMIO accesses in 0x100000..0x10ffff, got {}", range.total);

        // 3. search_const exact IOCTL 0xc020462a
        let ioctl = search_const(
            &session,
            &ConstQuery {
                min: 0xc020462a,
                max: 0xc020462a,
                func: None,
                name_lower: None,
                kind: None,
                cursor: 0,
                limit: 50,
            },
        );
        assert!(ioctl.total >= 1, "expected IOCTL 0xc020462a hit");

        // 4. search_bytes: locate 0x10de (de 10 00 00) in .rodata or code
        let pat = BytePattern::parse("de 10 ?? ?? c2 20").expect("pattern");
        let bres = search_bytes(&session, &pat, None, false, 0, 50);
        assert!(bres.total >= 1, "expected PCI ID byte match for 10de:20c2");

        // 5. read_mem(ptrs) on gpu_ops_table symbol
        let ops_va =
            session.image().symbols().find(|s| s.name == "gpu_ops_table").expect("gpu_ops_table symbol").va;
        let mem = read_mem(&session, ops_va, 24, MemFormat::Ptrs).expect("read_mem ptrs");
        assert_eq!(mem.ptrs.len(), 3);
        assert!(
            mem.ptrs.iter().all(|p| p.kind == "function"),
            "expected all 3 entries to resolve as functions: {:?}",
            mem.ptrs
        );
        assert!(mem.ptrs[0].name.as_deref().unwrap_or("").contains("op_read_bar"));

        // 6. hw_scan finds MMIO clusters, Linux IOCTLs, func_ptr_table, and pci_id_table!
        let report = hw_scan(&session, 25);
        assert!(
            report.mmio_clusters.iter().any(|m| m.min_offset == 0x10200c),
            "expected MMIO cluster starting at 0x10200c: {:?}",
            report.mmio_clusters
        );
        assert!(
            report
                .ioctl_candidates
                .iter()
                .any(|c| c.kind == "linux_ioctl" && c.codes.iter().any(|k| k.value == 0xc020_462a)),
            "expected linux_ioctl 0xc020462a: {:?}",
            report.ioctl_candidates
        );
        assert!(
            report.data_tables.iter().any(|t| t.kind == "pci_id_table" && t.entries >= 3),
            "expected pci_id_table: {:?}",
            report.data_tables
        );
        assert!(
            report.data_tables.iter().any(|t| t.kind == "func_ptr_table" && t.entries >= 3),
            "expected func_ptr_table: {:?}",
            report.data_tables
        );
    }
}
