//! Zero-panic binary readers, lightweight ELF/PE section & symbol parsers, pure-Rust LZ4 block
//! decompression, and a minimal JSON serializer.

use std::fmt::Write;

// ---- Safe slice readers ------------------------------------------------------------------------

#[inline]
pub fn u8_at(data: &[u8], off: usize) -> Option<u8> {
    data.get(off).copied()
}

#[inline]
pub fn le16(data: &[u8], off: usize) -> Option<u16> {
    let bytes: [u8; 2] = data.get(off..off.checked_add(2)?)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

#[inline]
pub fn le32(data: &[u8], off: usize) -> Option<u32> {
    let bytes: [u8; 4] = data.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

#[inline]
pub fn le64(data: &[u8], off: usize) -> Option<u64> {
    let bytes: [u8; 8] = data.get(off..off.checked_add(8)?)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

#[inline]
pub fn be16(data: &[u8], off: usize) -> Option<u16> {
    let bytes: [u8; 2] = data.get(off..off.checked_add(2)?)?.try_into().ok()?;
    Some(u16::from_be_bytes(bytes))
}

#[inline]
pub fn be32(data: &[u8], off: usize) -> Option<u32> {
    let bytes: [u8; 4] = data.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_be_bytes(bytes))
}

#[inline]
pub fn be64(data: &[u8], off: usize) -> Option<u64> {
    let bytes: [u8; 8] = data.get(off..off.checked_add(8)?)?.try_into().ok()?;
    Some(u64::from_be_bytes(bytes))
}

/// Reads a NUL-terminated UTF-8 (lossy) string at `off` in `data`, capped at `max_len` bytes.
pub fn cstr_at(data: &[u8], off: usize, max_len: usize) -> Option<String> {
    let tail = data.get(off..)?;
    let capped = &tail[..tail.len().min(max_len)];
    let end = capped.iter().position(|&b| b == 0).unwrap_or(capped.len());
    Some(String::from_utf8_lossy(&capped[..end]).into_owned())
}

// ---- Minimal zero-panic ELF32 / ELF64 reader ---------------------------------------------------

pub const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
pub const EM_CUDA: u16 = 190;
pub const EM_AMDGPU: u16 = 224;

pub const SHT_SYMTAB: u32 = 2;
pub const SHT_NOTE: u32 = 7;
pub const SHT_NOBITS: u32 = 8;
pub const SHT_DYNSYM: u32 = 11;

pub const STT_FUNC: u8 = 2;

#[derive(Clone, Debug)]
pub struct ElfHeader {
    pub is_64: bool,
    pub is_le: bool,
    pub e_machine: u16,
    pub e_flags: u32,
    pub shoff: usize,
    pub shentsize: usize,
    pub shnum: usize,
    pub shstrndx: usize,
}

#[derive(Clone, Debug)]
pub struct ElfSection {
    pub name: String,
    pub sh_type: u32,
    pub sh_addr: u64,
    pub sh_offset: usize,
    pub sh_size: usize,
    pub sh_link: u32,
    pub sh_entsize: usize,
}

#[derive(Clone, Debug)]
pub struct ElfSymbol {
    pub name: String,
    pub value: u64,
    pub size: u64,
    pub st_type: u8,
    pub shndx: u16,
}

#[derive(Clone, Debug)]
pub struct ElfNote<'a> {
    pub name: String,
    pub note_type: u32,
    pub desc: &'a [u8],
}

fn r16(data: &[u8], off: usize, le: bool) -> Option<u16> {
    if le { le16(data, off) } else { be16(data, off) }
}

fn r32(data: &[u8], off: usize, le: bool) -> Option<u32> {
    if le { le32(data, off) } else { be32(data, off) }
}

fn r64(data: &[u8], off: usize, le: bool) -> Option<u64> {
    if le { le64(data, off) } else { be64(data, off) }
}

pub fn parse_elf_header(data: &[u8]) -> Option<ElfHeader> {
    if data.get(0..4) != Some(ELF_MAGIC.as_slice()) {
        return None;
    }
    let class = *data.get(4)?;
    let endian = *data.get(5)?;
    let is_64 = match class {
        1 => false,
        2 => true,
        _ => return None,
    };
    let is_le = match endian {
        1 => true,
        2 => false,
        _ => return None,
    };
    let e_machine = r16(data, 18, is_le)?;
    if is_64 {
        if data.len() < 64 {
            return None;
        }
        let shoff = usize::try_from(r64(data, 40, is_le)?).ok()?;
        let e_flags = r32(data, 48, is_le)?;
        let shentsize = usize::from(r16(data, 58, is_le)?);
        let shnum = usize::from(r16(data, 60, is_le)?);
        let shstrndx = usize::from(r16(data, 62, is_le)?);
        Some(ElfHeader { is_64, is_le, e_machine, e_flags, shoff, shentsize, shnum, shstrndx })
    } else {
        if data.len() < 52 {
            return None;
        }
        let shoff = usize::try_from(r32(data, 32, is_le)?).ok()?;
        let e_flags = r32(data, 36, is_le)?;
        let shentsize = usize::from(r16(data, 46, is_le)?);
        let shnum = usize::from(r16(data, 48, is_le)?);
        let shstrndx = usize::from(r16(data, 50, is_le)?);
        Some(ElfHeader { is_64, is_le, e_machine, e_flags, shoff, shentsize, shnum, shstrndx })
    }
}

pub fn parse_elf_sections(data: &[u8], hdr: &ElfHeader) -> Vec<ElfSection> {
    let min_entsize = if hdr.is_64 { 64 } else { 40 };
    if hdr.shoff == 0 || hdr.shnum == 0 || hdr.shentsize < min_entsize {
        return Vec::new();
    }
    // Cap section count to avoid pathological malformed headers.
    let max_by_len = data.len().saturating_sub(hdr.shoff) / hdr.shentsize;
    let count = hdr.shnum.min(max_by_len).min(65535);

    struct RawSec {
        sh_name: u32,
        sh_type: u32,
        sh_addr: u64,
        sh_offset: usize,
        sh_size: usize,
        sh_link: u32,
        sh_entsize: usize,
    }

    let mut raw = Vec::with_capacity(count);
    for i in 0..count {
        let Some(off) = hdr.shoff.checked_add(i * hdr.shentsize) else { break };
        let parsed = if hdr.is_64 {
            (|| -> Option<RawSec> {
                Some(RawSec {
                    sh_name: r32(data, off, hdr.is_le)?,
                    sh_type: r32(data, off + 4, hdr.is_le)?,
                    sh_addr: r64(data, off + 16, hdr.is_le)?,
                    sh_offset: usize::try_from(r64(data, off + 24, hdr.is_le)?).ok()?,
                    sh_size: usize::try_from(r64(data, off + 32, hdr.is_le)?).ok()?,
                    sh_link: r32(data, off + 40, hdr.is_le)?,
                    sh_entsize: usize::try_from(r64(data, off + 56, hdr.is_le)?).ok()?,
                })
            })()
        } else {
            (|| -> Option<RawSec> {
                Some(RawSec {
                    sh_name: r32(data, off, hdr.is_le)?,
                    sh_type: r32(data, off + 4, hdr.is_le)?,
                    sh_addr: u64::from(r32(data, off + 12, hdr.is_le)?),
                    sh_offset: usize::try_from(r32(data, off + 16, hdr.is_le)?).ok()?,
                    sh_size: usize::try_from(r32(data, off + 20, hdr.is_le)?).ok()?,
                    sh_link: r32(data, off + 24, hdr.is_le)?,
                    sh_entsize: usize::try_from(r32(data, off + 36, hdr.is_le)?).ok()?,
                })
            })()
        };
        if let Some(sec) = parsed {
            raw.push(sec);
        } else {
            break;
        }
    }

    let shstrtab: &[u8] = raw
        .get(hdr.shstrndx)
        .and_then(|s| data.get(s.sh_offset..s.sh_offset.checked_add(s.sh_size)?))
        .unwrap_or(&[]);

    raw.into_iter()
        .map(|s| {
            let name = cstr_at(shstrtab, s.sh_name as usize, 512).unwrap_or_default();
            ElfSection {
                name,
                sh_type: s.sh_type,
                sh_addr: s.sh_addr,
                sh_offset: s.sh_offset,
                sh_size: s.sh_size,
                sh_link: s.sh_link,
                sh_entsize: s.sh_entsize,
            }
        })
        .collect()
}

pub fn section_bytes<'a>(data: &'a [u8], sec: &ElfSection) -> Option<&'a [u8]> {
    if sec.sh_type == SHT_NOBITS {
        return None;
    }
    let end = sec.sh_offset.checked_add(sec.sh_size)?;
    data.get(sec.sh_offset..end)
}

pub fn parse_elf_symbols(data: &[u8], hdr: &ElfHeader, sections: &[ElfSection]) -> Vec<ElfSymbol> {
    let mut out = Vec::new();
    for sec in sections {
        if sec.sh_type != SHT_SYMTAB && sec.sh_type != SHT_DYNSYM {
            continue;
        }
        let Some(sym_bytes) = section_bytes(data, sec) else { continue };
        let strtab = sections.get(sec.sh_link as usize).and_then(|s| section_bytes(data, s)).unwrap_or(&[]);
        let default_entsize = if hdr.is_64 { 24 } else { 16 };
        let entsize = if sec.sh_entsize >= default_entsize { sec.sh_entsize } else { default_entsize };
        let count = (sym_bytes.len() / entsize).min(200_000);
        for i in 0..count {
            let off = i * entsize;
            let parsed = if hdr.is_64 {
                (|| -> Option<ElfSymbol> {
                    let st_name = r32(sym_bytes, off, hdr.is_le)? as usize;
                    let st_info = *sym_bytes.get(off + 4)?;
                    let shndx = r16(sym_bytes, off + 6, hdr.is_le)?;
                    let value = r64(sym_bytes, off + 8, hdr.is_le)?;
                    let size = r64(sym_bytes, off + 16, hdr.is_le)?;
                    let name = cstr_at(strtab, st_name, 512).unwrap_or_default();
                    Some(ElfSymbol { name, value, size, st_type: st_info & 0xf, shndx })
                })()
            } else {
                (|| -> Option<ElfSymbol> {
                    let st_name = r32(sym_bytes, off, hdr.is_le)? as usize;
                    let value = u64::from(r32(sym_bytes, off + 4, hdr.is_le)?);
                    let size = u64::from(r32(sym_bytes, off + 8, hdr.is_le)?);
                    let st_info = *sym_bytes.get(off + 12)?;
                    let shndx = r16(sym_bytes, off + 14, hdr.is_le)?;
                    let name = cstr_at(strtab, st_name, 512).unwrap_or_default();
                    Some(ElfSymbol { name, value, size, st_type: st_info & 0xf, shndx })
                })()
            };
            if let Some(sym) = parsed
                && !sym.name.is_empty()
            {
                out.push(sym);
            }
        }
    }
    out
}

pub fn parse_elf_notes<'a>(note_bytes: &'a [u8], is_le: bool) -> Vec<ElfNote<'a>> {
    let mut notes = Vec::new();
    let mut off = 0usize;
    while off + 12 <= note_bytes.len() {
        let Some(namesz) = r32(note_bytes, off, is_le).map(|v| v as usize) else { break };
        let Some(descsz) = r32(note_bytes, off + 4, is_le).map(|v| v as usize) else { break };
        let Some(note_type) = r32(note_bytes, off + 8, is_le) else { break };
        let name_start = off + 12;
        let Some(name_end) = name_start.checked_add(namesz) else { break };
        if name_end > note_bytes.len() {
            break;
        }
        let name_slice = &note_bytes[name_start..name_end];
        let trimmed = match name_slice.iter().position(|&b| b == 0) {
            Some(z) => &name_slice[..z],
            None => name_slice,
        };
        let name = String::from_utf8_lossy(trimmed).into_owned();
        let desc_start = align_up(name_end, 4);
        let Some(desc_end) = desc_start.checked_add(descsz) else { break };
        if desc_end > note_bytes.len() {
            break;
        }
        let desc = &note_bytes[desc_start..desc_end];
        notes.push(ElfNote { name, note_type, desc });
        let next = align_up(desc_end, 4);
        if next <= off {
            break;
        }
        off = next;
    }
    notes
}

#[inline]
pub fn align_up(v: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    v.saturating_add(mask) & !mask
}

// ---- Minimal zero-panic PE section extractor ---------------------------------------------------

#[derive(Clone, Debug)]
pub struct PeSection {
    pub name: String,
    pub raw_offset: usize,
    pub raw_size: usize,
}

pub fn parse_pe_sections(data: &[u8]) -> Option<Vec<PeSection>> {
    if data.get(0..2) != Some(b"MZ".as_slice()) || data.len() < 0x40 {
        return None;
    }
    let pe_off = usize::try_from(le32(data, 0x3c)?).ok()?;
    if data.get(pe_off..pe_off.checked_add(4)?) != Some(b"PE\0\0".as_slice()) {
        return None;
    }
    let coff = pe_off + 4;
    let num_sections = usize::from(le16(data, coff + 2)?);
    let symtab_off = usize::try_from(le32(data, coff + 8)?).ok().unwrap_or(0);
    let num_symbols = usize::try_from(le32(data, coff + 12)?).ok().unwrap_or(0);
    let opt_hdr_size = usize::from(le16(data, coff + 16)?);
    let sec_table = coff.checked_add(20)?.checked_add(opt_hdr_size)?;
    let strtab_off = if symtab_off > 0 && num_symbols > 0 {
        symtab_off.checked_add(num_symbols.checked_mul(18)?)
    } else {
        None
    };
    let mut out = Vec::with_capacity(num_sections.min(256));
    for i in 0..num_sections.min(4096) {
        let off = sec_table.checked_add(i * 40)?;
        let raw_name = data.get(off..off + 8)?;
        let end = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
        let short_name = String::from_utf8_lossy(&raw_name[..end]).into_owned();
        let name = if let Some(rest) = short_name.strip_prefix('/')
            && let Ok(str_off) = rest.parse::<usize>()
            && let Some(base) = strtab_off
            && let Some(long_name) = base.checked_add(str_off).and_then(|o| cstr_at(data, o, 256))
        {
            long_name
        } else {
            short_name
        };
        let raw_size = usize::try_from(le32(data, off + 16)?).ok()?;
        let raw_offset = usize::try_from(le32(data, off + 20)?).ok()?;
        out.push(PeSection { name, raw_offset, raw_size });
    }
    Some(out)
}

// ---- Pure-Rust LZ4 block decompressor (for NVIDIA fatbin 0x2000 compressed entries) ------------

/// Decompresses a raw LZ4 block stream into at most `max_output` bytes.
/// Never panics on truncated or malformed input.
pub fn decompress_lz4_block(src: &[u8], expected_size: usize, max_output: usize) -> Option<Vec<u8>> {
    let cap = expected_size.min(max_output);
    let mut out = Vec::with_capacity(cap.min(1 << 20));
    let mut ip = 0usize;
    while ip < src.len() {
        let token = src[ip];
        ip += 1;
        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            loop {
                let extra = *src.get(ip)?;
                ip += 1;
                lit_len = lit_len.checked_add(usize::from(extra))?;
                if extra != 255 {
                    break;
                }
            }
        }
        let lit_end = ip.checked_add(lit_len)?;
        if lit_end > src.len() || out.len().checked_add(lit_len)? > max_output {
            return None;
        }
        out.extend_from_slice(&src[ip..lit_end]);
        ip = lit_end;
        if ip >= src.len() || (expected_size > 0 && out.len() >= expected_size) {
            break;
        }
        let offset = usize::from(le16(src, ip)?);
        ip += 2;
        if offset == 0 || offset > out.len() {
            return None;
        }
        let mut match_len = usize::from(token & 0x0f) + 4;
        if (token & 0x0f) == 15 {
            loop {
                let extra = *src.get(ip)?;
                ip += 1;
                match_len = match_len.checked_add(usize::from(extra))?;
                if extra != 255 {
                    break;
                }
            }
        }
        if out.len().checked_add(match_len)? > max_output {
            return None;
        }
        // Byte-by-byte copy handles overlapping RLE matches cleanly and safely.
        let start = out.len() - offset;
        for match_pos in start..start + match_len {
            let b = out[match_pos];
            out.push(b);
        }
    }
    Some(out)
}

// ---- Minimal zero-dependency JSON writer -------------------------------------------------------

pub struct JsonBuf {
    out: String,
    open: Vec<bool>,
    compact: bool,
}

impl JsonBuf {
    pub fn new(compact: bool) -> Self {
        Self { out: String::new(), open: Vec::new(), compact }
    }

    pub fn finish(mut self) -> String {
        debug_assert!(self.open.is_empty(), "unbalanced JSON");
        if !self.compact {
            self.out.push('\n');
        }
        self.out
    }

    fn element(&mut self) {
        if let Some(has) = self.open.last_mut() {
            if *has {
                self.out.push(',');
            }
            *has = true;
            self.newline();
        }
    }

    fn newline(&mut self) {
        if self.compact {
            return;
        }
        self.out.push('\n');
        for _ in 0..self.open.len() {
            self.out.push_str("  ");
        }
    }

    fn key(&mut self, key: &str) {
        self.element();
        push_escaped(key, &mut self.out);
        self.out.push_str(if self.compact { ":" } else { ": " });
    }

    fn close(&mut self, ch: char) {
        let had = self.open.pop().unwrap_or(false);
        if had {
            self.newline();
        }
        self.out.push(ch);
    }

    pub fn begin_object(&mut self) {
        self.element();
        self.out.push('{');
        self.open.push(false);
    }

    pub fn end_object(&mut self) {
        self.close('}');
    }

    pub fn object_field(&mut self, key: &str) {
        self.key(key);
        self.out.push('{');
        self.open.push(false);
    }

    pub fn array_field(&mut self, key: &str) {
        self.key(key);
        self.out.push('[');
        self.open.push(false);
    }

    pub fn end_array(&mut self) {
        self.close(']');
    }

    pub fn str_field(&mut self, key: &str, value: &str) {
        self.key(key);
        push_escaped(value, &mut self.out);
    }

    pub fn opt_str_field(&mut self, key: &str, value: Option<&str>) {
        match value {
            Some(v) => self.str_field(key, v),
            None => self.null_field(key),
        }
    }

    pub fn u64_field(&mut self, key: &str, value: u64) {
        self.key(key);
        let _ = write!(self.out, "{value}");
    }

    pub fn bool_field(&mut self, key: &str, value: bool) {
        self.key(key);
        self.out.push_str(if value { "true" } else { "false" });
    }

    pub fn null_field(&mut self, key: &str) {
        self.key(key);
        self.out.push_str("null");
    }

    pub fn str_element(&mut self, value: &str) {
        self.element();
        push_escaped(value, &mut self.out);
    }
}

pub fn push_escaped(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
