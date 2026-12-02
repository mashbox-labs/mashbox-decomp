//! Pure-Rust CUDA Fatbin (`0xBA55ED50`), `.nv_fatbin`/`__nv_relfatbin`, cubin (`EM_CUDA = 190`),
//! and PTX header inspector.

use std::borrow::Cow;
use std::collections::BTreeSet;

use crate::read::{
    EM_CUDA, STT_FUNC, align_up, cstr_at, decompress_lz4_block, le16, le32, le64, parse_elf_header,
    parse_elf_sections, parse_elf_symbols, section_bytes,
};

pub const FATBIN_MAGIC: u32 = 0xBA55_ED50;
pub const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

pub const FATBIN_FLAG_64BIT: u64 = 0x0001;
pub const FATBIN_FLAG_DEBUG: u64 = 0x0002;
pub const FATBIN_FLAG_LINUX: u64 = 0x0004;
pub const FATBIN_FLAG_MAC: u64 = 0x0008;
pub const FATBIN_FLAG_WINDOWS: u64 = 0x0010;
pub const FATBIN_FLAG_COMPRESSED_LZ4: u64 = 0x2000;
pub const FATBIN_FLAG_COMPRESSED_ZSTD: u64 = 0x8000;

/// Maximum decompressed payload size we will inflate in memory (128 MiB).
const MAX_DECOMPRESS_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FatbinKind {
    Ptx,
    Elf,
    LtoIr,
    Unknown(u16),
}

impl FatbinKind {
    pub fn from_raw(raw: u16) -> Self {
        match raw {
            1 => FatbinKind::Ptx,
            2 => FatbinKind::Elf,
            4 => FatbinKind::LtoIr,
            other => FatbinKind::Unknown(other),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            FatbinKind::Ptx => "PTX",
            FatbinKind::Elf => "ELF",
            FatbinKind::LtoIr => "LTOIR",
            FatbinKind::Unknown(_) => "UNKNOWN",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            FatbinKind::Ptx => "ptx",
            FatbinKind::Elf => "cubin",
            FatbinKind::LtoIr => "ltoir",
            FatbinKind::Unknown(_) => "bin",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    None,
    Lz4,
    Zstd,
}

impl Compression {
    pub fn as_str(self) -> &'static str {
        match self {
            Compression::None => "none",
            Compression::Lz4 => "lz4",
            Compression::Zstd => "zstd",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CubinKernel {
    pub name: String,
    pub section: String,
    pub size: u64,
    pub address: u64,
}

#[derive(Clone, Debug)]
pub struct NvInfoSection {
    pub name: String,
    pub size: u64,
    pub attribute_count: usize,
    pub reg_count: Option<u32>,
    pub frame_size: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct CubinInfo {
    pub is_64bit: bool,
    pub sm_arch: String,
    pub e_flags: u32,
    pub kernels: Vec<CubinKernel>,
    pub nv_info: Vec<NvInfoSection>,
    pub section_count: usize,
}

#[derive(Clone, Debug)]
pub struct PtxInfo {
    pub version: Option<String>,
    pub target: Option<String>,
    pub address_size: Option<u32>,
    pub kernels: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct FatbinEntry {
    pub index: usize,
    pub kind: FatbinKind,
    pub arch_num: u32,
    pub sm_arch: String,
    pub major: u16,
    pub minor: u16,
    pub flags: u64,
    pub compressed: bool,
    pub compression: Compression,
    pub padded_payload_size: u64,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub identifier: Option<String>,
    pub file_offset: usize,
    pub payload_offset: usize,
    pub payload_len: usize,
    pub cubin: Option<CubinInfo>,
    pub ptx: Option<PtxInfo>,
}

#[derive(Clone, Debug)]
pub struct FatbinContainer {
    pub source: String,
    pub offset: usize,
    pub version: u16,
    pub header_size: u16,
    pub fat_size: u64,
    pub entries: Vec<FatbinEntry>,
}

/// Checks if a section name is a known CUDA fatbin section.
pub fn is_cuda_fatbin_section(name: &str) -> bool {
    matches!(name, ".nv_fatbin" | "__nv_relfatbin" | ".nvFatBinSegment")
        || name.starts_with(".nv_fatbin.")
        || name.starts_with("__nv_relfatbin.")
}

/// Inspects a buffer that may contain one or more concatenated CUDA fatbin v2 containers.
/// `base_offset` is the byte offset of `buf` in the outer file.
pub fn parse_fatbin_stream(buf: &[u8], base_offset: usize, source: &str) -> Vec<FatbinContainer> {
    let mut containers = Vec::new();
    let mut pos = 0usize;
    while pos + 16 <= buf.len() {
        let Some(magic) = le32(buf, pos) else { break };
        if magic != FATBIN_MAGIC {
            // Advance by 8 bytes to find aligned fatbins (e.g. padded sections).
            pos += 8;
            continue;
        }
        let version = le16(buf, pos + 4).unwrap_or(0);
        let header_size = le16(buf, pos + 6).unwrap_or(16);
        let fat_size = le64(buf, pos + 8).unwrap_or(0);
        let hdr_sz = usize::from(header_size).max(16);
        let payload_start = match pos.checked_add(hdr_sz) {
            Some(v) if v <= buf.len() => v,
            _ => break,
        };
        let available = buf.len() - payload_start;
        let payload_len = usize::try_from(fat_size).unwrap_or(available).min(available);
        let payload = &buf[payload_start..payload_start + payload_len];
        let entries = parse_fatbin_entries(payload, base_offset + payload_start);
        containers.push(FatbinContainer {
            source: source.to_string(),
            offset: base_offset + pos,
            version,
            header_size,
            fat_size,
            entries,
        });
        let total = hdr_sz.saturating_add(payload_len);
        let step = align_up(total.max(16), 8);
        pos = pos.saturating_add(step);
    }
    containers
}

fn parse_fatbin_entries(payload: &[u8], payload_base_offset: usize) -> Vec<FatbinEntry> {
    let mut entries = Vec::new();
    let mut off = 0usize;
    let mut idx = 0usize;
    while off + 0x40 <= payload.len() {
        let Some(kind_raw) = le16(payload, off) else { break };
        let Some(hdr_size_raw) = le32(payload, off + 4) else { break };
        let hdr_size = hdr_size_raw as usize;
        if hdr_size < 0x40 || off.checked_add(hdr_size).is_none_or(|e| e > payload.len()) {
            break;
        }
        let Some(padded_payload_size) = le64(payload, off + 8) else { break };
        let compressed_size_u32 = le32(payload, off + 0x10).unwrap_or(0);
        let minor = le16(payload, off + 0x18).unwrap_or(0);
        let major = le16(payload, off + 0x1a).unwrap_or(0);
        let arch_num = le32(payload, off + 0x1c).unwrap_or(0);
        let ident_off = le32(payload, off + 0x20).unwrap_or(0) as usize;
        let ident_len = le32(payload, off + 0x24).unwrap_or(0) as usize;
        let flags = le64(payload, off + 0x28).unwrap_or(0);
        let uncompressed_size_raw = le64(payload, off + 0x38).unwrap_or(0);

        let identifier =
            if ident_off >= 0x40 && ident_len > 0 && ident_off.saturating_add(ident_len) <= hdr_size {
                let slice = &payload[off + ident_off..off + ident_off + ident_len];
                let trimmed = match slice.iter().position(|&b| b == 0) {
                    Some(z) => &slice[..z],
                    None => slice,
                };
                let s = String::from_utf8_lossy(trimmed).into_owned();
                (!s.is_empty()).then_some(s)
            } else {
                None
            };

        let data_start = off + hdr_size;
        let avail = payload.len() - data_start;
        let data_len = usize::try_from(padded_payload_size).unwrap_or(avail).min(avail);
        let raw_slice = &payload[data_start..data_start + data_len];

        let is_zstd_magic = raw_slice.get(0..4) == Some(ZSTD_MAGIC.as_slice());
        let compression = if (flags & FATBIN_FLAG_COMPRESSED_ZSTD) != 0 || is_zstd_magic {
            Compression::Zstd
        } else if (flags & FATBIN_FLAG_COMPRESSED_LZ4) != 0 {
            Compression::Lz4
        } else {
            Compression::None
        };
        let compressed = compression != Compression::None;
        let compressed_size = if compressed {
            if compressed_size_u32 > 0 { u64::from(compressed_size_u32) } else { padded_payload_size }
        } else {
            0
        };
        let uncompressed_size = if compressed && uncompressed_size_raw > 0 {
            uncompressed_size_raw
        } else if !compressed {
            padded_payload_size
        } else {
            0
        };

        let kind = FatbinKind::from_raw(kind_raw);
        let sm_arch = format_sm_arch(kind, arch_num);

        // Decode content when uncompressed or LZ4-compressed.
        let decoded: Option<Cow<'_, [u8]>> = match compression {
            Compression::None => Some(Cow::Borrowed(raw_slice)),
            Compression::Lz4 => {
                let src_len = if compressed_size_u32 > 0 {
                    (compressed_size_u32 as usize).min(raw_slice.len())
                } else {
                    raw_slice.len()
                };
                let expected = usize::try_from(uncompressed_size_raw).unwrap_or(0);
                decompress_lz4_block(&raw_slice[..src_len], expected, MAX_DECOMPRESS_BYTES).map(Cow::Owned)
            }
            Compression::Zstd => None,
        };

        let (cubin, ptx) = match (kind, decoded.as_deref()) {
            (FatbinKind::Elf, Some(bytes)) => (parse_cubin(bytes), None),
            (FatbinKind::Ptx, Some(bytes)) => (None, Some(parse_ptx(bytes))),
            _ => (None, None),
        };

        entries.push(FatbinEntry {
            index: idx,
            kind,
            arch_num,
            sm_arch,
            major,
            minor,
            flags,
            compressed,
            compression,
            padded_payload_size,
            compressed_size,
            uncompressed_size,
            identifier,
            file_offset: payload_base_offset + off,
            payload_offset: payload_base_offset + data_start,
            payload_len: data_len,
            cubin,
            ptx,
        });

        idx += 1;
        let step = hdr_size.saturating_add(data_len);
        if step == 0 {
            break;
        }
        off = off.saturating_add(step);
    }
    entries
}

/// Returns the extracted bytes for a fatbin entry (decompressed if LZ4, raw otherwise).
pub fn extract_fatbin_entry<'a>(file_data: &'a [u8], entry: &FatbinEntry) -> Option<Cow<'a, [u8]>> {
    let end = entry.payload_offset.checked_add(entry.payload_len)?;
    let raw = file_data.get(entry.payload_offset..end)?;
    match entry.compression {
        Compression::None => Some(Cow::Borrowed(raw)),
        Compression::Lz4 => {
            let src_len = if entry.compressed_size > 0 {
                usize::try_from(entry.compressed_size).unwrap_or(raw.len()).min(raw.len())
            } else {
                raw.len()
            };
            let expected = usize::try_from(entry.uncompressed_size).unwrap_or(0);
            match decompress_lz4_block(&raw[..src_len], expected, MAX_DECOMPRESS_BYTES) {
                Some(dec) => Some(Cow::Owned(dec)),
                None => Some(Cow::Borrowed(raw)),
            }
        }
        Compression::Zstd => Some(Cow::Borrowed(raw)),
    }
}

fn format_sm_arch(kind: FatbinKind, arch_num: u32) -> String {
    if arch_num == 0 {
        return "unknown".to_string();
    }
    match kind {
        FatbinKind::Ptx => format!("compute_{arch_num}"),
        _ => format!("sm_{arch_num}"),
    }
}

/// Parses an `EM_CUDA` (`190`) ELF cubin image.
pub fn parse_cubin(data: &[u8]) -> Option<CubinInfo> {
    let hdr = parse_elf_header(data)?;
    if hdr.e_machine != EM_CUDA {
        return None;
    }
    let sections = parse_elf_sections(data, &hdr);
    let symbols = parse_elf_symbols(data, &hdr, &sections);

    // Extract SM architecture from ELF e_flags.
    // Modern CUDA cubins store SM in low byte (e_flags & 0xff) or virtual SM in (e_flags >> 8) & 0xff.
    let sm_low = hdr.e_flags & 0xff;
    let sm_mid = (hdr.e_flags >> 8) & 0xff;
    let sm_num = if sm_low >= 20 {
        sm_low
    } else if sm_mid >= 20 {
        sm_mid
    } else {
        sm_low
    };
    let sm_arch = if sm_num > 0 { format!("sm_{sm_num}") } else { format!("flags_{:#x}", hdr.e_flags) };

    let mut kernels = Vec::new();
    let mut seen_kernels = BTreeSet::new();
    for sec in &sections {
        if let Some(kname) = sec.name.strip_prefix(".text.")
            && !kname.is_empty()
            && seen_kernels.insert(kname.to_string())
        {
            kernels.push(CubinKernel {
                name: kname.to_string(),
                section: sec.name.clone(),
                size: sec.sh_size as u64,
                address: sec.sh_addr,
            });
        }
    }
    for sym in &symbols {
        if sym.st_type == STT_FUNC && !sym.name.is_empty() && seen_kernels.insert(sym.name.clone()) {
            let section = sections
                .get(usize::from(sym.shndx))
                .map(|s| s.name.clone())
                .unwrap_or_else(|| ".text".to_string());
            kernels.push(CubinKernel { name: sym.name.clone(), section, size: sym.size, address: sym.value });
        }
    }

    let mut nv_info = Vec::new();
    for sec in &sections {
        if sec.name == ".nv.info" || sec.name.starts_with(".nv.info.") {
            let (attribute_count, reg_count, frame_size) = section_bytes(data, sec)
                .map(|b| parse_nv_info_attrs(b, hdr.is_le))
                .unwrap_or((0, None, None));
            nv_info.push(NvInfoSection {
                name: sec.name.clone(),
                size: sec.sh_size as u64,
                attribute_count,
                reg_count,
                frame_size,
            });
        }
    }

    Some(CubinInfo {
        is_64bit: hdr.is_64,
        sm_arch,
        e_flags: hdr.e_flags,
        kernels,
        nv_info,
        section_count: sections.len(),
    })
}

/// Parses `.nv.info` EIATTR attribute records (format + attribute + 2-byte value or sized payload).
/// EIFMT_NVAL = 1 (0 bytes), EIFMT_BVAL = 2 (1 byte), EIFMT_HVAL = 3 (2 bytes), EIFMT_SVAL = 4 (sized).
/// EIATTR_REGCOUNT = 0x2f, EIATTR_FRAME_SIZE = 0x11.
fn parse_nv_info_attrs(bytes: &[u8], is_le: bool) -> (usize, Option<u32>, Option<u32>) {
    let mut off = 0usize;
    let mut count = 0usize;
    let mut reg_count = None;
    let mut frame_size = None;
    while off + 4 <= bytes.len() {
        let fmt = bytes[off];
        let attr = bytes[off + 1];
        let val16 = if is_le {
            u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])
        } else {
            u16::from_be_bytes([bytes[off + 2], bytes[off + 3]])
        };
        match fmt {
            1..=3 => {
                count += 1;
                off += 4;
            }
            4 => {
                let payload_len = usize::from(val16);
                let payload_start = off + 4;
                let Some(payload_end) = payload_start.checked_add(payload_len) else { break };
                if payload_end > bytes.len() {
                    break;
                }
                count += 1;
                let payload = &bytes[payload_start..payload_end];
                if attr == 0x2f && payload.len() >= 8 {
                    // EIATTR_REGCOUNT: (u32 sym_idx, u32 reg_count)
                    reg_count = le32(payload, 4);
                } else if attr == 0x11 && payload.len() >= 8 {
                    // EIATTR_FRAME_SIZE: (u32 sym_idx, u32 frame_size)
                    frame_size = le32(payload, 4);
                }
                off = align_up(payload_end, 4);
            }
            _ => break,
        }
    }
    (count, reg_count, frame_size)
}

/// Parses PTX header directives (`.version`, `.target`, `.address_size`) and `.entry` kernels.
pub fn parse_ptx(bytes: &[u8]) -> PtxInfo {
    // Trim trailing NUL padding common in fatbin PTX entries.
    let trimmed = match bytes.iter().position(|&b| b == 0) {
        Some(z) => &bytes[..z],
        None => bytes,
    };
    let text = String::from_utf8_lossy(trimmed);
    let mut version = None;
    let mut target = None;
    let mut address_size = None;
    let mut kernels = Vec::new();
    let mut seen = BTreeSet::new();

    for raw_line in text.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if version.is_none()
            && let Some(rest) = line.strip_prefix(".version")
        {
            let v = rest.trim().trim_end_matches(';').trim();
            if !v.is_empty() {
                version = Some(v.to_string());
            }
        } else if target.is_none()
            && let Some(rest) = line.strip_prefix(".target")
        {
            let t = rest.trim().trim_end_matches(';').trim();
            if !t.is_empty() {
                target = Some(t.to_string());
            }
        } else if address_size.is_none()
            && let Some(rest) = line.strip_prefix(".address_size")
        {
            let a = rest.trim().trim_end_matches(';').trim();
            if let Ok(bits) = a.parse::<u32>() {
                address_size = Some(bits);
            }
        } else if let Some(pos) = line.find(".entry") {
            let after = line[pos + ".entry".len()..].trim_start();
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '.'))
                .collect();
            if !name.is_empty() && seen.insert(name.clone()) {
                kernels.push(name);
            }
        }
    }

    // Fallback: if no version/target parsed, check cstr_at just in case.
    let _ = cstr_at;
    PtxInfo { version, target, address_size, kernels }
}
