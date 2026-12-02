//! Pure-Rust AMD AMDGPU / HSACO (`EM_AMDGPU = 224`) and Clang Offload Bundle
//! (`__CLANG_OFFLOAD_BUNDLE__` / `.hip_fatbin`) inspector with a zero-panic MsgPack metadata
//! summary decoder for `NT_AMDGPU_METADATA`.

use std::collections::BTreeSet;

use crate::read::{
    EM_AMDGPU, SHT_NOTE, STT_FUNC, be16, be32, be64, le64, parse_elf_header, parse_elf_notes,
    parse_elf_sections, parse_elf_symbols, section_bytes,
};

pub const CLANG_OFFLOAD_MAGIC: &[u8; 24] = b"__CLANG_OFFLOAD_BUNDLE__";
pub const NT_AMDGPU_METADATA: u32 = 32;
pub const NT_AMD_HSA_METADATA: u32 = 10;

#[derive(Clone, Debug)]
pub struct AmdKernel {
    pub name: String,
    pub descriptor_symbol: Option<String>,
    pub address: u64,
    pub size: u64,
}

#[derive(Clone, Debug)]
pub struct AmdMetadataKernel {
    pub name: String,
    pub symbol: Option<String>,
    pub sgpr_count: Option<u64>,
    pub vgpr_count: Option<u64>,
    pub kernarg_segment_size: Option<u64>,
    pub group_segment_fixed_size: Option<u64>,
    pub private_segment_fixed_size: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct AmdMetadataSummary {
    pub note_name: String,
    pub note_type: u32,
    pub format: String,
    pub amdhsa_version: Option<String>,
    pub target: Option<String>,
    pub kernels: Vec<AmdMetadataKernel>,
}

#[derive(Clone, Debug)]
pub struct AmdGpuObject {
    pub source: String,
    pub offset: usize,
    pub size: usize,
    pub gpu_target: String,
    pub e_flags: u32,
    pub is_64bit: bool,
    pub section_count: usize,
    pub kernels: Vec<AmdKernel>,
    pub metadata: Vec<AmdMetadataSummary>,
}

#[derive(Clone, Debug)]
pub struct OffloadBundleEntry {
    pub index: usize,
    pub triple: String,
    pub file_offset: usize,
    pub size: usize,
    pub amdgpu: Option<AmdGpuObject>,
}

#[derive(Clone, Debug)]
pub struct OffloadBundle {
    pub source: String,
    pub offset: usize,
    pub entries: Vec<OffloadBundleEntry>,
}

/// Checks if a section name is a known AMD HIP/ROCm offload bundle section.
pub fn is_hip_fatbin_section(name: &str) -> bool {
    matches!(name, ".hip_fatbin" | ".rocm_fatbin") || name.starts_with(".hip_fatbin.")
}

/// Maps LLVM `EF_AMDGPU_MACH` (`e_flags & 0xff`) to the canonical `gfx*` target string.
pub fn amdgpu_mach_name(e_flags: u32) -> String {
    match e_flags & 0xff {
        0x020 => "gfx600".into(),
        0x021 => "gfx601".into(),
        0x022 => "gfx700".into(),
        0x023 => "gfx701".into(),
        0x024 => "gfx702".into(),
        0x025 => "gfx703".into(),
        0x026 => "gfx704".into(),
        0x027 => "gfx800".into(),
        0x028 => "gfx801".into(),
        0x029 => "gfx802".into(),
        0x02a => "gfx803".into(),
        0x02b => "gfx810".into(),
        0x02c => "gfx900".into(),
        0x02d => "gfx902".into(),
        0x02e => "gfx904".into(),
        0x02f => "gfx906".into(),
        0x030 => "gfx908".into(),
        0x031 => "gfx909".into(),
        0x032 => "gfx90c".into(),
        0x033 => "gfx1010".into(),
        0x034 => "gfx1011".into(),
        0x035 => "gfx1012".into(),
        0x036 => "gfx1030".into(),
        0x037 => "gfx1031".into(),
        0x038 => "gfx1032".into(),
        0x039 => "gfx1033".into(),
        0x03a => "gfx602".into(),
        0x03b => "gfx705".into(),
        0x03c => "gfx805".into(),
        0x03d => "gfx1035".into(),
        0x03e => "gfx1034".into(),
        0x03f => "gfx90a".into(),
        0x040 => "gfx940".into(),
        0x041 => "gfx1100".into(),
        0x042 => "gfx1013".into(),
        0x043 => "gfx1150".into(),
        0x044 => "gfx1103".into(),
        0x045 => "gfx1036".into(),
        0x046 => "gfx1101".into(),
        0x047 => "gfx1102".into(),
        0x048 => "gfx1200".into(),
        0x04a => "gfx1151".into(),
        0x04c => "gfx942".into(),
        0x04e => "gfx1201".into(),
        0x04f => "gfx950".into(),
        other => format!("amdgpu_mach_{other:#04x}"),
    }
}

/// Parses a standalone or embedded `EM_AMDGPU` (`224`) ELF code object.
pub fn parse_amdgpu_elf(data: &[u8], base_offset: usize, source: &str) -> Option<AmdGpuObject> {
    let hdr = parse_elf_header(data)?;
    if hdr.e_machine != EM_AMDGPU {
        return None;
    }
    let sections = parse_elf_sections(data, &hdr);
    let symbols = parse_elf_symbols(data, &hdr, &sections);

    let mut kernels = Vec::new();
    let mut seen = BTreeSet::new();

    // First collect `.kd` kernel descriptor symbols (canonical HSACO kernel entries).
    for sym in &symbols {
        if let Some(base) = sym.name.strip_suffix(".kd")
            && !base.is_empty()
            && seen.insert(base.to_string())
        {
            kernels.push(AmdKernel {
                name: base.to_string(),
                descriptor_symbol: Some(sym.name.clone()),
                address: sym.value,
                size: sym.size,
            });
        }
    }
    // Then add any STT_FUNC symbols not already represented via `.kd`.
    for sym in &symbols {
        if sym.st_type == STT_FUNC && !sym.name.is_empty() && seen.insert(sym.name.clone()) {
            kernels.push(AmdKernel {
                name: sym.name.clone(),
                descriptor_symbol: None,
                address: sym.value,
                size: sym.size,
            });
        }
    }

    // Parse `.note` sections for NT_AMDGPU_METADATA (msgpack) or legacy YAML metadata.
    let mut metadata = Vec::new();
    for sec in &sections {
        if sec.sh_type != SHT_NOTE && !sec.name.starts_with(".note") {
            continue;
        }
        let Some(note_bytes) = section_bytes(data, sec) else { continue };
        for note in parse_elf_notes(note_bytes, hdr.is_le) {
            if note.name == "AMDGPU" && note.note_type == NT_AMDGPU_METADATA {
                metadata.push(decode_msgpack_metadata(&note.name, note.note_type, note.desc));
            } else if (note.name == "AMD" || note.name == "AMDGPU") && note.note_type == NT_AMD_HSA_METADATA {
                metadata.push(decode_yaml_metadata(&note.name, note.note_type, note.desc));
            }
        }
    }

    Some(AmdGpuObject {
        source: source.to_string(),
        offset: base_offset,
        size: data.len(),
        gpu_target: amdgpu_mach_name(hdr.e_flags),
        e_flags: hdr.e_flags,
        is_64bit: hdr.is_64,
        section_count: sections.len(),
        kernels,
        metadata,
    })
}

/// Parses one or more `__CLANG_OFFLOAD_BUNDLE__` containers in `buf`.
pub fn parse_offload_bundles(buf: &[u8], base_offset: usize, source: &str) -> Vec<OffloadBundle> {
    let mut bundles = Vec::new();
    let mut pos = 0usize;
    while pos + 32 <= buf.len() {
        let Some(found) = find_bytes(&buf[pos..], CLANG_OFFLOAD_MAGIC) else { break };
        let start = pos + found;
        let bundle_slice = &buf[start..];
        let Some(num_entries) = le64(bundle_slice, 24) else { break };
        let count = usize::try_from(num_entries).unwrap_or(0).min(1024);
        let mut cursor = 32usize;
        let mut entries = Vec::with_capacity(count);
        let mut max_end = cursor;

        for idx in 0..count {
            let Some(offset) = le64(bundle_slice, cursor).and_then(|v| usize::try_from(v).ok()) else {
                break;
            };
            let Some(size) = le64(bundle_slice, cursor + 8).and_then(|v| usize::try_from(v).ok()) else {
                break;
            };
            let Some(triple_len) = le64(bundle_slice, cursor + 16).and_then(|v| usize::try_from(v).ok())
            else {
                break;
            };
            cursor += 24;
            let Some(triple_end) = cursor.checked_add(triple_len) else { break };
            let Some(triple_bytes) = bundle_slice.get(cursor..triple_end) else { break };
            let triple = String::from_utf8_lossy(triple_bytes).into_owned();
            cursor = triple_end;

            let amdgpu = if size > 0
                && let Some(end) = offset.checked_add(size)
                && let Some(obj_bytes) = bundle_slice.get(offset..end)
            {
                max_end = max_end.max(end);
                parse_amdgpu_elf(obj_bytes, base_offset + start + offset, &triple)
            } else {
                None
            };
            entries.push(OffloadBundleEntry {
                index: idx,
                triple,
                file_offset: base_offset + start + offset,
                size,
                amdgpu,
            });
        }
        max_end = max_end.max(cursor);
        bundles.push(OffloadBundle { source: source.to_string(), offset: base_offset + start, entries });
        pos = start + max_end.max(CLANG_OFFLOAD_MAGIC.len());
    }
    bundles
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ---- Minimal pure-Rust MsgPack decoder for NT_AMDGPU_METADATA ----------------------------------

#[derive(Clone, Debug)]
enum MpVal {
    Other,
    Uint(u64),
    Int(i64),
    Str(String),
    Array(Vec<MpVal>),
    Map(Vec<(String, MpVal)>),
}

impl MpVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            MpVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match *self {
            MpVal::Uint(v) => Some(v),
            MpVal::Int(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    fn map_get(&self, key: &str) -> Option<&MpVal> {
        match self {
            MpVal::Map(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

struct MpReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> MpReader<'a> {
    fn read_u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn read_be16(&mut self) -> Option<u16> {
        let v = be16(self.data, self.pos)?;
        self.pos += 2;
        Some(v)
    }

    fn read_be32(&mut self) -> Option<u32> {
        let v = be32(self.data, self.pos)?;
        self.pos += 4;
        Some(v)
    }

    fn read_be64(&mut self) -> Option<u64> {
        let v = be64(self.data, self.pos)?;
        self.pos += 8;
        Some(v)
    }

    fn read_bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let slice = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn decode(&mut self, depth: u8) -> Option<MpVal> {
        if depth > 16 {
            return None;
        }
        let tag = self.read_u8()?;
        match tag {
            0x00..=0x7f => Some(MpVal::Uint(u64::from(tag))),
            0x80..=0x8f => self.decode_map(usize::from(tag & 0x0f), depth + 1),
            0x90..=0x9f => self.decode_array(usize::from(tag & 0x0f), depth + 1),
            0xa0..=0xbf => {
                let b = self.read_bytes(usize::from(tag & 0x1f))?;
                Some(MpVal::Str(String::from_utf8_lossy(b).into_owned()))
            }
            0xc0 | 0xc2 | 0xc3 => Some(MpVal::Other),
            0xc4 => {
                let len = usize::from(self.read_u8()?);
                self.read_bytes(len)?;
                Some(MpVal::Other)
            }
            0xc5 => {
                let len = usize::from(self.read_be16()?);
                self.read_bytes(len)?;
                Some(MpVal::Other)
            }
            0xc6 => {
                let len = usize::try_from(self.read_be32()?).ok()?;
                self.read_bytes(len)?;
                Some(MpVal::Other)
            }
            0xca => {
                let _ = self.read_be32()?;
                Some(MpVal::Other)
            }
            0xcb => {
                let _ = self.read_be64()?;
                Some(MpVal::Other)
            }
            0xcc => Some(MpVal::Uint(u64::from(self.read_u8()?))),
            0xcd => Some(MpVal::Uint(u64::from(self.read_be16()?))),
            0xce => Some(MpVal::Uint(u64::from(self.read_be32()?))),
            0xcf => Some(MpVal::Uint(self.read_be64()?)),
            0xd0 => Some(MpVal::Int(i64::from(self.read_u8()? as i8))),
            0xd1 => Some(MpVal::Int(i64::from(self.read_be16()? as i16))),
            0xd2 => Some(MpVal::Int(i64::from(self.read_be32()? as i32))),
            0xd3 => Some(MpVal::Int(self.read_be64()? as i64)),
            0xd9 => {
                let len = usize::from(self.read_u8()?);
                let b = self.read_bytes(len)?;
                Some(MpVal::Str(String::from_utf8_lossy(b).into_owned()))
            }
            0xda => {
                let len = usize::from(self.read_be16()?);
                let b = self.read_bytes(len)?;
                Some(MpVal::Str(String::from_utf8_lossy(b).into_owned()))
            }
            0xdb => {
                let len = usize::try_from(self.read_be32()?).ok()?;
                let b = self.read_bytes(len)?;
                Some(MpVal::Str(String::from_utf8_lossy(b).into_owned()))
            }
            0xdc => {
                let len = usize::from(self.read_be16()?);
                self.decode_array(len, depth + 1)
            }
            0xdd => {
                let len = usize::try_from(self.read_be32()?).ok()?;
                self.decode_array(len, depth + 1)
            }
            0xde => {
                let len = usize::from(self.read_be16()?);
                self.decode_map(len, depth + 1)
            }
            0xdf => {
                let len = usize::try_from(self.read_be32()?).ok()?;
                self.decode_map(len, depth + 1)
            }
            0xe0..=0xff => Some(MpVal::Int(i64::from(tag as i8))),
            _ => None,
        }
    }

    fn decode_array(&mut self, len: usize, depth: u8) -> Option<MpVal> {
        let capped = len.min(4096);
        let mut items = Vec::with_capacity(capped);
        for _ in 0..capped {
            items.push(self.decode(depth)?);
        }
        Some(MpVal::Array(items))
    }

    fn decode_map(&mut self, len: usize, depth: u8) -> Option<MpVal> {
        let capped = len.min(4096);
        let mut pairs = Vec::with_capacity(capped);
        for _ in 0..capped {
            let k = match self.decode(depth)? {
                MpVal::Str(s) => s,
                MpVal::Uint(u) => u.to_string(),
                MpVal::Int(i) => i.to_string(),
                _ => "_".to_string(),
            };
            let v = self.decode(depth)?;
            pairs.push((k, v));
        }
        Some(MpVal::Map(pairs))
    }
}

fn decode_msgpack_metadata(note_name: &str, note_type: u32, desc: &[u8]) -> AmdMetadataSummary {
    let mut reader = MpReader { data: desc, pos: 0 };
    let root = reader.decode(0);
    let amdhsa_version = root.as_ref().and_then(|r| r.map_get("amdhsa.version")).and_then(|v| match v {
        MpVal::Array(parts) => {
            let nums: Vec<String> = parts.iter().filter_map(|p| p.as_u64().map(|n| n.to_string())).collect();
            (!nums.is_empty()).then(|| nums.join("."))
        }
        MpVal::Str(s) => Some(s.clone()),
        _ => None,
    });
    let target =
        root.as_ref().and_then(|r| r.map_get("amdhsa.target")).and_then(MpVal::as_str).map(String::from);

    let mut kernels = Vec::new();
    if let Some(MpVal::Array(items)) = root.as_ref().and_then(|r| r.map_get("amdhsa.kernels")) {
        for item in items {
            let name = item.map_get(".name").and_then(MpVal::as_str).unwrap_or("").to_string();
            let symbol = item.map_get(".symbol").and_then(MpVal::as_str).map(String::from);
            if name.is_empty() && symbol.is_none() {
                continue;
            }
            kernels.push(AmdMetadataKernel {
                name: if name.is_empty() { symbol.clone().unwrap_or_default() } else { name },
                symbol,
                sgpr_count: item.map_get(".sgpr_count").and_then(MpVal::as_u64),
                vgpr_count: item.map_get(".vgpr_count").and_then(MpVal::as_u64),
                kernarg_segment_size: item.map_get(".kernarg_segment_size").and_then(MpVal::as_u64),
                group_segment_fixed_size: item.map_get(".group_segment_fixed_size").and_then(MpVal::as_u64),
                private_segment_fixed_size: item
                    .map_get(".private_segment_fixed_size")
                    .and_then(MpVal::as_u64),
            });
        }
    }

    AmdMetadataSummary {
        note_name: note_name.to_string(),
        note_type,
        format: "msgpack".to_string(),
        amdhsa_version,
        target,
        kernels,
    }
}

fn decode_yaml_metadata(note_name: &str, note_type: u32, desc: &[u8]) -> AmdMetadataSummary {
    let text = String::from_utf8_lossy(desc);
    let mut kernels = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Name:").or_else(|| trimmed.strip_prefix("- Name:")) {
            let name = rest.trim().trim_matches('\'').trim_matches('"');
            if !name.is_empty() {
                kernels.push(AmdMetadataKernel {
                    name: name.to_string(),
                    symbol: None,
                    sgpr_count: None,
                    vgpr_count: None,
                    kernarg_segment_size: None,
                    group_segment_fixed_size: None,
                    private_segment_fixed_size: None,
                });
            }
        }
    }
    AmdMetadataSummary {
        note_name: note_name.to_string(),
        note_type,
        format: "yaml".to_string(),
        amdhsa_version: None,
        target: None,
        kernels,
    }
}
