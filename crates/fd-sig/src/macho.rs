//! Read-only macOS Mach-O (`arm64` / `arm64e` / `x86_64` / universal FAT) hardening and
//! `LC_CODE_SIGNATURE` inspector.

use crate::{SigHardeningReport, asn1, read_u32_be};

// Mach-O magics (read as big-endian u32 from first 4 bytes)
const MH_MAGIC_64_BE: u32 = 0xFEED_FACF;
const MH_CIGAM_64_LE: u32 = 0xCFFA_EDFE;
const FAT_MAGIC_BE: u32 = 0xCAFE_BABE;
const FAT_CIGAM_LE: u32 = 0xBEBA_FECA;
const FAT_MAGIC_64_BE: u32 = 0xCAFE_BABF;
const FAT_CIGAM_64_LE: u32 = 0xBFBA_FECA;

// CPU types
const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
const CPU_SUBTYPE_ARM64E: u32 = 2;

// Mach-O header flags
const MH_ALLOW_STACK_EXECUTION: u32 = 0x0002_0000;
const MH_PIE: u32 = 0x0020_0000;
const MH_NO_HEAP_EXECUTION: u32 = 0x0100_0000;

// Load commands
const LC_SEGMENT_64: u32 = 0x0000_0019;
const LC_CODE_SIGNATURE: u32 = 0x0000_001D;

// Segment protection bits
const VM_PROT_WRITE: u32 = 0x2;
const VM_PROT_EXECUTE: u32 = 0x4;

// Apple Code Signing magic values (always big-endian)
const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
const CSMAGIC_EMBEDDED_ENTITLEMENTS: u32 = 0xFADE_7171;
const CSMAGIC_BLOBWRAPPER: u32 = 0xFADE_0B01;

// CodeDirectory flags
const CS_HOST: u32 = 0x0000_0001;
const CS_ADHOC: u32 = 0x0000_0002;
const CS_KILL: u32 = 0x0000_0200;
const CS_RESTRICT: u32 = 0x0000_0800;
const CS_ENFORCEMENT: u32 = 0x0000_1000;
const CS_REQUIRE_LV: u32 = 0x0000_2000;
const CS_RUNTIME: u32 = 0x0001_0000;
const CS_LINKER_SIGNED: u32 = 0x0002_0000;

const MAX_FAT_ARCHES: usize = 32;
const MAX_LOAD_CMDS: usize = 4096;
const MAX_SUPERBLOB_ENTRIES: usize = 64;
const MAX_ENTITLEMENTS_BYTES: usize = 4096;

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn u32(self, data: &[u8], off: usize) -> Option<u32> {
        let b: [u8; 4] = data.get(off..off.checked_add(4)?)?.try_into().ok()?;
        Some(match self {
            Endian::Little => u32::from_le_bytes(b),
            Endian::Big => u32::from_be_bytes(b),
        })
    }

    fn u64(self, data: &[u8], off: usize) -> Option<u64> {
        let b: [u8; 8] = data.get(off..off.checked_add(8)?)?.try_into().ok()?;
        Some(match self {
            Endian::Little => u64::from_le_bytes(b),
            Endian::Big => u64::from_be_bytes(b),
        })
    }
}

pub(crate) fn looks_like_macho(bytes: &[u8]) -> bool {
    let Some(magic) = read_u32_be(bytes, 0) else {
        return false;
    };
    match magic {
        MH_MAGIC_64_BE | MH_CIGAM_64_LE => bytes.len() >= 32,
        FAT_MAGIC_BE | FAT_CIGAM_LE | FAT_MAGIC_64_BE | FAT_CIGAM_64_LE => {
            select_fat_slice(bytes).is_some()
        }
        _ => false,
    }
}

struct FatSelection<'a> {
    slice: &'a [u8],
    is_fat: bool,
    fat_arches: usize,
}

fn select_fat_slice(bytes: &[u8]) -> Option<FatSelection<'_>> {
    let magic = read_u32_be(bytes, 0)?;
    let (endian, is_64) = match magic {
        FAT_MAGIC_BE => (Endian::Big, false),
        FAT_CIGAM_LE => (Endian::Little, false),
        FAT_MAGIC_64_BE => (Endian::Big, true),
        FAT_CIGAM_64_LE => (Endian::Little, true),
        _ => return None,
    };

    let nfat = endian.u32(bytes, 4)? as usize;
    // Distinguishes Mach-O FAT from Java .class (both start with 0xCAFEBABE, where
    // Java's bytes 4..8 are minor_version + major_version >= 45).
    if nfat == 0 || nfat > MAX_FAT_ARCHES {
        return None;
    }

    let entry_size = if is_64 { 32usize } else { 20usize };
    let table_end = 8usize.checked_add(nfat.checked_mul(entry_size)?)?;
    if table_end > bytes.len() {
        return None;
    }

    let mut fallback: Option<&[u8]> = None;
    for idx in 0..nfat {
        let off = 8 + idx * entry_size;
        let cputype = endian.u32(bytes, off)?;
        let (slice_off, slice_size) = if is_64 {
            (endian.u64(bytes, off + 8)? as usize, endian.u64(bytes, off + 16)? as usize)
        } else {
            (endian.u32(bytes, off + 8)? as usize, endian.u32(bytes, off + 12)? as usize)
        };
        let slice_end = slice_off.checked_add(slice_size)?;
        let candidate = bytes.get(slice_off..slice_end)?;
        let candidate_magic = read_u32_be(candidate, 0)?;
        if candidate_magic != MH_MAGIC_64_BE && candidate_magic != MH_CIGAM_64_LE {
            continue;
        }
        if cputype == CPU_TYPE_ARM64 || cputype == CPU_TYPE_X86_64 {
            return Some(FatSelection {
                slice: candidate,
                is_fat: true,
                fat_arches: nfat,
            });
        }
        if fallback.is_none() {
            fallback = Some(candidate);
        }
    }

    fallback.map(|slice| FatSelection {
        slice,
        is_fat: true,
        fat_arches: nfat,
    })
}

pub(crate) fn inspect(bytes: &[u8], label: &str) -> Result<SigHardeningReport, String> {
    let (slice, is_fat, fat_arches) = match select_fat_slice(bytes) {
        Some(sel) => (sel.slice, sel.is_fat, sel.fat_arches),
        None => (bytes, false, 1),
    };

    if slice.len() < 32 {
        return Err("truncated Mach-O 64-bit header".to_string());
    }

    let magic = read_u32_be(slice, 0).ok_or("truncated Mach-O magic")?;
    let endian = match magic {
        MH_MAGIC_64_BE => Endian::Big,
        MH_CIGAM_64_LE => Endian::Little,
        other => return Err(format!("unsupported Mach-O magic 0x{other:08x}")),
    };

    let cputype = endian.u32(slice, 4).ok_or("truncated cputype")?;
    let cpusubtype = endian.u32(slice, 8).ok_or("truncated cpusubtype")?;
    let ncmds = endian.u32(slice, 16).ok_or("truncated ncmds")? as usize;
    let sizeofcmds = endian.u32(slice, 20).ok_or("truncated sizeofcmds")? as usize;
    let flags = endian.u32(slice, 24).ok_or("truncated flags")?;

    let arch = macho_arch_name(cputype, cpusubtype);
    let pie = (flags & MH_PIE) != 0;
    let allow_stack_execution = (flags & MH_ALLOW_STACK_EXECUTION) != 0;
    let no_heap_execution = (flags & MH_NO_HEAP_EXECUTION) != 0;

    let mut hardening = vec![
        ("arch".to_string(), arch.clone()),
        ("pie".to_string(), pie.to_string()),
        ("allow_stack_execution".to_string(), allow_stack_execution.to_string()),
        ("no_heap_execution".to_string(), no_heap_execution.to_string()),
    ];
    if is_fat {
        hardening.push(("fat_universal".to_string(), "true".to_string()));
        hardening.push(("fat_slices".to_string(), fat_arches.to_string()));
    }

    let mut wx_sections = Vec::new();
    let mut code_sig_range: Option<(usize, usize)> = None;

    let cmds_end = slice.len().min(32usize.saturating_add(sizeofcmds));
    let mut pos = 32usize;
    let max_cmds = ncmds.min(MAX_LOAD_CMDS);

    for _ in 0..max_cmds {
        if pos.checked_add(8).is_none_or(|e| e > cmds_end) {
            break;
        }
        let cmd = endian.u32(slice, pos).unwrap_or(0);
        let cmdsize = endian.u32(slice, pos + 4).unwrap_or(0) as usize;
        if cmdsize < 8 || pos.checked_add(cmdsize).is_none_or(|e| e > cmds_end) {
            break;
        }

        if cmd == LC_CODE_SIGNATURE && cmdsize >= 16 {
            let dataoff = endian.u32(slice, pos + 8).unwrap_or(0) as usize;
            let datasize = endian.u32(slice, pos + 12).unwrap_or(0) as usize;
            if dataoff > 0 && datasize >= 12 {
                code_sig_range = Some((dataoff, datasize));
            }
        } else if cmd == LC_SEGMENT_64 && cmdsize >= 64 {
            let initprot = endian.u32(slice, pos + 60).unwrap_or(0);
            if (initprot & (VM_PROT_WRITE | VM_PROT_EXECUTE)) == (VM_PROT_WRITE | VM_PROT_EXECUTE) {
                let segname = decode_fixed_name(&slice[pos + 8..pos + 24]);
                wx_sections.push(segname);
            }
        }

        pos += cmdsize;
    }

    let mut signed = false;
    let mut signature_kind: Option<String> = None;
    let mut signers: Vec<String> = Vec::new();
    let mut team_id: Option<String> = None;
    let mut identifier: Option<String> = None;
    let mut cdhash: Option<String> = None;
    let mut sig_flags: Vec<String> = Vec::new();
    let mut entitlements: Option<String> = None;

    if let Some((dataoff, datasize)) = code_sig_range {
        if let Some(end) = dataoff.checked_add(datasize) {
            if let Some(cs_blob) = slice.get(dataoff..slice.len().min(end)) {
                if let Some(parsed) = parse_superblob(cs_blob) {
                    signed = true;
                    signature_kind = Some("macho-codesig".to_string());
                    signers = parsed.signers;
                    team_id = parsed.team_id;
                    identifier = parsed.identifier;
                    cdhash = parsed.cdhash;
                    sig_flags = parsed.sig_flags;
                    entitlements = parsed.entitlements;
                }
            }
        }
    }

    let summary = build_macho_summary(
        &arch,
        is_fat,
        signed,
        identifier.as_deref(),
        team_id.as_deref(),
        &sig_flags,
        pie,
        &wx_sections,
    );

    Ok(SigHardeningReport {
        path: label.to_string(),
        format: "macho".to_string(),
        signed,
        signature_kind,
        signers,
        team_id,
        identifier,
        cdhash,
        key_id: None,
        sig_flags,
        entitlements,
        modinfo: Vec::new(),
        hardening,
        wx_sections,
        checksum_valid: None,
        summary,
    })
}

struct ParsedCodeSig {
    signers: Vec<String>,
    team_id: Option<String>,
    identifier: Option<String>,
    cdhash: Option<String>,
    sig_flags: Vec<String>,
    entitlements: Option<String>,
}

struct ParsedCodeDir {
    identifier: Option<String>,
    team_id: Option<String>,
    hash_type: u8,
    hash_type_name: String,
    cdhash: String,
    flags: Vec<String>,
}

fn parse_superblob(cs_blob: &[u8]) -> Option<ParsedCodeSig> {
    if cs_blob.len() < 12 {
        return None;
    }
    let magic = read_u32_be(cs_blob, 0)?;
    if magic != CSMAGIC_EMBEDDED_SIGNATURE {
        return None;
    }
    let declared_len = read_u32_be(cs_blob, 4)? as usize;
    let effective_len = cs_blob.len().min(declared_len);
    let blob = cs_blob.get(..effective_len)?;
    let count = (read_u32_be(blob, 8)? as usize).min(MAX_SUPERBLOB_ENTRIES);

    let mut chosen_cd: Option<ParsedCodeDir> = None;
    let mut entitlements: Option<String> = None;
    let mut signers: Vec<String> = Vec::new();

    for idx in 0..count {
        let entry_off = 12usize.checked_add(idx.checked_mul(8)?)?;
        if entry_off.checked_add(8).is_none_or(|e| e > blob.len()) {
            break;
        }
        let _slot_type = read_u32_be(blob, entry_off)?;
        let offset = read_u32_be(blob, entry_off + 4)? as usize;
        if offset.checked_add(8).is_none_or(|e| e > blob.len()) {
            continue;
        }
        let sub_magic = read_u32_be(blob, offset)?;
        let sub_len = read_u32_be(blob, offset + 4)? as usize;
        if sub_len < 8 {
            continue;
        }
        let Some(sub_end) = offset.checked_add(sub_len) else {
            continue;
        };
        let Some(sub_bytes) = blob.get(offset..blob.len().min(sub_end)) else {
            continue;
        };

        match sub_magic {
            CSMAGIC_CODEDIRECTORY => {
                if let Some(cd) = parse_code_directory(sub_bytes) {
                    // Prefer SHA-256 (hash_type == 2) when both SHA-1 and SHA-256 CodeDirectories exist.
                    let should_replace = match &chosen_cd {
                        None => true,
                        Some(existing) => existing.hash_type != 2 && cd.hash_type == 2,
                    };
                    if should_replace {
                        chosen_cd = Some(cd);
                    }
                }
            }
            CSMAGIC_EMBEDDED_ENTITLEMENTS => {
                if entitlements.is_none() && sub_bytes.len() > 8 {
                    let xml_raw = &sub_bytes[8..];
                    let trimmed = trim_trailing_nuls(xml_raw);
                    if !trimmed.is_empty() {
                        let text = String::from_utf8_lossy(trimmed);
                        entitlements = Some(cap_utf8(&text, MAX_ENTITLEMENTS_BYTES));
                    }
                }
            }
            CSMAGIC_BLOBWRAPPER => {
                if sub_bytes.len() > 8 {
                    for name in asn1::extract_x509_names(&sub_bytes[8..]) {
                        if !signers.contains(&name) {
                            signers.push(name);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let (identifier, team_id, cdhash, sig_flags) = match chosen_cd {
        Some(mut cd) => {
            cd.flags.push(format!("hash_type={}", cd.hash_type_name));
            (cd.identifier, cd.team_id, Some(cd.cdhash), cd.flags)
        }
        None => (None, None, None, Vec::new()),
    };

    Some(ParsedCodeSig {
        signers,
        team_id,
        identifier,
        cdhash,
        sig_flags,
        entitlements,
    })
}

fn parse_code_directory(cd: &[u8]) -> Option<ParsedCodeDir> {
    if cd.len() < 44 {
        return None;
    }
    let version = read_u32_be(cd, 8)?;
    let flags_bits = read_u32_be(cd, 12)?;
    let ident_offset = read_u32_be(cd, 20)? as usize;
    let hash_type = cd[37];

    let identifier = if ident_offset > 0 && ident_offset < cd.len() {
        read_cstr_bounded(cd, ident_offset, 512)
    } else {
        None
    };

    // teamOffset was added in CS_CodeDirectory version 0x20200 at byte offset 48.
    let team_id = if version >= 0x0002_0200 && cd.len() >= 52 {
        let team_offset = read_u32_be(cd, 48).unwrap_or(0) as usize;
        if team_offset > 0 && team_offset < cd.len() {
            read_cstr_bounded(cd, team_offset, 128)
        } else {
            None
        }
    } else {
        None
    };

    let hash_type_name = match hash_type {
        1 => "SHA-1".to_string(),
        2 => "SHA-256".to_string(),
        3 => "SHA-256-truncated".to_string(),
        4 => "SHA-384".to_string(),
        other => format!("unknown({other})"),
    };

    let mut flags = Vec::new();
    if (flags_bits & CS_HOST) != 0 {
        flags.push("host".to_string());
    }
    if (flags_bits & CS_ADHOC) != 0 {
        flags.push("adhoc".to_string());
    }
    if (flags_bits & CS_KILL) != 0 {
        flags.push("kill".to_string());
    }
    if (flags_bits & CS_RESTRICT) != 0 {
        flags.push("restrict".to_string());
    }
    if (flags_bits & CS_ENFORCEMENT) != 0 {
        flags.push("enforcement".to_string());
    }
    if (flags_bits & CS_REQUIRE_LV) != 0 {
        flags.push("require_lv".to_string());
    }
    if (flags_bits & CS_RUNTIME) != 0 {
        flags.push("runtime".to_string());
    }
    if (flags_bits & CS_LINKER_SIGNED) != 0 {
        flags.push("linker_signed".to_string());
    }

    let cdhash = fd_project::sha256::hex(cd);

    Some(ParsedCodeDir {
        identifier,
        team_id,
        hash_type,
        hash_type_name,
        cdhash,
        flags,
    })
}

fn read_cstr_bounded(buf: &[u8], offset: usize, max_len: usize) -> Option<String> {
    let rest = buf.get(offset..)?;
    let len = rest.iter().position(|&b| b == 0).unwrap_or(rest.len()).min(max_len);
    if len == 0 {
        return None;
    }
    let s = std::str::from_utf8(&rest[..len]).ok()?.trim();
    if s.is_empty() { None } else { Some(s.to_string()) }
}

fn trim_trailing_nuls(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == 0 {
        end -= 1;
    }
    &bytes[..end]
}

fn cap_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn decode_fixed_name(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let s = String::from_utf8_lossy(&raw[..end]);
    let trimmed = s.trim();
    if trimmed.is_empty() { "<unnamed>".to_string() } else { trimmed.to_string() }
}

fn macho_arch_name(cputype: u32, cpusubtype: u32) -> String {
    match cputype {
        CPU_TYPE_ARM64 => {
            if (cpusubtype & 0x00FF_FFFF) == CPU_SUBTYPE_ARM64E {
                "arm64e".to_string()
            } else {
                "arm64".to_string()
            }
        }
        CPU_TYPE_X86_64 => "x86_64".to_string(),
        other => format!("0x{other:08x}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_macho_summary(
    arch: &str,
    is_fat: bool,
    signed: bool,
    identifier: Option<&str>,
    team_id: Option<&str>,
    sig_flags: &[String],
    pie: bool,
    wx: &[String],
) -> String {
    let kind = if is_fat { format!("Mach-O FAT ({arch})") } else { format!("Mach-O ({arch})") };
    let sig_part = if signed {
        let mut details = Vec::new();
        if let Some(id) = identifier {
            details.push(format!("id={id}"));
        }
        if let Some(team) = team_id {
            details.push(format!("team={team}"));
        }
        if sig_flags.iter().any(|f| f == "runtime") {
            details.push("hardened-runtime".to_string());
        } else if sig_flags.iter().any(|f| f == "adhoc") {
            details.push("adhoc".to_string());
        }
        if details.is_empty() {
            "signed".to_string()
        } else {
            format!("signed ({})", details.join(", "))
        }
    } else {
        "unsigned".to_string()
    };
    let wx_part = if wx.is_empty() {
        "wx=0".to_string()
    } else {
        format!("wx={} ({})", wx.len(), wx.join(","))
    };
    format!("{kind}, {sig_part}, pie={pie}, {wx_part}")
}
