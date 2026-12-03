//! Read-only Linux ELF64 / `.ko` hardening, `.modinfo`, and module-signature inspector.

use crate::{SigHardeningReport, asn1};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ELFDATA2MSB: u8 = 2;

const ET_REL: u16 = 1;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;

const PT_DYNAMIC: u32 = 2;
const PT_GNU_STACK: u32 = 0x6474_E551;
const PT_GNU_RELRO: u32 = 0x6474_E552;
const PF_X: u32 = 0x1;

const SHT_STRTAB: u32 = 3;
const SHT_DYNAMIC: u32 = 6;
const SHF_WRITE: u64 = 0x1;
const SHF_EXECINSTR: u64 = 0x4;

const DT_NULL: i64 = 0;
const DT_BIND_NOW: i64 = 24;
const DT_FLAGS: i64 = 30;
const DT_FLAGS_1: i64 = 0x6FFF_FFFB;
const DF_BIND_NOW: u64 = 0x8;
const DF_1_NOW: u64 = 0x1;

/// Exact 28-byte Linux kernel module signature magic trailer (`MODULE_SIG_STRING`).
const MODULE_SIG_MAGIC: &[u8; 28] = b"~Module signature appended~\n";
/// Size of `struct module_signature` preceding `MODULE_SIG_MAGIC`.
const MODULE_SIG_STRUCT_LEN: usize = 12;

const MAX_PHDRS: usize = 2048;
const MAX_SHDRS: usize = 4096;
const MAX_DYN_ENTRIES: usize = 65_536;
const MAX_MODINFO_BYTES: usize = 1024 * 1024;
const MAX_STRTAB_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn u16(self, data: &[u8], off: usize) -> Option<u16> {
        let b: [u8; 2] = data.get(off..off.checked_add(2)?)?.try_into().ok()?;
        Some(match self {
            Endian::Little => u16::from_le_bytes(b),
            Endian::Big => u16::from_be_bytes(b),
        })
    }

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

    fn i64(self, data: &[u8], off: usize) -> Option<i64> {
        let b: [u8; 8] = data.get(off..off.checked_add(8)?)?.try_into().ok()?;
        Some(match self {
            Endian::Little => i64::from_le_bytes(b),
            Endian::Big => i64::from_be_bytes(b),
        })
    }
}

pub(crate) fn looks_like_elf(bytes: &[u8]) -> bool {
    bytes.len() >= 16 && bytes[0..4] == ELF_MAGIC
}

/// Gracefully identifies compressed Linux kernel module archives (`.ko.zst`, `.ko.xz`, `.ko.gz`).
pub(crate) fn detect_compressed_ko(bytes: &[u8], label: &str) -> Option<&'static str> {
    let lower = label.to_ascii_lowercase();
    if bytes.len() >= 4 && bytes[0..4] == [0x28, 0xB5, 0x2F, 0xFD] && lower.ends_with(".ko.zst") {
        return Some("zstd");
    }
    if bytes.len() >= 6 && bytes[0..6] == [0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00] && lower.ends_with(".ko.xz") {
        return Some("xz");
    }
    if bytes.len() >= 2 && bytes[0..2] == [0x1F, 0x8B] && lower.ends_with(".ko.gz") {
        return Some("gzip");
    }
    None
}

pub(crate) fn inspect_compressed_ko(label: &str, compression: &'static str) -> SigHardeningReport {
    SigHardeningReport {
        path: label.to_string(),
        format: "elf-ko".to_string(),
        signed: false,
        signature_kind: None,
        signers: Vec::new(),
        team_id: None,
        identifier: None,
        cdhash: None,
        key_id: None,
        sig_flags: Vec::new(),
        entitlements: None,
        modinfo: Vec::new(),
        hardening: vec![("compression".to_string(), compression.to_string())],
        wx_sections: Vec::new(),
        checksum_valid: None,
        summary: format!(
            "Linux kernel module (.ko.{compression}): compressed container detected; decompress to inspect ELF hardening, .modinfo, and module signature trailer"
        ),
    }
}

pub(crate) fn inspect(bytes: &[u8], label: &str) -> Result<SigHardeningReport, String> {
    if !looks_like_elf(bytes) {
        return Err("not a valid ELF image".to_string());
    }

    let ei_class = bytes[4];
    let ei_data = bytes[5];
    let endian = match ei_data {
        ELFDATA2LSB => Endian::Little,
        ELFDATA2MSB => Endian::Big,
        other => return Err(format!("unsupported ELF data encoding {other}")),
    };

    if ei_class != ELFCLASS64 {
        return Ok(SigHardeningReport {
            path: label.to_string(),
            format: "elf".to_string(),
            signed: false,
            signature_kind: None,
            signers: Vec::new(),
            team_id: None,
            identifier: None,
            cdhash: None,
            key_id: None,
            sig_flags: Vec::new(),
            entitlements: None,
            modinfo: Vec::new(),
            hardening: vec![("elf_class".to_string(), format!("class({ei_class})"))],
            wx_sections: Vec::new(),
            checksum_valid: None,
            summary: format!("ELF (non-64-bit class {ei_class}): read-only header recognized"),
        });
    }

    if bytes.len() < 64 {
        return Err("truncated ELF64 header".to_string());
    }

    let e_type = endian.u16(bytes, 16).ok_or("truncated e_type")?;
    let e_machine = endian.u16(bytes, 18).ok_or("truncated e_machine")?;
    let e_phoff = endian.u64(bytes, 32).ok_or("truncated e_phoff")? as usize;
    let e_shoff = endian.u64(bytes, 40).ok_or("truncated e_shoff")? as usize;
    let e_phentsize = usize::from(endian.u16(bytes, 54).ok_or("truncated e_phentsize")?);
    let e_phnum = usize::from(endian.u16(bytes, 56).ok_or("truncated e_phnum")?);
    let e_shentsize = usize::from(endian.u16(bytes, 58).ok_or("truncated e_shentsize")?);
    let e_shnum = usize::from(endian.u16(bytes, 60).ok_or("truncated e_shnum")?);
    let e_shstrndx = usize::from(endian.u16(bytes, 62).ok_or("truncated e_shstrndx")?);

    // Program header inspection: PT_GNU_STACK, PT_GNU_RELRO, PT_DYNAMIC.
    let mut has_gnu_stack = false;
    let mut gnu_stack_exec = false;
    let mut has_relro = false;
    let mut bind_now = false;

    if e_phoff > 0 && e_phentsize >= 56 && e_phnum > 0 {
        let count = e_phnum.min(MAX_PHDRS);
        for i in 0..count {
            let Some(off) = i.checked_mul(e_phentsize).and_then(|d| e_phoff.checked_add(d)) else {
                break;
            };
            if off.checked_add(56).is_none_or(|end| end > bytes.len()) {
                break;
            }
            let p_type = endian.u32(bytes, off).unwrap_or(0);
            let p_flags = endian.u32(bytes, off + 4).unwrap_or(0);
            let p_offset = endian.u64(bytes, off + 8).unwrap_or(0) as usize;
            let p_filesz = endian.u64(bytes, off + 32).unwrap_or(0) as usize;

            match p_type {
                PT_GNU_STACK => {
                    has_gnu_stack = true;
                    if (p_flags & PF_X) != 0 {
                        gnu_stack_exec = true;
                    }
                }
                PT_GNU_RELRO => {
                    has_relro = true;
                }
                PT_DYNAMIC => {
                    if scan_dynamic_bind_now(bytes, endian, p_offset, p_filesz) {
                        bind_now = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Section header inspection: .shstrtab, .modinfo, .dynstr/.strtab, W+X sections, SHT_DYNAMIC fallback.
    let mut wx_sections = Vec::new();
    let mut modinfo: Vec<(String, String)> = Vec::new();
    let mut has_modinfo = false;
    let mut stack_canary = false;

    let shstrtab = resolve_shstrtab(bytes, endian, e_shoff, e_shentsize, e_shnum, e_shstrndx);

    if e_shoff > 0 && e_shentsize >= 64 && e_shnum > 0 {
        let count = e_shnum.min(MAX_SHDRS);
        for i in 0..count {
            let Some(off) = i.checked_mul(e_shentsize).and_then(|d| e_shoff.checked_add(d)) else {
                break;
            };
            if off.checked_add(64).is_none_or(|end| end > bytes.len()) {
                break;
            }
            let sh_name = endian.u32(bytes, off).unwrap_or(0) as usize;
            let sh_type = endian.u32(bytes, off + 4).unwrap_or(0);
            let sh_flags = endian.u64(bytes, off + 8).unwrap_or(0);
            let sh_offset = endian.u64(bytes, off + 24).unwrap_or(0) as usize;
            let sh_size = endian.u64(bytes, off + 32).unwrap_or(0) as usize;

            let sec_name = shstrtab
                .and_then(|tab| read_cstr(tab, sh_name))
                .unwrap_or_else(|| format!("section_{i}"));

            if (sh_flags & (SHF_WRITE | SHF_EXECINSTR)) == (SHF_WRITE | SHF_EXECINSTR) {
                wx_sections.push(sec_name.clone());
            }

            if sec_name == ".modinfo" {
                has_modinfo = true;
                if let Some(sec_bytes) = bounded_slice(bytes, sh_offset, sh_size, MAX_MODINFO_BYTES) {
                    parse_modinfo(sec_bytes, &mut modinfo);
                }
            }

            if !stack_canary && (sec_name == ".dynstr" || sec_name == ".strtab" || (sh_type == SHT_STRTAB && i != e_shstrndx)) {
                if let Some(str_bytes) = bounded_slice(bytes, sh_offset, sh_size, MAX_STRTAB_BYTES) {
                    if contains_stack_chk_fail(str_bytes) {
                        stack_canary = true;
                    }
                }
            }

            if !bind_now && sh_type == SHT_DYNAMIC {
                if scan_dynamic_bind_now(bytes, endian, sh_offset, sh_size) {
                    bind_now = true;
                }
            }
        }
    }

    // Check Linux kernel module signature trailer at EOF.
    let mod_sig = parse_module_signature_trailer(bytes);
    let signed = mod_sig.is_some();

    let is_ko = has_modinfo
        || signed
        || (e_type == ET_REL && label.to_ascii_lowercase().ends_with(".ko"));
    let format = if is_ko { "elf-ko" } else { "elf" };

    let pie = e_type == ET_DYN;
    let nx = has_gnu_stack && !gnu_stack_exec;
    let relro = if has_relro && bind_now {
        "full"
    } else if has_relro {
        "partial"
    } else {
        "none"
    };

    let mut hardening = vec![
        ("elf_type".to_string(), elf_type_name(e_type)),
        ("machine".to_string(), elf_machine_name(e_machine)),
        ("pie".to_string(), pie.to_string()),
        ("nx".to_string(), nx.to_string()),
        ("relro".to_string(), relro.to_string()),
        ("stack_canary".to_string(), stack_canary.to_string()),
    ];
    if !has_gnu_stack {
        hardening.push(("gnu_stack_present".to_string(), "false".to_string()));
    }

    let (signature_kind, signers, key_id, sig_flags) = match mod_sig {
        Some(sig) => (
            Some("linux-module-sig".to_string()),
            sig.signers,
            sig.key_id_hex,
            sig.flags,
        ),
        None => (None, Vec::new(), None, Vec::new()),
    };

    let summary = build_elf_summary(format, pie, nx, relro, stack_canary, signed, &signers, &wx_sections);

    Ok(SigHardeningReport {
        path: label.to_string(),
        format: format.to_string(),
        signed,
        signature_kind,
        signers,
        team_id: None,
        identifier: None,
        cdhash: None,
        key_id,
        sig_flags,
        entitlements: None,
        modinfo,
        hardening,
        wx_sections,
        checksum_valid: None,
        summary,
    })
}

struct ModuleSigInfo {
    signers: Vec<String>,
    key_id_hex: Option<String>,
    flags: Vec<String>,
}

fn parse_module_signature_trailer(bytes: &[u8]) -> Option<ModuleSigInfo> {
    let trailer_len = MODULE_SIG_MAGIC.len() + MODULE_SIG_STRUCT_LEN;
    if bytes.len() < trailer_len {
        return None;
    }
    let magic_off = bytes.len() - MODULE_SIG_MAGIC.len();
    if &bytes[magic_off..] != MODULE_SIG_MAGIC {
        return None;
    }

    let struct_off = magic_off - MODULE_SIG_STRUCT_LEN;
    let algo = bytes[struct_off];
    let hash = bytes[struct_off + 1];
    let id_type = bytes[struct_off + 2];
    let signer_len = usize::from(bytes[struct_off + 3]);
    let key_id_len = usize::from(bytes[struct_off + 4]);
    let sig_len = u32::from_be_bytes([
        bytes[struct_off + 8],
        bytes[struct_off + 9],
        bytes[struct_off + 10],
        bytes[struct_off + 11],
    ]) as usize;

    let id_type_name = match id_type {
        0 => "PGP".to_string(),
        1 => "X.509".to_string(),
        2 => "PKCS#7".to_string(),
        other => format!("unknown({other})"),
    };

    let mut flags = vec![
        format!("id_type={id_type_name}"),
        format!("sig_len={sig_len}"),
    ];
    if algo != 0 {
        flags.push(format!("algo={algo}"));
    }
    if hash != 0 {
        flags.push(format!("hash={hash}"));
    }

    let mut signers = Vec::new();
    let mut key_id_hex = None;

    // Layout before struct module_signature: [signer (signer_len)][key_id (key_id_len)][sig (sig_len)]
    let total_payload = signer_len
        .checked_add(key_id_len)
        .and_then(|v| v.checked_add(sig_len));
    if let Some(total) = total_payload {
        if total <= struct_off {
            let sig_off = struct_off - sig_len;
            let key_id_off = sig_off - key_id_len;
            let signer_off = key_id_off - signer_len;

            if signer_len > 0 {
                let raw_signer = &bytes[signer_off..key_id_off];
                let s = String::from_utf8_lossy(raw_signer).trim_matches('\0').trim().to_string();
                if !s.is_empty() {
                    signers.push(s);
                }
            }

            if key_id_len > 0 {
                key_id_hex = Some(hex_encode(&bytes[key_id_off..sig_off]));
            }

            // Modern Linux kernel PKCS#7 signatures put signer cert inside the DER sig blob
            // with signer_len == 0; extract X.509 CN/O/OU names if present.
            if id_type == 2 && sig_len > 0 {
                for name in asn1::extract_x509_names(&bytes[sig_off..struct_off]) {
                    if !signers.contains(&name) {
                        signers.push(name);
                    }
                }
            }
        }
    }

    Some(ModuleSigInfo { signers, key_id_hex, flags })
}

fn scan_dynamic_bind_now(bytes: &[u8], endian: Endian, offset: usize, size: usize) -> bool {
    let Some(end) = offset.checked_add(size) else {
        return false;
    };
    let end = end.min(bytes.len());
    let mut pos = offset;
    let mut count = 0usize;

    while pos.checked_add(16).is_some_and(|e| e <= end) && count < MAX_DYN_ENTRIES {
        let d_tag = endian.i64(bytes, pos).unwrap_or(0);
        let d_val = endian.u64(bytes, pos + 8).unwrap_or(0);
        if d_tag == DT_NULL {
            break;
        }
        if d_tag == DT_BIND_NOW {
            return true;
        }
        if d_tag == DT_FLAGS && (d_val & DF_BIND_NOW) != 0 {
            return true;
        }
        if d_tag == DT_FLAGS_1 && (d_val & DF_1_NOW) != 0 {
            return true;
        }
        pos += 16;
        count += 1;
    }
    false
}

fn resolve_shstrtab<'a>(
    bytes: &'a [u8],
    endian: Endian,
    e_shoff: usize,
    e_shentsize: usize,
    e_shnum: usize,
    e_shstrndx: usize,
) -> Option<&'a [u8]> {
    if e_shoff == 0 || e_shentsize < 64 || e_shstrndx >= e_shnum {
        return None;
    }
    let off = e_shstrndx.checked_mul(e_shentsize)?.checked_add(e_shoff)?;
    if off.checked_add(64)? > bytes.len() {
        return None;
    }
    let sh_offset = endian.u64(bytes, off + 24)? as usize;
    let sh_size = endian.u64(bytes, off + 32)? as usize;
    bounded_slice(bytes, sh_offset, sh_size, MAX_STRTAB_BYTES)
}

fn parse_modinfo(section: &[u8], out: &mut Vec<(String, String)>) {
    for raw in section.split(|&b| b == 0) {
        if raw.is_empty() {
            continue;
        }
        let Ok(entry) = std::str::from_utf8(raw) else {
            continue;
        };
        let Some((k, v)) = entry.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if key.is_empty() {
            continue;
        }
        if is_tracked_modinfo_key(key) && !out.iter().any(|(ek, ev)| ek == key && ev == val) {
            out.push((key.to_string(), val.to_string()));
        }
    }
}

fn is_tracked_modinfo_key(key: &str) -> bool {
    matches!(
        key,
        "vermagic"
            | "license"
            | "description"
            | "author"
            | "srcversion"
            | "retpoline"
            | "name"
            | "version"
            | "depends"
            | "intree"
            | "signer"
            | "sig_key"
            | "sig_hashalgo"
    )
}

fn contains_stack_chk_fail(strtab: &[u8]) -> bool {
    for entry in strtab.split(|&b| b == 0) {
        if entry == b"__stack_chk_fail"
            || entry == b"__stack_chk_fail_local"
            || entry.starts_with(b"__stack_chk_fail@")
        {
            return true;
        }
    }
    false
}

fn bounded_slice(bytes: &[u8], offset: usize, size: usize, max_len: usize) -> Option<&[u8]> {
    if offset >= bytes.len() {
        return None;
    }
    let clamped = size.min(max_len);
    let end = bytes.len().min(offset.checked_add(clamped)?);
    bytes.get(offset..end)
}

fn read_cstr(table: &[u8], offset: usize) -> Option<String> {
    let rest = table.get(offset..)?;
    let len = rest.iter().position(|&b| b == 0).unwrap_or(rest.len()).min(256);
    std::str::from_utf8(&rest[..len]).ok().map(str::to_string)
}

fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn elf_type_name(e_type: u16) -> String {
    match e_type {
        ET_REL => "ET_REL".to_string(),
        ET_EXEC => "ET_EXEC".to_string(),
        ET_DYN => "ET_DYN".to_string(),
        4 => "ET_CORE".to_string(),
        other => format!("0x{other:04x}"),
    }
}

fn elf_machine_name(e_machine: u16) -> String {
    match e_machine {
        3 => "x86".to_string(),
        40 => "arm".to_string(),
        62 => "x86_64".to_string(),
        183 => "aarch64".to_string(),
        243 => "riscv".to_string(),
        other => format!("0x{other:04x}"),
    }
}

fn build_elf_summary(
    format: &str,
    pie: bool,
    nx: bool,
    relro: &str,
    canary: bool,
    signed: bool,
    signers: &[String],
    wx: &[String],
) -> String {
    let label = if format == "elf-ko" { "ELF64 kernel module (.ko)" } else { "ELF64" };
    let sig_part = if signed {
        if let Some(first) = signers.first() {
            format!("signed ({first})")
        } else {
            "signed".to_string()
        }
    } else {
        "unsigned".to_string()
    };
    let wx_part = if wx.is_empty() {
        "wx=0".to_string()
    } else {
        format!("wx={} ({})", wx.len(), wx.join(","))
    };
    format!("{label}, {sig_part}, pie={pie}, nx={nx}, relro={relro}, canary={canary}, {wx_part}")
}
