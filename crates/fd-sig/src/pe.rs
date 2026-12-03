//! Read-only Windows PE / `.sys` / `.exe` / `.dll` hardening and Authenticode inspector.

use crate::{SigHardeningReport, asn1, read_u16_le, read_u32_le};

const PE_MAGIC_PE32: u16 = 0x010B;
const PE_MAGIC_PE32_PLUS: u16 = 0x020B;

// DllCharacteristics bitflags
const IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA: u16 = 0x0020;
const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
const IMAGE_DLLCHARACTERISTICS_FORCE_INTEGRITY: u16 = 0x0080;
const IMAGE_DLLCHARACTERISTICS_NX_COMPAT: u16 = 0x0100;
const IMAGE_DLLCHARACTERISTICS_NO_SEH: u16 = 0x0400;
const IMAGE_DLLCHARACTERISTICS_GUARD_CF: u16 = 0x4000;

// Section characteristics
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

// WIN_CERTIFICATE wCertificateType values
const WIN_CERT_TYPE_X509: u16 = 0x0001;
const WIN_CERT_TYPE_PKCS_SIGNED_DATA: u16 = 0x0002;
const WIN_CERT_TYPE_RESERVED_1: u16 = 0x0003;
const WIN_CERT_TYPE_TS_STACK_SIGNED: u16 = 0x0004;

/// Maximum number of `WIN_CERTIFICATE` entries walked in the Security Directory.
const MAX_CERTS: usize = 32;
/// Maximum number of PE sections scanned.
const MAX_SECTIONS: usize = 512;

/// Returns `true` if `bytes` begins with a DOS `MZ` header whose `e_lfanew` points to `PE\0\0`.
pub(crate) fn looks_like_pe(bytes: &[u8]) -> bool {
    if bytes.len() < 0x40 || &bytes[0..2] != b"MZ" {
        return false;
    }
    let Some(pe_off) = read_u32_le(bytes, 0x3C).map(|v| v as usize) else {
        return false;
    };
    bytes.get(pe_off..pe_off.saturating_add(4)) == Some(b"PE\0\0")
}

/// Computes the standard Windows PE 16-bit fold-with-carry checksum (`CheckSumMappedFile`),
/// zeroing the 4-byte `CheckSum` field at `checksum_offset..checksum_offset + 4`.
pub fn compute_pe_checksum(bytes: &[u8], checksum_offset: usize) -> u32 {
    let mut sum: u64 = 0;
    let mut i = 0usize;
    let len = bytes.len();
    let cs_end = checksum_offset.saturating_add(4);

    while i < len {
        let b0 = if i >= checksum_offset && i < cs_end { 0 } else { bytes[i] };
        let b1 = if i + 1 < len {
            if i + 1 >= checksum_offset && i + 1 < cs_end { 0 } else { bytes[i + 1] }
        } else {
            0
        };
        let word = u64::from(u16::from_le_bytes([b0, b1]));
        sum += word;
        sum = (sum & 0xFFFF) + (sum >> 16);
        i += 2;
    }
    sum = (sum & 0xFFFF) + (sum >> 16);
    ((sum as u32) & 0xFFFF).wrapping_add(len as u32)
}

pub(crate) fn inspect(bytes: &[u8], label: &str) -> Result<SigHardeningReport, String> {
    if !looks_like_pe(bytes) {
        return Err("not a valid PE image".to_string());
    }
    let pe_off = read_u32_le(bytes, 0x3C).ok_or("truncated DOS header")? as usize;
    let coff_off = pe_off.checked_add(4).ok_or("PE header offset overflow")?;
    if coff_off.checked_add(20).is_none_or(|end| end > bytes.len()) {
        return Err("truncated COFF header".to_string());
    }

    let machine = read_u16_le(bytes, coff_off).ok_or("truncated COFF machine")?;
    let num_sections = usize::from(read_u16_le(bytes, coff_off + 2).ok_or("truncated NumberOfSections")?);
    let size_of_optional = usize::from(read_u16_le(bytes, coff_off + 16).ok_or("truncated SizeOfOptionalHeader")?);

    let opt_off = coff_off + 20;
    let opt_end = opt_off.checked_add(size_of_optional).ok_or("optional header overflow")?;
    if opt_end > bytes.len() {
        return Err("truncated PE optional header".to_string());
    }

    let mut hardening: Vec<(String, String)> = Vec::new();
    hardening.push(("machine".to_string(), machine_name(machine)));

    let mut checksum_valid: Option<bool> = None;
    let mut section_alignment: u32 = 0;
    let mut subsystem_name = "Unknown".to_string();
    let mut security_dir: Option<(usize, usize)> = None;

    if size_of_optional >= 2 {
        let magic = read_u16_le(bytes, opt_off).ok_or("truncated optional magic")?;
        let (is_pe32_plus, dd_base_rel, num_rva_rel) = match magic {
            PE_MAGIC_PE32 => (false, 96usize, 92usize),
            PE_MAGIC_PE32_PLUS => (true, 112usize, 108usize),
            other => return Err(format!("unsupported PE optional header magic 0x{other:04x}")),
        };
        hardening.push((
            "pe_format".to_string(),
            if is_pe32_plus { "PE32+".to_string() } else { "PE32".to_string() },
        ));

        if size_of_optional >= 40 {
            section_alignment = read_u32_le(bytes, opt_off + 32).unwrap_or(0);
            hardening.push(("section_alignment".to_string(), format!("0x{section_alignment:x}")));
        }

        if size_of_optional >= 68 {
            let cs_off = opt_off + 64;
            let header_cs = read_u32_le(bytes, cs_off).unwrap_or(0);
            let computed_cs = compute_pe_checksum(bytes, cs_off);
            let valid = header_cs != 0 && header_cs == computed_cs;
            checksum_valid = Some(valid);
            hardening.push(("header_checksum".to_string(), format!("0x{header_cs:08x}")));
            hardening.push(("computed_checksum".to_string(), format!("0x{computed_cs:08x}")));
        }

        if size_of_optional >= 72 {
            let subsys = read_u16_le(bytes, opt_off + 68).unwrap_or(0);
            subsystem_name = pe_subsystem_name(subsys);
            hardening.push(("subsystem".to_string(), subsystem_name.clone()));

            let dll_chars = read_u16_le(bytes, opt_off + 70).unwrap_or(0);
            let flag = |mask: u16| if (dll_chars & mask) != 0 { "true" } else { "false" }.to_string();
            hardening.push(("dynamic_base".to_string(), flag(IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE)));
            hardening.push(("high_entropy_va".to_string(), flag(IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA)));
            hardening.push(("force_integrity".to_string(), flag(IMAGE_DLLCHARACTERISTICS_FORCE_INTEGRITY)));
            hardening.push(("nx_compat".to_string(), flag(IMAGE_DLLCHARACTERISTICS_NX_COMPAT)));
            hardening.push(("no_seh".to_string(), flag(IMAGE_DLLCHARACTERISTICS_NO_SEH)));
            hardening.push(("guard_cf".to_string(), flag(IMAGE_DLLCHARACTERISTICS_GUARD_CF)));
        }

        // DataDirectory[4] = IMAGE_DIRECTORY_ENTRY_SECURITY (uses FILE OFFSET, not RVA).
        if size_of_optional >= dd_base_rel + 5 * 8 {
            let num_dirs = read_u32_le(bytes, opt_off + num_rva_rel).unwrap_or(0);
            if num_dirs > 4 {
                let dd4_off = opt_off + dd_base_rel + 4 * 8;
                let file_off = read_u32_le(bytes, dd4_off).unwrap_or(0) as usize;
                let size = read_u32_le(bytes, dd4_off + 4).unwrap_or(0) as usize;
                if file_off != 0 && size >= 8 {
                    security_dir = Some((file_off, size));
                }
            }
        }
    }

    // Scan section headers for W+X sections.
    let mut wx_sections = Vec::new();
    let sec_table_off = opt_end;
    let sec_count = num_sections.min(MAX_SECTIONS);
    for idx in 0..sec_count {
        let Some(off) = sec_table_off.checked_add(idx * 40) else {
            break;
        };
        if off.checked_add(40).is_none_or(|end| end > bytes.len()) {
            break;
        }
        let chars = read_u32_le(bytes, off + 36).unwrap_or(0);
        if (chars & (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE))
            == (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE)
        {
            let name = decode_section_name(&bytes[off..off + 8]);
            wx_sections.push(name);
        }
    }

    let page_aligned = section_alignment >= 0x1000 && section_alignment.is_multiple_of(0x1000);
    let hvci_compatible = wx_sections.is_empty() && page_aligned;
    hardening.push(("hvci_compatible".to_string(), hvci_compatible.to_string()));

    // Parse Security Directory (WIN_CERTIFICATE entries).
    let mut signed = false;
    let mut signature_kind: Option<String> = None;
    let mut signers: Vec<String> = Vec::new();
    let mut sig_flags: Vec<String> = Vec::new();

    if let Some((sec_off, sec_size)) = security_dir {
        if sec_off < bytes.len() {
            let dir_end = bytes.len().min(sec_off.saturating_add(sec_size));
            let mut pos = sec_off;
            let mut cert_count = 0usize;

            while pos.checked_add(8).is_some_and(|hdr_end| hdr_end <= dir_end) && cert_count < MAX_CERTS {
                let dw_len = read_u32_le(bytes, pos).unwrap_or(0) as usize;
                let w_rev = read_u16_le(bytes, pos + 4).unwrap_or(0);
                let w_type = read_u16_le(bytes, pos + 6).unwrap_or(0);
                if dw_len < 8 {
                    break;
                }
                let entry_end = dir_end.min(pos.saturating_add(dw_len));
                let payload = &bytes[pos + 8..entry_end];

                signed = true;
                cert_count += 1;

                let type_label = match w_type {
                    WIN_CERT_TYPE_X509 => {
                        if signature_kind.is_none() {
                            signature_kind = Some("authenticode-x509".to_string());
                        }
                        "x509"
                    }
                    WIN_CERT_TYPE_PKCS_SIGNED_DATA => {
                        signature_kind = Some("authenticode-pkcs7".to_string());
                        "pkcs_signed_data"
                    }
                    WIN_CERT_TYPE_RESERVED_1 => {
                        if signature_kind.is_none() {
                            signature_kind = Some("authenticode-reserved".to_string());
                        }
                        "reserved_1"
                    }
                    WIN_CERT_TYPE_TS_STACK_SIGNED => {
                        if signature_kind.is_none() {
                            signature_kind = Some("authenticode-ts-stack".to_string());
                        }
                        "ts_stack_signed"
                    }
                    _ => {
                        if signature_kind.is_none() {
                            signature_kind = Some(format!("authenticode-0x{w_type:04x}"));
                        }
                        "unknown"
                    }
                };

                let rev_flag = format!("rev=0x{w_rev:04x}");
                if !sig_flags.contains(&rev_flag) {
                    sig_flags.push(rev_flag);
                }
                let type_flag = format!("type={type_label}");
                if !sig_flags.contains(&type_flag) {
                    sig_flags.push(type_flag);
                }

                for name in asn1::extract_x509_names(payload) {
                    if !signers.contains(&name) {
                        signers.push(name);
                    }
                }

                // WIN_CERTIFICATE entries are 8-byte aligned.
                let aligned_step = (dw_len.saturating_add(7)) & !7;
                if aligned_step == 0 {
                    break;
                }
                let Some(next) = pos.checked_add(aligned_step) else {
                    break;
                };
                if next <= pos || next >= dir_end {
                    break;
                }
                pos = next;
            }
        }
    }

    let summary = build_pe_summary(
        &subsystem_name,
        signed,
        &signers,
        hvci_compatible,
        &wx_sections,
        checksum_valid,
    );

    Ok(SigHardeningReport {
        path: label.to_string(),
        format: "pe".to_string(),
        signed,
        signature_kind,
        signers,
        team_id: None,
        identifier: None,
        cdhash: None,
        key_id: None,
        sig_flags,
        entitlements: None,
        modinfo: Vec::new(),
        hardening,
        wx_sections,
        checksum_valid,
        summary,
    })
}

fn build_pe_summary(
    subsystem: &str,
    signed: bool,
    signers: &[String],
    hvci: bool,
    wx: &[String],
    checksum_valid: Option<bool>,
) -> String {
    let sig_part = if signed {
        if let Some(first) = signers.first() {
            format!("signed ({first})")
        } else {
            "signed".to_string()
        }
    } else {
        "unsigned".to_string()
    };
    let cs_part = match checksum_valid {
        Some(true) => "checksum=ok",
        Some(false) => "checksum=invalid",
        None => "checksum=n/a",
    };
    let wx_part = if wx.is_empty() {
        "wx=0".to_string()
    } else {
        format!("wx={} ({})", wx.len(), wx.join(","))
    };
    format!("PE ({subsystem}), {sig_part}, {cs_part}, hvci={hvci}, {wx_part}")
}

fn decode_section_name(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let s = String::from_utf8_lossy(&raw[..end]);
    let trimmed = s.trim();
    if trimmed.is_empty() { "<unnamed>".to_string() } else { trimmed.to_string() }
}

fn machine_name(machine: u16) -> String {
    match machine {
        0x014C => "x86".to_string(),
        0x8664 => "x86_64".to_string(),
        0xAA64 => "arm64".to_string(),
        0x01C4 => "armnt".to_string(),
        other => format!("0x{other:04x}"),
    }
}

fn pe_subsystem_name(subsys: u16) -> String {
    match subsys {
        0 => "Unknown".to_string(),
        1 => "Native".to_string(),
        2 => "WindowsGui".to_string(),
        3 => "WindowsCui".to_string(),
        5 => "Os2Cui".to_string(),
        7 => "PosixCui".to_string(),
        8 => "NativeWindows".to_string(),
        9 => "WindowsCeGui".to_string(),
        10 => "EfiApplication".to_string(),
        11 => "EfiBootServiceDriver".to_string(),
        12 => "EfiRuntimeDriver".to_string(),
        13 => "EfiRom".to_string(),
        14 => "Xbox".to_string(),
        16 => "WindowsBootApplication".to_string(),
        other => format!("Unknown({other})"),
    }
}
