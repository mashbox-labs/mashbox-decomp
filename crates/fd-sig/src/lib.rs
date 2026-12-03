//! Pure-Rust, read-only cross-platform code-signature and binary hardening inspector.
//!
//! Supports Windows PE/PE32+ (`.exe`, `.dll`, `.sys`), Linux ELF64 & kernel modules
//! (`.ko`, plus graceful detection of compressed `.ko.zst`/`.ko.xz`/`.ko.gz`), and
//! macOS Mach-O (`arm64`, `arm64e`, `x86_64`, and universal FAT archives).

mod asn1;
mod elf;
mod macho;
mod pe;

use std::fmt::Write as _;
use std::path::Path;

use fd_pipeline::JsonWriter;

pub use pe::compute_pe_checksum;

/// Result of a read-only code-signature and binary hardening inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SigHardeningReport {
    pub path: String,
    /// `"pe"`, `"elf"`, `"elf-ko"`, `"macho"`, or `"unknown"`.
    pub format: String,
    pub signed: bool,
    /// `"authenticode-pkcs7"`, `"linux-module-sig"`, `"macho-codesig"`, etc.
    pub signature_kind: Option<String>,
    pub signers: Vec<String>,
    pub team_id: Option<String>,
    pub identifier: Option<String>,
    pub cdhash: Option<String>,
    pub key_id: Option<String>,
    pub sig_flags: Vec<String>,
    pub entitlements: Option<String>,
    pub modinfo: Vec<(String, String)>,
    /// Key-value hardening properties (e.g. `("pie","true")`, `("nx","true")`,
    /// `("relro","full")`, `("guard_cf","true")`, `("hvci_compatible","true")`).
    pub hardening: Vec<(String, String)>,
    pub wx_sections: Vec<String>,
    pub checksum_valid: Option<bool>,
    pub summary: String,
}

impl SigHardeningReport {
    /// Renders this report as a formatted JSON document via [`fd_pipeline::JsonWriter`].
    pub fn to_json(&self) -> String {
        let mut json = JsonWriter::new();
        json.begin_object();
        json.str_field("path", &self.path);
        json.str_field("format", &self.format);
        json.bool_field("signed", self.signed);
        write_opt_str(&mut json, "signature_kind", self.signature_kind.as_deref());

        json.array_field("signers");
        for s in &self.signers {
            json.str_element(s);
        }
        json.end_array();

        write_opt_str(&mut json, "team_id", self.team_id.as_deref());
        write_opt_str(&mut json, "identifier", self.identifier.as_deref());
        write_opt_str(&mut json, "cdhash", self.cdhash.as_deref());
        write_opt_str(&mut json, "key_id", self.key_id.as_deref());

        json.array_field("sig_flags");
        for f in &self.sig_flags {
            json.str_element(f);
        }
        json.end_array();

        write_opt_str(&mut json, "entitlements", self.entitlements.as_deref());

        json.object_field("modinfo");
        write_unique_kv(&mut json, &self.modinfo);
        json.end_object();

        json.object_field("hardening");
        write_unique_kv(&mut json, &self.hardening);
        json.end_object();

        json.array_field("wx_sections");
        for sec in &self.wx_sections {
            json.str_element(sec);
        }
        json.end_array();

        match self.checksum_valid {
            Some(v) => json.bool_field("checksum_valid", v),
            None => json.null_field("checksum_valid"),
        }

        json.str_field("summary", &self.summary);
        json.end_object();
        json.finish()
    }

    /// Renders this report as a concise human-readable text block.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Path: {}", self.path);
        let _ = writeln!(out, "Format: {}", self.format);
        let _ = writeln!(out, "Summary: {}", self.summary);
        let _ = writeln!(
            out,
            "Signed: {}{}",
            self.signed,
            self.signature_kind
                .as_deref()
                .map(|k| format!(" ({k})"))
                .unwrap_or_default()
        );
        if !self.signers.is_empty() {
            let _ = writeln!(out, "Signers: {}", self.signers.join("; "));
        }
        if let Some(id) = &self.identifier {
            let _ = writeln!(out, "Identifier: {id}");
        }
        if let Some(team) = &self.team_id {
            let _ = writeln!(out, "Team ID: {team}");
        }
        if let Some(cdhash) = &self.cdhash {
            let _ = writeln!(out, "CDHash: {cdhash}");
        }
        if let Some(key_id) = &self.key_id {
            let _ = writeln!(out, "Key ID: {key_id}");
        }
        if !self.sig_flags.is_empty() {
            let _ = writeln!(out, "Signature Flags: {}", self.sig_flags.join(", "));
        }
        if let Some(cs) = self.checksum_valid {
            let _ = writeln!(out, "Checksum Valid: {cs}");
        }
        if !self.hardening.is_empty() {
            let _ = writeln!(out, "Hardening:");
            for (k, v) in &self.hardening {
                let _ = writeln!(out, "  {k}: {v}");
            }
        }
        if !self.wx_sections.is_empty() {
            let _ = writeln!(out, "W+X Sections: {}", self.wx_sections.join(", "));
        }
        if !self.modinfo.is_empty() {
            let _ = writeln!(out, "Modinfo:");
            for (k, v) in &self.modinfo {
                let _ = writeln!(out, "  {k}: {v}");
            }
        }
        if let Some(ent) = &self.entitlements {
            let _ = writeln!(out, "Entitlements:\n{ent}");
        }
        out
    }

    /// Looks up a value by key in `self.hardening`.
    pub fn hardening_value(&self, key: &str) -> Option<&str> {
        self.hardening.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
}

/// Inspects a binary file on disk in strictly read-only mode.
pub fn inspect_file(path: &Path) -> Result<SigHardeningReport, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    inspect_bytes(&bytes, &path.display().to_string())
}

/// Inspects an in-memory binary buffer (`label` is stored in [`SigHardeningReport::path`]).
pub fn inspect_bytes(bytes: &[u8], label: &str) -> Result<SigHardeningReport, String> {
    if pe::looks_like_pe(bytes) {
        return pe::inspect(bytes, label);
    }
    if elf::looks_like_elf(bytes) {
        return elf::inspect(bytes, label);
    }
    if let Some(comp) = elf::detect_compressed_ko(bytes, label) {
        return Ok(elf::inspect_compressed_ko(label, comp));
    }
    if macho::looks_like_macho(bytes) {
        return macho::inspect(bytes, label);
    }

    Ok(SigHardeningReport {
        path: label.to_string(),
        format: "unknown".to_string(),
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
        hardening: Vec::new(),
        wx_sections: Vec::new(),
        checksum_valid: None,
        summary: format!("Unknown binary format ({} bytes)", bytes.len()),
    })
}

fn write_opt_str(json: &mut JsonWriter, key: &str, value: Option<&str>) {
    match value {
        Some(v) => json.str_field(key, v),
        None => json.null_field(key),
    }
}

fn write_unique_kv(json: &mut JsonWriter, pairs: &[(String, String)]) {
    let mut seen: Vec<&str> = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        if !seen.contains(&k.as_str()) {
            seen.push(k.as_str());
            json.str_field(k, v);
        }
    }
}

pub(crate) fn read_u16_le(data: &[u8], off: usize) -> Option<u16> {
    let b: [u8; 2] = data.get(off..off.checked_add(2)?)?.try_into().ok()?;
    Some(u16::from_le_bytes(b))
}

pub(crate) fn read_u32_le(data: &[u8], off: usize) -> Option<u32> {
    let b: [u8; 4] = data.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_le_bytes(b))
}

pub(crate) fn read_u32_be(data: &[u8], off: usize) -> Option<u32> {
    let b: [u8; 4] = data.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_be_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- DER construction helpers for tests ----

    fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        if content.len() < 0x80 {
            out.push(content.len() as u8);
        } else if content.len() <= 0xFF {
            out.push(0x81);
            out.push(content.len() as u8);
        } else {
            out.push(0x82);
            out.extend_from_slice(&(content.len() as u16).to_be_bytes());
        }
        out.extend_from_slice(content);
        out
    }

    fn der_rdn(oid_leaf: u8, tag: u8, text: &str) -> Vec<u8> {
        let mut inner = vec![0x06, 0x03, 0x55, 0x04, oid_leaf];
        inner.extend_from_slice(&der_tlv(tag, text.as_bytes()));
        let seq = der_tlv(0x30, &inner);
        der_tlv(0x31, &seq)
    }

    fn build_synthetic_pkcs7_der() -> Vec<u8> {
        // Build a nested SEQUENCE mimicking X.509 subject & issuer RDNs inside PKCS#7.
        let mut name_body = Vec::new();
        name_body.extend_from_slice(&der_rdn(0x03, 0x0C, "Mashbox Kernel Driver Signer"));
        name_body.extend_from_slice(&der_rdn(0x0A, 0x13, "MASHBOX Labs Inc."));
        name_body.extend_from_slice(&der_rdn(0x0B, 0x13, "Kernel Security"));
        // Duplicate CN to prove deduplication works.
        name_body.extend_from_slice(&der_rdn(0x03, 0x0C, "Mashbox Kernel Driver Signer"));
        let rdn_seq = der_tlv(0x30, &name_body);
        let cert_ctx = der_tlv(0xA0, &rdn_seq);
        der_tlv(0x30, &cert_ctx)
    }

    // ---- PE builder helper ----

    struct PeSpec<'a> {
        is_pe32_plus: bool,
        subsystem: u16,
        dll_chars: u16,
        section_align: u32,
        sections: &'a [(&'a str, u32)],
        cert_payload: Option<&'a [u8]>,
        fix_checksum: bool,
    }

    fn build_synthetic_pe(spec: &PeSpec<'_>) -> Vec<u8> {
        let pe_off: usize = 0x80;
        let opt_size: usize = if spec.is_pe32_plus { 240 } else { 224 };
        let sec_table_off = pe_off + 4 + 20 + opt_size;
        let headers_end = sec_table_off + spec.sections.len() * 40;
        let cert_off = (headers_end + 7) & !7;

        let mut win_cert = Vec::new();
        if let Some(payload) = spec.cert_payload {
            let dw_len = (8 + payload.len()) as u32;
            win_cert.extend_from_slice(&dw_len.to_le_bytes());
            win_cert.extend_from_slice(&0x0200u16.to_le_bytes()); // WIN_CERT_REVISION_2_0
            win_cert.extend_from_slice(&0x0002u16.to_le_bytes()); // WIN_CERT_TYPE_PKCS_SIGNED_DATA
            win_cert.extend_from_slice(payload);
            while !win_cert.len().is_multiple_of(8) {
                win_cert.push(0);
            }
        }

        let total_len = cert_off + win_cert.len() + 16;
        let mut buf = vec![0u8; total_len];

        // DOS header
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3C..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());

        // PE signature + COFF header
        buf[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        let coff = pe_off + 4;
        let machine: u16 = if spec.is_pe32_plus { 0x8664 } else { 0x014C };
        buf[coff..coff + 2].copy_from_slice(&machine.to_le_bytes());
        buf[coff + 2..coff + 4].copy_from_slice(&(spec.sections.len() as u16).to_le_bytes());
        buf[coff + 16..coff + 18].copy_from_slice(&(opt_size as u16).to_le_bytes());

        // Optional header
        let opt = coff + 20;
        let magic: u16 = if spec.is_pe32_plus { 0x020B } else { 0x010B };
        buf[opt..opt + 2].copy_from_slice(&magic.to_le_bytes());
        buf[opt + 32..opt + 36].copy_from_slice(&spec.section_align.to_le_bytes());
        buf[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
        buf[opt + 68..opt + 70].copy_from_slice(&spec.subsystem.to_le_bytes());
        buf[opt + 70..opt + 72].copy_from_slice(&spec.dll_chars.to_le_bytes());

        let (num_rva_rel, dd_base_rel) = if spec.is_pe32_plus { (108, 112) } else { (92, 96) };
        buf[opt + num_rva_rel..opt + num_rva_rel + 4].copy_from_slice(&16u32.to_le_bytes());

        if !win_cert.is_empty() {
            let dd4 = opt + dd_base_rel + 4 * 8;
            buf[dd4..dd4 + 4].copy_from_slice(&(cert_off as u32).to_le_bytes());
            buf[dd4 + 4..dd4 + 8].copy_from_slice(&(win_cert.len() as u32).to_le_bytes());
            buf[cert_off..cert_off + win_cert.len()].copy_from_slice(&win_cert);
        }

        // Section headers
        for (i, (name, chars)) in spec.sections.iter().enumerate() {
            let off = sec_table_off + i * 40;
            let raw = name.as_bytes();
            let n = raw.len().min(8);
            buf[off..off + n].copy_from_slice(&raw[..n]);
            buf[off + 36..off + 40].copy_from_slice(&chars.to_le_bytes());
        }

        // Checksum
        let cs_off = opt + 64;
        if spec.fix_checksum {
            let cs = compute_pe_checksum(&buf, cs_off);
            buf[cs_off..cs_off + 4].copy_from_slice(&cs.to_le_bytes());
        } else {
            buf[cs_off..cs_off + 4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        }

        buf
    }

    #[test]
    fn pe32_plus_signed_sys_hardened_and_hvci_compatible() {
        let pkcs7 = build_synthetic_pkcs7_der();
        let pe_bytes = build_synthetic_pe(&PeSpec {
            is_pe32_plus: true,
            subsystem: 1, // Native (.sys)
            dll_chars: 0x0020 | 0x0040 | 0x0080 | 0x0100 | 0x4000,
            section_align: 0x1000,
            sections: &[
                (".text", 0x6000_0020),  // R+X
                (".rdata", 0x4000_0040), // R
                (".data", 0xC000_0040),  // R+W
            ],
            cert_payload: Some(&pkcs7),
            fix_checksum: true,
        });

        let report = inspect_bytes(&pe_bytes, "driver.sys").expect("PE inspection succeeded");
        assert_eq!(report.format, "pe");
        assert!(report.signed);
        assert_eq!(report.signature_kind.as_deref(), Some("authenticode-pkcs7"));
        assert_eq!(
            report.signers,
            vec![
                "CN=Mashbox Kernel Driver Signer",
                "O=MASHBOX Labs Inc.",
                "OU=Kernel Security",
            ]
        );
        assert_eq!(report.checksum_valid, Some(true));
        assert!(report.wx_sections.is_empty());
        assert_eq!(report.hardening_value("subsystem"), Some("Native"));
        assert_eq!(report.hardening_value("pe_format"), Some("PE32+"));
        assert_eq!(report.hardening_value("dynamic_base"), Some("true"));
        assert_eq!(report.hardening_value("high_entropy_va"), Some("true"));
        assert_eq!(report.hardening_value("force_integrity"), Some("true"));
        assert_eq!(report.hardening_value("nx_compat"), Some("true"));
        assert_eq!(report.hardening_value("no_seh"), Some("false"));
        assert_eq!(report.hardening_value("guard_cf"), Some("true"));
        assert_eq!(report.hardening_value("hvci_compatible"), Some("true"));

        let json = report.to_json();
        assert!(json.contains("\"format\": \"pe\""));
        assert!(json.contains("\"signature_kind\": \"authenticode-pkcs7\""));
        assert!(json.contains("\"guard_cf\": \"true\""));
        assert!(json.contains("\"checksum_valid\": true"));

        let text = report.to_text();
        assert!(text.contains("CN=Mashbox Kernel Driver Signer"));
        assert!(text.contains("hvci_compatible: true"));
    }

    #[test]
    fn pe32_plus_wx_section_and_bad_checksum_fail_hvci() {
        let pe_bytes = build_synthetic_pe(&PeSpec {
            is_pe32_plus: true,
            subsystem: 1,
            dll_chars: 0x0100,
            section_align: 0x1000,
            sections: &[
                (".text", 0x6000_0020),
                (".rwxsec", 0xE000_0020), // R+W+X!
            ],
            cert_payload: None,
            fix_checksum: false,
        });

        let report = inspect_bytes(&pe_bytes, "bad_driver.sys").expect("PE inspection succeeded");
        assert!(!report.signed);
        assert_eq!(report.signature_kind, None);
        assert_eq!(report.checksum_valid, Some(false));
        assert_eq!(report.wx_sections, vec![".rwxsec"]);
        assert_eq!(report.hardening_value("hvci_compatible"), Some("false"));
        assert_eq!(report.hardening_value("guard_cf"), Some("false"));
    }

    #[test]
    fn pe32_32bit_security_dir_and_cui_subsystem() {
        let pkcs7 = build_synthetic_pkcs7_der();
        let pe_bytes = build_synthetic_pe(&PeSpec {
            is_pe32_plus: false,
            subsystem: 3, // WindowsCui
            dll_chars: 0x0040 | 0x0100 | 0x0400,
            section_align: 0x1000,
            sections: &[(".text", 0x6000_0020)],
            cert_payload: Some(&pkcs7),
            fix_checksum: true,
        });

        let report = inspect_bytes(&pe_bytes, "tool32.exe").expect("PE32 inspection succeeded");
        assert_eq!(report.format, "pe");
        assert!(report.signed);
        assert_eq!(report.hardening_value("pe_format"), Some("PE32"));
        assert_eq!(report.hardening_value("subsystem"), Some("WindowsCui"));
        assert_eq!(report.hardening_value("no_seh"), Some("true"));
        assert_eq!(report.checksum_valid, Some(true));
        assert!(!report.signers.is_empty());
    }

    // ---- Synthetic ELF64 .ko builder ----

    fn build_synthetic_ko(with_wx: bool, id_type: u8, signer: &[u8], key_id: &[u8], sig: &[u8]) -> Vec<u8> {
        let shstrtab = b"\0.shstrtab\0.modinfo\0.strtab\0.text\0.rwx\0";
        let modinfo = b"vermagic=6.8.0-45-generic SMP preempt mod_unload \0license=GPL\0description=Synthetic test module\0author=MASHBOX Labs\0srcversion=A1B2C3D4E5F60718293A4B5\0retpoline=Y\0";
        let strtab = b"\0init_module\0__stack_chk_fail\0cleanup_module\0";

        let shstr_off = 64usize;
        let modinfo_off = shstr_off + shstrtab.len();
        let strtab_off = modinfo_off + modinfo.len();
        let shdr_off = (strtab_off + strtab.len() + 7) & !7;
        let sh_count: usize = if with_wx { 6 } else { 5 };
        let elf_end = shdr_off + sh_count * 64;

        let mut buf = vec![0u8; elf_end];
        // ELF64 LE header
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        buf[40..48].copy_from_slice(&(shdr_off as u64).to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        buf[60..62].copy_from_slice(&(sh_count as u16).to_le_bytes());
        buf[62..64].copy_from_slice(&1u16.to_le_bytes()); // e_shstrndx = 1

        buf[shstr_off..shstr_off + shstrtab.len()].copy_from_slice(shstrtab);
        buf[modinfo_off..modinfo_off + modinfo.len()].copy_from_slice(modinfo);
        buf[strtab_off..strtab_off + strtab.len()].copy_from_slice(strtab);

        let write_shdr = |b: &mut [u8], idx: usize, name_off: u32, sh_type: u32, flags: u64, off: usize, sz: usize| {
            let p = shdr_off + idx * 64;
            b[p..p + 4].copy_from_slice(&name_off.to_le_bytes());
            b[p + 4..p + 8].copy_from_slice(&sh_type.to_le_bytes());
            b[p + 8..p + 16].copy_from_slice(&flags.to_le_bytes());
            b[p + 24..p + 32].copy_from_slice(&(off as u64).to_le_bytes());
            b[p + 32..p + 40].copy_from_slice(&(sz as u64).to_le_bytes());
        };

        // 0: SHT_NULL
        // 1: .shstrtab (offset 1)
        write_shdr(&mut buf, 1, 1, 3, 0, shstr_off, shstrtab.len());
        // 2: .modinfo (offset 11)
        write_shdr(&mut buf, 2, 11, 1, 0x2, modinfo_off, modinfo.len());
        // 3: .strtab (offset 20)
        write_shdr(&mut buf, 3, 20, 3, 0, strtab_off, strtab.len());
        // 4: .text (offset 28) -> AX (not W)
        write_shdr(&mut buf, 4, 28, 1, 0x6, 0, 0);
        if with_wx {
            // 5: .rwx (offset 34) -> WAX
            write_shdr(&mut buf, 5, 34, 1, 0x7, 0, 0);
        }

        // Append Linux kernel module signature trailer:
        // [signer][key_id][sig][struct module_signature (12B)][magic (28B)]
        buf.extend_from_slice(signer);
        buf.extend_from_slice(key_id);
        buf.extend_from_slice(sig);
        let mut ms = [0u8; 12];
        ms[0] = 1; // algo (RSA)
        ms[1] = 4; // hash (SHA-256)
        ms[2] = id_type;
        ms[3] = signer.len() as u8;
        ms[4] = key_id.len() as u8;
        ms[8..12].copy_from_slice(&(sig.len() as u32).to_be_bytes());
        buf.extend_from_slice(&ms);
        buf.extend_from_slice(b"~Module signature appended~\n");

        buf
    }

    #[test]
    fn elf_ko_x509_signature_and_modinfo() {
        let ko = build_synthetic_ko(
            false,
            1, // X.509
            b"Build time autogenerated kernel key",
            &[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x23],
            &[0xAA; 64],
        );
        let report = inspect_bytes(&ko, "testmod.ko").expect(".ko inspection succeeded");
        assert_eq!(report.format, "elf-ko");
        assert!(report.signed);
        assert_eq!(report.signature_kind.as_deref(), Some("linux-module-sig"));
        assert_eq!(report.signers, vec!["Build time autogenerated kernel key"]);
        assert_eq!(report.key_id.as_deref(), Some("deadbeef0123"));
        assert!(report.sig_flags.contains(&"id_type=X.509".to_string()));
        assert!(report.sig_flags.contains(&"sig_len=64".to_string()));
        assert!(report.wx_sections.is_empty());
        assert_eq!(report.hardening_value("stack_canary"), Some("true"));
        assert!(report.modinfo.iter().any(|(k, v)| k == "license" && v == "GPL"));
        assert!(report.modinfo.iter().any(|(k, v)| k == "retpoline" && v == "Y"));
        assert!(report.modinfo.iter().any(|(k, v)| k == "author" && v == "MASHBOX Labs"));
        assert!(report.modinfo.iter().any(|(k, v)| k == "vermagic" && v.starts_with("6.8.0-45-generic")));
    }

    #[test]
    fn elf_ko_pkcs7_signature_and_wx_section() {
        let pkcs7 = build_synthetic_pkcs7_der();
        let ko = build_synthetic_ko(true, 2, b"", b"", &pkcs7);
        let report = inspect_bytes(&ko, "pkcs7_mod.ko").expect(".ko PKCS#7 inspection succeeded");
        assert_eq!(report.format, "elf-ko");
        assert!(report.signed);
        assert!(report.sig_flags.contains(&"id_type=PKCS#7".to_string()));
        assert!(report.signers.contains(&"CN=Mashbox Kernel Driver Signer".to_string()));
        assert_eq!(report.wx_sections, vec![".rwx"]);
    }

    #[test]
    fn compressed_ko_zst_and_xz_handled_gracefully() {
        let zst = [0x28u8, 0xB5, 0x2F, 0xFD, 0x00, 0x58, 0x00, 0x00];
        let r1 = inspect_bytes(&zst, "nvidia.ko.zst").expect("zst ko");
        assert_eq!(r1.format, "elf-ko");
        assert_eq!(r1.hardening_value("compression"), Some("zstd"));

        let xz = [0xFDu8, 0x37, 0x7A, 0x58, 0x5A, 0x00, 0x00, 0x01];
        let r2 = inspect_bytes(&xz, "ext4.ko.xz").expect("xz ko");
        assert_eq!(r2.format, "elf-ko");
        assert_eq!(r2.hardening_value("compression"), Some("xz"));
    }

    #[test]
    fn real_gcc_compiled_elf64_hardening_full_vs_disabled() {
        // Only run when `gcc` is available in PATH.
        let gcc_ok = std::process::Command::new("gcc")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        assert!(gcc_ok, "gcc must be available on test host");

        let tmp = std::env::temp_dir().join(format!("fd-sig-elf-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let src = tmp.join("sample.c");
        std::fs::write(
            &src,
            r#"
#include <stdio.h>
#include <string.h>
__attribute__((noinline))
int copy_and_sum(const char *s) {
    char buf[64];
    strncpy(buf, s, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = 0;
    return (int)strlen(buf);
}
int main(int argc, char **argv) {
    printf("%d\n", copy_and_sum(argc > 1 ? argv[1] : "hello"));
    return 0;
}
"#,
        )
        .expect("write C source");

        // 1. Fully hardened ELF64: PIE + NX + Full RELRO + Stack Canary.
        let hardened_bin = tmp.join("hardened_elf");
        let st1 = std::process::Command::new("gcc")
            .args([
                "-O2",
                "-fPIE",
                "-pie",
                "-fstack-protector-strong",
                "-Wl,-z,relro,-z,now",
                "-Wl,-z,noexecstack",
                "-o",
            ])
            .arg(&hardened_bin)
            .arg(&src)
            .status()
            .expect("invoke gcc hardened");
        assert!(st1.success(), "gcc hardened build failed");

        let r_hard = inspect_file(&hardened_bin).expect("inspect hardened ELF64");
        assert_eq!(r_hard.format, "elf");
        assert!(!r_hard.signed);
        assert_eq!(r_hard.hardening_value("pie"), Some("true"));
        assert_eq!(r_hard.hardening_value("nx"), Some("true"));
        assert_eq!(r_hard.hardening_value("relro"), Some("full"));
        assert_eq!(r_hard.hardening_value("stack_canary"), Some("true"));
        assert!(r_hard.wx_sections.is_empty());

        // 2. Unhardened ELF64: no-PIE, execstack, no RELRO, no stack protector.
        let soft_bin = tmp.join("unhardened_elf");
        let st2 = std::process::Command::new("gcc")
            .args([
                "-O1",
                "-no-pie",
                "-fno-pie",
                "-fno-stack-protector",
                "-Wl,-z,norelro",
                "-Wl,-z,execstack",
                "-o",
            ])
            .arg(&soft_bin)
            .arg(&src)
            .status()
            .expect("invoke gcc unhardened");
        assert!(st2.success(), "gcc unhardened build failed");

        let r_soft = inspect_file(&soft_bin).expect("inspect unhardened ELF64");
        assert_eq!(r_soft.format, "elf");
        assert_eq!(r_soft.hardening_value("pie"), Some("false"));
        assert_eq!(r_soft.hardening_value("nx"), Some("false"));
        assert_eq!(r_soft.hardening_value("relro"), Some("none"));
        assert_eq!(r_soft.hardening_value("stack_canary"), Some("false"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    // ---- Synthetic Mach-O 64-bit & FAT builder ----

    fn build_synthetic_macho_arm64(
        identifier: &str,
        team_id: &str,
        cs_flags: u32,
        entitlements_xml: &str,
        with_wx_segment: bool,
    ) -> (Vec<u8>, Vec<u8>) {
        // Build CS_CodeDirectory (version 0x20400, SHA-256, ident + team_id).
        let ident_offset: u32 = 52;
        let team_offset: u32 = ident_offset + identifier.len() as u32 + 1;
        let cd_len: u32 = team_offset + team_id.len() as u32 + 1;
        let mut cd = vec![0u8; cd_len as usize];
        cd[0..4].copy_from_slice(&0xFADE_0C02u32.to_be_bytes()); // CSMAGIC_CODEDIRECTORY
        cd[4..8].copy_from_slice(&cd_len.to_be_bytes());
        cd[8..12].copy_from_slice(&0x0002_0400u32.to_be_bytes()); // version >= 0x20200
        cd[12..16].copy_from_slice(&cs_flags.to_be_bytes());
        cd[16..20].copy_from_slice(&cd_len.to_be_bytes()); // hashOffset
        cd[20..24].copy_from_slice(&ident_offset.to_be_bytes());
        cd[36] = 32; // hashSize
        cd[37] = 2;  // hashType = SHA-256
        cd[39] = 12; // pageSize = 4096
        cd[48..52].copy_from_slice(&team_offset.to_be_bytes());
        cd[ident_offset as usize..ident_offset as usize + identifier.len()]
            .copy_from_slice(identifier.as_bytes());
        cd[team_offset as usize..team_offset as usize + team_id.len()]
            .copy_from_slice(team_id.as_bytes());

        // Build CS_EmbeddedEntitlements blob.
        let ent_len = (8 + entitlements_xml.len()) as u32;
        let mut ent = Vec::with_capacity(ent_len as usize);
        ent.extend_from_slice(&0xFADE_7171u32.to_be_bytes());
        ent.extend_from_slice(&ent_len.to_be_bytes());
        ent.extend_from_slice(entitlements_xml.as_bytes());

        // Build CS_SuperBlob containing [CodeDirectory, Entitlements].
        let header_size = 12 + 2 * 8;
        let cd_off = header_size as u32;
        let ent_off = cd_off + cd.len() as u32;
        let super_len = ent_off + ent.len() as u32;
        let mut superblob = Vec::with_capacity(super_len as usize);
        superblob.extend_from_slice(&0xFADE_0CC0u32.to_be_bytes()); // CSMAGIC_EMBEDDED_SIGNATURE
        superblob.extend_from_slice(&super_len.to_be_bytes());
        superblob.extend_from_slice(&2u32.to_be_bytes()); // count = 2
        // Index 0: CodeDirectory
        superblob.extend_from_slice(&0u32.to_be_bytes());
        superblob.extend_from_slice(&cd_off.to_be_bytes());
        // Index 1: Entitlements
        superblob.extend_from_slice(&5u32.to_be_bytes());
        superblob.extend_from_slice(&ent_off.to_be_bytes());
        superblob.extend_from_slice(&cd);
        superblob.extend_from_slice(&ent);

        // Build Mach-O 64-bit LE image with optional LC_SEGMENT_64 (W+X) + LC_CODE_SIGNATURE.
        let ncmds: u32 = if with_wx_segment { 2 } else { 1 };
        let sizeofcmds: u32 = if with_wx_segment { 72 + 16 } else { 16 };
        let cs_file_off: u32 = 32 + sizeofcmds;

        let mut img = Vec::new();
        img.extend_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64 (LE -> CFFA EDFE)
        img.extend_from_slice(&0x0100_000Cu32.to_le_bytes()); // CPU_TYPE_ARM64
        img.extend_from_slice(&2u32.to_le_bytes());           // arm64e
        img.extend_from_slice(&2u32.to_le_bytes());           // MH_EXECUTE
        img.extend_from_slice(&ncmds.to_le_bytes());
        img.extend_from_slice(&sizeofcmds.to_le_bytes());
        // MH_PIE | MH_NO_HEAP_EXECUTION
        img.extend_from_slice(&(0x0020_0000u32 | 0x0100_0000u32).to_le_bytes());
        img.extend_from_slice(&0u32.to_le_bytes()); // reserved

        if with_wx_segment {
            let mut seg = [0u8; 72];
            seg[0..4].copy_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
            seg[4..8].copy_from_slice(&72u32.to_le_bytes());
            seg[8..14].copy_from_slice(b"__JITX");
            seg[56..60].copy_from_slice(&7u32.to_le_bytes()); // maxprot RWX
            seg[60..64].copy_from_slice(&7u32.to_le_bytes()); // initprot RWX
            img.extend_from_slice(&seg);
        }

        // LC_CODE_SIGNATURE (0x1D)
        img.extend_from_slice(&0x1Du32.to_le_bytes());
        img.extend_from_slice(&16u32.to_le_bytes());
        img.extend_from_slice(&cs_file_off.to_le_bytes());
        img.extend_from_slice(&(superblob.len() as u32).to_le_bytes());
        img.extend_from_slice(&superblob);

        (img, cd)
    }

    #[test]
    fn macho_arm64_codesig_cdhash_team_entitlements() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict><key>com.apple.security.app-sandbox</key><true/></dict></plist>"#;
        let (img, cd_blob) = build_synthetic_macho_arm64(
            "gg.mashbox.agent",
            "MBX99TEAM1",
            0x0001_0000 | 0x0000_0200 | 0x0000_0800, // runtime | kill | restrict
            xml,
            false,
        );

        let expected_cdhash = fd_project::sha256::hex(&cd_blob);
        let report = inspect_bytes(&img, "MashboxAgent").expect("Mach-O inspection succeeded");
        assert_eq!(report.format, "macho");
        assert!(report.signed);
        assert_eq!(report.signature_kind.as_deref(), Some("macho-codesig"));
        assert_eq!(report.identifier.as_deref(), Some("gg.mashbox.agent"));
        assert_eq!(report.team_id.as_deref(), Some("MBX99TEAM1"));
        assert_eq!(report.cdhash.as_deref(), Some(expected_cdhash.as_str()));
        assert!(report.sig_flags.contains(&"runtime".to_string()));
        assert!(report.sig_flags.contains(&"kill".to_string()));
        assert!(report.sig_flags.contains(&"restrict".to_string()));
        assert!(report.sig_flags.contains(&"hash_type=SHA-256".to_string()));
        assert_eq!(report.entitlements.as_deref(), Some(xml));
        assert_eq!(report.hardening_value("arch"), Some("arm64e"));
        assert_eq!(report.hardening_value("pie"), Some("true"));
        assert_eq!(report.hardening_value("allow_stack_execution"), Some("false"));
        assert_eq!(report.hardening_value("no_heap_execution"), Some("true"));
        assert!(report.wx_sections.is_empty());

        let json = report.to_json();
        assert!(json.contains("\"team_id\": \"MBX99TEAM1\""));
        assert!(json.contains(&expected_cdhash));
    }

    #[test]
    fn macho_universal_fat_selects_arm64_and_caps_entitlements() {
        let huge_xml = format!("<plist>{}</plist>", "A".repeat(6000));
        let (slice, _) = build_synthetic_macho_arm64(
            "gg.mashbox.fat",
            "FAT1234567",
            0x0000_0002, // adhoc
            &huge_xml,
            true,
        );

        // Wrap inside a universal FAT binary (0xCAFEBABE, 1 arch = arm64 at offset 0x1000).
        let slice_off: u32 = 0x100;
        let mut fat = vec![0u8; slice_off as usize + slice.len()];
        fat[0..4].copy_from_slice(&0xCAFE_BABEu32.to_be_bytes());
        fat[4..8].copy_from_slice(&1u32.to_be_bytes());
        // fat_arch[0]
        fat[8..12].copy_from_slice(&0x0100_000Cu32.to_be_bytes()); // CPU_TYPE_ARM64
        fat[12..16].copy_from_slice(&2u32.to_be_bytes());
        fat[16..20].copy_from_slice(&slice_off.to_be_bytes());
        fat[20..24].copy_from_slice(&(slice.len() as u32).to_be_bytes());
        fat[24..28].copy_from_slice(&14u32.to_be_bytes());
        fat[slice_off as usize..].copy_from_slice(&slice);

        let report = inspect_bytes(&fat, "UniversalBin").expect("FAT Mach-O inspection succeeded");
        assert_eq!(report.format, "macho");
        assert!(report.signed);
        assert_eq!(report.hardening_value("fat_universal"), Some("true"));
        assert_eq!(report.identifier.as_deref(), Some("gg.mashbox.fat"));
        assert!(report.sig_flags.contains(&"adhoc".to_string()));
        assert_eq!(report.wx_sections, vec!["__JITX"]);
        let ent = report.entitlements.as_deref().expect("entitlements extracted");
        assert_eq!(ent.len(), 4096, "entitlements must be cleanly capped at 4 KiB");
    }

    #[test]
    fn java_class_and_malformed_inputs_do_not_panic() {
        // Java .class file starts with 0xCAFEBABE + minor=0, major=65 (Java 21).
        let java_class = [0xCAu8, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 0x41, 0x00, 0x01];
        let r = inspect_bytes(&java_class, "Hello.class").expect("java class handled");
        assert_eq!(r.format, "unknown");

        // Empty and truncated inputs.
        assert_eq!(inspect_bytes(&[], "empty").expect("empty").format, "unknown");
        assert_eq!(inspect_bytes(b"MZ", "tiny_mz").expect("tiny mz").format, "unknown");
        assert!(inspect_bytes(b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00", "trunc_elf").is_err());
    }

    #[test]
    fn asn1_indefinite_ber_bmpstring_and_deep_nesting_safe() {
        // Indefinite-length BER SEQUENCE (0x30 0x80 ... 0x00 0x00) containing a BMPString CN and PrintableString O.
        let bmp_cn: Vec<u8> = "Driver CA".encode_utf16().flat_map(u16::to_be_bytes).collect();
        let mut cn_attr = vec![0x06, 0x03, 0x55, 0x04, 0x03];
        cn_attr.extend_from_slice(&der_tlv(0x1E, &bmp_cn));
        let cn_seq = der_tlv(0x30, &cn_attr);
        let o_rdn = der_rdn(0x0A, 0x13, "BerOrg");

        let mut ber = vec![0x30, 0x80];
        ber.extend_from_slice(&cn_seq);
        ber.extend_from_slice(&o_rdn);
        ber.extend_from_slice(&[0x00, 0x00]);

        let names = asn1::extract_x509_names(&ber);
        assert_eq!(names, vec!["CN=Driver CA", "O=BerOrg"]);

        // Deeply nested adversarial BER (128 levels) must terminate safely without stack overflow.
        let mut deep = Vec::new();
        for _ in 0..128 {
            deep.extend_from_slice(&[0x30, 0x80]);
        }
        for _ in 0..128 {
            deep.extend_from_slice(&[0x00, 0x00]);
        }
        assert!(asn1::extract_x509_names(&deep).is_empty());
    }

    #[test]
    fn pe_odd_length_checksum_and_unaligned_hvci_check() {
        let mut pe_bytes = build_synthetic_pe(&PeSpec {
            is_pe32_plus: true,
            subsystem: 2, // WindowsGui
            dll_chars: 0x0040 | 0x0100,
            section_align: 0x200, // Not 4 KiB page-aligned => not HVCI compatible
            sections: &[(".text", 0x6000_0020)],
            cert_payload: None,
            fix_checksum: false,
        });
        // Make total length odd and recompute checksum.
        pe_bytes.push(0x42);
        let cs_off = 0x80 + 4 + 20 + 64;
        let cs = compute_pe_checksum(&pe_bytes, cs_off);
        pe_bytes[cs_off..cs_off + 4].copy_from_slice(&cs.to_le_bytes());

        let report = inspect_bytes(&pe_bytes, "odd_app.exe").expect("odd PE");
        assert_eq!(report.checksum_valid, Some(true));
        assert_eq!(report.hardening_value("subsystem"), Some("WindowsGui"));
        assert_eq!(report.hardening_value("hvci_compatible"), Some("false"));
    }

    #[test]
    fn real_gcc_compiled_elf64_partial_relro_and_system_binary() {
        let tmp = std::env::temp_dir().join(format!("fd-sig-relro-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let src = tmp.join("partial.c");
        std::fs::write(&src, "#include <stdio.h>\nint main(void){puts(\"ok\");return 0;}\n")
            .expect("write C source");
        let bin = tmp.join("partial_relro");
        let st = std::process::Command::new("gcc")
            .args(["-O1", "-fPIE", "-pie", "-Wl,-z,relro,-z,lazy", "-o"])
            .arg(&bin)
            .arg(&src)
            .status()
            .expect("invoke gcc partial relro");
        assert!(st.success(), "gcc partial relro build failed");

        let r = inspect_file(&bin).expect("inspect partial relro ELF64");
        assert_eq!(r.format, "elf");
        assert_eq!(r.hardening_value("pie"), Some("true"));
        assert_eq!(r.hardening_value("relro"), Some("partial"));
        assert_eq!(r.hardening_value("nx"), Some("true"));
        let _ = std::fs::remove_dir_all(&tmp);

        // Also inspect a real system ELF64 binary on Linux.
        let sys_bin = Path::new("/usr/bin/env");
        if sys_bin.exists() {
            let sr = inspect_file(sys_bin).expect("inspect /usr/bin/env");
            assert_eq!(sr.format, "elf");
            assert_eq!(sr.hardening_value("nx"), Some("true"));
            assert!(fd_project::json::parse(&sr.to_json()).is_ok());
        }
    }

    #[test]
    fn macho_cms_wrapper_alt_sha256_cd_and_x86_64_flags() {
        // Primary CodeDirectory: SHA-1 (hash_type = 1)
        let mut cd_sha1 = vec![0u8; 64];
        cd_sha1[0..4].copy_from_slice(&0xFADE_0C02u32.to_be_bytes());
        cd_sha1[4..8].copy_from_slice(&64u32.to_be_bytes());
        cd_sha1[8..12].copy_from_slice(&0x0002_0200u32.to_be_bytes());
        cd_sha1[20..24].copy_from_slice(&52u32.to_be_bytes());
        cd_sha1[36] = 20;
        cd_sha1[37] = 1; // SHA-1
        cd_sha1[52..57].copy_from_slice(b"old1\0");

        // Alternate CodeDirectory: SHA-256 (hash_type = 2)
        let mut cd_sha256 = vec![0u8; 80];
        cd_sha256[0..4].copy_from_slice(&0xFADE_0C02u32.to_be_bytes());
        cd_sha256[4..8].copy_from_slice(&80u32.to_be_bytes());
        cd_sha256[8..12].copy_from_slice(&0x0002_0400u32.to_be_bytes());
        cd_sha256[12..16].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // runtime
        cd_sha256[20..24].copy_from_slice(&52u32.to_be_bytes());
        cd_sha256[36] = 32;
        cd_sha256[37] = 2; // SHA-256
        cd_sha256[48..52].copy_from_slice(&68u32.to_be_bytes());
        cd_sha256[52..65].copy_from_slice(b"gg.mbx.sha256");
        cd_sha256[68..78].copy_from_slice(b"TEAMSHA256");

        // CMS BlobWrapper containing DER X.509 cert names
        let pkcs7 = build_synthetic_pkcs7_der();
        let mut cms = Vec::new();
        cms.extend_from_slice(&0xFADE_0B01u32.to_be_bytes());
        cms.extend_from_slice(&((8 + pkcs7.len()) as u32).to_be_bytes());
        cms.extend_from_slice(&pkcs7);

        let header_size = 12 + 3 * 8;
        let off0 = header_size as u32;
        let off1 = off0 + cd_sha1.len() as u32;
        let off2 = off1 + cd_sha256.len() as u32;
        let super_len = off2 + cms.len() as u32;

        let mut sb = Vec::new();
        sb.extend_from_slice(&0xFADE_0CC0u32.to_be_bytes());
        sb.extend_from_slice(&super_len.to_be_bytes());
        sb.extend_from_slice(&3u32.to_be_bytes());
        sb.extend_from_slice(&0u32.to_be_bytes());
        sb.extend_from_slice(&off0.to_be_bytes());
        sb.extend_from_slice(&0x1000u32.to_be_bytes());
        sb.extend_from_slice(&off1.to_be_bytes());
        sb.extend_from_slice(&0x10000u32.to_be_bytes());
        sb.extend_from_slice(&off2.to_be_bytes());
        sb.extend_from_slice(&cd_sha1);
        sb.extend_from_slice(&cd_sha256);
        sb.extend_from_slice(&cms);

        // Build x86_64 Mach-O with MH_ALLOW_STACK_EXECUTION (no PIE).
        let mut img = Vec::new();
        img.extend_from_slice(&0xFEED_FACFu32.to_le_bytes());
        img.extend_from_slice(&0x0100_0007u32.to_le_bytes()); // CPU_TYPE_X86_64
        img.extend_from_slice(&3u32.to_le_bytes());
        img.extend_from_slice(&2u32.to_le_bytes());
        img.extend_from_slice(&1u32.to_le_bytes()); // ncmds
        img.extend_from_slice(&16u32.to_le_bytes()); // sizeofcmds
        img.extend_from_slice(&0x0002_0000u32.to_le_bytes()); // MH_ALLOW_STACK_EXECUTION
        img.extend_from_slice(&0u32.to_le_bytes());
        img.extend_from_slice(&0x1Du32.to_le_bytes());
        img.extend_from_slice(&16u32.to_le_bytes());
        img.extend_from_slice(&48u32.to_le_bytes());
        img.extend_from_slice(&(sb.len() as u32).to_le_bytes());
        img.extend_from_slice(&sb);

        let report = inspect_bytes(&img, "LegacyTool").expect("Mach-O x86_64");
        assert_eq!(report.hardening_value("arch"), Some("x86_64"));
        assert_eq!(report.hardening_value("pie"), Some("false"));
        assert_eq!(report.hardening_value("allow_stack_execution"), Some("true"));
        assert_eq!(report.identifier.as_deref(), Some("gg.mbx.sha256"));
        assert_eq!(report.team_id.as_deref(), Some("TEAMSHA256"));
        assert_eq!(report.cdhash.as_deref(), Some(fd_project::sha256::hex(&cd_sha256).as_str()));
        assert!(report.signers.contains(&"CN=Mashbox Kernel Driver Signer".to_string()));
        assert!(report.sig_flags.contains(&"hash_type=SHA-256".to_string()));
    }

    #[test]
    fn json_output_is_strict_rfc8259_across_formats() {
        let pkcs7 = build_synthetic_pkcs7_der();
        let pe = build_synthetic_pe(&PeSpec {
            is_pe32_plus: true,
            subsystem: 1,
            dll_chars: 0x4160,
            section_align: 0x1000,
            sections: &[(".text", 0x6000_0020)],
            cert_payload: Some(&pkcs7),
            fix_checksum: true,
        });
        let ko = build_synthetic_ko(false, 1, b"Signer", &[0x01, 0x02], &[0xFF; 16]);
        let (macho, _) = build_synthetic_macho_arm64(
            "com.test.app",
            "TEAM123456",
            0x10000,
            "<plist><dict><key>a</key><string>quote\"\\line\n</string></dict></plist>",
            false,
        );

        for (bytes, name) in [
            (pe.as_slice(), "a.sys"),
            (ko.as_slice(), "b.ko"),
            (macho.as_slice(), "c.macho"),
            (b"not-a-binary".as_slice(), "d.bin"),
        ] {
            let report = inspect_bytes(bytes, name).expect("inspect");
            let json_str = report.to_json();
            let parsed = fd_project::json::parse(&json_str)
                .unwrap_or_else(|e| panic!("invalid JSON for {name}: {} at {}", e.message, e.offset));
            assert_eq!(parsed.get("path").and_then(fd_project::json::Json::as_str), Some(name));
            assert!(!report.to_text().is_empty());
        }
    }
}
