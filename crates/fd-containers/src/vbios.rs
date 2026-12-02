//! Pure-Rust PCI Option ROM (`0x55AA` + `PCIR`) and NVIDIA VBIOS (`BIT\0`) inspector.

use crate::read::{le16, le32, u8_at};

pub const ROM_SIGNATURE: [u8; 2] = [0x55, 0xAA];
pub const PCIR_SIGNATURE: &[u8; 4] = b"PCIR";
pub const BIT_SIGNATURE: [u8; 6] = [0xFF, 0xB8, b'B', b'I', b'T', 0x00];

#[derive(Clone, Debug)]
pub struct PcirHeader {
    pub offset: usize,
    pub vendor_id: u16,
    pub vendor_name: Option<&'static str>,
    pub device_id: u16,
    pub structure_length: u16,
    pub structure_revision: u8,
    pub class_code: [u8; 3],
    pub image_length_blocks: u16,
    pub image_length_bytes: usize,
    pub code_revision: u16,
    pub code_type: u8,
    pub code_type_name: &'static str,
    pub indicator: u8,
    pub last_image: bool,
}

#[derive(Clone, Debug)]
pub struct BitToken {
    pub id: u8,
    pub id_char: String,
    pub name: &'static str,
    pub data_version: u8,
    pub data_size: u16,
    pub data_ptr: u16,
    pub summary: Option<String>,
}

#[derive(Clone, Debug)]
pub struct NvidiaBitTable {
    pub offset: usize,
    pub bcd_version: u16,
    pub version_str: String,
    pub header_size: u8,
    pub token_size: u8,
    pub checksum_valid: bool,
    pub bios_version: Option<String>,
    pub dcb_ptr: Option<u16>,
    pub falcon_ucode_table_ptr: Option<u32>,
    pub strings: Vec<String>,
    pub tokens: Vec<BitToken>,
}

#[derive(Clone, Debug)]
pub struct PciOptionRomImage {
    pub index: usize,
    pub offset: usize,
    pub length: usize,
    pub legacy_size_blocks: u8,
    pub pcir: Option<PcirHeader>,
    pub nvidia_bit: Option<NvidiaBitTable>,
}

#[derive(Clone, Debug)]
pub struct PciRomContainer {
    pub images: Vec<PciOptionRomImage>,
}

fn vendor_name(vendor_id: u16) -> Option<&'static str> {
    match vendor_id {
        0x10DE => Some("NVIDIA"),
        0x1002 => Some("AMD/ATI"),
        0x8086 => Some("Intel"),
        0x14E4 => Some("Broadcom"),
        0x15B3 => Some("Mellanox/NVIDIA"),
        0x10EC => Some("Realtek"),
        _ => None,
    }
}

fn code_type_name(code_type: u8) -> &'static str {
    match code_type {
        0x00 => "x86/PC-AT",
        0x01 => "Open Firmware",
        0x02 => "HP PA-RISC",
        0x03 => "EFI",
        0xE0 => "NVIDIA Firmware/GSP",
        _ => "Unknown",
    }
}

pub fn bit_token_name(id: u8) -> &'static str {
    match id {
        0x32 => "I2C_PTRS",
        0x41 => "DAC_PTRS",
        0x42 => "BIOSDATA",
        0x43 => "CLOCK_PTRS",
        0x44 => "DFP_PTRS",
        0x49 => "INIT_PTRS",
        0x4C => "LVDS_PTRS",
        0x4D => "MEMORY_PTRS",
        0x4E => "NOP",
        0x50 => "PERF_PTRS",
        0x53 => "STRING_PTRS",
        0x54 => "TMDS_PTRS",
        0x55 => "DISPLAY_PTRS",
        0x56 => "VIRTUAL_PTRS",
        0x62 => "BRIDGE_FW_DATA",
        0x64 => "DP_PTRS",
        0x69 => "INTERNAL_USE_ONLY",
        0x70 => "FALCON_DATA",
        0x75 => "UEFI_DATA",
        0x78 => "MXM_DATA",
        _ => "UNKNOWN",
    }
}

/// Parses a PCI Option ROM chain (`0x55AA`) and any embedded NVIDIA BIT headers.
/// Returns `None` if the input does not start with a valid PCI Option ROM header.
pub fn parse_pci_rom(data: &[u8]) -> Option<PciRomContainer> {
    if data.len() < 0x1c || data.get(0..2) != Some(ROM_SIGNATURE.as_slice()) {
        return None;
    }
    // Verify the first image actually has a PCIR header or an NVIDIA BIT header so we don't
    // misidentify arbitrary files starting with 0x55AA (like MBR boot sectors).
    let first_pcir = parse_pcir(data, 0);
    let first_bit = find_nvidia_bit(data, 0);
    if first_pcir.is_none() && first_bit.is_none() {
        return None;
    }

    let mut images = Vec::new();
    let mut off = 0usize;
    let mut index = 0usize;
    while off + 0x1c <= data.len() && index < 64 {
        if data.get(off..off + 2) != Some(ROM_SIGNATURE.as_slice()) {
            break;
        }
        let legacy_size_blocks = data[off + 2];
        let pcir = parse_pcir(data, off);
        let img_len = pcir
            .as_ref()
            .map(|p| p.image_length_bytes)
            .filter(|&len| len > 0)
            .unwrap_or_else(|| {
                let legacy = usize::from(legacy_size_blocks) * 512;
                if legacy > 0 { legacy } else { data.len() - off }
            })
            .min(data.len() - off);

        let img_slice = &data[off..off + img_len];
        let nvidia_bit = find_nvidia_bit(img_slice, off);
        let is_last = pcir.as_ref().is_none_or(|p| p.last_image);

        images.push(PciOptionRomImage {
            index,
            offset: off,
            length: img_len,
            legacy_size_blocks,
            pcir,
            nvidia_bit,
        });

        index += 1;
        if is_last || img_len == 0 {
            break;
        }
        off = off.saturating_add(img_len);
    }

    (!images.is_empty()).then_some(PciRomContainer { images })
}

fn parse_pcir(data: &[u8], img_off: usize) -> Option<PcirHeader> {
    let pcir_rel = usize::from(le16(data, img_off + 0x18)?);
    if pcir_rel < 0x1a {
        return None;
    }
    let pcir_off = img_off.checked_add(pcir_rel)?;
    if data.get(pcir_off..pcir_off.checked_add(4)?) != Some(PCIR_SIGNATURE.as_slice()) {
        return None;
    }
    if pcir_off.checked_add(24)? > data.len() {
        return None;
    }
    let vendor_id = le16(data, pcir_off + 4)?;
    let device_id = le16(data, pcir_off + 6)?;
    let structure_length = le16(data, pcir_off + 10)?;
    let structure_revision = u8_at(data, pcir_off + 12)?;
    let class_code = [u8_at(data, pcir_off + 13)?, u8_at(data, pcir_off + 14)?, u8_at(data, pcir_off + 15)?];
    let image_length_blocks = le16(data, pcir_off + 16)?;
    let code_revision = le16(data, pcir_off + 18)?;
    let code_type = u8_at(data, pcir_off + 20)?;
    let indicator = u8_at(data, pcir_off + 21)?;

    Some(PcirHeader {
        offset: pcir_off,
        vendor_id,
        vendor_name: vendor_name(vendor_id),
        device_id,
        structure_length,
        structure_revision,
        class_code,
        image_length_blocks,
        image_length_bytes: usize::from(image_length_blocks) * 512,
        code_revision,
        code_type,
        code_type_name: code_type_name(code_type),
        indicator,
        last_image: (indicator & 0x80) != 0,
    })
}

/// Scans `img_slice` (starting at `img_base_offset` in the outer file) for an NVIDIA BIT header.
pub fn find_nvidia_bit(img_slice: &[u8], img_base_offset: usize) -> Option<NvidiaBitTable> {
    let rel = img_slice.windows(BIT_SIGNATURE.len()).position(|w| w == BIT_SIGNATURE)?;
    if rel + 12 > img_slice.len() {
        return None;
    }
    let bcd_version = le16(img_slice, rel + 6)?;
    let header_size = img_slice[rel + 8];
    let token_size = img_slice[rel + 9];
    let token_entries = img_slice[rel + 10];
    if header_size < 12 || token_size < 6 {
        return None;
    }
    let hdr_slice = img_slice.get(rel..rel.checked_add(usize::from(header_size))?)?;
    let checksum: u8 = hdr_slice.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    let checksum_valid = checksum == 0;

    let version_str = format!("{}.{:02}", bcd_version >> 8, bcd_version & 0xff);

    // Check legacy DCB pointer at ROM offset 0x36 (when inside a ROM image).
    let mut dcb_ptr = le16(img_slice, 0x36).filter(|&p| {
        let p = usize::from(p);
        p >= 0x40 && p + 4 <= img_slice.len()
    });

    let mut bios_version = None;
    let mut falcon_ucode_table_ptr = None;
    let mut strings = Vec::new();
    let mut tokens = Vec::with_capacity(usize::from(token_entries));

    let table_start = rel + usize::from(header_size);
    for i in 0..usize::from(token_entries) {
        let Some(toff) = table_start.checked_add(i * usize::from(token_size)) else { break };
        if toff + 6 > img_slice.len() {
            break;
        }
        let id = img_slice[toff];
        let data_version = img_slice[toff + 1];
        let data_size = le16(img_slice, toff + 2).unwrap_or(0);
        let data_ptr = le16(img_slice, toff + 4).unwrap_or(0);

        let id_char = if id.is_ascii_graphic() { (id as char).to_string() } else { format!("{id:#04x}") };
        let name = bit_token_name(id);
        let ptr_usize = usize::from(data_ptr);
        let size_usize = usize::from(data_size);
        let token_data = ptr_usize.checked_add(size_usize).and_then(|end| img_slice.get(ptr_usize..end));

        let mut summary = None;
        if let Some(td) = token_data {
            match id {
                0x42 | 0x69 => {
                    // BIOSDATA ('B') or INTERNAL_USE_ONLY ('i'): version bytes at +0..+5
                    if td.len() >= 5 {
                        let ver =
                            format!("{:02X}.{:02X}.{:02X}.{:02X}.{:02X}", td[3], td[2], td[1], td[0], td[4]);
                        if bios_version.is_none() || id == 0x42 {
                            bios_version = Some(ver.clone());
                        }
                        summary = Some(format!("bios_version={ver}"));
                    }
                }
                0x53 => {
                    // STRING_PTRS ('S'): pairs of (u16 ptr, u8 len)
                    let mut s_off = 0usize;
                    let mut count = 0usize;
                    while s_off + 3 <= td.len() && count < 8 {
                        let sp = usize::from(le16(td, s_off).unwrap_or(0));
                        let slen = usize::from(td[s_off + 2]);
                        s_off += 3;
                        if sp > 0
                            && slen > 0
                            && let Some(end) = sp.checked_add(slen)
                            && let Some(raw) = img_slice.get(sp..end)
                        {
                            let s = trim_ascii_string(raw);
                            if !s.is_empty() && !strings.contains(&s) {
                                strings.push(s);
                                count += 1;
                            }
                        }
                    }
                    if count > 0 {
                        summary = Some(format!("{count} strings"));
                    }
                }
                0x55 => {
                    // DISPLAY_PTRS ('U'): DCB pointer often at +0
                    if let Some(p) = le16(td, 0)
                        && p > 0
                    {
                        dcb_ptr = Some(p);
                        summary = Some(format!("dcb_ptr={p:#06x}"));
                    }
                }
                0x70 => {
                    // FALCON_DATA ('p'): u32 ucode table pointer (PMU/SEC2/GSP firmware tables)
                    if let Some(p) = le32(td, 0) {
                        falcon_ucode_table_ptr = Some(p);
                        summary = Some(format!("ucode_table_ptr={p:#010x}"));
                    }
                }
                0x43 | 0x4D | 0x50 | 0x49 | 0x44 => {
                    if let Some(first_ptr) = le16(td, 0) {
                        summary = Some(format!("first_table_ptr={first_ptr:#06x}"));
                    }
                }
                _ => {}
            }
        }

        tokens.push(BitToken { id, id_char, name, data_version, data_size, data_ptr, summary });
    }

    Some(NvidiaBitTable {
        offset: img_base_offset + rel,
        bcd_version,
        version_str,
        header_size,
        token_size,
        checksum_valid,
        bios_version,
        dcb_ptr,
        falcon_ucode_table_ptr,
        strings,
        tokens,
    })
}

fn trim_ascii_string(raw: &[u8]) -> String {
    let trimmed = match raw.iter().position(|&b| b == 0) {
        Some(z) => &raw[..z],
        None => raw,
    };
    let s: String = trimmed.iter().copied().filter(|&b| (0x20..=0x7e).contains(&b)).map(char::from).collect();
    s.trim().to_string()
}
