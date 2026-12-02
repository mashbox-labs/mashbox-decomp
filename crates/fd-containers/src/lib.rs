//! Pure-Rust, zero-panic GPU & Firmware container inspector:
//! - CUDA Fatbin (`0xBA55ED50`), embedded `.nv_fatbin` / `__nv_relfatbin` in ELF/PE, cubins
//!   (`EM_CUDA = 190`), and PTX slices.
//! - AMD AMDGPU / HSACO code objects (`EM_AMDGPU = 224`) and Clang Offload Bundles
//!   (`__CLANG_OFFLOAD_BUNDLE__` / `.hip_fatbin`) with MsgPack `NT_AMDGPU_METADATA` decoding.
//! - PCI Option ROM chains (`0x55AA` + `PCIR`) and NVIDIA VBIOS `BIT\0` headers & tokens.

#![deny(unsafe_code)]

pub mod amdgpu;
pub mod cuda;
mod read;
pub mod vbios;

use std::fmt::Write as FmtWrite;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use amdgpu::{AmdGpuObject, OffloadBundle, is_hip_fatbin_section, parse_amdgpu_elf, parse_offload_bundles};
use cuda::{
    Compression, CubinInfo, FATBIN_MAGIC, FatbinContainer, extract_fatbin_entry, is_cuda_fatbin_section,
    parse_cubin, parse_fatbin_stream,
};
use read::{
    EM_AMDGPU, EM_CUDA, JsonBuf, le32, parse_elf_header, parse_elf_sections, parse_pe_sections, section_bytes,
};
use vbios::{PciRomContainer, parse_pci_rom};

#[derive(Clone, Debug)]
pub struct ExtractedFile {
    pub path: PathBuf,
    pub kind: String,
    pub bytes: usize,
}

#[derive(Clone, Debug)]
pub struct ContainerReport {
    pub path: String,
    pub file_size: usize,
    pub outer_format: String,
    pub cuda_fatbins: Vec<FatbinContainer>,
    pub standalone_cubin: Option<CubinInfo>,
    pub amdgpu_objects: Vec<AmdGpuObject>,
    pub offload_bundles: Vec<OffloadBundle>,
    pub pci_rom: Option<PciRomContainer>,
}

impl ContainerReport {
    /// Returns `true` if any supported GPU or firmware container was recognized.
    pub fn found_any(&self) -> bool {
        !self.cuda_fatbins.is_empty()
            || self.standalone_cubin.is_some()
            || !self.amdgpu_objects.is_empty()
            || !self.offload_bundles.is_empty()
            || self.pci_rom.is_some()
    }

    /// Formats a structured JSON representation (`compact = true` for single-line protocol responses).
    pub fn to_json(&self, compact: bool, extracted: &[ExtractedFile]) -> String {
        let mut j = JsonBuf::new(compact);
        j.begin_object();
        self.write_json_fields(&mut j, extracted);
        j.end_object();
        j.finish()
    }

    /// Writes the report's fields into an already-open JSON object.
    fn write_json_fields(&self, j: &mut JsonBuf, extracted: &[ExtractedFile]) {
        j.str_field("path", &self.path);
        j.u64_field("file_size", self.file_size as u64);
        j.str_field("outer_format", &self.outer_format);
        j.bool_field("found", self.found_any());

        // CUDA fatbins
        j.array_field("cuda_fatbins");
        for fb in &self.cuda_fatbins {
            j.begin_object();
            j.str_field("source", &fb.source);
            j.str_field("offset", &format!("{:#x}", fb.offset));
            j.u64_field("version", u64::from(fb.version));
            j.u64_field("header_size", u64::from(fb.header_size));
            j.u64_field("fat_size", fb.fat_size);
            j.array_field("entries");
            for e in &fb.entries {
                j.begin_object();
                j.u64_field("index", e.index as u64);
                j.str_field("kind", e.kind.as_str());
                j.str_field("arch", &e.sm_arch);
                j.u64_field("arch_num", u64::from(e.arch_num));
                j.str_field("flags", &format!("{:#x}", e.flags));
                j.bool_field("compressed", e.compressed);
                j.str_field("compression", e.compression.as_str());
                j.u64_field("padded_payload_size", e.padded_payload_size);
                j.u64_field("compressed_size", e.compressed_size);
                j.u64_field("uncompressed_size", e.uncompressed_size);
                j.opt_str_field("identifier", e.identifier.as_deref());
                j.str_field("file_offset", &format!("{:#x}", e.file_offset));
                if let Some(cubin) = &e.cubin {
                    j.object_field("cubin");
                    write_cubin_json(j, cubin);
                    j.end_object();
                }
                if let Some(ptx) = &e.ptx {
                    j.object_field("ptx");
                    j.opt_str_field("version", ptx.version.as_deref());
                    j.opt_str_field("target", ptx.target.as_deref());
                    match ptx.address_size {
                        Some(bits) => j.u64_field("address_size", u64::from(bits)),
                        None => j.null_field("address_size"),
                    }
                    j.array_field("kernels");
                    for k in &ptx.kernels {
                        j.str_element(k);
                    }
                    j.end_array();
                    j.end_object();
                }
                j.end_object();
            }
            j.end_array();
            j.end_object();
        }
        j.end_array();

        // Standalone cubin
        if let Some(cubin) = &self.standalone_cubin {
            j.object_field("cubin");
            write_cubin_json(j, cubin);
            j.end_object();
        } else {
            j.null_field("cubin");
        }

        // AMDGPU objects
        j.array_field("amdgpu_objects");
        for obj in &self.amdgpu_objects {
            j.begin_object();
            write_amdgpu_json(j, obj);
            j.end_object();
        }
        j.end_array();

        // Offload bundles
        j.array_field("offload_bundles");
        for b in &self.offload_bundles {
            j.begin_object();
            j.str_field("source", &b.source);
            j.str_field("offset", &format!("{:#x}", b.offset));
            j.array_field("entries");
            for e in &b.entries {
                j.begin_object();
                j.u64_field("index", e.index as u64);
                j.str_field("triple", &e.triple);
                j.str_field("offset", &format!("{:#x}", e.file_offset));
                j.u64_field("size", e.size as u64);
                if let Some(obj) = &e.amdgpu {
                    j.object_field("amdgpu");
                    write_amdgpu_json(j, obj);
                    j.end_object();
                }
                j.end_object();
            }
            j.end_array();
            j.end_object();
        }
        j.end_array();

        // PCI Option ROM / NVIDIA VBIOS
        if let Some(rom) = &self.pci_rom {
            j.object_field("pci_rom");
            j.u64_field("image_count", rom.images.len() as u64);
            j.array_field("images");
            for img in &rom.images {
                j.begin_object();
                j.u64_field("index", img.index as u64);
                j.str_field("offset", &format!("{:#x}", img.offset));
                j.u64_field("length", img.length as u64);
                if let Some(pcir) = &img.pcir {
                    j.object_field("pcir");
                    j.str_field("offset", &format!("{:#x}", pcir.offset));
                    j.str_field("vendor_id", &format!("{:#06x}", pcir.vendor_id));
                    j.opt_str_field("vendor_name", pcir.vendor_name);
                    j.str_field("device_id", &format!("{:#06x}", pcir.device_id));
                    j.str_field(
                        "class_code",
                        &format!(
                            "{:02x}{:02x}{:02x}",
                            pcir.class_code[2], pcir.class_code[1], pcir.class_code[0]
                        ),
                    );
                    j.u64_field("code_type", u64::from(pcir.code_type));
                    j.str_field("code_type_name", pcir.code_type_name);
                    j.u64_field("image_length_bytes", pcir.image_length_bytes as u64);
                    j.str_field("code_revision", &format!("{:#06x}", pcir.code_revision));
                    j.bool_field("last_image", pcir.last_image);
                    j.end_object();
                } else {
                    j.null_field("pcir");
                }
                if let Some(bit) = &img.nvidia_bit {
                    j.object_field("nvidia_bit");
                    j.str_field("offset", &format!("{:#x}", bit.offset));
                    j.str_field("version", &bit.version_str);
                    j.bool_field("checksum_valid", bit.checksum_valid);
                    j.opt_str_field("bios_version", bit.bios_version.as_deref());
                    match bit.dcb_ptr {
                        Some(p) => j.str_field("dcb_ptr", &format!("{p:#06x}")),
                        None => j.null_field("dcb_ptr"),
                    }
                    match bit.falcon_ucode_table_ptr {
                        Some(p) => j.str_field("falcon_ucode_table_ptr", &format!("{p:#010x}")),
                        None => j.null_field("falcon_ucode_table_ptr"),
                    }
                    j.array_field("strings");
                    for s in &bit.strings {
                        j.str_element(s);
                    }
                    j.end_array();
                    j.array_field("tokens");
                    for t in &bit.tokens {
                        j.begin_object();
                        j.str_field("id", &format!("{:#04x}", t.id));
                        j.str_field("char", &t.id_char);
                        j.str_field("name", t.name);
                        j.u64_field("data_version", u64::from(t.data_version));
                        j.u64_field("data_size", u64::from(t.data_size));
                        j.str_field("data_ptr", &format!("{:#06x}", t.data_ptr));
                        j.opt_str_field("summary", t.summary.as_deref());
                        j.end_object();
                    }
                    j.end_array();
                    j.end_object();
                } else {
                    j.null_field("nvidia_bit");
                }
                j.end_object();
            }
            j.end_array();
            j.end_object();
        } else {
            j.null_field("pci_rom");
        }

        if !extracted.is_empty() {
            j.array_field("extracted");
            for ex in extracted {
                j.begin_object();
                j.str_field("path", &ex.path.display().to_string());
                j.str_field("kind", &ex.kind);
                j.u64_field("bytes", ex.bytes as u64);
                j.end_object();
            }
            j.end_array();
        }
    }

    /// Formats a concise human-readable inspection report.
    pub fn to_text(&self, extracted: &[ExtractedFile]) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "container: {} ({} bytes, outer: {})",
            self.path, self.file_size, self.outer_format
        );
        if !self.found_any() {
            let _ = writeln!(out, "  no CUDA fatbin/cubin, AMDGPU/HSACO, or PCI Option ROM / VBIOS found");
            return out;
        }
        for (i, fb) in self.cuda_fatbins.iter().enumerate() {
            let _ = writeln!(
                out,
                "\nCUDA Fatbin #{i} ({} @ {:#x}, v{}, {} bytes, {} entries):",
                fb.source,
                fb.offset,
                fb.version,
                fb.fat_size,
                fb.entries.len()
            );
            for e in &fb.entries {
                let comp = if e.compressed {
                    format!(
                        "compressed:{} ({} -> {} B)",
                        e.compression.as_str(),
                        e.compressed_size,
                        e.uncompressed_size
                    )
                } else {
                    format!("uncompressed ({} B)", e.uncompressed_size)
                };
                let _ = writeln!(
                    out,
                    "  [{}] {}  {}  flags={:#x}  {}",
                    e.index,
                    e.kind.as_str(),
                    e.sm_arch,
                    e.flags,
                    comp
                );
                if let Some(cubin) = &e.cubin {
                    write_cubin_text(&mut out, cubin, "      ");
                }
                if let Some(ptx) = &e.ptx {
                    let _ = writeln!(
                        out,
                        "      PTX version={} target={} addr_size={} kernels=[{}]",
                        ptx.version.as_deref().unwrap_or("-"),
                        ptx.target.as_deref().unwrap_or("-"),
                        ptx.address_size.map_or_else(|| "-".into(), |b| b.to_string()),
                        ptx.kernels.join(", ")
                    );
                }
            }
        }
        if let Some(cubin) = &self.standalone_cubin {
            let _ = writeln!(out, "\nCUDA Cubin (EM_CUDA, {}, e_flags={:#x}):", cubin.sm_arch, cubin.e_flags);
            write_cubin_text(&mut out, cubin, "  ");
        }
        for (i, obj) in self.amdgpu_objects.iter().enumerate() {
            let _ = writeln!(
                out,
                "\nAMDGPU Code Object #{i} ({} @ {:#x}, {}, {} bytes):",
                obj.source, obj.offset, obj.gpu_target, obj.size
            );
            write_amdgpu_text(&mut out, obj, "  ");
        }
        for (i, b) in self.offload_bundles.iter().enumerate() {
            let _ = writeln!(
                out,
                "\nClang Offload Bundle #{i} ({} @ {:#x}, {} entries):",
                b.source,
                b.offset,
                b.entries.len()
            );
            for e in &b.entries {
                let _ =
                    writeln!(out, "  [{}] {} ({} bytes @ {:#x})", e.index, e.triple, e.size, e.file_offset);
                if let Some(obj) = &e.amdgpu {
                    write_amdgpu_text(&mut out, obj, "      ");
                }
            }
        }
        if let Some(rom) = &self.pci_rom {
            let _ = writeln!(out, "\nPCI Option ROM ({} image(s)):", rom.images.len());
            for img in &rom.images {
                let _ = write!(out, "  image[{}] @ {:#x} len={} B", img.index, img.offset, img.length);
                if let Some(pcir) = &img.pcir {
                    let vendor = pcir.vendor_name.unwrap_or("unknown");
                    let _ = writeln!(
                        out,
                        "  PCIR vendor={:#06x} ({}) device={:#06x} type={} ({:#04x}) last={}",
                        pcir.vendor_id,
                        vendor,
                        pcir.device_id,
                        pcir.code_type_name,
                        pcir.code_type,
                        pcir.last_image
                    );
                } else {
                    let _ = writeln!(out);
                }
                if let Some(bit) = &img.nvidia_bit {
                    let _ = writeln!(
                        out,
                        "    NVIDIA BIT v{} @ {:#x} checksum={} bios={} dcb={} falcon_ucode={}",
                        bit.version_str,
                        bit.offset,
                        if bit.checksum_valid { "ok" } else { "bad" },
                        bit.bios_version.as_deref().unwrap_or("-"),
                        bit.dcb_ptr.map_or_else(|| "-".into(), |p| format!("{p:#06x}")),
                        bit.falcon_ucode_table_ptr.map_or_else(|| "-".into(), |p| format!("{p:#010x}")),
                    );
                    for s in &bit.strings {
                        let _ = writeln!(out, "      string: {s}");
                    }
                    for t in &bit.tokens {
                        let _ = write!(
                            out,
                            "      token '{}' ({:#04x}) {:<18} v{} size={:<4} ptr={:#06x}",
                            t.id_char, t.id, t.name, t.data_version, t.data_size, t.data_ptr
                        );
                        if let Some(sum) = &t.summary {
                            let _ = write!(out, "  {sum}");
                        }
                        let _ = writeln!(out);
                    }
                }
            }
        }
        if !extracted.is_empty() {
            let _ = writeln!(out, "\nExtracted {} slice(s):", extracted.len());
            for ex in extracted {
                let _ = writeln!(out, "  {} ({}, {} bytes)", ex.path.display(), ex.kind, ex.bytes);
            }
        }
        out
    }
}

fn write_cubin_json(j: &mut JsonBuf, cubin: &CubinInfo) {
    j.bool_field("is_64bit", cubin.is_64bit);
    j.str_field("sm_arch", &cubin.sm_arch);
    j.str_field("e_flags", &format!("{:#x}", cubin.e_flags));
    j.u64_field("section_count", cubin.section_count as u64);
    j.array_field("kernels");
    for k in &cubin.kernels {
        j.begin_object();
        j.str_field("name", &k.name);
        j.str_field("section", &k.section);
        j.u64_field("size", k.size);
        j.str_field("address", &format!("{:#x}", k.address));
        j.end_object();
    }
    j.end_array();
    j.array_field("nv_info");
    for info in &cubin.nv_info {
        j.begin_object();
        j.str_field("name", &info.name);
        j.u64_field("size", info.size);
        j.u64_field("attribute_count", info.attribute_count as u64);
        match info.reg_count {
            Some(r) => j.u64_field("reg_count", u64::from(r)),
            None => j.null_field("reg_count"),
        }
        match info.frame_size {
            Some(f) => j.u64_field("frame_size", u64::from(f)),
            None => j.null_field("frame_size"),
        }
        j.end_object();
    }
    j.end_array();
}

fn write_amdgpu_json(j: &mut JsonBuf, obj: &AmdGpuObject) {
    j.str_field("source", &obj.source);
    j.str_field("offset", &format!("{:#x}", obj.offset));
    j.u64_field("size", obj.size as u64);
    j.str_field("gpu_target", &obj.gpu_target);
    j.str_field("e_flags", &format!("{:#x}", obj.e_flags));
    j.bool_field("is_64bit", obj.is_64bit);
    j.u64_field("section_count", obj.section_count as u64);
    j.array_field("kernels");
    for k in &obj.kernels {
        j.begin_object();
        j.str_field("name", &k.name);
        j.opt_str_field("descriptor_symbol", k.descriptor_symbol.as_deref());
        j.str_field("address", &format!("{:#x}", k.address));
        j.u64_field("size", k.size);
        j.end_object();
    }
    j.end_array();
    j.array_field("metadata");
    for m in &obj.metadata {
        j.begin_object();
        j.str_field("note_name", &m.note_name);
        j.u64_field("note_type", u64::from(m.note_type));
        j.str_field("format", &m.format);
        j.opt_str_field("amdhsa_version", m.amdhsa_version.as_deref());
        j.opt_str_field("target", m.target.as_deref());
        j.array_field("kernels");
        for k in &m.kernels {
            j.begin_object();
            j.str_field("name", &k.name);
            j.opt_str_field("symbol", k.symbol.as_deref());
            match k.sgpr_count {
                Some(v) => j.u64_field("sgpr_count", v),
                None => j.null_field("sgpr_count"),
            }
            match k.vgpr_count {
                Some(v) => j.u64_field("vgpr_count", v),
                None => j.null_field("vgpr_count"),
            }
            match k.kernarg_segment_size {
                Some(v) => j.u64_field("kernarg_segment_size", v),
                None => j.null_field("kernarg_segment_size"),
            }
            match k.group_segment_fixed_size {
                Some(v) => j.u64_field("group_segment_fixed_size", v),
                None => j.null_field("group_segment_fixed_size"),
            }
            match k.private_segment_fixed_size {
                Some(v) => j.u64_field("private_segment_fixed_size", v),
                None => j.null_field("private_segment_fixed_size"),
            }
            j.end_object();
        }
        j.end_array();
        j.end_object();
    }
    j.end_array();
}

fn write_cubin_text(out: &mut String, cubin: &CubinInfo, indent: &str) {
    let _ = writeln!(
        out,
        "{indent}cubin: {} ({} sections, {} kernels)",
        cubin.sm_arch,
        cubin.section_count,
        cubin.kernels.len()
    );
    for k in &cubin.kernels {
        let _ = writeln!(out, "{indent}  kernel {} ({}, {} B @ {:#x})", k.name, k.section, k.size, k.address);
    }
    for info in &cubin.nv_info {
        let _ = write!(out, "{indent}  meta {} ({} B, {} attrs", info.name, info.size, info.attribute_count);
        if let Some(r) = info.reg_count {
            let _ = write!(out, ", regs={r}");
        }
        if let Some(f) = info.frame_size {
            let _ = write!(out, ", frame={f}");
        }
        let _ = writeln!(out, ")");
    }
}

fn write_amdgpu_text(out: &mut String, obj: &AmdGpuObject, indent: &str) {
    let _ = writeln!(
        out,
        "{indent}target: {} (e_flags={:#x}, {} sections)",
        obj.gpu_target, obj.e_flags, obj.section_count
    );
    for k in &obj.kernels {
        let desc = k.descriptor_symbol.as_deref().map_or(String::new(), |d| format!(" [{d}]"));
        let _ = writeln!(out, "{indent}  kernel {}{} ({} B @ {:#x})", k.name, desc, k.size, k.address);
    }
    for m in &obj.metadata {
        let _ = writeln!(
            out,
            "{indent}  note {}:{} ({}) amdhsa={} target={} kernels={}",
            m.note_name,
            m.note_type,
            m.format,
            m.amdhsa_version.as_deref().unwrap_or("-"),
            m.target.as_deref().unwrap_or("-"),
            m.kernels.len()
        );
        for k in &m.kernels {
            let _ = writeln!(
                out,
                "{indent}    meta kernel {} sgprs={} vgprs={} kernarg={} lds={}",
                k.name,
                k.sgpr_count.map_or_else(|| "-".into(), |v| v.to_string()),
                k.vgpr_count.map_or_else(|| "-".into(), |v| v.to_string()),
                k.kernarg_segment_size.map_or_else(|| "-".into(), |v| v.to_string()),
                k.group_segment_fixed_size.map_or_else(|| "-".into(), |v| v.to_string()),
            );
        }
    }
}

/// Inspects an in-memory byte slice for GPU and firmware containers. Never panics.
pub fn inspect_bytes(data: &[u8], source_name: &str) -> ContainerReport {
    let mut cuda_fatbins = Vec::new();
    let mut standalone_cubin = None;
    let mut amdgpu_objects = Vec::new();
    let mut offload_bundles = Vec::new();
    let mut pci_rom = None;
    let mut outer_format = "raw".to_string();

    if le32(data, 0) == Some(FATBIN_MAGIC) {
        outer_format = "cuda-fatbin".to_string();
        cuda_fatbins.extend(parse_fatbin_stream(data, 0, "standalone"));
    } else if data.starts_with(amdgpu::CLANG_OFFLOAD_MAGIC) {
        outer_format = "clang-offload-bundle".to_string();
        offload_bundles.extend(parse_offload_bundles(data, 0, "standalone"));
    } else if let Some(hdr) = parse_elf_header(data) {
        if hdr.e_machine == EM_CUDA {
            outer_format = "cuda-cubin".to_string();
            standalone_cubin = parse_cubin(data);
        } else if hdr.e_machine == EM_AMDGPU {
            outer_format = "amdgpu-elf".to_string();
            if let Some(obj) = parse_amdgpu_elf(data, 0, "standalone") {
                amdgpu_objects.push(obj);
            }
        } else {
            outer_format = if hdr.is_64 { "elf64".to_string() } else { "elf32".to_string() };
            let sections = parse_elf_sections(data, &hdr);
            for sec in &sections {
                let Some(bytes) = section_bytes(data, sec) else { continue };
                if is_cuda_fatbin_section(&sec.name) {
                    cuda_fatbins.extend(parse_fatbin_stream(bytes, sec.sh_offset, &sec.name));
                } else if is_hip_fatbin_section(&sec.name) {
                    offload_bundles.extend(parse_offload_bundles(bytes, sec.sh_offset, &sec.name));
                }
            }
        }
    } else if let Some(pe_secs) = parse_pe_sections(data) {
        outer_format = "pe".to_string();
        for sec in &pe_secs {
            let Some(end) = sec.raw_offset.checked_add(sec.raw_size) else { continue };
            let Some(bytes) = data.get(sec.raw_offset..end) else { continue };
            if is_cuda_fatbin_section(&sec.name) {
                cuda_fatbins.extend(parse_fatbin_stream(bytes, sec.raw_offset, &sec.name));
            } else if is_hip_fatbin_section(&sec.name) {
                offload_bundles.extend(parse_offload_bundles(bytes, sec.raw_offset, &sec.name));
            }
        }
    } else if let Some(rom) = parse_pci_rom(data) {
        outer_format = if rom.images.iter().any(|i| i.nvidia_bit.is_some()) {
            "nvidia-vbios".to_string()
        } else {
            "pci-option-rom".to_string()
        };
        pci_rom = Some(rom);
    }

    ContainerReport {
        path: source_name.to_string(),
        file_size: data.len(),
        outer_format,
        cuda_fatbins,
        standalone_cubin,
        amdgpu_objects,
        offload_bundles,
        pci_rom,
    }
}

/// Reads `path` from disk and inspects it.
pub fn inspect_file(path: impl AsRef<Path>) -> io::Result<(Vec<u8>, ContainerReport)> {
    let path = path.as_ref();
    let data = fs::read(path)?;
    let report = inspect_bytes(&data, &path.display().to_string());
    Ok((data, report))
}

/// Extracts all discovered slices (PTX, cubins, AMDGPU offload objects, PCI ROM images) into `out_dir`.
pub fn extract_slices(
    data: &[u8],
    report: &ContainerReport,
    out_dir: impl AsRef<Path>,
) -> io::Result<Vec<ExtractedFile>> {
    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir)?;
    let mut extracted = Vec::new();

    for (c_idx, fb) in report.cuda_fatbins.iter().enumerate() {
        for entry in &fb.entries {
            let Some(bytes) = extract_fatbin_entry(data, entry) else { continue };
            let ext = if entry.compression == Compression::Zstd {
                format!("{}.zst", entry.kind.extension())
            } else {
                entry.kind.extension().to_string()
            };
            let filename = format!("fatbin_{c_idx}_{}_{}.{ext}", entry.index, sanitize_name(&entry.sm_arch));
            let dest = out_dir.join(filename);
            fs::write(&dest, &bytes)?;
            extracted.push(ExtractedFile {
                path: dest,
                kind: format!("cuda-{}", entry.kind.as_str().to_lowercase()),
                bytes: bytes.len(),
            });
        }
    }

    for (b_idx, bundle) in report.offload_bundles.iter().enumerate() {
        for entry in &bundle.entries {
            if entry.size == 0 {
                continue;
            }
            let Some(end) = entry.file_offset.checked_add(entry.size) else { continue };
            let Some(bytes) = data.get(entry.file_offset..end) else { continue };
            let ext = if entry.amdgpu.is_some() { "hsaco" } else { "bin" };
            let filename = format!("offload_{b_idx}_{}_{}.{ext}", entry.index, sanitize_name(&entry.triple));
            let dest = out_dir.join(filename);
            fs::write(&dest, bytes)?;
            extracted.push(ExtractedFile {
                path: dest,
                kind: if entry.amdgpu.is_some() { "amdgpu-hsaco".into() } else { "offload-slice".into() },
                bytes: bytes.len(),
            });
        }
    }

    if let Some(rom) = &report.pci_rom {
        for img in &rom.images {
            let Some(end) = img.offset.checked_add(img.length) else { continue };
            let Some(bytes) = data.get(img.offset..end) else { continue };
            let tag =
                img.pcir.as_ref().map(|p| sanitize_name(p.code_type_name)).unwrap_or_else(|| "raw".into());
            let filename = format!("rom_{}_{tag}.bin", img.index);
            let dest = out_dir.join(filename);
            fs::write(&dest, bytes)?;
            extracted.push(ExtractedFile { path: dest, kind: format!("pci-rom-{tag}"), bytes: bytes.len() });
        }
    }

    Ok(extracted)
}

fn sanitize_name(s: &str) -> String {
    let out: String =
        s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
    if out.is_empty() { "slice".to_string() } else { out }
}
