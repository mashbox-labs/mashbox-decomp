use std::path::PathBuf;

use fd_containers::cuda::{
    Compression, FATBIN_FLAG_64BIT, FATBIN_FLAG_COMPRESSED_LZ4, FATBIN_FLAG_COMPRESSED_ZSTD, FATBIN_MAGIC,
    FatbinKind, ZSTD_MAGIC,
};
use fd_containers::vbios::{BIT_SIGNATURE, PCIR_SIGNATURE, ROM_SIGNATURE};
use fd_containers::{extract_slices, inspect_bytes};

/// Builds a valid minimal ELF64 file with arbitrary `e_machine`, `e_flags`, sections, and optional symbols.
fn build_elf64(
    e_machine: u16,
    e_flags: u32,
    extra_sections: &[(&str, u32, u64, u64, Vec<u8>)], // (name, sh_type, sh_flags, sh_addr, data)
    symbols: &[(&str, u8, u64, u64, u16)],             // (name, st_type, value, size, shndx)
) -> Vec<u8> {
    // Section 0: NULL
    // Sections 1..=extra_sections.len()
    // Optional .strtab + .symtab
    // Last section: .shstrtab
    let mut shstrtab = vec![0u8];
    let add_str = |tbl: &mut Vec<u8>, s: &str| -> u32 {
        let off = tbl.len() as u32;
        tbl.extend_from_slice(s.as_bytes());
        tbl.push(0);
        off
    };

    struct SecDef {
        sh_name: u32,
        sh_type: u32,
        sh_flags: u64,
        sh_addr: u64,
        sh_link: u32,
        sh_entsize: u64,
        data: Vec<u8>,
    }

    let mut sec_defs: Vec<SecDef> = Vec::new();
    // Section 0: SHT_NULL
    sec_defs.push(SecDef {
        sh_name: 0,
        sh_type: 0,
        sh_flags: 0,
        sh_addr: 0,
        sh_link: 0,
        sh_entsize: 0,
        data: Vec::new(),
    });

    for (name, sh_type, sh_flags, sh_addr, data) in extra_sections {
        let sh_name = add_str(&mut shstrtab, name);
        sec_defs.push(SecDef {
            sh_name,
            sh_type: *sh_type,
            sh_flags: *sh_flags,
            sh_addr: *sh_addr,
            sh_link: 0,
            sh_entsize: 0,
            data: data.clone(),
        });
    }

    if !symbols.is_empty() {
        let mut strtab = vec![0u8];
        let mut symtab = vec![0u8; 24]; // STN_UNDEF
        for (name, st_type, value, size, shndx) in symbols {
            let st_name = add_str(&mut strtab, name);
            let mut rec = [0u8; 24];
            rec[0..4].copy_from_slice(&st_name.to_le_bytes());
            rec[4] = (1 << 4) | (*st_type & 0xf); // STB_GLOBAL | st_type
            rec[6..8].copy_from_slice(&shndx.to_le_bytes());
            rec[8..16].copy_from_slice(&value.to_le_bytes());
            rec[16..24].copy_from_slice(&size.to_le_bytes());
            symtab.extend_from_slice(&rec);
        }
        let strtab_idx = sec_defs.len() as u32;
        let strtab_name = add_str(&mut shstrtab, ".strtab");
        sec_defs.push(SecDef {
            sh_name: strtab_name,
            sh_type: 3,
            sh_flags: 0,
            sh_addr: 0,
            sh_link: 0,
            sh_entsize: 0,
            data: strtab,
        }); // SHT_STRTAB
        let symtab_name = add_str(&mut shstrtab, ".symtab");
        sec_defs.push(SecDef {
            sh_name: symtab_name,
            sh_type: 2,
            sh_flags: 0,
            sh_addr: 0,
            sh_link: strtab_idx,
            sh_entsize: 24,
            data: symtab,
        }); // SHT_SYMTAB
    }

    let shstrndx = sec_defs.len() as u16;
    let shstrtab_name = add_str(&mut shstrtab, ".shstrtab");
    sec_defs.push(SecDef {
        sh_name: shstrtab_name,
        sh_type: 3,
        sh_flags: 0,
        sh_addr: 0,
        sh_link: 0,
        sh_entsize: 0,
        data: shstrtab,
    });

    let mut buf = vec![0u8; 64]; // ELF64 header
    let mut offsets = Vec::with_capacity(sec_defs.len());
    for s in &sec_defs {
        while !buf.len().is_multiple_of(8) {
            buf.push(0);
        }
        offsets.push(buf.len() as u64);
        buf.extend_from_slice(&s.data);
    }
    while !buf.len().is_multiple_of(8) {
        buf.push(0);
    }
    let shoff = buf.len() as u64;

    for (i, s) in sec_defs.iter().enumerate() {
        let mut sh = [0u8; 64];
        sh[0..4].copy_from_slice(&s.sh_name.to_le_bytes());
        sh[4..8].copy_from_slice(&s.sh_type.to_le_bytes());
        sh[8..16].copy_from_slice(&s.sh_flags.to_le_bytes());
        sh[16..24].copy_from_slice(&s.sh_addr.to_le_bytes());
        sh[24..32].copy_from_slice(&(if i == 0 { 0u64 } else { offsets[i] }).to_le_bytes());
        sh[32..40].copy_from_slice(&(s.data.len() as u64).to_le_bytes());
        sh[40..44].copy_from_slice(&s.sh_link.to_le_bytes());
        sh[56..64].copy_from_slice(&s.sh_entsize.to_le_bytes());
        buf.extend_from_slice(&sh);
    }

    // Fill ELF64 header
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&e_machine.to_le_bytes());
    buf[20..24].copy_from_slice(&1u32.to_le_bytes());
    buf[40..48].copy_from_slice(&shoff.to_le_bytes());
    buf[48..52].copy_from_slice(&e_flags.to_le_bytes());
    buf[52..54].copy_from_slice(&64u16.to_le_bytes()); // ehsize
    buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // shentsize
    buf[60..62].copy_from_slice(&(sec_defs.len() as u16).to_le_bytes());
    buf[62..64].copy_from_slice(&shstrndx.to_le_bytes());
    buf
}

fn build_cubin_fixture() -> Vec<u8> {
    // .nv.info.flash_attn_fwd with EIATTR_REGCOUNT (0x2f) = 64 and EIATTR_FRAME_SIZE (0x11) = 128
    let mut nv_info = Vec::new();
    // EIFMT_SVAL (4), EIATTR_REGCOUNT (0x2f), len = 8
    nv_info.extend_from_slice(&[4, 0x2f, 8, 0]);
    nv_info.extend_from_slice(&1u32.to_le_bytes()); // sym_idx
    nv_info.extend_from_slice(&64u32.to_le_bytes()); // reg_count = 64
    // EIFMT_SVAL (4), EIATTR_FRAME_SIZE (0x11), len = 8
    nv_info.extend_from_slice(&[4, 0x11, 8, 0]);
    nv_info.extend_from_slice(&1u32.to_le_bytes());
    nv_info.extend_from_slice(&128u32.to_le_bytes());

    build_elf64(
        190, // EM_CUDA
        120, // sm_120
        &[
            (".text.flash_attn_fwd", 1, 6, 0x1000, vec![0x00; 256]),
            (".nv.info.flash_attn_fwd", 1, 0, 0, nv_info),
        ],
        &[("flash_attn_fwd", 2, 0x1000, 256, 1)],
    )
}

/// Encodes a literal-only LZ4 block (valid raw LZ4 block for testing decompression).
fn lz4_literal_only(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let len = input.len();
    if len < 15 {
        out.push((len as u8) << 4);
    } else {
        out.push(15 << 4);
        let mut rem = len - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(input);
    out
}

fn build_fatbin_entry(kind: u16, arch: u32, flags: u64, payload: &[u8], uncompressed_size: u64) -> Vec<u8> {
    let mut padded = payload.to_vec();
    while !padded.len().is_multiple_of(8) {
        padded.push(0);
    }
    let mut hdr = vec![0u8; 0x40];
    hdr[0..2].copy_from_slice(&kind.to_le_bytes());
    hdr[2..4].copy_from_slice(&0x0101u16.to_le_bytes());
    hdr[4..8].copy_from_slice(&0x40u32.to_le_bytes());
    hdr[8..16].copy_from_slice(&(padded.len() as u64).to_le_bytes());
    if (flags & (FATBIN_FLAG_COMPRESSED_LZ4 | FATBIN_FLAG_COMPRESSED_ZSTD)) != 0 {
        hdr[0x10..0x14].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    }
    hdr[0x18..0x1a].copy_from_slice(&0u16.to_le_bytes()); // minor
    hdr[0x1a..0x1c].copy_from_slice(&12u16.to_le_bytes()); // major
    hdr[0x1c..0x20].copy_from_slice(&arch.to_le_bytes());
    hdr[0x28..0x30].copy_from_slice(&flags.to_le_bytes());
    hdr[0x38..0x40].copy_from_slice(&uncompressed_size.to_le_bytes());
    hdr.extend_from_slice(&padded);
    hdr
}

fn build_fatbin_fixture() -> Vec<u8> {
    let ptx_text = b".version 8.4\n.target sm_90\n.address_size 64\n.visible .entry gemm_fp8_kernel(\n    .param .u64 a\n)\n{\n    ret;\n}\n";
    let ptx_lz4_src =
        b".version 8.2\n.target sm_89\n.address_size 64\n.visible .entry rotary_emb_kernel() { ret; }\n";
    let ptx_lz4 = lz4_literal_only(ptx_lz4_src);
    let cubin = build_cubin_fixture();
    let mut zstd_stub = ZSTD_MAGIC.to_vec();
    zstd_stub.extend_from_slice(&[0x00; 12]);

    let mut payload = Vec::new();
    payload.extend_from_slice(&build_fatbin_entry(1, 90, FATBIN_FLAG_64BIT, ptx_text, ptx_text.len() as u64));
    payload.extend_from_slice(&build_fatbin_entry(
        1,
        89,
        FATBIN_FLAG_64BIT | FATBIN_FLAG_COMPRESSED_LZ4,
        &ptx_lz4,
        ptx_lz4_src.len() as u64,
    ));
    payload.extend_from_slice(&build_fatbin_entry(2, 120, FATBIN_FLAG_64BIT, &cubin, cubin.len() as u64));
    payload.extend_from_slice(&build_fatbin_entry(
        2,
        90,
        FATBIN_FLAG_64BIT | FATBIN_FLAG_COMPRESSED_ZSTD,
        &zstd_stub,
        4096,
    ));

    let mut out = Vec::new();
    out.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // version
    out.extend_from_slice(&16u16.to_le_bytes()); // header_size
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

fn mp_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    if b.len() < 32 {
        out.push(0xa0 | (b.len() as u8));
    } else {
        out.push(0xd9);
        out.push(b.len() as u8);
    }
    out.extend_from_slice(b);
}

fn build_amdgpu_fixture() -> Vec<u8> {
    // Build MsgPack NT_AMDGPU_METADATA:
    // { "amdhsa.version": [1, 2], "amdhsa.target": "amdgcn-amd-amdhsa--gfx942",
    //   "amdhsa.kernels": [ { ".name": "rmsnorm_f16", ".symbol": "rmsnorm_f16.kd",
    //     ".sgpr_count": 48, ".vgpr_count": 64, ".kernarg_segment_size": 56,
    //     ".group_segment_fixed_size": 4096 } ] }
    let mut mp = Vec::new();
    mp.push(0x83); // fixmap(3)
    mp_str(&mut mp, "amdhsa.version");
    mp.extend_from_slice(&[0x92, 1, 2]); // fixarray [1, 2]
    mp_str(&mut mp, "amdhsa.target");
    mp_str(&mut mp, "amdgcn-amd-amdhsa--gfx942");
    mp_str(&mut mp, "amdhsa.kernels");
    mp.push(0x91); // fixarray(1)
    mp.push(0x86); // fixmap(6)
    mp_str(&mut mp, ".name");
    mp_str(&mut mp, "rmsnorm_f16");
    mp_str(&mut mp, ".symbol");
    mp_str(&mut mp, "rmsnorm_f16.kd");
    mp_str(&mut mp, ".sgpr_count");
    mp.push(48);
    mp_str(&mut mp, ".vgpr_count");
    mp.push(64);
    mp_str(&mut mp, ".kernarg_segment_size");
    mp.push(56);
    mp_str(&mut mp, ".group_segment_fixed_size");
    mp.push(0xcd); // uint16
    mp.extend_from_slice(&4096u16.to_be_bytes());

    // Build ELF note ("AMDGPU\0", type=32, desc=mp)
    let name = b"AMDGPU\0";
    let mut note = Vec::new();
    note.extend_from_slice(&(name.len() as u32).to_le_bytes());
    note.extend_from_slice(&(mp.len() as u32).to_le_bytes());
    note.extend_from_slice(&32u32.to_le_bytes()); // NT_AMDGPU_METADATA
    note.extend_from_slice(name);
    while !note.len().is_multiple_of(4) {
        note.push(0);
    }
    note.extend_from_slice(&mp);
    while !note.len().is_multiple_of(4) {
        note.push(0);
    }

    build_elf64(
        224,  // EM_AMDGPU
        0x4c, // EF_AMDGPU_MACH_AMDGCN_GFX942
        &[(".text", 1, 6, 0x2000, vec![0u8; 128]), (".note", 7, 0, 0, note)],
        &[("rmsnorm_f16.kd", 1, 0x2000, 64, 1), ("rmsnorm_f16", 2, 0x2040, 64, 1)],
    )
}

fn build_offload_bundle(triple: &str, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"__CLANG_OFFLOAD_BUNDLE__");
    out.extend_from_slice(&1u64.to_le_bytes());
    let header_len = 24 + 8 + 24 + triple.len();
    out.extend_from_slice(&(header_len as u64).to_le_bytes()); // offset
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes()); // size
    out.extend_from_slice(&(triple.len() as u64).to_le_bytes()); // triple_size
    out.extend_from_slice(triple.as_bytes());
    out.extend_from_slice(payload);
    out
}

fn build_vbios_fixture() -> Vec<u8> {
    // Image 0: 1024 bytes (2 x 512B blocks) x86 NVIDIA VBIOS with PCIR + BIT header
    let mut img0 = vec![0u8; 1024];
    img0[0..2].copy_from_slice(&ROM_SIGNATURE);
    img0[2] = 2; // 2 * 512 = 1024 bytes
    img0[0x18..0x1a].copy_from_slice(&0x0040u16.to_le_bytes()); // PCIR at 0x40
    img0[0x36..0x38].copy_from_slice(&0x0300u16.to_le_bytes()); // DCB pointer

    // PCIR at 0x40
    img0[0x40..0x44].copy_from_slice(PCIR_SIGNATURE);
    img0[0x44..0x46].copy_from_slice(&0x10DEu16.to_le_bytes()); // NVIDIA
    img0[0x46..0x48].copy_from_slice(&0x2684u16.to_le_bytes()); // RTX 4090
    img0[0x4a..0x4c].copy_from_slice(&24u16.to_le_bytes()); // struct len
    img0[0x4c] = 3; // rev
    img0[0x4d..0x50].copy_from_slice(&[0x00, 0x00, 0x03]); // VGA display controller
    img0[0x50..0x52].copy_from_slice(&2u16.to_le_bytes()); // 2 * 512 = 1024 B
    img0[0x52..0x54].copy_from_slice(&0x0001u16.to_le_bytes()); // code rev
    img0[0x54] = 0x00; // x86/PC-AT
    img0[0x55] = 0x00; // NOT last image

    // BIT header at 0x100 (12 bytes header + 6 tokens * 6 bytes = 48 bytes)
    let bit_off = 0x100usize;
    img0[bit_off..bit_off + 6].copy_from_slice(&BIT_SIGNATURE);
    img0[bit_off + 6..bit_off + 8].copy_from_slice(&0x0100u16.to_le_bytes()); // v1.00
    img0[bit_off + 8] = 12; // header_size
    img0[bit_off + 9] = 6; // token_size
    img0[bit_off + 10] = 6; // 6 tokens
    let sum: u8 = img0[bit_off..bit_off + 11].iter().fold(0u8, |a, &b| a.wrapping_add(b));
    img0[bit_off + 11] = 0u8.wrapping_sub(sum); // valid checksum

    let tokens: &[(u8, u8, u16, u16)] = &[
        (0x42, 2, 16, 0x200), // 'B' BIOSDATA
        (0x43, 2, 8, 0x220),  // 'C' CLOCK_PTRS
        (0x50, 2, 8, 0x230),  // 'P' PERF_PTRS
        (0x4D, 2, 8, 0x240),  // 'M' MEMORY_PTRS
        (0x53, 2, 6, 0x250),  // 'S' STRING_PTRS
        (0x70, 2, 8, 0x260),  // 'p' FALCON_DATA
    ];
    for (i, &(id, ver, sz, ptr)) in tokens.iter().enumerate() {
        let t = bit_off + 12 + i * 6;
        img0[t] = id;
        img0[t + 1] = ver;
        img0[t + 2..t + 4].copy_from_slice(&sz.to_le_bytes());
        img0[t + 4..t + 6].copy_from_slice(&ptr.to_le_bytes());
    }

    // BIOSDATA at 0x200: version 95.02.3C.00.01 (bytes [0x00, 0x3C, 0x02, 0x95, 0x01])
    img0[0x200..0x205].copy_from_slice(&[0x00, 0x3C, 0x02, 0x95, 0x01]);
    // CLOCK/PERF/MEMORY table pointers
    img0[0x220..0x222].copy_from_slice(&0x0320u16.to_le_bytes());
    img0[0x230..0x232].copy_from_slice(&0x0340u16.to_le_bytes());
    img0[0x240..0x242].copy_from_slice(&0x0360u16.to_le_bytes());
    // STRING_PTRS at 0x250 -> points to 0x280
    let signon = b"NVIDIA GeForce RTX 4090 VGA BIOS";
    img0[0x250..0x252].copy_from_slice(&0x0280u16.to_le_bytes());
    img0[0x252] = signon.len() as u8;
    img0[0x280..0x280 + signon.len()].copy_from_slice(signon);
    // FALCON_DATA at 0x260 -> ucode table ptr 0x0001_4800
    img0[0x260..0x264].copy_from_slice(&0x0001_4800u32.to_le_bytes());

    // Image 1: 512 bytes EFI image (last_image = true)
    let mut img1 = vec![0u8; 512];
    img1[0..2].copy_from_slice(&ROM_SIGNATURE);
    img1[2] = 1;
    img1[0x18..0x1a].copy_from_slice(&0x0040u16.to_le_bytes());
    img1[0x40..0x44].copy_from_slice(PCIR_SIGNATURE);
    img1[0x44..0x46].copy_from_slice(&0x10DEu16.to_le_bytes());
    img1[0x46..0x48].copy_from_slice(&0x2684u16.to_le_bytes());
    img1[0x4a..0x4c].copy_from_slice(&24u16.to_le_bytes());
    img1[0x50..0x52].copy_from_slice(&1u16.to_le_bytes()); // 512 B
    img1[0x54] = 0x03; // EFI
    img1[0x55] = 0x80; // last_image = true

    img0.extend_from_slice(&img1);
    img0
}

#[test]
fn inspect_cuda_fatbin_ptx_lz4_cubin_zstd() {
    let fatbin = build_fatbin_fixture();
    let report = inspect_bytes(&fatbin, "test.fatbin");
    assert!(report.found_any());
    assert_eq!(report.outer_format, "cuda-fatbin");
    assert_eq!(report.cuda_fatbins.len(), 1);
    let fb = &report.cuda_fatbins[0];
    assert_eq!(fb.entries.len(), 4);

    // Entry 0: uncompressed PTX sm_90
    assert_eq!(fb.entries[0].kind, FatbinKind::Ptx);
    assert_eq!(fb.entries[0].sm_arch, "compute_90");
    assert!(!fb.entries[0].compressed);
    let ptx0 = fb.entries[0].ptx.as_ref().expect("ptx parsed");
    assert_eq!(ptx0.version.as_deref(), Some("8.4"));
    assert_eq!(ptx0.target.as_deref(), Some("sm_90"));
    assert_eq!(ptx0.address_size, Some(64));
    assert_eq!(ptx0.kernels, vec!["gemm_fp8_kernel"]);

    // Entry 1: LZ4 compressed PTX sm_89
    assert_eq!(fb.entries[1].kind, FatbinKind::Ptx);
    assert!(fb.entries[1].compressed);
    assert_eq!(fb.entries[1].compression, Compression::Lz4);
    let ptx1 = fb.entries[1].ptx.as_ref().expect("lz4 ptx decompressed & parsed");
    assert_eq!(ptx1.kernels, vec!["rotary_emb_kernel"]);

    // Entry 2: uncompressed cubin sm_120
    assert_eq!(fb.entries[2].kind, FatbinKind::Elf);
    assert_eq!(fb.entries[2].sm_arch, "sm_120");
    let cubin = fb.entries[2].cubin.as_ref().expect("cubin parsed");
    assert_eq!(cubin.sm_arch, "sm_120");
    assert_eq!(cubin.kernels.len(), 1);
    assert_eq!(cubin.kernels[0].name, "flash_attn_fwd");
    assert_eq!(cubin.nv_info.len(), 1);
    assert_eq!(cubin.nv_info[0].reg_count, Some(64));
    assert_eq!(cubin.nv_info[0].frame_size, Some(128));

    // Entry 3: ZSTD compressed cubin
    assert_eq!(fb.entries[3].compression, Compression::Zstd);
    assert_eq!(fb.entries[3].uncompressed_size, 4096);

    // Test slice extraction
    let tmp = std::env::temp_dir().join(format!("fd_containers_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let extracted = extract_slices(&fatbin, &report, &tmp).expect("extract");
    assert_eq!(extracted.len(), 4);
    assert!(extracted.iter().any(|e| e.path.extension().and_then(|s| s.to_str()) == Some("ptx")));
    assert!(extracted.iter().any(|e| e.path.extension().and_then(|s| s.to_str()) == Some("cubin")));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn inspect_embedded_nv_fatbin_and_hip_fatbin_in_elf() {
    let fatbin = build_fatbin_fixture();
    let amd = build_amdgpu_fixture();
    let bundle = build_offload_bundle("hipv4-amdgcn-amd-amdhsa--gfx942", &amd);
    let host_elf = build_elf64(
        62, // EM_X86_64
        0,
        &[(".nv_fatbin", 1, 2, 0x4000, fatbin), (".hip_fatbin", 1, 2, 0x8000, bundle)],
        &[],
    );
    let report = inspect_bytes(&host_elf, "host_gpu_app");
    assert_eq!(report.outer_format, "elf64");
    assert_eq!(report.cuda_fatbins.len(), 1);
    assert_eq!(report.cuda_fatbins[0].source, ".nv_fatbin");
    assert_eq!(report.offload_bundles.len(), 1);
    assert_eq!(report.offload_bundles[0].source, ".hip_fatbin");
    let entry = &report.offload_bundles[0].entries[0];
    assert_eq!(entry.triple, "hipv4-amdgcn-amd-amdhsa--gfx942");
    let obj = entry.amdgpu.as_ref().expect("embedded amdgpu parsed");
    assert_eq!(obj.gpu_target, "gfx942");
    assert_eq!(obj.kernels[0].name, "rmsnorm_f16");
    assert_eq!(obj.kernels[0].descriptor_symbol.as_deref(), Some("rmsnorm_f16.kd"));
    assert_eq!(obj.metadata.len(), 1);
    assert_eq!(obj.metadata[0].amdhsa_version.as_deref(), Some("1.2"));
    assert_eq!(obj.metadata[0].kernels[0].sgpr_count, Some(48));
    assert_eq!(obj.metadata[0].kernels[0].vgpr_count, Some(64));
    assert_eq!(obj.metadata[0].kernels[0].group_segment_fixed_size, Some(4096));
}

#[test]
fn inspect_standalone_amdgpu_hsaco() {
    let amd = build_amdgpu_fixture();
    let report = inspect_bytes(&amd, "rmsnorm.hsaco");
    assert_eq!(report.outer_format, "amdgpu-elf");
    assert_eq!(report.amdgpu_objects.len(), 1);
    assert_eq!(report.amdgpu_objects[0].gpu_target, "gfx942");
    let json = report.to_json(false, &[]);
    assert!(json.contains("\"gpu_target\": \"gfx942\""));
    assert!(json.contains("\"rmsnorm_f16.kd\""));
    assert!(json.contains("\"vgpr_count\": 64"));
}

#[test]
fn inspect_pci_option_rom_and_nvidia_vbios() {
    let rom = build_vbios_fixture();
    let report = inspect_bytes(&rom, "rtx4090.rom");
    assert_eq!(report.outer_format, "nvidia-vbios");
    let pci = report.pci_rom.as_ref().expect("pci rom parsed");
    assert_eq!(pci.images.len(), 2);

    let pcir0 = pci.images[0].pcir.as_ref().expect("pcir0");
    assert_eq!(pcir0.vendor_id, 0x10DE);
    assert_eq!(pcir0.device_id, 0x2684);
    assert_eq!(pcir0.code_type_name, "x86/PC-AT");
    assert!(!pcir0.last_image);

    let bit = pci.images[0].nvidia_bit.as_ref().expect("nvidia bit");
    assert!(bit.checksum_valid);
    assert_eq!(bit.version_str, "1.00");
    assert_eq!(bit.bios_version.as_deref(), Some("95.02.3C.00.01"));
    assert_eq!(bit.dcb_ptr, Some(0x0300));
    assert_eq!(bit.falcon_ucode_table_ptr, Some(0x0001_4800));
    assert_eq!(bit.strings, vec!["NVIDIA GeForce RTX 4090 VGA BIOS"]);
    assert_eq!(bit.tokens.len(), 6);

    let pcir1 = pci.images[1].pcir.as_ref().expect("pcir1");
    assert_eq!(pcir1.code_type_name, "EFI");
    assert!(pcir1.last_image);

    let json = report.to_json(false, &[]);
    assert!(json.contains("\"bios_version\": \"95.02.3C.00.01\""));
    assert!(json.contains("\"FALCON_DATA\""));
}

#[test]
fn malformed_inputs_never_panic() {
    let cases: &[&[u8]] = &[
        b"",
        b"\x50\xed\x55\xba",
        b"\x50\xed\x55\xba\x01\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff",
        b"\x7fELF\x02\x01\x01\x00",
        b"__CLANG_OFFLOAD_BUNDLE__\xff\xff\xff\xff\xff\xff\xff\xff",
        b"\x55\xaa\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xff\x00\x00",
        b"MZ\x90\x00",
    ];
    for (i, data) in cases.iter().enumerate() {
        let rep = inspect_bytes(data, &format!("malformed_{i}"));
        let _ = rep.to_text(&[]);
        let _ = rep.to_json(true, &[]);
    }
}

#[test]
fn env_fixture_smoke_does_not_panic() {
    if let Ok(raw) = std::env::var("FD_CONTAINER_FIXTURE") {
        let path = PathBuf::from(raw);
        if path.exists() {
            let (_, rep) = fd_containers::inspect_file(&path).expect("read fixture");
            let _ = rep.to_json(true, &[]);
        }
    }
}
