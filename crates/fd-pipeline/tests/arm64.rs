//! Self-contained end-to-end AArch64 tests (ELF64 loader -> discovery -> lifting -> pipeline -> C).

use std::time::Duration;

use fd_core::Va;
use fd_image::{Arch, Format, Image};
use fd_pipeline::{FuncOptions, Options, Selector, Session, State, VerifyOptions, Worker};

/// Builds a minimal ELF64 little-endian AArch64 (`EM_AARCH64 = 183`) `ET_EXEC` image containing
/// `code` mapped at `entry_va` (`0x1000`).
fn build_arm64_elf(entry_va: u64, code: &[u32]) -> Vec<u8> {
    let code_off = 0x100u64;
    let code_len = (code.len() * 4) as u64;
    let total = (code_off + code_len) as usize;
    let mut img = vec![0u8; total];

    // ELF64 header (64 bytes)
    img[0..4].copy_from_slice(b"\x7fELF");
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB
    img[6] = 1; // EV_CURRENT
    img[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    img[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
    img[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    img[24..32].copy_from_slice(&entry_va.to_le_bytes()); // e_entry
    img[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    img[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    img[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    img[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    // One PT_LOAD RX program header at offset 64 (56 bytes)
    let ph = &mut img[64..120];
    ph[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    ph[4..8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    ph[8..16].copy_from_slice(&code_off.to_le_bytes()); // p_offset
    ph[16..24].copy_from_slice(&entry_va.to_le_bytes()); // p_vaddr
    ph[24..32].copy_from_slice(&entry_va.to_le_bytes()); // p_paddr
    ph[32..40].copy_from_slice(&code_len.to_le_bytes()); // p_filesz
    ph[40..48].copy_from_slice(&code_len.to_le_bytes()); // p_memsz
    ph[48..56].copy_from_slice(&0x1000u64.to_le_bytes()); // p_align

    for (i, &w) in code.iter().enumerate() {
        let at = code_off as usize + i * 4;
        img[at..at + 4].copy_from_slice(&w.to_le_bytes());
    }
    img
}

#[test]
fn decompiles_and_verifies_synthetic_arm64_elf() {
    // Function at 0x1000:
    //   cmp x0, x1
    //   b.gt 0x1010
    //   add x0, x0, x1
    //   ret
    // 0x1010:
    //   sub x0, x0, x1
    //   ret
    let code = [
        0xeb01_001f, // cmp x0, x1
        0x5400_006c, // b.gt +12 (0x1010)
        0x8b01_0000, // add x0, x0, x1
        0xd65f_03c0, // ret
        0xcb01_0000, // sub x0, x0, x1
        0xd65f_03c0, // ret
    ];
    let bytes = build_arm64_elf(0x1000, &code);
    let image = Image::parse(bytes).expect("valid arm64 ELF");
    assert_eq!(image.format(), Format::Elf);
    assert_eq!(image.arch(), Arch::Aarch64);

    let session = Session::from_image(image, &Options::default(), Duration::ZERO).expect("session opens");
    assert_eq!(session.isa().name, "aarch64");
    assert_eq!(session.abi().name, "aapcs64");

    let id = session.select(Selector::Address(Va(0x1000))).expect("entry discovered");

    let mut asm = String::new();
    session.disassemble(id, &mut asm).expect("disasm ok");
    assert!(asm.contains("cmp     x0, x1"), "disasm:\n{asm}");
    assert!(asm.contains("b.gt    0x1010"), "disasm:\n{asm}");

    let mut worker = Worker::new();
    let opts = FuncOptions { verify: Some(VerifyOptions::default()), ..FuncOptions::default() };
    let out = session.decompile_one(id, &mut worker, &opts);
    assert_eq!(out.state, State::Ok, "diagnostics: {:?}", out.diagnostics);
    assert!(out.text.contains("a1 + a2") || out.text.contains("a2 + a1"), "C:\n{}", out.text);
    assert!(out.text.contains("a1 - a2"), "C:\n{}", out.text);
}
