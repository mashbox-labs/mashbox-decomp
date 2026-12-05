//! End-to-end PE32 (32-bit x86) loader, discovery, disassembly, and decompilation tests.

use fd_image::{Abi, Arch, Format, Image};
use fd_pipeline::{FuncOptions, Options, Session, Worker};

/// Builds a minimal valid PE32 (x86, IMAGE_FILE_MACHINE_I386, magic 0x10b) executable
/// with one `.text` section at RVA 0x1000 containing the given machine code bytes,
/// image base 0x00400000, and entry point at 0x00401000.
fn build_pe32(code: &[u8], subsystem: u16) -> Vec<u8> {
    let mut buf = vec![0u8; 0x400];
    // DOS header: MZ + e_lfanew = 0x80
    buf[0..2].copy_from_slice(b"MZ");
    buf[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());

    // PE signature at 0x80
    let pe = 0x80;
    buf[pe..pe + 4].copy_from_slice(b"PE\0\0");

    // COFF header at 0x84 (20 bytes)
    let coff = pe + 4;
    buf[coff..coff + 2].copy_from_slice(&0x014cu16.to_le_bytes()); // IMAGE_FILE_MACHINE_I386
    buf[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections = 1
    buf[coff + 16..coff + 18].copy_from_slice(&224u16.to_le_bytes()); // SizeOfOptionalHeader (96 + 16*8)
    buf[coff + 18..coff + 20].copy_from_slice(&0x0102u16.to_le_bytes()); // EXECUTABLE_IMAGE | 32BIT_MACHINE

    // PE32 Optional Header at 0x98 (96 fixed + 128 data directories = 224 bytes)
    let opt = coff + 20;
    buf[opt..opt + 2].copy_from_slice(&0x010bu16.to_le_bytes()); // PE32_MAGIC
    buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
    buf[opt + 28..opt + 32].copy_from_slice(&0x0040_0000u32.to_le_bytes()); // ImageBase
    buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    buf[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
    buf[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // SizeOfImage
    buf[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfHeaders
    buf[opt + 68..opt + 70].copy_from_slice(&subsystem.to_le_bytes()); // Subsystem
    buf[opt + 92..opt + 96].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    // Section header `.text` at opt + 224 = 0x178 (40 bytes)
    let sh = opt + 224;
    buf[sh..sh + 5].copy_from_slice(b".text");
    let vsize = (code.len() as u32).max(0x100);
    buf[sh + 8..sh + 12].copy_from_slice(&vsize.to_le_bytes()); // VirtualSize
    buf[sh + 12..sh + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
    buf[sh + 16..sh + 20].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfRawData
    buf[sh + 20..sh + 24].copy_from_slice(&0x200u32.to_le_bytes()); // PointerToRawData
    buf[sh + 36..sh + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CNT_CODE | MEM_EXECUTE | MEM_READ

    // Raw `.text` bytes at file offset 0x200
    buf[0x200..0x200 + code.len()].copy_from_slice(code);
    buf
}

#[test]
fn pe32_loads_discovers_and_decompiles_stdcall_function() {
    // 32-bit x86 stdcall function:
    //   push ebp               ; 55
    //   mov ebp, esp           ; 89 e5
    //   mov eax, [ebp + 8]     ; 8b 45 08
    //   add eax, [ebp + 0xc]   ; 03 45 0c
    //   xor eax, 0x1337        ; 35 37 13 00 00
    //   pop ebp                ; 5d
    //   ret 8                  ; c2 08 00
    let code: &[u8] = &[
        0x55, // push ebp
        0x89, 0xe5, // mov ebp, esp
        0x8b, 0x45, 0x08, // mov eax, [ebp+8]
        0x03, 0x45, 0x0c, // add eax, [ebp+0xc]
        0x35, 0x37, 0x13, 0x00, 0x00, // xor eax, 0x1337
        0x5d, // pop ebp
        0xc2, 0x08, 0x00, // ret 8
    ];
    let bytes = build_pe32(code, 3); // IMAGE_SUBSYSTEM_WINDOWS_CUI
    let image = Image::parse(bytes).expect("PE32 image should parse");
    assert_eq!(image.format(), Format::Pe);
    assert_eq!(image.arch(), Arch::X86);
    assert_eq!(image.abi(), Abi::Win32);
    assert_eq!(image.image_base(), 0x0040_0000);

    let session = Session::from_image(image, &Options::default(), Default::default())
        .expect("PE32 session should open");
    assert_eq!(session.abi().name, "win32");
    assert!(session.program().functions().len() >= 1);

    let entry = session.program().functions().next().expect("entry function");
    let mut disasm = String::new();
    session.disassemble(entry.id(), &mut disasm).expect("disassemble should succeed");
    assert!(disasm.contains("push") && disasm.contains("ebp"), "expected 32-bit disassembly, got:\n{disasm}");
    assert!(disasm.contains("ret") && disasm.contains("8"), "expected stdcall ret 8, got:\n{disasm}");

    let mut worker = Worker::default();
    let decomp = session.decompile_one(entry.id(), &mut worker, &FuncOptions::default());
    assert!(
        decomp.text.contains("0x1337") || decomp.text.contains("4919"),
        "expected xor constant 0x1337 in decompiled C, got:\n{}",
        decomp.text
    );
}

#[test]
fn pe32_native_driver_synthesizes_driver_entry_and_lifts_leave() {
    // 32-bit x86 native driver entry using `leave; ret 8`:
    //   push ebp               ; 55
    //   mov ebp, esp           ; 89 e5
    //   mov eax, 0xc0000001    ; b8 01 00 00 c0  (STATUS_UNSUCCESSFUL)
    //   leave                  ; c9
    //   ret 8                  ; c2 08 00
    let code: &[u8] = &[
        0x55, // push ebp
        0x89, 0xe5, // mov ebp, esp
        0xb8, 0x01, 0x00, 0x00, 0xc0, // mov eax, 0xc0000001
        0xc9, // leave
        0xc2, 0x08, 0x00, // ret 8
    ];
    let bytes = build_pe32(code, 1); // IMAGE_SUBSYSTEM_NATIVE
    let image = Image::parse(bytes).expect("PE32 native driver should parse");
    assert!(image.is_kernel_driver());
    assert!(image.symbols().any(|s| s.name == "DriverEntry"));

    let session = Session::from_image(image, &Options::default(), Default::default())
        .expect("PE32 driver session should open");
    let entry = session.program().functions().next().expect("DriverEntry");
    let mut worker = Worker::default();
    let decomp = session.decompile_one(entry.id(), &mut worker, &FuncOptions::default());
    assert!(
        decomp.text.contains("0xc0000001")
            || decomp.text.contains("-0x3fffffff")
            || decomp.text.contains("-1073741823"),
        "expected STATUS_UNSUCCESSFUL in DriverEntry decompilation, got:\n{}",
        decomp.text
    );
}
