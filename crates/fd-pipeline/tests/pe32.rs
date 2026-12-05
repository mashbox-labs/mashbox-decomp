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

#[test]
fn pe32_branches_direct_and_indirect_calls_lift_cleanly_without_unknowns() {
    // Realistic 32-bit x86 function (decoder / publisher-check style) at 0x00401000:
    //   0x401000: push ebp               ; 55
    //   0x401001: mov  ebp, esp          ; 89 e5
    //   0x401003: push ebx               ; 53
    //   0x401004: push esi               ; 56
    //   0x401005: sub  esp, 8            ; 83 ec 08
    //   0x401008: mov  esi, [ebp+8]      ; 8b 75 08      (a1: buffer/value)
    //   0x40100b: mov  ebx, [ebp+0xc]    ; 8b 5d 0c      (a2: len/key)
    //   0x40100e: test esi, esi          ; 85 f6
    //   0x401010: je   0x401032          ; 74 20         -> return 0
    //   0x401012: cmp  ebx, 0x10         ; 83 fb 10
    //   0x401015: jb   0x401032          ; 72 1b         -> return 0
    //   0x401017: push ebx               ; 53
    //   0x401018: push esi               ; 56
    //   0x401019: call 0x401040          ; e8 22 00 00 00 (direct 32-bit call to helper)
    //   0x40101e: mov  [ebp-0xc], eax    ; 89 45 f4
    //   0x401021: cmp  eax, 0xdeadbeef   ; 3d ef be ad de
    //   0x401026: jne  0x401032          ; 75 0a         -> return 0
    //   0x401028: push eax               ; 50
    //   0x401029: call dword ptr [0x401100] ; ff 15 00 11 40 00 (indirect 32-bit call mem)
    //   0x40102f: jmp  0x401034          ; eb 03         -> epilogue
    //   0x401031: nop                    ; 90
    //   0x401032: xor  eax, eax          ; 31 c0
    //   0x401034: lea  esp, [ebp-8]      ; 8d 65 f8
    //   0x401037: pop  esi               ; 5e
    //   0x401038: pop  ebx               ; 5b
    //   0x401039: pop  ebp               ; 5d
    //   0x40103a: ret  8                 ; c2 08 00
    //   0x40103d: nop; nop; nop          ; 90 90 90
    //
    // Helper at 0x401040 (stdcall):
    //   0x401040: push ebp               ; 55
    //   0x401041: mov  ebp, esp          ; 89 e5
    //   0x401043: mov  eax, [ebp+8]      ; 8b 45 08
    //   0x401046: xor  eax, [ebp+0xc]    ; 33 45 0c
    //   0x401049: pop  ebp               ; 5d
    //   0x40104a: ret  8                 ; c2 08 00
    let mut code = vec![
        0x55, // 0x00 push ebp
        0x89, 0xe5, // 0x01 mov ebp, esp
        0x53, // 0x03 push ebx
        0x56, // 0x04 push esi
        0x83, 0xec, 0x08, // 0x05 sub esp, 8
        0x8b, 0x75, 0x08, // 0x08 mov esi, [ebp+8]
        0x8b, 0x5d, 0x0c, // 0x0b mov ebx, [ebp+0xc]
        0x85, 0xf6, // 0x0e test esi, esi
        0x74, 0x20, // 0x10 je 0x401032
        0x83, 0xfb, 0x10, // 0x12 cmp ebx, 0x10
        0x72, 0x1b, // 0x15 jb 0x401032
        0x53, // 0x17 push ebx
        0x56, // 0x18 push esi
        0xe8, 0x22, 0x00, 0x00, 0x00, // 0x19 call 0x401040
        0x89, 0x45, 0xf4, // 0x1e mov [ebp-0xc], eax
        0x3d, 0xef, 0xbe, 0xad, 0xde, // 0x21 cmp eax, 0xdeadbeef
        0x75, 0x0a, // 0x26 jne 0x401032
        0x50, // 0x28 push eax
        0xff, 0x15, 0x00, 0x11, 0x40, 0x00, // 0x29 call dword ptr [0x401100]
        0xeb, 0x03, // 0x2f jmp 0x401034
        0x90, // 0x31 nop
        0x31, 0xc0, // 0x32 xor eax, eax
        0x8d, 0x65, 0xf8, // 0x34 lea esp, [ebp-8]
        0x5e, // 0x37 pop esi
        0x5b, // 0x38 pop ebx
        0x5d, // 0x39 pop ebp
        0xc2, 0x08, 0x00, // 0x3a ret 8
        0x90, 0x90, 0x90, // 0x3d pad
        // Helper at 0x401040:
        0x55, // 0x40 push ebp
        0x89, 0xe5, // 0x41 mov ebp, esp
        0x8b, 0x45, 0x08, // 0x43 mov eax, [ebp+8]
        0x33, 0x45, 0x0c, // 0x46 xor eax, [ebp+0xc]
        0x5d, // 0x49 pop ebp
        0xc2, 0x08, 0x00, // 0x4a ret 8
    ];
    code.resize(0x110, 0);
    let bytes = build_pe32(&code, 3);
    let image = Image::parse(bytes).expect("PE32 image should parse");
    let session = Session::from_image(image, &Options::default(), Default::default())
        .expect("PE32 session should open");

    let main_id = session.program().function_at(fd_core::Va(0x0040_1000)).expect("main function");
    let helper_id = session.program().function_at(fd_core::Va(0x0040_1040)).expect("helper function");

    let mut worker = Worker::default();
    let main_out = session.decompile_one(main_id, &mut worker, &FuncOptions::default());
    let main_c = main_out.text.to_string();
    assert!(
        !main_c.contains("__unknown"),
        "expected ZERO __unknown in 32-bit C with je/jb/jne/call/call[mem], got:\n{main_c}"
    );
    assert!(
        !main_c.contains("graph-mismatch"),
        "expected ZERO graph-mismatch diagnostics, got:\n{main_c}"
    );
    assert!(
        !main_c.contains("unproven-stack"),
        "expected ZERO unproven-stack diagnostics, got:\n{main_c}"
    );
    assert!(
        main_c.contains("sub_401040"),
        "expected lifted direct call to sub_401040, got:\n{main_c}"
    );
    assert!(
        main_c.contains("0xdeadbeef") || main_c.contains("-0x21524111"),
        "expected cmp constant 0xdeadbeef in C, got:\n{main_c}"
    );

    let helper_out = session.decompile_one(helper_id, &mut worker, &FuncOptions::default());
    let helper_c = helper_out.text.to_string();
    assert!(
        helper_c.contains("uint32_t a1, uint32_t a2") && helper_c.contains("a1 ^ a2"),
        "expected clean 32-bit helper signature and body, got:\n{helper_c}"
    );

    // Verify interior-address disassembly starts directly at 0x401019 (skipping earlier blocks/insns).
    let mut win = String::new();
    let next = session
        .disassemble_window(main_id, Some(0x0040_1019), 256, &mut win)
        .expect("disassemble_window should succeed");
    assert!(win.contains("(from 0x401019)"), "expected (from 0x401019) header, got:\n{win}");
    assert!(win.contains("0x401019"), "expected instruction at 0x401019, got:\n{win}");
    assert!(!win.contains("0x401000  55"), "should not emit prologue before 0x401019, got:\n{win}");
    assert!(next.is_some(), "expected truncation at 256-byte window, got:\n{win}");
}

#[test]
fn pe32_back_to_back_stdcall_and_loop_have_no_unset_uint64_or_unproven_stack() {
    // 32-bit FPO/framed function calling a local stdcall helper TWICE (including in a loop)
    // AND calling a 2-arg Win32 import (`KERNEL32.dll!WaitForSingleObject(HANDLE, DWORD)`).
    // If stdcall stack cleanup or 4-byte Win32 import placement broke, this would emit
    // `__unset(stack_c)`, `uint64_t`, or `unproven-stack`!
    //
    // Layout:
    //   .text  RVA 0x1000 (file 0x200) -> VA 0x00401000
    //   .rdata RVA 0x2000 (file 0x400) -> VA 0x00402000 (Import dir + IAT for KERNEL32.dll!WaitForSingleObject)
    //     IAT slot for WaitForSingleObject @ VA 0x00402040 (RVA 0x2040)
    //
    // Main @ 0x401000 (frameless FPO stdcall `ret 8` — relies 100% on stdcall stack_pop!):
    //   0x401000: push ebx                      ; 53
    //   0x401001: push esi                      ; 56
    //   0x401002: mov  esi, [esp+0xc]           ; 8b 74 24 0c   (a1 = handle)
    //   0x401006: mov  ebx, [esp+0x10]          ; 8b 5c 24 10   (a2 = count)
    //   loop @ 0x40100a:
    //   0x40100a: push ebx                      ; 53
    //   0x40100b: push esi                      ; 56
    //   0x40100c: call 0x401030                 ; e8 1f 00 00 00 (local stdcall ret 8 -> pops 8!)
    //   0x401011: dec  ebx                      ; 4b
    //   0x401012: jne  0x40100a                 ; 75 f6
    //   0x401014: push 0x3e8                    ; 68 e8 03 00 00 (dwMilliseconds = 1000)
    //   0x401019: push esi                      ; 56             (hHandle = a1)
    //   0x40101a: call dword ptr [0x00402040]   ; ff 15 40 20 40 00 (WaitForSingleObject -> stdcall pops 8!)
    //   0x401020: pop  esi                      ; 5e
    //   0x401021: pop  ebx                      ; 5b
    //   0x401022: ret  8                        ; c2 08 00
    //
    // Helper @ 0x401030 (stdcall `ret 8`):
    //   0x401030: mov  eax, [esp+4]             ; 8b 44 24 04
    //   0x401034: add  eax, [esp+8]             ; 03 44 24 08
    //   0x401038: ret  8                        ; c2 08 00
    let code: &[u8] = &[
        0x53, // 0x00 push ebx
        0x56, // 0x01 push esi
        0x8b, 0x74, 0x24, 0x0c, // 0x02 mov esi, [esp+0xc]
        0x8b, 0x5c, 0x24, 0x10, // 0x06 mov ebx, [esp+0x10]
        0x53, // 0x0a push ebx
        0x56, // 0x0b push esi
        0xe8, 0x1f, 0x00, 0x00, 0x00, // 0x0c call 0x401030
        0x4b, // 0x11 dec ebx
        0x75, 0xf6, // 0x12 jne 0x40100a
        0x68, 0xe8, 0x03, 0x00, 0x00, // 0x14 push 1000
        0x56, // 0x19 push esi
        0xff, 0x15, 0x40, 0x20, 0x40, 0x00, // 0x1a call dword ptr [0x402040]
        0x5e, // 0x20 pop esi
        0x5b, // 0x21 pop ebx
        0xc2, 0x08, 0x00, // 0x22 ret 8
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // 0x25..0x30 pad
        // Helper @ 0x401030:
        0x8b, 0x44, 0x24, 0x04, // 0x30 mov eax, [esp+4]
        0x03, 0x44, 0x24, 0x08, // 0x34 add eax, [esp+8]
        0xc2, 0x08, 0x00, // 0x38 ret 8
    ];

    let mut buf = vec![0u8; 0x600];
    buf[0..2].copy_from_slice(b"MZ");
    buf[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    let pe = 0x80;
    buf[pe..pe + 4].copy_from_slice(b"PE\0\0");
    let coff = pe + 4;
    buf[coff..coff + 2].copy_from_slice(&0x014cu16.to_le_bytes());
    buf[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes()); // 2 sections
    buf[coff + 16..coff + 18].copy_from_slice(&224u16.to_le_bytes());
    buf[coff + 18..coff + 20].copy_from_slice(&0x0102u16.to_le_bytes());
    let opt = coff + 20;
    buf[opt..opt + 2].copy_from_slice(&0x010bu16.to_le_bytes());
    buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[opt + 28..opt + 32].copy_from_slice(&0x0040_0000u32.to_le_bytes());
    buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
    buf[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes());
    buf[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
    buf[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
    buf[opt + 92..opt + 96].copy_from_slice(&16u32.to_le_bytes());
    // Data directory 1 (Import): RVA 0x2000, size 40
    let dirs = opt + 96;
    buf[dirs + 8..dirs + 12].copy_from_slice(&0x2000u32.to_le_bytes());
    buf[dirs + 12..dirs + 16].copy_from_slice(&40u32.to_le_bytes());

    // Section 0: .text (RVA 0x1000, file 0x200)
    let sh0 = opt + 224;
    buf[sh0..sh0 + 5].copy_from_slice(b".text");
    buf[sh0 + 8..sh0 + 12].copy_from_slice(&0x100u32.to_le_bytes());
    buf[sh0 + 12..sh0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    buf[sh0 + 16..sh0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
    buf[sh0 + 20..sh0 + 24].copy_from_slice(&0x200u32.to_le_bytes());
    buf[sh0 + 36..sh0 + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

    // Section 1: .rdata (RVA 0x2000, file 0x400)
    let sh1 = sh0 + 40;
    buf[sh1..sh1 + 6].copy_from_slice(b".rdata");
    buf[sh1 + 8..sh1 + 12].copy_from_slice(&0x100u32.to_le_bytes());
    buf[sh1 + 12..sh1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
    buf[sh1 + 16..sh1 + 20].copy_from_slice(&0x200u32.to_le_bytes());
    buf[sh1 + 20..sh1 + 24].copy_from_slice(&0x400u32.to_le_bytes());
    buf[sh1 + 36..sh1 + 40].copy_from_slice(&0x4000_0040u32.to_le_bytes());

    buf[0x200..0x200 + code.len()].copy_from_slice(code);

    // Import descriptor at .rdata + 0x00 (RVA 0x2000, file 0x400):
    //   OriginalFirstThunk (ILT) = 0x2030, Name = 0x2050 ("KERNEL32.dll"), FirstThunk (IAT) = 0x2040
    let idata = 0x400;
    buf[idata..idata + 4].copy_from_slice(&0x2030u32.to_le_bytes());
    buf[idata + 12..idata + 16].copy_from_slice(&0x2050u32.to_le_bytes());
    buf[idata + 16..idata + 20].copy_from_slice(&0x2040u32.to_le_bytes());
    // ILT at +0x30 & IAT at +0x40 point to Hint/Name at RVA 0x2060
    buf[idata + 0x30..idata + 0x34].copy_from_slice(&0x2060u32.to_le_bytes());
    buf[idata + 0x40..idata + 0x44].copy_from_slice(&0x2060u32.to_le_bytes());
    buf[idata + 0x50..idata + 0x50 + 13].copy_from_slice(b"KERNEL32.dll\0");
    buf[idata + 0x60..idata + 0x62].copy_from_slice(&0u16.to_le_bytes());
    buf[idata + 0x62..idata + 0x62 + 20].copy_from_slice(b"WaitForSingleObject\0");

    let image = Image::parse(buf).expect("PE32 image with imports should parse");
    assert_eq!(image.imports().len(), 1);
    let session = Session::from_image(image, &Options::default(), Default::default())
        .expect("PE32 session should open");
    let main_id = session.program().function_at(fd_core::Va(0x0040_1000)).expect("main function");
    let mut worker = Worker::default();
    let out = session.decompile_one(main_id, &mut worker, &FuncOptions::default());
    let c = out.text.to_string();
    eprintln!("=== PE32 STDCALL + IMPORT LOOP C ===\n{c}");
    assert!(!c.contains("__unset("), "expected ZERO __unset(...) on Win32 stack args, got:\n{c}");
    assert!(!c.contains("unproven-stack"), "expected ZERO unproven-stack on FPO stdcall loop, got:\n{c}");
    assert!(!c.contains("uint64_t"), "expected ZERO uint64_t on 32-bit Win32 code, got:\n{c}");
    assert!(c.contains("WaitForSingleObject"), "expected named Win32 import call, got:\n{c}");
    assert!(c.contains("1000") || c.contains("0x3e8"), "expected 2nd arg 1000 passed cleanly to WaitForSingleObject, got:\n{c}");
}
