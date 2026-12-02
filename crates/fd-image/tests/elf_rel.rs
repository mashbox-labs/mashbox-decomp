//! Integration tests for ELF64 `ET_REL` relocatable objects (Linux `.ko` modules and `.o` files),
//! transparent `.ko.zst` / `.ko.xz` decompression, and Windows `.sys` (`IMAGE_SUBSYSTEM_NATIVE`)
//! kernel drivers.

mod support;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use fd_image::{Abi, Arch, Bytes, EntryKind, Format, Image, Perm, SectionKind, SymbolKind, SymbolSource};
use support::synth::{self, PE_BASE, Pe, PeSection, SCN_CODE, SCN_RDATA};

fn cc_compile_obj(name: &str, source: &str, flags: &[&str]) -> Option<PathBuf> {
    let dir = std::env::temp_dir().join("fd-image-driver-tests");
    let _ = fs::create_dir_all(&dir);
    let src = dir.join(format!("{name}.c"));
    let obj = dir.join(format!("{name}.o"));
    fs::write(&src, source).expect("write test C source");
    let ok = Command::new("cc")
        .arg("-c")
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .args(flags)
        .status()
        .is_ok_and(|s| s.success());
    if !ok {
        eprintln!("skipped: host cc failed to compile {name}.c");
        return None;
    }
    Some(obj)
}

const SAMPLE_KO_C: &str = r#"
#include <stdint.h>

extern int _printk(const char *fmt, ...);
extern void *kmalloc(unsigned long size, unsigned int flags);
extern void kfree(const void *ptr);
extern int pci_register_driver(void *drv);
extern unsigned long jiffies;

static const char banner[] = "sample_drv: ready\n";
const char *global_banner_ptr = banner;
int common_counter;

struct ops {
    int (*probe)(int id);
    const char *name;
};

int driver_dispatch(int cmd, int arg) {
    switch (cmd) {
        case 0: return arg + 1;
        case 1: return arg * 3;
        case 2: return arg ^ 0x55;
        case 3: return arg - 7;
        case 4: return arg << 2;
        case 5: return (int)jiffies + arg;
        default:
            _printk(banner);
            return -1;
    }
}

static int probe_impl(int id) {
    void *buf = kmalloc(64, 0xcc0);
    if (!buf) {
        return -12;
    }
    int r = driver_dispatch(id, 10);
    kfree(buf);
    return r;
}

struct ops driver_ops = {
    .probe = probe_impl,
    .name = "sample_drv",
};

__attribute__((section(".init.text")))
int init_module(void) {
    _printk(global_banner_ptr);
    return pci_register_driver(&driver_ops);
}

__attribute__((section(".exit.text")))
void cleanup_module(void) {
    _printk("sample_drv: exit\n");
}

__attribute__((section(".modinfo"), used))
static const char modinfo_license[] = "license=MIT";

__attribute__((section(".modinfo"), used))
static const char modinfo_version[] = "version=0.1.0";

__attribute__((section(".modinfo"), used))
static const char modinfo_desc[] = "description=Synthetic test kernel module";
"#;

#[test]
fn et_rel_loads_sections_relocations_imports_and_modinfo() {
    let Some(obj) = cc_compile_obj(
        "sample_ko_rel",
        SAMPLE_KO_C,
        &["-O2", "-fPIC", "-fcommon", "-fno-asynchronous-unwind-tables"],
    ) else {
        return;
    };
    let image = Image::open(&obj).expect("load ET_REL object");
    assert_eq!(image.format(), Format::Elf);
    assert_eq!(image.arch(), Arch::X86_64);
    assert_eq!(image.abi(), Abi::SysV);
    assert!(image.is_relocatable_object());
    assert!(image.is_kernel_driver());
    assert!(image.warnings().is_empty(), "unexpected warnings: {:?}", image.warnings());

    // Synthetic sections and allocated sections exist with non-zero, page-aligned VAs.
    assert!(
        image.section_by_name(".text").is_some_and(|s| s.kind == SectionKind::Code && s.va >= 0x1000_0000)
    );
    assert!(image.section_by_name(".init.text").is_some_and(|s| s.kind == SectionKind::Code));
    assert!(image.section_by_name(".exit.text").is_some_and(|s| s.kind == SectionKind::Code));
    assert!(
        image.section_by_name(".plt").is_some_and(|s| s.kind == SectionKind::Code && s.perm.executable())
    );
    assert!(image.section_by_name(".got").is_some_and(|s| s.perm.relro()));
    assert!(image.section_by_name(".common").is_some_and(|s| s.kind == SectionKind::Bss));

    // Entry points: init_module (Main) and cleanup_module (Fini).
    let init = image.symbols().find(|s| s.name == "init_module").expect("init_module symbol");
    let cleanup = image.symbols().find(|s| s.name == "cleanup_module").expect("cleanup_module symbol");
    assert_eq!(image.entry(), Some(init.va));
    assert!(image.entry_points().iter().any(|e| e.kind == EntryKind::Main && e.va == init.va));
    assert!(image.entry_points().iter().any(|e| e.kind == EntryKind::Fini && e.va == cleanup.va));

    // External functions have synthetic PLT stubs and ImportRows.
    for ext in ["_printk", "kmalloc", "kfree", "pci_register_driver"] {
        let imp = image.imports().find(|i| i.name == ext).unwrap_or_else(|| panic!("missing import {ext}"));
        assert!(imp.stub.is_some(), "expected PLT stub for {ext}");
        let stub = imp.stub.unwrap();
        assert!(image.is_executable(stub));
        assert_eq!(image.import_by_stub(stub).map(|i| i.name), Some(ext));
    }

    // Relocated global pointer in .data points at the relocated rodata string.
    let ptr_sym = image.symbols().find(|s| s.name == "global_banner_ptr").expect("global_banner_ptr");
    let target_va = image.read_pointer(ptr_sym.va).expect("relocated pointer slot");
    let Bytes::Mapped(bytes) = image.bytes_at(target_va, 18) else {
        panic!("expected mapped string bytes at {target_va:#x}");
    };
    assert_eq!(bytes, b"sample_drv: ready\n");

    // Relocated function pointer inside driver_ops points at probe_impl.
    let ops = image.symbols().find(|s| s.name == "driver_ops").expect("driver_ops");
    let probe = image.symbols().find(|s| s.name == "probe_impl").expect("probe_impl");
    assert_eq!(image.read_pointer(ops.va), Some(probe.va));

    // .modinfo key=value pairs.
    assert_eq!(image.modinfo_value("license"), Some("MIT"));
    assert_eq!(image.modinfo_value("version"), Some("0.1.0"));
    assert_eq!(image.modinfo_value("description"), Some("Synthetic test kernel module"));
}

#[test]
fn et_rel_supports_transparent_zstd_and_xz_decompression() {
    let Some(obj) = cc_compile_obj("sample_ko_comp", SAMPLE_KO_C, &["-O2"]) else {
        return;
    };
    let dir = obj.parent().expect("temp dir");
    let plain = Image::open(&obj).expect("load plain .o");

    for (tool, ext) in [("zstd", "ko.zst"), ("xz", "ko.xz")] {
        let compressed = dir.join(format!("sample_ko_comp.{ext}"));
        let output = Command::new(tool).args(["-q", "-c"]).arg(&obj).output();
        let Ok(out) = output else { continue };
        if !out.status.success() {
            continue;
        }
        fs::write(&compressed, &out.stdout).expect("write compressed fixture");
        let loaded = Image::open(&compressed).unwrap_or_else(|e| panic!("load {ext}: {e}"));
        assert!(loaded.is_relocatable_object());
        assert_eq!(loaded.entry(), plain.entry());
        assert_eq!(loaded.modinfo_value("license"), Some("MIT"));
        assert_eq!(loaded.imports().len(), plain.imports().len());
    }
}

#[test]
fn windows_native_sys_driver_registers_driver_entry_and_page_init_sections() {
    // Build a synthetic PE32+ IMAGE_SUBSYSTEM_NATIVE (.sys) driver with .text, PAGE, INIT
    // (discardable + executable) and an ntoskrnl.exe import.
    const SCN_DISCARDABLE: u32 = 0x0200_0000;
    const ENTRY_RVA: u32 = 0x3000;
    const IDATA_RVA: u32 = 0x4000;

    // .idata layout at RVA 0x4000:
    //   0x00..0x28: import descriptor (20 bytes) + zero terminator (20 bytes)
    //   0x30..0x40: ILT (1 entry + null)
    //   0x40..0x50: IAT (1 entry + null)
    //   0x50..0x60: "ntoskrnl.exe\0"
    //   0x60..0x78: hint(0) + "IoCreateDevice\0"
    let mut idata = synth::Bytes::new();
    idata.u32(IDATA_RVA + 0x30).u32(0).u32(0).u32(IDATA_RVA + 0x50).u32(IDATA_RVA + 0x40);
    idata.pad_to(0x30);
    idata.u64((IDATA_RVA + 0x60) as u64).u64(0); // ILT
    idata.u64((IDATA_RVA + 0x60) as u64).u64(0); // IAT
    idata.bytes(b"ntoskrnl.exe\0").pad_to(0x60);
    idata.u16(0).bytes(b"IoCreateDevice\0");

    // INIT code at 0x3000: `jmp qword ptr [rip + (0x4040 - 0x3006)]` -> tail-calls IoCreateDevice.
    let disp = (IDATA_RVA + 0x40).wrapping_sub(ENTRY_RVA + 6) as i32;
    let mut init_code = vec![0xff, 0x25];
    init_code.extend_from_slice(&disp.to_le_bytes());

    let mut pe = Pe::new(vec![
        PeSection::new(".text", 0x1000, SCN_CODE, vec![0xc3]),
        PeSection::new("PAGE", 0x2000, SCN_CODE, vec![0x31, 0xc0, 0xc3]),
        PeSection::new("INIT", ENTRY_RVA, SCN_CODE | SCN_DISCARDABLE, init_code),
        PeSection::new(".idata", IDATA_RVA, SCN_RDATA, idata.0),
    ]);
    pe.subsystem = 1; // IMAGE_SUBSYSTEM_NATIVE
    pe.entry_rva = ENTRY_RVA;
    pe.dirs[1] = (IDATA_RVA, 40); // DIR_IMPORT

    let image = Image::parse(pe.build()).expect("load synthetic .sys");
    assert_eq!(image.format(), Format::Pe);
    assert_eq!(image.pe_subsystem(), Some(1));
    assert!(image.is_kernel_driver());
    assert!(image.warnings().is_empty(), "unexpected warnings: {:?}", image.warnings());

    let entry_va = PE_BASE + ENTRY_RVA as u64;
    assert_eq!(image.entry(), Some(entry_va));
    let sym = image.symbol_at(entry_va).expect("DriverEntry synthetic symbol");
    assert_eq!(sym.name, "DriverEntry");
    assert_eq!(sym.kind, SymbolKind::Function);
    assert_eq!(sym.source, SymbolSource::Synthetic);

    for name in [".text", "PAGE", "INIT"] {
        let sec = image.section_by_name(name).unwrap_or_else(|| panic!("missing section {name}"));
        assert_eq!(sec.kind, SectionKind::Code);
        assert_eq!(sec.perm, Perm::R.union(Perm::X));
    }
    let imp = image.imports().find(|i| i.name == "IoCreateDevice").expect("IoCreateDevice import");
    assert_eq!(imp.library, "ntoskrnl.exe");
    assert_eq!(imp.slot, PE_BASE + IDATA_RVA as u64 + 0x40);
}

#[test]
fn et_rel_survives_truncation_and_byte_flips_without_panicking() {
    let Some(obj) = cc_compile_obj("sample_ko_fuzz", SAMPLE_KO_C, &["-O2"]) else {
        return;
    };
    let raw = fs::read(&obj).expect("read .o");
    // Truncations across headers, sections, symtab, and rela tables.
    for cut in [0, 4, 16, 40, 64, 128, raw.len() / 4, raw.len() / 2, raw.len() - 1] {
        if let Ok(img) = Image::parse(raw[..cut.min(raw.len())].to_vec()) {
            let _ = img.sections().count();
            let _ = img.symbols().count();
            let _ = img.imports().count();
            let _ = img.modinfo().count();
        }
    }
    // Deterministic byte-flips across the ELF header and section headers.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let mut mutated = raw.clone();
        let pos = (seed as usize) % mutated.len();
        mutated[pos] ^= 0xff;
        if let Ok(img) = Image::parse(mutated) {
            let _ = img.executable_ranges().count();
            let _ = img.pointer_slots().len();
            let _ = img.modinfo().count();
        }
    }
}
