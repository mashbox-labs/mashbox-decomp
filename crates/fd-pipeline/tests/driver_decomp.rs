//! End-to-end decompilation tests for Linux `ET_REL` kernel modules (`.o` / `.ko`) and Windows
//! native `.sys` drivers.

use std::fs;
use std::process::Command;

use fd_pipeline::{FuncOptions, MemorySink, Options, RunOptions, Selector, State, VerifyOptions};

const DRIVER_C: &str = r#"
#include <stdint.h>

extern int _printk(const char *fmt, ...);
extern void *kmalloc(unsigned long size, unsigned int flags);
extern void kfree(const void *ptr);
extern int __pci_register_driver(void *drv, void *owner, const char *name);

static const char drv_name[] = "test_pci_drv";
static const char msg_probe[] = "test_pci_drv: probe %d\n";
static const char msg_err[] = "test_pci_drv: alloc failed\n";

struct pci_driver {
    const char *name;
    int (*probe)(int dev_id);
};

int handle_ioctl(int cmd, int val) {
    switch (cmd) {
        case 0: return val + 11;
        case 1: return val * 5;
        case 2: return val ^ 0x33;
        case 3: return val - 9;
        case 4: return val << 3;
        case 5: return val >> 1;
        default:
            _printk(msg_err);
            return -22;
    }
}

int test_probe(int dev_id) {
    void *p = kmalloc(128, 0xcc0);
    if (!p) {
        _printk(msg_err);
        return -12;
    }
    _printk(msg_probe, dev_id);
    int res = handle_ioctl(dev_id, 7);
    kfree(p);
    return res;
}

static struct pci_driver my_pci_driver = {
    .name = drv_name,
    .probe = test_probe,
};

static int this_module_placeholder;

__attribute__((section(".init.text")))
int init_module(void) {
    return __pci_register_driver(&my_pci_driver, &this_module_placeholder, drv_name);
}

__attribute__((section(".exit.text")))
void cleanup_module(void) {
    _printk("test_pci_drv: cleanup\n");
}

__attribute__((section(".modinfo"), used))
static const char mod_license[] = "license=MIT";
"#;

#[test]
fn et_rel_kernel_module_decompiles_with_resolved_symbols_and_strings() {
    if !fd_testkit::cc::cc_available() {
        eprintln!("skipped: no host cc");
        return;
    }
    let dir = std::env::temp_dir().join("fd-pipeline-driver-tests");
    let _ = fs::create_dir_all(&dir);
    let src = dir.join("test_mod.c");
    let obj = dir.join("test_mod.ko");
    fs::write(&src, DRIVER_C).expect("write test module C");
    let status = Command::new("cc")
        .args(["-c", "-O2", "-fno-asynchronous-unwind-tables"])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .status()
        .expect("run cc");
    assert!(status.success(), "cc -c failed");

    let session = fd_pipeline::open(&obj, &Options { jobs: 2, ..Options::default() }).expect("open .ko");
    assert!(session.image().is_relocatable_object());
    assert!(session.image().is_kernel_driver());
    assert_eq!(session.image().modinfo_value("license"), Some("MIT"));

    // Verify functions in .text, .init.text, and .exit.text were all discovered.
    for name in ["init_module", "cleanup_module", "test_probe", "handle_ioctl"] {
        session.select(Selector::Name(name)).unwrap_or_else(|e| panic!("missing {name}: {e:?}"));
    }

    let mut sink = MemorySink::default();
    let stats = session
        .run(
            &RunOptions {
                func: FuncOptions {
                    verify: Some(VerifyOptions { equiv_runs: 2, ..VerifyOptions::default() }),
                    ..FuncOptions::default()
                },
                ..RunOptions::default()
            },
            &mut sink,
        )
        .expect("decompile .ko");

    assert_eq!(stats.states[State::VerifyFailed as usize], 0);
    assert_eq!(stats.states[State::InternalError as usize], 0);
    assert!(stats.states[State::Ok as usize] >= 4);

    let text = sink.concatenated();
    assert!(text.contains("__pci_register_driver"), "missing __pci_register_driver in:\n{text}");
    assert!(text.contains("kmalloc"), "missing kmalloc in:\n{text}");
    assert!(text.contains("kfree"), "missing kfree in:\n{text}");
    assert!(text.contains("_printk"), "missing _printk in:\n{text}");
    assert!(text.contains("test_pci_drv"), "missing string literal in:\n{text}");
    assert!(text.contains("switch"), "expected recovered switch in handle_ioctl:\n{text}");
}

#[test]
fn windows_sys_driver_decompiles_driver_entry_and_kernel_imports() {
    // Minimal PE32+ IMAGE_SUBSYSTEM_NATIVE (.sys) image with INIT (DriverEntry) calling an
    // ntoskrnl.exe IAT import (`IoCreateDevice`).
    const BASE: u64 = 0x1_c000_0000;
    const INIT_RVA: u32 = 0x1000;
    const IDATA_RVA: u32 = 0x2000;
    const SCN_CODE_DISCARDABLE: u32 = 0x6200_0020; // CODE | R | X | DISCARDABLE
    const SCN_RDATA: u32 = 0x4000_0040;

    let mut idata = vec![0u8; 0x100];
    // Import descriptor at 0x00 (20 bytes), zero terminator at 0x14.
    idata[0..4].copy_from_slice(&(IDATA_RVA + 0x30).to_le_bytes()); // ILT
    idata[12..16].copy_from_slice(&(IDATA_RVA + 0x50).to_le_bytes()); // Name
    idata[16..20].copy_from_slice(&(IDATA_RVA + 0x40).to_le_bytes()); // IAT
    idata[0x30..0x38].copy_from_slice(&((IDATA_RVA + 0x60) as u64).to_le_bytes());
    idata[0x40..0x48].copy_from_slice(&((IDATA_RVA + 0x60) as u64).to_le_bytes());
    idata[0x50..0x5d].copy_from_slice(b"ntoskrnl.exe\0");
    idata[0x62..0x71].copy_from_slice(b"IoCreateDevice\0");

    // INIT code at RVA 0x1000:
    //   sub rsp, 0x28          (48 83 ec 28)
    //   call [rip + disp32]    (ff 15 disp32)  -> IAT slot at RVA 0x2040
    //   add rsp, 0x28          (48 83 c4 28)
    //   ret                    (c3)
    let disp = (IDATA_RVA + 0x40).wrapping_sub(INIT_RVA + 10) as i32;
    let mut init_code = vec![0x48, 0x83, 0xec, 0x28, 0xff, 0x15];
    init_code.extend_from_slice(&disp.to_le_bytes());
    init_code.extend_from_slice(&[0x48, 0x83, 0xc4, 0x28, 0xc3]);

    let mut pe = vec![0u8; 0x800];
    pe[0..2].copy_from_slice(b"MZ");
    pe[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    pe[0x40..0x44].copy_from_slice(b"PE\0\0");
    // COFF header at 0x44
    pe[0x44..0x46].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
    pe[0x46..0x48].copy_from_slice(&2u16.to_le_bytes()); // 2 sections
    pe[0x54..0x56].copy_from_slice(&240u16.to_le_bytes()); // SizeOfOptionalHeader
    pe[0x56..0x58].copy_from_slice(&0x22u16.to_le_bytes()); // Characteristics
    // Optional header at 0x58
    let opt = 0x58usize;
    pe[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes()); // PE32+
    pe[opt + 16..opt + 20].copy_from_slice(&INIT_RVA.to_le_bytes()); // EntryPoint
    pe[opt + 20..opt + 24].copy_from_slice(&INIT_RVA.to_le_bytes()); // BaseOfCode
    pe[opt + 24..opt + 32].copy_from_slice(&BASE.to_le_bytes()); // ImageBase
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    pe[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
    pe[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes()); // SizeOfImage
    pe[opt + 60..opt + 64].copy_from_slice(&0x400u32.to_le_bytes()); // SizeOfHeaders
    pe[opt + 68..opt + 70].copy_from_slice(&1u16.to_le_bytes()); // IMAGE_SUBSYSTEM_NATIVE
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
    // DIR_IMPORT (index 1) at opt + 112 + 8
    pe[opt + 120..opt + 124].copy_from_slice(&IDATA_RVA.to_le_bytes());
    pe[opt + 124..opt + 128].copy_from_slice(&40u32.to_le_bytes());
    // Section headers at opt + 240 = 0x148
    let sh0 = opt + 240;
    pe[sh0..sh0 + 4].copy_from_slice(b"INIT");
    pe[sh0 + 8..sh0 + 12].copy_from_slice(&(init_code.len() as u32).to_le_bytes());
    pe[sh0 + 12..sh0 + 16].copy_from_slice(&INIT_RVA.to_le_bytes());
    pe[sh0 + 16..sh0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sh0 + 20..sh0 + 24].copy_from_slice(&0x400u32.to_le_bytes());
    pe[sh0 + 36..sh0 + 40].copy_from_slice(&SCN_CODE_DISCARDABLE.to_le_bytes());

    let sh1 = sh0 + 40;
    pe[sh1..sh1 + 6].copy_from_slice(b".idata");
    pe[sh1 + 8..sh1 + 12].copy_from_slice(&(idata.len() as u32).to_le_bytes());
    pe[sh1 + 12..sh1 + 16].copy_from_slice(&IDATA_RVA.to_le_bytes());
    pe[sh1 + 16..sh1 + 20].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sh1 + 20..sh1 + 24].copy_from_slice(&0x600u32.to_le_bytes());
    pe[sh1 + 36..sh1 + 40].copy_from_slice(&SCN_RDATA.to_le_bytes());

    pe[0x400..0x400 + init_code.len()].copy_from_slice(&init_code);
    pe[0x600..0x600 + idata.len()].copy_from_slice(&idata);

    let dir = std::env::temp_dir().join("fd-pipeline-driver-tests");
    let _ = fs::create_dir_all(&dir);
    let sys_path = dir.join("synthetic.sys");
    fs::write(&sys_path, &pe).expect("write synthetic.sys");

    let session =
        fd_pipeline::open(&sys_path, &Options { jobs: 1, ..Options::default() }).expect("open .sys");
    assert!(session.image().is_kernel_driver());
    assert_eq!(session.image().pe_subsystem(), Some(1));
    assert!(session.image().warnings().is_empty());

    let entry_id = session.select(Selector::Name("DriverEntry")).expect("DriverEntry function");
    let mut sink = MemorySink::default();
    let stats = session
        .run(
            &RunOptions {
                func: FuncOptions {
                    verify: Some(VerifyOptions { equiv_runs: 2, ..VerifyOptions::default() }),
                    ..FuncOptions::default()
                },
                ..RunOptions::default()
            },
            &mut sink,
        )
        .expect("decompile .sys");
    assert_eq!(stats.states[State::VerifyFailed as usize], 0);
    assert_eq!(stats.states[State::InternalError as usize], 0);
    assert!(entry_id.as_u32() < stats.functions as u32);
    let text = sink.concatenated();
    assert!(text.contains("DriverEntry"), "missing DriverEntry in:\n{text}");
    assert!(text.contains("IoCreateDevice"), "missing IoCreateDevice in:\n{text}");
}
