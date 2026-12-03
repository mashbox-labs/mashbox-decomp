use std::path::{Path, PathBuf};
use std::process::Command;

use fd_migrate::{MigrateOptions, migrate_project};
use fd_pipeline::fd_project::{
    ANNOTATIONS_FILE, DEFS_FILE, DefEntry, DefTable, FORMAT, Level, META_FILE, Meta, Project, Prop,
    Record, Subject, TYPES_FILE, quick_hash, sha256,
};
use fd_pipeline::{FuncOptions, Options, Selector, Session, abi_of, fingerprint};

const C_V1: &str = r#"
#include <stdio.h>
#include <stdint.h>

typedef struct DeviceCtx {
    uint32_t status;
    uint32_t pad0;
    uint64_t reg_base;
    uint32_t channel_id;
    uint32_t flags;
} DeviceCtx;

__attribute__((noinline))
uint32_t device_read_status(DeviceCtx *ctx, uint32_t mask) {
    uint32_t boot = 0x10200cU;
    uint32_t v = (ctx->status ^ boot) + (uint32_t)(ctx->reg_base & 0xffffULL);
    v ^= ctx->channel_id * 17U;
    v += ctx->flags;
    return v & mask;
}

__attribute__((noinline))
int channel_configure(volatile uint32_t *regs, uint32_t id, uint32_t flags) {
    if (id > 0x100U) {
        puts("channel_configure: invalid channel id");
        return -1;
    }
    regs[0x400] = 0x104000U | (flags & 0xffU);
    regs[0x401] = id ^ 0x5a5a1234U;
    regs[0x403] = 0x104004U | ((id & 0xfU) << 8);
    return (int)(regs[0x402] & 0xffffU);
}

__attribute__((noinline))
int legacy_removed_helper(int x, int y) {
    puts("legacy_v1_only_removed_marker");
    int acc = 0x7777;
    for (int i = 0; i < x; i++) {
        acc += (i * 13) ^ y;
    }
    return acc;
}

int main(int argc, char **argv) {
    volatile uint32_t regs[0x500] = {0};
    DeviceCtx ctx = { 0x42, 0, 0x8000, (uint32_t)argc, 0x19 };
    uint32_t st = device_read_status(&ctx, 0xffffU);
    int ch = channel_configure(regs, (uint32_t)argc, st);
    int old = legacy_removed_helper(argc + 3, ch);
    printf("%u %d %d %s\n", st, ch, old, argv[0]);
    return 0;
}
"#;

const C_V2: &str = r#"
#include <stdio.h>
#include <stdint.h>

typedef struct DeviceCtx {
    uint32_t status;
    uint32_t pad0;
    uint64_t reg_base;
    uint32_t channel_id;
    uint32_t flags;
} DeviceCtx;

/* Inserted before all v1 functions to force every function VA to shift in v2. */
__attribute__((noinline))
uint64_t v2_inserted_shift_guard(uint64_t a, uint64_t b, uint64_t c) {
    puts("v2_new_guard_banner_shifting_text");
    uint64_t acc = 0x99887766ULL;
    for (uint64_t i = 0; i < (a & 0x3fULL); i++) {
        acc = (acc * 31ULL) ^ (b + i) ^ (c << 2);
    }
    return acc;
}

__attribute__((noinline))
uint32_t device_read_status(DeviceCtx *ctx, uint32_t mask) {
    uint32_t boot = 0x10200cU;
    uint32_t v = (ctx->status ^ boot) + (uint32_t)(ctx->reg_base & 0xffffULL);
    v ^= ctx->channel_id * 17U;
    v += ctx->flags;
    return v & mask;
}

__attribute__((noinline))
int channel_configure(volatile uint32_t *regs, uint32_t id, uint32_t flags) {
    if (id > 0x100U || (flags & 0x80000000U) != 0U) {
        puts("channel_configure: invalid channel id");
        return -2;
    }
    regs[0x400] = 0x104020U | (flags & 0xffU);
    regs[0x401] = id ^ 0x5a5a1234U;
    regs[0x403] = 0x104004U | ((id & 0xfU) << 8);
    return (int)(regs[0x402] & 0xffffU);
}

int main(int argc, char **argv) {
    volatile uint32_t regs[0x500] = {0};
    DeviceCtx ctx = { 0x42, 0, 0x8000, (uint32_t)argc, 0x19 };
    uint64_t g = v2_inserted_shift_guard((uint64_t)argc + 5, 0x1234ULL, 0x5678ULL);
    uint32_t st = device_read_status(&ctx, 0xffffU);
    int ch = channel_configure(regs, (uint32_t)argc, st);
    printf("%llu %u %d %s\n", (unsigned long long)g, st, ch, argv[0]);
    return 0;
}
"#;

const C_GLOBALS_V1: &str = r#"
#include <stdio.h>
#include <stdint.h>

volatile uint32_t g_driver_state = 0x11223344U;
volatile uint32_t g_obsolete_metric = 0x55667788U;

__attribute__((noinline))
uint32_t read_state(void) {
    return g_driver_state + g_obsolete_metric;
}

int main(void) {
    printf("%u\n", read_state());
    return 0;
}
"#;

const C_GLOBALS_V2: &str = r#"
#include <stdio.h>
#include <stdint.h>

volatile uint64_t g_v2_padding_block[32] = { 1, 2, 3, 4 };
volatile uint32_t g_driver_state = 0x11223344U;

__attribute__((noinline))
uint32_t read_state(void) {
    return g_driver_state + (uint32_t)g_v2_padding_block[0];
}

int main(void) {
    printf("%u\n", read_state());
    return 0;
}
"#;

fn compile_c(src: &str, out_path: &Path) -> bool {
    let c_path = out_path.with_extension("c");
    std::fs::write(&c_path, src).expect("write c source");
    let status = Command::new("cc").args(["-O2", "-fno-inline", "-o"]).arg(out_path).arg(&c_path).status();
    matches!(status, Ok(s) if s.success())
}

fn strip_binary(src: &Path, dst: &Path) -> bool {
    std::fs::copy(src, dst).expect("copy binary");
    let status = Command::new("strip").arg("--strip-all").arg(dst).status();
    matches!(status, Ok(s) if s.success())
}

fn create_project_meta(binary: &Path, session: &Session) -> Meta {
    let data = session.image().data();
    Meta {
        format: FORMAT,
        binary: binary.file_name().unwrap().to_string_lossy().into_owned(),
        size: data.len() as u64,
        sha256: sha256::hex(data),
        quick_hash: quick_hash(data),
        created_by: "fast-decomp test".to_string(),
    }
}

/// Finds a valid instruction VA inside `func_id` that is strictly after the function's entry
/// (or falls back to entry if the function has only one instruction).
fn second_instruction_va(session: &Session, va_entry: u64) -> u64 {
    let id = session.program().function_at(fd_pipeline::Va(va_entry)).expect("function at entry");
    let f = session.program().function(id);
    if let Some((start, end)) = f.block_ranges().next()
        && let Some(bytes) = session.image().bytes_from(start.0)
    {
        let len = ((end.0 - start.0) as usize).min(bytes.len());
        let mut dec = iced_x86::Decoder::with_ip(64, &bytes[..len], start.0, iced_x86::DecoderOptions::NONE);
        if dec.can_decode() {
            let _ = dec.decode();
            if dec.can_decode() {
                return dec.ip();
            }
        }
    }
    va_entry
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fd_migrate_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn migrate_stripped_c_binaries_end_to_end() {
    let dir = temp_dir("e2e");
    let bin_v1_sym = dir.join("driver_v1_sym");
    let bin_v2_sym = dir.join("driver_v2_sym");
    let bin_v1 = dir.join("driver_v1");
    let bin_v2 = dir.join("driver_v2");

    if !compile_c(C_V1, &bin_v1_sym) || !compile_c(C_V2, &bin_v2_sym) {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    if !strip_binary(&bin_v1_sym, &bin_v1) || !strip_binary(&bin_v2_sym, &bin_v2) {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }

    // Locate the exact VAs from the unstripped binaries (strip preserves .text VAs) so the test
    // can assert that addresses genuinely shifted between v1 and v2.
    let opts_bare = Options::default();
    let s1_sym = fd_pipeline::open(&bin_v1_sym, &opts_bare).expect("open v1 sym");
    let s2_sym = fd_pipeline::open(&bin_v2_sym, &opts_bare).expect("open v2 sym");

    let v1_read_va = s1_sym
        .program()
        .function(s1_sym.select(Selector::Name("device_read_status")).expect("v1 device_read_status"))
        .entry()
        .0;
    let v1_chan_va = s1_sym
        .program()
        .function(s1_sym.select(Selector::Name("channel_configure")).expect("v1 channel_configure"))
        .entry()
        .0;
    let v1_legacy_va = s1_sym
        .program()
        .function(s1_sym.select(Selector::Name("legacy_removed_helper")).expect("v1 legacy_removed_helper"))
        .entry()
        .0;

    let v2_read_va = s2_sym
        .program()
        .function(s2_sym.select(Selector::Name("device_read_status")).expect("v2 device_read_status"))
        .entry()
        .0;
    let v2_chan_va = s2_sym
        .program()
        .function(s2_sym.select(Selector::Name("channel_configure")).expect("v2 channel_configure"))
        .entry()
        .0;

    assert_ne!(v1_read_va, v2_read_va, "test fixture must shift device_read_status VA in v2");
    assert_ne!(v1_chan_va, v2_chan_va, "test fixture must shift channel_configure VA in v2");

    // Open stripped sessions.
    let s1 = fd_pipeline::open(&bin_v1, &opts_bare).expect("open stripped v1");
    let s2 = fd_pipeline::open(&bin_v2, &opts_bare).expect("open stripped v2");

    // Verify the stripped binaries really don't have the function names before migration.
    assert!(s1.select(Selector::Name("device_read_status")).is_err());
    assert!(s2.select(Selector::Name("device_read_status")).is_err());

    // 1. Create a rich .fdproj/ on stripped v1.
    let v1_proj = dir.join("driver_v1.fdproj");
    let meta_v1 = create_project_meta(&bin_v1, &s1);
    Project::create(&v1_proj, &meta_v1).expect("create v1.fdproj");

    let types_h = r#"
struct DeviceCtx {
    uint32_t status @ 0x0;
    uint64_t reg_base @ 0x8;
    uint32_t channel_id @ 0x10;
};
"#;
    std::fs::write(v1_proj.join(TYPES_FILE), types_h).expect("write v1 types.h");

    let defs = vec![
        DefEntry {
            name: "NV_PMC_BOOT_0".to_string(),
            value: 0x10200c,
            group: Some("nv_pmc".to_string()),
            source: Some("hw_regs.h".to_string()),
        },
        DefEntry {
            name: "NV_CH_CTRL".to_string(),
            value: 0x104000,
            group: Some("nv_ch".to_string()),
            source: Some("hw_regs.h".to_string()),
        },
    ];
    DefTable::append(&v1_proj, &defs).expect("write v1 defs.jsonl");

    let read_line_va = second_instruction_va(&s1, v1_read_va);
    let chan_line_va = second_instruction_va(&s1, v1_chan_va);

    let (fp_read, sz_read) = fingerprint(
        s1.image(),
        s1.program(),
        s1.program().function_at(fd_pipeline::Va(v1_read_va)).unwrap(),
    );
    let (fp_chan, sz_chan) = fingerprint(
        s1.image(),
        s1.program(),
        s1.program().function_at(fd_pipeline::Va(v1_chan_va)).unwrap(),
    );
    let (fp_legacy, sz_legacy) = fingerprint(
        s1.image(),
        s1.program(),
        s1.program().function_at(fd_pipeline::Va(v1_legacy_va)).unwrap(),
    );

    let records = vec![
        Record {
            subject: Subject::Field { record: "DeviceCtx".to_string(), offset: 0x14 },
            props: vec![
                (Prop::Name, "flags".to_string()),
                (Prop::Type, "uint32_t".to_string()),
                (Prop::Comment, "runtime control flags".to_string()),
            ],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: None,
            size: None,
        },
        Record {
            subject: Subject::Func(v1_read_va),
            props: vec![
                (Prop::Name, "device_read_status".to_string()),
                (Prop::Sig, "uint32_t device_read_status(struct DeviceCtx *ctx, uint32_t mask)".to_string()),
                (Prop::Comment, "Reads masked device status mixed with boot id".to_string()),
            ],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: Some(fp_read.clone()),
            size: Some(sz_read),
        },
        Record {
            subject: Subject::Line(read_line_va),
            props: vec![(Prop::Comment, "mix boot register constant".to_string())],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: Some(fp_read),
            size: Some(sz_read),
        },
        Record {
            subject: Subject::Func(v1_chan_va),
            props: vec![
                (Prop::Name, "channel_configure".to_string()),
                (Prop::Comment, "Programs MMIO channel control registers".to_string()),
            ],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: Some(fp_chan.clone()),
            size: Some(sz_chan),
        },
        Record {
            subject: Subject::Param { func: v1_chan_va, index: 2 },
            props: vec![(Prop::Name, "chan_id".to_string())],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: Some(fp_chan.clone()),
            size: Some(sz_chan),
        },
        Record {
            subject: Subject::Frame { func: v1_chan_va, offset: -0x18 },
            props: vec![(Prop::Name, "scratch_reg".to_string())],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: Some(fp_chan.clone()),
            size: Some(sz_chan),
        },
        Record {
            subject: Subject::Line(chan_line_va),
            props: vec![(Prop::Comment, "validate channel bounds".to_string())],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: Some(fp_chan.clone()),
            size: Some(sz_chan),
        },
        // Shadowed + retracted record to confirm last-record-wins & deletions are respected.
        Record {
            subject: Subject::Func(v1_read_va),
            props: vec![(Prop::Name, "old_temp_name".to_string())],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: None,
            size: None,
        },
        Record {
            subject: Subject::Func(v1_read_va),
            props: vec![(Prop::Name, "device_read_status".to_string())],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: None,
            size: None,
        },
        Record {
            subject: Subject::Frame { func: v1_chan_va, offset: -0x28 },
            props: vec![(Prop::Name, "retracted_slot".to_string())],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: Some(fp_chan),
            size: Some(sz_chan),
        },
        Record {
            subject: Subject::Frame { func: v1_chan_va, offset: -0x28 },
            props: vec![],
            delete: true,
            by: Some("analyst".to_string()),
            note: None,
            fp: None,
            size: None,
        },
        Record {
            subject: Subject::Func(v1_legacy_va),
            props: vec![(Prop::Name, "legacy_removed_helper".to_string())],
            delete: false,
            by: Some("analyst".to_string()),
            note: None,
            fp: Some(fp_legacy),
            size: Some(sz_legacy),
        },
    ];
    Project::append(&v1_proj, &records).expect("write v1 annotations.jsonl");

    // Sanity check: v1 opens with v1.fdproj with 0 errors.
    let s1_with_proj = fd_pipeline::open(
        &bin_v1,
        &Options { project_dir: Some(v1_proj.clone()), ..Options::default() },
    )
    .expect("open v1 with v1.fdproj");
    let b1 = s1_with_proj.project().expect("v1 bound project");
    assert_eq!(b1.project.errors().count(), 0, "v1 project errors: {:?}", b1.project.problems);
    assert_eq!(
        b1.problems.iter().filter(|p| p.level == Level::Error).count(),
        0,
        "v1 bind errors: {:?}",
        b1.problems
    );

    // 2a. Dry-run migration must NOT write anything to disk.
    let v2_proj = dir.join("driver_v2.fdproj");
    let dry_report = migrate_project(
        &s1,
        &s2,
        &bin_v1,
        &bin_v2,
        &v1_proj,
        &v2_proj,
        &MigrateOptions { dry_run: true, ..MigrateOptions::default() },
    )
    .expect("dry-run migrate");
    assert!(dry_report.dry_run);
    assert!(!v2_proj.exists(), "dry_run must not create new_project_dir");
    assert!(dry_report.types_copied);
    assert_eq!(dry_report.defs_copied, 2);
    assert_eq!(dry_report.migrated_count, 7);
    assert_eq!(dry_report.unchanged_count, 3); // device_read_status func + its line + DeviceCtx.flags field
    assert_eq!(dry_report.review_needed_count, 4); // channel_configure func + param + frame + promoted line
    assert_eq!(dry_report.unmatched_count, 1); // legacy_removed_helper

    // 2b. Real migration from v1 -> v2.
    let report = migrate_project(&s1, &s2, &bin_v1, &bin_v2, &v1_proj, &v2_proj, &MigrateOptions::default())
        .expect("migrate v1 -> v2");
    assert!(!report.dry_run);
    assert!(v2_proj.join(META_FILE).exists());
    assert!(v2_proj.join(ANNOTATIONS_FILE).exists());
    assert!(v2_proj.join(TYPES_FILE).exists());
    assert!(v2_proj.join(DEFS_FILE).exists());
    assert!(report.types_copied);
    assert_eq!(report.defs_copied, 2);
    assert_eq!(report.migrated_count, 7);
    assert_eq!(report.unchanged_count, 3);
    assert_eq!(report.review_needed_count, 4);
    assert_eq!(report.unmatched_count, 1);
    assert!(
        !report.migrated.iter().any(|m| m.name.as_deref() == Some("retracted_slot")),
        "retracted record must not be migrated"
    );

    // Verify shifted unchanged function migrated cleanly.
    let migrated_read = report
        .migrated
        .iter()
        .find(|m| m.kind == "func" && m.name.as_deref() == Some("device_read_status"))
        .expect("device_read_status migrated");
    assert_eq!(migrated_read.old_addr, Some(v1_read_va));
    assert_eq!(migrated_read.new_addr, Some(v2_read_va));
    assert_eq!(migrated_read.match_kind, "hash");
    assert!(!migrated_read.needs_review);

    // Verify modified function is flagged in review_needed.
    let review_chan = report
        .review_needed
        .iter()
        .find(|m| m.kind == "func" && m.name.as_deref() == Some("channel_configure"))
        .expect("channel_configure flagged in review_needed");
    assert_eq!(review_chan.old_addr, Some(v1_chan_va));
    assert_eq!(review_chan.new_addr, Some(v2_chan_va));
    assert!(review_chan.needs_review);
    assert!(review_chan.note.as_deref().is_some_and(|n| n.contains("modified")));

    // Verify line comment inside modified function was promoted and flagged in review_needed.
    let review_line = report
        .review_needed
        .iter()
        .find(|m| m.kind == "line" && m.old_addr == Some(chan_line_va))
        .expect("modified function line comment in review_needed");
    assert_eq!(review_line.new_addr, Some(v2_chan_va));
    assert!(review_line.note.as_deref().is_some_and(|n| n.contains("promoted")));

    // Verify field preserved.
    let migrated_field = report
        .migrated
        .iter()
        .find(|m| m.kind == "field")
        .expect("struct field migrated");
    assert_eq!(migrated_field.match_kind, "preserved");
    assert!(!migrated_field.needs_review);

    // Verify removed function is reported in unmatched.
    assert!(
        report.unmatched.iter().any(|u| u.kind == "func" && u.old_addr == Some(v1_legacy_va)),
        "legacy_removed_helper must be in unmatched: {:?}",
        report.unmatched
    );

    // Verify JSON & text output.
    let json = report.to_json();
    let parsed_json = fd_pipeline::fd_project::json::parse(&json).expect("valid report JSON");
    assert_eq!(
        parsed_json.get("review_needed_count").and_then(fd_pipeline::fd_project::json::Json::as_u64),
        Some(4)
    );
    let text = report.to_text();
    assert!(text.contains("Review needed (4):"));
    assert!(text.contains("channel_configure"));
    assert!(text.contains("device_read_status"));

    // 3. Open stripped v2 with the newly migrated v2.fdproj and PROVE zero errors & live decompile!
    let s2_loaded = fd_pipeline::open(
        &bin_v2,
        &Options { project_dir: Some(v2_proj.clone()), ..Options::default() },
    )
    .expect("open stripped v2 with migrated v2.fdproj");
    let b2 = s2_loaded.project().expect("v2 project bound");
    assert!(!b2.unverified, "v2.fdproj must match v2's exact binary hash");
    assert_eq!(b2.project.meta.sha256, sha256::hex(s2_loaded.image().data()));
    assert_eq!(b2.project.errors().count(), 0, "v2 project file errors: {:?}", b2.project.problems);
    assert_eq!(
        b2.problems.iter().filter(|p| p.level == Level::Error).count(),
        0,
        "v2 project bind errors: {:?}",
        b2.problems
    );
    assert_eq!(
        b2.problems.iter().filter(|p| p.code == "fingerprint").count(),
        0,
        "v2 project must have 0 fingerprint warnings: {:?}",
        b2.problems
    );

    // Decompile shifted `device_read_status` in v2 and verify name, struct fields, defs, comments!
    let v2_read_id = s2_loaded
        .select(Selector::Name("device_read_status"))
        .expect("select migrated device_read_status by name in stripped v2");
    assert_eq!(s2_loaded.program().function(v2_read_id).entry().0, v2_read_va);

    let mut worker = s2_loaded.new_worker();
    let decomp_read = s2_loaded.decompile_one(v2_read_id, &mut worker, &FuncOptions::default()).text.to_string();
    assert!(decomp_read.contains("device_read_status"), "decompile missing migrated name:\n{decomp_read}");
    assert!(decomp_read.contains("DeviceCtx"), "decompile missing migrated struct type:\n{decomp_read}");
    assert!(
        decomp_read.contains("->status")
            || decomp_read.contains("->reg_base")
            || decomp_read.contains("->channel_id")
            || decomp_read.contains("->flags"),
        "decompile missing migrated struct fields:\n{decomp_read}"
    );
    assert!(
        decomp_read.contains("NV_PMC_BOOT_0"),
        "decompile missing migrated register #define NV_PMC_BOOT_0:\n{decomp_read}"
    );
    assert!(
        decomp_read.contains("Reads masked device status"),
        "decompile missing migrated function comment:\n{decomp_read}"
    );
    assert!(
        decomp_read.contains("mix boot register constant"),
        "decompile missing remapped line comment:\n{decomp_read}"
    );

    // Decompile modified `channel_configure` in v2 and verify name + promoted line comment!
    let v2_chan_id = s2_loaded
        .select(Selector::Name("channel_configure"))
        .expect("select migrated channel_configure by name in stripped v2");
    assert_eq!(s2_loaded.program().function(v2_chan_id).entry().0, v2_chan_va);
    let decomp_chan = s2_loaded.decompile_one(v2_chan_id, &mut worker, &FuncOptions::default()).text.to_string();
    assert!(decomp_chan.contains("channel_configure"), "decompile missing channel_configure:\n{decomp_chan}");
    assert!(
        decomp_chan.contains("Programs MMIO channel control registers"),
        "decompile missing original function comment:\n{decomp_chan}"
    );
    assert!(
        decomp_chan.contains("validate channel bounds"),
        "decompile missing promoted line comment:\n{decomp_chan}"
    );

    // 4. Overwrite guard: refusing without force_overwrite, succeeding with force_overwrite.
    let err = migrate_project(&s1, &s2, &bin_v1, &bin_v2, &v1_proj, &v2_proj, &MigrateOptions::default())
        .expect_err("must refuse overwriting existing project without force_overwrite");
    assert!(err.contains("already holds a project"), "unexpected error: {err}");

    let forced = migrate_project(
        &s1,
        &s2,
        &bin_v1,
        &bin_v2,
        &v1_proj,
        &v2_proj,
        &MigrateOptions { force_overwrite: true, ..MigrateOptions::default() },
    )
    .expect("force_overwrite must succeed");
    assert_eq!(forced.migrated_count, report.migrated_count);

    // 5. Symmetry when old_session ALREADY has v1.fdproj loaded (NameSource::User present).
    let v2_proj_from_loaded = dir.join("driver_v2_from_loaded.fdproj");
    let loaded_report = migrate_project(
        &s1_with_proj,
        &s2,
        &bin_v1,
        &bin_v2,
        &v1_proj,
        &v2_proj_from_loaded,
        &MigrateOptions::default(),
    )
    .expect("migrate when old_session has project loaded");
    let read_again = loaded_report
        .migrated
        .iter()
        .find(|m| m.kind == "func" && m.name.as_deref() == Some("device_read_status"))
        .expect("device_read_status migrated from project-loaded session");
    assert!(!read_again.needs_review, "unchanged function must stay unchanged even if old_session has project");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn migrate_globals_symbolled_and_stripped() {
    let dir = temp_dir("globals");
    let bin_v1 = dir.join("glob_v1");
    let bin_v2 = dir.join("glob_v2");
    if !compile_c(C_GLOBALS_V1, &bin_v1) || !compile_c(C_GLOBALS_V2, &bin_v2) {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }

    let s1 = fd_pipeline::open(&bin_v1, &Options::default()).expect("open glob_v1");
    let s2 = fd_pipeline::open(&bin_v2, &Options::default()).expect("open glob_v2");

    let g1_state = s1
        .image()
        .symbols()
        .find(|s| s.name == "g_driver_state")
        .expect("g_driver_state in v1")
        .va;
    let g1_obs = s1
        .image()
        .symbols()
        .find(|s| s.name == "g_obsolete_metric")
        .expect("g_obsolete_metric in v1")
        .va;
    let g2_state = s2
        .image()
        .symbols()
        .find(|s| s.name == "g_driver_state")
        .expect("g_driver_state in v2")
        .va;
    assert_ne!(g1_state, g2_state, "g_driver_state must relocate in v2");

    let v1_proj = dir.join("glob_v1.fdproj");
    Project::create(&v1_proj, &create_project_meta(&bin_v1, &s1)).expect("create v1_proj");
    Project::append(
        &v1_proj,
        &[
            Record {
                subject: Subject::Global(g1_state),
                props: vec![
                    (Prop::Name, "g_driver_state".to_string()),
                    (Prop::Type, "uint32_t".to_string()),
                    (Prop::Comment, "global state bitmask".to_string()),
                ],
                delete: false,
                by: None,
                note: None,
                fp: None,
                size: None,
            },
            Record {
                subject: Subject::Global(g1_obs),
                props: vec![
                    (Prop::Name, "g_obsolete_metric".to_string()),
                    (Prop::Type, "uint32_t".to_string()),
                ],
                delete: false,
                by: None,
                note: None,
                fp: None,
                size: None,
            },
        ],
    )
    .expect("append globals");

    let v2_proj = dir.join("glob_v2.fdproj");
    let report = migrate_project(&s1, &s2, &bin_v1, &bin_v2, &v1_proj, &v2_proj, &MigrateOptions::default())
        .expect("migrate symbolled globals");

    assert_eq!(report.migrated_count, 1);
    assert_eq!(report.unmatched_count, 1);
    assert_eq!(report.migrated[0].kind, "global");
    assert_eq!(report.migrated[0].old_addr, Some(g1_state));
    assert_eq!(report.migrated[0].new_addr, Some(g2_state));
    assert_eq!(report.migrated[0].match_kind, "exact_name");
    assert_eq!(report.unmatched[0].kind, "global");
    assert_eq!(report.unmatched[0].old_addr, Some(g1_obs));

    // Reload on v2 and verify 0 errors.
    let reloaded = Project::load(&v2_proj, abi_of(s2.image())).expect("reload v2_proj");
    assert_eq!(reloaded.errors().count(), 0);
    assert!(reloaded.get(&Subject::Global(g2_state), Prop::Comment).is_some());

    // Stripped binaries: globals without symbols must report in unmatched.
    let bin_v1_s = dir.join("glob_v1_s");
    let bin_v2_s = dir.join("glob_v2_s");
    if strip_binary(&bin_v1, &bin_v1_s) && strip_binary(&bin_v2, &bin_v2_s) {
        let ss1 = fd_pipeline::open(&bin_v1_s, &Options::default()).expect("open stripped glob_v1");
        let ss2 = fd_pipeline::open(&bin_v2_s, &Options::default()).expect("open stripped glob_v2");
        let v2_proj_s = dir.join("glob_v2_s.fdproj");
        let sreport = migrate_project(
            &ss1,
            &ss2,
            &bin_v1_s,
            &bin_v2_s,
            &v1_proj,
            &v2_proj_s,
            &MigrateOptions::default(),
        )
        .expect("migrate stripped globals");
        assert_eq!(sreport.migrated_count, 0);
        assert_eq!(sreport.unmatched_count, 2);
        assert!(sreport.unmatched.iter().all(|u| u.kind == "global"));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn migrate_respects_min_confidence_and_inside_func_va() {
    let dir = temp_dir("conf");
    let bin_v1_sym = dir.join("conf_v1_sym");
    let bin_v2_sym = dir.join("conf_v2_sym");
    let bin_v1 = dir.join("conf_v1");
    let bin_v2 = dir.join("conf_v2");

    if !compile_c(C_V1, &bin_v1_sym) || !compile_c(C_V2, &bin_v2_sym) {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    if !strip_binary(&bin_v1_sym, &bin_v1) || !strip_binary(&bin_v2_sym, &bin_v2) {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }

    let s1_sym = fd_pipeline::open(&bin_v1_sym, &Options::default()).expect("open v1 sym");
    let s2_sym = fd_pipeline::open(&bin_v2_sym, &Options::default()).expect("open v2 sym");
    let v1_read_va = s1_sym
        .program()
        .function(s1_sym.select(Selector::Name("device_read_status")).unwrap())
        .entry()
        .0;
    let v1_chan_va = s1_sym
        .program()
        .function(s1_sym.select(Selector::Name("channel_configure")).unwrap())
        .entry()
        .0;
    let v2_read_va = s2_sym
        .program()
        .function(s2_sym.select(Selector::Name("device_read_status")).unwrap())
        .entry()
        .0;

    let s1 = fd_pipeline::open(&bin_v1, &Options::default()).expect("open stripped v1");
    let s2 = fd_pipeline::open(&bin_v2, &Options::default()).expect("open stripped v2");

    let inside_read_va = second_instruction_va(&s1, v1_read_va);

    let v1_proj = dir.join("conf_v1.fdproj");
    Project::create(&v1_proj, &create_project_meta(&bin_v1, &s1)).expect("create v1_proj");
    Project::append(
        &v1_proj,
        &[
            // Anchor a func record at an interior instruction VA -> must remap to v2 entry VA!
            Record {
                subject: Subject::Func(inside_read_va),
                props: vec![(Prop::Name, "device_read_status".to_string())],
                delete: false,
                by: None,
                note: None,
                fp: None,
                size: None,
            },
            // Modified function matched structurally -> must be rejected when min_confidence=0.999.
            Record {
                subject: Subject::Func(v1_chan_va),
                props: vec![(Prop::Name, "channel_configure".to_string())],
                delete: false,
                by: None,
                note: None,
                fp: None,
                size: None,
            },
        ],
    )
    .expect("append records");

    let v2_proj = dir.join("conf_v2.fdproj");
    let report = migrate_project(
        &s1,
        &s2,
        &bin_v1,
        &bin_v2,
        &v1_proj,
        &v2_proj,
        &MigrateOptions { dry_run: false, min_confidence: 0.999, force_overwrite: false },
    )
    .expect("migrate with strict min_confidence");

    let migrated_read = report
        .migrated
        .iter()
        .find(|m| m.name.as_deref() == Some("device_read_status"))
        .expect("interior-VA func record must remap to v2 entry VA");
    assert_eq!(migrated_read.new_addr, Some(v2_read_va));

    let rejected_chan = report
        .unmatched
        .iter()
        .find(|u| u.old_addr == Some(v1_chan_va))
        .expect("structural match below min_confidence must be unmatched");
    assert!(
        rejected_chan.reason.contains("below threshold"),
        "expected confidence threshold reason, got: {}",
        rejected_chan.reason
    );

    let _ = std::fs::remove_dir_all(&dir);
}
