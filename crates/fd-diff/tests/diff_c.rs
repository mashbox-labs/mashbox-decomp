use std::path::PathBuf;
use std::process::Command;

use fd_diff::{DiffOptions, FunctionDiffStatus, diff_function, diff_sessions};
use fd_pipeline::Options;

const C_V1: &str = r#"
#include <stdio.h>
#include <stdint.h>

__attribute__((noinline))
uint64_t unchanged_checksum(const uint8_t *buf, size_t len) {
    uint64_t acc = 0x12345678ULL;
    for (size_t i = 0; i < len; i++) {
        acc = (acc * 33ULL) ^ (uint64_t)buf[i];
    }
    return acc;
}

__attribute__((noinline))
int mmio_configure_channel(volatile uint32_t *regs, uint32_t id, uint32_t flags) {
    if (id > 0x100) {
        puts("driver_v1: invalid channel id");
        return -1;
    }
    regs[0x400] = 0x104000U | (flags & 0xffU);
    regs[0x401] = id ^ 0x5a5a1234U;
    return (int)(regs[0x402] & 0xffffU);
}

__attribute__((noinline))
int legacy_removed_fn(int x, int y) {
    puts("legacy_v1_only_path_marker");
    int sum = 0;
    for (int i = 0; i < x; i++) {
        sum += (i * 7) ^ y;
    }
    return sum + 0x7777;
}

int main(int argc, char **argv) {
    volatile uint32_t regs[0x500] = {0};
    uint8_t data[4] = {1, 2, 3, 4};
    uint64_t c = unchanged_checksum(data, 4);
    int r = mmio_configure_channel(regs, (uint32_t)argc, (uint32_t)c);
    int old = legacy_removed_fn(argc + 2, r);
    printf("%d %s\n", old, argv[0]);
    return 0;
}
"#;

const C_V2: &str = r#"
#include <stdio.h>
#include <stdint.h>

__attribute__((noinline))
uint64_t unchanged_checksum(const uint8_t *buf, size_t len) {
    uint64_t acc = 0x12345678ULL;
    for (size_t i = 0; i < len; i++) {
        acc = (acc * 33ULL) ^ (uint64_t)buf[i];
    }
    return acc;
}

__attribute__((noinline))
int mmio_configure_channel(volatile uint32_t *regs, uint32_t id, uint32_t flags) {
    if (id > 0x100) {
        puts("driver_v2: channel id rejected");
        return -2;
    }
    regs[0x400] = 0x104020U | (flags & 0xffU);
    regs[0x401] = id ^ 0x5a5a1234U;
    return (int)(regs[0x402] & 0xffffU);
}

__attribute__((noinline))
uint64_t new_patch_guard(uint64_t a, uint64_t b, uint64_t c) {
    puts("v2_mitigation_guard_active");
    if (a > 0x800000ULL || b > 0x800000ULL) {
        return 0;
    }
    return (a * b) + (c << 3) + 0x9999ULL;
}

int main(int argc, char **argv) {
    volatile uint32_t regs[0x500] = {0};
    uint8_t data[4] = {1, 2, 3, 4};
    uint64_t c = unchanged_checksum(data, 4);
    int r = mmio_configure_channel(regs, (uint32_t)argc, (uint32_t)c);
    uint64_t g = new_patch_guard((uint64_t)argc, (uint64_t)(r & 0xff), c);
    printf("%llu %s\n", (unsigned long long)g, argv[0]);
    return 0;
}
"#;

fn compile_c(src: &str, out_path: &PathBuf) -> bool {
    let c_path = out_path.with_extension("c");
    std::fs::write(&c_path, src).expect("write c source");
    let status = Command::new("cc").args(["-O2", "-fno-inline", "-o"]).arg(out_path).arg(&c_path).status();
    matches!(status, Ok(s) if s.success())
}

fn strip_binary(src: &PathBuf, dst: &PathBuf) -> bool {
    std::fs::copy(src, dst).expect("copy binary");
    let status = Command::new("strip").arg("--strip-all").arg(dst).status();
    matches!(status, Ok(s) if s.success())
}

#[test]
fn diff_symbolled_and_stripped_c_binaries() {
    let dir = std::env::temp_dir().join(format!("fd_diff_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let bin_v1 = dir.join("prog_v1");
    let bin_v2 = dir.join("prog_v2");
    if !compile_c(C_V1, &bin_v1) || !compile_c(C_V2, &bin_v2) {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }

    let opts = Options::default();
    let diff_opts = DiffOptions::default();

    // 1. Symbolled diff
    let s1 = fd_pipeline::open(&bin_v1, &opts).expect("open v1");
    let s2 = fd_pipeline::open(&bin_v2, &opts).expect("open v2");
    let summary = diff_sessions(&s1, &s2, "prog_v1", "prog_v2", &diff_opts);

    assert!(summary.unchanged_count >= 1, "expected unchanged functions (e.g. unchanged_checksum)");
    assert!(
        summary.added.iter().any(|f| f.name.contains("new_patch_guard")),
        "expected new_patch_guard in added: {:?}",
        summary.added.iter().map(|f| &f.name).collect::<Vec<_>>()
    );
    assert!(
        summary.removed.iter().any(|f| f.name.contains("legacy_removed_fn")),
        "expected legacy_removed_fn in removed: {:?}",
        summary.removed.iter().map(|f| &f.name).collect::<Vec<_>>()
    );
    let mmio_change = summary
        .changed
        .iter()
        .find(|c| c.name_a.contains("mmio_configure_channel"))
        .expect("mmio_configure_channel must be detected as changed");
    assert!(
        mmio_change.added_constants.contains(&0x104020) || mmio_change.removed_constants.contains(&0x104000),
        "expected MMIO constant change, got added={:?} removed={:?}",
        mmio_change.added_constants,
        mmio_change.removed_constants
    );
    assert!(
        mmio_change.added_strings.iter().any(|s| s.contains("driver_v2"))
            || mmio_change.removed_strings.iter().any(|s| s.contains("driver_v1")),
        "expected string change in mmio_configure_channel"
    );

    // Unified C pseudocode diff for the changed function
    let fdiff = diff_function(&s1, &s2, &summary, "mmio_configure_channel", 3)
        .expect("diff_function finds mmio_configure_channel");
    assert_eq!(fdiff.status, FunctionDiffStatus::Changed);
    assert!(fdiff.added_lines > 0 && fdiff.removed_lines > 0);
    assert!(fdiff.unified_diff.contains("--- a/"));
    assert!(fdiff.unified_diff.contains("+++ b/"));
    assert!(fdiff.unified_diff.contains("@@ "));

    // JSON and text rendering sanity
    let json = summary.to_json(false, false, 50);
    assert!(json.contains("\"mmio_configure_channel\""));
    assert!(json.contains("\"new_patch_guard\""));
    assert!(json.contains("\"legacy_removed_fn\""));
    let text = summary.to_text(false, 50);
    assert!(text.contains("mmio_configure_channel"));

    // 2. Stripped diff (no symbol names!)
    let bin_v1_s = dir.join("prog_v1_stripped");
    let bin_v2_s = dir.join("prog_v2_stripped");
    if strip_binary(&bin_v1, &bin_v1_s) && strip_binary(&bin_v2, &bin_v2_s) {
        let ss1 = fd_pipeline::open(&bin_v1_s, &opts).expect("open stripped v1");
        let ss2 = fd_pipeline::open(&bin_v2_s, &opts).expect("open stripped v2");
        let ssum = diff_sessions(&ss1, &ss2, "prog_v1_stripped", "prog_v2_stripped", &diff_opts);

        assert!(
            ssum.match_stats.by_exact_hash >= 1,
            "stripped binary must match unchanged functions via exact normalized hash"
        );
        assert!(
            ssum.changed.iter().any(|c| {
                c.added_constants.contains(&0x104020)
                    || c.removed_constants.contains(&0x104000)
                    || c.added_strings.iter().any(|s| s.contains("driver_v2"))
            }),
            "stripped binary must match & highlight modified mmio_configure_channel: {:?}",
            ssum.changed
        );
        assert!(
            ssum.added.iter().any(|f| f.strings.iter().any(|s| s.contains("v2_mitigation_guard_active"))),
            "stripped binary must report added function with its string"
        );
        assert!(
            ssum.removed.iter().any(|f| f.strings.iter().any(|s| s.contains("legacy_v1_only_path_marker"))),
            "stripped binary must report removed function with its string"
        );

        // Per-function unified diff by hex address on stripped binaries
        let target_changed = ssum
            .changed
            .iter()
            .find(|c| {
                c.added_constants.contains(&0x104020)
                    || c.added_strings.iter().any(|s| s.contains("driver_v2"))
            })
            .expect("stripped changed mmio func");
        let addr_query = format!("{}", target_changed.address_a);
        let sfdiff = diff_function(&ss1, &ss2, &ssum, &addr_query, 3)
            .expect("diff_function by hex address on stripped binary");
        assert_eq!(sfdiff.status, FunctionDiffStatus::Changed);
        assert!(sfdiff.unified_diff.contains("@@ "));
    }

    let _ = std::fs::remove_dir_all(&dir);
}
