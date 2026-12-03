//! End-to-end tests for oracle-verified standalone C11 extraction (`fd-extract`).

use std::process::Command;

use fd_extract::{ExtractOptions, extract_function};
use fd_pipeline::{Options as SessionOptions, Selector, open};
use fd_testkit::cc::{cc_available, compile_c, scratch_dir};

const PHYSICS_FIXTURE: &str = r#"
#include <stdint.h>
#include <stdio.h>

__attribute__((noinline))
int32_t clamp_speed(int32_t v, int32_t max_speed) {
    if (v > max_speed) return max_speed;
    if (v < -max_speed) return -max_speed;
    return v;
}

__attribute__((noinline))
int32_t step_velocity(int32_t vel, int32_t accel, int32_t dt, int32_t max_speed) {
    int32_t next = vel + accel * dt;
    return clamp_speed(next, max_speed);
}

int main(void) {
    static const int32_t cases[][4] = {
        { 0, 0, 1, 100 },
        { 10, 5, 2, 100 },
        { 90, 10, 3, 100 },
        { -90, -10, 3, 100 },
        { 50, -20, 4, 100 },
        { -50, 20, 4, 100 },
        { 100, 0, 5, 100 },
        { -100, 0, 5, 100 },
        { 100, 1, 1, 100 },
        { -100, -1, 1, 100 },
        { 0, 1000, 10, 500 },
        { 0, -1000, 10, 500 },
        { 42, -7, 6, 50 },
        { -42, 7, 6, 50 },
        { 12345, -321, 17, 9999 },
        { -12345, 321, 17, 9999 },
    };
    volatile int32_t (*fn)(int32_t, int32_t, int32_t, int32_t) = step_velocity;
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int32_t out = fn(cases[i][0], cases[i][1], cases[i][2], cases[i][3]);
        printf("%u:%d\n", i, out);
    }
    return 0;
}
"#;

const HARNESS_DRIVER: &str = r#"
#include <stdio.h>

int main(void) {
    static const int32_t cases[][4] = {
        { 0, 0, 1, 100 },
        { 10, 5, 2, 100 },
        { 90, 10, 3, 100 },
        { -90, -10, 3, 100 },
        { 50, -20, 4, 100 },
        { -50, 20, 4, 100 },
        { 100, 0, 5, 100 },
        { -100, 0, 5, 100 },
        { 100, 1, 1, 100 },
        { -100, -1, 1, 100 },
        { 0, 1000, 10, 500 },
        { 0, -1000, 10, 500 },
        { 42, -7, 6, 50 },
        { -42, 7, 6, 50 },
        { 12345, -321, 17, 9999 },
        { -12345, 321, 17, 9999 },
    };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int32_t out = (int32_t)step_velocity(cases[i][0], cases[i][1], cases[i][2], cases[i][3]);
        printf("%u:%d\n", i, out);
    }
    return 0;
}
"#;

const IMPORT_FIXTURE: &str = r#"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

__attribute__((noinline))
uint64_t measure_and_scale(const char *s, uint64_t factor) {
    return strlen(s) * factor + 1;
}

int main(void) {
    volatile const char *msg = "mashbox";
    return (int)measure_and_scale((const char *)msg, 3);
}
"#;

const CHAIN_FIXTURE: &str = r#"
#include <stdint.h>

__attribute__((noinline))
int32_t stage_leaf(int32_t x) {
    return (x ^ 0x5a) + 7;
}

__attribute__((noinline))
int32_t stage_mid(int32_t x, int32_t y) {
    return stage_leaf(x) + y * 3;
}

__attribute__((noinline))
int32_t stage_top(int32_t a, int32_t b) {
    int32_t m = stage_mid(a, b);
    return m * 2 - 1;
}

int main(void) {
    volatile int32_t a = 11;
    volatile int32_t b = 4;
    return stage_top(a, b);
}
"#;

#[test]
fn extract_and_prove_movement_integrator_e2e() {
    if !cc_available() {
        eprintln!("skipping extract_and_prove_movement_integrator_e2e: host `cc` unavailable");
        return;
    }

    let bin = compile_c(PHYSICS_FIXTURE, &["-O1", "-fno-inline", "-fno-optimize-sibling-calls"])
        .expect("compile physics fixture");
    let session = open(&bin, &SessionOptions::default()).expect("open physics fixture session");
    let root = session
        .select(Selector::Name("step_velocity"))
        .expect("locate step_velocity");

    let opts = ExtractOptions { compile_check: true, ..ExtractOptions::default() };
    let report = extract_function(&session, root, &opts).expect("extract step_velocity");

    // 1. Both step_velocity and clamp_speed extracted in topological order (callee first).
    let names: Vec<&str> = report.functions.iter().map(|f| f.c_name.as_str()).collect();
    assert_eq!(
        names,
        vec!["clamp_speed", "step_velocity"],
        "expected [clamp_speed, step_velocity], got {names:?}\n{}",
        report.to_text()
    );
    assert!(report.external_deps.is_empty(), "unexpected external deps: {:?}", report.external_deps);

    // 2. Oracle proof: 64/64 matched vectors and "proven" verdict for every function and overall.
    for f in &report.functions {
        assert_eq!(f.verified_vectors, 64, "function {} verified_vectors", f.name);
        assert_eq!(f.matched_vectors, 64, "function {} matched_vectors", f.name);
        assert_eq!(f.verdict, "proven", "function {} notes: {:?}", f.name, f.notes);
    }
    assert_eq!(report.verdict, "proven", "report:\n{}", report.to_text());

    // 3. Compiles cleanly with `cc -std=c11 -fsyntax-only`.
    assert_eq!(
        report.compiles_cleanly,
        Some(true),
        "compile failed:\n{:?}\n\nC source:\n{}",
        report.compile_stderr,
        report.c_source
    );

    // 4. Actually compile AND execute the extracted C and compare outputs bit-for-bit against the
    //    original binary across all 16 test vectors!
    let orig_run = Command::new(&bin).output().expect("run original physics binary");
    assert!(orig_run.status.success(), "original binary failed");
    let orig_stdout = String::from_utf8(orig_run.stdout).expect("utf8 original stdout");

    let combined = format!("{}\n{}", report.c_source, HARNESS_DRIVER);
    let out_dir = scratch_dir().join("extract_e2e_exec");
    std::fs::create_dir_all(&out_dir).expect("create e2e exec dir");
    let src_path = out_dir.join("extracted_physics.c");
    let exe_path = out_dir.join("extracted_physics");
    std::fs::write(&src_path, &combined).expect("write combined C");

    let cc_out = Command::new("cc")
        .args(["-std=c11", "-fwrapv", "-fno-strict-aliasing", "-O1", "-o"])
        .arg(&exe_path)
        .arg(&src_path)
        .output()
        .expect("compile extracted physics executable");
    assert!(
        cc_out.status.success(),
        "failed to compile extracted C + harness:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let ext_run = Command::new(&exe_path).output().expect("run extracted physics binary");
    assert!(ext_run.status.success(), "extracted binary failed");
    let ext_stdout = String::from_utf8(ext_run.stdout).expect("utf8 extracted stdout");

    assert_eq!(
        ext_stdout, orig_stdout,
        "extracted C execution output diverged from original binary!"
    );

    // 5. JSON and text reports are well-formed.
    let json = report.to_json();
    assert!(json.contains("\"root_function\": \"step_velocity\""));
    assert!(json.contains("\"verdict\": \"proven\""));
    assert!(json.contains("\"compiles_cleanly\": true"));
    assert!(report.to_text().contains("clamp_speed"));
}

#[test]
fn extract_with_external_import_reports_partial_honestly() {
    if !cc_available() {
        eprintln!("skipping extract_with_external_import_reports_partial_honestly: host `cc` unavailable");
        return;
    }

    let bin = compile_c(IMPORT_FIXTURE, &["-O1", "-fno-builtin-strlen", "-fno-inline"])
        .expect("compile import fixture");
    let session = open(&bin, &SessionOptions::default()).expect("open import fixture session");
    let root = session
        .select(Selector::Name("measure_and_scale"))
        .expect("locate measure_and_scale");

    let opts = ExtractOptions { compile_check: true, ..ExtractOptions::default() };
    let report = extract_function(&session, root, &opts).expect("extract measure_and_scale");

    assert_eq!(report.functions.len(), 1);
    assert!(
        report.external_deps.iter().any(|d| d.contains("strlen")),
        "expected strlen in external_deps, got {:?}",
        report.external_deps
    );
    // Must NEVER fake "proven" when calling an external import!
    assert_eq!(
        report.functions[0].verdict, "partial",
        "expected partial verdict, got {} with notes {:?}",
        report.functions[0].verdict, report.functions[0].notes
    );
    assert_eq!(report.verdict, "partial");
    assert!(
        report.functions[0].notes.iter().any(|n| n.contains("strlen")),
        "expected note mentioning strlen, got {:?}",
        report.functions[0].notes
    );
    assert_eq!(
        report.compiles_cleanly,
        Some(true),
        "compile failed:\n{:?}\n\nC source:\n{}",
        report.compile_stderr,
        report.c_source
    );
}

#[test]
fn extract_respects_max_depth_and_full_closure() {
    if !cc_available() {
        eprintln!("skipping extract_respects_max_depth_and_full_closure: host `cc` unavailable");
        return;
    }

    let bin = compile_c(CHAIN_FIXTURE, &["-O1", "-fno-inline", "-fno-optimize-sibling-calls"])
        .expect("compile chain fixture");
    let session = open(&bin, &SessionOptions::default()).expect("open chain fixture session");
    let root = session.select(Selector::Name("stage_top")).expect("locate stage_top");

    // Depth 1: extracts stage_top + stage_mid, leaves stage_leaf as external dep.
    let shallow = extract_function(
        &session,
        root,
        &ExtractOptions { max_depth: 1, compile_check: true, ..ExtractOptions::default() },
    )
    .expect("shallow extract");
    let shallow_names: Vec<&str> = shallow.functions.iter().map(|f| f.c_name.as_str()).collect();
    assert_eq!(shallow_names, vec!["stage_mid", "stage_top"]);
    assert!(shallow.external_deps.iter().any(|d| d == "stage_leaf"));
    assert_eq!(shallow.verdict, "partial");
    assert_eq!(
        shallow.compiles_cleanly,
        Some(true),
        "shallow compile failed:\n{:?}",
        shallow.compile_stderr
    );

    // Depth 3: extracts all three in topological order and proves the whole subgraph.
    let full = extract_function(
        &session,
        root,
        &ExtractOptions { max_depth: 3, compile_check: true, ..ExtractOptions::default() },
    )
    .expect("full extract");
    let full_names: Vec<&str> = full.functions.iter().map(|f| f.c_name.as_str()).collect();
    assert_eq!(full_names, vec!["stage_leaf", "stage_mid", "stage_top"]);
    assert!(full.external_deps.is_empty());
    assert_eq!(full.verdict, "proven", "full report:\n{}", full.to_text());
    assert_eq!(
        full.compiles_cleanly,
        Some(true),
        "full compile failed:\n{:?}",
        full.compile_stderr
    );
}

#[test]
fn extract_without_verify_reports_unverified_and_compiles() {
    if !cc_available() {
        eprintln!("skipping extract_without_verify_reports_unverified_and_compiles: host `cc` unavailable");
        return;
    }

    let bin = compile_c(PHYSICS_FIXTURE, &["-O1", "-fno-inline", "-fno-optimize-sibling-calls"])
        .expect("compile physics fixture");
    let session = open(&bin, &SessionOptions::default()).expect("open physics fixture session");
    let root = session
        .select(Selector::Name("step_velocity"))
        .expect("locate step_velocity");

    let report = extract_function(
        &session,
        root,
        &ExtractOptions { verify: false, compile_check: true, ..ExtractOptions::default() },
    )
    .expect("unverified extract");

    assert_eq!(report.verdict, "unverified");
    for f in &report.functions {
        assert_eq!(f.verdict, "unverified");
        assert_eq!(f.verified_vectors, 0);
        assert_eq!(f.matched_vectors, 0);
    }
    assert_eq!(
        report.compiles_cleanly,
        Some(true),
        "compile failed:\n{:?}",
        report.compile_stderr
    );
}

const STRUCT_AND_CYCLE_FIXTURE: &str = r#"
#include <stdint.h>

typedef struct {
    int32_t pos;
    int32_t vel;
    int32_t max_speed;
} Body;

__attribute__((noinline))
int32_t clamp_body_vel(Body *b) {
    if (b->vel > b->max_speed) b->vel = b->max_speed;
    if (b->vel < -b->max_speed) b->vel = -b->max_speed;
    return b->vel;
}

__attribute__((noinline))
int32_t step_body(Body *b, int32_t accel, int32_t dt) {
    b->vel += accel * dt;
    int32_t v = clamp_body_vel(b);
    b->pos += v * dt;
    return b->pos;
}

int32_t odd_step(int32_t n);

__attribute__((noinline))
int32_t even_step(int32_t n) {
    if (n <= 0) return 1;
    return odd_step(n - 1) + 2;
}

__attribute__((noinline))
int32_t odd_step(int32_t n) {
    if (n <= 0) return 0;
    return even_step(n - 1) + 1;
}

int main(void) {
    Body b = { 0, 10, 50 };
    volatile int32_t a = 5;
    volatile int32_t dt = 2;
    volatile int32_t n = 6;
    return step_body(&b, a, dt) + even_step(n);
}
"#;

#[test]
fn extract_shared_struct_and_mutual_recursion_compile_cleanly() {
    if !cc_available() {
        eprintln!("skipping extract_shared_struct_and_mutual_recursion_compile_cleanly: host `cc` unavailable");
        return;
    }

    let bin = compile_c(STRUCT_AND_CYCLE_FIXTURE, &["-O1", "-fno-inline", "-fno-optimize-sibling-calls"])
        .expect("compile struct and cycle fixture");
    let session = open(&bin, &SessionOptions::default()).expect("open struct/cycle session");

    // 1. Struct-sharing caller + callee: inline struct declarations must be deduplicated cleanly.
    let step_id = session.select(Selector::Name("step_body")).expect("locate step_body");
    let struct_report = extract_function(
        &session,
        step_id,
        &ExtractOptions { compile_check: true, ..ExtractOptions::default() },
    )
    .expect("extract step_body");
    let struct_names: Vec<&str> = struct_report.functions.iter().map(|f| f.c_name.as_str()).collect();
    assert_eq!(struct_names, vec!["clamp_body_vel", "step_body"]);
    assert_eq!(struct_report.verdict, "proven", "struct report:\n{}", struct_report.to_text());
    assert_eq!(
        struct_report.compiles_cleanly,
        Some(true),
        "struct compile failed:\n{:?}\n\nC source:\n{}",
        struct_report.compile_stderr,
        struct_report.c_source
    );

    // 2. Mutual recursion cycle: forward declarations allow compilation in either order.
    let even_id = session.select(Selector::Name("even_step")).expect("locate even_step");
    let cycle_report = extract_function(
        &session,
        even_id,
        &ExtractOptions { compile_check: true, ..ExtractOptions::default() },
    )
    .expect("extract even_step");
    assert_eq!(cycle_report.functions.len(), 2);
    assert!(cycle_report.functions.iter().any(|f| f.c_name == "even_step"));
    assert!(cycle_report.functions.iter().any(|f| f.c_name == "odd_step"));
    assert!(cycle_report.external_deps.is_empty());
    assert_eq!(
        cycle_report.compiles_cleanly,
        Some(true),
        "cycle compile failed:\n{:?}\n\nC source:\n{}",
        cycle_report.compile_stderr,
        cycle_report.c_source
    );

    // 3. `max_functions = 1` cap and invalid FuncId error path.
    let capped = extract_function(
        &session,
        step_id,
        &ExtractOptions { max_functions: 1, compile_check: true, ..ExtractOptions::default() },
    )
    .expect("extract capped step_body");
    assert_eq!(capped.functions.len(), 1);
    assert!(capped.external_deps.iter().any(|d| d == "clamp_body_vel"));
    assert_eq!(capped.verdict, "partial");
    assert_eq!(capped.compiles_cleanly, Some(true));

    let bad = extract_function(&session, fd_discover::FuncId::from_u32(999_999), &ExtractOptions::default());
    assert!(bad.is_err());
}

#[test]
fn extract_tail_call_optimized_physics_e2e() {
    if !cc_available() {
        eprintln!("skipping extract_tail_call_optimized_physics_e2e: host `cc` unavailable");
        return;
    }

    // Compile with -O2 -fno-inline so GCC emits a tail call `jmp clamp_speed` from step_velocity.
    let bin = compile_c(PHYSICS_FIXTURE, &["-O2", "-fno-inline"]).expect("compile -O2 physics fixture");
    let session = open(&bin, &SessionOptions::default()).expect("open -O2 physics session");
    let root = session
        .select(Selector::Name("step_velocity"))
        .expect("locate step_velocity");

    let report = extract_function(
        &session,
        root,
        &ExtractOptions { compile_check: true, ..ExtractOptions::default() },
    )
    .expect("extract -O2 step_velocity");

    let names: Vec<&str> = report.functions.iter().map(|f| f.c_name.as_str()).collect();
    assert_eq!(names, vec!["clamp_speed", "step_velocity"]);
    assert_eq!(report.verdict, "proven", "report:\n{}", report.to_text());
    assert_eq!(
        report.compiles_cleanly,
        Some(true),
        "tail-call compile failed:\n{:?}\n\nC source:\n{}",
        report.compile_stderr,
        report.c_source
    );
}
