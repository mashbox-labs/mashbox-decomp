//! Unit and end-to-end integration tests for `fd-trace`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fd_core::Va;
use fd_pipeline::{FuncOptions, Options, Selector, TextOptions};
use fd_project::json as pjson;

use crate::analysis::AddrIndex;
use crate::json_trace::rebase_va;
use crate::{
    IndirectCallEdge, TraceData, annotate_c_text, diff_traces, import_trace, load_saved_or_file,
    load_trace,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("fd-trace-test-{label}-{pid}-{id}"));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn make_binary_drcov(modules: &[(u16, u64, u64, &str)], bbs: &[(u32, u16, u16)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"DRCOV VERSION: 2\n");
    out.extend_from_slice(b"DRCOV FLAVOR: drcov\n");
    out.extend_from_slice(format!("Module Table: version 2, count {}\n", modules.len()).as_bytes());
    out.extend_from_slice(b"Columns: id, base, end, entry, checksum, timestamp, path\n");
    for &(id, base, end, path) in modules {
        out.extend_from_slice(
            format!("{id:2}, {base:#018x}, {end:#018x}, {base:#018x}, 0x00000000, 0x00000000, {path}\n")
                .as_bytes(),
        );
    }
    out.extend_from_slice(format!("BB Table: {} bbs\n", bbs.len()).as_bytes());
    for &(start, size, mod_id) in bbs {
        out.extend_from_slice(&start.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&mod_id.to_le_bytes());
    }
    out
}

#[test]
fn parse_binary_drcov_v2_and_module_hint() {
    let tmp = TempDir::new("drcov-bin");
    let file = tmp.path().join("run_alpha.drcov");
    let data = make_binary_drcov(
        &[
            (0, 0x5555_5555_4000, 0x5555_5555_8000, "/opt/bin/app"),
            (1, 0x7fff_f700_0000, 0x7fff_f710_0000, "/usr/lib/libplugin.so"),
        ],
        &[
            (0x1100, 12, 0),
            (0x1140, 8, 0),
            (0x1100, 12, 0), // duplicate
            (0x2080, 16, 1),
            (0x20a0, 4, 1),
        ],
    );
    std::fs::write(&file, data).unwrap();

    // Default selects module 0 and rebases onto image_base = 0x400000
    let t0 = load_trace(&file, 0x400000, None).unwrap();
    assert_eq!(t0.name, "run_alpha");
    assert_eq!(t0.format, "drcov-v2");
    assert_eq!(t0.base_va, 0x400000);
    assert_eq!(t0.module_name.as_deref(), Some("/opt/bin/app"));
    assert_eq!(t0.executed_blocks, vec![0x401100, 0x401140]);

    // Module hint selects module 1 by basename
    let t1 = load_trace(&file, 0x1000_0000, Some("libplugin.so")).unwrap();
    assert_eq!(t1.module_name.as_deref(), Some("/usr/lib/libplugin.so"));
    assert_eq!(t1.executed_blocks, vec![0x1000_2080, 0x1000_20a0]);

    // Unknown module hint returns descriptive error
    let err = load_trace(&file, 0x400000, Some("missing.dll")).unwrap_err();
    assert!(err.contains("missing.dll"), "unexpected err: {err}");
}

#[test]
fn parse_ascii_drcov_v2() {
    let tmp = TempDir::new("drcov-ascii");
    let file = tmp.path().join("ascii_run.drcov");
    let content = "\
DRCOV VERSION: 2\r\n\
DRCOV FLAVOR: drcov\r\n\
Module Table: version 2, count 2\r\n\
Columns: id, base, end, entry, path\r\n\
 0, 0x0000000140000000, 0x0000000140020000, 0x0000000140001000, C:\\Games\\target.exe\r\n\
 1, 0x00007ff900000000, 0x00007ff900050000, 0x00007ff900001000, C:\\Windows\\System32\\ntdll.dll\r\n\
BB Table: 4 bbs\r\n\
module id, start, size:\r\n\
module[  0]: 0x00001200,  16\r\n\
module[  1]: 0x00009999,   4\r\n\
module[  0]: 0x00001040,   8\r\n\
module[  0]: 0x00001200,  16\r\n";
    std::fs::write(&file, content).unwrap();

    let trace = load_trace(&file, 0x1_4000_0000, Some("TARGET.EXE")).unwrap();
    assert_eq!(trace.format, "drcov-v2");
    assert_eq!(trace.executed_blocks, vec![0x1_4000_1040, 0x1_4000_1200]);
}

#[test]
fn parse_json_trace_and_rebasing_modes() {
    // 1. Explicit trace_base != image_base: va - trace_base + image_base
    assert_eq!(rebase_va(0x5555_5555_5120, Some(0x5555_5555_4000), 0x400000).unwrap(), 0x401120);
    assert_eq!(rebase_va(0x5555_5555_5120, Some(0x5555_5555_4000), 0).unwrap(), 0x1120);
    assert!(rebase_va(0x1000, Some(0x400000), 0x400000).is_ok()); // tb == image_base -> unchanged
    assert!(rebase_va(0x1000, Some(0x5555_5555_4000), 0x400000).is_err()); // below trace base

    // 2. Omitted or 0 base: relative (< 0x100000) rebased when image_base >= 0x400000
    assert_eq!(rebase_va(0x1234, None, 0x400000).unwrap(), 0x401234);
    assert_eq!(rebase_va(0x1234, Some(0), 0x1_4000_0000).unwrap(), 0x1_4000_1234);
    // Already matching image_base (>= 0x100000) stays untouched
    assert_eq!(rebase_va(0x401234, None, 0x400000).unwrap(), 0x401234);
    assert_eq!(rebase_va(0x1234, None, 0).unwrap(), 0x1234);

    // 3. Full JSON parsing with mixed hex strings + integer addresses + merged indirect calls
    let tmp = TempDir::new("json-trace");
    let file = tmp.path().join("agent_trace.json");
    let json = r#"{
        "name": "mode_x",
        "module": "target",
        "base": "0x555555554000",
        "executed_blocks": ["0x555555555000", 93824992235552, "0x555555555000"],
        "indirect_calls": [
            {"from": "0x555555555050", "to": "0x555555555200", "count": 3},
            {"from": "0x555555555050", "to": "0x555555555200", "count": 2}
        ]
    }"#;
    std::fs::write(&file, json).unwrap();

    // 93824992235552 == 0x555555555020 -> offset 0x1020 -> rebased to 0x401020
    let trace = load_trace(&file, 0x400000, None).unwrap();
    assert_eq!(trace.name, "mode_x");
    assert_eq!(trace.format, "json");
    assert_eq!(trace.base_va, 0x400000);
    assert_eq!(trace.executed_blocks, vec![0x401000, 0x401020]);
    assert_eq!(trace.indirect_calls.len(), 1);
    assert_eq!(trace.indirect_calls[0].from_va, 0x401050);
    assert_eq!(trace.indirect_calls[0].to_va, 0x401200);
    assert_eq!(trace.indirect_calls[0].count, 5);
}

#[test]
fn trace_json_round_trip_and_load_saved() {
    let tmp = TempDir::new("roundtrip");
    let proj_dir = tmp.path().join("demo.fdproj");
    let traces_dir = proj_dir.join("traces");
    std::fs::create_dir_all(&traces_dir).unwrap();

    let orig = TraceData {
        name: "baseline".to_string(),
        format: "drcov-v2".to_string(),
        module_name: Some("/bin/demo".to_string()),
        base_va: 0x400000,
        executed_blocks: vec![0x401000, 0x401040, 0x401080],
        indirect_calls: vec![IndirectCallEdge {
            from_va: 0x401050,
            to_va: 0x401200,
            count: 7,
            from_func: Some("dispatch".to_string()),
            to_func: Some("handler_a".to_string()),
        }],
    };

    let json = orig.to_json();
    pjson::parse(&json).expect("TraceData::to_json must emit valid JSON");
    std::fs::write(traces_dir.join("baseline.json"), &json).unwrap();

    let reloaded = load_saved_or_file("baseline", Some(&proj_dir), 0x400000, None).unwrap();
    assert_eq!(reloaded, orig);
}

#[test]
fn annotate_c_text_inline_and_fallback() {
    let trace_a = TraceData {
        name: "mode_a".to_string(),
        format: "json".to_string(),
        module_name: None,
        base_va: 0x400000,
        executed_blocks: vec![0x401000, 0x401010, 0x401020],
        indirect_calls: vec![IndirectCallEdge {
            from_va: 0x401020,
            to_va: 0x401200,
            count: 4,
            from_func: Some("dispatch".to_string()),
            to_func: Some("handler_a".to_string()),
        }],
    };
    let trace_b = TraceData {
        name: "mode_b".to_string(),
        format: "json".to_string(),
        module_name: None,
        base_va: 0x400000,
        executed_blocks: vec![0x401000],
        indirect_calls: vec![IndirectCallEdge {
            from_va: 0x401020,
            to_va: 0x401300,
            count: 2,
            from_func: Some("dispatch".to_string()),
            to_func: Some("handler_b".to_string()),
        }],
    };

    // Case 1: With `// 0x...` address provenance comments -> inline annotation
    let c_with_addrs = "\
// 0x401000 dispatch (64 bytes)
int64_t dispatch(int32_t mode) {
    int64_t fn = table[mode]; // 0x401010
    return ((int64_t (*)(void))fn)(); // 0x401020
}
";
    let annotated = annotate_c_text(c_with_addrs, 0x401000, &trace_a, Some(&trace_b));
    assert!(
        annotated.starts_with("/* trace: hit in A (3 blocks), hit in B (1 block) */\n"),
        "unexpected header:\n{annotated}"
    );
    assert!(
        annotated.contains("/* indirect -> handler_a (4x in A), handler_b (2x in B) */"),
        "missing inline indirect annotation:\n{annotated}"
    );
    assert!(
        !annotated.contains("observed indirect calls:"),
        "should not duplicate inline edges in top fallback:\n{annotated}"
    );

    // Case 2: Without `--addresses` -> top-of-function fallback block
    let c_no_addrs = "\
int64_t dispatch(int32_t mode) {
    return table[mode]();
}
";
    let annotated_no_addr = annotate_c_text(c_no_addrs, 0x401000, &trace_a, None);
    assert!(
        annotated_no_addr.contains("/* trace: hit in A (1 block) */\n"),
        "missing header:\n{annotated_no_addr}"
    );
    assert!(
        annotated_no_addr.contains("/* observed indirect calls: 0x401020 -> handler_a (4x) */\n"),
        "missing fallback indirect block:\n{annotated_no_addr}"
    );

    // Case 3: Hit in A only, NOT hit in B
    let empty_b = TraceData {
        name: "mode_b".to_string(),
        format: "json".to_string(),
        module_name: None,
        base_va: 0x400000,
        executed_blocks: vec![0x409999],
        indirect_calls: Vec::new(),
    };
    let only_a = annotate_c_text(c_with_addrs, 0x401000, &trace_a, Some(&empty_b));
    assert!(
        only_a.starts_with("/* trace: hit in A (3 blocks), NOT hit in B */\n"),
        "unexpected diff header:\n{only_a}"
    );

    // Case 4: Pipeline block header (`/* name @ 0x... \n * N bytes, ... */`), NOT hit in A, hit in B
    let c_pipeline_hdr = "\
/* worker_b @ 0x402000
 * 48 bytes, 2 blocks, 12 instructions; found by Symbol (High confidence); state structured
 */
int64_t worker_b(int32_t x) {
    return x + 1;
}
";
    let trace_only_b = TraceData {
        name: "mode_b".to_string(),
        format: "json".to_string(),
        module_name: None,
        base_va: 0x400000,
        executed_blocks: vec![0x402000, 0x402018],
        indirect_calls: Vec::new(),
    };
    let only_b = annotate_c_text(c_pipeline_hdr, 0x402000, &trace_a, Some(&trace_only_b));
    assert!(
        only_b.starts_with("/* trace: NOT hit in A, hit in B (2 blocks) */\n"),
        "unexpected pipeline header diff:\n{only_b}"
    );

    // Case 5: Neither trace hits this function and no indirect calls -> unchanged
    let untouched = annotate_c_text(c_pipeline_hdr, 0x409000, &trace_a, Some(&trace_only_b));
    assert_eq!(untouched, c_pipeline_hdr);
}

#[test]
fn drcov_edge_cases_and_errors() {
    let tmp = TempDir::new("drcov-edge");

    // 1. Binary drcov without `Columns:` header, with non-UTF8 bytes in BB table
    let no_cols_path = tmp.path().join("no_cols.drcov");
    let mut raw = Vec::new();
    raw.extend_from_slice(b"DRCOV VERSION: 2\n");
    raw.extend_from_slice(b"Module Table: version 2, count 1\n");
    raw.extend_from_slice(b" 0, 0x0000000000400000, 0x0000000001000000, 0x0000000000401000, /bin/demo\n");
    raw.extend_from_slice(b"BB Table: 1 bbs\n");
    // 0x0080feff contains non-UTF8 bytes (0xff, 0xfe, 0x80)
    raw.extend_from_slice(&0x0080_feffu32.to_le_bytes());
    raw.extend_from_slice(&10u16.to_le_bytes());
    raw.extend_from_slice(&0u16.to_le_bytes());
    std::fs::write(&no_cols_path, raw).unwrap();
    let parsed = load_trace(&no_cols_path, 0x400000, None).unwrap();
    assert_eq!(parsed.executed_blocks, vec![0x400000 + 0x0080_feff]);

    // 2. Module Table version 4 with `start` column and direct ASCII lines (no column header)
    let v4_path = tmp.path().join("v4_ascii.drcov");
    let v4 = "\
DRCOV VERSION: 2\n\
DRCOV FLAVOR: drcov-64\n\
Module Table: version 4, count 1\n\
Columns: id, containing_id, start, end, entry, offset, path\n\
 0, 0, 0x0000555555554000, 0x0000555555560000, 0x0000555555555000, 0x0, /bin/app\n\
BB Table: 2 bbs\n\
module[0]: 0x1050, 12\n\
module[0]: 0x1080, 6\n";
    std::fs::write(&v4_path, v4).unwrap();
    let parsed_v4 = load_trace(&v4_path, 0x400000, None).unwrap();
    assert_eq!(parsed_v4.executed_blocks, vec![0x401050, 0x401080]);

    // 3. Zero basic blocks
    let empty_path = tmp.path().join("empty.drcov");
    let empty = make_binary_drcov(&[(0, 0x400000, 0x410000, "/bin/empty")], &[]);
    std::fs::write(&empty_path, empty).unwrap();
    let parsed_empty = load_trace(&empty_path, 0x400000, None).unwrap();
    assert!(parsed_empty.executed_blocks.is_empty());

    // 4. Truncated binary BB table -> Err
    let trunc_path = tmp.path().join("trunc.drcov");
    let mut trunc = Vec::new();
    trunc.extend_from_slice(b"DRCOV VERSION: 2\nModule Table: version 2, count 1\n");
    trunc.extend_from_slice(b" 0, 0x400000, 0x410000, 0x401000, /bin/x\nBB Table: 5 bbs\n");
    trunc.extend_from_slice(&[0u8; 8]);
    std::fs::write(&trunc_path, trunc).unwrap();
    assert!(load_trace(&trunc_path, 0x400000, None).unwrap_err().contains("truncated"));

    // 5. Unsupported version -> Err
    let bad_ver = tmp.path().join("v1.drcov");
    std::fs::write(&bad_ver, b"DRCOV VERSION: 1\n").unwrap();
    assert!(load_trace(&bad_ver, 0x400000, None).unwrap_err().contains("unsupported drcov version"));

    // 6. Unrecognized file format -> Err
    let bad_fmt = tmp.path().join("garbage.bin");
    std::fs::write(&bad_fmt, b"NOT A TRACE FILE").unwrap();
    assert!(load_trace(&bad_fmt, 0x400000, None).unwrap_err().contains("unrecognized trace format"));
}

#[test]
fn json_omitted_base_and_saved_path_safety() {
    let tmp = TempDir::new("json-edge");
    let rel_file = tmp.path().join("rel_and_abs.json");
    // Omitted `base`: `< 0x100000` treated as RVA when `image_base >= 0x400000`, `>= 0x100000` kept as-is.
    let json = r#"{
        "executed_blocks": ["0x1020", "0x401040"],
        "indirect_calls": [{"from": "0x1050", "to": "0x1200"}]
    }"#;
    std::fs::write(&rel_file, json).unwrap();

    let trace = load_trace(&rel_file, 0x400000, Some("demo")).unwrap();
    assert_eq!(trace.name, "rel_and_abs");
    assert_eq!(trace.module_name.as_deref(), Some("demo"));
    assert_eq!(trace.executed_blocks, vec![0x401020, 0x401040]);
    assert_eq!(trace.indirect_calls.len(), 1);
    assert_eq!(trace.indirect_calls[0].from_va, 0x401050);
    assert_eq!(trace.indirect_calls[0].to_va, 0x401200);
    assert_eq!(trace.indirect_calls[0].count, 1);

    // Direct file path works through load_saved_or_file even with project_dir = None.
    let via_direct = load_saved_or_file(rel_file.to_str().unwrap(), None, 0x400000, None).unwrap();
    assert_eq!(via_direct.executed_blocks, vec![0x401020, 0x401040]);

    // Missing trace and path traversal names fail cleanly.
    let proj_dir = tmp.path().join("proj.fdproj");
    std::fs::create_dir_all(proj_dir.join("traces")).unwrap();
    assert!(load_saved_or_file("../rel_and_abs", Some(&proj_dir), 0x400000, None).is_err());
    assert!(load_saved_or_file("does_not_exist", Some(&proj_dir), 0x400000, None).is_err());
}

#[test]
fn integration_compiled_c_dispatcher_diff_and_indirect() {
    let tmp = TempDir::new("c-dispatcher");
    let src_path = tmp.path().join("dispatcher.c");
    let bin_path = tmp.path().join("dispatcher");

    let c_src = r#"
#include <stdint.h>
#include <stdlib.h>

typedef int (*handler_fn)(int);

__attribute__((noinline))
int mode_a_worker(int x) {
    return (x * 3) + 7;
}

__attribute__((noinline))
int mode_b_secret(int x) {
    return (x ^ 0x5a) + 19;
}

__attribute__((noinline))
int mode_b_worker(int x) {
    if (x > 0) {
        return mode_b_secret(x) + 1;
    }
    return -1;
}

static handler_fn volatile g_table[2] = { mode_a_worker, mode_b_worker };

__attribute__((noinline))
int dispatch(int mode, int x) {
    handler_fn fn = g_table[mode & 1];
    return fn(x);
}

int main(int argc, char **argv) {
    int mode = (argc > 1) ? atoi(argv[1]) : 0;
    return dispatch(mode, 10) & 0x7f;
}
"#;
    std::fs::write(&src_path, c_src).unwrap();

    // Compile x86-64 ELF binary with gcc/cc.
    let status = Command::new("cc")
        .args(["-O0", "-fno-inline", "-no-pie", "-o"])
        .arg(&bin_path)
        .arg(&src_path)
        .status()
        .expect("invoke C compiler `cc`");
    assert!(status.success(), "C compilation failed: {status}");

    // Verify both runtime modes actually execute cleanly.
    let out_a = Command::new(&bin_path).arg("0").status().unwrap();
    let out_b = Command::new(&bin_path).arg("1").status().unwrap();
    assert_eq!(out_a.code(), Some((10 * 3 + 7) & 0x7f));
    assert_eq!(out_b.code(), Some((((10 ^ 0x5a) + 19) + 1) & 0x7f));

    // Open in fast-decomp Session.
    let session = fd_pipeline::open(&bin_path, &Options::default()).expect("open ELF in Session");
    let image_base = session.image().image_base();

    let fn_main = session.select(Selector::Name("main")).expect("find main");
    let fn_dispatch = session.select(Selector::Name("dispatch")).expect("find dispatch");
    let fn_a = session.select(Selector::Name("mode_a_worker")).expect("find mode_a_worker");
    let fn_b = session.select(Selector::Name("mode_b_worker")).expect("find mode_b_worker");
    let fn_b_secret = session.select(Selector::Name("mode_b_secret")).expect("find mode_b_secret");

    // Verify AddrIndex agrees with Session::select on every block start of these functions.
    let addr_idx = AddrIndex::build(&session);
    for fid in [fn_main, fn_dispatch, fn_a, fn_b, fn_b_secret] {
        for (start, _end) in session.program().function(fid).block_ranges() {
            assert_eq!(
                addr_idx.lookup(start.0),
                session.select(Selector::Address(Va(start.0))).ok(),
                "AddrIndex mismatch at {:#x}",
                start.0
            );
        }
    }

    // Locate the real indirect call instruction VA inside `dispatch`.
    let indirect_call_va = session
        .program()
        .function(fn_dispatch)
        .call_sites()
        .find(|&(_, direct_target)| direct_target.is_none())
        .map(|(va, _)| va.0)
        .expect("dispatch must contain an indirect call site");
    let va_mode_a = session.program().function(fn_a).entry().0;
    let va_mode_b = session.program().function(fn_b).entry().0;
    let va_dispatch = session.program().function(fn_dispatch).entry().0;

    let collect_blocks = |ids: &[fd_discover::FuncId]| -> Vec<u64> {
        let mut vas = Vec::new();
        for &id in ids {
            for (start, _end) in session.program().function(id).block_ranges() {
                vas.push(start.0);
            }
        }
        vas
    };

    // Build Mode A trace as a real binary drcov v2 file (simulating ASLR base 0x555555554000).
    let mode_a_vas = collect_blocks(&[fn_main, fn_dispatch, fn_a]);
    let drcov_bbs: Vec<(u32, u16, u16)> = mode_a_vas
        .iter()
        .map(|&va| ((va - image_base) as u32, 8, 0))
        .collect();
    let drcov_bytes = make_binary_drcov(
        &[(0, 0x5555_5555_4000, 0x5555_5555_9000, "/tmp/dispatcher")],
        &drcov_bbs,
    );
    let trace_a_path = tmp.path().join("mode_a.drcov");
    std::fs::write(&trace_a_path, drcov_bytes).unwrap();

    // Build Mode B trace as an agent-friendly JSON trace (simulating ASLR base 0x7f0000000000).
    let aslr_b: u64 = 0x7f00_0000_0000;
    let mode_b_vas = collect_blocks(&[fn_main, fn_dispatch, fn_b, fn_b_secret]);
    let blocks_json: Vec<String> = mode_b_vas
        .iter()
        .map(|&va| format!("\"{:#x}\"", (va - image_base) + aslr_b))
        .collect();
    let trace_b_json = format!(
        r#"{{
  "name": "mode_b",
  "module": "dispatcher",
  "base": "{aslr_b:#x}",
  "executed_blocks": [{}],
  "indirect_calls": [
    {{"from": "{:#x}", "to": "{:#x}", "count": 1}}
  ]
}}"#,
        blocks_json.join(", "),
        (indirect_call_va - image_base) + aslr_b,
        (va_mode_b - image_base) + aslr_b,
    );
    let trace_b_path = tmp.path().join("mode_b.json");
    std::fs::write(&trace_b_path, trace_b_json).unwrap();

    // Load both traces, attach an indirect edge to trace A as well, and import/persist into `.fdproj`.
    let proj_dir = fd_project::default_dir(&bin_path);
    let mut trace_a = load_trace(&trace_a_path, image_base, Some("dispatcher")).unwrap();
    trace_a.indirect_calls.push(IndirectCallEdge {
        from_va: indirect_call_va,
        to_va: va_mode_a,
        count: 1,
        from_func: None,
        to_func: None,
    });
    let mut trace_b = load_trace(&trace_b_path, image_base, Some("dispatcher")).unwrap();

    let import_a = import_trace(&session, &mut trace_a, Some(&proj_dir)).unwrap();
    let import_b = import_trace(&session, &mut trace_b, Some(&proj_dir)).unwrap();

    assert!(import_a.saved_path.is_some());
    assert!(import_b.saved_path.is_some());
    assert_eq!(import_a.mapped_functions, 3);
    assert_eq!(import_b.mapped_functions, 4);
    assert_eq!(import_b.indirect_calls, 1);
    pjson::parse(&import_a.to_json()).expect("TraceImportReport::to_json valid JSON");
    assert!(import_a.to_text().contains("mode_a"));

    // Reload persisted traces by name via `load_saved_or_file`.
    let reloaded_a = load_saved_or_file("mode_a", Some(&proj_dir), image_base, None).unwrap();
    let reloaded_b = load_saved_or_file("mode_b", Some(&proj_dir), image_base, None).unwrap();
    assert_eq!(reloaded_a, trace_a);
    assert_eq!(reloaded_b, trace_b);

    // Run differential coverage analysis.
    let diff = diff_traces(&session, &reloaded_a, &reloaded_b);

    let names_only_a: Vec<&str> = diff.only_in_a.iter().map(|f| f.name.as_str()).collect();
    let names_only_b: Vec<&str> = diff.only_in_b.iter().map(|f| f.name.as_str()).collect();
    let names_shared: Vec<&str> = diff.shared.iter().map(|f| f.name.as_str()).collect();

    assert_eq!(names_only_a, vec!["mode_a_worker"]);
    assert!(names_only_b.contains(&"mode_b_worker"), "only_in_b: {names_only_b:?}");
    assert!(names_only_b.contains(&"mode_b_secret"), "only_in_b: {names_only_b:?}");
    assert!(!names_only_b.contains(&"mode_a_worker"));
    assert!(names_shared.contains(&"main"), "shared: {names_shared:?}");
    assert!(names_shared.contains(&"dispatch"), "shared: {names_shared:?}");

    assert_eq!(diff.indirect_targets_a.len(), 1);
    assert_eq!(diff.indirect_targets_a[0].from_func.as_deref(), Some("dispatch"));
    assert_eq!(diff.indirect_targets_a[0].to_func.as_deref(), Some("mode_a_worker"));

    assert_eq!(diff.indirect_targets_b.len(), 1);
    assert_eq!(diff.indirect_targets_b[0].from_func.as_deref(), Some("dispatch"));
    assert_eq!(diff.indirect_targets_b[0].to_func.as_deref(), Some("mode_b_worker"));

    // Validate TraceDiffReport JSON and text output.
    let diff_json = diff.to_json();
    pjson::parse(&diff_json).expect("TraceDiffReport::to_json valid JSON");
    assert!(diff_json.contains("mode_b_secret"));
    assert!(diff_json.contains("mode_b_worker"));
    let diff_text = diff.to_text();
    assert!(diff_text.contains("Only in B"));
    assert!(diff_text.contains("mode_b_worker"));

    // Decompile `dispatch` with and without `--addresses` and verify `annotate_c_text`.
    let mut worker = session.new_worker();
    let opts_with_addrs = FuncOptions {
        text: TextOptions { addresses: true, ..TextOptions::default() },
        ..FuncOptions::default()
    };
    let c_addrs = session.decompile_one(fn_dispatch, &mut worker, &opts_with_addrs).text.to_string();
    let overlaid_addrs = annotate_c_text(&c_addrs, va_dispatch, &reloaded_a, Some(&reloaded_b));
    assert!(
        overlaid_addrs.starts_with("/* trace: hit in A"),
        "expected trace header on decompiled C:\n{overlaid_addrs}"
    );
    assert!(
        overlaid_addrs.contains("mode_a_worker") && overlaid_addrs.contains("mode_b_worker"),
        "expected resolved indirect targets on decompiled C:\n{overlaid_addrs}"
    );

    let opts_no_addrs = FuncOptions {
        text: TextOptions { addresses: false, ..TextOptions::default() },
        ..FuncOptions::default()
    };
    let c_plain = session.decompile_one(fn_dispatch, &mut worker, &opts_no_addrs).text.to_string();
    let overlaid_plain = annotate_c_text(&c_plain, va_dispatch, &reloaded_a, Some(&reloaded_b));
    assert!(
        overlaid_plain.contains("observed indirect calls:")
            && overlaid_plain.contains("mode_b_worker"),
        "expected top-of-function indirect fallback when --addresses is off:\n{overlaid_plain}"
    );

    // Also verify `mode_b_worker` (multi-block function only hit in B) shows `NOT hit in A, hit in B (N blocks)`.
    let c_mode_b = session.decompile_one(fn_b, &mut worker, &opts_no_addrs).text.to_string();
    let overlaid_b = annotate_c_text(&c_mode_b, va_mode_b, &reloaded_a, Some(&reloaded_b));
    assert!(
        overlaid_b.starts_with("/* trace: NOT hit in A, hit in B ("),
        "expected NOT-hit-in-A / hit-in-B header on mode_b_worker:\n{overlaid_b}"
    );
    assert!(
        overlaid_b.contains("blocks) */"),
        "expected multi-block count via pipeline header span on mode_b_worker:\n{overlaid_b}"
    );
}
