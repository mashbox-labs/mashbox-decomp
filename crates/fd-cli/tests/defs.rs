//! End-to-end integration tests for C register/constant header ingestion (`annotate defs`,
//! `defs`, `serve` `import_defs` / `defs`) and inline `/* NAME */` emitter annotations.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use fd_pipeline::fd_project::json::{self as pjson, Json};

const DRIVER_FIXTURE_C: &str = r#"
#include <stdint.h>

__attribute__((noinline))
uint32_t nv_probe_regs(volatile uint8_t *bar0, uint32_t cmd) {
    uint32_t boot = *(volatile uint32_t *)(bar0 + 0x10200c);
    uint32_t pbus = *(volatile uint32_t *)(bar0 + 0x188040);
    if (cmd == 0xc020462aU) {
        return (boot ^ pbus) | 0x00010100U;
    }
    if (cmd == 0) {
        return boot + 1;
    }
    return pbus + 7;
}

int main(int argc, char **argv) {
    volatile uint8_t buf[16] = {0};
    return (int)nv_probe_regs(buf, (uint32_t)argc + (uint32_t)(uintptr_t)argv);
}
"#;

const REG_HEADER: &str = r#"
/* Sample GPU register definitions */
#define NV_ZERO              0
#define NV_ONE               1
#define NV_SMALL_SEVEN       7
#define NV_PMC_BASE          0x00102000U
#define NV_PMC_BOOT_0        (NV_PMC_BASE + 0x0c) /* R--4R */
#define NV_PBUS_BASE         0x00188000UL
#define NV_PBUS_PCI_NV_0     (NV_PBUS_BASE + 0x40)
#define NV_PBUS_ALIAS        0x00188040
#define NV_IRQ_ENABLE        ((1U << 16) | (1U << 8))
#define NV_ESC_RM_ALLOC      0xc020462aU
#define NV_IGNORED_FUNC(x)   ((x) + 0x10200c)
"#;

fn scratch(name: &str) -> PathBuf {
    let dir = fd_testkit::cc::scratch_dir().join("fd-cli-defs").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn compile_fixture(dir: &Path) -> Option<PathBuf> {
    if !fd_testkit::cc::cc_available() {
        eprintln!("skipped: no host cc");
        return None;
    }
    let built = fd_testkit::cc::compile_c(DRIVER_FIXTURE_C, &["-O2"]).expect("compile fixture");
    let out = dir.join("drv_sim");
    std::fs::copy(built, &out).expect("copy");
    Some(out)
}

fn run(dir: &Path, args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_fast-decomp"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("run fast-decomp");
    assert!(
        out.status.success(),
        "{args:?} failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("UTF-8")
}

struct Client {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Client {
    fn start(dir: &Path, args: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_fast-decomp"))
            .current_dir(dir)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn serve");
        let input = child.stdin.take().expect("stdin");
        let output = BufReader::new(child.stdout.take().expect("stdout"));
        Self { child, input, output }
    }

    fn ok(&mut self, req: &str) -> Json {
        writeln!(self.input, "{req}").expect("write");
        self.input.flush().expect("flush");
        let mut line = String::new();
        self.output.read_line(&mut line).expect("read");
        let reply = pjson::parse(&line).expect("json");
        assert_eq!(reply.get("ok"), Some(&Json::Bool(true)), "{req} -> {line}");
        reply.get("result").cloned().expect("result")
    }

    fn finish(mut self) {
        drop(self.input);
        let st = self.child.wait().expect("wait");
        assert!(st.success());
    }
}

#[test]
fn cli_import_defs_annotates_decompiled_c_and_passes_selfcheck() {
    let dir = scratch("cli");
    if compile_fixture(&dir).is_none() {
        return;
    }
    let header_path = dir.join("nv_regs.h");
    std::fs::write(&header_path, REG_HEADER).expect("write header");

    run(&dir, &["project", "init", "drv_sim"]);
    let imp = run(
        &dir,
        &[
            "annotate",
            "drv_sim",
            "defs",
            "--header",
            header_path.to_str().unwrap(),
            "--group",
            "nv_pmc",
            "--json",
        ],
    );
    assert!(imp.contains("\"skipped_function_like\": 1"), "{imp}");
    assert!(imp.contains("\"skipped_small\": 3"), "{imp}");

    // Query defs by name and value via CLI.
    let by_val = run(&dir, &["defs", "drv_sim", "--value", "0x10200c", "--json"]);
    assert!(by_val.contains("NV_PMC_BOOT_0"), "{by_val}");
    let by_name = run(&dir, &["defs", "drv_sim", "--name", "alloc"]);
    assert!(by_name.contains("NV_ESC_RM_ALLOC") && by_name.contains("0xc020462a"), "{by_name}");

    // Decompile: register offsets and IOCTL code appear annotated inline, small constants do not.
    let decomp = run(&dir, &["decompile", "drv_sim", "--function", "nv_probe_regs"]);
    assert!(decomp.contains("0x10200c /* NV_PMC_BOOT_0 */"), "{decomp}");
    assert!(decomp.contains("0x188040 /* NV_PBUS_ALIAS | NV_PBUS_PCI_NV_0 */"), "{decomp}");
    assert!(decomp.contains("0xc020462a /* NV_ESC_RM_ALLOC */"), "{decomp}");
    assert!(decomp.contains("0x10100 /* NV_IRQ_ENABLE */"), "{decomp}");
    assert!(
        !decomp.contains("NV_ZERO") && !decomp.contains("NV_ONE") && !decomp.contains("NV_SMALL_SEVEN"),
        "{decomp}"
    );

    // Selfcheck must still pass with loaded defs!
    let check = run(&dir, &["selfcheck", "drv_sim", "--jobs", "2"]);
    assert!(check.contains("PASS"), "{check}");
}

#[test]
fn serve_import_defs_reloads_and_tracks_changes_since() {
    let dir = scratch("serve");
    if compile_fixture(&dir).is_none() {
        return;
    }
    run(&dir, &["project", "init", "drv_sim"]);
    let mut c = Client::start(&dir, &["serve", "drv_sim", "--jobs", "2"]);

    let before = c.ok(r#"{"op":"decompile","function":"nv_probe_regs"}"#);
    let before_text = before.get("text").and_then(Json::as_str).unwrap().to_string();
    assert!(!before_text.contains("NV_PMC_BOOT_0"), "{before_text}");

    let tok0 = c.ok(r#"{"op":"info"}"#).get("token").and_then(Json::as_u64).unwrap();

    // Import via inline header_text with prefix filter.
    let mut header_json = String::new();
    pjson::push_quoted(&mut header_json, REG_HEADER);
    let imp =
        c.ok(&format!(r#"{{"op":"import_defs","header_text":{header_json},"prefix":"NV_","group":"nv"}}"#));
    assert!(imp.get("written").and_then(Json::as_u64).is_some_and(|w| w >= 5));

    // Query defs via serve.
    let defs = c.ok(r#"{"op":"defs","value":"0x10200c"}"#);
    assert_eq!(defs.get("total").and_then(Json::as_u64), Some(1));

    // changes_since reports nv_probe_regs!
    let changed = c.ok(&format!(r#"{{"op":"changes_since","token":{tok0}}}"#));
    let Some(Json::Array(funcs)) = changed.get("functions") else { panic!("no functions") };
    assert!(
        funcs.iter().any(|f| f.get("name").and_then(Json::as_str) == Some("nv_probe_regs")),
        "{changed:?}"
    );

    // Re-decompile shows inline register annotations.
    let after = c.ok(r#"{"op":"decompile","function":"nv_probe_regs"}"#);
    let after_text = after.get("text").and_then(Json::as_str).unwrap();
    assert!(after_text.contains("0x10200c /* NV_PMC_BOOT_0 */"), "{after_text}");
    assert!(after_text.contains("0xc020462a /* NV_ESC_RM_ALLOC */"), "{after_text}");

    // Export matches session text byte-for-byte.
    let export_dir = dir.join("exp");
    run(&dir, &["export", "drv_sim", "--out", export_dir.to_str().unwrap(), "--name", "nv_probe_regs"]);
    let index = std::fs::read_to_string(export_dir.join("index.tsv")).expect("index");
    let rel = index
        .lines()
        .skip(1)
        .find(|l| l.contains("nv_probe_regs"))
        .and_then(|l| l.split('\t').nth(4))
        .expect("row");
    let exported = std::fs::read_to_string(export_dir.join(rel)).expect("exported file");
    assert_eq!(after_text, exported);

    c.finish();
}
