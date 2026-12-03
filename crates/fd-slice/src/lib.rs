//! Static SSA backward/forward slicing and inter-procedural dataflow analysis.

mod dataflow;
mod ir_util;
mod slice;

use std::fmt::Write as _;

use fd_discover::FuncId;
use fd_pipeline::{IrStage, JsonWriter, Session, Worker};

/// Direction / mode of a slice or dataflow analysis.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SliceDirection {
    Backward,
    Forward,
    Dataflow,
}

/// Configuration for intra-procedural slicing and inter-procedural dataflow tracing.
#[derive(Clone, Debug)]
pub struct SliceOptions {
    pub direction: SliceDirection,
    /// Variable/register/value substring or call name to anchor backward/forward slice (e.g. "v12", "rdi", "memcpy").
    pub target_var: Option<String>,
    /// Optional machine VA of a specific instruction to anchor slice.
    pub target_inst_va: Option<u64>,
    /// Explicit source function/symbol names (overrides/extends profile).
    pub sources: Vec<String>,
    /// Explicit sink function/symbol names (overrides/extends profile).
    pub sinks: Vec<String>,
    /// Built-in profile: "io-memory", "command-exec", "config-flow".
    pub profile: Option<String>,
    /// Max inter-procedural call-graph hops (default 4).
    pub max_depth: usize,
    /// Max paths/nodes to emit (default 40).
    pub max_paths: usize,
}

impl Default for SliceOptions {
    fn default() -> Self {
        SliceOptions {
            direction: SliceDirection::Backward,
            target_var: None,
            target_inst_va: None,
            sources: Vec::new(),
            sinks: Vec::new(),
            profile: None,
            max_depth: 4,
            max_paths: 40,
        }
    }
}

/// One instruction included in a program slice or dataflow step trace.
#[derive(Clone, Debug)]
pub struct SliceNode {
    pub block_id: usize,
    pub inst_index: usize,
    pub va: Option<u64>,
    pub role: String, // "anchor", "source", "transform", "guard", "sink", "stmt"
    pub text: String,
}

/// One traced source-to-sink dataflow path and its dominating guard predicates.
#[derive(Clone, Debug)]
pub struct DataflowPath {
    pub function_name: String,
    pub function_va: u64,
    pub source: String,
    pub sink: String,
    pub call_chain: Vec<String>,
    pub guards: Vec<String>, // dominating comparisons / branch predicates along the path
    pub guarded: bool,       // true if a dominating bounds/range/null comparison guards the sink block
    pub confidence: String,  // "proven" (direct SSA def-use) or "likely" (stack/memory alias or call-graph propagation)
    pub steps: Vec<SliceNode>,
}

/// Structured output of `slice_function` or `trace_dataflow`.
#[derive(Clone, Debug)]
pub struct SliceReport {
    pub mode: String, // "backward", "forward", "dataflow"
    pub function_name: Option<String>,
    pub function_va: Option<u64>,
    pub profile: Option<String>,
    pub slice_nodes: Vec<SliceNode>,
    pub dataflow_paths: Vec<DataflowPath>,
    pub summary: String,
}

impl SliceReport {
    /// Serializes this report as formatted JSON via `fd_pipeline::JsonWriter`.
    pub fn to_json(&self) -> String {
        let mut w = JsonWriter::new();
        w.begin_object();
        w.str_field("mode", &self.mode);
        match &self.function_name {
            Some(name) => w.str_field("function_name", name),
            None => w.null_field("function_name"),
        }
        match self.function_va {
            Some(va) => w.u64_field("function_va", va),
            None => w.null_field("function_va"),
        }
        match &self.profile {
            Some(prof) => w.str_field("profile", prof),
            None => w.null_field("profile"),
        }
        w.str_field("summary", &self.summary);

        w.array_field("slice_nodes");
        for node in &self.slice_nodes {
            write_slice_node_json(&mut w, node);
        }
        w.end_array();

        w.array_field("dataflow_paths");
        for path in &self.dataflow_paths {
            w.begin_object();
            w.str_field("function_name", &path.function_name);
            w.u64_field("function_va", path.function_va);
            w.str_field("source", &path.source);
            w.str_field("sink", &path.sink);
            w.array_field("call_chain");
            for callee in &path.call_chain {
                w.str_element(callee);
            }
            w.end_array();
            w.array_field("guards");
            for guard in &path.guards {
                w.str_element(guard);
            }
            w.end_array();
            w.bool_field("guarded", path.guarded);
            w.str_field("confidence", &path.confidence);
            w.array_field("steps");
            for step in &path.steps {
                write_slice_node_json(&mut w, step);
            }
            w.end_array();
            w.end_object();
        }
        w.end_array();

        w.end_object();
        w.finish()
    }

    /// Formats this report as concise, human-readable text.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "{}", self.summary);

        if !self.slice_nodes.is_empty() {
            for node in &self.slice_nodes {
                let va_str = node
                    .va
                    .map_or_else(|| "synthetic".to_string(), |va| format!("{va:#x}"));
                let _ = writeln!(
                    out,
                    "  [b{}:#{} @{} {:<9}] {}",
                    node.block_id, node.inst_index, va_str, node.role, node.text
                );
            }
        }

        if !self.dataflow_paths.is_empty() {
            for (idx, path) in self.dataflow_paths.iter().enumerate() {
                let status = if path.guarded { "GUARDED" } else { "UNGUARDED" };
                let _ = writeln!(
                    out,
                    "  Path #{}: {} ({:#x}) | {} -> {} | {} | confidence={}",
                    idx + 1,
                    path.function_name,
                    path.function_va,
                    path.source,
                    path.sink,
                    status,
                    path.confidence
                );
                let _ = writeln!(out, "    chain: {}", path.call_chain.join(" -> "));
                if !path.guards.is_empty() {
                    let _ = writeln!(out, "    guards: {}", path.guards.join("; "));
                }
                for step in &path.steps {
                    let va_str = step
                        .va
                        .map_or_else(|| "synthetic".to_string(), |va| format!("{va:#x}"));
                    let _ = writeln!(
                        out,
                        "      [b{}:#{} @{} {:<9}] {}",
                        step.block_id, step.inst_index, va_str, step.role, step.text
                    );
                }
            }
        }

        out
    }
}

fn write_slice_node_json(w: &mut JsonWriter, node: &SliceNode) {
    w.begin_object();
    w.u64_field("block_id", node.block_id as u64);
    w.u64_field("inst_index", node.inst_index as u64);
    match node.va {
        Some(va) => w.u64_field("va", va),
        None => w.null_field("va"),
    }
    w.str_field("role", &node.role);
    w.str_field("text", &node.text);
    w.end_object();
}

/// Performs intra-procedural backward or forward SSA slicing on function `id`.
/// If `opts.direction == SliceDirection::Dataflow`, runs rooted dataflow tracing starting at `id`.
pub fn slice_function(
    session: &Session,
    id: FuncId,
    worker: &mut Worker,
    opts: &SliceOptions,
) -> Result<SliceReport, String> {
    if opts.direction == SliceDirection::Dataflow {
        return trace_dataflow(session, Some(id), opts);
    }

    let func_name = session.names().function(id).to_string();
    let func_va = session.program().function(id).entry().0;

    // Prefer `IrStage::Analyzed` (clean call snapshots and promoted scalar slots), falling back to `Optimized`.
    let func = match session.lift_ir(id, IrStage::Analyzed, worker) {
        Ok(f) => f,
        Err(_) => session.lift_ir(id, IrStage::Optimized, worker)?,
    };

    slice::slice_ir(Some(session), func, func_name, func_va, opts)
}

/// Traces inter-procedural source-to-sink dataflow paths and checks dominating bounds/null guards.
pub fn trace_dataflow(
    session: &Session,
    root: Option<FuncId>,
    opts: &SliceOptions,
) -> Result<SliceReport, String> {
    dataflow::run_trace_dataflow(session, root, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fd_core::Va;
    use fd_ir::{Builder, Form, Function, IntCC, RegId, SiteData, Ty, test_isa};

    fn make_guarded_synthetic_func() -> Function {
        let isa = &test_isa::ISA;
        let mut func = Function::new(isa);
        func.form = Form::Ssa;
        func.va = Va(0x401000);

        let r0 = RegId(0);
        let r1 = RegId(1);
        let r2 = RegId(2);
        let sp = isa.reg_by_name("sp").unwrap_or(RegId(3));

        let mut b = Builder::new(&mut func);
        let entry = b.new_block();
        let err_blk = b.new_block();
        let ok_blk = b.new_block();

        // Entry: store r0 to [sp - 16], compare r1 > 256, branch to err_blk or ok_blk.
        b.switch_to(entry);
        b.set_va(Va(0x401000));
        let v_r0 = b.entry_reg(r0);
        let v_r1 = b.entry_reg(r1);
        let v_r2 = b.entry_reg(r2);
        let v_sp = b.entry_reg(sp);
        let off = b.iconst(Ty::I64, 16);
        let slot_addr = b.sub(v_sp, off);
        b.set_va(Va(0x401008));
        b.store(slot_addr, v_r0);

        b.set_va(Va(0x401010));
        let limit = b.iconst(Ty::I64, 256);
        let cmp = b.icmp(IntCC::Ugt, v_r1, limit);
        b.set_va(Va(0x401018));
        let e_err = b.func_mut().new_edge(err_blk, 0, &[]);
        let _e_ok = b.func_mut().new_edge(ok_blk, 0, &[]);
        b.emit(Function::branch_data(cmp, e_err));

        // err_blk: return -1
        b.switch_to(err_blk);
        b.set_va(Va(0x401020));
        let neg1 = b.iconst(Ty::I64, u64::MAX);
        let err_site = b.func_mut().new_site(SiteData::exit(None), &[r0]);
        let err_ret = b.func_mut().variadic(fd_ir::Op::Return, fd_ir::Sub::NONE, Ty::VOID, &[], &[neg1], err_site.as_u32());
        b.emit(err_ret);

        // ok_blk: reload [sp - 16], add r1, return
        b.switch_to(ok_blk);
        b.set_va(Va(0x401030));
        let off2 = b.iconst(Ty::I64, 16);
        let slot_addr2 = b.sub(v_sp, off2);
        let loaded = b.load(Ty::I64, slot_addr2);
        b.set_va(Va(0x401038));
        let sum = b.add(loaded, v_r1);
        let _unused = b.add(v_r2, off2);
        b.set_va(Va(0x401040));
        let ok_site = b.func_mut().new_site(SiteData::exit(None), &[r0]);
        let ok_ret = b.func_mut().variadic(fd_ir::Op::Return, fd_ir::Sub::NONE, Ty::VOID, &[], &[sum], ok_site.as_u32());
        b.emit(ok_ret);

        func
    }

    #[test]
    fn unit_backward_slice_includes_stack_alias_and_guard() {
        let func = make_guarded_synthetic_func();
        let opts = SliceOptions {
            direction: SliceDirection::Backward,
            target_inst_va: Some(0x401040),
            ..SliceOptions::default()
        };
        let report = slice::slice_ir(None, &func, "test_fn".to_string(), 0x401000, &opts).unwrap();
        assert_eq!(report.mode, "backward");
        assert!(report.slice_nodes.iter().any(|n| n.role == "anchor" && n.va == Some(0x401040)));
        // Must include dominating guard comparison and branch.
        assert!(
            report.slice_nodes.iter().any(|n| n.role == "guard" && n.text.contains("cmp ugt")),
            "expected guard comparison in slice nodes: {:?}",
            report.slice_nodes
        );
        // Must traverse stack alias store -> load back to entryreg r0.
        assert!(
            report.slice_nodes.iter().any(|n| n.text.contains("store")),
            "expected stack store in backward slice: {:?}",
            report.slice_nodes
        );
        assert!(
            report.slice_nodes.iter().any(|n| n.text.contains("entryreg r0")),
            "expected entryreg r0 via stack alias: {:?}",
            report.slice_nodes
        );
        // Must NOT include unrelated r2 computation.
        assert!(
            !report.slice_nodes.iter().any(|n| n.text.contains("entryreg r2")),
            "unrelated r2 should not be in backward slice: {:?}",
            report.slice_nodes
        );
    }

    #[test]
    fn unit_forward_slice_follows_stack_alias_and_branch() {
        let func = make_guarded_synthetic_func();
        let opts = SliceOptions {
            direction: SliceDirection::Forward,
            target_var: Some("r0".to_string()),
            ..SliceOptions::default()
        };
        let report = slice::slice_ir(None, &func, "test_fn".to_string(), 0x401000, &opts).unwrap();
        assert_eq!(report.mode, "forward");
        assert!(report.slice_nodes.iter().any(|n| n.role == "anchor" && n.text.contains("entryreg r0")));
        assert!(report.slice_nodes.iter().any(|n| n.text.contains("store")));
        assert!(report.slice_nodes.iter().any(|n| n.text.contains("load")));
        assert!(report.slice_nodes.iter().any(|n| n.text.contains("add")));
        assert!(report.slice_nodes.iter().any(|n| n.role == "sink" && n.text.contains("return")));
    }

    #[test]
    fn unit_gating_branches_ignore_non_gating_diamond() {
        let isa = &test_isa::ISA;
        let mut func = Function::new(isa);
        func.form = Form::Ssa;
        let r0 = RegId(0);
        let r1 = RegId(1);

        let mut b = Builder::new(&mut func);
        let entry = b.new_block();
        let left = b.new_block();
        let right = b.new_block();
        let merge = b.new_block();
        let err = b.new_block();
        let sink = b.new_block();

        b.switch_to(entry);
        let v0 = b.entry_reg(r0);
        let v1 = b.entry_reg(r1);
        let zero = b.iconst(Ty::I64, 0);
        let c_diamond = b.icmp(IntCC::Eq, v0, zero);
        let e_l = b.func_mut().new_edge(left, 0, &[]);
        let _e_r = b.func_mut().new_edge(right, 0, &[]);
        b.emit(Function::branch_data(c_diamond, e_l));

        b.switch_to(left);
        let e_lm = b.func_mut().new_edge(merge, 0, &[]);
        b.emit(Function::jump_data(e_lm));

        b.switch_to(right);
        let e_rm = b.func_mut().new_edge(merge, 0, &[]);
        b.emit(Function::jump_data(e_rm));

        b.switch_to(merge);
        let bound = b.iconst(Ty::I64, 128);
        let c_guard = b.icmp(IntCC::Ugt, v1, bound);
        let e_err = b.func_mut().new_edge(err, 0, &[]);
        let _e_sink = b.func_mut().new_edge(sink, 0, &[]);
        b.emit(Function::branch_data(c_guard, e_err));

        b.switch_to(err);
        let s1 = b.func_mut().new_site(SiteData::exit(None), &[]);
        let r_err = b.func_mut().variadic(fd_ir::Op::Return, fd_ir::Sub::NONE, Ty::VOID, &[], &[], s1.as_u32());
        b.emit(r_err);

        b.switch_to(sink);
        let s2 = b.func_mut().new_site(SiteData::exit(None), &[]);
        let r_sink = b.func_mut().variadic(fd_ir::Op::Return, fd_ir::Sub::NONE, Ty::VOID, &[], &[], s2.as_u32());
        b.emit(r_sink);

        let abi = ir_util::AbiInfo::from_func(&func);
        let idx = ir_util::FuncIndex::build(&func, &abi);
        let gates = ir_util::find_gating_branches(&func, &idx.cfg, &idx.dom, sink);
        assert_eq!(gates.len(), 1, "only the merge guard should gate sink, not the earlier diamond");
        assert_eq!(gates[0].branch_block, merge);
        assert_eq!(gates[0].takes_true, Some(false));
        let pred = ir_util::format_guard_predicate(&func, &gates[0]);
        assert!(pred.contains("cmp ule") && pred.contains("0x80"), "unexpected predicate: {pred}");
    }

    #[test]
    fn unit_symbol_normalization_and_matching() {
        assert_eq!(ir_util::normalize_symbol_name("memcpy@plt"), "memcpy");
        assert_eq!(ir_util::normalize_symbol_name("__memcpy_chk"), "memcpy");
        assert_eq!(ir_util::normalize_symbol_name("_memcpy"), "memcpy");
        assert_eq!(ir_util::normalize_symbol_name("read@GLIBC_2.2.5"), "read");
        assert_eq!(ir_util::normalize_symbol_name("__isoc99_scanf"), "scanf");
        assert_eq!(ir_util::normalize_symbol_name("__imp_CreateProcessA"), "createprocessa");
        assert!(ir_util::symbol_matches("__memcpy_chk@plt", "memcpy"));
        assert!(ir_util::symbol_matches("CreateProcessA", "CreateProcessA"));
    }

    #[test]
    fn unit_json_and_text_output() {
        let report = SliceReport {
            mode: "dataflow".to_string(),
            function_name: Some("parse_guarded".to_string()),
            function_va: Some(0x401200),
            profile: Some("io-memory".to_string()),
            slice_nodes: vec![SliceNode {
                block_id: 0,
                inst_index: 3,
                va: Some(0x401210),
                role: "guard".to_string(),
                text: "v4:i1 = cmp ule v2, 0x100".to_string(),
            }],
            dataflow_paths: vec![DataflowPath {
                function_name: "parse_guarded".to_string(),
                function_va: 0x401200,
                source: "read".to_string(),
                sink: "memcpy".to_string(),
                call_chain: vec!["parse_guarded".to_string(), "memcpy".to_string()],
                guards: vec!["cmp ule v2, 0x100".to_string()],
                guarded: true,
                confidence: "proven".to_string(),
                steps: vec![SliceNode {
                    block_id: 1,
                    inst_index: 0,
                    va: Some(0x401220),
                    role: "sink".to_string(),
                    text: "call memcpy(rdi=v5, rsi=v6, rdx=v2)".to_string(),
                }],
            }],
            summary: "dataflow (io-memory): 1 path(s) found (1 guarded, 0 unguarded)".to_string(),
        };

        let json = report.to_json();
        assert!(json.starts_with('{') && json.trim_end().ends_with('}'));
        assert!(json.contains("\"mode\": \"dataflow\""));
        assert!(json.contains("\"guarded\": true"));
        assert!(json.contains("\"cmp ule v2, 0x100\""));
        assert!(json.contains("\"confidence\": \"proven\""));
        // Verify balanced braces/brackets outside string literals.
        let mut depth_obj = 0i32;
        let mut depth_arr = 0i32;
        let mut in_str = false;
        let mut esc = false;
        for ch in json.chars() {
            if in_str {
                if esc {
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    in_str = false;
                }
            } else {
                match ch {
                    '"' => in_str = true,
                    '{' => depth_obj += 1,
                    '}' => depth_obj -= 1,
                    '[' => depth_arr += 1,
                    ']' => depth_arr -= 1,
                    _ => {}
                }
            }
        }
        assert!(!in_str && depth_obj == 0 && depth_arr == 0, "unbalanced JSON:\n{json}");

        let text = report.to_text();
        assert!(text.contains("GUARDED"));
        assert!(text.contains("parse_guarded -> memcpy"));
        assert!(text.contains("cmp ule v2, 0x100"));
    }

    #[test]
    fn unit_profile_validation_and_defaults() {
        let opts = SliceOptions::default();
        assert_eq!(opts.direction, SliceDirection::Backward);
        assert_eq!(opts.max_depth, 4);
        assert_eq!(opts.max_paths, 40);
        assert!(opts.target_var.is_none());
        assert!(opts.target_inst_va.is_none());
        assert!(opts.sources.is_empty());
        assert!(opts.sinks.is_empty());
        assert!(opts.profile.is_none());
    }

    #[test]
    fn integration_gcc_o1_dataflow_and_slicing() {
        use std::process::Command;
        use std::time::Instant;

        let dir = std::env::temp_dir().join(format!("fd-slice-it-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let src_path = dir.join("fixture.c");
        let bin_path = dir.join("fixture.elf");

        let c_src = r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

__attribute__((noinline))
int parse_unguarded(int fd, char *out) {
    char tmp[512];
    char dst[256];
    ssize_t n = read(fd, tmp, sizeof(tmp));
    memcpy(dst, tmp, (size_t)n);
    out[0] = dst[0];
    return (int)n;
}

__attribute__((noinline))
int parse_guarded(int fd, char *out) {
    char tmp[512];
    char dst[256];
    ssize_t n = read(fd, tmp, sizeof(tmp));
    if ((size_t)n > 256) {
        return -1;
    }
    memcpy(dst, tmp, (size_t)n);
    out[0] = dst[0];
    return (int)n;
}

__attribute__((noinline))
int run_env_cmd(void) {
    char *cmd = getenv("RUN_CMD");
    if (!cmd) {
        return -1;
    }
    return system(cmd);
}

__attribute__((noinline))
int format_env_cmd(void) {
    char buf[256];
    char *user = getenv("USER_ARG");
    snprintf(buf, sizeof(buf), "echo %s", user);
    return system(buf);
}

__attribute__((noinline))
void *config_alloc(void) {
    char *val = getenv("BUF_SIZE");
    long sz = strtol(val, NULL, 10);
    if (sz <= 0 || sz > 4096) {
        return NULL;
    }
    return malloc((size_t)sz);
}

__attribute__((noinline))
char *fetch_env_helper(void) {
    return getenv("HELPER_CMD");
}

__attribute__((noinline))
int run_helper_cmd(void) {
    char *c = fetch_env_helper();
    return system(c);
}

__attribute__((noinline))
int copy_helper(const char *src, size_t len, char *out) {
    char local[128];
    memcpy(local, src, len);
    out[0] = local[0];
    return (int)len;
}

__attribute__((noinline))
int interproc_entry(int fd, char *out) {
    char tmp[512];
    ssize_t n = read(fd, tmp, sizeof(tmp));
    return copy_helper(tmp, (size_t)n, out);
}

int main(int argc, char **argv) {
    char out[4] = {0};
    int a = parse_unguarded(argc, out);
    int b = parse_guarded(argc, out);
    int c = run_env_cmd();
    int d = format_env_cmd();
    void *p = config_alloc();
    int e = run_helper_cmd();
    int f = interproc_entry(argc, out);
    free(p);
    return a + b + c + d + e + f + (argv ? 0 : 1);
}
"#;
        std::fs::write(&src_path, c_src).expect("write fixture.c");

        let status = Command::new("gcc")
            .args(["-O1", "-U_FORTIFY_SOURCE", "-fno-inline", "-fno-stack-protector", "-o"])
            .arg(&bin_path)
            .arg(&src_path)
            .status()
            .expect("invoke gcc");
        assert!(status.success(), "gcc failed to compile fixture.c");

        let t0 = Instant::now();
        let session = fd_pipeline::open(&bin_path, &fd_pipeline::Options::default())
            .expect("open compiled ELF fixture");
        let open_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 0. Unknown profile must return an error.
        let bad_opts = SliceOptions {
            direction: SliceDirection::Dataflow,
            profile: Some("no-such-profile".to_string()),
            ..SliceOptions::default()
        };
        assert!(trace_dataflow(&session, None, &bad_opts).is_err());

        // 1. Dataflow on `parse_unguarded` -> must find path with guarded == false, confidence == proven.
        let unguarded_id = session
            .select(fd_pipeline::Selector::Name("parse_unguarded"))
            .expect("find parse_unguarded");
        let df_opts = SliceOptions {
            direction: SliceDirection::Dataflow,
            profile: Some("io-memory".to_string()),
            ..SliceOptions::default()
        };
        let t1 = Instant::now();
        let unguarded_rep = trace_dataflow(&session, Some(unguarded_id), &df_opts).expect("trace parse_unguarded");
        let unguarded_ms = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[M] parse_unguarded ({unguarded_ms:.2}ms):\n{}", unguarded_rep.to_text());
        assert!(
            unguarded_rep.dataflow_paths.iter().any(|p| p.function_name == "parse_unguarded"
                && p.sink.contains("memcpy")
                && !p.guarded
                && p.confidence == "proven"),
            "expected proven unguarded read->memcpy path in parse_unguarded, got: {:?}",
            unguarded_rep.dataflow_paths
        );

        // 2. Dataflow on `parse_guarded` -> must find path with guarded == true, non-empty guards, confidence == proven.
        let guarded_id = session
            .select(fd_pipeline::Selector::Name("parse_guarded"))
            .expect("find parse_guarded");
        let t2 = Instant::now();
        let guarded_rep = trace_dataflow(&session, Some(guarded_id), &df_opts).expect("trace parse_guarded");
        let guarded_ms = t2.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[M] parse_guarded ({guarded_ms:.2}ms):\n{}", guarded_rep.to_text());
        assert!(
            guarded_rep.dataflow_paths.iter().any(|p| p.function_name == "parse_guarded"
                && p.sink.contains("memcpy")
                && p.guarded
                && !p.guards.is_empty()
                && p.confidence == "proven"),
            "expected proven guarded read->memcpy path with guards in parse_guarded, got: {:?}",
            guarded_rep.dataflow_paths
        );

        // 3. Whole-binary dataflow scan (root = None) finds unguarded, guarded, and inter-procedural paths.
        let t3 = Instant::now();
        let whole_rep = trace_dataflow(&session, None, &df_opts).expect("whole-binary trace");
        let whole_ms = t3.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[M] whole-binary io-memory ({whole_ms:.2}ms):\n{}", whole_rep.to_text());
        assert!(whole_rep.dataflow_paths.iter().any(|p| p.function_name == "parse_unguarded" && !p.guarded));
        assert!(whole_rep.dataflow_paths.iter().any(|p| p.function_name == "parse_guarded" && p.guarded));
        assert!(
            whole_rep.dataflow_paths.iter().any(|p| p.function_name == "interproc_entry"
                && p.call_chain.len() >= 3
                && p.sink.contains("memcpy")
                && p.confidence == "likely"),
            "expected inter-procedural path interproc_entry -> copy_helper -> memcpy, got: {:?}",
            whole_rep.dataflow_paths
        );

        // 4. Backward slice on `memcpy` in `parse_guarded` includes anchor + guard + read!
        let mut worker = session.new_worker();
        let bw_opts = SliceOptions {
            direction: SliceDirection::Backward,
            target_var: Some("memcpy".to_string()),
            ..SliceOptions::default()
        };
        let t4 = Instant::now();
        let bw_rep = slice_function(&session, guarded_id, &mut worker, &bw_opts).expect("backward slice memcpy");
        let bw_ms = t4.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[M] backward slice memcpy in parse_guarded ({bw_ms:.2}ms):\n{}", bw_rep.to_text());
        assert!(bw_rep.slice_nodes.iter().any(|n| n.role == "anchor" && n.text.contains("memcpy")));
        assert!(bw_rep.slice_nodes.iter().any(|n| n.role == "guard"));
        assert!(bw_rep.slice_nodes.iter().any(|n| n.text.contains("read")));

        // 5. Forward slice from `getenv` in `run_env_cmd` reaches `system` and null guard!
        let env_id = session
            .select(fd_pipeline::Selector::Name("run_env_cmd"))
            .expect("find run_env_cmd");
        let fw_opts = SliceOptions {
            direction: SliceDirection::Forward,
            target_var: Some("getenv".to_string()),
            ..SliceOptions::default()
        };
        let t5 = Instant::now();
        let fw_rep = slice_function(&session, env_id, &mut worker, &fw_opts).expect("forward slice getenv");
        let fw_ms = t5.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[M] forward slice getenv in run_env_cmd ({fw_ms:.2}ms):\n{}", fw_rep.to_text());
        assert!(fw_rep.slice_nodes.iter().any(|n| n.role == "anchor" && n.text.contains("getenv")));
        assert!(
            fw_rep.slice_nodes.iter().any(|n| n.text.contains("system")),
            "expected forward slice from getenv to reach system: {:?}",
            fw_rep.slice_nodes
        );

        // 6. Command-exec profile finds:
        //    a) `run_env_cmd`: guarded getenv -> system
        //    b) `format_env_cmd`: unguarded getenv -> snprintf(buf) -> system(buf) via stack buffer
        //    c) `run_helper_cmd`: unguarded callee->caller return taint fetch_env_helper(getenv) -> system
        let cmd_opts = SliceOptions {
            direction: SliceDirection::Dataflow,
            profile: Some("command-exec".to_string()),
            ..SliceOptions::default()
        };
        let cmd_rep = trace_dataflow(&session, None, &cmd_opts).expect("command-exec whole binary");
        eprintln!("[M] command-exec whole binary:\n{}", cmd_rep.to_text());
        assert!(
            cmd_rep.dataflow_paths.iter().any(|p| p.function_name == "run_env_cmd" && p.sink.contains("system") && p.guarded),
            "expected guarded getenv->system in run_env_cmd: {:?}",
            cmd_rep.dataflow_paths
        );
        assert!(
            cmd_rep.dataflow_paths.iter().any(|p| p.function_name == "format_env_cmd" && p.sink.contains("system") && !p.guarded),
            "expected unguarded getenv->snprintf->system in format_env_cmd: {:?}",
            cmd_rep.dataflow_paths
        );
        assert!(
            cmd_rep.dataflow_paths.iter().any(|p| p.function_name == "run_helper_cmd" && p.sink.contains("system") && !p.guarded),
            "expected callee-return getenv->system in run_helper_cmd: {:?}",
            cmd_rep.dataflow_paths
        );

        // 7. Config-flow profile on `config_alloc`: strtol/getenv -> malloc with bounds guard!
        let cfg_id = session
            .select(fd_pipeline::Selector::Name("config_alloc"))
            .expect("find config_alloc");
        let cfg_opts = SliceOptions {
            direction: SliceDirection::Dataflow,
            profile: Some("config-flow".to_string()),
            ..SliceOptions::default()
        };
        let cfg_rep = slice_function(&session, cfg_id, &mut worker, &cfg_opts).expect("config-flow via slice_function");
        eprintln!("[M] config-flow config_alloc:\n{}", cfg_rep.to_text());
        assert!(
            cfg_rep.dataflow_paths.iter().any(|p| p.sink.contains("malloc") && p.guarded && !p.guards.is_empty()),
            "expected guarded config-flow -> malloc in config_alloc: {:?}",
            cfg_rep.dataflow_paths
        );

        // 8. Validate JSON serialization of real report.
        let json = whole_rep.to_json();
        assert!(json.contains("\"parse_unguarded\"") && json.contains("\"parse_guarded\""));
        eprintln!("[M] timings: open={open_ms:.2}ms, unguarded={unguarded_ms:.2}ms, guarded={guarded_ms:.2}ms, whole={whole_ms:.2}ms, bw={bw_ms:.2}ms, fw={fw_ms:.2}ms");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
