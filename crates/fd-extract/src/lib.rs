//! Oracle-verified standalone compilable C11 extraction for `fast-decomp`.
//!
//! Given a [`Session`] and root [`FuncId`], [`extract_function`] collects the root function and
//! its transitive local callees up to `max_depth` and `max_functions`, decompiles and verifies
//! each function against `fast-decomp`'s IR/AST equivalence oracle, assembles a clean,
//! self-contained C11 source file, and optionally probes compilation via `cc -std=c11 -fsyntax-only`.

mod assemble;
mod collect;
mod verify;

use std::fmt::Write as _;

use fd_discover::FuncId;
use fd_pipeline::{JsonWriter, Session};

/// Options controlling standalone C extraction and oracle verification.
#[derive(Clone, Debug)]
pub struct ExtractOptions {
    /// Maximum call-graph hop depth from the root function (default: `3`).
    pub max_depth: usize,
    /// Maximum number of local functions to include in the extracted C file (default: `16`).
    pub max_functions: usize,
    /// Run IR-vs-emitted-AST oracle equivalence verification on each extracted function (default: `true`).
    pub verify: bool,
    /// Number of deterministic corner + random oracle vectors per function (default: `64`).
    pub verify_vectors: u32,
    /// Probe the assembled C source with `cc -std=c11 -fsyntax-only` when `cc` is installed (default: `false`).
    pub compile_check: bool,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        ExtractOptions {
            max_depth: 3,
            max_functions: 16,
            verify: true,
            verify_vectors: 64,
            compile_check: false,
        }
    }
}

/// Verification and identity summary for one extracted function.
#[derive(Clone, Debug)]
pub struct ExtractedFunc {
    pub va: u64,
    pub name: String,
    pub c_name: String,
    pub verified_vectors: u32,
    pub matched_vectors: u32,
    /// One of `"proven"`, `"partial"`, or `"unverified"`.
    pub verdict: String,
    pub notes: Vec<String>,
}

/// Complete extraction and oracle-verification report for a root function and its local closure.
#[derive(Clone, Debug)]
pub struct ExtractReport {
    pub root_function: String,
    pub root_va: u64,
    pub functions: Vec<ExtractedFunc>,
    pub external_deps: Vec<String>,
    /// `"proven"` if every extracted function is `"proven"`, there are no external dependencies,
    /// and compilation did not fail; otherwise `"partial"` or `"unverified"`.
    pub verdict: String,
    pub compiles_cleanly: Option<bool>,
    pub compile_stderr: Option<String>,
    pub c_source: String,
    pub summary: String,
}

/// Extracts `root` and its transitive local callees into a standalone C11 translation unit,
/// verifying each extracted function with the IR/AST equivalence oracle when `opts.verify` is set.
pub fn extract_function(
    session: &Session,
    root: FuncId,
    opts: &ExtractOptions,
) -> Result<ExtractReport, String> {
    let closure = collect::collect_closure(session, root, opts.max_depth, opts.max_functions)?;

    let root_va = session.program().function(root).entry().0;
    let root_function = session.names().function(root).to_string();

    let mut worker = session.new_worker();
    let mut items = Vec::with_capacity(closure.ordered.len());
    for &fid in &closure.ordered {
        let notes = closure.call_notes.get(&fid).cloned().unwrap_or_default();
        let item = verify::decompile_and_verify(
            session,
            fid,
            &notes,
            opts.verify,
            opts.verify_vectors,
            &mut worker,
        );
        items.push(item);
    }

    let external_deps: Vec<String> =
        closure.external_deps.iter().map(|d| d.display_name.clone()).collect();

    // Compute preliminary verdict from function verdicts and external deps.
    let mut overall_verdict = compute_overall_verdict(&items, &external_deps, None);

    // Assemble standalone C11 source.
    let mut c_source = assemble::assemble_c_source(
        session,
        &root_function,
        root_va,
        &overall_verdict,
        &closure.ordered,
        &items,
        &closure.external_deps,
    );

    // Optional C11 syntax/compile probe.
    let (compiles_cleanly, compile_stderr) = if opts.compile_check {
        verify::probe_compile_c11(&c_source)
    } else {
        (None, None)
    };

    // If compile probe ran and failed, downgrade `"proven"` -> `"partial"` and keep banner honest.
    let final_verdict = compute_overall_verdict(&items, &external_deps, compiles_cleanly);
    if final_verdict != overall_verdict {
        c_source = c_source.replacen(
            &format!(" * Verdict: {overall_verdict}\n"),
            &format!(" * Verdict: {final_verdict}\n"),
            1,
        );
        overall_verdict = final_verdict;
    }

    let functions: Vec<ExtractedFunc> = items
        .into_iter()
        .map(|it| ExtractedFunc {
            va: it.va,
            name: it.name,
            c_name: it.c_name,
            verified_vectors: it.verified_vectors,
            matched_vectors: it.matched_vectors,
            verdict: it.verdict,
            notes: it.notes,
        })
        .collect();

    let proven_count = functions.iter().filter(|f| f.verdict == "proven").count();
    let total_checked: u64 = functions.iter().map(|f| u64::from(f.verified_vectors)).sum();
    let total_matched: u64 = functions.iter().map(|f| u64::from(f.matched_vectors)).sum();

    let compile_note = match compiles_cleanly {
        Some(true) => "; cc -std=c11 -fsyntax-only: OK",
        Some(false) => "; cc -std=c11 -fsyntax-only: FAILED",
        None => "",
    };
    let summary = format!(
        "Extracted {} function(s) rooted at {} (0x{:x}): verdict={}, {}/{} proven, {}/{} oracle vectors matched, {} external dep(s){}",
        functions.len(),
        root_function,
        root_va,
        overall_verdict,
        proven_count,
        functions.len(),
        total_matched,
        total_checked,
        external_deps.len(),
        compile_note
    );

    Ok(ExtractReport {
        root_function,
        root_va,
        functions,
        external_deps,
        verdict: overall_verdict,
        compiles_cleanly,
        compile_stderr,
        c_source,
        summary,
    })
}

fn compute_overall_verdict(
    items: &[verify::DecompiledAndVerified],
    external_deps: &[String],
    compiles_cleanly: Option<bool>,
) -> String {
    if items.is_empty() {
        return "unverified".to_string();
    }
    let all_proven = items.iter().all(|f| f.verdict == "proven");
    let any_verified = items.iter().any(|f| f.verdict == "proven" || f.verdict == "partial");
    if all_proven && external_deps.is_empty() && compiles_cleanly != Some(false) {
        "proven".to_string()
    } else if any_verified {
        "partial".to_string()
    } else {
        "unverified".to_string()
    }
}

impl ExtractReport {
    /// Serializes this report as formatted JSON via [`fd_pipeline::JsonWriter`].
    pub fn to_json(&self) -> String {
        let mut w = JsonWriter::new();
        w.begin_object();
        w.str_field("root_function", &self.root_function);
        w.u64_field("root_va", self.root_va);
        w.str_field("verdict", &self.verdict);
        match self.compiles_cleanly {
            Some(ok) => w.bool_field("compiles_cleanly", ok),
            None => w.null_field("compiles_cleanly"),
        }
        match &self.compile_stderr {
            Some(err) => w.str_field("compile_stderr", err),
            None => w.null_field("compile_stderr"),
        }
        w.str_field("summary", &self.summary);

        w.array_field("external_deps");
        for dep in &self.external_deps {
            w.str_element(dep);
        }
        w.end_array();

        w.array_field("functions");
        for f in &self.functions {
            w.begin_object();
            w.u64_field("va", f.va);
            w.str_field("name", &f.name);
            w.str_field("c_name", &f.c_name);
            w.u64_field("verified_vectors", u64::from(f.verified_vectors));
            w.u64_field("matched_vectors", u64::from(f.matched_vectors));
            w.str_field("verdict", &f.verdict);
            w.array_field("notes");
            for note in &f.notes {
                w.str_element(note);
            }
            w.end_array();
            w.end_object();
        }
        w.end_array();

        w.str_field("c_source", &self.c_source);
        w.end_object();
        w.finish()
    }

    /// Formats a human-readable summary of the extraction and verification results.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Extract & Prove: {} @ 0x{:x}", self.root_function, self.root_va);
        let _ = writeln!(out, "Verdict: {}", self.verdict);
        if let Some(ok) = self.compiles_cleanly {
            let _ = writeln!(
                out,
                "Compile check (cc -std=c11 -fsyntax-only): {}",
                if ok { "PASS" } else { "FAIL" }
            );
        }
        if let Some(stderr) = &self.compile_stderr {
            let _ = writeln!(out, "Compiler diagnostics:\n{stderr}");
        }
        let _ = writeln!(out, "Functions ({}):", self.functions.len());
        for f in &self.functions {
            let _ = writeln!(
                out,
                "  0x{:x} {} [c_name={}] -> {} ({}/{} vectors)",
                f.va, f.name, f.c_name, f.verdict, f.matched_vectors, f.verified_vectors
            );
            for note in &f.notes {
                let _ = writeln!(out, "    - {note}");
            }
        }
        if !self.external_deps.is_empty() {
            let _ = writeln!(out, "External dependencies ({}):", self.external_deps.len());
            for dep in &self.external_deps {
                let _ = writeln!(out, "  - {dep}");
            }
        }
        let _ = writeln!(out, "Summary: {}", self.summary);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options_match_spec() {
        let opts = ExtractOptions::default();
        assert_eq!(opts.max_depth, 3);
        assert_eq!(opts.max_functions, 16);
        assert!(opts.verify);
        assert_eq!(opts.verify_vectors, 64);
        assert!(!opts.compile_check);
    }

    #[test]
    fn sanitize_c_ident_handles_edge_cases() {
        assert_eq!(collect::sanitize_c_ident("foo_bar"), "foo_bar");
        assert_eq!(collect::sanitize_c_ident("123abc"), "_123abc");
        assert_eq!(collect::sanitize_c_ident("Foo::bar(int)"), "Foo__bar_int_");
        assert_eq!(collect::sanitize_c_ident(""), "_ext_fn");
    }

    #[test]
    fn parse_decompiled_text_strips_header_and_extracts_structs_and_sig() {
        let sample = "\
/* step_velocity @ 0x1140
 * 42 bytes, 1 blocks, 10 instructions; state ok
 * body: C (types and helpers: fd_prelude.h)
 */
struct s_1140_0 { /* likely */
    uint32_t f0x0_32;
} __attribute__((packed));
_Static_assert(sizeof(struct s_1140_0) == 4, \"\");

// 0x1140 step_velocity (42 bytes)
// likely: the result (heuristic)
int32_t step_velocity(int32_t a1, int32_t a2) {
    return a1 + a2;
}
";
        let parsed = assemble::parse_decompiled_text(sample);
        assert_eq!(parsed.struct_blocks.len(), 1);
        assert_eq!(parsed.struct_blocks[0].name, "s_1140_0");
        assert!(parsed.struct_blocks[0].is_definition);
        assert!(parsed.struct_blocks[0].text.contains("_Static_assert"));
        assert_eq!(
            parsed.signature.as_deref(),
            Some("int32_t step_velocity(int32_t a1, int32_t a2)")
        );
        assert!(parsed.body.starts_with("// 0x1140 step_velocity"));
        assert!(!parsed.body.contains("body: C"));
    }

    #[test]
    fn body_contains_ident_checks_token_boundaries() {
        assert!(assemble::body_contains_ident("return *(uint32_u *)&g_4040;", "g_4040"));
        assert!(!assemble::body_contains_ident("return *(uint32_u *)&g_40400;", "g_4040"));
        assert!(!assemble::body_contains_ident("return my_g_4040;", "g_4040"));
    }

    #[test]
    fn report_json_and_text_formatting() {
        let report = ExtractReport {
            root_function: "step_velocity".to_string(),
            root_va: 0x1140,
            functions: vec![ExtractedFunc {
                va: 0x1100,
                name: "clamp_speed".to_string(),
                c_name: "clamp_speed".to_string(),
                verified_vectors: 64,
                matched_vectors: 64,
                verdict: "proven".to_string(),
                notes: vec![],
            }],
            external_deps: vec![],
            verdict: "proven".to_string(),
            compiles_cleanly: Some(true),
            compile_stderr: None,
            c_source: "int clamp_speed(int a) { return a; }\n".to_string(),
            summary: "ok".to_string(),
        };
        let json = report.to_json();
        assert!(json.contains("\"root_function\": \"step_velocity\""));
        assert!(json.contains("\"root_va\": 4416"));
        assert!(json.contains("\"verdict\": \"proven\""));
        assert!(json.contains("\"compiles_cleanly\": true"));
        assert!(json.contains("\"compile_stderr\": null"));
        assert!(json.contains("\"verified_vectors\": 64"));
        assert!(json.contains("\"matched_vectors\": 64"));

        let text = report.to_text();
        assert!(text.contains("Extract & Prove: step_velocity @ 0x1140"));
        assert!(text.contains("Compile check (cc -std=c11 -fsyntax-only): PASS"));
        assert!(text.contains("clamp_speed"));
    }
}
