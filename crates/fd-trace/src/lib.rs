//! Dynamic execution trace ingestion (`drcov` v2 and JSON), indirect-call resolution,
//! differential coverage analysis, and decompiled C overlay annotation.

mod analysis;
mod drcov;
mod json_trace;

#[cfg(test)]
mod tests;

use std::fmt::Write as _;
use std::path::Path;

use fd_pipeline::JsonWriter;

pub use analysis::{annotate_c_text, diff_traces, import_trace, load_saved_or_file};

/// An observed indirect call site and target edge from a dynamic trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndirectCallEdge {
    pub from_va: u64,
    pub to_va: u64,
    pub count: u64,
    pub from_func: Option<String>,
    pub to_func: Option<String>,
}

/// Normalized dynamic execution trace rebased onto a binary's static image base.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceData {
    pub name: String,
    pub format: String, // "drcov-v2" or "json"
    pub module_name: Option<String>,
    pub base_va: u64,
    pub executed_blocks: Vec<u64>, // canonical rebased VAs (deduplicated & sorted)
    pub indirect_calls: Vec<IndirectCallEdge>,
}

impl TraceData {
    /// Serializes this trace into the canonical JSON trace format.
    pub fn to_json(&self) -> String {
        json_trace::trace_to_json(self)
    }
}

/// Per-function basic block coverage in one or two traces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncCoverage {
    pub func_va: u64,
    pub name: String,
    pub blocks_a: usize,
    pub blocks_b: usize,
    pub executed_vas: Vec<u64>,
}

/// Differential coverage and indirect-call comparison between two traces.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceDiffReport {
    pub trace_a: String,
    pub trace_b: String,
    pub total_blocks_a: usize,
    pub total_blocks_b: usize,
    pub only_in_a: Vec<FuncCoverage>,
    pub only_in_b: Vec<FuncCoverage>,
    pub shared: Vec<FuncCoverage>,
    pub indirect_targets_a: Vec<IndirectCallEdge>,
    pub indirect_targets_b: Vec<IndirectCallEdge>,
    pub summary: String,
}

/// Summary of importing and mapping a single trace onto a [`fd_pipeline::Session`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceImportReport {
    pub name: String,
    pub format: String,
    pub saved_path: Option<String>,
    pub total_blocks: usize,
    pub mapped_functions: usize,
    pub indirect_calls: usize,
    pub top_functions: Vec<FuncCoverage>,
}

/// Auto-detects and parses either a DynamoRIO `drcov` v2 (binary or ASCII) or JSON trace file.
pub fn load_trace(
    path: &Path,
    image_base: u64,
    module_hint: Option<&str>,
) -> Result<TraceData, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("cannot read trace `{}`: {e}", path.display()))?;

    if drcov::looks_like_drcov(&bytes) {
        return drcov::parse_drcov(&bytes, path, image_base, module_hint);
    }

    let trimmed = bytes
        .strip_prefix(&[0xEF, 0xBB, 0xBF])
        .unwrap_or(&bytes);
    let first_non_ws = trimmed.iter().copied().find(|b| !b.is_ascii_whitespace());
    if first_non_ws == Some(b'{') {
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| format!("JSON trace `{}` is not valid UTF-8: {e}", path.display()))?;
        return json_trace::parse_json_trace(text, path, image_base, module_hint);
    }

    Err(format!(
        "unrecognized trace format in `{}` (expected `DRCOV VERSION: 2` or JSON object)",
        path.display()
    ))
}

impl TraceImportReport {
    /// Renders this report as indented JSON using [`JsonWriter`].
    pub fn to_json(&self) -> String {
        let mut w = JsonWriter::new();
        w.begin_object();
        w.str_field("name", &self.name);
        w.str_field("format", &self.format);
        match &self.saved_path {
            Some(p) => w.str_field("saved_path", p),
            None => w.null_field("saved_path"),
        }
        w.u64_field("total_blocks", self.total_blocks as u64);
        w.u64_field("mapped_functions", self.mapped_functions as u64);
        w.u64_field("indirect_calls", self.indirect_calls as u64);
        write_func_coverage_array(&mut w, "top_functions", &self.top_functions);
        w.end_object();
        w.finish()
    }

    /// Renders this report as concise, agent-readable plain text.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Trace import: {} ({})", self.name, self.format);
        if let Some(path) = &self.saved_path {
            let _ = writeln!(out, "Saved: {path}");
        }
        let _ = writeln!(
            out,
            "Blocks: {} total | Functions mapped: {} | Indirect calls: {}",
            self.total_blocks, self.mapped_functions, self.indirect_calls
        );
        if !self.top_functions.is_empty() {
            let _ = writeln!(out, "Top functions:");
            for f in &self.top_functions {
                let _ = writeln!(out, "  {:#x}  {:<32}  {} blocks", f.func_va, f.name, f.blocks_a);
            }
        }
        out
    }
}

impl TraceDiffReport {
    /// Renders this differential report as indented JSON using [`JsonWriter`].
    pub fn to_json(&self) -> String {
        let mut w = JsonWriter::new();
        w.begin_object();
        w.str_field("trace_a", &self.trace_a);
        w.str_field("trace_b", &self.trace_b);
        w.u64_field("total_blocks_a", self.total_blocks_a as u64);
        w.u64_field("total_blocks_b", self.total_blocks_b as u64);
        w.str_field("summary", &self.summary);
        write_func_coverage_array(&mut w, "only_in_a", &self.only_in_a);
        write_func_coverage_array(&mut w, "only_in_b", &self.only_in_b);
        write_func_coverage_array(&mut w, "shared", &self.shared);
        write_indirect_array(&mut w, "indirect_targets_a", &self.indirect_targets_a);
        write_indirect_array(&mut w, "indirect_targets_b", &self.indirect_targets_b);
        w.end_object();
        w.finish()
    }

    /// Renders this differential report as concise, agent-readable plain text.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Trace diff: {} vs {}", self.trace_a, self.trace_b);
        let _ = writeln!(out, "{}", self.summary);

        if !self.only_in_a.is_empty() {
            let _ = writeln!(out, "\nOnly in A ({}):", self.only_in_a.len());
            for f in &self.only_in_a {
                let _ = writeln!(out, "  {:#x}  {:<32}  A={}", f.func_va, f.name, f.blocks_a);
            }
        }
        if !self.only_in_b.is_empty() {
            let _ = writeln!(out, "\nOnly in B ({}):", self.only_in_b.len());
            for f in &self.only_in_b {
                let _ = writeln!(out, "  {:#x}  {:<32}  B={}", f.func_va, f.name, f.blocks_b);
            }
        }
        if !self.shared.is_empty() {
            let _ = writeln!(out, "\nShared ({}):", self.shared.len());
            for f in &self.shared {
                let _ = writeln!(
                    out,
                    "  {:#x}  {:<32}  A={}  B={}",
                    f.func_va, f.name, f.blocks_a, f.blocks_b
                );
            }
        }
        if !self.indirect_targets_a.is_empty() {
            let _ = writeln!(out, "\nIndirect calls in A ({}):", self.indirect_targets_a.len());
            write_indirect_text(&mut out, &self.indirect_targets_a);
        }
        if !self.indirect_targets_b.is_empty() {
            let _ = writeln!(out, "\nIndirect calls in B ({}):", self.indirect_targets_b.len());
            write_indirect_text(&mut out, &self.indirect_targets_b);
        }
        out
    }
}

fn write_func_coverage_array(w: &mut JsonWriter, key: &str, items: &[FuncCoverage]) {
    w.array_field(key);
    for f in items {
        w.begin_object();
        w.str_field("func_va", &format!("{:#x}", f.func_va));
        w.str_field("name", &f.name);
        w.u64_field("blocks_a", f.blocks_a as u64);
        w.u64_field("blocks_b", f.blocks_b as u64);
        w.array_field("executed_vas");
        for &va in &f.executed_vas {
            w.str_element(&format!("{va:#x}"));
        }
        w.end_array();
        w.end_object();
    }
    w.end_array();
}

fn write_indirect_array(w: &mut JsonWriter, key: &str, edges: &[IndirectCallEdge]) {
    w.array_field(key);
    for e in edges {
        w.begin_object();
        w.str_field("from_va", &format!("{:#x}", e.from_va));
        w.str_field("to_va", &format!("{:#x}", e.to_va));
        w.u64_field("count", e.count);
        match &e.from_func {
            Some(f) => w.str_field("from_func", f),
            None => w.null_field("from_func"),
        }
        match &e.to_func {
            Some(t) => w.str_field("to_func", t),
            None => w.null_field("to_func"),
        }
        w.end_object();
    }
    w.end_array();
}

fn write_indirect_text(out: &mut String, edges: &[IndirectCallEdge]) {
    for e in edges {
        let from_name = e.from_func.as_deref().unwrap_or("?");
        let to_name = e.to_func.as_deref().unwrap_or("?");
        let _ = writeln!(
            out,
            "  {:#x} ({}) -> {:#x} ({}) [{}x]",
            e.from_va, from_name, e.to_va, to_name, e.count
        );
    }
}
