//! Ultra-fast two-binary structural & pseudocode differ for `fast-decomp`.
//!
//! Matches functions across symbolled or stripped binaries in three passes:
//! 1. Exact non-generic symbol name match.
//! 2. Exact normalized instruction/byte hash match (ignoring raw addresses/displacements).
//! 3. Structural fingerprint match `(basic_blocks, edges, callees, strings, immediates, opcodes)`
//!    with weighted Jaccard similarity scoring.
//!
//! Ranks changed functions by semantic delta (changed constants/MMIO/strings/callees/CFG) and
//! produces clean unified line diffs of decompiled C pseudocode.

#![deny(unsafe_code)]

pub mod features;
pub mod matcher;
pub mod unified;

use std::fmt::Write as FmtWrite;
use std::time::Instant;

use fd_core::Va;
use fd_discover::FuncId;
use fd_pipeline::{FuncOptions, JsonWriter, Selector, Session};
use rayon::prelude::*;

use crate::features::{FuncFeatures, extract_all, is_mmio_or_magic_constant};
use crate::matcher::{MatchKind, MatchStats, match_functions};
use crate::unified::{normalize_pseudocode, strip_leading_banner, unified_diff};

/// Configuration for [`diff_sessions`].
#[derive(Clone, Copy, Debug)]
pub struct DiffOptions {
    /// Maximum number of structurally-changed matched pairs to eagerly decompile and verify
    /// against normalized pseudocode during summary generation.
    pub max_decompile_verify: usize,
    /// Number of context lines for unified diffs.
    pub context_lines: usize,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self { max_decompile_verify: 256, context_lines: 3 }
    }
}

/// Summary of an added or removed function.
#[derive(Clone, Debug)]
pub struct FuncEntry {
    pub id: FuncId,
    pub address: Va,
    pub name: String,
    pub size: u64,
    pub instructions: u32,
    pub basic_blocks: usize,
    pub strings: Vec<String>,
    pub callees: Vec<String>,
}

/// A matched pair of functions with structural/semantic differences.
#[derive(Clone, Debug)]
pub struct ChangedFunc {
    pub id_a: FuncId,
    pub id_b: FuncId,
    pub address_a: Va,
    pub address_b: Va,
    pub name_a: String,
    pub name_b: String,
    pub size_a: u64,
    pub size_b: u64,
    pub match_kind: MatchKind,
    pub confidence: f64,
    pub added_constants: Vec<u64>,
    pub removed_constants: Vec<u64>,
    pub mmio_constants_changed: Vec<u64>,
    pub added_strings: Vec<String>,
    pub removed_strings: Vec<String>,
    pub added_callees: Vec<String>,
    pub removed_callees: Vec<String>,
    pub bb_delta: i64,
    pub edge_delta: i64,
    pub insn_delta: i64,
    pub size_delta: i64,
    pub added_lines: Option<usize>,
    pub removed_lines: Option<usize>,
    pub delta_score: f64,
}

/// Complete two-binary diff summary.
#[derive(Clone, Debug)]
pub struct DiffSummary {
    pub binary_a: String,
    pub binary_b: String,
    pub total_a: usize,
    pub total_b: usize,
    pub matched_count: usize,
    pub unchanged_count: usize,
    pub match_stats: MatchStats,
    pub added: Vec<FuncEntry>,
    pub removed: Vec<FuncEntry>,
    pub changed: Vec<ChangedFunc>,
    /// All matched pairs `(id_a, id_b, kind, confidence)` including unchanged functions.
    pub all_matches: Vec<(FuncId, FuncId, MatchKind, f64)>,
    pub elapsed_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FunctionDiffStatus {
    Changed,
    Unchanged,
    AddedOnly,
    RemovedOnly,
}

impl FunctionDiffStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            FunctionDiffStatus::Changed => "changed",
            FunctionDiffStatus::Unchanged => "unchanged",
            FunctionDiffStatus::AddedOnly => "added",
            FunctionDiffStatus::RemovedOnly => "removed",
        }
    }
}

/// Per-function unified pseudocode diff.
#[derive(Clone, Debug)]
pub struct FunctionDiff {
    pub status: FunctionDiffStatus,
    pub name_a: Option<String>,
    pub name_b: Option<String>,
    pub address_a: Option<Va>,
    pub address_b: Option<Va>,
    pub match_kind: Option<MatchKind>,
    pub confidence: Option<f64>,
    pub unified_diff: String,
    pub added_lines: usize,
    pub removed_lines: usize,
    pub semantic: Option<ChangedFunc>,
}

/// Runs a full structural & semantic diff between two analyzed [`Session`]s.
pub fn diff_sessions(
    a: &Session,
    b: &Session,
    label_a: &str,
    label_b: &str,
    opts: &DiffOptions,
) -> DiffSummary {
    let clock = Instant::now();
    let (feats_a, feats_b) = rayon::join(|| extract_all(a), || extract_all(b));
    let matched = match_functions(&feats_a, &feats_b);

    let mut all_matches = Vec::with_capacity(matched.pairs.len());
    let mut unchanged_count = 0usize;
    let mut changed_candidates: Vec<ChangedFunc> = Vec::new();

    for pair in &matched.pairs {
        let fa = &feats_a[pair.a_idx];
        let fb = &feats_b[pair.b_idx];
        all_matches.push((fa.id, fb.id, pair.kind, pair.confidence));

        let hash_identical = fa.exact_norm_hash == fb.exact_norm_hash
            && fa.basic_blocks == fb.basic_blocks
            && fa.edges == fb.edges
            && fa.instructions == fb.instructions
            && fa.strings == fb.strings
            && fa.callees == fb.callees
            && fa.immediates == fb.immediates;

        if hash_identical {
            unchanged_count += 1;
            continue;
        }
        changed_candidates.push(build_changed_func(fa, fb, pair.kind, pair.confidence));
    }

    // Rank candidates by structural/semantic delta before selective decompile verification.
    changed_candidates.sort_by(|x, y| {
        y.delta_score
            .total_cmp(&x.delta_score)
            .then_with(|| x.address_a.cmp(&y.address_a))
            .then_with(|| x.address_b.cmp(&y.address_b))
    });

    // Verify top candidates by decompiling both A and B in parallel and comparing normalized C.
    let verify_n = changed_candidates.len().min(opts.max_decompile_verify);
    let func_opts = FuncOptions::default();
    let verify_results: Vec<(bool, usize, usize)> = changed_candidates[..verify_n]
        .par_iter()
        .map_init(
            || (a.new_worker(), b.new_worker()),
            |(wa, wb), c| {
                let text_a = a.decompile_one(c.id_a, wa, &func_opts).text.to_string();
                let text_b = b.decompile_one(c.id_b, wb, &func_opts).text.to_string();
                let norm_a = normalize_pseudocode(&text_a);
                let norm_b = normalize_pseudocode(&text_b);
                if norm_a == norm_b
                    && c.added_constants.is_empty()
                    && c.removed_constants.is_empty()
                    && c.added_strings.is_empty()
                    && c.removed_strings.is_empty()
                    && c.added_callees.is_empty()
                    && c.removed_callees.is_empty()
                {
                    (true, 0, 0)
                } else {
                    let (_, add, rem) = unified_diff(&c.name_a, &c.name_b, &norm_a, &norm_b, 0);
                    (false, add, rem)
                }
            },
        )
        .collect();

    let mut changed = Vec::with_capacity(changed_candidates.len());
    for (idx, mut c) in changed_candidates.into_iter().enumerate() {
        if idx < verify_n {
            let (is_unchanged, add_lines, rem_lines) = verify_results[idx];
            if is_unchanged {
                unchanged_count += 1;
                continue;
            }
            c.added_lines = Some(add_lines);
            c.removed_lines = Some(rem_lines);
            c.delta_score += ((add_lines + rem_lines) as f64).min(200.0) * 0.25;
        }
        changed.push(c);
    }

    changed.sort_by(|x, y| {
        y.delta_score
            .total_cmp(&x.delta_score)
            .then_with(|| x.address_a.cmp(&y.address_a))
            .then_with(|| x.address_b.cmp(&y.address_b))
    });

    let removed: Vec<FuncEntry> = matched.unmatched_a.iter().map(|&i| to_func_entry(&feats_a[i])).collect();
    let added: Vec<FuncEntry> = matched.unmatched_b.iter().map(|&j| to_func_entry(&feats_b[j])).collect();

    DiffSummary {
        binary_a: label_a.to_string(),
        binary_b: label_b.to_string(),
        total_a: feats_a.len(),
        total_b: feats_b.len(),
        matched_count: matched.pairs.len(),
        unchanged_count,
        match_stats: matched.stats,
        added,
        removed,
        changed,
        all_matches,
        elapsed_ms: clock.elapsed().as_secs_f64() * 1e3,
    }
}

fn to_func_entry(f: &FuncFeatures) -> FuncEntry {
    FuncEntry {
        id: f.id,
        address: f.entry,
        name: f.name.clone(),
        size: f.size,
        instructions: f.instructions,
        basic_blocks: f.basic_blocks,
        strings: f.strings.iter().cloned().collect(),
        callees: f.callees.keys().cloned().collect(),
    }
}

fn build_changed_func(fa: &FuncFeatures, fb: &FuncFeatures, kind: MatchKind, confidence: f64) -> ChangedFunc {
    let added_constants: Vec<u64> = fb.immediates.difference(&fa.immediates).copied().collect();
    let removed_constants: Vec<u64> = fa.immediates.difference(&fb.immediates).copied().collect();
    let mut mmio_constants_changed: Vec<u64> = added_constants
        .iter()
        .chain(removed_constants.iter())
        .copied()
        .filter(|&v| is_mmio_or_magic_constant(v))
        .collect();
    mmio_constants_changed.sort_unstable();
    mmio_constants_changed.dedup();

    let added_strings: Vec<String> = fb.strings.difference(&fa.strings).cloned().collect();
    let removed_strings: Vec<String> = fa.strings.difference(&fb.strings).cloned().collect();

    let added_callees: Vec<String> =
        fb.callees.keys().filter(|k| !fa.callees.contains_key(*k)).cloned().collect();
    let removed_callees: Vec<String> =
        fa.callees.keys().filter(|k| !fb.callees.contains_key(*k)).cloned().collect();

    let bb_delta = fb.basic_blocks as i64 - fa.basic_blocks as i64;
    let edge_delta = fb.edges as i64 - fa.edges as i64;
    let insn_delta = i64::from(fb.instructions) - i64::from(fa.instructions);
    let size_delta = fb.size as i64 - fa.size as i64;

    // Semantic delta ranking: prioritize MMIO/constant patches, string/callee changes, then CFG delta.
    let mut delta_score = 1.0f64;
    delta_score += (mmio_constants_changed.len() as f64) * 12.0;
    delta_score += ((added_constants.len() + removed_constants.len()) as f64) * 6.0;
    delta_score += ((added_strings.len() + removed_strings.len()) as f64) * 10.0;
    delta_score += ((added_callees.len() + removed_callees.len()) as f64) * 8.0;
    delta_score += (bb_delta.unsigned_abs() as f64) * 3.0;
    delta_score += (edge_delta.unsigned_abs() as f64) * 1.5;
    delta_score += (insn_delta.unsigned_abs() as f64).min(200.0) * 0.2;

    ChangedFunc {
        id_a: fa.id,
        id_b: fb.id,
        address_a: fa.entry,
        address_b: fb.entry,
        name_a: fa.name.clone(),
        name_b: fb.name.clone(),
        size_a: fa.size,
        size_b: fb.size,
        match_kind: kind,
        confidence,
        added_constants,
        removed_constants,
        mmio_constants_changed,
        added_strings,
        removed_strings,
        added_callees,
        removed_callees,
        bb_delta,
        edge_delta,
        insn_delta,
        size_delta,
        added_lines: None,
        removed_lines: None,
        delta_score,
    }
}

/// Resolves a function selector string (name, `0x...` address, or unique substring) in `session`.
fn resolve_query(session: &Session, query: &str) -> Option<FuncId> {
    if let Some(hex) = query.strip_prefix("0x").or_else(|| query.strip_prefix("0X"))
        && let Ok(va) = u64::from_str_radix(hex, 16)
        && let Ok(id) = session.select(Selector::Address(Va(va)))
    {
        return Some(id);
    }
    if let Ok(id) = session.select(Selector::Name(query)) {
        return Some(id);
    }
    let lower = query.to_lowercase();
    let matches: Vec<FuncId> = session
        .functions()
        .filter(|f| f.name.to_string().to_lowercase().contains(&lower))
        .take(2)
        .map(|f| f.id)
        .collect();
    if matches.len() == 1 { Some(matches[0]) } else { None }
}

/// Produces a unified pseudocode diff for a single function (by name or `0x...` address in A or B).
pub fn diff_function(
    a: &Session,
    b: &Session,
    summary: &DiffSummary,
    query: &str,
    context_lines: usize,
) -> Option<FunctionDiff> {
    diff_function_with_renderer(a, b, summary, query, context_lines, None)
}

/// Like [`diff_function`], allowing callers (such as a resident `serve` session) to supply a custom
/// renderer for binary A's C text.
pub fn diff_function_with_renderer(
    a: &Session,
    b: &Session,
    summary: &DiffSummary,
    query: &str,
    context_lines: usize,
    render_a: Option<&dyn Fn(FuncId) -> String>,
) -> Option<FunctionDiff> {
    let id_a_direct = resolve_query(a, query);
    let id_b_direct = resolve_query(b, query);

    let pair = if let Some(ia) = id_a_direct {
        summary.all_matches.iter().copied().find(|m| m.0 == ia)
    } else if let Some(ib) = id_b_direct {
        summary.all_matches.iter().copied().find(|m| m.1 == ib)
    } else {
        None
    };

    let func_opts = FuncOptions::default();

    if let Some((ia, ib, kind, confidence)) = pair {
        let name_a = a.names().function(ia).to_string();
        let name_b = b.names().function(ib).to_string();
        let va_a = a.program().function(ia).entry();
        let va_b = b.program().function(ib).entry();

        let text_a = match render_a {
            Some(f) => f(ia),
            None => {
                let mut wa = a.new_worker();
                a.decompile_one(ia, &mut wa, &func_opts).text.to_string()
            }
        };
        let mut wb = b.new_worker();
        let text_b = b.decompile_one(ib, &mut wb, &func_opts).text.to_string();

        let label_a = format!("{name_a} ({va_a})");
        let label_b = format!("{name_b} ({va_b})");
        let body_a = strip_header_comments(&text_a);
        let body_b = strip_header_comments(&text_b);
        let (diff_text, added_lines, removed_lines) =
            unified_diff(&label_a, &label_b, &body_a, &body_b, context_lines);

        let semantic = summary.changed.iter().find(|c| c.id_a == ia && c.id_b == ib).cloned();
        let status = if added_lines == 0 && removed_lines == 0 && semantic.is_none() {
            FunctionDiffStatus::Unchanged
        } else {
            FunctionDiffStatus::Changed
        };

        return Some(FunctionDiff {
            status,
            name_a: Some(name_a),
            name_b: Some(name_b),
            address_a: Some(va_a),
            address_b: Some(va_b),
            match_kind: Some(kind),
            confidence: Some(confidence),
            unified_diff: diff_text,
            added_lines,
            removed_lines,
            semantic,
        });
    }

    if let Some(ia) = id_a_direct {
        let name_a = a.names().function(ia).to_string();
        let va_a = a.program().function(ia).entry();
        let text_a = match render_a {
            Some(f) => f(ia),
            None => {
                let mut wa = a.new_worker();
                a.decompile_one(ia, &mut wa, &func_opts).text.to_string()
            }
        };
        let body_a = strip_header_comments(&text_a);
        let (diff_text, added_lines, removed_lines) =
            unified_diff(&format!("{name_a} ({va_a})"), "/dev/null", &body_a, "", context_lines);
        return Some(FunctionDiff {
            status: FunctionDiffStatus::RemovedOnly,
            name_a: Some(name_a),
            name_b: None,
            address_a: Some(va_a),
            address_b: None,
            match_kind: None,
            confidence: None,
            unified_diff: diff_text,
            added_lines,
            removed_lines,
            semantic: None,
        });
    }

    if let Some(ib) = id_b_direct {
        let name_b = b.names().function(ib).to_string();
        let va_b = b.program().function(ib).entry();
        let mut wb = b.new_worker();
        let text_b = b.decompile_one(ib, &mut wb, &func_opts).text.to_string();
        let body_b = strip_header_comments(&text_b);
        let (diff_text, added_lines, removed_lines) =
            unified_diff("/dev/null", &format!("{name_b} ({va_b})"), "", &body_b, context_lines);
        return Some(FunctionDiff {
            status: FunctionDiffStatus::AddedOnly,
            name_a: None,
            name_b: Some(name_b),
            address_a: None,
            address_b: Some(va_b),
            match_kind: None,
            confidence: None,
            unified_diff: diff_text,
            added_lines,
            removed_lines,
            semantic: None,
        });
    }

    None
}

/// Drops leading `/* ... */` or `// ...` banner comments so unified C diffs focus on actual code.
fn strip_header_comments(text: &str) -> String {
    strip_leading_banner(text).to_string()
}

// ---- Formatting (Text & JSON) ------------------------------------------------------------------

impl DiffSummary {
    pub fn to_text(&self, only_changed: bool, limit: usize) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "diff: {} ({} funcs) -> {} ({} funcs)  [{:.1} ms]",
            self.binary_a, self.total_a, self.binary_b, self.total_b, self.elapsed_ms
        );
        let _ = writeln!(
            out,
            "summary: matched={} (name={} hash={} structural={})  unchanged={}  changed={}  added={}  removed={}",
            self.matched_count,
            self.match_stats.by_exact_name,
            self.match_stats.by_exact_hash,
            self.match_stats.by_structural,
            self.unchanged_count,
            self.changed.len(),
            self.added.len(),
            self.removed.len()
        );

        if !self.changed.is_empty() {
            let shown = self.changed.len().min(limit);
            let _ = writeln!(
                out,
                "\nChanged functions ({shown} of {}, ranked by semantic delta):",
                self.changed.len()
            );
            for c in &self.changed[..shown] {
                let name = if c.name_a == c.name_b {
                    c.name_a.clone()
                } else {
                    format!("{} -> {}", c.name_a, c.name_b)
                };
                let lines = match (c.added_lines, c.removed_lines) {
                    (Some(a), Some(r)) => format!("  +{a}/-{r} lines"),
                    _ => String::new(),
                };
                let _ = writeln!(
                    out,
                    "  {} -> {}  {}  [{} {:.2}, score={:.1}, size {:+}{}]",
                    c.address_a,
                    c.address_b,
                    name,
                    c.match_kind.as_str(),
                    c.confidence,
                    c.delta_score,
                    c.size_delta,
                    lines
                );
                if !c.added_constants.is_empty() || !c.removed_constants.is_empty() {
                    let add_c: Vec<String> =
                        c.added_constants.iter().take(6).map(|v| format!("+{v:#x}")).collect();
                    let rem_c: Vec<String> =
                        c.removed_constants.iter().take(6).map(|v| format!("-{v:#x}")).collect();
                    let mmio = if c.mmio_constants_changed.is_empty() { "" } else { " [MMIO/magic]" };
                    let _ = writeln!(out, "      constants{mmio}: {} {}", rem_c.join(" "), add_c.join(" "));
                }
                if !c.added_strings.is_empty() || !c.removed_strings.is_empty() {
                    let add_s: Vec<String> =
                        c.added_strings.iter().take(4).map(|s| format!("+{s:?}")).collect();
                    let rem_s: Vec<String> =
                        c.removed_strings.iter().take(4).map(|s| format!("-{s:?}")).collect();
                    let _ = writeln!(out, "      strings: {} {}", rem_s.join(" "), add_s.join(" "));
                }
                if !c.added_callees.is_empty() || !c.removed_callees.is_empty() {
                    let add_k: Vec<String> =
                        c.added_callees.iter().take(6).map(|s| format!("+{s}")).collect();
                    let rem_k: Vec<String> =
                        c.removed_callees.iter().take(6).map(|s| format!("-{s}")).collect();
                    let _ = writeln!(out, "      callees: {} {}", rem_k.join(" "), add_k.join(" "));
                }
            }
        }

        if !only_changed && !self.added.is_empty() {
            let shown = self.added.len().min(limit);
            let _ = writeln!(out, "\nAdded functions ({shown} of {}):", self.added.len());
            for f in &self.added[..shown] {
                let strs = if f.strings.is_empty() {
                    String::new()
                } else {
                    format!("  strings={:?}", &f.strings[..f.strings.len().min(3)])
                };
                let _ = writeln!(
                    out,
                    "  + {}  {}  ({} B, {} insns){strs}",
                    f.address, f.name, f.size, f.instructions
                );
            }
        }

        if !only_changed && !self.removed.is_empty() {
            let shown = self.removed.len().min(limit);
            let _ = writeln!(out, "\nRemoved functions ({shown} of {}):", self.removed.len());
            for f in &self.removed[..shown] {
                let strs = if f.strings.is_empty() {
                    String::new()
                } else {
                    format!("  strings={:?}", &f.strings[..f.strings.len().min(3)])
                };
                let _ = writeln!(
                    out,
                    "  - {}  {}  ({} B, {} insns){strs}",
                    f.address, f.name, f.size, f.instructions
                );
            }
        }

        out
    }

    pub fn write_json_fields(&self, j: &mut JsonWriter, only_changed: bool, limit: usize) {
        j.str_field("binary_a", &self.binary_a);
        j.str_field("binary_b", &self.binary_b);
        j.u64_field("total_a", self.total_a as u64);
        j.u64_field("total_b", self.total_b as u64);
        j.u64_field("matched_count", self.matched_count as u64);
        j.u64_field("unchanged_count", self.unchanged_count as u64);
        j.u64_field("changed_count", self.changed.len() as u64);
        j.u64_field("added_count", self.added.len() as u64);
        j.u64_field("removed_count", self.removed.len() as u64);
        j.f64_field("elapsed_ms", self.elapsed_ms, 2);

        j.object_field("match_stats");
        j.u64_field("exact_name", self.match_stats.by_exact_name as u64);
        j.u64_field("exact_hash", self.match_stats.by_exact_hash as u64);
        j.u64_field("structural", self.match_stats.by_structural as u64);
        j.end_object();

        j.array_field("changed");
        for c in self.changed.iter().take(limit) {
            j.begin_object();
            write_changed_fields(j, c);
            j.end_object();
        }
        j.end_array();

        if !only_changed {
            j.array_field("added");
            for f in self.added.iter().take(limit) {
                write_func_entry_json(j, f);
            }
            j.end_array();

            j.array_field("removed");
            for f in self.removed.iter().take(limit) {
                write_func_entry_json(j, f);
            }
            j.end_array();
        }
    }

    pub fn to_json(&self, compact: bool, only_changed: bool, limit: usize) -> String {
        let mut j = if compact { JsonWriter::compact() } else { JsonWriter::new() };
        j.begin_object();
        self.write_json_fields(&mut j, only_changed, limit);
        j.end_object();
        if compact { j.into_line() } else { j.finish() }
    }
}

impl FunctionDiff {
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "function diff [{}]: {} -> {}",
            self.status.as_str(),
            self.name_a.as_deref().unwrap_or("<none>"),
            self.name_b.as_deref().unwrap_or("<none>")
        );
        if let Some(sem) = &self.semantic {
            let _ = writeln!(
                out,
                "match: {} (confidence={:.2}, delta_score={:.1}, +{} / -{} lines)",
                sem.match_kind.as_str(),
                sem.confidence,
                sem.delta_score,
                self.added_lines,
                self.removed_lines
            );
            if !sem.added_constants.is_empty() || !sem.removed_constants.is_empty() {
                let add_c: Vec<String> = sem.added_constants.iter().map(|v| format!("+{v:#x}")).collect();
                let rem_c: Vec<String> = sem.removed_constants.iter().map(|v| format!("-{v:#x}")).collect();
                let _ = writeln!(out, "constants: {} {}", rem_c.join(" "), add_c.join(" "));
            }
            if !sem.added_strings.is_empty() || !sem.removed_strings.is_empty() {
                let _ = writeln!(out, "strings: -{:?} +{:?}", sem.removed_strings, sem.added_strings);
            }
            if !sem.added_callees.is_empty() || !sem.removed_callees.is_empty() {
                let _ = writeln!(out, "callees: -{:?} +{:?}", sem.removed_callees, sem.added_callees);
            }
        }
        if self.unified_diff.is_empty() {
            let _ = writeln!(out, "(no pseudocode differences)");
        } else {
            out.push('\n');
            out.push_str(&self.unified_diff);
        }
        out
    }

    pub fn write_json_fields(&self, j: &mut JsonWriter) {
        j.str_field("status", self.status.as_str());
        match &self.name_a {
            Some(s) => j.str_field("name_a", s),
            None => j.null_field("name_a"),
        }
        match &self.name_b {
            Some(s) => j.str_field("name_b", s),
            None => j.null_field("name_b"),
        }
        match self.address_a {
            Some(va) => j.str_field("address_a", &va.to_string()),
            None => j.null_field("address_a"),
        }
        match self.address_b {
            Some(va) => j.str_field("address_b", &va.to_string()),
            None => j.null_field("address_b"),
        }
        match self.match_kind {
            Some(k) => j.str_field("match_kind", k.as_str()),
            None => j.null_field("match_kind"),
        }
        match self.confidence {
            Some(c) => j.f64_field("confidence", c, 3),
            None => j.null_field("confidence"),
        }
        j.u64_field("added_lines", self.added_lines as u64);
        j.u64_field("removed_lines", self.removed_lines as u64);
        if let Some(sem) = &self.semantic {
            j.object_field("semantic");
            write_changed_fields(j, sem);
            j.end_object();
        } else {
            j.null_field("semantic");
        }
        j.str_field("text", &self.unified_diff);
    }

    pub fn to_json(&self, compact: bool) -> String {
        let mut j = if compact { JsonWriter::compact() } else { JsonWriter::new() };
        j.begin_object();
        self.write_json_fields(&mut j);
        j.end_object();
        if compact { j.into_line() } else { j.finish() }
    }
}

fn write_func_entry_json(j: &mut JsonWriter, f: &FuncEntry) {
    j.begin_object();
    j.str_field("address", &f.address.to_string());
    j.str_field("name", &f.name);
    j.u64_field("size", f.size);
    j.u64_field("instructions", u64::from(f.instructions));
    j.u64_field("basic_blocks", f.basic_blocks as u64);
    j.array_field("strings");
    for s in &f.strings {
        j.str_element(s);
    }
    j.end_array();
    j.array_field("callees");
    for c in &f.callees {
        j.str_element(c);
    }
    j.end_array();
    j.end_object();
}

fn write_changed_fields(j: &mut JsonWriter, c: &ChangedFunc) {
    j.str_field("address_a", &c.address_a.to_string());
    j.str_field("address_b", &c.address_b.to_string());
    j.str_field("name_a", &c.name_a);
    j.str_field("name_b", &c.name_b);
    j.u64_field("size_a", c.size_a);
    j.u64_field("size_b", c.size_b);
    j.str_field("match_kind", c.match_kind.as_str());
    j.f64_field("confidence", c.confidence, 3);
    j.f64_field("delta_score", c.delta_score, 2);
    j.i64_field("bb_delta", c.bb_delta);
    j.i64_field("edge_delta", c.edge_delta);
    j.i64_field("insn_delta", c.insn_delta);
    j.i64_field("size_delta", c.size_delta);
    match c.added_lines {
        Some(n) => j.u64_field("added_lines", n as u64),
        None => j.null_field("added_lines"),
    }
    match c.removed_lines {
        Some(n) => j.u64_field("removed_lines", n as u64),
        None => j.null_field("removed_lines"),
    }
    j.array_field("added_constants");
    for &v in &c.added_constants {
        j.str_element(&format!("{v:#x}"));
    }
    j.end_array();
    j.array_field("removed_constants");
    for &v in &c.removed_constants {
        j.str_element(&format!("{v:#x}"));
    }
    j.end_array();
    j.array_field("mmio_constants_changed");
    for &v in &c.mmio_constants_changed {
        j.str_element(&format!("{v:#x}"));
    }
    j.end_array();
    j.array_field("added_strings");
    for s in &c.added_strings {
        j.str_element(s);
    }
    j.end_array();
    j.array_field("removed_strings");
    for s in &c.removed_strings {
        j.str_element(s);
    }
    j.end_array();
    j.array_field("added_callees");
    for s in &c.added_callees {
        j.str_element(s);
    }
    j.end_array();
    j.array_field("removed_callees");
    for s in &c.removed_callees {
        j.str_element(s);
    }
    j.end_array();
}
