//! Zero-pain patch-day project annotation migration for `fast-decomp`.
//!
//! Carries a reverse-engineering project (`.fdproj/`: `types.h`, `defs.jsonl`,
//! and `annotations.jsonl`) forward from an older binary build to a newer build
//! using [`fd_diff::diff_sessions`] (exact symbol name, normalized instruction
//! hash, and structural fingerprint matching).
//!
//! - `types.h` and `defs.jsonl` are copied verbatim (struct layouts and register
//!   `#define` macros survive across builds).
//! - Function-anchored records (`func`, `local`) are remapped to the new
//!   function entry VA with fresh fingerprints. Unchanged functions port cleanly;
//!   modified functions are ported and flagged in [`MigrateReport::review_needed`].
//! - Line comments (`line`) inside unchanged functions remap by relative offset
//!   (verified as an instruction boundary, with instruction-index fallback);
//!   line comments inside modified functions are promoted to function-level
//!   comments and flagged in `review_needed`.
//! - Struct field records (`field`) port verbatim.
//! - Global records (`global`) match by symbol name in the new binary or report
//!   in [`MigrateReport::unmatched`] if stripped/relocated without a match.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use fd_core::Va;
use fd_diff::matcher::MatchKind;
use fd_diff::{ChangedFunc, DiffOptions, diff_sessions};
use fd_discover::{FuncId, Program};
use fd_image::{Arch, Image};
use fd_pipeline::{Bound, JsonWriter, Session, abi_of, fingerprint};
use fd_project::{
    ANNOTATIONS_FILE, DEFS_FILE, FORMAT, Level, META_FILE, Meta, Project, Prop, Record, Subject,
    TYPES_FILE, quick_hash, record, sha256,
};
use iced_x86::{Decoder, DecoderOptions};
use rustc_hash::{FxHashMap, FxHashSet};

/// Configuration for [`migrate_project`].
#[derive(Clone, Debug)]
pub struct MigrateOptions {
    /// Preview the migration without creating or modifying `new_project_dir`.
    pub dry_run: bool,
    /// Minimum similarity confidence (default `0.70`) required to accept a
    /// structural function match.
    pub min_confidence: f64,
    /// Allow overwriting an existing project at `new_project_dir`.
    pub force_overwrite: bool,
}

impl Default for MigrateOptions {
    fn default() -> Self {
        Self { dry_run: false, min_confidence: 0.70, force_overwrite: false }
    }
}

/// One migrated annotation item reported in [`MigrateReport`].
#[derive(Clone, Debug)]
pub struct MigratedItem {
    /// Annotation kind: `"func"`, `"local"`, `"line"`, `"field"`, or `"global"`.
    pub kind: String,
    pub old_addr: Option<u64>,
    pub new_addr: Option<u64>,
    pub name: Option<String>,
    /// Match method: `"exact_name"`, `"hash"`, `"structural"`, or `"preserved"`.
    pub match_kind: String,
    pub confidence: f64,
    pub needs_review: bool,
    pub note: Option<String>,
}

/// One annotation from the old project that could not be migrated.
#[derive(Clone, Debug)]
pub struct UnmatchedItem {
    pub kind: String,
    pub old_addr: Option<u64>,
    pub reason: String,
}

/// Full structured report returned by [`migrate_project`].
#[derive(Clone, Debug)]
pub struct MigrateReport {
    pub old_binary: String,
    pub new_binary: String,
    pub old_project: String,
    pub new_project: String,
    pub dry_run: bool,
    pub migrated_count: usize,
    pub unchanged_count: usize,
    pub review_needed_count: usize,
    pub unmatched_count: usize,
    pub types_copied: bool,
    pub defs_copied: usize,
    pub migrated: Vec<MigratedItem>,
    pub review_needed: Vec<MigratedItem>,
    pub unmatched: Vec<UnmatchedItem>,
    pub summary: String,
}

#[derive(Clone, Debug)]
struct FuncMapping {
    old_id: FuncId,
    new_id: FuncId,
    old_va: u64,
    new_va: u64,
    match_kind: MatchKind,
    confidence: f64,
    is_changed: bool,
    change_note: Option<String>,
}

#[derive(Clone, Debug)]
struct LowConfidenceMatch {
    new_va: u64,
    confidence: f64,
}

#[derive(Clone, Debug, Default)]
struct PendingRecord {
    props: BTreeMap<Prop, String>,
    by: Option<String>,
    note: Option<String>,
    fp: Option<String>,
    size: Option<u64>,
}

const DEFAULT_TYPES_HEADER: &str = "/* Project C type declarations (migrated). */\n";

/// Migrates an existing `.fdproj/` directory from `old_session` (`old_binary`) to
/// `new_session` (`new_binary`).
pub fn migrate_project(
    old_session: &Session,
    new_session: &Session,
    old_binary: &Path,
    new_binary: &Path,
    old_project_dir: &Path,
    new_project_dir: &Path,
    opts: &MigrateOptions,
) -> Result<MigrateReport, String> {
    if !opts.dry_run && !opts.force_overwrite && new_project_dir.join(META_FILE).exists() {
        return Err(format!(
            "{} already holds a project (pass force_overwrite to replace it)",
            new_project_dir.display()
        ));
    }

    // 1. Load old project files completely into memory first (safe even if dirs alias).
    let old_abi = abi_of(old_session.image());
    let old_project = Project::load(old_project_dir, old_abi)
        .map_err(|e| format!("failed to load old project {}: {e}", old_project_dir.display()))?;

    let old_types_path = old_project_dir.join(TYPES_FILE);
    let raw_types = read_optional_file(&old_types_path)?;
    let types_copied = raw_types.as_deref().is_some_and(|s| !s.trim().is_empty());

    let old_defs_path = old_project_dir.join(DEFS_FILE);
    let raw_defs = read_optional_file(&old_defs_path)?;
    let defs_copied = old_project.defs.len();

    // 2. Run binary diff between old_session and new_session.
    let old_label = display_name(old_binary);
    let new_label = display_name(new_binary);
    let diff = diff_sessions(old_session, new_session, &old_label, &new_label, &DiffOptions::default());

    let (func_map, low_conf_map) =
        build_func_mappings(old_session, new_session, &old_project, &diff, opts.min_confidence);

    // Build data-symbol lookup for global matching in new_session.
    let new_globals_by_name = index_data_symbols(new_session);

    // Group old project effective state by subject (last-record-wins & retractions already applied).
    let mut by_subject: BTreeMap<Subject, PendingRecord> = BTreeMap::new();
    for ((subject, prop), assertion) in &old_project.state {
        let entry = by_subject.entry(subject.clone()).or_default();
        entry.props.insert(*prop, assertion.value.clone());
        if entry.by.is_none() {
            entry.by = assertion.by.clone();
        }
        if entry.note.is_none() {
            entry.note = assertion.note.clone();
        }
    }

    // Cache freshly computed fingerprints on new_session to avoid repeated decoding.
    let mut fp_cache: FxHashMap<FuncId, (String, u64)> = FxHashMap::default();
    let mut new_fp_for = |id: FuncId| -> (String, u64) {
        fp_cache
            .entry(id)
            .or_insert_with(|| fingerprint(new_session.image(), new_session.program(), id))
            .clone()
    };

    let mut out_records: BTreeMap<Subject, PendingRecord> = BTreeMap::new();
    let mut migrated: Vec<MigratedItem> = Vec::new();
    let mut review_needed: Vec<MigratedItem> = Vec::new();
    let mut unmatched: Vec<UnmatchedItem> = Vec::new();

    for (subject, pending) in by_subject {
        match &subject {
            Subject::Func(old_va) => {
                match resolve_func_mapping(
                    old_session,
                    *old_va,
                    &func_map,
                    &low_conf_map,
                    opts.min_confidence,
                ) {
                    Ok(mapping) => {
                        let is_thunk = new_session.program().function(mapping.new_id).thunk_import().is_some();
                        if is_thunk && pending.props.contains_key(&Prop::Name) {
                            let mut non_name = pending.clone();
                            non_name.props.remove(&Prop::Name);
                            if non_name.props.is_empty() {
                                unmatched.push(UnmatchedItem {
                                    kind: "func".to_string(),
                                    old_addr: Some(*old_va),
                                    reason: format!(
                                        "target function {:#x} in new binary is an import thunk",
                                        mapping.new_va
                                    ),
                                });
                                continue;
                            }
                        }

                        let (fp, size) = new_fp_for(mapping.new_id);
                        let mut filtered = pending.clone();
                        if is_thunk {
                            filtered.props.remove(&Prop::Name);
                        }
                        filtered.fp = Some(fp);
                        filtered.size = Some(size);

                        merge_pending(out_records.entry(Subject::Func(mapping.new_va)).or_default(), filtered);

                        let name = pending.props.get(&Prop::Name).cloned();
                        let note = if *old_va != mapping.old_va {
                            let base = mapping.change_note.as_deref().unwrap_or("");
                            let prefix = format!(
                                "anchored inside function {:#x} in old binary; remapped to entry {:#x}",
                                mapping.old_va, mapping.new_va
                            );
                            Some(if base.is_empty() { prefix } else { format!("{prefix}; {base}") })
                        } else {
                            mapping.change_note.clone()
                        };

                        let item = MigratedItem {
                            kind: "func".to_string(),
                            old_addr: Some(*old_va),
                            new_addr: Some(mapping.new_va),
                            name,
                            match_kind: match_kind_label(mapping.match_kind).to_string(),
                            confidence: mapping.confidence,
                            needs_review: mapping.is_changed,
                            note,
                        };
                        if item.needs_review {
                            review_needed.push(item.clone());
                        }
                        migrated.push(item);
                    }
                    Err(reason) => {
                        unmatched.push(UnmatchedItem {
                            kind: "func".to_string(),
                            old_addr: Some(*old_va),
                            reason,
                        });
                    }
                }
            }
            Subject::Param { func: old_va, index } => {
                match resolve_func_mapping(
                    old_session,
                    *old_va,
                    &func_map,
                    &low_conf_map,
                    opts.min_confidence,
                ) {
                    Ok(mapping) => {
                        let (fp, size) = new_fp_for(mapping.new_id);
                        let mut rec = pending.clone();
                        rec.fp = Some(fp);
                        rec.size = Some(size);
                        let new_subject = Subject::Param { func: mapping.new_va, index: *index };
                        merge_pending(out_records.entry(new_subject).or_default(), rec);

                        let name = pending.props.get(&Prop::Name).cloned();
                        let note = if mapping.is_changed {
                            Some(match &mapping.change_note {
                                Some(c) => format!("param a{index} on modified function; {c}"),
                                None => format!("param a{index} on modified function; verify parameter index"),
                            })
                        } else {
                            None
                        };
                        let item = MigratedItem {
                            kind: "local".to_string(),
                            old_addr: Some(*old_va),
                            new_addr: Some(mapping.new_va),
                            name,
                            match_kind: match_kind_label(mapping.match_kind).to_string(),
                            confidence: mapping.confidence,
                            needs_review: mapping.is_changed,
                            note,
                        };
                        if item.needs_review {
                            review_needed.push(item.clone());
                        }
                        migrated.push(item);
                    }
                    Err(reason) => {
                        unmatched.push(UnmatchedItem {
                            kind: "local".to_string(),
                            old_addr: Some(*old_va),
                            reason,
                        });
                    }
                }
            }
            Subject::Frame { func: old_va, offset } => {
                match resolve_func_mapping(
                    old_session,
                    *old_va,
                    &func_map,
                    &low_conf_map,
                    opts.min_confidence,
                ) {
                    Ok(mapping) => {
                        let (fp, size) = new_fp_for(mapping.new_id);
                        let mut rec = pending.clone();
                        rec.fp = Some(fp);
                        rec.size = Some(size);
                        let new_subject = Subject::Frame { func: mapping.new_va, offset: *offset };
                        merge_pending(out_records.entry(new_subject).or_default(), rec);

                        let name = pending.props.get(&Prop::Name).cloned();
                        let note = if mapping.is_changed {
                            Some(match &mapping.change_note {
                                Some(c) => format!(
                                    "stack frame {} on modified function; verify frame offset ({c})",
                                    record::signed_hex(*offset)
                                ),
                                None => format!(
                                    "stack frame {} on modified function; verify frame offset",
                                    record::signed_hex(*offset)
                                ),
                            })
                        } else {
                            None
                        };
                        let item = MigratedItem {
                            kind: "local".to_string(),
                            old_addr: Some(*old_va),
                            new_addr: Some(mapping.new_va),
                            name,
                            match_kind: match_kind_label(mapping.match_kind).to_string(),
                            confidence: mapping.confidence,
                            needs_review: mapping.is_changed,
                            note,
                        };
                        if item.needs_review {
                            review_needed.push(item.clone());
                        }
                        migrated.push(item);
                    }
                    Err(reason) => {
                        unmatched.push(UnmatchedItem {
                            kind: "local".to_string(),
                            old_addr: Some(*old_va),
                            reason,
                        });
                    }
                }
            }
            Subject::Line(old_line_va) => {
                let Some(comment) = pending.props.get(&Prop::Comment).cloned() else {
                    continue;
                };
                match resolve_func_mapping(
                    old_session,
                    *old_line_va,
                    &func_map,
                    &low_conf_map,
                    opts.min_confidence,
                ) {
                    Ok(mapping) => {
                        let (fp, size) = new_fp_for(mapping.new_id);
                        if !mapping.is_changed {
                            let rel_va = old_line_va
                                .checked_sub(mapping.old_va)
                                .and_then(|d| mapping.new_va.checked_add(d));
                            if let Some(target_va) = rel_va
                                && is_instruction_start(
                                    new_session.image(),
                                    new_session.program(),
                                    mapping.new_id,
                                    target_va,
                                )
                            {
                                let mut rec = pending.clone();
                                rec.fp = Some(fp);
                                rec.size = Some(size);
                                merge_pending(out_records.entry(Subject::Line(target_va)).or_default(), rec);
                                migrated.push(MigratedItem {
                                    kind: "line".to_string(),
                                    old_addr: Some(*old_line_va),
                                    new_addr: Some(target_va),
                                    name: None,
                                    match_kind: match_kind_label(mapping.match_kind).to_string(),
                                    confidence: mapping.confidence,
                                    needs_review: false,
                                    note: None,
                                });
                                continue;
                            }

                            // Fallback for unchanged functions whose branch encoding shifted byte offsets:
                            // try exact instruction-index correspondence inside the function.
                            if let Some(idx) = instruction_index(
                                old_session.image(),
                                old_session.program(),
                                mapping.old_id,
                                *old_line_va,
                            ) && let Some(target_va) = nth_instruction_va(
                                new_session.image(),
                                new_session.program(),
                                mapping.new_id,
                                idx,
                            ) {
                                let mut rec = pending.clone();
                                rec.fp = Some(fp);
                                rec.size = Some(size);
                                merge_pending(out_records.entry(Subject::Line(target_va)).or_default(), rec);
                                let item = MigratedItem {
                                    kind: "line".to_string(),
                                    old_addr: Some(*old_line_va),
                                    new_addr: Some(target_va),
                                    name: None,
                                    match_kind: match_kind_label(mapping.match_kind).to_string(),
                                    confidence: mapping.confidence,
                                    needs_review: true,
                                    note: Some(format!(
                                        "instruction offset shifted within unchanged function; remapped by instruction index #{idx}"
                                    )),
                                };
                                review_needed.push(item.clone());
                                migrated.push(item);
                                continue;
                            }
                        }

                        // Changed function (or unmappable line boundary): promote to function-level comment
                        // so analyst context is preserved and clearly surfaced in review_needed.
                        let promoted = format!("[migrated line {old_line_va:#x}] {comment}");
                        let target = out_records.entry(Subject::Func(mapping.new_va)).or_default();
                        append_comment(&mut target.props, &promoted);
                        if target.by.is_none() {
                            target.by = pending.by.clone();
                        }
                        if target.fp.is_none() {
                            target.fp = Some(fp);
                            target.size = Some(size);
                        }

                        let note = if mapping.is_changed {
                            let extra = mapping
                                .change_note
                                .as_deref()
                                .map(|c| format!(" ({c})"))
                                .unwrap_or_default();
                            format!(
                                "function modified; line comment from {old_line_va:#x} promoted to function comment at {:#x}{extra}",
                                mapping.new_va
                            )
                        } else {
                            format!(
                                "line {old_line_va:#x} did not land on an instruction boundary in new function; promoted to function comment at {:#x}",
                                mapping.new_va
                            )
                        };
                        let item = MigratedItem {
                            kind: "line".to_string(),
                            old_addr: Some(*old_line_va),
                            new_addr: Some(mapping.new_va),
                            name: None,
                            match_kind: match_kind_label(mapping.match_kind).to_string(),
                            confidence: mapping.confidence,
                            needs_review: true,
                            note: Some(note),
                        };
                        review_needed.push(item.clone());
                        migrated.push(item);
                    }
                    Err(reason) => {
                        unmatched.push(UnmatchedItem {
                            kind: "line".to_string(),
                            old_addr: Some(*old_line_va),
                            reason,
                        });
                    }
                }
            }
            Subject::Field { record: struct_name, offset } => {
                // Struct field records are offset-based on struct name and port verbatim.
                let mut rec = pending.clone();
                rec.fp = None;
                rec.size = None;
                merge_pending(out_records.entry(subject.clone()).or_default(), rec);
                let field_name = pending
                    .props
                    .get(&Prop::Name)
                    .map(|n| format!("{struct_name}.{n}"))
                    .or_else(|| Some(format!("{struct_name}+{offset:#x}")));
                migrated.push(MigratedItem {
                    kind: "field".to_string(),
                    old_addr: None,
                    new_addr: None,
                    name: field_name,
                    match_kind: "preserved".to_string(),
                    confidence: 1.0,
                    needs_review: false,
                    note: None,
                });
            }
            Subject::Global(old_va) => {
                let user_name = pending.props.get(&Prop::Name).cloned();
                match match_global(old_session, new_session, *old_va, user_name.as_deref(), &new_globals_by_name)
                {
                    Ok((new_va, matched_sym)) => {
                        let mut rec = pending.clone();
                        rec.fp = None;
                        rec.size = None;
                        merge_pending(out_records.entry(Subject::Global(new_va)).or_default(), rec);
                        migrated.push(MigratedItem {
                            kind: "global".to_string(),
                            old_addr: Some(*old_va),
                            new_addr: Some(new_va),
                            name: user_name.or(Some(matched_sym)),
                            match_kind: "exact_name".to_string(),
                            confidence: 1.0,
                            needs_review: false,
                            note: None,
                        });
                    }
                    Err(reason) => {
                        unmatched.push(UnmatchedItem {
                            kind: "global".to_string(),
                            old_addr: Some(*old_va),
                            reason,
                        });
                    }
                }
            }
        }
    }

    // 3. Serialize remapped annotations.jsonl and build target Meta.
    let annotations_text = serialize_records(&out_records);
    let types_text = raw_types.clone().unwrap_or_else(|| DEFAULT_TYPES_HEADER.to_string());
    let defs_text = raw_defs.clone().unwrap_or_default();

    let new_data = new_session.image().data();
    let new_meta = Meta {
        format: FORMAT,
        binary: display_name(new_binary),
        size: new_data.len() as u64,
        sha256: sha256::hex(new_data),
        quick_hash: quick_hash(new_data),
        created_by: format!("fast-decomp {} (migrated)", env!("CARGO_PKG_VERSION")),
    };

    // Validate in-memory against new_session before touching disk (also validates dry_run!).
    let new_abi = abi_of(new_session.image());
    let candidate_project = Project::from_texts_with_defs(
        new_project_dir.to_path_buf(),
        new_meta.clone(),
        new_abi,
        &types_text,
        &annotations_text,
        &defs_text,
    );
    validate_bound_project(new_session, candidate_project)?;

    // 4. Write new project directory unless dry_run.
    if !opts.dry_run {
        write_project_dir(
            new_project_dir,
            &new_meta,
            &types_text,
            &annotations_text,
            raw_defs.as_deref(),
            opts.force_overwrite,
        )?;
        // Reload from disk and validate round-trip against new_session.
        let reloaded = Project::load(new_project_dir, new_abi).map_err(|e| {
            format!("migrated project written to {} failed reload: {e}", new_project_dir.display())
        })?;
        validate_bound_project(new_session, reloaded)?;
    }

    let migrated_count = migrated.len();
    let review_needed_count = review_needed.len();
    let unchanged_count = migrated_count.saturating_sub(review_needed_count);
    let unmatched_count = unmatched.len();
    let summary = format!(
        "migrated {} annotations ({} unchanged, {} review needed), {} unmatched; types.h={}, defs={}{}",
        migrated_count,
        unchanged_count,
        review_needed_count,
        unmatched_count,
        if types_copied { "copied" } else { "none" },
        defs_copied,
        if opts.dry_run { " [dry-run]" } else { "" }
    );

    Ok(MigrateReport {
        old_binary: old_binary.display().to_string(),
        new_binary: new_binary.display().to_string(),
        old_project: old_project_dir.display().to_string(),
        new_project: new_project_dir.display().to_string(),
        dry_run: opts.dry_run,
        migrated_count,
        unchanged_count,
        review_needed_count,
        unmatched_count,
        types_copied,
        defs_copied,
        migrated,
        review_needed,
        unmatched,
        summary,
    })
}

impl MigrateReport {
    /// Writes all report fields into an open JSON object on `j`.
    pub fn write_json_fields(&self, j: &mut JsonWriter) {
        j.str_field("old_binary", &self.old_binary);
        j.str_field("new_binary", &self.new_binary);
        j.str_field("old_project", &self.old_project);
        j.str_field("new_project", &self.new_project);
        j.bool_field("dry_run", self.dry_run);
        j.u64_field("migrated_count", self.migrated_count as u64);
        j.u64_field("unchanged_count", self.unchanged_count as u64);
        j.u64_field("review_needed_count", self.review_needed_count as u64);
        j.u64_field("unmatched_count", self.unmatched_count as u64);
        j.bool_field("types_copied", self.types_copied);
        j.u64_field("defs_copied", self.defs_copied as u64);
        j.str_field("summary", &self.summary);

        j.array_field("migrated");
        for item in &self.migrated {
            write_migrated_item_json(j, item);
        }
        j.end_array();

        j.array_field("review_needed");
        for item in &self.review_needed {
            write_migrated_item_json(j, item);
        }
        j.end_array();

        j.array_field("unmatched");
        for item in &self.unmatched {
            j.begin_object();
            j.str_field("kind", &item.kind);
            match item.old_addr {
                Some(va) => j.str_field("old_addr", &format!("{va:#x}")),
                None => j.null_field("old_addr"),
            }
            j.str_field("reason", &item.reason);
            j.end_object();
        }
        j.end_array();
    }

    /// Formats the migration report as pretty-printed JSON via [`JsonWriter`].
    pub fn to_json(&self) -> String {
        let mut j = JsonWriter::new();
        j.begin_object();
        self.write_json_fields(&mut j);
        j.end_object();
        j.finish()
    }

    /// Formats the migration report as concise human- and agent-readable text.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let mode = if self.dry_run { " [dry-run]" } else { "" };
        let _ = writeln!(out, "migrate: {} -> {}{mode}", self.old_binary, self.new_binary);
        let _ = writeln!(out, "project: {} -> {}", self.old_project, self.new_project);
        let _ = writeln!(out, "summary: {}", self.summary);

        if !self.review_needed.is_empty() {
            let _ = writeln!(out, "\nReview needed ({}):", self.review_needed.len());
            for item in &self.review_needed {
                write_migrated_item_text(&mut out, item);
            }
        }

        if !self.unmatched.is_empty() {
            let _ = writeln!(out, "\nUnmatched ({}):", self.unmatched.len());
            for item in &self.unmatched {
                let addr = item.old_addr.map_or_else(|| "-".to_string(), |a| format!("{a:#x}"));
                let _ = writeln!(out, "  ! {:<6} {:<12} {}", item.kind, addr, item.reason);
            }
        }

        let clean: Vec<&MigratedItem> = self.migrated.iter().filter(|m| !m.needs_review).collect();
        if !clean.is_empty() {
            let _ = writeln!(out, "\nMigrated cleanly ({}):", clean.len());
            for item in clean {
                write_migrated_item_text(&mut out, item);
            }
        }

        out
    }
}

fn write_migrated_item_json(j: &mut JsonWriter, item: &MigratedItem) {
    j.begin_object();
    j.str_field("kind", &item.kind);
    match item.old_addr {
        Some(va) => j.str_field("old_addr", &format!("{va:#x}")),
        None => j.null_field("old_addr"),
    }
    match item.new_addr {
        Some(va) => j.str_field("new_addr", &format!("{va:#x}")),
        None => j.null_field("new_addr"),
    }
    match &item.name {
        Some(n) => j.str_field("name", n),
        None => j.null_field("name"),
    }
    j.str_field("match_kind", &item.match_kind);
    j.f64_field("confidence", item.confidence, 3);
    j.bool_field("needs_review", item.needs_review);
    match &item.note {
        Some(note) => j.str_field("note", note),
        None => j.null_field("note"),
    }
    j.end_object();
}

fn write_migrated_item_text(out: &mut String, item: &MigratedItem) {
    let addrs = match (item.old_addr, item.new_addr) {
        (Some(o), Some(n)) => format!("{o:#x} -> {n:#x}"),
        (Some(o), None) => format!("{o:#x} -> -"),
        (None, Some(n)) => format!("- -> {n:#x}"),
        (None, None) => "-".to_string(),
    };
    let name = item.name.as_deref().unwrap_or("");
    let tag = if item.needs_review { "?" } else { "+" };
    if name.is_empty() {
        let _ = writeln!(out, "  {tag} {:<6} {addrs}  [{} {:.2}]", item.kind, item.match_kind, item.confidence);
    } else {
        let _ = writeln!(
            out,
            "  {tag} {:<6} {addrs}  {name}  [{} {:.2}]",
            item.kind, item.match_kind, item.confidence
        );
    }
    if let Some(note) = &item.note {
        let _ = writeln!(out, "      note: {note}");
    }
}

fn display_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| path.display().to_string())
}

fn read_optional_file(path: &Path) -> Result<Option<String>, String> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(String::from_utf8_lossy(&bytes).into_owned())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot read {}: {e}", path.display())),
    }
}

fn match_kind_label(kind: MatchKind) -> &'static str {
    match kind {
        MatchKind::ExactName => "exact_name",
        MatchKind::ExactHash => "hash",
        MatchKind::Structural => "structural",
    }
}

fn build_func_mappings(
    old_session: &Session,
    new_session: &Session,
    old_project: &Project,
    diff: &fd_diff::DiffSummary,
    min_confidence: f64,
) -> (FxHashMap<u64, FuncMapping>, FxHashMap<u64, LowConfidenceMatch>) {
    let changed_by_a: FxHashMap<FuncId, &ChangedFunc> = diff.changed.iter().map(|c| (c.id_a, c)).collect();
    let old_to_new_id: FxHashMap<FuncId, FuncId> =
        diff.all_matches.iter().map(|&(a, b, _, _)| (a, b)).collect();

    // If `old_session` already has a project loaded while `new_session` does not, user-assigned
    // function names can appear in `old_session`'s callee lists and exact_norm_hash while stripped
    // `new_session` has unnamed callees. Collect old user function names so we can prove when a
    // matched caller is actually byte/code-identical.
    let asymmetric_user_names = old_session.project().is_some() && new_session.project().is_none();
    let user_func_names: FxHashSet<String> = if asymmetric_user_names {
        let mut names = FxHashSet::default();
        for ((subject, prop), assertion) in &old_project.state {
            if matches!(subject, Subject::Func(_)) && *prop == Prop::Name {
                names.insert(assertion.value.clone());
                names.insert(old_session.spell_identifier(&assertion.value));
            }
        }
        names
    } else {
        FxHashSet::default()
    };

    let mut func_map: FxHashMap<u64, FuncMapping> = FxHashMap::default();
    let mut low_conf_map: FxHashMap<u64, LowConfidenceMatch> = FxHashMap::default();

    for &(id_a, id_b, kind, confidence) in &diff.all_matches {
        let old_va = old_session.program().function(id_a).entry().0;
        let new_va = new_session.program().function(id_b).entry().0;

        if kind == MatchKind::Structural && confidence < min_confidence {
            low_conf_map.insert(old_va, LowConfidenceMatch { new_va, confidence });
            continue;
        }

        let changed = changed_by_a.get(&id_a).copied();
        let (effective_kind, effective_conf, is_changed, change_note) = match changed {
            None => (kind, confidence, false, None),
            Some(c)
                if asymmetric_user_names
                    && is_only_user_callee_asymmetry(
                        old_session,
                        new_session,
                        c,
                        &user_func_names,
                        &old_to_new_id,
                    ) =>
            {
                (MatchKind::ExactHash, 1.0, false, None)
            }
            Some(c) => (kind, confidence, true, Some(format_change_note(c))),
        };

        func_map.insert(
            old_va,
            FuncMapping {
                old_id: id_a,
                new_id: id_b,
                old_va,
                new_va,
                match_kind: effective_kind,
                confidence: effective_conf,
                is_changed,
                change_note,
            },
        );
    }

    (func_map, low_conf_map)
}

/// Returns `true` when `c` is provably code- and call-graph-identical between `old_session` and
/// `new_session`, and only appeared in `diff.changed` because `old_session` carried `NameSource::User`
/// names on callees that are still stripped in `new_session`.
fn is_only_user_callee_asymmetry(
    old_session: &Session,
    new_session: &Session,
    c: &ChangedFunc,
    user_func_names: &FxHashSet<String>,
    old_to_new_id: &FxHashMap<FuncId, FuncId>,
) -> bool {
    if c.bb_delta != 0
        || c.edge_delta != 0
        || c.insn_delta != 0
        || c.size_delta != 0
        || !c.added_constants.is_empty()
        || !c.removed_constants.is_empty()
        || !c.added_strings.is_empty()
        || !c.removed_strings.is_empty()
        || !c.added_callees.is_empty()
        || c.removed_callees.is_empty()
    {
        return false;
    }
    if !c.removed_callees.iter().all(|name| user_func_names.contains(name)) {
        return false;
    }
    if fingerprint(old_session.image(), old_session.program(), c.id_a)
        != fingerprint(new_session.image(), new_session.program(), c.id_b)
    {
        return false;
    }
    // Verify the direct-callee multiset of `c.id_a` maps 1-to-1 to `c.id_b`'s direct callees.
    let mut mapped_old_callees: BTreeMap<FuncId, u32> = BTreeMap::new();
    for edge in old_session.program().callees(c.id_a) {
        let Some(&mapped) = old_to_new_id.get(&edge.function()) else {
            return false;
        };
        *mapped_old_callees.entry(mapped).or_insert(0) += 1;
    }
    let mut new_callees: BTreeMap<FuncId, u32> = BTreeMap::new();
    for edge in new_session.program().callees(c.id_b) {
        *new_callees.entry(edge.function()).or_insert(0) += 1;
    }
    mapped_old_callees == new_callees
}

fn format_change_note(c: &ChangedFunc) -> String {
    let mut parts: Vec<String> = Vec::new();
    if c.size_delta != 0 {
        parts.push(format!("size {:+}B", c.size_delta));
    }
    if c.insn_delta != 0 {
        parts.push(format!("insn {:+}", c.insn_delta));
    }
    if c.bb_delta != 0 {
        parts.push(format!("bb {:+}", c.bb_delta));
    }
    if let (Some(a), Some(r)) = (c.added_lines, c.removed_lines)
        && (a > 0 || r > 0)
    {
        parts.push(format!("+{a}/-{r} lines"));
    }
    let const_changes = c.added_constants.len() + c.removed_constants.len();
    if const_changes > 0 {
        if !c.mmio_constants_changed.is_empty() {
            parts.push(format!("{const_changes} constants changed (MMIO/magic)"));
        } else {
            parts.push(format!("{const_changes} constants changed"));
        }
    }
    let str_changes = c.added_strings.len() + c.removed_strings.len();
    if str_changes > 0 {
        parts.push(format!("{str_changes} strings changed"));
    }
    let callee_changes = c.added_callees.len() + c.removed_callees.len();
    if callee_changes > 0 {
        parts.push(format!("{callee_changes} callees changed"));
    }
    if parts.is_empty() {
        "function body modified".to_string()
    } else {
        format!("function modified ({})", parts.join(", "))
    }
}

fn resolve_func_mapping<'a>(
    old_session: &Session,
    old_va: u64,
    func_map: &'a FxHashMap<u64, FuncMapping>,
    low_conf_map: &FxHashMap<u64, LowConfidenceMatch>,
    min_confidence: f64,
) -> Result<&'a FuncMapping, String> {
    if let Some(m) = func_map.get(&old_va) {
        return Ok(m);
    }
    if let Some(low) = low_conf_map.get(&old_va) {
        return Err(format!(
            "structural match confidence {:.2} below threshold {:.2} (candidate {:#x})",
            low.confidence, min_confidence, low.new_va
        ));
    }
    // Check if `old_va` lies inside a function in `old_session`.
    let owner = old_session.program().function_at(Va(old_va)).or_else(|| old_session.owner_of(old_va));
    let Some(old_id) = owner else {
        return Err(format!("no function at or containing {old_va:#x} in old binary"));
    };
    let old_entry = old_session.program().function(old_id).entry().0;
    if let Some(m) = func_map.get(&old_entry) {
        return Ok(m);
    }
    if let Some(low) = low_conf_map.get(&old_entry) {
        return Err(format!(
            "structural match confidence {:.2} below threshold {:.2} (candidate {:#x})",
            low.confidence, min_confidence, low.new_va
        ));
    }
    Err(format!("function {old_entry:#x} was removed or unmatched in new binary"))
}

fn index_data_symbols(session: &Session) -> FxHashMap<String, Vec<u64>> {
    let mut map: FxHashMap<String, Vec<u64>> = FxHashMap::default();
    let image = session.image();
    let program = session.program();
    for sym in image.symbols() {
        if sym.name.is_empty() {
            continue;
        }
        let Some(mapping) = image.mapping_at(sym.va) else {
            continue;
        };
        if mapping.perm.executable() && program.function_at(Va(sym.va)).is_some() {
            continue;
        }
        let addrs = map.entry(sym.name.to_string()).or_default();
        if !addrs.contains(&sym.va) {
            addrs.push(sym.va);
        }
    }
    map
}

fn match_global(
    old_session: &Session,
    new_session: &Session,
    old_va: u64,
    user_name: Option<&str>,
    new_globals_by_name: &FxHashMap<String, Vec<u64>>,
) -> Result<(u64, String), String> {
    let old_syms: Vec<&str> = old_session
        .image()
        .symbols_at(old_va)
        .filter(|s| !s.name.is_empty())
        .map(|s| s.name)
        .collect();

    for sym_name in &old_syms {
        if let Some(addrs) = new_globals_by_name.get(*sym_name) {
            if addrs.len() == 1 {
                let va = addrs[0];
                if is_valid_global_addr(new_session, va) {
                    return Ok((va, (*sym_name).to_string()));
                }
            } else if addrs.len() > 1 {
                return Err(format!(
                    "global symbol `{sym_name}` is ambiguous in new binary ({} matches)",
                    addrs.len()
                ));
            }
        }
    }

    if let Some(uname) = user_name
        && let Some(addrs) = new_globals_by_name.get(uname)
    {
        if addrs.len() == 1 {
            let va = addrs[0];
            if is_valid_global_addr(new_session, va) {
                return Ok((va, uname.to_string()));
            }
        } else if addrs.len() > 1 {
            return Err(format!(
                "global `{uname}` is ambiguous in new binary ({} matches)",
                addrs.len()
            ));
        }
    }

    if let Some(sym_name) = old_syms.first() {
        Err(format!("global symbol `{sym_name}` not found in new binary"))
    } else if let Some(uname) = user_name {
        Err(format!("global `{uname}` at {old_va:#x} is stripped or relocated without a matching symbol"))
    } else {
        Err(format!("global at {old_va:#x} is stripped or relocated without a matching symbol"))
    }
}

fn is_valid_global_addr(session: &Session, va: u64) -> bool {
    let Some(mapping) = session.image().mapping_at(va) else {
        return false;
    };
    !(mapping.perm.executable() && session.program().function_at(Va(va)).is_some())
}

fn is_instruction_start(image: &Image, program: &Program, id: FuncId, va: u64) -> bool {
    let f = program.function(id);
    let Some((start, end)) = f.block_ranges().find(|(s, e)| s.0 <= va && va < e.0) else {
        return false;
    };
    if image.arch() == Arch::Aarch64 {
        return (va - start.0).is_multiple_of(4);
    }
    let Some(bytes) = image.bytes_from(start.0) else {
        return false;
    };
    let len = ((end.0 - start.0) as usize).min(bytes.len());
    let mut decoder = Decoder::with_ip(image.arch().bitness(), &bytes[..len], start.0, DecoderOptions::NONE);
    while decoder.can_decode() {
        let ip = decoder.ip();
        if ip == va {
            return true;
        }
        if ip > va {
            return false;
        }
        if decoder.decode().is_invalid() {
            return false;
        }
    }
    false
}

fn instruction_index(image: &Image, program: &Program, id: FuncId, va: u64) -> Option<usize> {
    let f = program.function(id);
    let mut idx = 0usize;
    for (start, end) in f.block_ranges() {
        let span = end.0.saturating_sub(start.0);
        if image.arch() == Arch::Aarch64 {
            if start.0 <= va && va < end.0 && (va - start.0).is_multiple_of(4) {
                return Some(idx + ((va - start.0) / 4) as usize);
            }
            idx += (span / 4) as usize;
            continue;
        }
        let Some(bytes) = image.bytes_from(start.0) else {
            continue;
        };
        let len = (span as usize).min(bytes.len());
        let mut decoder = Decoder::with_ip(image.arch().bitness(), &bytes[..len], start.0, DecoderOptions::NONE);
        while decoder.can_decode() {
            let ip = decoder.ip();
            if ip == va {
                return Some(idx);
            }
            if decoder.decode().is_invalid() {
                break;
            }
            idx += 1;
        }
    }
    None
}

fn nth_instruction_va(image: &Image, program: &Program, id: FuncId, target_idx: usize) -> Option<u64> {
    let f = program.function(id);
    let mut idx = 0usize;
    for (start, end) in f.block_ranges() {
        let span = end.0.saturating_sub(start.0);
        if image.arch() == Arch::Aarch64 {
            let count = (span / 4) as usize;
            if target_idx < idx + count {
                return Some(start.0 + ((target_idx - idx) as u64) * 4);
            }
            idx += count;
            continue;
        }
        let Some(bytes) = image.bytes_from(start.0) else {
            continue;
        };
        let len = (span as usize).min(bytes.len());
        let mut decoder = Decoder::with_ip(image.arch().bitness(), &bytes[..len], start.0, DecoderOptions::NONE);
        while decoder.can_decode() {
            let ip = decoder.ip();
            if idx == target_idx {
                return Some(ip);
            }
            if decoder.decode().is_invalid() {
                break;
            }
            idx += 1;
        }
    }
    None
}

fn append_comment(props: &mut BTreeMap<Prop, String>, comment: &str) {
    match props.get_mut(&Prop::Comment) {
        Some(existing) if !existing.is_empty() => {
            existing.push('\n');
            existing.push_str(comment);
        }
        _ => {
            props.insert(Prop::Comment, comment.to_string());
        }
    }
}

fn merge_pending(target: &mut PendingRecord, incoming: PendingRecord) {
    for (prop, value) in incoming.props {
        if prop == Prop::Comment {
            append_comment(&mut target.props, &value);
        } else {
            target.props.entry(prop).or_insert(value);
        }
    }
    if target.by.is_none() {
        target.by = incoming.by;
    }
    if target.note.is_none() {
        target.note = incoming.note;
    }
    if target.fp.is_none() {
        target.fp = incoming.fp;
        target.size = incoming.size;
    }
}

fn serialize_records(records: &BTreeMap<Subject, PendingRecord>) -> String {
    let mut out = String::new();
    for (subject, pending) in records {
        if pending.props.is_empty() {
            continue;
        }
        let r = Record {
            subject: subject.clone(),
            props: pending.props.iter().map(|(&p, v)| (p, v.clone())).collect(),
            delete: false,
            by: pending.by.clone(),
            note: pending.note.clone(),
            fp: pending.fp.clone(),
            size: pending.size,
        };
        out.push_str(&record::write_line(&r));
        out.push('\n');
    }
    out
}

fn validate_bound_project(session: &Session, project: Project) -> Result<(), String> {
    let bound = Bound::bind(Arc::new(project), session.image(), session.program(), session.abi(), false);
    let errors: Vec<String> = bound
        .project
        .errors()
        .chain(bound.problems.iter().filter(|p| p.level == Level::Error))
        .map(ToString::to_string)
        .collect();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "migrated project validation failed against new binary ({} error(s)):\n  {}",
            errors.len(),
            errors.join("\n  ")
        ))
    }
}

fn write_project_dir(
    dir: &Path,
    meta: &Meta,
    types_text: &str,
    annotations_text: &str,
    raw_defs: Option<&str>,
    force_overwrite: bool,
) -> Result<(), String> {
    if !force_overwrite && dir.join(META_FILE).exists() {
        return Err(format!("{} already holds a project", dir.display()));
    }
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("cannot create project directory {}: {e}", dir.display()))?;
    std::fs::write(dir.join(META_FILE), meta.to_toml())
        .map_err(|e| format!("cannot write {}: {e}", dir.join(META_FILE).display()))?;
    std::fs::write(dir.join(TYPES_FILE), types_text)
        .map_err(|e| format!("cannot write {}: {e}", dir.join(TYPES_FILE).display()))?;
    std::fs::write(dir.join(ANNOTATIONS_FILE), annotations_text)
        .map_err(|e| format!("cannot write {}: {e}", dir.join(ANNOTATIONS_FILE).display()))?;
    let defs_path = dir.join(DEFS_FILE);
    if let Some(defs) = raw_defs {
        std::fs::write(&defs_path, defs)
            .map_err(|e| format!("cannot write {}: {e}", defs_path.display()))?;
    } else if force_overwrite && defs_path.exists() {
        let _ = std::fs::remove_file(&defs_path);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options_match_spec() {
        let opts = MigrateOptions::default();
        assert!(!opts.dry_run);
        assert!((opts.min_confidence - 0.70).abs() < 1e-9);
        assert!(!opts.force_overwrite);
    }

    #[test]
    fn report_json_and_text_formatting() {
        let clean = MigratedItem {
            kind: "func".to_string(),
            old_addr: Some(0x1100),
            new_addr: Some(0x1400),
            name: Some("device_read_status".to_string()),
            match_kind: "hash".to_string(),
            confidence: 1.0,
            needs_review: false,
            note: None,
        };
        let review = MigratedItem {
            kind: "func".to_string(),
            old_addr: Some(0x1200),
            new_addr: Some(0x1520),
            name: Some("channel_configure".to_string()),
            match_kind: "structural".to_string(),
            confidence: 0.875,
            needs_review: true,
            note: Some("function modified (size +16B, 2 constants changed)".to_string()),
        };
        let lost = UnmatchedItem {
            kind: "func".to_string(),
            old_addr: Some(0x1300),
            reason: "function 0x1300 was removed or unmatched in new binary".to_string(),
        };
        let report = MigrateReport {
            old_binary: "driver_v1".to_string(),
            new_binary: "driver_v2".to_string(),
            old_project: "driver_v1.fdproj".to_string(),
            new_project: "driver_v2.fdproj".to_string(),
            dry_run: false,
            migrated_count: 2,
            unchanged_count: 1,
            review_needed_count: 1,
            unmatched_count: 1,
            types_copied: true,
            defs_copied: 4,
            migrated: vec![clean, review.clone()],
            review_needed: vec![review],
            unmatched: vec![lost],
            summary: "migrated 2 annotations (1 unchanged, 1 review needed), 1 unmatched; types.h=copied, defs=4"
                .to_string(),
        };

        let json_text = report.to_json();
        let parsed = fd_project::json::parse(&json_text).expect("MigrateReport::to_json must be valid JSON");
        assert_eq!(parsed.get("migrated_count").and_then(fd_project::json::Json::as_u64), Some(2));
        assert_eq!(parsed.get("unchanged_count").and_then(fd_project::json::Json::as_u64), Some(1));
        assert_eq!(parsed.get("review_needed_count").and_then(fd_project::json::Json::as_u64), Some(1));
        assert_eq!(parsed.get("unmatched_count").and_then(fd_project::json::Json::as_u64), Some(1));
        assert_eq!(parsed.get("defs_copied").and_then(fd_project::json::Json::as_u64), Some(4));
        assert!(json_text.contains("\"0x1100\""));
        assert!(json_text.contains("\"0x1400\""));
        assert!(json_text.contains("\"channel_configure\""));

        let text = report.to_text();
        assert!(text.contains("Review needed (1):"));
        assert!(text.contains("Unmatched (1):"));
        assert!(text.contains("Migrated cleanly (1):"));
        assert!(text.contains("0x1100 -> 0x1400"));
        assert!(text.contains("device_read_status"));
        assert!(text.contains("channel_configure"));
    }

    #[test]
    fn merge_comments_preserves_existing_and_promoted_lines() {
        let mut target = PendingRecord::default();
        target.props.insert(Prop::Name, "channel_configure".to_string());
        target.props.insert(Prop::Comment, "Sets up MMIO channel".to_string());

        append_comment(&mut target.props, "[migrated line 0x1210] bounds check");
        append_comment(&mut target.props, "[migrated line 0x1224] mmio write");

        let comment = target.props.get(&Prop::Comment).expect("comment present");
        assert!(comment.contains("Sets up MMIO channel"));
        assert!(comment.contains("[migrated line 0x1210] bounds check"));
        assert!(comment.contains("[migrated line 0x1224] mmio write"));

        let mut map = BTreeMap::new();
        map.insert(Subject::Func(0x1520), target);
        let jsonl = serialize_records(&map);
        let parsed = record::parse_line(jsonl.trim()).expect("multiline comment round-trips in JSONL");
        assert_eq!(parsed.subject, Subject::Func(0x1520));
        assert_eq!(parsed.props.len(), 2);
    }

    #[test]
    fn change_note_summarizes_deltas() {
        let changed = ChangedFunc {
            id_a: FuncId::from_u32(0),
            id_b: FuncId::from_u32(1),
            address_a: Va(0x1000),
            address_b: Va(0x2000),
            name_a: "f".to_string(),
            name_b: "f".to_string(),
            size_a: 64,
            size_b: 80,
            match_kind: MatchKind::Structural,
            confidence: 0.85,
            added_constants: vec![0x104020],
            removed_constants: vec![0x104000],
            mmio_constants_changed: vec![0x104000, 0x104020],
            added_strings: vec!["v2_err".to_string()],
            removed_strings: vec!["v1_err".to_string()],
            added_callees: vec![],
            removed_callees: vec![],
            bb_delta: 1,
            edge_delta: 2,
            insn_delta: 5,
            size_delta: 16,
            added_lines: Some(3),
            removed_lines: Some(2),
            delta_score: 42.0,
        };
        let note = format_change_note(&changed);
        assert!(note.contains("size +16B"));
        assert!(note.contains("insn +5"));
        assert!(note.contains("bb +1"));
        assert!(note.contains("+3/-2 lines"));
        assert!(note.contains("2 constants changed (MMIO/magic)"));
        assert!(note.contains("2 strings changed"));
    }
}
