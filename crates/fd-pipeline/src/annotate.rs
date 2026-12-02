//! `annotate` (`docs/reference/PROJECT.md` section 8, `docs/reference/CLI.md`): records validated against the binary
//! and appended to the project; declarations appended to `types.h`. One code path for the
//! command line and the resident session (`docs/reference/SERVE.md`): a session and one-shot commands can
//! be mixed, the project directory stays the only persistent state.
//!
//! Validation reads the project as it would be with the new records (`Project::from_texts`),
//! binds it to the program and checks its names against a name table of the image and that
//! project, without changing the session it reads.

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use fd_core::Va;
use fd_discover::FuncId;
use fd_project::{Level, Problem, Project, Prop, Record, Subject, record};

use crate::json::JsonWriter;
use crate::names::{NameTable, Names};
use crate::project::Bound;
use crate::session::Session;

/// One record to annotate: where it came from (`the command line`, `FILE:LINE`, `records[2]`)
/// and the record, or why it is no record.
pub struct AnnotateInput {
    pub label: String,
    pub record: Result<Record, String>,
}

/// What became of one input.
#[derive(Clone, Debug)]
pub struct AnnotateResult {
    pub input: String,
    pub ok: bool,
    /// Its line in `annotations.jsonl` (none in a dry run or when refused).
    pub line: Option<u32>,
    /// The line written (with the function's fingerprint and size).
    pub record: Option<String>,
    /// `[code] message` per problem.
    pub problems: Vec<String>,
    pub hints: Vec<String>,
}

/// The results of one `annotate`.
#[derive(Clone, Debug)]
pub struct Annotated {
    pub dry_run: bool,
    pub results: Vec<AnnotateResult>,
}

impl Annotated {
    pub fn written(&self) -> usize {
        if self.dry_run { 0 } else { self.results.iter().filter(|r| r.ok).count() }
    }

    pub fn refused(&self) -> usize {
        self.results.iter().filter(|r| !r.ok).count()
    }

    /// The object of `annotate --json` (CLI.md).
    pub fn write_json(&self, j: &mut JsonWriter) {
        j.begin_object();
        j.bool_field("dry_run", self.dry_run);
        j.u64_field("written", self.written() as u64);
        j.u64_field("refused", self.refused() as u64);
        j.array_field("results");
        for r in &self.results {
            j.begin_object();
            j.str_field("input", &r.input);
            j.bool_field("ok", r.ok);
            match r.line {
                Some(line) => j.u64_field("line", u64::from(line)),
                None => j.null_field("line"),
            }
            if let Some(record) = &r.record {
                j.str_field("record", record);
            }
            j.array_field("problems");
            for p in &r.problems {
                j.str_element(p);
            }
            j.end_array();
            j.array_field("hints");
            for h in &r.hints {
                j.str_element(h);
            }
            j.end_array();
            j.end_object();
        }
        j.end_array();
        j.end_object();
    }

    pub fn json(&self) -> String {
        let mut j = JsonWriter::new();
        self.write_json(&mut j);
        j.finish()
    }

    /// The lines `annotate` prints without `--json`.
    pub fn text(&self) -> String {
        let mut text = String::new();
        for r in &self.results {
            if r.ok {
                let at = match r.line {
                    Some(line) => format!("annotations.jsonl:{line}"),
                    None => "valid (dry run)".to_string(),
                };
                let _ = writeln!(text, "ok      {at}  {}", r.record.as_deref().unwrap_or(""));
            } else {
                for p in &r.problems {
                    let _ = writeln!(text, "refused {}: {p}", r.input);
                }
            }
            for h in &r.hints {
                let _ = writeln!(text, "hint    {}: {h}", r.input);
            }
        }
        let _ = writeln!(
            text,
            "{} written, {} refused{}",
            self.written(),
            self.refused(),
            if self.dry_run { " (dry run: nothing written)" } else { "" }
        );
        text
    }
}

/// The JSON line of a record, read back as `annotations.jsonl` would read it (one validation
/// for both ways in).
pub fn normalized(r: &Record) -> Result<Record, String> {
    let line = record::write_line(r);
    record::parse_line(&line).map_err(|e| format!("[{}] {}", e.code, e.message))
}

/// One line of a batch (the `annotations.jsonl` format), as an input.
pub fn input_line(label: String, line: &str) -> AnnotateInput {
    let record =
        record::parse_line(line).map_err(|e| format!("[{}] column {}: {}", e.code, e.column, e.message));
    AnnotateInput { label, record }
}

/// Reads the project in `dir` for `session`'s binary: refused for another binary unless
/// `force` (then it applies unverified). Returns the project and whether it is unverified.
pub fn read_project(session: &Session, dir: &Path, force: bool) -> Result<(Project, bool), String> {
    let abi = crate::project::abi_of(session.image());
    let project = Project::load(dir, abi).map_err(|e| e.to_string())?;
    let data = session.image().data();
    let same =
        data.len() as u64 == project.meta.size && fd_project::quick_hash(data) == project.meta.quick_hash;
    if !same && !force {
        return Err(format!(
            "the project in {} describes another binary ({}, {} bytes): pass --force to use it anyway (by address, unverified)",
            dir.display(),
            project.meta.binary,
            project.meta.size
        ));
    }
    Ok((project, !same))
}

/// Why a name in a record cannot be used, with a free alternative.
fn name_problem(session: &Session, table: &NameTable, bound: &Bound, r: &Record) -> Option<String> {
    let (_, name) = r.props.iter().find(|p| p.0 == Prop::Name)?;
    if r.delete {
        return None;
    }
    let except = match &r.subject {
        Subject::Func(a) | Subject::Global(a) => Some(Va(*a)),
        Subject::Param { .. } | Subject::Frame { .. } | Subject::Field { .. } | Subject::Line(_) => None,
    };
    let ident = match &r.subject {
        Subject::Func(_) | Subject::Global(_) => session.spell_identifier(name),
        // Members are their own namespace; parameters and locals must not hide a global name.
        Subject::Field { .. } => return None,
        _ => name.clone(),
    };
    if matches!(r.subject, Subject::Param { .. } | Subject::Frame { .. }) && ident == "this" {
        return None;
    }
    let problem = session.identifier_problem_with(table, Some(bound), &ident, except)?;
    let base = ident.trim_end_matches('_');
    let suggestion = (2..100)
        .map(|k| format!("{base}_{k}"))
        .find(|c| session.identifier_problem_with(table, Some(bound), c, except).is_none())
        .map(|c| format!("; `{c}` is free"))
        .unwrap_or_default();
    Some(format!("{problem}{suggestion}"))
}

/// Advice about a valid record: a signature named otherwise than the function.
fn record_hints(session: &Session, table: &NameTable, r: &Record) -> Vec<String> {
    let mut hints = Vec::new();
    if let (Subject::Func(a), Some((_, sig))) = (&r.subject, r.props.iter().find(|p| p.0 == Prop::Sig)) {
        let named = r.props.iter().any(|p| p.0 == Prop::Name);
        let sig_name = sig
            .split('(')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .last()
            .unwrap_or("")
            .trim_start_matches('*');
        if let Some(id) = session.program().function_at(Va(*a)) {
            let current = Names::new(session.image(), session.program(), table).function(id).to_string();
            if !named && !sig_name.is_empty() && sig_name != current {
                hints.push(format!(
                    "the signature names the function `{sig_name}`, its name is `{current}`: a `sig` does not rename; add --name {sig_name}"
                ));
            }
        }
    }
    hints
}

/// The function whose entry is `va`, else the one whose blocks hold it.
fn function_containing(session: &Session, va: u64) -> Option<FuncId> {
    session.select(crate::Selector::Address(Va(va))).ok()
}

/// Validates `inputs` against the binary of `session` and the project in `dir` (read as
/// `project`) and, unless `dry`, appends the valid ones to `annotations.jsonl` with their
/// function's fingerprint. The records are validated together (one may need another): a
/// refused record is dropped and the rest validated again. `session`'s own project is not
/// used or changed.
pub fn annotate(
    session: &Session,
    dir: &Path,
    project: &Project,
    unverified: bool,
    inputs: &[AnnotateInput],
    dry: bool,
) -> Result<Annotated, String> {
    let annotations_text =
        std::fs::read_to_string(dir.join(fd_project::ANNOTATIONS_FILE)).unwrap_or_default();
    let types_text = std::fs::read_to_string(dir.join(fd_project::TYPES_FILE)).unwrap_or_default();
    let base_lines = annotations_text.lines().count() as u32;
    let separator = if annotations_text.is_empty() || annotations_text.ends_with('\n') { "" } else { "\n" };
    let mut problems: Vec<Vec<String>> =
        inputs.iter().map(|i| i.record.as_ref().err().cloned().into_iter().collect()).collect();
    let abi = crate::project::abi_of(session.image());
    let mut table = NameTable::default();
    let needs_names = inputs.iter().any(|i| {
        i.record.as_ref().is_ok_and(|r| r.props.iter().any(|p| matches!(p.0, Prop::Name | Prop::Sig)))
    });
    for _round in 0..4 {
        let live: Vec<usize> = (0..inputs.len()).filter(|&k| problems[k].is_empty()).collect();
        let mut candidate = format!("{annotations_text}{separator}");
        for &k in &live {
            if let Ok(r) = &inputs[k].record {
                candidate.push_str(&record::write_line(r));
                candidate.push('\n');
            }
        }
        let project_new =
            Project::from_texts(dir.to_path_buf(), project.meta.clone(), abi, &types_text, &candidate);
        let bound =
            Bound::bind(Arc::new(project_new), session.image(), session.program(), session.abi(), unverified);
        // Only names and signatures (their hints) read the names: a comment or a type does not
        // pay for a name table.
        if needs_names {
            table = session.candidate_names(Some(&bound));
        }
        let mut found = false;
        for (slot, &k) in live.iter().enumerate() {
            let line = base_lines + 1 + slot as u32;
            let mut mine: Vec<String> = Vec::new();
            for p in bound.project.problems.iter().chain(&bound.problems) {
                if p.file == fd_project::ANNOTATIONS_FILE && p.line == line && p.level == Level::Error {
                    mine.push(format!("[{}] {}", p.code, p.message));
                }
            }
            for (l, message) in &table.user_issues {
                if *l == line {
                    mine.push(format!("[name-taken] {message}"));
                }
            }
            if let Ok(r) = &inputs[k].record
                && let Some(p) = name_problem(session, &table, &bound, r)
            {
                let p = format!("[name-taken] {p}");
                if !mine.contains(&p) {
                    mine.push(p);
                }
            }
            if !mine.is_empty() {
                found = true;
                mine.dedup();
                problems[k] = mine;
            }
        }
        if !found {
            break;
        }
    }
    // The fingerprints of the functions the valid records depend on.
    let mut written: Vec<Record> = Vec::new();
    let mut results = Vec::with_capacity(inputs.len());
    for (k, input) in inputs.iter().enumerate() {
        let mut result = AnnotateResult {
            input: input.label.clone(),
            ok: problems[k].is_empty(),
            line: None,
            record: None,
            problems: problems[k].clone(),
            hints: Vec::new(),
        };
        if let Ok(r) = &input.record {
            result.hints = record_hints(session, &table, r);
            if result.ok {
                let mut r = r.clone();
                let address = match &r.subject {
                    Subject::Line(a) => Some(*a),
                    s => s.function(),
                };
                if let Some(id) = address.and_then(|a| function_containing(session, a))
                    && !r.delete
                {
                    let (fp, size) = crate::project::fingerprint(session.image(), session.program(), id);
                    r.fp = Some(fp);
                    r.size = Some(size);
                }
                if !dry {
                    result.line = Some(base_lines + 1 + written.len() as u32);
                }
                result.record = Some(record::write_line(&r));
                written.push(r);
            }
        }
        results.push(result);
    }
    if !dry && !written.is_empty() {
        Project::append(dir, &written).map_err(|e| format!("cannot append to annotations.jsonl: {e}"))?;
    }
    Ok(Annotated { dry_run: dry, results })
}

/// What `annotate types --decl` did.
#[derive(Clone, Debug)]
pub struct TypesAdded {
    pub dry_run: bool,
    /// The first line of `types.h` the declarations went to (none in a dry run).
    pub line: Option<u32>,
    /// `struct X`, `enum Y`: the types the declarations add.
    pub added: Vec<String>,
}

/// Appends `decl` to `types.h` when the result reads without new errors; else says what does
/// not read (each problem with its line in `decl`).
pub fn annotate_types(
    session: &Session,
    dir: &Path,
    project: &Project,
    decl: &str,
    dry: bool,
) -> Result<TypesAdded, String> {
    let path = dir.join(fd_project::TYPES_FILE);
    let old = std::fs::read_to_string(&path).unwrap_or_default();
    let annotations = std::fs::read_to_string(dir.join(fd_project::ANNOTATIONS_FILE)).unwrap_or_default();
    let mut new = old.clone();
    if !new.is_empty() && !new.ends_with('\n') {
        new.push('\n');
    }
    let first_new_line = new.lines().count() as u32 + 1;
    new.push_str(decl.trim_end());
    new.push('\n');
    let abi = crate::project::abi_of(session.image());
    let before = Project::from_texts(dir.to_path_buf(), project.meta.clone(), abi, &old, &annotations);
    let after = Project::from_texts(dir.to_path_buf(), project.meta.clone(), abi, &new, &annotations);
    let count = |p: &Project| p.problems.iter().filter(|x| x.level == Level::Error).count();
    let fresh: Vec<&Problem> = after
        .problems
        .iter()
        .filter(|p| p.level == Level::Error && (p.file != fd_project::TYPES_FILE || p.line >= first_new_line))
        .collect();
    if count(&after) > count(&before) || !fresh.is_empty() {
        let mut message = String::from("the declarations were not added:");
        for p in &fresh {
            let line = if p.file == fd_project::TYPES_FILE {
                p.line.saturating_sub(first_new_line) + 1
            } else {
                p.line
            };
            let _ = write!(message, "\n  {} (line {line} of --decl): {}", p.code, p.message);
        }
        if fresh.is_empty() {
            message.push_str(
                "\n  they make other records fail: run `fast-decomp project check` after adding them by hand",
            );
        }
        return Err(message);
    }
    let added: Vec<String> = after
        .types
        .user_types()
        .filter(|(n, k)| !project.types.user_types().any(|(m, l)| m == *n && l == *k))
        .map(|(n, k)| format!("{k} {n}"))
        .collect();
    if dry {
        return Ok(TypesAdded { dry_run: true, line: None, added });
    }
    std::fs::write(&path, new).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(TypesAdded { dry_run: false, line: Some(first_new_line), added })
}

/// What `annotate defs` / `import_defs` did.
#[derive(Clone, Debug)]
pub struct DefsImported {
    pub dry_run: bool,
    pub stats: fd_project::ExtractStats,
    pub written: usize,
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub total_defs: usize,
    pub sample: Vec<(String, u64)>,
}

/// Persists extracted C `#define` constants into `<dir>/defs.jsonl` (deduplicating against
/// already-identical entries in `project.defs`).
pub fn annotate_defs(
    dir: &Path,
    project: &Project,
    extracted: fd_project::ExtractedDefs,
    dry: bool,
) -> Result<DefsImported, String> {
    let mut to_write = Vec::new();
    let mut added = 0usize;
    let mut updated = 0usize;
    let mut unchanged = 0usize;
    for entry in extracted.entries {
        match project.defs.get(&entry.name) {
            Some(existing) if *existing == entry => unchanged += 1,
            Some(_) => {
                updated += 1;
                to_write.push(entry);
            }
            None => {
                added += 1;
                to_write.push(entry);
            }
        }
    }
    let sample: Vec<(String, u64)> = to_write.iter().take(12).map(|e| (e.name.clone(), e.value)).collect();
    let written = if dry { 0 } else { to_write.len() };
    if !dry && !to_write.is_empty() {
        fd_project::DefTable::append(dir, &to_write)
            .map_err(|e| format!("cannot append to {}: {e}", fd_project::DEFS_FILE))?;
    }
    let total_defs = project.defs.len() + if dry { 0 } else { added };
    Ok(DefsImported {
        dry_run: dry,
        stats: extracted.stats,
        written,
        added,
        updated,
        unchanged,
        total_defs,
        sample,
    })
}
