//! The project commands (`docs/reference/PROJECT.md`, `docs/reference/CLI.md`): `project init | check | status |
//! compact` and `annotate`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use fd_pipeline::fd_project::{self, Level, Meta, Problem, Project, Prop, Record, Subject, record};
use fd_pipeline::{AnnotateInput, JsonWriter, Options, Session};

use crate::{Args, EXIT_FAILURES, Failure, out, parse_number, usage_error};

/// The version string the projects this tool creates record.
fn tool_version() -> String {
    format!("fast-decomp {}", env!("CARGO_PKG_VERSION"))
}

fn failure(message: impl Into<String>) -> Failure {
    Failure { message: message.into(), code: EXIT_FAILURES }
}

/// The project directory of a command that needs one.
fn need_project(args: &Args) -> Result<PathBuf, Failure> {
    args.project_dir()?.ok_or_else(|| {
        usage_error(format!(
            "{}: no project ({} does not exist): create it with `fast-decomp project init {}`",
            args.file,
            fd_project::default_dir(Path::new(&args.file)).display(),
            args.file
        ))
    })
}

/// A session on FILE without a project (discovery only), and the image's ABI.
fn bare_session(args: &Args) -> Result<Session, Failure> {
    let options = Options { project_dir: None, project: None, ..args.options()? };
    fd_pipeline::open(&args.file, &options).map_err(|e| usage_error(format!("{}: {e}", args.file)))
}

/// Reads the project in `dir` for `session`'s binary; refuses another binary unless `--force`
/// (then the project applies unverified).
fn read_project(args: &Args, session: &Session, dir: &Path) -> Result<(Project, bool), Failure> {
    fd_pipeline::read_project(session, dir, args.has("--force")).map_err(usage_error)
}

// ---- init ----

pub(crate) fn cmd_init(args: &Args) -> Result<ExitCode, Failure> {
    let file = Path::new(&args.file);
    let dir = match args.value("--dir") {
        Some(d) => PathBuf::from(d),
        None => fd_project::default_dir(file),
    };
    if dir.join(fd_project::META_FILE).exists() {
        return Err(usage_error(format!(
            "{} already holds a project: `fast-decomp project check {}` validates it",
            dir.display(),
            args.file
        )));
    }
    let image = fd_pipeline::load_image(file).map_err(|e| usage_error(format!("{}: {e}", args.file)))?;
    let data = image.data();
    let meta = Meta {
        format: fd_project::FORMAT,
        binary: file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        size: data.len() as u64,
        sha256: fd_project::sha256::hex(data),
        quick_hash: fd_project::quick_hash(data),
        created_by: tool_version(),
    };
    drop(image);
    Project::create(&dir, &meta).map_err(|e| failure(format!("cannot create {}: {e}", dir.display())))?;
    let options = Options { project_dir: Some(dir.clone()), ..args.options()? };
    let session =
        fd_pipeline::open(&args.file, &options).map_err(|e| usage_error(format!("{}: {e}", args.file)))?;
    let agents = crate::agents::generate(&session, &args.file);
    std::fs::write(dir.join(fd_project::AGENTS_FILE), agents)
        .map_err(|e| failure(format!("cannot write {}: {e}", dir.join(fd_project::AGENTS_FILE).display())))?;
    out(&format!(
        "created {}: project.toml (binary {}, {} bytes, SHA-256 {}), annotations.jsonl, types.h, AGENTS.md\nread {} first: it explains the format and the commands with examples from this binary\n",
        dir.display(),
        meta.binary,
        meta.size,
        meta.sha256,
        dir.join(fd_project::AGENTS_FILE).display()
    ))?;
    Ok(ExitCode::SUCCESS)
}

// ---- check ----

/// Every finding about the project bound to `session`: the files', the binding's, the names',
/// the structures nothing anchors.
fn findings(session: &Session) -> Vec<Problem> {
    let Some(bound) = session.project() else { return Vec::new() };
    let mut all = bound.project.problems.clone();
    all.extend(bound.problems.iter().cloned());
    for (line, message) in session.name_issues() {
        all.push(Problem {
            level: Level::Warning,
            file: fd_project::ANNOTATIONS_FILE,
            line: *line,
            column: 0,
            code: "name-taken",
            message: message.clone(),
        });
    }
    for (record, why) in fd_pipeline::unanchored_records(session) {
        all.push(Problem {
            level: Level::Warning,
            file: fd_project::TYPES_FILE,
            line: why.0,
            column: 0,
            code: "no-anchor",
            message: format!(
                "struct {record} is anchored nowhere: no `sig` parameter or result, global, parameter or member is a `struct {record} *` and no class has its name, so nothing prints it{}",
                why.1
            ),
        });
    }
    all.sort_by(|a, b| {
        (a.file, a.line, a.column, a.level, &a.message).cmp(&(b.file, b.line, b.column, b.level, &b.message))
    });
    all.dedup();
    all
}

fn write_problems_json(j: &mut JsonWriter, problems: &[Problem]) {
    j.array_field("problems");
    for p in problems {
        j.begin_object();
        j.str_field("level", p.level.name());
        j.str_field("file", p.file);
        j.u64_field("line", u64::from(p.line));
        j.u64_field("column", u64::from(p.column));
        j.str_field("code", p.code);
        j.str_field("message", &p.message);
        j.end_object();
    }
    j.end_array();
}

/// The problems `project check` reports for the project bound to `session`: the binary's
/// SHA-256 against the project's (`sha`), then every finding.
pub(crate) fn check_problems(session: &Session, sha: &str, force: bool) -> Vec<Problem> {
    let Some(bound) = session.project() else { return Vec::new() };
    let mut problems = Vec::new();
    if sha != bound.project.meta.sha256 {
        problems.push(Problem {
            level: if force { Level::Warning } else { Level::Error },
            file: fd_project::META_FILE,
            line: 0,
            column: 0,
            code: "binary",
            message: format!(
                "the binary's SHA-256 is {sha}, the project's {}: another binary",
                bound.project.meta.sha256
            ),
        });
    }
    problems.extend(findings(session));
    problems
}

/// The object of `project check --json` (CLI.md) for the project bound to `session`.
pub(crate) fn write_check_json(j: &mut JsonWriter, session: &Session, problems: &[Problem], sha: &str) {
    let errors = problems.iter().filter(|p| p.level == Level::Error).count();
    let warnings = problems.iter().filter(|p| p.level == Level::Warning).count();
    let notes = problems.len() - errors - warnings;
    let bound = session.project();
    let records = bound.map_or(0, |b| b.project.records);
    let subjects = bound
        .map_or(0, |b| b.project.state.keys().map(|k| &k.0).collect::<std::collections::BTreeSet<_>>().len());
    j.begin_object();
    j.bool_field("ok", errors == 0);
    j.u64_field("errors", errors as u64);
    j.u64_field("warnings", warnings as u64);
    j.u64_field("notes", notes as u64);
    j.u64_field("records", u64::from(records));
    j.u64_field("subjects", subjects as u64);
    j.bool_field("verified", bound.is_some_and(|b| !b.unverified && sha == b.project.meta.sha256));
    write_problems_json(j, problems);
    j.end_object();
}

pub(crate) fn cmd_check(args: &Args) -> Result<ExitCode, Failure> {
    let dir = need_project(args)?;
    let mut session = bare_session(args)?;
    let (project, unverified) = read_project(args, &session, &dir)?;
    // The identity the project records, in full (every other command compares the quick hash).
    let sha = fd_project::sha256::hex(session.image().data());
    session.set_project(Some(Arc::new(project)), unverified);
    let problems = check_problems(&session, &sha, args.has("--force"));
    let errors = problems.iter().filter(|p| p.level == Level::Error).count();
    if args.has("--json") {
        let mut j = JsonWriter::new();
        write_check_json(&mut j, &session, &problems, &sha);
        out(&j.finish())?;
    } else {
        let warnings = problems.iter().filter(|p| p.level == Level::Warning).count();
        let notes = problems.len() - errors - warnings;
        let bound = session.project();
        let records = bound.map_or(0, |b| b.project.records);
        let subjects = bound.map_or(0, |b| {
            b.project.state.keys().map(|k| &k.0).collect::<std::collections::BTreeSet<_>>().len()
        });
        let mut text = String::new();
        for p in &problems {
            let _ = writeln!(text, "{p}");
        }
        let _ = writeln!(
            text,
            "{}: {records} records on {subjects} subjects; {errors} errors, {warnings} warnings, {notes} notes{}",
            dir.display(),
            if unverified { "; applied to another binary (unverified)" } else { "" }
        );
        out(&text)?;
    }
    Ok(if errors == 0 { ExitCode::SUCCESS } else { ExitCode::from(EXIT_FAILURES) })
}

// ---- status ----

/// What `project status` counts.
pub(crate) struct Status {
    by_user: u64,
    by_image: u64,
    unnamed: u64,
    user_globals: u64,
    symbols: u64,
    errors: u64,
}

pub(crate) fn status(session: &Session) -> Option<Status> {
    let bound = session.project()?;
    let names = session.names();
    let (mut by_user, mut by_image, mut unnamed) = (0u64, 0u64, 0u64);
    for f in session.functions() {
        match names.function_name(f.id).source {
            Some(fd_pipeline::NameSource::User) => by_user += 1,
            Some(_) => by_image += 1,
            None => unnamed += 1,
        }
    }
    let user_globals = bound.globals().filter(|(_, g)| g.name.is_some()).count() as u64;
    let symbols =
        session.image().symbols().filter(|s| s.kind == fd_pipeline::SymbolKind::Object).count() as u64;
    let errors = findings(session).iter().filter(|p| p.level == Level::Error).count() as u64;
    Some(Status { by_user, by_image, unnamed, user_globals, symbols, errors })
}

/// The object of `project status --json` (CLI.md).
pub(crate) fn write_status_json(j: &mut JsonWriter, session: &Session, st: &Status) {
    let Some(bound) = session.project() else { return };
    let store = bound.store();
    let records: Vec<_> = store.records.iter().filter(|r| !r.name.is_empty()).collect();
    let members: usize = records.iter().map(|r| r.members.len()).sum();
    j.begin_object();
    j.object_field("records");
    for ((kind, prop), n) in &bound.project.counts() {
        j.u64_field(&format!("{kind}.{prop}"), u64::from(*n));
    }
    j.end_object();
    j.object_field("functions");
    j.u64_field("total", st.by_user + st.by_image + st.unnamed);
    j.u64_field("named_by_project", st.by_user);
    j.u64_field("named_by_image", st.by_image);
    j.u64_field("unnamed", st.unnamed);
    j.end_object();
    j.object_field("globals");
    j.u64_field("named_by_project", st.user_globals);
    j.u64_field("data_symbols", st.symbols);
    j.end_object();
    j.object_field("types");
    j.u64_field("structs", records.iter().filter(|r| !r.is_union).count() as u64);
    j.u64_field("unions", records.iter().filter(|r| r.is_union).count() as u64);
    j.u64_field("members", members as u64);
    j.u64_field("enums", store.enums.iter().filter(|e| !e.name.is_empty()).count() as u64);
    j.u64_field("typedefs", store.typedefs.len() as u64);
    j.end_object();
    j.u64_field("defs", bound.project.defs.len() as u64);
    j.u64_field("errors", st.errors);
    j.end_object();
}

pub(crate) fn cmd_status(args: &Args) -> Result<ExitCode, Failure> {
    need_project(args)?;
    let session = crate::open_session(args)?;
    let Some(st) = status(&session) else { return Err(failure("no project")) };
    let Some(bound) = session.project() else { return Err(failure("no project")) };
    if args.has("--json") {
        let mut j = JsonWriter::new();
        write_status_json(&mut j, &session, &st);
        out(&j.finish())?;
        return Ok(ExitCode::SUCCESS);
    }
    let store = bound.store();
    let records: Vec<_> = store.records.iter().filter(|r| !r.name.is_empty()).collect();
    let members: usize = records.iter().map(|r| r.members.len()).sum();
    let (by_user, by_image, unnamed) = (st.by_user, st.by_image, st.unnamed);
    let mut text = String::new();
    let total = (by_user + by_image + unnamed).max(1);
    let _ = writeln!(text, "project {}", bound.project.dir.display());
    let _ = writeln!(
        text,
        "functions  {} in all: {by_user} named by the project ({:.1} %), {by_image} by the image or its debug information, {unnamed} unnamed (sub_...)",
        by_user + by_image + unnamed,
        100.0 * by_user as f64 / total as f64
    );
    let _ = writeln!(
        text,
        "globals    {} named by the project; {} data symbols in the image",
        st.user_globals, st.symbols
    );
    let _ = writeln!(
        text,
        "types      {} structs, {} unions, {members} members; {} enums, {} typedefs",
        records.iter().filter(|r| !r.is_union).count(),
        records.iter().filter(|r| r.is_union).count(),
        store.enums.iter().filter(|e| !e.name.is_empty()).count(),
        store.typedefs.len()
    );
    let _ = writeln!(text, "defs       {} register/constant #define entries", bound.project.defs.len());
    let _ = write!(text, "records   ");
    for ((kind, prop), n) in &bound.project.counts() {
        let _ = write!(text, " {kind}.{prop} {n},");
    }
    text.pop();
    let _ = writeln!(
        text,
        "\n           {} lines read, {} replaced by a later record, {} retracted",
        bound.project.records, bound.project.shadowed, bound.project.retracted
    );
    let _ = writeln!(
        text,
        "problems   {} errors (fast-decomp project check {} lists everything)",
        st.errors, args.file
    );
    out(&text)?;
    Ok(ExitCode::SUCCESS)
}

// ---- compact ----

pub(crate) fn cmd_compact(args: &Args) -> Result<ExitCode, Failure> {
    let dir = need_project(args)?;
    let session = bare_session(args)?;
    let (project, _) = read_project(args, &session, &dir)?;
    let unreadable: Vec<&Problem> = project
        .problems
        .iter()
        .filter(|p| {
            p.file == fd_project::ANNOTATIONS_FILE && p.level == Level::Error && is_line_error(p.code)
        })
        .collect();
    if !unreadable.is_empty() && !args.has("--force") {
        let mut message = format!(
            "{} lines of annotations.jsonl do not read and would be lost: fix them (or pass --force to drop them)",
            unreadable.len()
        );
        for p in unreadable.iter().take(20) {
            let _ = write!(message, "\n  {p}");
        }
        return Err(failure(message));
    }
    let before = std::fs::metadata(dir.join(fd_project::ANNOTATIONS_FILE)).map_or(0, |m| m.len());
    project.compact().map_err(|e| failure(format!("cannot rewrite annotations.jsonl: {e}")))?;
    let after = std::fs::metadata(dir.join(fd_project::ANNOTATIONS_FILE)).map_or(0, |m| m.len());
    let lines = project.compacted().lines().count();
    out(&format!(
        "{}: {} lines read, {lines} written ({} replaced and {} retracted values dropped, {} unreadable lines dropped); {before} -> {after} bytes\n",
        dir.join(fd_project::ANNOTATIONS_FILE).display(),
        project.records,
        project.shadowed,
        project.retracted,
        unreadable.len()
    ))?;
    Ok(ExitCode::SUCCESS)
}

/// The codes of lines that do not read as records (as opposed to records that do not apply).
fn is_line_error(code: &str) -> bool {
    matches!(code, "json" | "schema" | "unknown-key" | "address" | "name" | "not-supported" | "too-long")
}

// ---- annotate ----

/// The record the command line describes.
fn record_from_args(args: &Args) -> Result<Record, Failure> {
    let kind = args.rest.first().map(String::as_str).unwrap_or("");
    let target = |k: usize, what: &str| -> Result<&str, Failure> {
        args.rest
            .get(k)
            .map(String::as_str)
            .ok_or_else(|| usage_error(format!("annotate {kind}: give {what}")))
    };
    let address = |k: usize, what: &str| -> Result<u64, Failure> {
        let text = target(k, what)?;
        parse_number(text)
            .ok_or_else(|| usage_error(format!("annotate {kind}: `{text}` is not an address (0x...)")))
    };
    let subject = match kind {
        "func" | "function" => Subject::Func(address(1, "the function's address")?),
        "global" => Subject::Global(address(1, "the global's address")?),
        "line" => Subject::Line(address(1, "the instruction's address")?),
        "field" => {
            let record = target(1, "the structure's name and the offset")?.to_string();
            let offset = address(2, "the offset (0x10)")?;
            Subject::Field { record, offset }
        }
        "param" => {
            let func = address(1, "the function's address and the parameter (2 or a2)")?;
            let text = target(2, "the parameter (2 or a2)")?;
            let index = text
                .strip_prefix('a')
                .unwrap_or(text)
                .parse::<u32>()
                .ok()
                .filter(|i| (1..=64).contains(i))
                .ok_or_else(|| {
                    usage_error(format!(
                        "annotate param: `{text}` is not a parameter (1 or a1 for the first)"
                    ))
                })?;
            Subject::Param { func, index }
        }
        "frame" | "local" => {
            let func = address(1, "the function's address and the frame offset (-0x18 or local_18)")?;
            let text = target(2, "the frame offset (-0x18 or local_18)")?;
            let offset = match text.strip_prefix("local_") {
                Some(hex) => i64::from_str_radix(hex, 16).map(|v| -v).ok(),
                None => match text.strip_prefix('-') {
                    Some(rest) => parse_number(rest).and_then(|v| i64::try_from(v).ok()).map(|v| -v),
                    None => parse_number(text).and_then(|v| i64::try_from(v).ok()),
                },
            }
            .ok_or_else(|| {
                usage_error(format!("annotate frame: `{text}` is not a frame offset (-0x18 or local_18)"))
            })?;
            Subject::Frame { func, offset }
        }
        "" => {
            return Err(usage_error(
                "annotate: say what to annotate: func ADDR, global ADDR, line ADDR, field STRUCT OFFSET, param FUNC N, frame FUNC OFFSET, types, defs; or --batch FILE",
            ));
        }
        other => {
            let known = ["func", "global", "line", "field", "param", "frame", "types", "defs"];
            let hint =
                record::suggest(other, known).map(|k| format!(" (did you mean `{k}`?)")).unwrap_or_default();
            return Err(usage_error(format!("annotate: `{other}` is not something to annotate{hint}")));
        }
    };
    let mut props = Vec::new();
    for (prop, flag) in
        [(Prop::Name, "--name"), (Prop::Sig, "--sig"), (Prop::Type, "--type"), (Prop::Comment, "--comment")]
    {
        if let Some(v) = args.value(flag) {
            props.push((prop, v.to_string()));
        }
    }
    Ok(Record {
        subject,
        props,
        delete: args.has("--delete"),
        by: args.value("--by").map(str::to_string),
        note: args.value("--note").map(str::to_string),
        fp: None,
        size: None,
    })
}

pub(crate) fn cmd_annotate(args: &Args) -> Result<ExitCode, Failure> {
    let dir = need_project(args)?;
    match args.rest.first().map(String::as_str) {
        Some("types") => return annotate_types(args, &dir),
        Some("defs") => return annotate_defs(args, &dir),
        _ => {}
    }
    // The inputs.
    let mut inputs: Vec<AnnotateInput> = Vec::new();
    match args.value("--batch") {
        Some(path) => {
            if !args.rest.is_empty() {
                return Err(usage_error(
                    "annotate --batch takes the records from the file, not from the command line",
                ));
            }
            let text = if path == "-" {
                let mut buf = String::new();
                std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)
                    .map_err(|e| failure(format!("cannot read standard input: {e}")))?;
                buf
            } else {
                std::fs::read_to_string(path).map_err(|e| usage_error(format!("cannot read {path}: {e}")))?
            };
            for (i, line) in text.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() || line.starts_with("//") {
                    continue;
                }
                inputs.push(fd_pipeline::input_line(format!("{path}:{}", i + 1), line));
            }
        }
        None => {
            let r = record_from_args(args)?;
            inputs.push(AnnotateInput {
                label: "the command line".to_string(),
                record: fd_pipeline::normalized(&r),
            });
        }
    }
    let session = bare_session(args)?;
    let (project, unverified) = read_project(args, &session, &dir)?;
    let result = fd_pipeline::annotate(&session, &dir, &project, unverified, &inputs, args.has("--dry-run"))
        .map_err(failure)?;
    out(&if args.has("--json") { result.json() } else { result.text() })?;
    Ok(if result.refused() == 0 { ExitCode::SUCCESS } else { ExitCode::from(EXIT_FAILURES) })
}

/// `annotate FILE types --decl "..."`: appends declarations to `types.h` when the result reads
/// without new errors.
fn annotate_types(args: &Args, dir: &Path) -> Result<ExitCode, Failure> {
    let Some(decl) = args.value("--decl") else {
        return Err(usage_error("annotate types: give the declarations with --decl \"struct X { ... };\""));
    };
    let session = bare_session(args)?;
    let (project, _) = read_project(args, &session, dir)?;
    let added =
        fd_pipeline::annotate_types(&session, dir, &project, decl, args.has("--dry-run")).map_err(failure)?;
    let list = if added.added.is_empty() { "nothing new".to_string() } else { added.added.join(", ") };
    match added.line {
        None => out(&format!("valid (dry run): would add {}\n", added.added.join(", ")))?,
        Some(line) => out(&format!("ok      types.h:{line}  added {list}\n"))?,
    }
    Ok(ExitCode::SUCCESS)
}

/// `annotate FILE defs (--header PATH.h | --dir DIR) [--prefix P] [--group G] [--include-small]`:
/// extracts `#define` integer constants and appends them to `defs.jsonl`.
fn annotate_defs(args: &Args, dir: &Path) -> Result<ExitCode, Failure> {
    let header = args.value("--header");
    let headers_dir = args.value("--dir");
    if header.is_none() == headers_dir.is_none() {
        return Err(usage_error("annotate defs: give exactly one of --header PATH.h or --dir HEADERS_DIR"));
    }
    let session = bare_session(args)?;
    let (project, _) = read_project(args, &session, dir)?;
    let seed_env: std::collections::HashMap<String, u64> =
        project.defs.entries().map(|e| (e.name.clone(), e.value)).collect();
    let opts = fd_project::ImportOptions {
        prefix: args.value("--prefix"),
        group: args.value("--group"),
        source: None,
        include_small: args.has("--include-small"),
    };
    let extracted = match (header, headers_dir) {
        (Some(path), None) => {
            let p = Path::new(path);
            if p.is_dir() {
                fd_project::defs::extract_c_dir(p, &opts, Some(&seed_env))
            } else {
                fd_project::defs::extract_c_file(p, &opts, Some(&seed_env))
            }
        }
        (None, Some(d)) => fd_project::defs::extract_c_dir(Path::new(d), &opts, Some(&seed_env)),
        _ => unreachable!(),
    }
    .map_err(usage_error)?;
    let imported =
        fd_pipeline::annotate_defs(dir, &project, extracted, args.has("--dry-run")).map_err(failure)?;
    if args.has("--json") {
        let mut j = JsonWriter::new();
        j.begin_object();
        j.bool_field("dry_run", imported.dry_run);
        j.u64_field("scanned", imported.stats.scanned_defines as u64);
        j.u64_field("imported", imported.stats.imported as u64);
        j.u64_field("written", imported.written as u64);
        j.u64_field("added", imported.added as u64);
        j.u64_field("updated", imported.updated as u64);
        j.u64_field("unchanged", imported.unchanged as u64);
        j.u64_field("skipped_function_like", imported.stats.skipped_function_like as u64);
        j.u64_field("skipped_small", imported.stats.skipped_small as u64);
        j.u64_field("skipped_prefix", imported.stats.skipped_prefix as u64);
        j.u64_field("skipped_unevaluable", imported.stats.skipped_unevaluable as u64);
        j.u64_field("total_defs", imported.total_defs as u64);
        j.end_object();
        out(&j.finish())?;
    } else {
        out(&format!(
            "ok      defs.jsonl  {} written ({} added, {} updated, {} unchanged; {} scanned, {} total defs){}\n",
            imported.written,
            imported.added,
            imported.updated,
            imported.unchanged,
            imported.stats.scanned_defines,
            imported.total_defs,
            if imported.dry_run { " (dry run: nothing written)" } else { "" }
        ))?;
    }
    Ok(ExitCode::SUCCESS)
}

/// `defs FILE [--name SUBSTR] [--value VAL] [--group GRP] [--json]`: queries loaded project defs.
pub(crate) fn cmd_defs(args: &Args) -> Result<ExitCode, Failure> {
    let dir = need_project(args)?;
    let session = bare_session(args)?;
    let (project, _) = read_project(args, &session, &dir)?;
    let value = match args.value("--value") {
        None => None,
        Some(v) => Some(
            parse_number(v)
                .ok_or_else(|| usage_error(format!("defs: --value `{v}` is not a hex or decimal integer")))?,
        ),
    };
    let rows = project.defs.query(args.value("--name"), value, args.value("--group"));
    if args.has("--json") {
        let mut j = JsonWriter::new();
        j.begin_object();
        j.u64_field("total", rows.len() as u64);
        j.array_field("defs");
        for e in &rows {
            j.begin_object();
            j.str_field("name", &e.name);
            j.str_field("value", &format!("{:#x}", e.value));
            match &e.group {
                Some(g) => j.str_field("group", g),
                None => j.null_field("group"),
            }
            match &e.source {
                Some(s) => j.str_field("source", s),
                None => j.null_field("source"),
            }
            j.end_object();
        }
        j.end_array();
        j.end_object();
        out(&j.finish())?;
    } else {
        let mut text = String::from("value\tname\tgroup\tsource\n");
        for e in &rows {
            let _ = writeln!(
                text,
                "{:#x}\t{}\t{}\t{}",
                e.value,
                e.name,
                e.group.as_deref().unwrap_or("-"),
                e.source.as_deref().unwrap_or("-")
            );
        }
        out(&text)?;
    }
    Ok(ExitCode::SUCCESS)
}
