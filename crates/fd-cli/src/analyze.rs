//! CLI handlers for `fast-decomp deobf`, `fast-decomp slice`, and `fast-decomp trace`.

use std::path::Path;
use std::process::ExitCode;

use fd_deobf::DeobfOptions;
use fd_pipeline::{FuncOptions, TextOptions, fd_project};
use fd_slice::{SliceDirection, SliceOptions};

use crate::{Args, EXIT_FAILURES, Failure, open_session, out, select, usage_error};

fn fail(message: impl Into<String>) -> Failure {
    Failure { message: message.into(), code: EXIT_FAILURES }
}

fn split_csv(raw: Option<&str>) -> Vec<String> {
    match raw {
        None => Vec::new(),
        Some(s) => s.split(',').map(str::trim).filter(|item| !item.is_empty()).map(str::to_string).collect(),
    }
}

/// `fast-decomp deobf FILE (--function NAME | --address VA) [--no-mba] [--no-opaque] [--no-cff] [--emu-strings] [--resolve-hashes] [--json] [--jobs N]`
pub(crate) fn cmd_deobf(args: &Args) -> Result<ExitCode, Failure> {
    let session = open_session(args)?;
    let id = select(&session, args)?;
    let mut worker = session.new_worker();
    let opts = DeobfOptions {
        mba_simplify: !args.has("--no-mba"),
        fold_opaque: !args.has("--no-opaque"),
        detect_cff: !args.has("--no-cff"),
        emu_strings: true,
        resolve_hashes: true,
        verify_equiv: true,
        max_emu_steps: 4096,
    };
    // Respect explicit flags if passed (both default to enabled unless caller only disables others).
    let _ = (args.has("--emu-strings"), args.has("--resolve-hashes"));
    let report = fd_deobf::analyze_function(&session, id, &mut worker, &opts).map_err(fail)?;
    let text = if args.has("--json") { format!("{}\n", report.to_json()) } else { report.to_text() };
    out(&text)?;
    Ok(ExitCode::SUCCESS)
}

/// `fast-decomp slice FILE [--function NAME | --address VA] [--direction backward|forward|dataflow] [--var NAME] [--profile io-memory|command-exec|config-flow] [--source CSV] [--sink CSV] [--depth N] [--json] [--jobs N]`
pub(crate) fn cmd_slice(args: &Args) -> Result<ExitCode, Failure> {
    let session = open_session(args)?;
    let has_target = args.value("--function").is_some() || args.value("--address").is_some();
    let direction = match args.value("--direction") {
        Some("backward") => SliceDirection::Backward,
        Some("forward") => SliceDirection::Forward,
        Some("dataflow") => SliceDirection::Dataflow,
        Some(other) => {
            return Err(usage_error(format!(
                "--direction: expected backward, forward, or dataflow, found `{other}`"
            )));
        }
        None => {
            if args.value("--profile").is_some()
                || args.value("--source").is_some()
                || args.value("--sink").is_some()
                || !has_target
            {
                SliceDirection::Dataflow
            } else {
                SliceDirection::Backward
            }
        }
    };

    let target_id = if has_target { Some(select(&session, args)?) } else { None };
    let opts = SliceOptions {
        direction,
        target_var: args.value("--var").map(str::to_string),
        target_inst_va: None,
        sources: split_csv(args.value("--source")),
        sinks: split_csv(args.value("--sink")),
        profile: args.value("--profile").map(str::to_string),
        max_depth: args.number("--depth", 4)? as usize,
        max_paths: args.number("--limit", 40)? as usize,
    };

    let report = match direction {
        SliceDirection::Dataflow => fd_slice::trace_dataflow(&session, target_id, &opts).map_err(fail)?,
        SliceDirection::Backward | SliceDirection::Forward => {
            let id = target_id.ok_or_else(|| {
                usage_error("slice: backward/forward slicing requires --function NAME or --address VA")
            })?;
            let mut worker = session.new_worker();
            fd_slice::slice_function(&session, id, &mut worker, &opts).map_err(fail)?
        }
    };
    let text = if args.has("--json") { format!("{}\n", report.to_json()) } else { report.to_text() };
    out(&text)?;
    Ok(ExitCode::SUCCESS)
}

/// `fast-decomp trace FILE (import|diff|annotate) [--trace PATH] [--trace-a PATH] [--trace-b PATH] [--name LABEL] [--function NAME | --address VA] [--json] [--jobs N]`
pub(crate) fn cmd_trace(args: &Args) -> Result<ExitCode, Failure> {
    let sub = args.rest.first().map(String::as_str).unwrap_or("import");
    let session = open_session(args)?;
    let image_base = session.image().image_base();
    let mod_hint = Path::new(&args.file).file_name().and_then(|s| s.to_str());
    let project_dir = args
        .project_dir()?
        .or_else(|| Some(fd_project::default_dir(Path::new(&args.file))));
    let json = args.has("--json");

    match sub {
        "import" => {
            let trace_path = args
                .value("--trace")
                .or_else(|| args.value("--trace-a"))
                .ok_or_else(|| usage_error("trace import: requires --trace PATH"))?;
            let mut trace = fd_trace::load_trace(Path::new(trace_path), image_base, mod_hint)
                .map_err(usage_error)?;
            if let Some(label) = args.value("--name") {
                trace.name = label.to_string();
            }
            let report = fd_trace::import_trace(&session, &mut trace, project_dir.as_deref()).map_err(fail)?;
            let text = if json { format!("{}\n", report.to_json()) } else { report.to_text() };
            out(&text)?;
            Ok(ExitCode::SUCCESS)
        }
        "diff" => {
            let path_a = args
                .value("--trace-a")
                .ok_or_else(|| usage_error("trace diff: requires --trace-a PATH_OR_NAME"))?;
            let path_b = args
                .value("--trace-b")
                .ok_or_else(|| usage_error("trace diff: requires --trace-b PATH_OR_NAME"))?;
            let trace_a =
                fd_trace::load_saved_or_file(path_a, project_dir.as_deref(), image_base, mod_hint)
                    .map_err(usage_error)?;
            let trace_b =
                fd_trace::load_saved_or_file(path_b, project_dir.as_deref(), image_base, mod_hint)
                    .map_err(usage_error)?;
            let report = fd_trace::diff_traces(&session, &trace_a, &trace_b);
            let text = if json { format!("{}\n", report.to_json()) } else { report.to_text() };
            out(&text)?;
            Ok(ExitCode::SUCCESS)
        }
        "annotate" => {
            let path_a = args
                .value("--trace")
                .or_else(|| args.value("--trace-a"))
                .ok_or_else(|| usage_error("trace annotate: requires --trace PATH (or --trace-a)"))?;
            let trace_a =
                fd_trace::load_saved_or_file(path_a, project_dir.as_deref(), image_base, mod_hint)
                    .map_err(usage_error)?;
            let trace_b = match args.value("--trace-b") {
                Some(pb) => Some(
                    fd_trace::load_saved_or_file(pb, project_dir.as_deref(), image_base, mod_hint)
                        .map_err(usage_error)?,
                ),
                None => None,
            };
            let id = select(&session, args)?;
            let func_va = session.program().function(id).entry().0;
            let mut worker = session.new_worker();
            let fopts = FuncOptions { verify: None, text: TextOptions { addresses: true } };
            let output = session.decompile_one(id, &mut worker, &fopts);
            let annotated = fd_trace::annotate_c_text(output.text, func_va, &trace_a, trace_b.as_ref());
            if json {
                let mut j = fd_pipeline::JsonWriter::compact();
                j.begin_object();
                j.str_field("function", &session.plain_name(id));
                j.str_field("address", &format!("{func_va:#x}"));
                j.str_field("trace_a", &trace_a.name);
                if let Some(tb) = &trace_b {
                    j.str_field("trace_b", &tb.name);
                }
                j.str_field("text", &annotated);
                j.end_object();
                out(&format!("{}\n", j.into_line()))?;
            } else {
                out(&annotated)?;
            }
            Ok(ExitCode::SUCCESS)
        }
        other => Err(usage_error(format!(
            "trace: expected import, diff, or annotate after FILE, found `{other}`"
        ))),
    }
}

/// `fast-decomp extract FILE (--function NAME | --address VA) [--depth N] [--max-functions N] [--no-verify] [--vectors N] [--compile-check] [--out PATH] [--json] [--jobs N]`
pub(crate) fn cmd_extract(args: &Args) -> Result<ExitCode, Failure> {
    let session = open_session(args)?;
    let id = select(&session, args)?;
    let opts = fd_extract::ExtractOptions {
        max_depth: args.number("--depth", 3)? as usize,
        max_functions: args.number("--max-functions", 16)? as usize,
        verify: !args.has("--no-verify"),
        verify_vectors: args.number("--vectors", 64)? as u32,
        compile_check: args.has("--compile-check"),
    };
    let report = fd_extract::extract_function(&session, id, &opts).map_err(fail)?;
    if let Some(out_path) = args.value("--out") {
        std::fs::write(out_path, &report.c_source)
            .map_err(|e| fail(format!("cannot write {out_path}: {e}")))?;
    }
    let text = if args.has("--json") { format!("{}\n", report.to_json()) } else { report.to_text() };
    out(&text)?;
    Ok(ExitCode::SUCCESS)
}

/// `fast-decomp migrate OLD_BIN NEW_BIN [--old-project DIR] [--new-project DIR] [--min-confidence PCT] [--dry-run] [--force] [--json] [--jobs N]`
pub(crate) fn cmd_migrate(args: &Args) -> Result<ExitCode, Failure> {
    let Some(new_bin) = args.rest.first() else {
        return Err(usage_error("migrate: give two binary paths: fast-decomp migrate OLD_BIN NEW_BIN"));
    };
    let old_path = Path::new(&args.file);
    let new_path = Path::new(new_bin);
    let old_proj = match args.value("--old-project") {
        Some(d) => std::path::PathBuf::from(d),
        None => fd_project::default_dir(old_path),
    };
    let new_proj = match args.value("--new-project") {
        Some(d) => std::path::PathBuf::from(d),
        None => fd_project::default_dir(new_path),
    };
    let mut base_opts = args.options()?;
    base_opts.project = None;
    base_opts.project_dir = None;
    let old_session =
        fd_pipeline::open(old_path, &base_opts).map_err(|e| usage_error(format!("{}: {e}", args.file)))?;
    let new_session =
        fd_pipeline::open(new_path, &base_opts).map_err(|e| usage_error(format!("{new_bin}: {e}")))?;

    let min_conf = match args.value("--min-confidence") {
        Some(s) => s
            .parse::<f64>()
            .map_err(|_| usage_error(format!("--min-confidence: invalid float `{s}`")))?,
        None => 0.70,
    };
    let opts = fd_migrate::MigrateOptions {
        dry_run: args.has("--dry-run"),
        min_confidence: min_conf,
        force_overwrite: args.has("--force"),
    };
    let report = fd_migrate::migrate_project(
        &old_session,
        &new_session,
        old_path,
        new_path,
        &old_proj,
        &new_proj,
        &opts,
    )
    .map_err(fail)?;
    let text = if args.has("--json") { format!("{}\n", report.to_json()) } else { report.to_text() };
    out(&text)?;
    Ok(ExitCode::SUCCESS)
}

/// `fast-decomp sig-info FILE [--json]`
pub(crate) fn cmd_sig_info(args: &Args) -> Result<ExitCode, Failure> {
    let report = fd_sig::inspect_file(Path::new(&args.file))
        .map_err(|e| usage_error(format!("{}: {e}", args.file)))?;
    let text = if args.has("--json") { format!("{}\n", report.to_json()) } else { report.to_text() };
    out(&text)?;
    Ok(ExitCode::SUCCESS)
}
