//! CLI handlers for `fast-decomp diff` and `fast-decomp container`.

use std::io::{self, Write};
use std::process::ExitCode;

use fd_diff::{DiffOptions, diff_function, diff_sessions};
use fd_pipeline::Options;

use crate::{Args, Failure, usage_error};

/// `fast-decomp diff FILE_A FILE_B [--function NAME] [--only-changed] [--limit N] [--json]`
pub(crate) fn cmd_diff(args: &Args) -> Result<ExitCode, Failure> {
    let Some(file_b) = args.rest.first() else {
        return Err(usage_error("diff: give two binary paths: fast-decomp diff BIN_A BIN_B"));
    };
    let opts_a = args.options()?;
    let opts_b = Options { project_dir: None, project: None, ..opts_a.clone() };

    let session_a =
        fd_pipeline::open(&args.file, &opts_a).map_err(|e| usage_error(format!("{}: {e}", args.file)))?;
    let session_b = fd_pipeline::open(file_b, &opts_b).map_err(|e| usage_error(format!("{file_b}: {e}")))?;

    let diff_opts = DiffOptions::default();
    let summary = diff_sessions(&session_a, &session_b, &args.file, file_b, &diff_opts);

    let json = args.has("--json");
    let only_changed = args.has("--only-changed");
    let limit = (args.number("--limit", 100)? as usize).max(1);

    let out = if let Some(query) = args.value("--function") {
        let Some(fdiff) = diff_function(&session_a, &session_b, &summary, query, diff_opts.context_lines)
        else {
            return Err(usage_error(format!(
                "diff: no function `{query}` found in {} or {file_b}",
                args.file
            )));
        };
        if json { fdiff.to_json(false) } else { fdiff.to_text() }
    } else if json {
        summary.to_json(false, only_changed, limit)
    } else {
        summary.to_text(only_changed, limit)
    };

    let mut stdout = io::stdout().lock();
    stdout
        .write_all(out.as_bytes())
        .map_err(|e| Failure { message: format!("write failed: {e}"), code: 1 })?;
    Ok(ExitCode::SUCCESS)
}

/// `fast-decomp container FILE [--extract DIR] [--json]`
pub(crate) fn cmd_container(args: &Args) -> Result<ExitCode, Failure> {
    let (data, report) =
        fd_containers::inspect_file(&args.file).map_err(|e| usage_error(format!("{}: {e}", args.file)))?;
    let extracted = if let Some(dir) = args.value("--extract") {
        fd_containers::extract_slices(&data, &report, dir)
            .map_err(|e| Failure { message: format!("extract to {dir}: {e}"), code: 1 })?
    } else {
        Vec::new()
    };

    let out = if args.has("--json") { report.to_json(false, &extracted) } else { report.to_text(&extracted) };
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(out.as_bytes())
        .map_err(|e| Failure { message: format!("write failed: {e}"), code: 1 })?;
    Ok(ExitCode::SUCCESS)
}
