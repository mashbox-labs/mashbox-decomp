//! Trace import, persistence, differential coverage analysis, and C source annotation.

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use fd_core::Va;
use fd_discover::FuncId;
use fd_pipeline::Session;
use rustc_hash::FxHashMap;

use crate::drcov::parse_u64_addr;
use crate::json_trace::{merge_indirect_calls, trace_to_json};
use crate::{
    FuncCoverage, IndirectCallEdge, TraceData, TraceDiffReport, TraceImportReport, load_trace,
};

const TOP_FUNCTIONS_LIMIT: usize = 20;

/// Fast VA -> `FuncId` index matching `Session::select(Selector::Address(Va(va)))`.
pub(crate) struct AddrIndex<'s> {
    session: &'s Session,
    /// Sorted by `(start, func_id)`.
    blocks: Vec<(u64, u64, FuncId)>,
    /// Prefix maximum of `end` over `blocks[..=i]`.
    prefix_max_end: Vec<u64>,
}

impl<'s> AddrIndex<'s> {
    pub(crate) fn build(session: &'s Session) -> Self {
        let program = session.program();
        let mut blocks = Vec::new();
        for f in program.functions() {
            let id = f.id();
            for (start, end) in f.block_ranges() {
                if start.0 < end.0 {
                    blocks.push((start.0, end.0, id));
                }
            }
        }
        blocks.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0).then_with(|| a.2.as_u32().cmp(&b.2.as_u32()))
        });

        let mut prefix_max_end = Vec::with_capacity(blocks.len());
        let mut cur_max = 0u64;
        for &(_, end, _) in &blocks {
            if end > cur_max {
                cur_max = end;
            }
            prefix_max_end.push(cur_max);
        }

        Self { session, blocks, prefix_max_end }
    }

    pub(crate) fn lookup(&self, va: u64) -> Option<FuncId> {
        if let Some(id) = self.session.program().function_at(Va(va)) {
            return Some(id);
        }
        let idx = self.blocks.partition_point(|b| b.0 <= va);
        if idx == 0 {
            return None;
        }
        let mut best: Option<FuncId> = None;
        let mut i = idx;
        while i > 0 {
            i -= 1;
            if self.prefix_max_end[i] <= va {
                break;
            }
            let (start, end, id) = self.blocks[i];
            if start <= va && va < end {
                best = Some(match best {
                    Some(prev) if prev.as_u32() <= id.as_u32() => prev,
                    _ => id,
                });
            }
        }
        best
    }
}

/// Resolves block VAs and indirect calls against `session` and optionally persists normalized JSON
/// into `<project_dir>/traces/<name>.json`.
pub fn import_trace(
    session: &Session,
    trace: &mut TraceData,
    save_dir: Option<&Path>,
) -> Result<TraceImportReport, String> {
    trace.executed_blocks.sort_unstable();
    trace.executed_blocks.dedup();
    trace.indirect_calls = merge_indirect_calls(std::mem::take(&mut trace.indirect_calls));

    let index = AddrIndex::build(session);

    // Resolve indirect calls against `session`.
    for edge in &mut trace.indirect_calls {
        if let Some(id) = index.lookup(edge.from_va) {
            edge.from_func = Some(session.plain_name(id));
        }
        if let Some(id) = index.lookup(edge.to_va) {
            edge.to_func = Some(session.plain_name(id));
        }
    }

    // Group executed block VAs by owning function.
    let by_func = map_blocks_by_func(&index, &trace.executed_blocks);
    let mapped_functions = by_func.len();

    let mut coverages: Vec<FuncCoverage> = by_func
        .into_iter()
        .map(|(id, vas)| {
            let func_va = session.program().function(id).entry().0;
            let name = session.plain_name(id);
            let blocks_a = vas.len();
            FuncCoverage {
                func_va,
                name,
                blocks_a,
                blocks_b: 0,
                executed_vas: vas,
            }
        })
        .collect();

    coverages.sort_unstable_by(|a, b| {
        b.blocks_a
            .cmp(&a.blocks_a)
            .then_with(|| a.func_va.cmp(&b.func_va))
    });
    coverages.truncate(TOP_FUNCTIONS_LIMIT);

    // Optional persistence to `<project_dir>/traces/<name>.json`.
    let saved_path = if let Some(dir) = save_dir {
        let traces_dir = resolve_traces_dir(dir);
        std::fs::create_dir_all(&traces_dir).map_err(|e| {
            format!("cannot create traces directory `{}`: {e}", traces_dir.display())
        })?;
        let stem = sanitize_trace_name(&trace.name);
        let out_path = traces_dir.join(format!("{stem}.json"));
        let json_text = trace_to_json(trace);
        std::fs::write(&out_path, json_text)
            .map_err(|e| format!("cannot write trace `{}`: {e}", out_path.display()))?;
        Some(out_path.to_string_lossy().into_owned())
    } else {
        None
    };

    Ok(TraceImportReport {
        name: trace.name.clone(),
        format: trace.format.clone(),
        saved_path,
        total_blocks: trace.executed_blocks.len(),
        mapped_functions,
        indirect_calls: trace.indirect_calls.len(),
        top_functions: coverages,
    })
}

/// Loads a saved trace from `<project_dir>/traces/<name>.json` or a direct file path.
pub fn load_saved_or_file(
    path_or_name: &str,
    project_dir: Option<&Path>,
    image_base: u64,
    module_hint: Option<&str>,
) -> Result<TraceData, String> {
    let direct = Path::new(path_or_name);
    if direct.is_file() {
        return load_trace(direct, image_base, module_hint);
    }

    if let Some(dir) = project_dir {
        let traces_dir = resolve_traces_dir(dir);
        let mut candidates = Vec::new();
        let trimmed = path_or_name.trim();

        if !trimmed.is_empty() {
            let stem = trimmed.strip_suffix(".json").unwrap_or(trimmed);
            let safe_stem = sanitize_trace_name(stem);
            candidates.push(traces_dir.join(format!("{safe_stem}.json")));

            if is_single_normal_component(trimmed) {
                let raw_candidate = traces_dir.join(trimmed);
                if !candidates.contains(&raw_candidate) {
                    candidates.push(raw_candidate);
                }
            }
        }

        for candidate in &candidates {
            if candidate.is_file() {
                return load_trace(candidate, image_base, module_hint);
            }
        }

        return Err(format!(
            "trace `{path_or_name}` not found as file or in `{}`",
            traces_dir.display()
        ));
    }

    Err(format!("trace file not found: `{path_or_name}`"))
}

/// Computes differential function and block coverage between two traces on `session`.
pub fn diff_traces(session: &Session, trace_a: &TraceData, trace_b: &TraceData) -> TraceDiffReport {
    let index = AddrIndex::build(session);

    let map_a = map_blocks_by_func(&index, &trace_a.executed_blocks);
    let map_b = map_blocks_by_func(&index, &trace_b.executed_blocks);

    let mut only_in_a = Vec::new();
    let mut only_in_b = Vec::new();
    let mut shared = Vec::new();

    for (&id, vas_a) in &map_a {
        let func_va = session.program().function(id).entry().0;
        let name = session.plain_name(id);
        match map_b.get(&id) {
            Some(vas_b) => {
                let mut union = Vec::with_capacity(vas_a.len() + vas_b.len());
                union.extend_from_slice(vas_a);
                union.extend_from_slice(vas_b);
                union.sort_unstable();
                union.dedup();
                shared.push(FuncCoverage {
                    func_va,
                    name,
                    blocks_a: vas_a.len(),
                    blocks_b: vas_b.len(),
                    executed_vas: union,
                });
            }
            None => {
                only_in_a.push(FuncCoverage {
                    func_va,
                    name,
                    blocks_a: vas_a.len(),
                    blocks_b: 0,
                    executed_vas: vas_a.clone(),
                });
            }
        }
    }

    for (&id, vas_b) in &map_b {
        if !map_a.contains_key(&id) {
            let func_va = session.program().function(id).entry().0;
            let name = session.plain_name(id);
            only_in_b.push(FuncCoverage {
                func_va,
                name,
                blocks_a: 0,
                blocks_b: vas_b.len(),
                executed_vas: vas_b.clone(),
            });
        }
    }

    only_in_a.sort_unstable_by(|a, b| {
        b.blocks_a
            .cmp(&a.blocks_a)
            .then_with(|| a.func_va.cmp(&b.func_va))
    });
    only_in_b.sort_unstable_by(|a, b| {
        b.blocks_b
            .cmp(&a.blocks_b)
            .then_with(|| a.func_va.cmp(&b.func_va))
    });
    shared.sort_unstable_by(|a, b| {
        b.executed_vas
            .len()
            .cmp(&a.executed_vas.len())
            .then_with(|| (b.blocks_a + b.blocks_b).cmp(&(a.blocks_a + a.blocks_b)))
            .then_with(|| a.func_va.cmp(&b.func_va))
    });

    let indirect_targets_a = resolve_indirect_edges(session, &index, &trace_a.indirect_calls);
    let indirect_targets_b = resolve_indirect_edges(session, &index, &trace_b.indirect_calls);

    let summary = format!(
        "{} ({} blocks) vs {} ({} blocks): {} only in A, {} only in B, {} shared; indirect calls: {} in A, {} in B",
        trace_a.name,
        trace_a.executed_blocks.len(),
        trace_b.name,
        trace_b.executed_blocks.len(),
        only_in_a.len(),
        only_in_b.len(),
        shared.len(),
        indirect_targets_a.len(),
        indirect_targets_b.len(),
    );

    TraceDiffReport {
        trace_a: trace_a.name.clone(),
        trace_b: trace_b.name.clone(),
        total_blocks_a: trace_a.executed_blocks.len(),
        total_blocks_b: trace_b.executed_blocks.len(),
        only_in_a,
        only_in_b,
        shared,
        indirect_targets_a,
        indirect_targets_b,
        summary,
    }
}

/// Annotates decompiled C text with trace coverage and observed indirect call targets.
pub fn annotate_c_text(
    c_text: &str,
    func_va: u64,
    trace_a: &TraceData,
    trace_b: Option<&TraceData>,
) -> String {
    let meta = extract_c_metadata(c_text, func_va);

    let hits_a = count_func_hits(trace_a, func_va, &meta);
    let hits_b = trace_b.map(|tb| count_func_hits(tb, func_va, &meta));

    let edges_a = collect_func_indirect_edges(trace_a, func_va, &meta);
    let edges_b = trace_b
        .map(|tb| collect_func_indirect_edges(tb, func_va, &meta))
        .unwrap_or_default();

    let has_coverage = hits_a > 0 || hits_b.is_some_and(|n| n > 0);
    let has_indirect = !edges_a.is_empty() || !edges_b.is_empty();
    if !has_coverage && !has_indirect {
        return c_text.to_string();
    }

    // Group indirect edges by `from_va` for inline annotation on lines carrying `// 0x...`.
    let mut by_site: FxHashMap<u64, Vec<(&IndirectCallEdge, Option<&'static str>)>> =
        FxHashMap::default();
    let multi = trace_b.is_some();
    for edge in &edges_a {
        by_site
            .entry(edge.from_va)
            .or_default()
            .push((edge, multi.then_some("A")));
    }
    for edge in &edges_b {
        by_site
            .entry(edge.from_va)
            .or_default()
            .push((edge, Some("B")));
    }

    let mut annotated_sites: FxHashMap<u64, bool> = FxHashMap::default();
    let mut body = String::with_capacity(c_text.len() + 256);

    for chunk in c_text.split_inclusive('\n') {
        let (line, nl) = match chunk.strip_suffix('\n') {
            Some(l) => (l, "\n"),
            None => (chunk, ""),
        };
        let (line_no_cr, cr) = match line.strip_suffix('\r') {
            Some(l) => (l, "\r"),
            None => (line, ""),
        };

        if let Some(va) = parse_stmt_provenance_va(line_no_cr)
            && let Some(site_edges) = by_site.get(&va)
        {
            annotated_sites.insert(va, true);
            body.push_str(line_no_cr);
            body.push_str(" /* indirect -> ");
            write_targets_list(&mut body, site_edges);
            body.push_str(" */");
            body.push_str(cr);
            body.push_str(nl);
        } else {
            body.push_str(chunk);
        }
    }

    let mut header = String::new();
    if has_coverage {
        match hits_b {
            Some(hb) => {
                let part_a = format_hit_part("A", hits_a);
                let part_b = format_hit_part("B", hb);
                let _ = writeln!(header, "/* trace: {part_a}, {part_b} */");
            }
            None => {
                let part_a = format_hit_part("A", hits_a);
                let _ = writeln!(header, "/* trace: {part_a} */");
            }
        }
    }

    // Any indirect call edges for this function whose `from_va` was not annotated inline
    // (for instance when `--addresses` was not enabled) get a concise top-of-function block.
    let mut unannotated: Vec<(&IndirectCallEdge, Option<&'static str>)> = Vec::new();
    for edge in &edges_a {
        if !annotated_sites.contains_key(&edge.from_va) {
            unannotated.push((edge, multi.then_some("A")));
        }
    }
    for edge in &edges_b {
        if !annotated_sites.contains_key(&edge.from_va) {
            unannotated.push((edge, Some("B")));
        }
    }

    if !unannotated.is_empty() {
        header.push_str("/* observed indirect calls: ");
        for (i, &(edge, tag)) in unannotated.iter().enumerate() {
            if i > 0 {
                header.push_str(", ");
            }
            let target = format_edge_target(edge);
            match tag {
                Some(t) => {
                    let _ = write!(header, "{:#x} -> {} ({}x in {})", edge.from_va, target, edge.count, t);
                }
                None => {
                    let _ = write!(header, "{:#x} -> {} ({}x)", edge.from_va, target, edge.count);
                }
            }
        }
        header.push_str(" */\n");
    }

    let mut out = String::with_capacity(header.len() + body.len());
    out.push_str(&header);
    out.push_str(&body);
    out
}

fn format_hit_part(label: &str, count: usize) -> String {
    if count == 0 {
        format!("NOT hit in {label}")
    } else if count == 1 {
        format!("hit in {label} (1 block)")
    } else {
        format!("hit in {label} ({count} blocks)")
    }
}

fn format_edge_target(edge: &IndirectCallEdge) -> String {
    match &edge.to_func {
        Some(name) if !name.is_empty() => name.clone(),
        _ => format!("{:#x}", edge.to_va),
    }
}

fn write_targets_list(out: &mut String, edges: &[(&IndirectCallEdge, Option<&'static str>)]) {
    for (i, &(edge, tag)) in edges.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let target = format_edge_target(edge);
        match tag {
            Some(t) => {
                let _ = write!(out, "{} ({}x in {})", target, edge.count, t);
            }
            None => {
                let _ = write!(out, "{} ({}x)", target, edge.count);
            }
        }
    }
}

struct CMetadata {
    /// Byte span `[func_va, func_va + size)` if a `// 0x<va> <name> (<size> bytes)` header was found.
    span_end: Option<u64>,
    /// Function name extracted from the header comment or C signature.
    func_name: Option<String>,
    /// All provenance VAs found in `// 0x...` comments on statement lines (sorted & deduped).
    stmt_vas: Vec<u64>,
}

fn extract_c_metadata(c_text: &str, func_va: u64) -> CMetadata {
    let mut span_end = None;
    let mut func_name = None;
    let mut stmt_vas = Vec::new();
    let mut in_pipeline_header = false;

    for line in c_text.lines() {
        let trimmed = line.trim();

        // Pipeline block-comment header:
        // `/* dispatch @ 0x401000`
        // ` * 64 bytes, 3 blocks, 18 instructions; ...`
        if let Some(rest) = trimmed.strip_prefix("/* ")
            && let Some((name_part, va_part)) = rest.rsplit_once(" @ ")
            && let Some(va) = parse_u64_addr(va_part.trim_end_matches("*/").trim())
            && va == func_va
        {
            let candidate = name_part.trim();
            if !candidate.is_empty() {
                func_name = Some(candidate.to_string());
            }
            in_pipeline_header = !trimmed.ends_with("*/");
            continue;
        }
        if in_pipeline_header {
            if let Some(body) = trimmed.strip_prefix("* ")
                && let Some(bytes_str) = body.split(" bytes,").next()
                && let Ok(size) = bytes_str.trim().parse::<u64>()
                && size > 0
            {
                span_end = func_va.checked_add(size);
            }
            if trimmed.ends_with("*/") {
                in_pipeline_header = false;
            }
            continue;
        }

        // Single-line header: `// 0x401000 dispatch (64 bytes)`
        if let Some(rest) = trimmed.strip_prefix("// 0x") {
            let hex_len = rest.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
            if hex_len > 0
                && let Ok(va) = u64::from_str_radix(&rest[..hex_len], 16)
                && va == func_va
            {
                let after_va = rest[hex_len..].trim();
                if let Some((name_part, paren_rest)) = after_va.split_once('(') {
                    let candidate = name_part.trim();
                    if !candidate.is_empty() {
                        func_name = Some(candidate.to_string());
                    }
                    if let Some(bytes_str) = paren_rest.split("bytes").next()
                        && let Ok(size) = bytes_str.trim().parse::<u64>()
                        && size > 0
                    {
                        span_end = func_va.checked_add(size);
                    }
                } else if !after_va.is_empty() {
                    func_name = Some(after_va.to_string());
                }
            }
            continue;
        }

        if let Some(va) = parse_stmt_provenance_va(line) {
            stmt_vas.push(va);
        }

        if func_name.is_none()
            && !trimmed.starts_with("//")
            && !trimmed.starts_with("/*")
            && !trimmed.starts_with('*')
            && let Some(sig_name) = parse_c_signature_name(trimmed)
        {
            func_name = Some(sig_name);
        }
    }

    stmt_vas.sort_unstable();
    stmt_vas.dedup();
    CMetadata { span_end, func_name, stmt_vas }
}

/// Parses a trailing `// 0x<hex>` provenance comment on a C statement line.
fn parse_stmt_provenance_va(line: &str) -> Option<u64> {
    let trimmed = line.trim();
    // Skip whole-line comments (like function headers).
    if trimmed.starts_with("//") || trimmed.starts_with("/*") {
        return None;
    }
    let idx = line.rfind("//")?;
    let after = line[idx + 2..].trim();
    if !(after.starts_with("0x") || after.starts_with("0X")) {
        return None;
    }
    let hex_part = after[2..]
        .split_whitespace()
        .next()
        .unwrap_or("");
    if hex_part.is_empty() || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    parse_u64_addr(&format!("0x{hex_part}"))
}

/// Extracts a C function identifier from a signature line like `int64_t dispatch(int32_t a1)`.
fn parse_c_signature_name(line: &str) -> Option<String> {
    let open = line.find('(')?;
    let before = line[..open].trim_end();
    if before.is_empty() {
        return None;
    }
    let ident_rev: String = before
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if ident_rev.is_empty() {
        return None;
    }
    let ident: String = ident_rev.chars().rev().collect();
    let first = ident.as_bytes()[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    // Skip C control keywords (`if`, `while`, `for`, `switch`, `return`).
    if matches!(ident.as_str(), "if" | "while" | "for" | "switch" | "return" | "sizeof") {
        return None;
    }
    // Signature lines typically have a return type before the identifier (or are at column 0).
    let prefix = before[..before.len() - ident.len()].trim();
    if prefix.is_empty() || prefix.ends_with('=') || prefix.ends_with(';') {
        return None;
    }
    Some(ident)
}

fn count_func_hits(trace: &TraceData, func_va: u64, meta: &CMetadata) -> usize {
    let blocks = &trace.executed_blocks;
    if blocks.is_empty() {
        return 0;
    }
    if let Some(end) = meta.span_end {
        let lo = blocks.partition_point(|&va| va < func_va);
        let hi = blocks.partition_point(|&va| va < end);
        return hi.saturating_sub(lo);
    }

    // Without an explicit byte span, count executed blocks matching `func_va` or any
    // provenance address present in the function's C text.
    let mut hits = 0usize;
    let mut seen_entry = false;
    if blocks.binary_search(&func_va).is_ok() {
        hits += 1;
        seen_entry = true;
    }
    for &va in &meta.stmt_vas {
        if va == func_va && seen_entry {
            continue;
        }
        if blocks.binary_search(&va).is_ok() {
            hits += 1;
        }
    }
    hits
}

fn collect_func_indirect_edges<'a>(
    trace: &'a TraceData,
    func_va: u64,
    meta: &CMetadata,
) -> Vec<&'a IndirectCallEdge> {
    let mut out = Vec::new();
    for edge in &trace.indirect_calls {
        let in_span = meta
            .span_end
            .is_some_and(|end| edge.from_va >= func_va && edge.from_va < end);
        let matches_stmt = meta.stmt_vas.binary_search(&edge.from_va).is_ok();
        let matches_entry = edge.from_va == func_va;
        let matches_name = meta
            .func_name
            .as_deref()
            .zip(edge.from_func.as_deref())
            .is_some_and(|(a, b)| a == b);

        if in_span || matches_stmt || matches_entry || matches_name {
            out.push(edge);
        }
    }
    out.sort_unstable_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.from_va.cmp(&b.from_va))
            .then_with(|| a.to_va.cmp(&b.to_va))
    });
    out
}

fn map_blocks_by_func(index: &AddrIndex<'_>, blocks: &[u64]) -> FxHashMap<FuncId, Vec<u64>> {
    let mut by_func: FxHashMap<FuncId, Vec<u64>> = FxHashMap::default();
    for &va in blocks {
        if let Some(id) = index.lookup(va) {
            by_func.entry(id).or_default().push(va);
        }
    }
    for vas in by_func.values_mut() {
        vas.sort_unstable();
        vas.dedup();
    }
    by_func
}

fn resolve_indirect_edges(
    session: &Session,
    index: &AddrIndex<'_>,
    edges: &[IndirectCallEdge],
) -> Vec<IndirectCallEdge> {
    let mut resolved: Vec<IndirectCallEdge> = edges
        .iter()
        .map(|e| {
            let mut copy = e.clone();
            if let Some(id) = index.lookup(copy.from_va) {
                copy.from_func = Some(session.plain_name(id));
            }
            if let Some(id) = index.lookup(copy.to_va) {
                copy.to_func = Some(session.plain_name(id));
            }
            copy
        })
        .collect();
    resolved = merge_indirect_calls(resolved);
    resolved.sort_unstable_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.from_va.cmp(&b.from_va))
            .then_with(|| a.to_va.cmp(&b.to_va))
    });
    resolved
}

fn resolve_traces_dir(dir: &Path) -> PathBuf {
    if dir.file_name() == Some(OsStr::new("traces")) {
        dir.to_path_buf()
    } else {
        dir.join("traces")
    }
}

fn sanitize_trace_name(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('.');
    if trimmed.is_empty() {
        "trace".to_string()
    } else {
        trimmed.to_string()
    }
}

fn is_single_normal_component(s: &str) -> bool {
    let mut comps = Path::new(s).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}
