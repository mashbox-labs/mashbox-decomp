//! Inter-procedural source-to-sink dataflow and dominating-guard analysis.

use std::collections::VecDeque;

use fd_discover::FuncId;
use fd_ir::{Function, Inst, Op};
use fd_pipeline::{IrStage, Session, Worker};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ir_util::{
    AbiInfo, AddrBase, FuncIndex, ResolvedCall, find_gating_branches, format_guard_predicate,
    format_inst, inst_va_opt, normalize_symbol_name, resolve_call_target, symbol_matches,
    unwrap_condition,
};
use crate::{DataflowPath, SliceNode, SliceOptions, SliceReport};

const IO_MEMORY_SOURCES: &[&str] = &[
    "read",
    "recv",
    "recvfrom",
    "fread",
    "fgets",
    "gets",
    "scanf",
    "getenv",
    "read_packet",
    "arg",
];

const IO_MEMORY_SINKS: &[&str] = &[
    "memcpy",
    "memmove",
    "strcpy",
    "strncpy",
    "strcat",
    "sprintf",
    "snprintf",
    "malloc",
    "calloc",
    "realloc",
];

const COMMAND_EXEC_SOURCES: &[&str] = &["read", "recv", "getenv", "fgets", "argv"];

const COMMAND_EXEC_SINKS: &[&str] = &[
    "system",
    "popen",
    "execve",
    "execvp",
    "CreateProcessA",
    "CreateProcessW",
];

const CONFIG_FLOW_SOURCES: &[&str] = &["getenv", "strtol", "strtoul", "atoi", "parse_config"];

const CONFIG_FLOW_SINKS: &[&str] = &[
    "printf",
    "fprintf",
    "snprintf",
    "setenv",
    "open",
    "connect",
    "bind",
    "memcpy",
    "malloc",
];

/// Common C runtime/startup functions skipped when scanning whole binaries with `root = None`.
const BOILERPLATE_FUNCS: &[&str] = &[
    "_start",
    "_init",
    "_fini",
    "frame_dummy",
    "register_tm_clones",
    "deregister_tm_clones",
    "__do_global_dtors_aux",
    "__libc_csu_init",
    "__libc_csu_fini",
];

/// Returns true if `normalized_name` is a known built-in source (excluding generic `arg`/`argv`).
pub(crate) fn is_known_source(normalized_name: &str) -> bool {
    IO_MEMORY_SOURCES
        .iter()
        .chain(COMMAND_EXEC_SOURCES.iter())
        .chain(CONFIG_FLOW_SOURCES.iter())
        .filter(|&&s| s != "arg" && s != "argv")
        .any(|&s| normalize_symbol_name(s) == normalized_name)
}

/// Returns true if `normalized_name` is a known built-in sink.
pub(crate) fn is_known_sink(normalized_name: &str) -> bool {
    IO_MEMORY_SINKS
        .iter()
        .chain(COMMAND_EXEC_SINKS.iter())
        .chain(CONFIG_FLOW_SINKS.iter())
        .any(|&s| normalize_symbol_name(s) == normalized_name)
}

/// Active source and sink sets resolved from `SliceOptions`.
#[derive(Clone, Debug)]
struct ActiveRules {
    profile_name: Option<String>,
    sources: Vec<String>,
    sinks: Vec<String>,
    allow_arg_source: bool,
    allow_argv_source: bool,
}

impl ActiveRules {
    fn from_options(opts: &SliceOptions) -> Result<Self, String> {
        let mut sources: Vec<String> = Vec::new();
        let mut sinks: Vec<String> = Vec::new();

        let effective_profile = match opts.profile.as_deref() {
            Some(p) => Some(p),
            None if opts.sources.is_empty() && opts.sinks.is_empty() => Some("io-memory"),
            None => None,
        };

        if let Some(p) = effective_profile {
            let (prof_src, prof_snk): (&[&str], &[&str]) = match p {
                "io-memory" => (IO_MEMORY_SOURCES, IO_MEMORY_SINKS),
                "command-exec" => (COMMAND_EXEC_SOURCES, COMMAND_EXEC_SINKS),
                "config-flow" => (CONFIG_FLOW_SOURCES, CONFIG_FLOW_SINKS),
                other => {
                    return Err(format!(
                        "unknown dataflow profile `{other}` (expected `io-memory`, `command-exec`, or `config-flow`)"
                    ));
                }
            };
            sources.extend(prof_src.iter().map(|s| (*s).to_string()));
            sinks.extend(prof_snk.iter().map(|s| (*s).to_string()));
        } else {
            // If only one of sources/sinks was explicitly given without a profile, use io-memory defaults for the other side.
            if opts.sources.is_empty() {
                sources.extend(IO_MEMORY_SOURCES.iter().map(|s| (*s).to_string()));
            }
            if opts.sinks.is_empty() {
                sinks.extend(IO_MEMORY_SINKS.iter().map(|s| (*s).to_string()));
            }
        }

        for s in &opts.sources {
            if !sources.iter().any(|existing| symbol_matches(existing, s)) {
                sources.push(s.clone());
            }
        }
        for s in &opts.sinks {
            if !sinks.iter().any(|existing| symbol_matches(existing, s)) {
                sinks.push(s.clone());
            }
        }

        let allow_arg_source = sources.iter().any(|s| s.eq_ignore_ascii_case("arg"));
        let allow_argv_source = sources.iter().any(|s| s.eq_ignore_ascii_case("argv"));

        Ok(ActiveRules {
            profile_name: effective_profile.map(str::to_string),
            sources,
            sinks,
            allow_arg_source,
            allow_argv_source,
        })
    }

    fn matches_source_call(&self, name: &str) -> bool {
        self.sources
            .iter()
            .filter(|s| !s.eq_ignore_ascii_case("arg") && !s.eq_ignore_ascii_case("argv"))
            .any(|pat| symbol_matches(name, pat))
    }

    fn matches_sink_call(&self, name: &str) -> bool {
        self.sinks.iter().any(|pat| symbol_matches(name, pat))
    }
}

/// Argument indices written as output buffers by known source functions.
fn source_out_buffer_args(normalized_source: &str) -> &'static [usize] {
    match normalized_source {
        "read" | "recv" | "recvfrom" => &[1],
        "fread" | "fgets" | "gets" => &[0],
        "scanf" => &[1, 2, 3, 4],
        "read_packet" | "parse_config" => &[0, 1, 2],
        _ => &[],
    }
}

/// Returns true if a call writes into its arg 0 buffer from its other arguments (e.g. `snprintf`, `strcpy`, `memcpy`).
fn is_buffer_copy_or_format(normalized_name: &str) -> bool {
    matches!(
        normalized_name,
        "memcpy"
            | "memmove"
            | "strcpy"
            | "strncpy"
            | "strcat"
            | "strncat"
            | "sprintf"
            | "snprintf"
            | "vsprintf"
            | "vsnprintf"
    )
}

/// Returns true if a call transforms a tainted argument into a tainted return value.
fn is_passthrough_transformer(normalized_name: &str) -> bool {
    matches!(
        normalized_name,
        "strlen"
            | "strnlen"
            | "atoi"
            | "atol"
            | "atoll"
            | "strtol"
            | "strtoul"
            | "strtoll"
            | "strtoull"
            | "ntohl"
            | "ntohs"
            | "htonl"
            | "htons"
            | "strdup"
            | "strndup"
            | "strchr"
            | "strrchr"
            | "strstr"
            | "basename"
            | "realpath"
    )
}

/// Top-level entry point for `trace_dataflow`.
pub(crate) fn run_trace_dataflow(
    session: &Session,
    root: Option<FuncId>,
    opts: &SliceOptions,
) -> Result<SliceReport, String> {
    let rules = ActiveRules::from_options(opts)?;
    let abi = AbiInfo::from_session(session);
    let max_depth = opts.max_depth;
    let max_paths = opts.max_paths.max(1);

    let candidates = collect_candidate_functions(session, root, &rules, max_depth);

    let mut worker = session.new_worker();
    let mut return_summary_cache: FxHashMap<FuncId, CalleeReturnSummary> = FxHashMap::default();
    let mut all_paths: Vec<DataflowPath> = Vec::new();

    for fid in candidates {
        if all_paths.len() >= max_paths {
            break;
        }
        let mut call_stack = vec![fid];
        let mut ctx = InterprocContext {
            session,
            abi: &abi,
            rules: &rules,
            max_depth,
            max_paths,
            return_summary_cache: &mut return_summary_cache,
            paths: &mut all_paths,
        };
        analyze_func_interproc(
            &mut ctx,
            &mut worker,
            fid,
            0,
            &[],
            &[],
            &[],
            &mut call_stack,
        );
    }

    // Deduplicate identical paths while preserving deterministic order.
    dedup_paths(&mut all_paths);
    if all_paths.len() > max_paths {
        all_paths.truncate(max_paths);
    }

    let guarded_count = all_paths.iter().filter(|p| p.guarded).count();
    let unguarded_count = all_paths.len().saturating_sub(guarded_count);

    let (function_name, function_va) = match root {
        Some(id) => (
            Some(session.names().function(id).to_string()),
            Some(session.program().function(id).entry().0),
        ),
        None => (None, None),
    };

    let scope_desc = match &function_name {
        Some(name) => format!("rooted at {name}"),
        None => "whole-binary scan".to_string(),
    };
    let prof_desc = rules.profile_name.as_deref().unwrap_or("custom");
    let summary = format!(
        "dataflow ({prof_desc}, {scope_desc}): {} path(s) found ({guarded_count} guarded, {unguarded_count} unguarded)",
        all_paths.len()
    );

    Ok(SliceReport {
        mode: "dataflow".to_string(),
        function_name,
        function_va,
        profile: rules.profile_name,
        slice_nodes: Vec::new(),
        dataflow_paths: all_paths,
        summary,
    })
}

/// Identifies candidate root functions to analyze.
fn collect_candidate_functions(
    session: &Session,
    root: Option<FuncId>,
    rules: &ActiveRules,
    max_depth: usize,
) -> Vec<FuncId> {
    let program = session.program();
    let names = session.names();

    if let Some(root_id) = root {
        // Inspect root and its reachable internal callees up to `max_depth`.
        let mut out = Vec::new();
        let mut seen = FxHashSet::default();
        let mut queue = VecDeque::new();
        seen.insert(root_id);
        queue.push_back((root_id, 0usize));
        while let Some((fid, depth)) = queue.pop_front() {
            if program.function(fid).thunk_import().is_some() {
                continue;
            }
            out.push(fid);
            if depth < max_depth {
                for &edge in program.callees(fid) {
                    let callee = edge.function();
                    if seen.insert(callee) {
                        queue.push_back((callee, depth + 1));
                    }
                }
            }
        }
        return out;
    }

    // Whole-binary scan: find all functions calling any source or sink (directly or via import site).
    let mut source_funcs = FxHashSet::default();
    let mut sink_funcs = FxHashSet::default();
    for f in program.functions() {
        let fid = f.id();
        let fname = names.function(fid).to_string();
        if rules.matches_source_call(&fname) {
            source_funcs.insert(fid);
        }
        if rules.matches_sink_call(&fname) {
            sink_funcs.insert(fid);
        }
    }

    let mut candidate_set = FxHashSet::default();
    let mut sink_callers = Vec::new();

    for f in program.functions() {
        let fid = f.id();
        if f.thunk_import().is_some() {
            continue;
        }
        let fname = names.function(fid).to_string();
        if BOILERPLATE_FUNCS.iter().any(|&b| fname == b) {
            continue;
        }

        let mut touches_source = false;
        let mut touches_sink = false;

        for &edge in program.callees(fid) {
            let callee = edge.function();
            if source_funcs.contains(&callee) {
                touches_source = true;
            }
            if sink_funcs.contains(&callee) {
                touches_sink = true;
            }
        }

        for (site_va, _) in f.call_sites() {
            if let Some(imp) = names.import_at(site_va) {
                let imp_name = imp.to_string();
                if rules.matches_source_call(&imp_name) {
                    touches_source = true;
                }
                if rules.matches_sink_call(&imp_name) {
                    touches_sink = true;
                }
            }
        }

        if touches_source || touches_sink {
            candidate_set.insert(fid);
        }
        if touches_sink {
            sink_callers.push(fid);
        }
    }

    // Also include callers of sink-calling functions up to `min(max_depth, 2)` hops so caller -> helper(sink) is discovered.
    let caller_hops = max_depth.min(2);
    if caller_hops > 0 {
        let mut q: VecDeque<(FuncId, usize)> = sink_callers.into_iter().map(|id| (id, 0)).collect();
        let mut visited: FxHashSet<FuncId> = q.iter().map(|&(id, _)| id).collect();
        while let Some((fid, d)) = q.pop_front() {
            if d >= caller_hops {
                continue;
            }
            for &edge in program.callers(fid) {
                let caller = edge.function();
                if program.function(caller).thunk_import().is_some() {
                    continue;
                }
                let cname = names.function(caller).to_string();
                if BOILERPLATE_FUNCS.iter().any(|&b| cname == b) {
                    continue;
                }
                candidate_set.insert(caller);
                if visited.insert(caller) {
                    q.push_back((caller, d + 1));
                }
            }
        }
    }

    let mut candidates: Vec<FuncId> = candidate_set.into_iter().collect();
    candidates.sort_unstable_by_key(|id| id.as_u32());
    candidates
}

/// Summary of what a callee returns (for bottom-up callee -> caller return taint).
#[derive(Clone, Debug, Default)]
struct CalleeReturnSummary {
    /// Explicit source names that flow to this function's return value.
    returned_sources: Vec<String>,
    /// Parameter indices (`0..`) that flow to this function's return value.
    returned_params: Vec<usize>,
}

/// Taint propagated from a caller into a callee's parameter register.
#[derive(Clone, Debug)]
struct IncomingParamTaint {
    param_idx: usize,
    source_name: String,
    origin_func_name: String,
    origin_func_va: u64,
    prefix_chain: Vec<String>,
    prefix_guards: Vec<String>,
    prefix_steps: Vec<SliceNode>,
}

struct InterprocContext<'a> {
    session: &'a Session,
    abi: &'a AbiInfo,
    rules: &'a ActiveRules,
    max_depth: usize,
    max_paths: usize,
    return_summary_cache: &'a mut FxHashMap<FuncId, CalleeReturnSummary>,
    paths: &'a mut Vec<DataflowPath>,
}

/// Origin metadata for one taint stream within a single function.
#[derive(Clone, Debug)]
struct TaintOrigin {
    source_name: String,
    source_inst: Inst,
    /// True if taint entered via function `EntryReg` (`arg`/`argv`), false if explicit source call or incoming interproc taint.
    is_param_source: bool,
    /// Present when this origin came from an enclosing caller via inter-procedural propagation.
    incoming: Option<IncomingParamTaint>,
}

/// Taint state recorded for one `(origin_id, inst)` pair.
#[derive(Clone, Copy, Debug)]
struct TaintMark {
    direct_ssa: bool,
    parent: Option<Inst>,
}

/// A stack or pointer buffer written with tainted data at `writer_inst`.
#[derive(Clone, Copy, Debug)]
struct TaintedBuffer {
    origin_id: usize,
    writer_inst: Inst,
    base: AddrBase,
    offset: i64,
}

/// Lifts a function to `IrStage::Analyzed` (falling back to `IrStage::Optimized`), returning an owned clone
/// so recursive inter-procedural exploration can reuse the same `Worker`.
fn lift_cloned(session: &Session, id: FuncId, worker: &mut Worker) -> Result<Function, String> {
    match session.lift_ir(id, IrStage::Analyzed, worker) {
        Ok(f) => Ok(f.clone()),
        Err(_) => session.lift_ir(id, IrStage::Optimized, worker).map(Function::clone),
    }
}

/// Computes (and caches) whether `callee_id` returns data from a source or forwards a parameter to its return value.
fn summarize_callee_return(
    ctx: &mut InterprocContext<'_>,
    worker: &mut Worker,
    callee_id: FuncId,
    depth: usize,
    visiting: &mut FxHashSet<FuncId>,
) -> CalleeReturnSummary {
    if let Some(cached) = ctx.return_summary_cache.get(&callee_id) {
        return cached.clone();
    }
    if depth > ctx.max_depth || !visiting.insert(callee_id) {
        return CalleeReturnSummary::default();
    }
    let Ok(func) = lift_cloned(ctx.session, callee_id, worker) else {
        visiting.remove(&callee_id);
        return CalleeReturnSummary::default();
    };
    let index = FuncIndex::build(&func, ctx.abi);
    let mut summary = CalleeReturnSummary::default();

    // Seed explicit source calls + all entry int_args to see which reach Return.
    let mut origins: Vec<(Option<usize>, String, Inst)> = Vec::new();
    let mut queue: VecDeque<(usize, Inst)> = VecDeque::new();
    let mut seen: FxHashSet<(usize, Inst)> = FxHashSet::default();

    for block in func.blocks() {
        for inst in func.block_insts(block) {
            let data = func.inst(inst);
            if data.op == Op::EntryReg
                && let Some(k) = ctx.abi.int_args.iter().position(|&r| r == data.reg())
            {
                let oid = origins.len();
                origins.push((Some(k), format!("arg{k}"), inst));
                if seen.insert((oid, inst)) {
                    queue.push_back((oid, inst));
                }
            } else if matches!(data.op, Op::Call | Op::TailCall)
                && let Some(resolved) = resolve_call_target(Some(ctx.session), &func, inst)
            {
                if ctx.rules.matches_source_call(&resolved.display_name) {
                    let oid = origins.len();
                    origins.push((None, resolved.display_name.clone(), inst));
                    for def in index.call_defs(&func, inst) {
                        if seen.insert((oid, def)) {
                            queue.push_back((oid, def));
                        }
                    }
                } else if let Some(sub_id) = resolved.func_id
                    && depth < ctx.max_depth
                {
                    let sub_sum = summarize_callee_return(ctx, worker, sub_id, depth + 1, visiting);
                    for src in sub_sum.returned_sources {
                        let oid = origins.len();
                        origins.push((None, src, inst));
                        for def in index.call_defs(&func, inst) {
                            if seen.insert((oid, def)) {
                                queue.push_back((oid, def));
                            }
                        }
                    }
                }
            }
        }
    }

    while let Some((oid, val)) = queue.pop_front() {
        for user in index.uses.users(val) {
            if func.inst_block(user).is_none() || func.op(user) == Op::Nop {
                continue;
            }
            match func.op(user) {
                Op::Return => {
                    let (param_opt, ref src_name, _) = origins[oid];
                    if let Some(k) = param_opt {
                        if !summary.returned_params.contains(&k) {
                            summary.returned_params.push(k);
                        }
                    } else if !summary.returned_sources.contains(src_name) {
                        summary.returned_sources.push(src_name.clone());
                    }
                }
                Op::Jump | Op::Branch | Op::Switch => {
                    for param in index.edge_params_fed_by(&func, user, val) {
                        if seen.insert((oid, param)) {
                            queue.push_back((oid, param));
                        }
                    }
                }
                Op::Store => {
                    let sargs = func.args(user);
                    if sargs.len() >= 2 && sargs[1] == val {
                        let expr = index.resolve_addr(&func, ctx.abi, sargs[0]);
                        if let Some(loads) = index.loads_by_addr.get(&expr) {
                            for &load in loads {
                                if index.can_reach_inst(&func, user, load) && seen.insert((oid, load)) {
                                    queue.push_back((oid, load));
                                }
                            }
                        }
                    }
                }
                Op::ICmp | Op::FCmp | Op::Call | Op::TailCall => {}
                _ => {
                    if seen.insert((oid, user)) {
                        queue.push_back((oid, user));
                    }
                }
            }
        }
    }

    visiting.remove(&callee_id);
    ctx.return_summary_cache.insert(callee_id, summary.clone());
    summary
}

#[allow(clippy::too_many_arguments)]
fn analyze_func_interproc(
    ctx: &mut InterprocContext<'_>,
    worker: &mut Worker,
    fid: FuncId,
    depth: usize,
    incoming: &[IncomingParamTaint],
    _prefix_chain: &[String],
    _prefix_guards: &[String],
    call_stack: &mut Vec<FuncId>,
) {
    if ctx.paths.len() >= ctx.max_paths {
        return;
    }
    let Ok(func) = lift_cloned(ctx.session, fid, worker) else {
        return;
    };
    let func_name = ctx.session.names().function(fid).to_string();
    let func_va = ctx.session.program().function(fid).entry().0;
    let index = FuncIndex::build(&func, ctx.abi);

    let mut origins: Vec<TaintOrigin> = Vec::new();
    let mut marks: FxHashMap<(usize, Inst), TaintMark> = FxHashMap::default();
    let mut queue: VecDeque<(usize, Inst, bool)> = VecDeque::new();
    let mut tainted_buffers: Vec<TaintedBuffer> = Vec::new();
    let mut sink_calls: Vec<(Inst, ResolvedCall)> = Vec::new();
    let mut internal_calls: Vec<(Inst, ResolvedCall)> = Vec::new();
    let mut source_call_insts: FxHashSet<Inst> = FxHashSet::default();

    let enqueue = |oid: usize,
                   inst: Inst,
                   direct_ssa: bool,
                   parent: Option<Inst>,
                   marks: &mut FxHashMap<(usize, Inst), TaintMark>,
                   queue: &mut VecDeque<(usize, Inst, bool)>| {
        if func.inst_block(inst).is_none() {
            return;
        }
        match marks.get_mut(&(oid, inst)) {
            Some(existing) => {
                // Upgrade from likely -> proven if a direct SSA path is found.
                if direct_ssa && !existing.direct_ssa {
                    existing.direct_ssa = true;
                    existing.parent = parent;
                    queue.push_back((oid, inst, true));
                }
            }
            None => {
                marks.insert((oid, inst), TaintMark { direct_ssa, parent });
                queue.push_back((oid, inst, direct_ssa));
            }
        }
    };

    // 1. Seed incoming inter-procedural parameter taints (when depth > 0).
    for inc in incoming {
        if let Some(&reg) = ctx.abi.int_args.get(inc.param_idx) {
            for block in func.blocks() {
                for inst in func.block_insts(block) {
                    let data = func.inst(inst);
                    if data.op == Op::EntryReg && data.reg() == reg {
                        let oid = origins.len();
                        origins.push(TaintOrigin {
                            source_name: inc.source_name.clone(),
                            source_inst: inst,
                            is_param_source: false,
                            incoming: Some(inc.clone()),
                        });
                        enqueue(oid, inst, false, None, &mut marks, &mut queue);
                    }
                }
            }
        }
    }

    // 2. When at depth 0, seed function parameter sources (`arg`/`argv`) and explicit source calls.
    if depth == 0 {
        let mut summary_visiting = FxHashSet::default();
        summary_visiting.insert(fid);

        for block in func.blocks() {
            for inst in func.block_insts(block) {
                let data = func.inst(inst);
                if data.op == Op::EntryReg && (ctx.rules.allow_arg_source || ctx.rules.allow_argv_source) {
                    if let Some(k) = ctx.abi.int_args.iter().position(|&r| r == data.reg()) {
                        let use_param = if ctx.rules.allow_arg_source {
                            true
                        } else {
                            // `argv` mode: for `main` prefer arg 1 (`rsi`), else any int arg.
                            !func_name.eq_ignore_ascii_case("main") || k == 1
                        };
                        if use_param {
                            let reg_name = func.isa().reg_name(data.reg());
                            let src_label = if !ctx.rules.allow_arg_source && ctx.rules.allow_argv_source {
                                format!("argv({reg_name})")
                            } else {
                                format!("arg{k}({reg_name})")
                            };
                            let oid = origins.len();
                            origins.push(TaintOrigin {
                                source_name: src_label,
                                source_inst: inst,
                                is_param_source: true,
                                incoming: None,
                            });
                            enqueue(oid, inst, true, None, &mut marks, &mut queue);
                        }
                    }
                } else if matches!(data.op, Op::Call | Op::TailCall)
                    && let Some(resolved) = resolve_call_target(Some(ctx.session), &func, inst)
                {
                    if ctx.rules.matches_source_call(&resolved.display_name) {
                        source_call_insts.insert(inst);
                        let oid = origins.len();
                        origins.push(TaintOrigin {
                            source_name: resolved.display_name.clone(),
                            source_inst: inst,
                            is_param_source: false,
                            incoming: None,
                        });
                        marks.insert((oid, inst), TaintMark { direct_ssa: true, parent: None });

                        // Seed CallDef return values (direct SSA).
                        for def in index.call_defs(&func, inst) {
                            enqueue(oid, def, true, Some(inst), &mut marks, &mut queue);
                        }

                        // Seed out-buffer arguments (e.g. `read(fd, buf, n)` writes into `buf`).
                        let out_indices = source_out_buffer_args(&resolved.normalized);
                        let reg_args = FuncIndex::site_reg_args(&func, inst);
                        for &arg_idx in out_indices {
                            if let Some(&arg_reg) = ctx.abi.int_args.get(arg_idx)
                                && let Some(&(_, arg_val)) = reg_args.iter().find(|&&(r, _)| r == arg_reg)
                            {
                                seed_tainted_buffer(
                                    &func,
                                    &index,
                                    ctx.abi,
                                    oid,
                                    inst,
                                    arg_val,
                                    &mut tainted_buffers,
                                    &mut marks,
                                    &mut queue,
                                );
                            }
                        }
                    } else if let Some(callee_id) = resolved.func_id
                        && depth < ctx.max_depth
                        && !call_stack.contains(&callee_id)
                        && !ctx.rules.matches_sink_call(&resolved.display_name)
                    {
                        // Bottom-up return taint: does this internal helper return a source?
                        let sum = summarize_callee_return(
                            ctx,
                            worker,
                            callee_id,
                            depth + 1,
                            &mut summary_visiting,
                        );
                        for ret_src in sum.returned_sources {
                            let oid = origins.len();
                            origins.push(TaintOrigin {
                                source_name: format!("{ret_src} (via {})", resolved.display_name),
                                source_inst: inst,
                                is_param_source: false,
                                incoming: None,
                            });
                            marks.insert((oid, inst), TaintMark { direct_ssa: false, parent: None });
                            for def in index.call_defs(&func, inst) {
                                enqueue(oid, def, false, Some(inst), &mut marks, &mut queue);
                            }
                        }
                    }
                }
            }
        }
    }

    // Collect sink calls and internal calls for downstream inspection.
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            if matches!(func.op(inst), Op::Call | Op::TailCall)
                && let Some(resolved) = resolve_call_target(Some(ctx.session), &func, inst)
            {
                if ctx.rules.matches_sink_call(&resolved.display_name) {
                    sink_calls.push((inst, resolved.clone()));
                }
                if resolved.func_id.is_some() && !ctx.rules.matches_source_call(&resolved.display_name) {
                    internal_calls.push((inst, resolved));
                }
            }
        }
    }

    // 3. Propagate taint through SSA def-use, block params, stack/memory aliases, and buffer-copying calls.
    while let Some((oid, val, direct)) = queue.pop_front() {
        for user in index.uses.users(val) {
            if func.inst_block(user).is_none() || func.op(user) == Op::Nop {
                continue;
            }
            match func.op(user) {
                Op::Jump | Op::Branch | Op::Switch => {
                    for param in index.edge_params_fed_by(&func, user, val) {
                        enqueue(oid, param, direct, Some(val), &mut marks, &mut queue);
                    }
                }
                Op::Store => {
                    let sargs = func.args(user);
                    if sargs.len() >= 2 && sargs[1] == val {
                        let expr = index.resolve_addr(&func, ctx.abi, sargs[0]);
                        tainted_buffers.push(TaintedBuffer {
                            origin_id: oid,
                            writer_inst: user,
                            base: expr.base,
                            offset: expr.offset,
                        });
                        if let Some(loads) = index.loads_by_addr.get(&expr) {
                            for &load in loads {
                                if index.can_reach_inst(&func, user, load) {
                                    enqueue(oid, load, false, Some(user), &mut marks, &mut queue);
                                }
                            }
                        }
                    }
                }
                Op::Call | Op::TailCall => {
                    if source_call_insts.contains(&user) {
                        // Do not propagate unrelated arg taint (like fd) across a source call.
                        continue;
                    }
                    if let Some(resolved) = resolve_call_target(Some(ctx.session), &func, user) {
                        if is_passthrough_transformer(&resolved.normalized) {
                            for def in index.call_defs(&func, user) {
                                enqueue(oid, def, false, Some(user), &mut marks, &mut queue);
                            }
                        }
                        if is_buffer_copy_or_format(&resolved.normalized) {
                            // Taint destination buffer (arg 0) when a non-dst argument is tainted.
                            let reg_args = FuncIndex::site_reg_args(&func, user);
                            if let Some(&dst_reg) = ctx.abi.int_args.first()
                                && let Some(&(_, dst_val)) = reg_args.iter().find(|&&(r, _)| r == dst_reg)
                                && dst_val != val
                            {
                                seed_tainted_buffer(
                                    &func,
                                    &index,
                                    ctx.abi,
                                    oid,
                                    user,
                                    dst_val,
                                    &mut tainted_buffers,
                                    &mut marks,
                                    &mut queue,
                                );
                            }
                        }
                        // If an internal helper returns param `k` and arg `k` is tainted, propagate to its CallDef.
                        if let Some(callee_id) = resolved.func_id
                            && let Some(sum) = ctx.return_summary_cache.get(&callee_id)
                        {
                            let reg_args = FuncIndex::site_reg_args(&func, user);
                            let hits_ret_param = sum.returned_params.iter().any(|&k| {
                                ctx.abi
                                    .int_args
                                    .get(k)
                                    .is_some_and(|&r| reg_args.iter().any(|&(rr, v)| rr == r && v == val))
                            });
                            if hits_ret_param {
                                for def in index.call_defs(&func, user) {
                                    enqueue(oid, def, false, Some(user), &mut marks, &mut queue);
                                }
                            }
                        }
                    }
                }
                Op::ICmp | Op::FCmp | Op::Return => {
                    // Comparisons don't taint downstream values; guards are inspected directly below.
                }
                _ => {
                    enqueue(oid, user, direct, Some(val), &mut marks, &mut queue);
                }
            }
        }
    }

    // 4. Harvest sink hits within this function.
    for (sink_inst, sink_call) in &sink_calls {
        if ctx.paths.len() >= ctx.max_paths {
            break;
        }
        let hits = find_taint_hits_at_call(
            &func,
            &index,
            ctx.abi,
            *sink_inst,
            &origins,
            &marks,
            &tainted_buffers,
        );
        if hits.is_empty() {
            continue;
        }

        // If explicit call sources (or incoming interproc taints) hit this sink, prefer them over generic `arg` hits on the same sink.
        let has_non_param_hit = hits.iter().any(|h| !origins[h.origin_id].is_param_source);
        let mut filtered_hits: Vec<CallTaintHit> = if has_non_param_hit {
            hits.into_iter().filter(|h| !origins[h.origin_id].is_param_source).collect()
        } else {
            hits
        };
        // Prefer direct SSA def-use hits (`proven`) over buffer-alias hits (`likely`) for the same source.
        filtered_hits.sort_by_key(|h| {
            let direct = h.direct_ssa && h.via_buffer_writer.is_none();
            (!direct, h.arg_index.unwrap_or(usize::MAX))
        });

        // Compute dominating guards for this sink call once (considering all sink args + tainted origins).
        let (local_guards, guard_insts) =
            analyze_sink_guards(&func, &index, ctx.abi, *sink_inst, &filtered_hits, &origins);

        // Group generic `arg` hits on the same sink into one clean DataflowPath, while keeping distinct explicit sources separate.
        if !has_non_param_hit {
            if let Some(path) = build_merged_arg_path(
                ctx.session,
                &func,
                &index,
                &func_name,
                func_va,
                *sink_inst,
                &sink_call.display_name,
                &filtered_hits,
                &origins,
                &marks,
                &local_guards,
                &guard_insts,
            ) {
                ctx.paths.push(path);
            }
        } else {
            let mut emitted_sources: FxHashSet<String> = FxHashSet::default();
            for hit in &filtered_hits {
                let origin = &origins[hit.origin_id];
                if !emitted_sources.insert(origin.source_name.clone()) {
                    continue;
                }
                let path = build_single_hit_path(
                    ctx.session,
                    &func,
                    &index,
                    &func_name,
                    func_va,
                    *sink_inst,
                    &sink_call.display_name,
                    hit,
                    origin,
                    &marks,
                    &local_guards,
                    &guard_insts,
                );
                ctx.paths.push(path);
                if ctx.paths.len() >= ctx.max_paths {
                    break;
                }
            }
        }
    }

    // 5. Inter-procedural propagation: forward tainted arguments into internal callees up to `max_depth`.
    if depth < ctx.max_depth && ctx.paths.len() < ctx.max_paths {
        for (call_inst, resolved) in &internal_calls {
            let Some(callee_id) = resolved.func_id else {
                continue;
            };
            if call_stack.contains(&callee_id) || ctx.session.program().function(callee_id).thunk_import().is_some() {
                continue;
            }
            let mut hits = find_taint_hits_at_call(
                &func,
                &index,
                ctx.abi,
                *call_inst,
                &origins,
                &marks,
                &tainted_buffers,
            );
            if hits.is_empty() {
                continue;
            }
            hits.sort_by_key(|h| {
                let direct = h.direct_ssa && h.via_buffer_writer.is_none();
                (!direct, h.arg_index.unwrap_or(usize::MAX))
            });

            let (call_guards, call_guard_insts) =
                analyze_sink_guards(&func, &index, ctx.abi, *call_inst, &hits, &origins);

            let mut next_incoming: Vec<IncomingParamTaint> = Vec::new();
            let mut seen_pair: FxHashSet<(usize, String)> = FxHashSet::default();
            for hit in &hits {
                let Some(param_idx) = hit.arg_index else {
                    continue;
                };
                let origin = &origins[hit.origin_id];
                if !seen_pair.insert((param_idx, origin.source_name.clone())) {
                    continue;
                }
                let (origin_fn, origin_va, mut chain, mut guards, mut steps) = match &origin.incoming {
                    Some(inc) => (
                        inc.origin_func_name.clone(),
                        inc.origin_func_va,
                        inc.prefix_chain.clone(),
                        inc.prefix_guards.clone(),
                        inc.prefix_steps.clone(),
                    ),
                    None => (
                        func_name.clone(),
                        func_va,
                        vec![func_name.clone()],
                        Vec::new(),
                        Vec::new(),
                    ),
                };
                if chain.last().map(String::as_str) != Some(func_name.as_str()) {
                    chain.push(func_name.clone());
                }
                for g in &call_guards {
                    if !guards.contains(g) {
                        guards.push(g.clone());
                    }
                }
                let local_steps = reconstruct_steps(
                    ctx.session,
                    &func,
                    &index,
                    origin.source_inst,
                    *call_inst,
                    hit,
                    &marks,
                    &call_guard_insts,
                    "stmt",
                );
                steps.extend(local_steps);
                next_incoming.push(IncomingParamTaint {
                    param_idx,
                    source_name: origin.source_name.clone(),
                    origin_func_name: origin_fn,
                    origin_func_va: origin_va,
                    prefix_chain: chain,
                    prefix_guards: guards,
                    prefix_steps: steps,
                });
            }

            if !next_incoming.is_empty() {
                call_stack.push(callee_id);
                analyze_func_interproc(
                    ctx,
                    worker,
                    callee_id,
                    depth + 1,
                    &next_incoming,
                    &[],
                    &[],
                    call_stack,
                );
                call_stack.pop();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn seed_tainted_buffer(
    func: &Function,
    index: &FuncIndex,
    abi: &AbiInfo,
    oid: usize,
    writer_inst: Inst,
    buf_ptr: Inst,
    tainted_buffers: &mut Vec<TaintedBuffer>,
    marks: &mut FxHashMap<(usize, Inst), TaintMark>,
    queue: &mut VecDeque<(usize, Inst, bool)>,
) {
    let expr = index.resolve_addr(func, abi, buf_ptr);
    tainted_buffers.push(TaintedBuffer {
        origin_id: oid,
        writer_inst,
        base: expr.base,
        offset: expr.offset,
    });
    // Propagate to all loads reading from this buffer region after `writer_inst`.
    if expr.base == AddrBase::Stack {
        for &(load_off, load_inst) in &index.stack_loads {
            if load_off >= expr.offset
                && load_off < expr.offset + 4096
                && index.can_reach_inst(func, writer_inst, load_inst)
                && !marks.contains_key(&(oid, load_inst))
            {
                marks.insert((oid, load_inst), TaintMark { direct_ssa: false, parent: Some(writer_inst) });
                queue.push_back((oid, load_inst, false));
            }
        }
    } else if let Some(loads) = index.loads_by_addr.get(&expr) {
        for &load_inst in loads {
            if index.can_reach_inst(func, writer_inst, load_inst)
                && !marks.contains_key(&(oid, load_inst))
            {
                marks.insert((oid, load_inst), TaintMark { direct_ssa: false, parent: Some(writer_inst) });
                queue.push_back((oid, load_inst, false));
            }
        }
    }
}

#[derive(Clone, Debug)]
struct CallTaintHit {
    origin_id: usize,
    arg_val: Inst,
    arg_index: Option<usize>,
    direct_ssa: bool,
    via_buffer_writer: Option<Inst>,
}

fn find_taint_hits_at_call(
    func: &Function,
    index: &FuncIndex,
    abi: &AbiInfo,
    call_inst: Inst,
    origins: &[TaintOrigin],
    marks: &FxHashMap<(usize, Inst), TaintMark>,
    tainted_buffers: &[TaintedBuffer],
) -> Vec<CallTaintHit> {
    let mut hits = Vec::new();
    let reg_args = FuncIndex::site_reg_args(func, call_inst);

    for (reg, arg_val) in reg_args {
        let arg_index = abi.int_args.iter().position(|&r| r == reg);

        // 1. Direct or propagated SSA taint on `arg_val`.
        for (oid, _) in origins.iter().enumerate() {
            if let Some(mark) = marks.get(&(oid, arg_val)) {
                hits.push(CallTaintHit {
                    origin_id: oid,
                    arg_val,
                    arg_index,
                    direct_ssa: mark.direct_ssa,
                    via_buffer_writer: None,
                });
            }
        }

        // 2. Buffer-alias taint: `arg_val` points to a stack or pointer buffer populated by a tainted write/source.
        let expr = index.resolve_addr(func, abi, arg_val);
        for buf in tainted_buffers {
            if buf.writer_inst == call_inst {
                continue;
            }
            let same_region = match (expr.base, buf.base) {
                (AddrBase::Stack, AddrBase::Stack) => {
                    expr.offset >= buf.offset && expr.offset < buf.offset + 4096
                }
                (AddrBase::Value(a), AddrBase::Value(b)) => {
                    a == b && expr.offset >= buf.offset && expr.offset < buf.offset + 4096
                }
                _ => false,
            };
            if same_region && index.can_reach_inst(func, buf.writer_inst, call_inst) {
                hits.push(CallTaintHit {
                    origin_id: buf.origin_id,
                    arg_val,
                    arg_index,
                    direct_ssa: false,
                    via_buffer_writer: Some(buf.writer_inst),
                });
            }
        }
    }

    hits
}

/// Inspects all gating dominating branches for `sink_inst` and collects those that compare
/// values connected to any sink argument or reaching taint origin.
fn analyze_sink_guards(
    func: &Function,
    index: &FuncIndex,
    abi: &AbiInfo,
    sink_inst: Inst,
    hits: &[CallTaintHit],
    origins: &[TaintOrigin],
) -> (Vec<String>, Vec<Inst>) {
    let Some(sink_block) = func.inst_block(sink_inst) else {
        return (Vec::new(), Vec::new());
    };
    let gates = find_gating_branches(func, &index.cfg, &index.dom, sink_block);
    if gates.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Collect relevant SSA values and stack offsets feeding `sink_inst` and its taint sources.
    let mut relevant_vals: FxHashSet<Inst> = FxHashSet::default();
    let mut relevant_stack_offs: FxHashSet<i64> = FxHashSet::default();
    let mut seed_vals: Vec<Inst> = FuncIndex::site_reg_args(func, sink_inst)
        .into_iter()
        .map(|(_, v)| v)
        .collect();
    for hit in hits {
        let src = origins[hit.origin_id].source_inst;
        seed_vals.push(src);
        for def in index.call_defs(func, src) {
            seed_vals.push(def);
        }
        if let Some(writer) = hit.via_buffer_writer {
            seed_vals.push(writer);
            for def in index.call_defs(func, writer) {
                seed_vals.push(def);
            }
        }
    }
    collect_backward_ancestors(
        func,
        index,
        abi,
        &seed_vals,
        &mut relevant_vals,
        &mut relevant_stack_offs,
        64,
    );

    let mut guards = Vec::new();
    let mut guard_insts = Vec::new();

    for gate in gates {
        let (inner_cond, _) = unwrap_condition(func, gate.cond_inst, true);
        let mut cond_vals = FxHashSet::default();
        let mut cond_stack_offs = FxHashSet::default();
        collect_backward_ancestors(
            func,
            index,
            abi,
            &[gate.cond_inst, inner_cond],
            &mut cond_vals,
            &mut cond_stack_offs,
            32,
        );

        let intersects_val = cond_vals.iter().any(|v| {
            !matches!(func.op(*v), Op::Const | Op::ConstWide)
                && !is_sp_entry(func, abi, *v)
                && relevant_vals.contains(v)
        });
        let intersects_stack = cond_stack_offs.iter().any(|off| relevant_stack_offs.contains(off));

        if intersects_val || intersects_stack {
            let pred = format_guard_predicate(func, &gate);
            if !guards.contains(&pred) {
                guards.push(pred);
            }
            if !guard_insts.contains(&inner_cond) {
                guard_insts.push(inner_cond);
            }
            if !guard_insts.contains(&gate.term_inst) {
                guard_insts.push(gate.term_inst);
            }
        }
    }

    (guards, guard_insts)
}

fn is_sp_entry(func: &Function, abi: &AbiInfo, inst: Inst) -> bool {
    let data = func.inst(inst);
    data.op == Op::EntryReg && Some(data.reg()) == abi.sp
}

fn collect_backward_ancestors(
    func: &Function,
    index: &FuncIndex,
    abi: &AbiInfo,
    seeds: &[Inst],
    vals: &mut FxHashSet<Inst>,
    stack_offs: &mut FxHashSet<i64>,
    limit: usize,
) {
    let mut queue = VecDeque::new();
    for &s in seeds {
        if func.inst_block(s).is_some() && vals.insert(s) {
            queue.push_back(s);
        }
    }
    while let Some(cur) = queue.pop_front() {
        if vals.len() >= limit {
            break;
        }
        let op = func.op(cur);
        let args = func.args(cur);
        let ops: &[Inst] = if matches!(op, Op::Call | Op::TailCall) {
            args.get(1..).unwrap_or(&[])
        } else {
            args
        };
        for &a in ops {
            if func.inst_block(a).is_some()
                && !matches!(func.op(a), Op::Const | Op::ConstWide | Op::Nop)
                && vals.insert(a)
            {
                queue.push_back(a);
            }
        }
        if op == Op::Param {
            for (_, _, incoming) in index.param_incomings(func, cur) {
                if func.inst_block(incoming).is_some()
                    && !matches!(func.op(incoming), Op::Const | Op::ConstWide)
                    && vals.insert(incoming)
                {
                    queue.push_back(incoming);
                }
            }
        }
        if op == Op::Load
            && let Some(&addr) = args.first()
        {
            let expr = index.resolve_addr(func, abi, addr);
            if expr.base == AddrBase::Stack {
                stack_offs.insert(expr.offset);
            }
            if let Some(stores) = index.stores_by_addr.get(&expr) {
                for &st in stores {
                    if let Some(&stored) = func.args(st).get(1)
                        && func.inst_block(stored).is_some()
                        && vals.insert(stored)
                    {
                        queue.push_back(stored);
                    }
                }
            }
        }
    }
}

/// Returns true if `sink_name` is a size-bearing memory/copy/alloc sink that requires an
/// upper-bound check (not merely a `> 0` / `>= 1` / `!= 0` lower-bound or error check).
fn is_size_bounded_sink(sink_name: &str) -> bool {
    let base = normalize_symbol_name(sink_name);
    matches!(
        base.as_str(),
        "memcpy" | "memmove" | "strncpy" | "malloc" | "calloc" | "realloc" | "alloca" | "snprintf"
    )
}

/// Returns true if `guard` is a non-trivial guard for `sink_name`.
/// For size-bounded sinks, checks that only assert `x >= 1`, `x > 0`, or `x != 0` are
/// error/lower-bound checks rather than upper bounds.
fn is_effective_guard(sink_name: &str, guard: &str) -> bool {
    if !is_size_bounded_sink(sink_name) {
        return true;
    }
    let g = guard.trim();
    if let Some(rest) = g.strip_prefix("cmp ") {
        let mut parts = rest.splitn(2, ' ');
        let op = parts.next().unwrap_or("");
        let operands = parts.next().unwrap_or("").trim();
        let rhs = operands.rsplit(',').next().map(str::trim).unwrap_or("");
        let is_lower_only = matches!(
            (op, rhs),
            ("sge", "1" | "0x1" | "0" | "0x0")
                | ("uge", "1" | "0x1" | "0" | "0x0")
                | ("sgt", "0" | "0x0" | "-1")
                | ("ugt", "0" | "0x0")
                | ("ne", "0" | "0x0")
        );
        if is_lower_only {
            return false;
        }
    }
    true
}

fn has_effective_guard(sink_name: &str, guards: &[String]) -> bool {
    guards.iter().any(|g| is_effective_guard(sink_name, g))
}

#[allow(clippy::too_many_arguments)]
fn build_single_hit_path(
    session: &Session,
    func: &Function,
    index: &FuncIndex,
    func_name: &str,
    func_va: u64,
    sink_inst: Inst,
    sink_name: &str,
    hit: &CallTaintHit,
    origin: &TaintOrigin,
    marks: &FxHashMap<(usize, Inst), TaintMark>,
    local_guards: &[String],
    guard_insts: &[Inst],
) -> DataflowPath {
    let (root_name, root_va, mut call_chain, mut guards, mut steps, is_interproc) = match &origin.incoming {
        Some(inc) => (
            inc.origin_func_name.clone(),
            inc.origin_func_va,
            inc.prefix_chain.clone(),
            inc.prefix_guards.clone(),
            inc.prefix_steps.clone(),
            true,
        ),
        None => (
            func_name.to_string(),
            func_va,
            vec![func_name.to_string()],
            Vec::new(),
            Vec::new(),
            false,
        ),
    };

    if call_chain.last().map(String::as_str) != Some(func_name) {
        call_chain.push(func_name.to_string());
    }
    call_chain.push(sink_name.to_string());

    for g in local_guards {
        if !guards.contains(g) {
            guards.push(g.clone());
        }
    }

    let local_steps = reconstruct_steps(
        session,
        func,
        index,
        origin.source_inst,
        sink_inst,
        hit,
        marks,
        guard_insts,
        "sink",
    );
    steps.extend(local_steps);

    let confidence = if hit.direct_ssa && !is_interproc && hit.via_buffer_writer.is_none() {
        "proven"
    } else {
        "likely"
    };

    let guarded = has_effective_guard(sink_name, &guards);
    DataflowPath {
        function_name: root_name,
        function_va: root_va,
        source: origin.source_name.clone(),
        sink: sink_name.to_string(),
        call_chain,
        guarded,
        guards,
        confidence: confidence.to_string(),
        steps,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_merged_arg_path(
    session: &Session,
    func: &Function,
    index: &FuncIndex,
    func_name: &str,
    func_va: u64,
    sink_inst: Inst,
    sink_name: &str,
    hits: &[CallTaintHit],
    origins: &[TaintOrigin],
    marks: &FxHashMap<(usize, Inst), TaintMark>,
    local_guards: &[String],
    guard_insts: &[Inst],
) -> Option<DataflowPath> {
    let first = hits.first()?;
    let mut src_names: Vec<String> = Vec::new();
    let mut any_direct = false;
    let mut all_steps: Vec<(usize, usize, Inst, &'static str)> = Vec::new();
    let mut seen_insts: FxHashSet<Inst> = FxHashSet::default();

    for hit in hits {
        let origin = &origins[hit.origin_id];
        if !src_names.contains(&origin.source_name) {
            src_names.push(origin.source_name.clone());
        }
        if hit.direct_ssa && hit.via_buffer_writer.is_none() {
            any_direct = true;
        }
        for (inst, role) in collect_chain_insts(origin.source_inst, sink_inst, hit, marks, guard_insts, "sink") {
            if func.inst_block(inst).is_some() && seen_insts.insert(inst) {
                let (b, i) = index.loc(inst);
                all_steps.push((b, i, inst, role));
            }
        }
    }

    let _ = first;
    all_steps.sort_unstable_by_key(|&(b, i, inst, _)| (b, i, inst.as_u32()));
    let steps: Vec<SliceNode> = all_steps
        .into_iter()
        .map(|(block_id, inst_index, inst, role)| SliceNode {
            block_id,
            inst_index,
            va: inst_va_opt(func, inst),
            role: role.to_string(),
            text: format_inst(func, inst, Some(session), Some(index)),
        })
        .collect();

    let source_label = src_names.join(", ");
    let guarded = has_effective_guard(sink_name, local_guards);
    Some(DataflowPath {
        function_name: func_name.to_string(),
        function_va: func_va,
        source: source_label,
        sink: sink_name.to_string(),
        call_chain: vec![func_name.to_string(), sink_name.to_string()],
        guarded,
        guards: local_guards.to_vec(),
        confidence: if any_direct { "proven" } else { "likely" }.to_string(),
        steps,
    })
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_steps(
    session: &Session,
    func: &Function,
    index: &FuncIndex,
    source_inst: Inst,
    sink_inst: Inst,
    hit: &CallTaintHit,
    marks: &FxHashMap<(usize, Inst), TaintMark>,
    guard_insts: &[Inst],
    end_role: &'static str,
) -> Vec<SliceNode> {
    let mut items = Vec::new();
    let mut seen = FxHashSet::default();
    for (inst, role) in collect_chain_insts(source_inst, sink_inst, hit, marks, guard_insts, end_role) {
        if func.inst_block(inst).is_some() && seen.insert(inst) {
            let (b, i) = index.loc(inst);
            items.push((b, i, inst, role));
        }
    }
    items.sort_unstable_by_key(|&(b, i, inst, _)| (b, i, inst.as_u32()));
    items
        .into_iter()
        .map(|(block_id, inst_index, inst, role)| SliceNode {
            block_id,
            inst_index,
            va: inst_va_opt(func, inst),
            role: role.to_string(),
            text: format_inst(func, inst, Some(session), Some(index)),
        })
        .collect()
}

fn collect_chain_insts(
    source_inst: Inst,
    sink_inst: Inst,
    hit: &CallTaintHit,
    marks: &FxHashMap<(usize, Inst), TaintMark>,
    guard_insts: &[Inst],
    end_role: &'static str,
) -> Vec<(Inst, &'static str)> {
    let mut out = Vec::new();
    out.push((source_inst, "source"));

    // Walk parent pointers backwards from `arg_val` (or `via_buffer_writer`) to `source_inst`.
    let mut cur = hit.via_buffer_writer.unwrap_or(hit.arg_val);
    let mut walked = FxHashSet::default();
    while walked.insert(cur) {
        if cur == source_inst {
            break;
        }
        out.push((cur, "transform"));
        if let Some(mark) = marks.get(&(hit.origin_id, cur))
            && let Some(prev) = mark.parent
        {
            cur = prev;
            continue;
        }
        break;
    }

    for &g in guard_insts {
        out.push((g, "guard"));
    }
    out.push((sink_inst, end_role));
    out
}

fn dedup_paths(paths: &mut Vec<DataflowPath>) {
    let mut seen = FxHashSet::default();
    paths.retain(|p| {
        seen.insert((
            p.function_va,
            p.source.clone(),
            p.sink.clone(),
            p.call_chain.clone(),
            p.guarded,
        ))
    });
}
