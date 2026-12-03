//! Oracle verification (IR vs emitted AST equivalence) and optional C11 compile probe.

use std::io::ErrorKind;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use fd_discover::FuncId;
use fd_emit::{AstInterp, EmitInput, EmitOptions, EmitScratch, Facts, NoNames};
use fd_ir::{
    Cfg, DomTree, EventKind, HashOracle, Interp, Memory, RegSet, RegState, Trace, TraceCompare,
};
use fd_pipeline::{FuncOptions, IrStage, Session, State, TextOptions, VerifyOptions, Worker};
use fd_structure::{Regions, StructureScratch, structure};

use crate::collect::FuncCallNotes;

/// Step limit per oracle vector execution (matches `fd_emit::AstChecker` default).
const ORACLE_STEP_LIMIT: u64 = 20_000;

/// Canonical stack pointer for deterministic corner-case register states.
const CORNER_SP: u64 = 0x0000_7fff_0000_1000;

/// Deterministic corner-case scalar patterns tested against both IR and AST interpreters.
const CORNER_PATTERNS: [u64; 8] = [
    0,
    1,
    u64::MAX,
    i32::MAX as u64,
    (i32::MIN as u32) as u64,
    i64::MAX as u64,
    i64::MIN as u64,
    0x5555_5555_5555_5555,
];

/// Decompilation + verification result for a single extracted function.
#[derive(Clone, Debug)]
pub(crate) struct DecompiledAndVerified {
    pub va: u64,
    pub name: String,
    pub c_name: String,
    pub raw_text: String,
    pub data_uses: Vec<fd_data::Use>,
    pub verified_vectors: u32,
    pub matched_vectors: u32,
    pub verdict: String,
    pub notes: Vec<String>,
}

/// Decompiles `id` via `Session::decompile_one` and runs oracle verification when enabled.
pub(crate) fn decompile_and_verify(
    session: &Session,
    id: FuncId,
    call_notes: &FuncCallNotes,
    verify: bool,
    verify_vectors: u32,
    worker: &mut Worker,
) -> DecompiledAndVerified {
    let program = session.program();
    let func_meta = program.function(id);
    let va = func_meta.entry().0;
    let name = session.names().function(id).to_string();
    let c_name = crate::collect::func_c_ident(session, id);

    let mut notes = Vec::new();
    let mut purity_blockers: Vec<String> = Vec::new();

    // Record static call-graph external dependencies / indirect calls upfront.
    for imp in &call_notes.external_imports {
        purity_blockers.push(format!("calls external import: {imp}"));
    }
    for (callee, kind) in &call_notes.unextracted_callees {
        purity_blockers.push(format!("calls unextracted function ({kind}): {callee}"));
    }
    if call_notes.indirect_calls > 0 {
        purity_blockers.push(format!("contains {} indirect call(s)", call_notes.indirect_calls));
    }

    // Static discovery completeness checks.
    if func_meta.has_invalid_code() {
        purity_blockers.push("contains undecodable/invalid machine instructions".to_string());
    }
    if func_meta.has_unknown_flow() {
        purity_blockers.push("contains unknown control-flow transfer".to_string());
    }
    if func_meta.has_unresolved_jump() {
        purity_blockers.push("contains unresolved indirect jump".to_string());
    }
    if func_meta.has_dangling_exit() {
        purity_blockers.push("contains dangling jump outside function".to_string());
    }

    let do_verify = verify && verify_vectors > 0;
    let func_opts = FuncOptions {
        verify: do_verify.then_some(VerifyOptions {
            equiv_runs: verify_vectors,
            step_limit: ORACLE_STEP_LIMIT,
        }),
        text: TextOptions::default(),
    };

    let (state, raw_text, stats, data_uses, vcall_count, verify_diags) = {
        let out = session.decompile_one(id, worker, &func_opts);
        let diags: Vec<String> = out
            .diagnostics
            .iter()
            .filter(|d| d.message.starts_with("verify(") || d.code == fd_core::DiagCode::Internal)
            .map(|d| d.message.to_string())
            .collect();
        (
            out.state,
            out.text.to_string(),
            out.stats,
            out.data_uses.to_vec(),
            out.vcalls.len(),
            diags,
        )
    };

    // If verify mode failed, `decompile_one` cleared the C body — re-run without verify so we
    // still produce the C text while honestly recording the verification failure.
    let (raw_text, stats, data_uses, vcall_count) = if state == State::VerifyFailed {
        let fallback_opts = FuncOptions { verify: None, text: TextOptions::default() };
        let out = session.decompile_one(id, worker, &fallback_opts);
        (out.text.to_string(), out.stats, out.data_uses.to_vec(), out.vcalls.len())
    } else {
        (raw_text, stats, data_uses, vcall_count)
    };

    // Additional runtime/lifter completeness checks from FuncStats.
    if stats.lift.unknown > 0 {
        purity_blockers.push(format!("contains {} unlifted/unknown instruction(s)", stats.lift.unknown));
    }
    if stats.unresolved_jumps > 0 && !func_meta.has_unresolved_jump() {
        purity_blockers.push(format!("contains {} unresolved indirect jump(s)", stats.unresolved_jumps));
    }
    if stats.unknown_ends > 0 {
        purity_blockers.push(format!("contains {} block(s) with unknown/invalid exit", stats.unknown_ends));
    }
    if stats.unproven_tables > 0 {
        purity_blockers.push(format!("contains {} heuristic/unproven jump table(s)", stats.unproven_tables));
    }
    if vcall_count > 0 {
        purity_blockers.push(format!("contains {vcall_count} virtual call(s)"));
    }

    // Check for referenced external data globals that actually remain in the emitted C body.
    let names = session.names();
    for u in &data_uses {
        if names.string_literal(fd_core::Va(u.va)).is_some()
            || program.function_at(fd_core::Va(u.va)).is_some()
        {
            continue;
        }
        let in_data = session.image().section_at(u.va).is_some_and(|s| {
            matches!(
                s.kind,
                fd_image::SectionKind::ReadOnlyData
                    | fd_image::SectionKind::Data
                    | fd_image::SectionKind::Bss
            )
        });
        if in_data {
            let gname = names
                .data_ident(fd_core::Va(u.va))
                .map_or_else(|| format!("g_{:x}", u.va), str::to_string);
            if crate::assemble::body_contains_ident(&raw_text, &gname) {
                let msg = format!("references external global: {gname}");
                if !purity_blockers.contains(&msg) {
                    purity_blockers.push(msg);
                }
            }
        }
    }

    if state == State::LikelyWithdrawn {
        notes.push("likely facts withdrawn; verified against proven facts".to_string());
    }

    // Determine exact verified/matched vector counts and verdict.
    let (verified_vectors, matched_vectors, verdict) = if !do_verify {
        notes.push("verification disabled".to_string());
        notes.extend(purity_blockers);
        (0, 0, "unverified".to_string())
    } else if matches!(state, State::SizeCutoff | State::InternalError) {
        notes.push(format!("pipeline ended in state `{}`", state.name()));
        notes.extend(verify_diags);
        notes.extend(purity_blockers);
        (0, 0, "unverified".to_string())
    } else if state == State::VerifyFailed {
        // Pipeline verifier caught a mismatch; run per-vector IR vs AST oracle to report exact
        // matched_vectors out of verify_vectors.
        notes.extend(verify_diags);
        let (checked, matched, mut vector_notes) =
            run_ir_ast_vectors(session, id, verify_vectors, true, worker);
        notes.append(&mut vector_notes);
        notes.extend(purity_blockers);
        // Never report all vectors matched if pipeline verify failed.
        let matched = matched.min(checked.saturating_sub(1));
        let verdict = if matched > 0 { "partial" } else { "unverified" };
        (checked, matched, verdict.to_string())
    } else {
        // Pipeline full verification (lift, SSA, opt equiv, stack/interface frame equiv, region
        // check, and AstChecker on `verify_vectors` seeds) passed cleanly.
        // Also run deterministic corner-case vectors through fd_ir::Interp vs fd_emit::AstInterp.
        let corner_count = verify_vectors.min(CORNER_PATTERNS.len() as u32);
        let (_, corner_matched, mut corner_notes) =
            run_ir_ast_vectors(session, id, corner_count, false, worker);
        let corner_failures = corner_count.saturating_sub(corner_matched);
        notes.append(&mut corner_notes);

        let verified_vectors = verify_vectors;
        let matched_vectors = verify_vectors.saturating_sub(corner_failures);
        let is_pure_and_complete = purity_blockers.is_empty();
        notes.extend(purity_blockers);

        let verdict = if matched_vectors == verified_vectors && is_pure_and_complete {
            "proven"
        } else if matched_vectors > 0 {
            "partial"
        } else {
            "unverified"
        };
        (verified_vectors, matched_vectors, verdict.to_string())
    };

    DecompiledAndVerified {
        va,
        name,
        c_name,
        raw_text,
        data_uses,
        verified_vectors,
        matched_vectors,
        verdict,
        notes,
    }
}

/// Runs `count` deterministic vectors (corner-case register patterns first, then random seeds if
/// `include_random` is true) comparing `fd_ir::Interp` against `fd_emit::AstInterp` on the
/// analyzed IR and lowered AST.
fn run_ir_ast_vectors(
    session: &Session,
    id: FuncId,
    count: u32,
    include_random: bool,
    worker: &mut Worker,
) -> (u32, u32, Vec<String>) {
    if count == 0 {
        return (0, 0, Vec::new());
    }
    let func = match session.lift_ir(id, IrStage::Analyzed, worker) {
        Ok(f) => f.clone(),
        Err(err) => {
            return (0, 0, vec![format!("oracle IR lift failed: {err}")]);
        }
    };
    let isa = func.isa();
    let abi = session.abi();
    let mut cfg = Cfg::new();
    let mut dom = DomTree::new();
    cfg.compute(&func);
    dom.compute(&func, &cfg);
    let mut regions = Regions::new();
    let mut struct_scratch = StructureScratch::new();
    structure(&func, &cfg, &dom, &mut regions, &mut struct_scratch);

    let facts = Facts::default();
    let input = EmitInput {
        func: &func,
        cfg: &cfg,
        dom: &dom,
        regions: &regions,
        abi,
        facts: &facts,
        names: &NoNames,
        // `raw: true` preserves every snapshot register (including `sp`) so `Interp` and
        // `AstInterp` execute identical call/return snapshots without narrowing mismatch.
        options: EmitOptions { raw: true, ..EmitOptions::default() },
    };
    let mut emit_scratch = EmitScratch::new();
    fd_emit::lower(&input, &mut emit_scratch);

    let mut interp = Interp::default();
    let mut ast_interp = AstInterp::new();
    let mut ir_trace = Trace::default();
    let mut ast_trace = Trace::default();
    let compare = TraceCompare::default();

    let mut checked = 0u32;
    let mut matched = 0u32;
    let mut notes = Vec::new();
    let entry_va = session.program().function(id).entry().0;

    let total = if include_random {
        count
    } else {
        count.min(CORNER_PATTERNS.len() as u32)
    };

    for idx in 0..total {
        let seed = entry_va.wrapping_add(u64::from(idx));
        let regs = if (idx as usize) < CORNER_PATTERNS.len() {
            corner_reg_state(isa, abi, CORNER_PATTERNS[idx as usize], seed)
        } else {
            let mut r = RegState::random(isa, seed);
            for &(reg, val) in abi.entry_values {
                r.set_u64(reg, val);
            }
            r
        };

        let make_oracle = || {
            let mut oracle = HashOracle::new(seed);
            oracle.scribble = (seed & 1) == 1;
            oracle.scribble_skip = RegSet::from_regs(&[abi.sp]);
            oracle
        };

        let mut memory = Memory::new(seed);
        let ir_res = interp.run(
            &func,
            &regs,
            &mut memory,
            &mut make_oracle(),
            ORACLE_STEP_LIMIT,
            &mut ir_trace,
        );
        memory.reset(seed);

        let cut = |t: &Trace| matches!(t.events.last().map(|e| e.kind), Some(EventKind::StepLimit));
        let event_limit = if cut(&ir_trace) { ir_trace.events.len() - 1 } else { usize::MAX };

        ast_interp.run_until(
            &emit_scratch.ast,
            isa,
            abi.sp,
            &regs,
            &mut memory,
            &mut make_oracle(),
            ORACLE_STEP_LIMIT.saturating_mul(4),
            event_limit,
            &mut ast_trace,
        );

        if cut(&ast_trace) && !cut(&ir_trace) {
            let limit = ir_res.steps.saturating_mul(64).saturating_add(ORACLE_STEP_LIMIT);
            memory.reset(seed);
            ast_interp.run_until(
                &emit_scratch.ast,
                isa,
                abi.sp,
                &regs,
                &mut memory,
                &mut make_oracle(),
                limit,
                usize::MAX,
                &mut ast_trace,
            );
        }

        if cut(&ir_trace) || cut(&ast_trace) {
            if cut(&ir_trace) {
                ir_trace.events.pop();
            }
            if cut(&ast_trace) {
                ast_trace.events.pop();
            }
            let common = ir_trace.events.len().min(ast_trace.events.len());
            ir_trace.events.truncate(common);
            ast_trace.events.truncate(common);
        }

        checked += 1;
        if let Some(diff) = ir_trace.first_difference(&ast_trace, &compare, isa) {
            if notes.len() < 3 {
                notes.push(format!("oracle vector #{idx} diverged: {diff}"));
            }
        } else {
            matched += 1;
        }
    }

    (checked, matched, notes)
}

fn corner_reg_state(
    isa: &'static fd_ir::IsaDesc,
    abi: &'static fd_ir::AbiDesc,
    pattern: u64,
    seed: u64,
) -> RegState {
    let mut regs = RegState::random(isa, seed);
    regs.set_u64(abi.sp, CORNER_SP);
    for &reg in abi.int_args {
        regs.set_u64(reg, pattern);
    }
    for &reg in abi.vec_args {
        regs.set_u64(reg, pattern);
    }
    for &(reg, val) in abi.entry_values {
        regs.set_u64(reg, val);
    }
    regs
}

/// Optional C11 syntax/compile check using `cc -std=c11 -fsyntax-only`.
///
/// Returns `(None, None)` cleanly if `cc` is not installed on the host.
pub(crate) fn probe_compile_c11(c_source: &str) -> (Option<bool>, Option<String>) {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = std::env::temp_dir().join(format!(
        "fd_extract_probe_{}_{}.c",
        std::process::id(),
        seq
    ));

    if let Err(err) = std::fs::write(&tmp_path, c_source) {
        return (Some(false), Some(format!("failed to write temporary C file: {err}")));
    }

    let output = Command::new("cc")
        .arg("-std=c11")
        .arg("-fsyntax-only")
        .arg(&tmp_path)
        .output();

    let _ = std::fs::remove_file(&tmp_path);

    match output {
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let diag = if stderr.is_empty() { None } else { Some(stderr) };
            (Some(out.status.success()), diag)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => (None, None),
        Err(err) => (Some(false), Some(format!("failed to invoke cc: {err}"))),
    }
}
