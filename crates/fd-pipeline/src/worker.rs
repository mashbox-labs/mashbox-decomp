//! The per-function pipeline and the reusable state of one worker thread.
//!
//! graph → lift → optimize → analyze → `Cfg`/`DomTree` → structure → emit (C text).
//! A [`Worker`] owns every buffer these stages use; after the first functions it allocates
//! nothing per function (tested with a counting allocator).

use std::any::Any;
use std::borrow::Cow;
use std::cell::RefCell;
use std::fmt::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;
use std::time::Instant;

use fd_analysis::check::{FrameCheckOptions, FrameChecker};
use fd_analysis::interface::{Evidence, InterfaceContext, ParamShape, ResultDemands, written_registers};
use fd_analysis::stack::{Base, EscapeRule, SlotKind};
use fd_analysis::types::TypeContext;
use fd_analysis::{AnalysisScratch, analyze_interface_stage, analyze_stack_stage, analyze_types_stage};
use fd_core::{BlockEnd, DiagCode, Diagnostic, FuncGraph, FuncGraphBuilder, Severity, Va};
use fd_discover::FuncId;
use fd_emit::{AstChecker, EmitInput, EmitOptions, EmitScratch, Facts};
use fd_image::Bytes;
use fd_ir::{Cfg, DomTree, Function, Op, RegSet, Verifier, Violation};
use fd_opt::equiv::{EquivChecker, EquivOptions};
use fd_opt::{OptScratch, build_ssa_with, optimize_with};
use fd_structure::{
    Metrics, Regions, StructureScratch, VerifyScratch, structure, structure_with, verify_regions_with,
};
use fd_x86::{LiftOptions, LiftScratch};

use crate::cnames::{EmitNames, Mnemonics};
use crate::data::{self, Constants, DataCtx};
use crate::facts::{
    ClassCtx, FactBuffers, Lists, detach_calls, detach_enums, detach_fields, detach_named, detach_params,
    detach_structs, detach_vptrs,
};
use crate::fixpoint::Rounds;
use crate::resolver::{Resolver, ResolverBuffers};
use crate::schedule::Pass;
use crate::schedule::Schedule;
use crate::session::Session;
use crate::stats::{FuncStats, Stage, State};
use crate::text;

/// What a function publishes for its callers: the sound sets they are lifted with and the
/// compact presentation facts (`fd_analysis::interface::Summary`, INTERFACE.md). The scheduler
/// guarantees that a caller is processed after the summaries of all its callees outside its own
/// call-graph cycle exist.
pub use fd_analysis::interface::Summary;

/// The checkers `--verify` runs after each stage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VerifyOptions {
    /// Random states on which V3 (`fd_opt::equiv`) compares the lifted and the optimized IR.
    pub equiv_runs: u32,
    /// Instructions each side may execute per V3 run.
    pub step_limit: u64,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        VerifyOptions { equiv_runs: 4, step_limit: 4000 }
    }
}

/// How a function is presented.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct TextOptions {
    /// Keep the machine address of every statement (`// 0x…` after each C statement,
    /// `; @0x…` in the IR text).
    pub addresses: bool,
}

/// What to do with one function.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Work {
    /// Only what the callers need: the summary (graph, lift, optimize, analysis).
    SummaryOnly,
    /// Every stage and the text; `declarations`: the text declares the structures the function
    /// uses (TYPES.md), else they are collected once per image.
    Full { verify: Option<VerifyOptions>, text: TextOptions, demand: Demand, declarations: bool },
}

/// What the callers show about a function, known after the bottom-up pass: the use of its
/// result (return demand) and the kinds of its result and parameters (kind demand).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Demand {
    pub result: ResultDemands,
    pub kinds: fd_analysis::types::KindDemand,
    /// Argument slots every direct caller sets although the function only passes them on
    /// (`InterfaceContext::extra_params`).
    pub extra_params: u16,
    /// Another implementation of the function's virtual slot is proven `void` and no caller
    /// reads its result: a value it leaves is no result, whatever the compiler keeps.
    pub slot_void: bool,
}

/// The IR stage `Session::ir_text` prints.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IrStage {
    /// Register form, as the lifter wrote it.
    Lifted,
    /// SSA form before simplification.
    Ssa,
    /// After `fd_opt::optimize`.
    Optimized,
    /// After `fd_analysis::analyze` (what the emitter prints).
    Analyzed,
}

/// The result of one function, borrowed from the worker that produced it.
#[derive(Debug)]
pub struct FuncOutput<'w> {
    pub id: FuncId,
    pub state: State,
    /// The function's text (empty for a summary-only run).
    pub text: &'w str,
    pub summary: Summary,
    /// What the stages did not understand, internal errors and verification failures.
    pub diagnostics: &'w [Diagnostic],
    pub stats: FuncStats,
    /// For return demand (INTERFACE.md section 5): per direct call or tail call, the static
    /// target, what the function does with its result ([`Use`]), and the argument slots beyond
    /// the callee's list the call sets for it and those it holds a constant in
    /// (`CallArgs::extra_passed`, `extra_constant`, `extra_prepared`, `extra_set_again`, `extra_forwards` in two
    /// halves); empty when the analysis did not
    /// run.
    pub uses: &'w [(Va, [Use; 2], [u16; 6])],
    /// Per direct call of a callee the analysis had no summary of (a member of the function's
    /// own call-graph component): the target, the argument slots of the guessed list, the slots
    /// that hold the function's own entry value of that register, and whether the text shows
    /// the callee's parameters instead (`CallArgs::presented`; otherwise the second pass
    /// processes the function again).
    pub guesses: &'w [Guess],
    /// Per virtual call site whose receiver's class is known (by address): what the function
    /// does with the result registers after the call (one answer per virtual slot, INTERFACE.md
    /// section 5).
    pub vcall_uses: &'w [(u64, [Use; 2])],
    /// Pointer-width constants the function uses as values (`Interface::addresses`).
    pub addresses: &'w [u64],
    /// The function's result is a `likely` value that return demand may change.
    pub demand_sensitive: Option<u8>,
    /// The type stage's facts (TYPES.md), for the whole-program merge; `None` when the analysis
    /// did not run.
    pub types: Option<&'w fd_analysis::types::Types>,
    /// The addresses the function's final IR uses (`fd_data::scan_function`), by address.
    pub data_uses: &'w [fd_data::Use],
    /// The function's virtual call sites (CLASSES.md part 2), by address.
    pub vcalls: &'w [fd_data::VcallSite],
    /// The emitter's facts of the text (its parameters and result as printed).
    pub(crate) facts: &'w FactBuffers,
    /// The tags the function anchored to the project's structures (`docs/reference/PROJECT.md`), and the
    /// recovered fields its text declares in their gaps: (structure, offset, bits, float).
    pub(crate) user_tags: &'w [(fd_analysis::types::Tag, fd_project::ctype::RecordId)],
    pub(crate) user_gaps: &'w [(fd_project::ctype::RecordId, u32, u16, bool)],
    /// What the anchors read of the function in this run, when they were computed.
    pub(crate) anchor_record: Option<&'w crate::project::AnchorRecord>,
}

/// What a caller does with a result register of a callee.
pub use fd_analysis::interface::ResultUse as Use;

/// [`FuncOutput::guesses`]: the target, the guessed list's register slots, the slots passing the
/// function's entry value on, the slots the call sets for its callee (`CallArgs::set_slots`), the
/// guessed list's stack arguments, and whether the text presented the callee.
pub(crate) type Guess = (Va, u16, u16, u16, u8, bool);

/// The summaries of the functions done so far, as one function's callees see them.
#[derive(Clone, Copy)]
pub(crate) struct Callees<'a> {
    pub schedule: &'a Schedule,
    pub summaries: &'a [OnceLock<Summary>],
    /// The fixpoint state of the tail cycles, and which pass of the function this is: what it
    /// assumes about the other members of its tail cycle (`fixpoint::Rounds::assume`).
    pub rounds: Option<&'a Rounds>,
    pub pass: Pass,
    /// Per function: the tags it anchored to a project's structures (`docs/reference/PROJECT.md`,
    /// "Anchors"), published with its summary for its callers; `None` without a project.
    pub anchors: Option<&'a [OnceLock<AnchorList>]>,
    /// A resident session's capture: per function, the anchor record of the run that published
    /// its anchors (its first run), for anchoring again after a project change.
    pub anchor_records: Option<&'a [OnceLock<crate::project::AnchorRecord>]>,
    /// The second pass's summaries of the functions that gained passed-on parameters
    /// (`demand::passed_on_params`), sorted: what their callers' second texts print. The
    /// callers' first texts and the analysis use the published summaries.
    pub overrides: &'a [(FuncId, Summary)],
    /// Every summary is complete (the second pass): a call of a member of the function's own
    /// call-graph component, lifted with the ABI's defaults, prints its callee's parameters
    /// (`CalleeFacts::presented`).
    pub presented: bool,
}

/// The tags one function anchored to a project's structures, sorted.
pub(crate) type AnchorList = Box<[(fd_analysis::types::Tag, fd_project::ctype::RecordId)]>;

/// All per-function scratch state of one thread.
pub struct Worker {
    builder: FuncGraphBuilder,
    graph: FuncGraph,
    lift: LiftScratch,
    lift_arm64: fd_arm64::LiftScratch,
    func: Function,
    /// The lifted function, kept for V3 in verify mode.
    lifted: Function,
    /// A second function for the SSA check in verify mode, then the function before analysis.
    spare: Function,
    opt: OptScratch,
    analysis: AnalysisScratch,
    /// What the analysis stages did to the current function (not kept with its statistics:
    /// the run keeps those of every function).
    analysis_stats: fd_analysis::AnalysisStats,
    facts: fd_analysis::Facts,
    frame_checker: FrameChecker,
    /// The optimized function, kept for the frame checker in verify mode.
    optimized: Function,
    resolver: ResolverBuffers,
    /// The registers the lifted function may write (`fd_analysis::interface::written_registers`).
    written: RegSet,
    fact_buffers: FactBuffers,
    /// The frame ranges only the function's own accesses reach (`Facts::private_frame`).
    private_frame: Vec<(i64, u32)>,
    decl: crate::typedecl::DeclScratch,
    uses: Vec<(Va, [Use; 2], [u16; 6])>,
    guesses: Vec<Guess>,
    vcall_uses: Vec<(u64, [Use; 2])>,
    demand_sensitive: Option<u8>,
    /// The analysis ran on the current function (its `facts` describe it).
    analyzed: bool,
    cfg: Cfg,
    dom: DomTree,
    regions: Regions,
    structure: StructureScratch,
    unthread: fd_opt::UnthreadScratch,
    /// `unthread` ran on the current function (its copies are in `unthread`).
    unthreaded: bool,
    /// The buffers of the region tree's check, which runs on every tree printed.
    region_check: VerifyScratch,
    /// The tree after un-threading failed its check: the note for the header of the function's
    /// second run, which structures without un-threading (`Worker::run`).
    retry_note: Option<Diagnostic>,
    /// This run of the function structures without un-threading (the second run).
    without_unthread: bool,
    /// The function's tree failed its check (an internal error, but the analysis and its facts
    /// are sound and go to the run as for any function).
    structure_failed: bool,
    verifier: Verifier,
    violations: Vec<Violation>,
    equiv: EquivChecker,
    emit: EmitScratch,
    ast_checker: AstChecker,
    /// The likely-facts check of every text, and the proven facts a text falls back to.
    likely: fd_emit::LikelyScratch,
    likely_check: fd_emit::LikelyScratch,
    /// What `fd_emit::check_frame` found wrong in the last text printed.
    frame_error: Option<String>,
    /// How many of the working function's likely facts its text takes back
    /// (`State::LikelyWithdrawn`): 0 none, 1 those `fd_emit::check_likely_lowered` named, 2 all.
    withdrawn: u8,
    /// At level 1: per call fact whether its likely argument list is taken back, and whether the
    /// likely result (`fd_emit::withdrawn`).
    withdraw: (Vec<bool>, bool),
    seeds: Vec<u64>,
    mnemonics: Mnemonics,
    /// What the simplifier read from constant memory: (address, bytes), for `--verify`.
    folded: RefCell<Vec<(u64, u8)>>,
    data_uses: Vec<fd_data::Use>,
    /// The virtual call sites of the function (CLASSES.md part 2), by address.
    vcall_sites: Vec<fd_data::VcallSite>,
    /// For the second pass: the argument slots of virtual calls by site (their implementations'
    /// parameters), sorted (`InterfaceContext::virtual_args`).
    pub(crate) virtual_args: Vec<(Va, u16)>,
    /// For the second pass: the classes the whole-program class flow gives values of the
    /// function, sorted (`TypeContext::flow`).
    pub(crate) flow_values: Vec<(fd_ir::Inst, u32)>,
    /// The class the flow shows the function a method of (`classflow::METHOD_VALUE` among
    /// `flow_values`), set when the function is analysed.
    flow_method: Option<u32>,
    /// For the project's pass: the structures the whole-program merge makes a project's
    /// (`docs/reference/PROJECT.md`, "Anchors").
    pub(crate) user_tags: Vec<(fd_analysis::types::Tag, fd_project::ctype::RecordId)>,
    /// Per view of the current function: the project's structure it is; and what disagreed.
    user_views: Vec<Option<fd_project::ctype::RecordId>>,
    user_conflicts: Vec<String>,
    /// The anchors of the current function's callees, and its own (`anchor`).
    callee_anchors: Vec<(fd_analysis::types::Tag, fd_project::ctype::RecordId)>,
    published_anchors: Vec<(fd_analysis::types::Tag, fd_project::ctype::RecordId)>,
    /// What the anchors read of the current function (`project::AnchorRecord`), and whether it
    /// was built for it (a project with records, or a resident session's capture).
    anchor_record: crate::project::AnchorRecord,
    anchored: bool,
    /// The classes of `data_uses`, for the header.
    targets: Vec<fd_data::index::Target>,
    text: String,
    diagnostics: Vec<Diagnostic>,
    stats: FuncStats,
    /// Unlifted counts of the lifter scratch a panic threw away.
    carried_unlifted: Vec<(String, u32)>,
    /// The last function was larger than [`LARGE_FUNCTION`]: the buffers are rebuilt before the
    /// next one.
    oversized: bool,
}

/// Lifted IR instructions above which a function's buffers are not kept for the next function:
/// every buffer of a worker grows to its largest function, and a run's few huge functions
/// (100,000 to 300,000 IR instructions on godot) would otherwise keep several hundred MB alive
/// in the workers. Below it, a worker reuses everything (no allocation per function).
const LARGE_FUNCTION: u32 = 100_000;

impl Default for Worker {
    fn default() -> Self {
        Self::new()
    }
}

impl Worker {
    pub fn new() -> Worker {
        Worker {
            builder: FuncGraphBuilder::new(),
            graph: FuncGraph::new(),
            lift: LiftScratch::new(),
            lift_arm64: fd_arm64::LiftScratch::new(),
            func: Function::new(&fd_x86::ISA),
            lifted: Function::new(&fd_x86::ISA),
            spare: Function::new(&fd_x86::ISA),
            opt: OptScratch::new(),
            analysis: AnalysisScratch::new(),
            analysis_stats: fd_analysis::AnalysisStats::default(),
            facts: fd_analysis::Facts::default(),
            frame_checker: FrameChecker::new(),
            optimized: Function::new(&fd_x86::ISA),
            resolver: ResolverBuffers::default(),
            written: RegSet::EMPTY,
            fact_buffers: FactBuffers::default(),
            private_frame: Vec::new(),
            decl: Default::default(),
            uses: Vec::new(),
            guesses: Vec::new(),
            vcall_uses: Vec::new(),
            demand_sensitive: None,
            analyzed: false,
            cfg: Cfg::new(),
            dom: DomTree::new(),
            regions: Regions::new(),
            structure: StructureScratch::new(),
            unthread: fd_opt::UnthreadScratch::new(),
            unthreaded: false,
            region_check: VerifyScratch::new(),
            retry_note: None,
            without_unthread: false,
            structure_failed: false,
            verifier: Verifier::new(),
            violations: Vec::new(),
            equiv: EquivChecker::new(),
            emit: EmitScratch::new(),
            ast_checker: AstChecker::new(),
            likely: fd_emit::LikelyScratch::default(),
            likely_check: fd_emit::LikelyScratch::default(),
            frame_error: None,
            withdrawn: 0,
            withdraw: (Vec::new(), false),
            seeds: Vec::new(),
            mnemonics: Mnemonics::default(),
            folded: RefCell::new(Vec::new()),
            data_uses: Vec::new(),
            vcall_sites: Vec::new(),
            virtual_args: Vec::new(),
            flow_values: Vec::new(),
            flow_method: None,
            user_tags: Vec::new(),
            user_views: Vec::new(),
            user_conflicts: Vec::new(),
            callee_anchors: Vec::new(),
            published_anchors: Vec::new(),
            anchor_record: Default::default(),
            anchored: false,
            targets: Vec::new(),
            text: String::new(),
            diagnostics: Vec::new(),
            stats: FuncStats::default(),
            carried_unlifted: Vec::new(),
            oversized: false,
        }
    }

    /// A fresh worker that keeps the unlifted counts of this one, and the inputs the driver set
    /// for the next function (`virtual_args`, `flow_values`: `run` rebuilds before processing
    /// it, after a huge function; losing them made the second pass's texts depend on which
    /// function the thread had processed before).
    fn rebuild(&mut self) {
        let mut carried = std::mem::take(&mut self.carried_unlifted);
        for &(m, n) in self.lift.unlifted() {
            carried.push((format!("{m:?}").to_lowercase(), n));
        }
        for &(m, n) in self.lift_arm64.unlifted() {
            carried.push((m.name().to_string(), n));
        }
        let virtual_args = std::mem::take(&mut self.virtual_args);
        let flow_values = std::mem::take(&mut self.flow_values);
        let user_tags = std::mem::take(&mut self.user_tags);
        *self = Worker::new();
        self.carried_unlifted = carried;
        self.virtual_args = virtual_args;
        self.flow_values = flow_values;
        self.user_tags = user_tags;
    }

    /// The worker's counts of unlifted instructions, to be put back with
    /// [`restore_unlifted`](Self::restore_unlifted): a function processed again was counted by
    /// its first run.
    pub(crate) fn unlifted_counts(&self) -> Vec<(String, u32)> {
        let mut counts = self.carried_unlifted.clone();
        for &(m, n) in self.lift.unlifted() {
            counts.push((format!("{m:?}").to_lowercase(), n));
        }
        for &(m, n) in self.lift_arm64.unlifted() {
            counts.push((m.name().to_string(), n));
        }
        counts
    }

    pub(crate) fn restore_unlifted(&mut self, counts: Vec<(String, u32)>) {
        self.carried_unlifted = counts;
        self.lift.clear_unlifted();
        self.lift_arm64.clear_unlifted();
    }

    /// Appends the instructions that became `Unknown` since this worker was created, per
    /// mnemonic name.
    pub fn unlifted(&self, out: &mut Vec<(String, u32)>) {
        out.extend(self.carried_unlifted.iter().cloned());
        for &(m, n) in self.lift.unlifted() {
            out.push((format!("{m:?}").to_lowercase(), n));
        }
        for &(m, n) in self.lift_arm64.unlifted() {
            out.push((m.name().to_string(), n));
        }
    }

    /// Runs `work` on function `id`, isolating panics: a panic is recorded as an internal error
    /// with its message, the worker is rebuilt (its unlifted counts are carried over) and the
    /// result says so.
    ///
    /// `publish` receives the function's summary exactly once, as soon as it is known (before
    /// structuring and text, so that the driver can release the callers early); a function that
    /// fails before that point publishes the empty summary.
    pub(crate) fn run<'w>(
        &'w mut self,
        session: &Session,
        id: FuncId,
        work: Work,
        callees: Option<Callees<'_>>,
        data: DataCtx<'_>,
        publish: &mut dyn FnMut(Summary),
    ) -> FuncOutput<'w> {
        let _t = fd_core::phase!("function");
        if self.oversized {
            self.rebuild();
            // The buffers just freed are huge (and rare: a few dozen functions on godot).
            let _t = fd_core::phase!("function.release");
            crate::sys::release_free_memory();
        }
        let mut published = false;
        let outcome = {
            let mut once = |summary: Summary| {
                if !published {
                    published = true;
                    publish(summary);
                }
            };
            catch_unwind(AssertUnwindSafe(|| {
                let first = self.process(session, id, work, callees, data, &mut once);
                if self.retry_note.is_none() {
                    return first;
                }
                // The tree after un-threading failed its check: the function once more, structured
                // without un-threading (the same IR up to there, so the same summary).
                self.without_unthread = true;
                let second = self.process(session, id, work, callees, data, &mut |_| {});
                self.without_unthread = false;
                second
            }))
        };
        if !published {
            publish(Summary::default());
        }
        let (state, summary) = match outcome {
            Ok(result) => result,
            Err(payload) => {
                self.rebuild();
                let message = format!("panic: {}", panic_message(&*payload));
                self.diagnostics.push(internal(session.program().function(id).entry(), message));
                self.text.clear();
                text::write_failed_header(
                    &mut self.text,
                    session,
                    id,
                    State::InternalError,
                    &self.diagnostics,
                );
                (State::InternalError, Summary::default())
            }
        };
        let ok = state != State::InternalError || self.structure_failed;
        self.oversized = self.stats.lift.ir_insts > LARGE_FUNCTION;
        FuncOutput {
            id,
            state,
            text: &self.text,
            summary,
            diagnostics: &self.diagnostics,
            stats: self.stats,
            uses: if ok { &self.uses } else { &[] },
            guesses: if ok { &self.guesses } else { &[] },
            vcall_uses: if ok { &self.vcall_uses } else { &[] },
            addresses: if ok { &self.facts.interface.addresses } else { &[] },
            demand_sensitive: self.demand_sensitive.filter(|_| ok),
            types: (ok && self.analyzed).then_some(&self.facts.types),
            data_uses: if ok { &self.data_uses } else { &[] },
            vcalls: if ok { &self.vcall_sites } else { &[] },
            facts: &self.fact_buffers,
            user_tags: if ok && self.anchored { &self.published_anchors } else { &[] },
            user_gaps: &self.fact_buffers.user.gaps,
            anchor_record: (ok && self.analyzed && self.anchored).then_some(&self.anchor_record),
        }
    }

    fn process(
        &mut self,
        session: &Session,
        id: FuncId,
        work: Work,
        callees: Option<Callees<'_>>,
        data: DataCtx<'_>,
        publish: &mut dyn FnMut(Summary),
    ) -> (State, Summary) {
        self.text.clear();
        self.data_uses.clear();
        self.vcall_sites.clear();
        self.vcall_uses.clear();
        self.diagnostics.clear();
        // The second run of a function whose un-threaded tree failed its check says so.
        let retried = self.retry_note.is_some();
        self.diagnostics.extend(self.retry_note.take());
        self.structure_failed = retried;
        self.withdrawn = 0;
        self.stats = FuncStats::default();
        self.uses.clear();
        self.guesses.clear();
        self.demand_sensitive = None;
        self.analyzed = false;
        self.anchored = false;
        self.published_anchors.clear();
        self.unthreaded = false;
        self.facts.interface.clear();
        self.facts.types.clear();
        if let Some(callees) = callees {
            self.count_callee_summaries(session, id, callees);
        }
        let (verify, text_options, demand, declarations) = match work {
            Work::Full { verify, text, demand, declarations } => (verify, Some(text), demand, declarations),
            Work::SummaryOnly => (None, None, Demand::default(), false),
        };
        let function = session.program().function(id);
        let entry = function.entry();
        if session.options().max_function_insts.is_some_and(|max| function.num_instructions() > max) {
            self.diagnostics.push(Diagnostic {
                severity: Severity::Warning,
                code: DiagCode::SizeCutoff,
                va: Some(entry),
                message: Cow::Owned(format!(
                    "{} machine instructions, more than the cut-off of {}: not decompiled",
                    function.num_instructions(),
                    session.options().max_function_insts.unwrap_or(0)
                )),
            });
            text::write_failed_header(&mut self.text, session, id, State::SizeCutoff, &self.diagnostics);
            return (State::SizeCutoff, Summary::default());
        }

        let mut clock = Instant::now();
        let t = fd_core::phase!("graph");
        let graph = self.build_graph(session, id);
        drop(t);
        if let Err(error) = graph {
            self.diagnostics.push(internal(entry, format!("discovery produced an invalid graph: {error}")));
            text::write_failed_header(&mut self.text, session, id, State::InternalError, &self.diagnostics);
            return (State::InternalError, Summary::default());
        }
        self.lap(&mut clock, Stage::Graph);

        let component = callees.and_then(|c| c.schedule.component_of(id));
        let t = fd_core::phase!("lift");
        self.resolver.prepare(&self.graph, id, session.program(), session.isa(), session.abi(), callees);
        self.lift_function(session, callees, component);
        if let Some(callees) = callees {
            self.count_exits(session, id, callees, component);
        }
        drop(t);
        self.lap(&mut clock, Stage::Lift);
        #[cfg(test)]
        crate::tests::maybe_panic(entry);
        let mut state = if retried { State::InternalError } else { State::Ok };
        if let Some(options) = verify {
            let ok = self.check_ir("lift", entry, false);
            self.lap(&mut clock, Stage::Verify);
            if !ok {
                return self.verify_failed(session, id);
            }
            let t = fd_core::phase!("verify.ssa");
            self.func.compact_into(&mut self.lifted);
            // SSA construction alone, on a copy, so that the checked pipeline is the real one.
            self.func.compact_into(&mut self.spare);
            build_ssa_with(&mut self.spare, &mut self.opt.ssa, session.abi().entry_values);
            drop(t);
            let ok = self.check_ir("ssa", entry, true);
            self.lap(&mut clock, Stage::Verify);
            if !ok {
                return self.verify_failed(session, id);
            }
            let t = fd_core::phase!("optimize");
            self.optimize_function(data.view, session.abi());
            drop(t);
            self.lap(&mut clock, Stage::Optimize);
            if !self.check_ir("optimize", entry, false) {
                self.lap(&mut clock, Stage::Verify);
                return self.verify_failed(session, id);
            }
            if !self.check_equiv(session, data.view, entry, &options) {
                state = State::VerifyFailed;
            }
            // The function before the analysis, for the frame-aware equivalence checks.
            self.optimized.clone_from(&self.func);
            self.lap(&mut clock, Stage::Verify);
        } else {
            let _t = fd_core::phase!("optimize");
            self.optimize_function(data.view, session.abi());
            self.lap(&mut clock, Stage::Optimize);
        }

        let (summary, well_formed) = self.analyze_function(
            session, id, callees, component, verify, demand, data.view, &mut clock, &mut state,
        );
        self.analyzed = true;
        publish(summary);
        // Publishing releases callers (the driver's work, not a stage's).
        clock = Instant::now();
        if !well_formed {
            return self.verify_failed(session, id);
        }
        let t = fd_core::phase!("data");
        data::scan(&self.func, data.view, &mut self.data_uses);
        self.record_vcalls(session, id);
        drop(t);
        self.lap(&mut clock, Stage::Data);
        let Some(text_options) = text_options else { return (State::Ok, summary) };
        // An import thunk is listed, not decompiled: its body is one jump to the import.
        if let Some(import) = session.program().function(id).thunk_import() {
            text::write_thunk(&mut self.text, session, id, import, state, &self.diagnostics);
            return (state, summary);
        }

        // `FrameInfo` holds instruction ids: the function is not compacted from here on (the
        // CFG rewrites in front of structuring add instructions and blocks, they renumber none).
        self.unthreaded = !session.options().no_unthread && !self.without_unthread;
        if self.unthreaded {
            let t = fd_core::phase!("unthread");
            if verify.is_some() {
                self.spare.clone_from(&self.func);
            }
            let stats = fd_opt::unthread_structured(
                &mut self.func,
                &mut self.unthread,
                &mut self.cfg,
                &mut self.dom,
                &mut self.regions,
                &mut self.structure,
            );
            drop(t);
            self.stats.unthread = stats;
            let (mut insts, mut calls) = (0, 0);
            for pairs in self.unthread.copies().blocks() {
                for &(_, copy) in pairs {
                    let op = self.func.op(copy);
                    if op != fd_ir::Op::Param && !op.is_terminator() {
                        insts += 1;
                        calls += u32::from(op == fd_ir::Op::Call);
                    }
                }
            }
            self.stats.duplicated[2] = insts;
            self.stats.duplicated[3] = calls;
            if let Some(options) = verify
                && stats.changed()
            {
                self.lap(&mut clock, Stage::Structure);
                if !self.check_ir("unthread", entry, false) {
                    self.lap(&mut clock, Stage::Verify);
                    return self.verify_failed(session, id);
                }
                if !self.check_unthread(session, entry, &options) {
                    state = State::VerifyFailed;
                }
                self.lap(&mut clock, Stage::Verify);
            }
        } else {
            let t = fd_core::phase!("structure.cfg");
            if !self.analysis.take_cfg(&self.analysis_stats, &mut self.cfg) {
                self.cfg.compute(&self.func);
            }
            self.dom.compute(&self.func, &self.cfg);
            drop(t);
            let t = fd_core::phase!("structure");
            structure(&self.func, &self.cfg, &self.dom, &mut self.regions, &mut self.structure);
            drop(t);
        }
        // Un-threading keeps every path of the function: a block it left unreachable would print
        // under `// not reached from the entry:` while the code reaches it (and the paths that
        // reached it now go elsewhere). The function is processed again without it.
        let lost = self.unthread.lost_block(&self.func, &self.cfg);
        #[cfg(test)]
        let lost = crate::tests::maybe_lose(entry, &self.func, lost);
        if self.unthreaded
            && self.stats.unthread.changed()
            && let Some(block) = lost
        {
            self.structure_failed = true;
            let va = self
                .func
                .block_insts(block)
                .map(|inst| self.func.inst_va(inst))
                .find(|&va| va != fd_ir::SYNTHETIC);
            let at = va.map_or_else(String::new, |va| format!(" @{:#x}", va.0));
            self.retry_note = Some(internal(
                entry,
                format!(
                    "unthread: the entry no longer reaches block {block}{at}; structured again without un-threading"
                ),
            ));
            return (State::InternalError, summary);
        }
        #[cfg(test)]
        crate::tests::maybe_damage(
            entry,
            &mut self.regions,
            self.unthreaded && self.stats.unthread.changed(),
        );
        // Every tree is checked before it is printed (linear, STRUCTURE.md section 3): the text
        // must not state control flow the function does not have.
        let t = fd_core::phase!("structure.check");
        let checked = verify_regions_with(&self.func, &self.cfg, &self.regions, &mut self.region_check);
        drop(t);
        if let Err(error) = checked {
            self.structure_failed = true;
            let message = format!(
                "structure: the region tree failed its check: {}",
                error.describe(&self.func, &self.regions)
            );
            if self.unthreaded && self.stats.unthread.changed() {
                self.retry_note =
                    Some(internal(entry, format!("{message}; structured again without un-threading")));
                return (State::InternalError, summary);
            }
            self.diagnostics.push(internal(
                entry,
                format!("{message}; printed flat instead: the blocks in order, every jump a goto"),
            ));
            let flat = fd_structure::Options { max_blocks: 0, ..fd_structure::Options::DEFAULT };
            structure_with(&self.func, &self.cfg, &self.dom, &flat, &mut self.regions, &mut self.structure);
            let checked = verify_regions_with(&self.func, &self.cfg, &self.regions, &mut self.region_check);
            if let Err(error) = checked {
                let message = format!(
                    "structure: the flat form failed its check too: {}",
                    error.describe(&self.func, &self.regions)
                );
                self.diagnostics.push(internal(entry, message));
                text::write_failed_header(
                    &mut self.text,
                    session,
                    id,
                    State::InternalError,
                    &self.diagnostics,
                );
                return (State::InternalError, summary);
            }
            state = State::InternalError;
        }
        let t = fd_core::phase!("structure.metrics");
        self.stats.structure = Metrics::of(&self.func, &self.regions);
        drop(t);
        self.lap(&mut clock, Stage::Structure);

        // A `likely` fact may change names and types, never the computation shown: a text whose
        // likely facts leave one out (`fd_emit::check_likely_lowered`, on the lowering just
        // printed) is printed again from the proven facts, with a diagnostic and its own state;
        // the checks of verify mode then run on that text.
        let (text_start, diagnostics_len, first_state) = (self.text.len(), self.diagnostics.len(), state);
        let mut withdrawn_note = String::new();
        loop {
            if let Some(options) = verify {
                // Before the header, which shows the state and the diagnostics.
                if !self.check_ast(session, data, entry, &options)
                    && matches!(state, State::Ok | State::LikelyWithdrawn)
                {
                    state = State::VerifyFailed;
                }
                self.lap(&mut clock, Stage::Verify);
            }

            let t = fd_core::phase!("text.header");
            text::write_header(
                &mut self.text,
                session,
                id,
                state,
                &self.graph,
                &self.stats,
                &self.diagnostics,
            );
            data::write_header_lines(
                &mut self.text,
                session,
                data,
                entry,
                &self.data_uses,
                &mut self.targets,
            );
            if let Some(class) =
                self.flow_method.and_then(|c| session.class_index().get(fd_classes::ClassId(c)))
            {
                use std::fmt::Write;
                let _ = writeln!(
                    self.text,
                    " * class: {} (likely: every caller passes an object of the class as the first argument, used as the class's own: a non-virtual method of it, or a function taking one)",
                    class.name.replace("*/", "* /")
                );
            }
            drop(t);
            let t = fd_core::phase!("text.interface");
            text::write_interface(&mut self.text, session, &self.func, &self.facts);
            text::write_library_prototype(&mut self.text, session, id, &self.facts.summary);
            // The project's report goes here once the text is printed.
            let report_at = self.text.len();
            text::close_header(&mut self.text);
            drop(t);
            let _t = fd_core::phase!("text.declarations");
            if declarations && !self.facts.types.views.is_empty() {
                crate::typedecl::write_views(
                    &mut self.text,
                    &self.facts.types,
                    session.imports.records(),
                    Some(session.class_types()),
                    session.project().map(|b| (b, &self.user_views[..])),
                    &mut self.decl,
                );
            }
            drop(_t);
            let hidden = self.emit_function(session, data, function.code_size(), text_options);
            #[cfg(test)]
            let hidden = match hidden {
                None if self.withdrawn == 0
                    && crate::tests::hides_unpresented(session, entry, &self.guesses) =>
                {
                    // Taken back: nothing (the next text is this one, withdrawn).
                    self.withdraw.0.clear();
                    self.withdraw.1 = false;
                    Some("test: a call inside the component not presented".to_string())
                }
                other => other,
            };
            if let Some(bound) = session.project() {
                let user = bound.func(id);
                let printed = self.emit.print.comments_printed();
                let unprinted = user
                    .map_or(&[][..], |u| &u.lines[..])
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| !printed.get(k).copied().unwrap_or(false))
                    .map(|(_, (va, text))| (*va, text.clone()));
                let mut lines = String::new();
                crate::project::report_lines(
                    &mut lines,
                    user,
                    &self.fact_buffers.user,
                    &self.user_conflicts,
                    unprinted,
                );
                self.text.insert_str(report_at, &lines);
            }
            // Taken back: first the likely decisions that lead to what is hidden, then (should
            // that text still hide something) every likely decision.
            if let Some(hidden) = hidden
                && self.withdrawn < 2
            {
                self.text.truncate(text_start);
                self.diagnostics.truncate(diagnostics_len);
                state = first_state;
                self.withdrawn += 1;
                if self.withdrawn == 2 {
                    let what = hidden.split("; taken back").next().unwrap_or(&hidden);
                    let _ = write!(
                        withdrawn_note,
                        "; then {what}; taken back: every likely result and argument list"
                    );
                } else {
                    withdrawn_note = hidden;
                }
                let message = withdrawn_note.clone();
                self.diagnostics.push(Diagnostic {
                    severity: Severity::Warning,
                    code: DiagCode::LikelyWithdrawn,
                    va: Some(entry),
                    message: Cow::Owned(message),
                });
                if state == State::Ok {
                    state = State::LikelyWithdrawn;
                }
                continue;
            }
            break;
        }
        self.lap(&mut clock, Stage::Emit);
        // C scales `p + x` by the size of what `p` points to: the text adds bytes only to
        // pointers to bytes (EMIT.md section 2). A text that breaks it is no text.
        if self.stats.pointer_sums[1] != 0 {
            let message = format!(
                "emit: {} sums on a pointer not declared as a pointer to bytes",
                self.stats.pointer_sums[1]
            );
            self.diagnostics.push(internal(entry, message));
            state = State::InternalError;
        }
        // Each frame object the text names is a C variable of its own: an access printed through
        // one must stay inside it (`fd_emit::check_frame`, a walk over the statement tree; verify
        // mode runs it as part of its AST check).
        if verify.is_none()
            && let Some(error) = self.frame_error.take()
        {
            self.diagnostics.push(internal(entry, format!("emit: {error}")));
            state = State::InternalError;
        }
        (state, summary)
    }

    /// The stack and interface stages (`fd_analysis`), with their checkers in verify mode;
    /// returns the summary to publish (empty when a checker failed) and whether the IR is still
    /// well formed.
    #[allow(clippy::too_many_arguments)]
    fn analyze_function(
        &mut self,
        session: &Session,
        id: FuncId,
        callees: Option<Callees<'_>>,
        component: Option<u32>,
        verify: Option<VerifyOptions>,
        demand: Demand,
        view: &fd_data::View<'_>,
        clock: &mut Instant,
        state: &mut State,
    ) -> (Summary, bool) {
        let entry = session.program().function(id).entry();
        // Taken out for the duration (its buffers keep their capacity), so that `self` stays free.
        let buffers = std::mem::take(&mut self.resolver);
        let virtual_args = std::mem::take(&mut self.virtual_args);
        let mut flow_values = std::mem::take(&mut self.flow_values);
        // (The marker goes back with the values: a rebuilt worker reads it again.)
        let method_at = flow_values.iter().position(|v| v.0.as_u32() == crate::classflow::METHOD_VALUE);
        let method_entry = method_at.map(|at| flow_values.remove(at));
        self.flow_method = method_entry.map(|m| m.1);
        let flow_method = self.flow_method;
        let arch = session.image().arch();
        let resolver = Resolver::new(
            session.program(),
            arch,
            session.abi(),
            &session.imports,
            callees,
            component,
            &buffers,
        );
        let facts = session.analysis_facts();
        let is_check = |va: Va| facts.is_check(va);
        let names = session.names();
        let strings = ImageStrings(&names);
        let own = session.own_proto(id).and_then(|i| session.imports.own(i)).map(|p| (p, Evidence::Likely));
        let address =
            |at: Va, value: u64| data::in_image(view, value) && data::is_address(arch, view, at, value);
        let class_model =
            crate::classtypes::ClassModel { index: session.class_index(), types: session.class_types() };
        let ctx = fd_analysis::Context {
            stack: facts.context(&is_check).stack,
            interface: InterfaceContext {
                callees: Some(&resolver),
                own,
                noreturn: session.program().function(id).is_noreturn(),
                strings: Some(&strings),
                unknown_call: Some(session.call_sets()),
                written: Some(self.written),
                verify: verify.is_some(),
                result_demand: demand.result,
                weak_unread_void: session.keeps_unread_results() && !demand.slot_void,
                extra_params: demand.extra_params,
                virtual_args: &virtual_args,
            },
            types: TypeContext {
                facts: Some(&resolver),
                records: Some(session.imports.records()),
                own: session.own_proto(id).and_then(|i| session.imports.own_types(i)),
                disabled: session.options().no_types,
                address: Some(&address),
                demand: demand.kinds,
                this_class: session
                    .class_types()
                    .this_class(session.class_index(), entry.0)
                    .map(|c| c.0)
                    .or(flow_method),
                classes: Some(&class_model),
                // (A structor's object is its first argument, returned or not: a function
                // that builds the class in its hidden result slot is a candidate of it.)
                return_slot_first: session.class_types().itanium
                    && !session.class_types().is_structor(session.class_index(), entry.0),
                flow: &flow_values,
            },
        };
        let abi = session.abi();
        let t = fd_core::phase!("analyze");
        let mut stats = analyze_stack_stage(&mut self.func, abi, &ctx, &mut self.facts, &mut self.analysis);
        if verify.is_some() {
            self.lap(clock, Stage::Analyze);
            self.spare.clone_from(&self.func);
            self.lap(clock, Stage::Verify);
        }
        analyze_interface_stage(&mut self.func, abi, &ctx, &mut self.facts, &mut self.analysis, &mut stats);
        self.diagnostics.extend(self.facts.frame.diagnostics.iter().cloned());
        self.analysis_stats = stats;
        self.stats.analyzed_insts = stats.output_insts;
        self.stats.premises = self.facts.frame.premises;
        self.stats.count_interface(&self.func, abi, &self.facts, &stats);
        self.record_uses(abi);
        drop(t);
        self.lap(clock, Stage::Analyze);
        let t = fd_core::phase!("types");
        analyze_types_stage(&self.func, abi, &ctx, &mut self.facts, &mut self.analysis);
        drop(t);
        self.stats.types = self.facts.types.stats;
        self.anchor(session, id, callees, component);
        self.lap(clock, Stage::Types);
        let mut well_formed = true;
        if let Some(options) = verify {
            well_formed = self.check_ir("analyze", entry, false);
            if !well_formed {
                *state = State::VerifyFailed;
            } else {
                let mut frame_options = FrameCheckOptions {
                    runs: options.equiv_runs,
                    seed: entry.0,
                    step_limit: options.step_limit,
                    sp: abi.sp,
                    shadow_space: abi.shadow_space,
                    object_bytes: 64,
                    escape_rule: EscapeRule::WholeFrame,
                    frame: &self.facts.frame,
                    is_check: Some(&is_check),
                    canary: facts.sources(),
                    independent_answers: false,
                };
                // The stack stage, then the interface stage (which narrows call snapshots: callees
                // answer independently of them there).
                let t = fd_core::phase!("verify.stack");
                let stack = self.frame_checker.check(&self.optimized, &self.spare, &frame_options);
                drop(t);
                if let Err(mismatch) = stack {
                    self.diagnostics.push(internal(entry, format!("verify(stack): {mismatch}")));
                    *state = State::VerifyFailed;
                }
                frame_options.independent_answers = true;
                let t = fd_core::phase!("verify.interface");
                let interface = self.frame_checker.check(&self.spare, &self.func, &frame_options);
                drop(t);
                if let Err(mismatch) = interface {
                    self.diagnostics.push(internal(entry, format!("verify(interface): {mismatch}")));
                    *state = State::VerifyFailed;
                }
                if let Some(problem) = self.facts.interface.check.take() {
                    self.diagnostics.push(internal(entry, format!("verify(summary): {problem}")));
                    *state = State::VerifyFailed;
                }
            }
            self.lap(clock, Stage::Verify);
        }
        let summary = if *state == State::VerifyFailed { Summary::default() } else { self.facts.summary };
        let _ = resolver;
        self.resolver = buffers;
        self.virtual_args = virtual_args;
        if let (Some(at), Some(entry)) = (method_at, method_entry) {
            flow_values.insert(at, entry);
        }
        self.flow_values = flow_values;
        (summary, well_formed)
    }

    /// Which of the function's structures are the project's (`docs/reference/PROJECT.md`, "Anchors"), from
    /// its own facts and its callees' anchors (outside its call-graph component: those are
    /// complete before it starts, whatever the threads); published for its callers.
    fn anchor(
        &mut self,
        session: &Session,
        id: FuncId,
        callees: Option<Callees<'_>>,
        component: Option<u32>,
    ) {
        self.user_views.clear();
        self.user_conflicts.clear();
        self.anchored = false;
        let bound = session.project().filter(|b| b.record_count > 0);
        let capture = callees.and_then(|c| c.anchor_records);
        if bound.is_none() && capture.is_none() {
            return;
        }
        let _t = fd_core::phase!("types.project");
        self.anchor_record =
            crate::project::AnchorRecord::of(&self.func, &self.facts.interface, &self.facts.types);
        self.anchored = true;
        if let Some(records) = capture
            && let Some(cell) = records.get(id.index())
        {
            let _ = cell.set(self.anchor_record.clone());
        }
        let Some(bound) = bound else {
            self.published_anchors.clear();
            return;
        };
        self.callee_anchors.clear();
        if let Some(c) = callees
            && let Some(lists) = c.anchors
        {
            for edge in session.program().callees(id) {
                let g = edge.function();
                if c.schedule.component_of(g) == component && component.is_some() {
                    continue;
                }
                if let Some(list) = lists.get(g.index()).and_then(OnceLock::get) {
                    self.callee_anchors.extend_from_slice(list);
                }
            }
            self.callee_anchors.sort_unstable();
            self.callee_anchors.dedup_by_key(|e| e.0);
        }
        let input = crate::project::AnchorInput {
            id,
            record: &self.anchor_record,
            extra: &self.user_tags,
            callees: &self.callee_anchors,
            classes: session.user_classes(),
        };
        crate::project::anchor_views(
            bound,
            &input,
            &mut self.user_views,
            &mut self.user_conflicts,
            &mut self.published_anchors,
        );
        if let Some(c) = callees
            && let Some(lists) = c.anchors
            && let Some(cell) = lists.get(id.index())
        {
            let _ = cell.set(self.published_anchors.clone().into_boxed_slice());
        }
    }

    /// The emitter's input for the working function: the interface stage's facts, the session's
    /// names. Calls `f` with it and the emitter's scratch.
    fn with_emit_input<R>(
        &mut self,
        session: &Session,
        data: DataCtx<'_>,
        size: u64,
        options: TextOptions,
        f: impl FnOnce(&EmitInput<'_>, &mut EmitScratch, &mut AstChecker, &[u64], &mut String) -> R,
    ) -> R {
        let t = fd_core::phase!("text.facts");
        self.mnemonics.fill(&self.func, session.image());
        let id = session.program().function_at(self.func.va);
        let names = EmitNames {
            names: session.names(),
            image: session.image(),
            program: session.program(),
            classes: data.classes,
            mnemonics: &self.mnemonics,
            data,
            uses: &self.data_uses,
            class_types: session.class_types(),
            defs: session.project().map(|b| &b.project.defs),
        };
        let classes = ClassCtx {
            index: session.class_index(),
            types: session.class_types(),
            method: self.flow_method.map(fd_classes::ClassId),
        };
        let taken = |name: &str| session.name_table().is_taken(name);
        let user = match (session.project(), id) {
            (Some(bound), Some(id)) => Some(crate::facts::UserCtx {
                bound,
                func: bound.func(id),
                views: &self.user_views,
                taken: &taken,
            }),
            _ => None,
        };
        self.fact_buffers.fill(
            &self.func,
            session.abi(),
            &self.facts.interface,
            &self.facts.types,
            session.imports.records(),
            Some(classes),
            |reg| id.and_then(|id| session.param_name_in(id, reg)),
            if self.unthreaded { self.unthread.copies() } else { fd_opt::Copies::default() },
            user,
        );
        let lists = self.fact_buffers.take_lists();
        let (mut params, mut calls, mut fields, mut structs, mut vptrs, mut comments, mut frame_names) = (
            detach_params(lists.params),
            detach_calls(lists.calls),
            detach_fields(lists.fields),
            detach_structs(lists.structs),
            detach_vptrs(lists.vptrs),
            detach_named(lists.comments),
            detach_named(lists.frame_names),
        );
        let (mut enum_values, mut enums) = (detach_named(lists.enum_values), detach_enums(lists.enums));
        self.fact_buffers.fill_enum_values(&mut enum_values);
        self.fact_buffers.fill_fields(&mut fields);
        self.fact_buffers.fill_vptrs(Some(classes.types), &mut vptrs);
        let facts = self.fact_buffers.facts(
            &mut params,
            &mut calls,
            &fields,
            &vptrs,
            Some(classes.types),
            &mut structs,
            &mut comments,
            &mut frame_names,
            &enum_values,
            &mut enums,
            size,
        );
        self.private_frame.clear();
        self.private_frame.extend(self.facts.frame.slots.iter().filter_map(|slot| {
            let private =
                matches!(slot.kind, SlotKind::Saved(_) | SlotKind::Canary) && slot.base == Base::Entry;
            private.then_some((slot.offset, slot.size))
        }));
        self.private_frame.sort_unstable();
        let facts = Facts { private_frame: &self.private_frame, ..facts };
        drop(t);
        let input = EmitInput {
            func: &self.func,
            cfg: &self.cfg,
            dom: &self.dom,
            regions: &self.regions,
            abi: session.abi(),
            facts: &facts,
            names: &names,
            options: EmitOptions { addr_comments: options.addresses, ..EmitOptions::default() },
        };
        let (emit, checker, seeds, text) =
            (&mut self.emit, &mut self.ast_checker, &self.seeds, &mut self.text);
        let result = match self.withdrawn {
            0 => f(&input, emit, checker, seeds, text),
            1 => fd_emit::with_withdrawn_facts(
                &input,
                &mut self.likely,
                (&self.withdraw.0, self.withdraw.1),
                |input| f(input, emit, checker, seeds, text),
            ),
            _ => fd_emit::with_proven_facts(&input, &mut self.likely, |input| {
                f(input, emit, checker, seeds, text)
            }),
        };
        let structs = detach_structs(structs);
        let enums = detach_enums(enums);
        let lists = Lists {
            params: detach_params(params),
            calls: detach_calls(calls),
            fields: detach_fields(fields),
            structs,
            vptrs: detach_vptrs(vptrs),
            comments: detach_named(comments),
            frame_names: detach_named(frame_names),
            enums,
            enum_values: detach_named(enum_values),
        };
        self.fact_buffers.return_lists(lists);
        result
    }

    /// Prints the working function's body; returns what its likely facts leave out of it, if
    /// anything (`fd_emit::check_likely_lowered`).
    fn emit_function(
        &mut self,
        session: &Session,
        data: DataCtx<'_>,
        size: u64,
        options: TextOptions,
    ) -> Option<String> {
        let mut likely = std::mem::take(&mut self.likely_check);
        let (stats, hidden, frame) =
            self.with_emit_input(session, data, size, options, |input, scratch, _, _, text| {
                let t = fd_core::phase!("emit");
                let stats = fd_emit::emit(input, text, scratch);
                drop(t);
                let frame = fd_emit::check_frame(&scratch.ast).err();
                let _t = fd_core::phase!("text.likely");
                let hidden = fd_emit::check_likely_lowered(input, scratch, &mut likely).err().map(|hidden| {
                    // What the next text takes back.
                    let (calls, result) = fd_emit::withdrawn(&likely);
                    let mut taken = String::new();
                    for k in calls.iter().enumerate().filter(|&(_, &w)| w).map(|(k, _)| k) {
                        if let Some(fact) = input.facts.calls.get(k) {
                            let sep = if taken.is_empty() { "" } else { ", " };
                            let _ = write!(taken, "{sep}{}", input.func.inst_va(fact.call));
                        }
                    }
                    let calls = if taken.is_empty() {
                        String::new()
                    } else {
                        format!("the likely argument lists of the calls at {taken}")
                    };
                    let both = if !calls.is_empty() && result { " and " } else { "" };
                    let result = if result {
                        "the likely result (printed as the first integer and vector result registers)"
                    } else {
                        ""
                    };
                    format!("{hidden}; taken back: {calls}{both}{result}")
                });
                (stats, hidden, frame)
            });
        self.frame_error = frame;
        if hidden.is_some() {
            let (calls, result) = fd_emit::withdrawn(&likely);
            self.withdraw.0.clear();
            self.withdraw.0.extend_from_slice(calls);
            self.withdraw.1 = result;
        }
        self.likely_check = likely;
        self.stats.vcalls_printed = [stats.vcalls_class, stats.vcalls_generic, stats.vcalls_resolved];
        self.stats.pointer_sums = [stats.pointer_sums, stats.pointer_sums_bad];
        self.stats.duplicated[0] = stats.copied_statements;
        self.stats.duplicated[1] = stats.copied_calls;
        hidden
    }

    /// `fd_emit::check_ast` on `equiv_runs` seeds (from the entry address; odd seeds let calls
    /// scribble over memory).
    fn check_ast(
        &mut self,
        session: &Session,
        data: DataCtx<'_>,
        entry: Va,
        options: &VerifyOptions,
    ) -> bool {
        let _t = fd_core::phase!("verify.ast");
        self.seeds.clear();
        self.seeds.extend((0..u64::from(options.equiv_runs)).map(|i| entry.0.wrapping_add(i)));
        let result = self.with_emit_input(
            session,
            data,
            0,
            TextOptions::default(),
            |input, scratch, checker, seeds, _| checker.check(input, scratch, seeds),
        );
        match result {
            Ok(()) => true,
            Err(error) => {
                self.diagnostics.push(internal(entry, format!("verify(emit): {error}")));
                false
            }
        }
    }

    /// The virtual call sites of the function, for the cross references: static class, slot,
    /// the resolved target, and the arguments the text passes.
    fn record_vcalls(&mut self, session: &Session, id: FuncId) {
        let model =
            crate::classtypes::ClassModel { index: session.class_index(), types: session.class_types() };
        let abi = session.abi();
        let interface = &self.facts.interface;
        for v in &self.facts.types.vcalls {
            let (resolved, _) = model.resolve(v);
            // The receiver is always passed (`FactBuffers::fill` adds it).
            let mut args = 1u16;
            if let Some(call) = interface.calls.iter().find(|c| c.call == v.call) {
                if v.class.is_some() && !call.tail {
                    self.vcall_uses.push((self.func.inst_va(v.call).0, call.result_use));
                } else if v.class.is_some() {
                    // A jump: what the callee returns is what the function returns.
                    self.vcall_uses.push((self.func.inst_va(v.call).0, [Use::Forwarded; 2]));
                }
                for arg in interface.call_args(call) {
                    if let fd_analysis::interface::Loc::Reg(r) = arg.loc
                        && let Some(k) =
                            fd_analysis::interface::ParamShape::slot_of(abi, r).filter(|&k| k < 16)
                    {
                        args |= 1 << k;
                    }
                }
            }
            self.vcall_sites.push(fd_data::VcallSite {
                function: id.index() as u32,
                site: self.func.inst_va(v.call).0,
                class: v.class.unwrap_or(fd_data::VcallSite::NO_CLASS),
                offset: v.offset,
                slot: v.slot,
                resolved: resolved.unwrap_or(0),
                args,
            });
        }
        self.vcall_sites.sort_unstable_by_key(|s| s.site);
        self.vcall_uses.sort_unstable_by_key(|s| s.0);
    }

    /// Fills `uses` and `demand_sensitive` from the interface (see [`FuncOutput::uses`]).
    fn record_uses(&mut self, abi: &fd_ir::AbiDesc) {
        self.uses.clear();
        self.guesses.clear();
        let interface = &self.facts.interface;
        for call in &interface.calls {
            let Some(target) = call.target else { continue };
            self.uses.push((
                target,
                call.result_use,
                [
                    call.extra_passed,
                    call.extra_constant,
                    call.extra_prepared,
                    call.extra_set_again,
                    call.extra_forwards as u16,
                    (call.extra_forwards >> 16) as u16,
                ],
            ));
            if call.callee == fd_analysis::interface::CalleeKind::Unknown && !call.tail {
                let (mut guessed, mut forwarded, mut stack) = (0u16, 0u16, 0u8);
                for arg in interface.call_args(call) {
                    match arg.loc {
                        fd_analysis::interface::Loc::Reg(reg) => {
                            if let Some(k) = ParamShape::slot_of(abi, reg).filter(|&k| k < 16) {
                                guessed |= 1 << k;
                            }
                        }
                        fd_analysis::interface::Loc::Stack(_) => stack = stack.saturating_add(1),
                    }
                }
                // The argument registers that still hold the function's own entry value.
                let site = self.func.inst(call.call).site();
                let regs = self.func.site_reads(site);
                let snapshot = self.func.args(call.call);
                let head = snapshot.len().saturating_sub(regs.len());
                for (&reg, &v) in regs.iter().zip(&snapshot[head..]) {
                    if let Some(k) = ParamShape::slot_of(abi, reg).filter(|&k| k < 16)
                        && self.func.op(v) == Op::EntryReg
                        && self.func.inst(v).reg() == reg
                    {
                        forwarded |= 1 << k;
                    }
                }
                self.guesses.push((target, guessed, forwarded, call.set_slots, stack, call.presented));
            }
        }
        let shape = interface.result.shape;
        let sensitive = shape.kind == fd_analysis::interface::ResultKind::Value
            && shape.evidence == Evidence::Likely
            && !interface.result.from_prototype;
        let vec = shape.reg.is_some() && shape.reg == abi.vec_results.first().copied();
        self.demand_sensitive = if interface.result.candidate.is_some() {
            Some(crate::demand::WEAK_CANDIDATE)
        } else if interface.result.unused_voids {
            Some(crate::demand::UNUSED_VOIDS)
        } else {
            sensitive.then_some(u8::from(vec))
        };
    }

    fn lap(&mut self, clock: &mut Instant, stage: Stage) {
        let now = Instant::now();
        self.stats.add_time(stage, now - *clock);
        *clock = now;
    }

    fn count_callee_summaries(&mut self, session: &Session, id: FuncId, callees: Callees<'_>) {
        let own = callees.schedule.component_of(id);
        for edge in session.program().callees(id) {
            let callee = edge.function();
            if callees.schedule.component_of(callee) == own {
                self.stats.recursive_callees += 1;
            } else if callees.summaries[callee.index()].get().is_some() {
                self.stats.summaries_seen += 1;
            } else {
                self.stats.summaries_missing += 1;
            }
        }
    }

    fn build_graph(&mut self, session: &Session, id: FuncId) -> Result<(), fd_core::FuncGraphError> {
        session.program().function(id).graph(&mut self.builder, &mut self.graph)?;
        let stats = &mut self.stats;
        stats.blocks = self.graph.num_blocks() as u32;
        for block in self.graph.blocks().iter() {
            match block.end_kind {
                BlockEnd::IndirectJump => stats.unresolved_jumps += 1,
                BlockEnd::Invalid | BlockEnd::Unknown => stats.unknown_ends += 1,
                _ => {}
            }
        }
        stats.unproven_tables = self.graph.tables().iter().filter(|table| !table.bound_proven).count() as u32;
        Ok(())
    }

    /// Lifts the graph with the call resolver (callee summaries, import prototypes), and records
    /// the registers the lifted code may write. `prepare` must have run on `self.resolver`.
    fn lift_function(&mut self, session: &Session, callees: Option<Callees<'_>>, component: Option<u32>) {
        let image = session.image();
        let code = |va: Va, len: usize| match image.bytes_at(va.0, len as u64) {
            Bytes::Mapped(bytes) => Some(bytes),
            _ => None,
        };
        let resolver = Resolver::new(
            session.program(),
            image.arch(),
            session.abi(),
            &session.imports,
            callees,
            component,
            &self.resolver,
        );
        match image.arch() {
            fd_image::Arch::X86 | fd_image::Arch::X86_64 => {
                let options = LiftOptions {
                    all_flags: false,
                    resolver: Some(&resolver),
                    through_rax: &session.through_rax,
                    bitness: image.arch().bitness(),
                };
                self.stats.lift = fd_x86::lift_with(
                    &self.graph,
                    &code,
                    session.abi(),
                    &options,
                    &mut self.func,
                    &mut self.lift,
                );
                self.diagnostics.extend(self.lift.diagnostics.iter().cloned());
            }
            fd_image::Arch::Aarch64 => {
                let options = fd_arm64::LiftOptions { all_flags: false, resolver: Some(&resolver) };
                let s = fd_arm64::lift_with(
                    &self.graph,
                    &code,
                    session.abi(),
                    &options,
                    &mut self.func,
                    &mut self.lift_arm64,
                );
                self.stats.lift = fd_x86::LiftStats {
                    machine_insts: s.machine_insts,
                    exact: s.exact,
                    intrinsic: s.intrinsic,
                    unknown: s.unknown,
                    ir_insts: s.ir_insts,
                    ir_blocks: s.ir_blocks,
                };
                self.diagnostics.extend(self.lift_arm64.diagnostics.iter().cloned());
            }
        }
        self.written = written_registers(&self.func);
    }

    /// Counts the calls and exits of the lifted function whose target has no summary for it
    /// (`FuncStats::exits`).
    fn count_exits(&mut self, session: &Session, id: FuncId, callees: Callees<'_>, component: Option<u32>) {
        let program = session.program();
        let schedule = callees.schedule;
        let c = &mut self.stats.exits;
        if component.is_some_and(|own| schedule.is_cyclic(own)) {
            c.cycle_functions = 1;
            c.cycle_insts = self.stats.lift.machine_insts;
        }
        let unit = schedule.unit_of(id);
        if unit.is_some_and(|u| schedule.is_tail_cycle(u)) {
            c.tail_cycle_functions = 1;
            c.tail_cycle_insts = self.stats.lift.machine_insts;
        }
        for block in self.func.blocks() {
            for inst in self.func.block_insts(block) {
                let op = self.func.op(inst);
                if op == Op::IndirectJump {
                    c.ijumps += 1;
                    continue;
                }
                if !matches!(op, Op::Call | Op::TailCall) {
                    continue;
                }
                let site = self.func.site(self.func.inst(inst).site());
                let Some(target) = site.target else { continue };
                if program.import_at(self.func.inst_va(inst)).is_some() {
                    continue;
                }
                let tail = op == Op::TailCall;
                let id = program.function_at(target);
                if id.is_some_and(|id| program.function(id).thunk_import().is_some()) {
                    continue;
                }
                let known = id.is_some_and(|id| callees.summaries[id.index()].get().is_some_and(|s| s.known));
                match id {
                    Some(id) if !tail && schedule.component_of(id) == component => c.component_calls += 1,
                    Some(id) if tail && schedule.unit_of(id) == unit => c.cycle_tails += 1,
                    Some(id) if tail && schedule.component_of(id) == component && known => {
                        c.component_tails += 1
                    }
                    _ if known => {}
                    _ if tail => c.unknown_tails += 1,
                    _ => c.unknown_calls += 1,
                }
            }
        }
    }

    /// `fd_opt::optimize` with the image's constant memory (premise P5).
    fn optimize_function(&mut self, view: &fd_data::View<'_>, abi: &fd_ir::AbiDesc) {
        self.folded.borrow_mut().clear();
        let memory = Constants { view, reads: &self.folded };
        let stats = optimize_with(&mut self.func, &mut self.opt, Some(&memory), abi.entry_values);
        self.stats.ssa_insts = stats.ssa_insts;
        self.stats.opt_insts = stats.output_insts;
        self.stats.opt_blocks = stats.output_blocks;
        self.stats.loads_folded = stats.simplify.loads_folded;
        self.stats.calls_made_direct = stats.simplify.calls_made_direct;
    }

    /// Runs the IR verifier on the working function (or the SSA copy); records the first
    /// violation as a diagnostic.
    fn check_ir(&mut self, stage: &str, entry: Va, spare: bool) -> bool {
        let _t = fd_core::phase!("verify.ir");
        self.violations.clear();
        let func = if spare { &self.spare } else { &self.func };
        self.verifier.verify(func, &mut self.violations);
        let Some(first) = self.violations.first() else { return true };
        let more = self.violations.len() - 1;
        let mut message = format!("verify({stage}): {first}");
        if more > 0 {
            let _ = write!(message, " (and {more} more)");
        }
        self.diagnostics.push(internal(entry, message));
        false
    }

    /// V3 between the lifted and the optimized function, with the image's bytes at every address
    /// the simplifier read as constant (read from the image again, not from what was folded).
    fn check_equiv(
        &mut self,
        session: &Session,
        view: &fd_data::View<'_>,
        entry: Va,
        options: &VerifyOptions,
    ) -> bool {
        let _t = fd_core::phase!("verify.equiv");
        let fixed = self.equiv.fixed_memory();
        fixed.clear();
        let mut bytes = [0u8; 64];
        for &(va, len) in self.folded.borrow().iter() {
            let out = &mut bytes[..usize::from(len)];
            if view.read_constant(va, out) {
                fixed.add(va, out);
            }
        }
        let mut skip = RegSet::EMPTY;
        skip.insert(session.abi().sp);
        let equiv = EquivOptions {
            runs: options.equiv_runs,
            seed: entry.0,
            step_limit: options.step_limit,
            scribble_skip: skip,
            entry_values: session.abi().entry_values,
            ..EquivOptions::default()
        };
        match self.equiv.check(&self.lifted, &self.func, &equiv) {
            Ok(_) => true,
            Err(mismatch) => {
                self.diagnostics.push(internal(entry, format!("verify(equiv): {mismatch}")));
                false
            }
        }
    }

    /// V3 of the CFG rewrites in front of structuring: the function before them (in `spare`)
    /// and after.
    fn check_unthread(&mut self, session: &Session, entry: Va, options: &VerifyOptions) -> bool {
        let mut skip = RegSet::EMPTY;
        skip.insert(session.abi().sp);
        let equiv = EquivOptions {
            runs: options.equiv_runs,
            seed: entry.0,
            step_limit: options.step_limit,
            scribble_skip: skip,
            entry_values: session.abi().entry_values,
            ..EquivOptions::default()
        };
        match self.equiv.check(&self.spare, &self.func, &equiv) {
            Ok(_) => true,
            Err(mismatch) => {
                self.diagnostics.push(internal(entry, format!("verify(unthread): {mismatch}")));
                false
            }
        }
    }

    fn verify_failed(&mut self, session: &Session, id: FuncId) -> (State, Summary) {
        self.text.clear();
        text::write_failed_header(&mut self.text, session, id, State::VerifyFailed, &self.diagnostics);
        (State::VerifyFailed, Summary::default())
    }

    /// Appends the IR of function `id` at `stage` to `out`.
    pub(crate) fn lift_ir(
        &mut self,
        session: &Session,
        id: FuncId,
        stage: IrStage,
    ) -> Result<&Function, String> {
        self.build_graph(session, id).map_err(|e| format!("discovery produced an invalid graph: {e}"))?;
        // Callees are not processed here: every call keeps the ABI's defaults.
        self.resolver.prepare(&self.graph, id, session.program(), session.isa(), session.abi(), None);
        self.lift_function(session, None, None);
        let view = session.view();
        match stage {
            IrStage::Lifted => {}
            IrStage::Ssa => build_ssa_with(&mut self.func, &mut self.opt.ssa, session.abi().entry_values),
            IrStage::Optimized => self.optimize_function(&view, session.abi()),
            IrStage::Analyzed => {
                self.optimize_function(&view, session.abi());
                let mut clock = Instant::now();
                let mut state = State::Ok;
                self.analyze_function(
                    session,
                    id,
                    None,
                    None,
                    None,
                    Demand::default(),
                    &view,
                    &mut clock,
                    &mut state,
                );
            }
        }
        Ok(&self.func)
    }

    pub(crate) fn ir_text(
        &mut self,
        session: &Session,
        id: FuncId,
        stage: IrStage,
        options: TextOptions,
        out: &mut String,
    ) -> Result<(), String> {
        let func = self.lift_ir(session, id, stage)?;
        let start = out.len();
        fd_ir::print(func, out);
        if !options.addresses {
            text::strip_provenance(out, start);
        }
        Ok(())
    }
}

/// The image's string literals, for the interface stage's format rules.
struct ImageStrings<'a, 's>(&'a crate::names::Names<'s>);

impl fd_analysis::interface::Strings for ImageStrings<'_, '_> {
    fn string_at(&self, va: u64) -> Option<&[u8]> {
        self.0.string_literal(Va(va))
    }
}

fn internal(va: Va, message: String) -> Diagnostic {
    Diagnostic {
        severity: Severity::Error,
        code: DiagCode::Internal,
        va: Some(va),
        message: Cow::Owned(message),
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    if let Some(text) = payload.downcast_ref::<&str>() {
        text
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text
    } else {
        "(no message)"
    }
}
