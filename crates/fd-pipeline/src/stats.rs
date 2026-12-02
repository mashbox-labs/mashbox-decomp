//! Statistics of one function and of a whole run, printable as a table and as JSON.

use std::fmt::Write;
use std::time::{Duration, Instant};

use fd_analysis::interface::{CalleeKind, Evidence, ResultKind};
use fd_analysis::{AnalysisStats, Facts};
use fd_ir::{AbiDesc, Function, Op};
use fd_structure::Metrics;
use fd_x86::{LiftStats, Mnemonic};

use crate::json::JsonWriter;

/// The per-function stages, in pipeline order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    /// Materialising the `FuncGraph` from the program.
    Graph,
    Lift,
    /// SSA construction and simplification (`fd_opt::optimize`).
    Optimize,
    /// `fd_analysis::analyze`: stack frame and interface, with their re-simplifications.
    Analyze,
    /// `fd_analysis::analyze_types_stage`: kinds, structures (TYPES.md).
    Types,
    /// The data scan of the final IR (`fd_data::scan_function`).
    Data,
    /// `Cfg`, `DomTree` and `structure`.
    Structure,
    /// Writing the text: the header and `fd_emit::emit`.
    Emit,
    /// The checkers of `--verify` (all of them together).
    Verify,
}

impl Stage {
    pub const ALL: [Stage; 9] = [
        Stage::Graph,
        Stage::Lift,
        Stage::Optimize,
        Stage::Analyze,
        Stage::Types,
        Stage::Data,
        Stage::Structure,
        Stage::Emit,
        Stage::Verify,
    ];
    pub const COUNT: usize = Stage::ALL.len();

    pub fn name(self) -> &'static str {
        match self {
            Stage::Graph => "graph",
            Stage::Lift => "lift",
            Stage::Optimize => "optimize",
            Stage::Analyze => "analyze",
            Stage::Types => "types",
            Stage::Data => "data",
            Stage::Structure => "structure",
            Stage::Emit => "emit",
            Stage::Verify => "verify",
        }
    }
}

/// How the processing of one function ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, PartialOrd, Ord, Hash)]
pub enum State {
    /// Every stage ran.
    #[default]
    Ok,
    /// Larger than `Options::max_function_insts`: not processed.
    SizeCutoff,
    /// A `--verify` checker failed (the function's diagnostics say which).
    VerifyFailed,
    /// A stage panicked or a stage's input contract was broken: a bug.
    InternalError,
    /// The `likely` facts would have left a computation out of the text
    /// (`fd_emit::check_likely_lowered`): the decisions that led to it are taken back (a `likely`
    /// result printed as the first integer and vector result registers, a call with its argument
    /// registers; every likely decision if that is not enough), and the diagnostics say what was
    /// hidden and what was taken back. Every check passes on that text.
    LikelyWithdrawn,
}

impl State {
    pub const ALL: [State; 5] =
        [State::Ok, State::SizeCutoff, State::VerifyFailed, State::InternalError, State::LikelyWithdrawn];

    pub fn name(self) -> &'static str {
        match self {
            State::Ok => "ok",
            State::SizeCutoff => "size-cutoff",
            State::VerifyFailed => "verify-failed",
            State::InternalError => "internal-error",
            State::LikelyWithdrawn => "likely-withdrawn",
        }
    }
}

/// What the pipeline measured on one function.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct FuncStats {
    pub blocks: u32,
    /// Indirect jumps discovery left unresolved (`BlockEnd::IndirectJump`).
    pub unresolved_jumps: u32,
    /// Blocks that end in undecodable bytes or where control could not be followed.
    pub unknown_ends: u32,
    /// Jump tables whose bound is a heuristic.
    pub unproven_tables: u32,
    pub lift: LiftStats,
    /// IR instructions after SSA construction and after simplification.
    pub ssa_insts: u32,
    pub opt_insts: u32,
    pub opt_blocks: u32,
    /// Live IR instructions after the analysis.
    pub analyzed_insts: u32,
    /// The premises the stack analysis relied on (printed in the header).
    pub premises: fd_analysis::stack::Premises,
    pub structure: Metrics,
    /// What the CFG rewrites in front of structuring did (OPT.md section 5).
    pub unthread: fd_opt::UnthreadStats,
    /// Direct callees outside the function's call-graph component whose summary was
    /// available, and those whose summary was missing (a scheduling bug: always 0 in a run).
    pub summaries_seen: u32,
    pub summaries_missing: u32,
    /// Direct callees in the same component (recursion): their summary is unknown by design.
    pub recursive_callees: u32,
    /// Nanoseconds spent per [`Stage`].
    pub nanos: [u64; Stage::COUNT],
    pub interface: InterfaceCounters,
    /// Transfers to code whose summary the function cannot have (INTERFACE.md section 2).
    pub exits: ExitCounters,
    /// What the type stage found (TYPES.md).
    pub types: fd_analysis::types::TypeStats,
    /// Loads from constant memory the simplifier replaced by their value (premise P5).
    pub loads_folded: u32,
    /// Calls and tail calls those folds made direct.
    pub calls_made_direct: u32,
    /// Virtual calls printed through the receiver's class, generically (`VCALL`), resolved.
    pub vcalls_printed: [u32; 3],
    /// Byte arithmetic printed on pointers without a cast, and on pointers not declared as
    /// pointers to bytes (an invariant: 0; `fd_emit::EmitStats::pointer_sums`).
    pub pointer_sums: [u32; 2],
    /// Duplicated text: statements (and calls among them) printed for copies of exit tails
    /// (`fd_emit::EmitStats::copied_statements`), and the instructions (and calls) of the
    /// joins un-threading copied (node splitting), not counting parameters and terminators.
    pub duplicated: [u32; 4],
}

/// What the data index of a run holds (`docs/internals/DATA.md`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DataCounts {
    pub strings_referenced: u64,
    pub strings_scanned: u64,
    pub globals: u64,
    /// Tables listed (with evidence), those with a class name from RTTI (Itanium or MSVC), those
    /// some function installs, and their entries.
    pub vtables: u64,
    pub vtables_rtti: u64,
    pub vtables_stored: u64,
    pub vtable_entries: u64,
    /// (function, address) records.
    pub xrefs: u64,
}

/// What the class model of a run holds (`docs/internals/CLASSES.md`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ClassCounts {
    pub classes: u64,
    /// Classes RTTI identifies, and those RTTI names only as a base (no vtable).
    pub with_rtti: u64,
    pub rtti_only: u64,
    pub tables: u64,
    /// Base edges by status.
    pub edges_rtti: u64,
    pub edges_likely: u64,
    /// Slots by kind: introduced, override, inherited, pure, destructor, deleting destructor,
    /// thunk, unknown.
    pub methods: [u64; 8],
    /// Slots whose function is one body in unrelated classes.
    pub folded: u64,
    pub constructors: u64,
    pub destructors: u64,
    pub sizes: u64,
    /// Functions named by the model (they had no other name).
    pub derived_names: u64,
}

/// What the reporter calls say (`docs/internals/NAMES.md`, "Names from strings").
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct StringCounts {
    pub reporters: u64,
    pub reporter_calls: u64,
    pub functions_with_file: u64,
    /// Functions the rules name.
    pub named: u64,
    /// Of those, the ones whose name the session uses: they had no name, or the class model's.
    pub named_from_sub: u64,
    pub named_from_vtable: u64,
    /// Registration tables, their entries, and the functions they named.
    pub tables: u64,
    pub registrations: u64,
    pub named_from_tables: u64,
    /// Functions whose calls carry names but which got none.
    pub candidates_only: u64,
    /// Functions without any name (`sub_<hex>`) after all name sources.
    pub unnamed: u64,
}

macro_rules! counters {
    ($(#[$doc:meta])* $name:ident, $total:ident { $($(#[$fdoc:meta])* $field:ident,)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
        pub struct $name {
            $($(#[$fdoc])* pub $field: u32,)*
        }

        /// The sum of [`
        #[doc = stringify!($name)]
        /// `] over the functions of a run.
        #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
        pub struct $total {
            $(pub $field: u64,)*
        }

        impl $total {
            pub fn add(&mut self, c: &$name) {
                $(self.$field += u64::from(c.$field);)*
            }

            /// (name, value) of every counter, in declaration order.
            pub fn fields(&self) -> [(&'static str, u64); [$(stringify!($field)),*].len()] {
                [$((stringify!($field), self.$field)),*]
            }
        }
    };
}

counters! {
    /// Counters of the analysis stages over the final IR of one function.
    InterfaceCounters, InterfaceTotals {
        /// `calldef` and block `param` instructions after the analysis stages.
        calldefs,
        params,
        /// `Call` instructions and the registers of their snapshots (stack pointer included).
        calls,
        call_operands,
        /// Calls by what their callee interface came from.
        calls_summary,
        calls_proto,
        calls_unknown,
        /// Calls and tail calls whose argument list is proven.
        calls_proven_args,
        /// `Return` instructions and their snapshot registers.
        returns,
        return_operands,
        /// The function's own parameter list: proven, or with a `likely` part.
        params_proven,
        params_likely,
        /// The function's result: proven void, likely or proven value, undecided.
        result_void,
        result_value_likely,
        result_value_proven,
        result_unknown,
        /// Variadic by the register save area pattern.
        variadic,
        /// The stack stage proved every exit balanced and every callee-saved register preserved.
        frame_proven,
        /// `Return` snapshot entries the summary made unnecessary.
        return_operands_removed,
    }
}

counters! {
    /// The calls and exits of the lifted function whose target's summary the function cannot
    /// have, by kind (INTERFACE.md section 2, "Exits to code without a summary").
    ExitCounters, ExitTotals {
        /// The function is a member of a call-graph cycle (a component with an inner edge),
        /// and its machine instructions.
        cycle_functions,
        cycle_insts,
        /// The function is a member of a tail cycle (its unit's summaries are a fixpoint).
        tail_cycle_functions,
        tail_cycle_insts,
        /// Calls of a function of the same component (recursion: the ABI's defaults, premise
        /// P1).
        component_calls,
        /// Tail calls (and fall-outs) to a function of the same component outside the tail
        /// cycle (its summary is done first), and to a member of the same tail cycle.
        component_tails,
        cycle_tails,
        /// Direct calls and tail calls to an address that is no function entry, or to a
        /// function whose summary is unknown (its processing failed).
        unknown_calls,
        unknown_tails,
        /// Unresolved indirect jumps (`IndirectJump` terminators of the lifted IR).
        ijumps,
    }
}

impl FuncStats {
    pub fn add_time(&mut self, stage: Stage, time: Duration) {
        self.nanos[stage as usize] += time.as_nanos() as u64;
    }

    /// Counts the final IR of the analysed function and its interface.
    pub(crate) fn count_interface(
        &mut self,
        func: &Function,
        abi: &AbiDesc,
        facts: &Facts,
        analysis: &AnalysisStats,
    ) {
        let c = &mut self.interface;
        *c = InterfaceCounters { ..InterfaceCounters::default() };
        for block in func.blocks() {
            for inst in func.block_insts(block) {
                match func.op(inst) {
                    Op::CallDef => c.calldefs += 1,
                    Op::Param => c.params += 1,
                    Op::Call => {
                        c.calls += 1;
                        c.call_operands += func.site_reads(func.inst(inst).site()).len() as u32;
                    }
                    Op::Return => {
                        c.returns += 1;
                        c.return_operands += func.site_reads(func.inst(inst).site()).len() as u32;
                    }
                    _ => {}
                }
            }
        }
        let interface = &facts.interface;
        for call in interface.calls.iter().filter(|call| !call.tail) {
            match call.callee {
                CalleeKind::Summary => c.calls_summary += 1,
                CalleeKind::Proto => c.calls_proto += 1,
                CalleeKind::Unknown => c.calls_unknown += 1,
            }
        }
        c.calls_proven_args =
            interface.calls.iter().filter(|call| call.evidence == Evidence::Proven).count() as u32;
        match interface.params_evidence {
            Evidence::Proven => c.params_proven = 1,
            Evidence::Likely => c.params_likely = 1,
        }
        let result = interface.result.shape;
        match (result.kind, result.evidence) {
            (ResultKind::Void, _) => c.result_void = 1,
            (ResultKind::Value, Evidence::Proven) => c.result_value_proven = 1,
            (ResultKind::Value, Evidence::Likely) => c.result_value_likely = 1,
            (ResultKind::Unknown, _) => c.result_unknown = 1,
        }
        c.variadic = u32::from(interface.variadic);
        let frame = &facts.frame;
        c.frame_proven = u32::from(frame.balanced && abi.callee_saved.is_subset(&frame.preserved));
        c.return_operands_removed = analysis.interface.return_operands_removed;
    }
}

/// Sums of the type stage's counters over functions.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct TypeTotals {
    pub pointer_values: u64,
    pub float_values: u64,
    pub signed_values: u64,
    pub conflicts: u64,
    pub views: u64,
    pub fields: u64,
    pub adopted: u64,
    pub library_views: u64,
    /// Functions whose `this` has its class's layout; class layout views (CLASSES.md part 2).
    pub this_typed: u64,
    pub class_views: u64,
    /// Virtual calls recognised, with the receiver's class known, with a proven receiver.
    pub vcalls: u64,
    pub vcalls_class: u64,
    pub vcalls_exact: u64,
    /// Class views from the whole-program class flow (second texts).
    pub flow_views: u64,
    /// Virtual calls without the receiver's class, by where the receiver comes from.
    pub untyped_receivers: [u64; fd_analysis::types::Origin::COUNT],
}

impl TypeTotals {
    fn add(&mut self, t: &fd_analysis::types::TypeStats) {
        self.pointer_values += u64::from(t.pointer_values);
        self.float_values += u64::from(t.float_values);
        self.signed_values += u64::from(t.signed_values);
        self.conflicts += u64::from(t.conflicts);
        self.views += u64::from(t.views);
        self.fields += u64::from(t.fields);
        self.adopted += u64::from(t.adopted);
        self.library_views += u64::from(t.library_views);
        self.this_typed += u64::from(t.this_typed);
        self.class_views += u64::from(t.class_views);
        self.vcalls += u64::from(t.vcalls);
        self.vcalls_class += u64::from(t.vcalls_class);
        self.vcalls_exact += u64::from(t.vcalls_exact);
        self.flow_views += u64::from(t.flow_views);
        for (total, &n) in self.untyped_receivers.iter_mut().zip(&t.untyped_receivers) {
            *total += u64::from(n);
        }
    }
}

/// Totals of a run. Every counter is a sum over functions, so it does not depend on the
/// scheduling; times do.
#[derive(Clone, Debug, Default)]
pub struct RunStats {
    pub functions: u64,
    /// Functions per [`State`].
    pub states: [u64; 5],
    pub code_bytes: u64,
    pub blocks: u64,
    pub machine_insts: u64,
    pub insts_exact: u64,
    pub insts_intrinsic: u64,
    pub insts_unknown: u64,
    pub lifted_insts: u64,
    pub ssa_insts: u64,
    pub opt_insts: u64,
    pub analyzed_insts: u64,
    pub unresolved_jumps: u64,
    pub unknown_ends: u64,
    pub unproven_tables: u64,
    pub structure: Metrics,
    /// Functions the CFG rewrites in front of structuring changed, blocks merged into a common
    /// test, edges sent back to a test, copies of joins.
    pub unthread_functions: u64,
    pub unthread_merged: u64,
    pub unthread_redirected: u64,
    pub unthread_copies: u64,
    /// Redirects un-threading planned and dropped because another redirect of the round took
    /// the edge their proof needs, or whose proof failed among the others (OPT.md section 5,
    /// conditions 8 and 9), and the functions they were in.
    pub unthread_dropped: u64,
    pub unthread_refused: u64,
    pub unthread_dropped_functions: u64,
    pub summaries_seen: u64,
    pub summaries_missing: u64,
    pub recursive_callees: u64,
    pub interface: InterfaceTotals,
    pub exits: ExitTotals,
    /// The fixpoints over the summaries of tail cycles (INTERFACE.md section 2).
    pub fixpoint: crate::fixpoint::FixpointStats,
    /// The calls inside call-graph cycles against premise P1.
    pub recursion: crate::fixpoint::RecursionStats,
    /// Functions processed a second time because return demand changed their result.
    pub demand_reruns: u64,
    pub types: TypeTotals,
    /// The whole-program structure merge (TYPES.md section 3).
    pub unify: fd_analysis::types::unify::UnifyStats,
    /// Groups of functions by the structure of their first parameter (TYPES.md section 3b):
    /// groups, their functions, those of them grouped by their callers' objects, and the
    /// constructor-like ones.
    pub struct_groups: [u32; 4],
    /// The class layouts of `types.h` (CLASSES.md part 2).
    pub class_layouts: crate::classdecl::ClassLayoutStats,
    /// Bytes of the structure declarations (`types.h`), when the sink takes them.
    pub types_bytes: u64,
    /// Virtual call sites (CLASSES.md part 2), of a run over every function.
    pub vcalls: crate::vcalls::VcallCounts,
    /// The whole-program class flow (CLASSES.md part 2), of a run over every function.
    pub classflow: crate::classflow::FlowStats,
    /// Virtual calls printed through the receiver's class, generically, resolved.
    pub vcalls_printed: [u64; 3],
    /// Byte arithmetic printed on pointers without a cast, and of those on pointers not declared
    /// as pointers to bytes (always 0).
    pub pointer_sums: [u64; 2],
    /// Sums of [`FuncStats::duplicated`].
    pub duplicated: [u64; 4],
    /// Wall time of the merge and of writing the declarations.
    pub unify_time: Duration,
    pub loads_folded: u64,
    pub calls_made_direct: u64,
    /// The data index, when the run built one; and the wall time of building it (the image
    /// scan before the function phase and the merge after it).
    pub data: Option<DataCounts>,
    pub data_time: Duration,
    /// The class model and the wall time of building it (before the function phase, when this
    /// run built it).
    pub classes: Option<ClassCounts>,
    pub classes_time: Duration,
    /// What the reporter calls say, and the wall time of reading them (beside the class model,
    /// when this run did it).
    pub strings: Option<StringCounts>,
    pub strings_time: Duration,
    /// Unlifted machine instructions per mnemonic, most frequent first (ties by name).
    pub unlifted: Vec<(String, u64)>,
    /// Thread time per [`Stage`], summed over workers.
    pub stage_nanos: [u64; Stage::COUNT],
    /// Phases outside the per-function work, in wall time.
    pub load: Duration,
    pub discover: Duration,
    /// Building the component graph.
    pub schedule: Duration,
    /// Reading the debug information (at open) and building the name table (demangling every
    /// name), when this run did it.
    pub names: Duration,
    /// The data statics (string and vtable runs), built beside the name table before the function
    /// phase, when this run built them.
    pub statics: Duration,
    /// Return demand's second pass, wall time (part of [`RunStats::wall`]).
    pub demand: Duration,
    /// Thread time spent in the driver around the stages: catching panics, publishing results,
    /// the sink, the ready queue.
    pub driver_nanos: u64,
    /// Thread time of the longest chain of call-graph components, each counted as its slowest
    /// member with all its stages: about the least time the parallel phase can take with any
    /// number of threads.
    pub critical_path: u64,
    /// Writing the index files and merging the output at the end, wall time.
    pub finish: Duration,
    /// Wall time of the parallel phase.
    pub wall: Duration,
    /// CPU time of the process during the parallel phase, if the system reports it.
    pub cpu: Option<Duration>,
    /// Peak resident set size of the process so far, if the system reports it.
    pub peak_rss: Option<u64>,
    pub threads: usize,
    /// Bytes written by the sink.
    pub output_bytes: u64,
    /// With the phase timers on (`fd_core::prof`): resident memory at points of the run,
    /// (point, anonymous bytes, file-backed bytes).
    pub memory: Vec<(&'static str, u64, u64)>,
    /// With the phase timers on: the run's wall-clock sections in order, from the start of
    /// discovery, with the CPU time the process used in each (how many cores were busy).
    pub timeline: Vec<Section>,
    /// Functions printed again by the project's pass (`docs/reference/PROJECT.md`, "Anchors").
    pub project_reruns: u64,
    /// The machine code of those functions, in bytes.
    pub project_rerun_bytes: u64,
    /// Wall time of the project's pass (choosing the functions and printing them again).
    pub project_time: Duration,
}

/// One wall-clock section of a run (`RunStats::timeline`).
#[derive(Clone, Copy, Debug)]
pub struct Section {
    pub name: &'static str,
    /// From the start of discovery.
    pub start: Duration,
    pub wall: Duration,
    /// CPU time of every thread of the process during the section.
    pub cpu: Option<Duration>,
    /// The most resident memory (anonymous and file-backed) seen during the section (sampled
    /// every 10 ms), in bytes.
    pub rss: Option<u64>,
}

/// Records [`Section`]s: each `mark` closes the section that began at the previous one.
pub(crate) struct Timeline {
    enabled: bool,
    origin: Instant,
    last: Instant,
    last_cpu: Option<u64>,
    pub(crate) sections: Vec<Section>,
    /// The resident memory's maximum since the last mark, kept by `sampler`.
    rss: std::sync::Arc<(std::sync::atomic::AtomicU64, std::sync::atomic::AtomicBool)>,
    sampler: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Timeline {
    fn drop(&mut self) {
        self.rss.1.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(sampler) = self.sampler.take() {
            let _ = sampler.join();
        }
    }
}

impl Timeline {
    /// A timeline whose sections start now (`origin` is where its times count from); records
    /// nothing unless the phase timers are on.
    pub(crate) fn new(origin: Instant) -> Timeline {
        let enabled = fd_core::prof::enabled();
        let now = Instant::now();
        let last_cpu = if enabled { crate::sys::process_cpu_nanos() } else { None };
        let rss = std::sync::Arc::new((Default::default(), Default::default()));
        let sampler = enabled.then(|| {
            let rss = std::sync::Arc::clone(&rss);
            std::thread::spawn(move || {
                use std::sync::atomic::Ordering::Relaxed;
                let (max, stop): &(std::sync::atomic::AtomicU64, std::sync::atomic::AtomicBool) = &rss;
                while !stop.load(Relaxed) {
                    if let Some((anon, file)) = crate::sys::rss_now() {
                        max.fetch_max(anon + file, Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            })
        });
        Timeline { enabled, origin, last: now, last_cpu, sections: Vec::new(), rss, sampler }
    }

    /// Adds a section measured elsewhere (`start` from the origin).
    pub(crate) fn add(&mut self, name: &'static str, start: Duration, wall: Duration, cpu: Option<Duration>) {
        if self.enabled {
            self.sections.push(Section { name, start, wall, cpu, rss: None });
        }
    }

    /// Closes the current section as `name`.
    pub(crate) fn mark(&mut self, name: &'static str) {
        if !self.enabled {
            return;
        }
        let now = Instant::now();
        let cpu = crate::sys::process_cpu_nanos();
        let used = cpu.zip(self.last_cpu).map(|(a, b)| Duration::from_nanos(a.saturating_sub(b)));
        let start = self.last.saturating_duration_since(self.origin);
        let rss = self.rss.0.swap(0, std::sync::atomic::Ordering::Relaxed);
        let rss = crate::sys::rss_now().map(|(anon, file)| rss.max(anon + file));
        self.sections.push(Section { name, start, wall: now - self.last, cpu: used, rss });
        self.last = now;
        self.last_cpu = cpu;
    }
}

impl RunStats {
    /// Wall time of the whole run: load, discovery, schedule, names and statics, functions, the
    /// structure merge, finish.
    pub fn total(&self) -> Duration {
        self.load
            + self.discover
            + self.schedule
            + self.names
            + self.statics
            + self.classes_time.max(self.strings_time)
            + self.wall
            + self.unify_time
            + self.finish
    }

    pub fn add_function(&mut self, stats: &FuncStats, state: State, code_bytes: u64) {
        self.functions += 1;
        self.states[state as usize] += 1;
        self.code_bytes += code_bytes;
        self.blocks += u64::from(stats.blocks);
        self.machine_insts += u64::from(stats.lift.machine_insts);
        self.insts_exact += u64::from(stats.lift.exact);
        self.insts_intrinsic += u64::from(stats.lift.intrinsic);
        self.insts_unknown += u64::from(stats.lift.unknown);
        self.lifted_insts += u64::from(stats.lift.ir_insts);
        self.ssa_insts += u64::from(stats.ssa_insts);
        self.opt_insts += u64::from(stats.opt_insts);
        self.analyzed_insts += u64::from(stats.analyzed_insts);
        self.unresolved_jumps += u64::from(stats.unresolved_jumps);
        self.unknown_ends += u64::from(stats.unknown_ends);
        self.unproven_tables += u64::from(stats.unproven_tables);
        self.structure.add(&stats.structure);
        self.unthread_functions += u64::from(stats.unthread.changed());
        self.unthread_merged += u64::from(stats.unthread.merged);
        self.unthread_redirected += u64::from(stats.unthread.redirected);
        self.unthread_copies += u64::from(stats.unthread.split);
        self.unthread_dropped += u64::from(stats.unthread.dropped);
        self.unthread_refused += u64::from(stats.unthread.refused);
        self.unthread_dropped_functions += u64::from(stats.unthread.dropped + stats.unthread.refused > 0);
        self.summaries_seen += u64::from(stats.summaries_seen);
        self.summaries_missing += u64::from(stats.summaries_missing);
        self.recursive_callees += u64::from(stats.recursive_callees);
        self.interface.add(&stats.interface);
        self.exits.add(&stats.exits);
        self.types.add(&stats.types);
        self.loads_folded += u64::from(stats.loads_folded);
        self.calls_made_direct += u64::from(stats.calls_made_direct);
        for (total, &n) in self.vcalls_printed.iter_mut().zip(&stats.vcalls_printed) {
            *total += u64::from(n);
        }
        for (total, &n) in self.pointer_sums.iter_mut().zip(&stats.pointer_sums) {
            *total += u64::from(n);
        }
        for (total, &n) in self.duplicated.iter_mut().zip(&stats.duplicated) {
            *total += u64::from(n);
        }
        for (total, &nanos) in self.stage_nanos.iter_mut().zip(&stats.nanos) {
            *total += nanos;
        }
    }

    /// Merges per-worker unlifted counts (`(mnemonic_name, count)` lists, any order).
    pub fn set_unlifted_named(&mut self, counts: &[(String, u32)]) {
        let mut sorted: Vec<(String, u32)> = counts.to_vec();
        sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut merged: Vec<(String, u64)> = Vec::new();
        for (mnemonic, count) in sorted {
            match merged.last_mut() {
                Some((last, total)) if *last == mnemonic => *total += u64::from(count),
                _ => merged.push((mnemonic, u64::from(count))),
            }
        }
        merged.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        self.unlifted = merged;
    }

    /// Merges per-worker x86 unlifted counts (`(mnemonic, count)` lists, any order).
    pub fn set_unlifted(&mut self, counts: &[(Mnemonic, u32)]) {
        let named: Vec<(String, u32)> =
            counts.iter().map(|&(m, n)| (format!("{m:?}").to_lowercase(), n)).collect();
        self.set_unlifted_named(&named);
    }

    pub fn internal_errors(&self) -> u64 {
        self.states[State::InternalError as usize]
    }

    pub fn verify_failures(&self) -> u64 {
        self.states[State::VerifyFailed as usize]
    }

    fn stage_seconds(&self) -> f64 {
        self.stage_nanos.iter().sum::<u64>() as f64 / 1e9
    }

    /// Functions per second of wall time of the parallel phase.
    pub fn functions_per_second(&self) -> f64 {
        self.functions as f64 / self.wall.as_secs_f64().max(1e-9)
    }

    /// Machine instructions per second of wall time of the parallel phase.
    pub fn insts_per_second(&self) -> f64 {
        self.machine_insts as f64 / self.wall.as_secs_f64().max(1e-9)
    }

    /// The human-readable report.
    pub fn table(&self) -> String {
        let mut s = String::new();
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let _ = writeln!(
            s,
            "functions {}  (ok {}, size-cutoff {}, verify-failed {}, internal-error {}, likely-withdrawn {})",
            self.functions, self.states[0], self.states[1], self.states[2], self.states[3], self.states[4]
        );
        let _ = writeln!(
            s,
            "code {} bytes, {} blocks, {} machine instructions ({} exact, {} intrinsic, {} unknown)",
            self.code_bytes,
            self.blocks,
            self.machine_insts,
            self.insts_exact,
            self.insts_intrinsic,
            self.insts_unknown
        );
        let per = |n: u64| n as f64 / self.machine_insts.max(1) as f64;
        let _ = writeln!(
            s,
            "IR instructions: {} lifted ({:.2}/insn), {} SSA ({:.2}), {} optimized ({:.2}), {} analyzed ({:.2})",
            self.lifted_insts,
            per(self.lifted_insts),
            self.ssa_insts,
            per(self.ssa_insts),
            self.opt_insts,
            per(self.opt_insts),
            self.analyzed_insts,
            per(self.analyzed_insts)
        );
        let i = &self.interface;
        let share = |n: u64, of: u64| 100.0 * n as f64 / of.max(1) as f64;
        let _ = writeln!(
            s,
            "after analysis: calldef {:.1}%, param {:.1}% of the IR; {:.2} snapshot registers per call, {:.2} per return",
            share(i.calldefs, self.analyzed_insts),
            share(i.params, self.analyzed_insts),
            i.call_operands as f64 / i.calls.max(1) as f64,
            i.return_operands as f64 / i.returns.max(1) as f64
        );
        let _ = writeln!(
            s,
            "calls: {} ({:.1}% summary, {:.1}% prototype, {:.1}% unknown), {} argument lists proven; functions: parameters {} proven / {} likely, result {} void / {} proven / {} likely / {} undecided, {} variadic, frame fully proven {}; {} texts redone for return demand",
            i.calls,
            share(i.calls_summary, i.calls),
            share(i.calls_proto, i.calls),
            share(i.calls_unknown, i.calls),
            i.calls_proven_args,
            i.params_proven,
            i.params_likely,
            i.result_void,
            i.result_value_proven,
            i.result_value_likely,
            i.result_unknown,
            i.variadic,
            i.frame_proven,
            self.demand_reruns
        );
        let t = &self.types;
        let u = &self.unify;
        let _ = writeln!(
            s,
            "types: {} pointer, {} float, {} signed values, {} conflicts; {} structure views ({} adopted from callees, {} library records), {} fields; merged: {} structures from {} tags, {} fields ({:.1} ms)",
            t.pointer_values,
            t.float_values,
            t.signed_values,
            t.conflicts,
            t.views,
            t.adopted,
            t.library_views,
            t.fields,
            u.structs,
            u.tags,
            u.fields,
            ms(self.unify_time)
        );
        let (l, v, p) = (&self.class_layouts, &self.vcalls, &self.vcalls_printed);
        let _ = writeln!(
            s,
            "classes in the text: {} functions with a typed this, {} class views; layouts: {} classes with fields, {} fields ({} moved to a base, {} copied into a base subobject, {} beyond a known size, {} pointers to a class); types.h {} bytes",
            t.this_typed,
            t.class_views,
            l.classes,
            l.fields,
            l.moved,
            l.copied,
            l.beyond_size,
            l.pointer_fields,
            self.types_bytes
        );
        let _ = writeln!(
            s,
            "virtual calls: {} ({} with the receiver's class, {} proven receivers); printed {} through the class, {} generic, {} resolved; sites {} in {} functions ({} with a class, {} resolved); arguments vs the implementations: {} agree, {} differ ({} functions, {:.1} ms of thread time)",
            t.vcalls,
            t.vcalls_class,
            t.vcalls_exact,
            p[0],
            p[1],
            p[2],
            v.sites,
            v.functions,
            v.with_class,
            v.resolved,
            v.args_agree,
            v.args_differ,
            v.rerun_functions,
            v.rerun_nanos as f64 / 1e6
        );
        let _ = writeln!(
            s,
            "byte arithmetic on pointers: {} sums printed without a cast, {} of them on a pointer not declared as a pointer to bytes",
            self.pointer_sums[0], self.pointer_sums[1]
        );
        let f = &self.classflow;
        let _ = writeln!(
            s,
            "class flow: {} records ({} locals, {} facts, {:.1} MB), {} evaluations ({} capped), {:.1} ms; classes of {} parameters ({} conflicting), {} results ({} conflicting), {} fields ({} conflicting), {} globals, {} parameter pointees; {} values typed, {} refined, {} narrowed, {} downcasts left untyped, {} loads beyond a size; {} virtual calls through them; {} functions processed again ({} for a receiver, {} for nothing else); {} class views",
            f.records,
            f.locals,
            f.facts,
            f.bytes as f64 / 1e6,
            f.evaluations,
            f.capped,
            f.seconds * 1e3,
            f.params,
            f.params_conflict,
            f.results,
            f.results_conflict,
            f.fields,
            f.fields_conflict,
            f.globals,
            f.derefs,
            f.typed,
            f.refined,
            f.narrowed,
            f.downcasts,
            f.beyond,
            f.receivers,
            f.functions,
            f.functions_receivers,
            f.functions_only,
            t.flow_views
        );
        let _ = write!(s, "class flow: virtual calls through values without a class, by why:");
        for (u, &n) in crate::classflow::Untyped::ALL.iter().zip(&f.untyped) {
            if n != 0 {
                let _ = write!(s, " {} {n};", u.name());
            }
        }
        s.push('\n');
        let _ = write!(s, "virtual calls without the receiver's class, by its origin:");
        for (o, &n) in fd_analysis::types::Origin::ALL.iter().zip(&t.untyped_receivers) {
            let _ = write!(s, " {} {n};", o.name());
        }
        s.push('\n');
        let _ = write!(
            s,
            "data: {} loads from read-only memory folded, {} calls made direct",
            self.loads_folded, self.calls_made_direct
        );
        if let Some(d) = &self.data {
            let _ = write!(
                s,
                "; {} strings referenced, {} found by scanning; {} globals; {} vtables ({} with RTTI, {} installed) with {} entries; {} xrefs; index {:.1} ms",
                d.strings_referenced,
                d.strings_scanned,
                d.globals,
                d.vtables,
                d.vtables_rtti,
                d.vtables_stored,
                d.vtable_entries,
                d.xrefs,
                ms(self.data_time)
            );
        }
        s.push('\n');
        if let Some(c) = &self.classes {
            let m = &c.methods;
            let _ = writeln!(
                s,
                "classes: {} ({} with RTTI, {} only as bases) with {} vtables; base edges {} rtti, {} likely; slots: {} introduced, {} override, {} inherited, {} pure, {} destructor, {} deleting, {} thunk, {} unknown ({} folded); {} constructor and {} destructor candidates; {} sizes; {} functions named; {:.1} ms",
                c.classes,
                c.with_rtti,
                c.rtti_only,
                c.tables,
                c.edges_rtti,
                c.edges_likely,
                m[0],
                m[1],
                m[2],
                m[3],
                m[4],
                m[5],
                m[6],
                m[7],
                c.folded,
                c.constructors,
                c.destructors,
                c.sizes,
                c.derived_names,
                ms(self.classes_time)
            );
        }
        if let Some(c) = &self.strings {
            let _ = writeln!(
                s,
                "strings: {} reporters, {} reporter calls; {} functions with a source file, {} named ({} had no name, {} the class model's), {} with candidates only; {} registration tables with {} entries named {}; {} without a name; {:.1} ms",
                c.reporters,
                c.reporter_calls,
                c.functions_with_file,
                c.named,
                c.named_from_sub,
                c.named_from_vtable,
                c.candidates_only,
                c.tables,
                c.registrations,
                c.named_from_tables,
                c.unnamed,
                ms(self.strings_time)
            );
        }
        if self.project_reruns > 0 {
            let _ = writeln!(
                s,
                "project: {} functions printed again with the project's structures ({} bytes of code), {:.1} ms",
                self.project_reruns,
                self.project_rerun_bytes,
                ms(self.project_time)
            );
        }
        let _ = writeln!(s, "\nphase                 wall ms");
        let _ = writeln!(s, "load               {:>10.1}", ms(self.load));
        let _ = writeln!(s, "discover           {:>10.1}", ms(self.discover));
        let _ = writeln!(s, "schedule           {:>10.1}", ms(self.schedule));
        let _ = writeln!(s, "names              {:>10.1}", ms(self.names));
        let _ = writeln!(s, "statics            {:>10.1}", ms(self.statics));
        let _ = writeln!(s, "classes            {:>10.1}", ms(self.classes_time));
        let _ = writeln!(s, "strings            {:>10.1}   (beside classes)", ms(self.strings_time));
        let _ = writeln!(s, "functions          {:>10.1}   ({} threads)", ms(self.wall), self.threads);
        let _ = writeln!(s, "  of which demand  {:>10.1}", ms(self.demand));
        let _ = writeln!(s, "merge types        {:>10.1}", ms(self.unify_time));
        let _ = writeln!(s, "finish             {:>10.1}", ms(self.finish));
        let _ = writeln!(s, "total              {:>10.1}", ms(self.total()));
        let total = self.stage_seconds() + self.driver_nanos as f64 / 1e9;
        let _ = writeln!(s, "\nstage          thread ms   share");
        for stage in Stage::ALL {
            let nanos = self.stage_nanos[stage as usize];
            let _ = writeln!(
                s,
                "{:<12} {:>11.1} {:>6.1}%",
                stage.name(),
                nanos as f64 / 1e6,
                100.0 * nanos as f64 / 1e9 / total.max(1e-9)
            );
        }
        let _ = writeln!(
            s,
            "{:<12} {:>11.1} {:>6.1}%",
            "driver",
            self.driver_nanos as f64 / 1e6,
            100.0 * self.driver_nanos as f64 / 1e9 / total.max(1e-9)
        );
        let _ = writeln!(
            s,
            "critical path {:.1} ms (longest call chain, each function with all its stages)",
            self.critical_path as f64 / 1e6
        );
        if let Some(cpu) = self.cpu {
            let _ = writeln!(s, "process CPU time during the function phase: {:.1} ms", ms(cpu));
        }
        let _ = writeln!(
            s,
            "\n{:.0} functions/s, {:.2} M machine instructions/s",
            self.functions_per_second(),
            self.insts_per_second() / 1e6
        );
        match self.peak_rss {
            Some(rss) => {
                let _ = writeln!(s, "peak RSS {:.1} MB", rss as f64 / 1e6);
            }
            None => s.push_str("peak RSS unknown\n"),
        }
        if self.output_bytes > 0 {
            let _ = writeln!(s, "output {} bytes", self.output_bytes);
        }
        let m = &self.structure;
        let _ = writeln!(
            s,
            "\nnot understood: {} unlifted instructions, {} unresolved indirect jumps, {} unknown block ends, \
             {} unproven jump tables, {} gotos ({} C gotos), {} labels, {} internal errors, {} verify failures",
            self.insts_unknown,
            self.unresolved_jumps,
            self.unknown_ends,
            self.unproven_tables,
            m.gotos,
            m.c_gotos(),
            m.labels,
            self.internal_errors(),
            self.verify_failures()
        );
        if !self.unlifted.is_empty() {
            let top: Vec<String> = self.unlifted.iter().take(20).map(|(m, n)| format!("{m} {n}")).collect();
            let _ = writeln!(s, "unlifted by mnemonic: {}", top.join(", "));
        }
        let _ = writeln!(
            s,
            "structure: {} ifs, {} switches, {} loops ({} while, {} do-while), {} short-circuit conditions",
            m.ifs,
            m.switches,
            m.loops_endless + m.loops_while + m.loops_do_while,
            m.loops_while,
            m.loops_do_while,
            m.short_circuit_conditions
        );
        let _ = writeln!(
            s,
            "unthread: {} functions changed: {} blocks merged into a common test, {} edges sent back to a test, {} copies of joins; {} redirects dropped (their test's edge redirected too) and {} not proven among the others, in {} functions",
            self.unthread_functions,
            self.unthread_merged,
            self.unthread_redirected,
            self.unthread_copies,
            self.unthread_dropped,
            self.unthread_refused,
            self.unthread_dropped_functions
        );
        let d = &self.duplicated;
        let _ = writeln!(
            s,
            "duplicated: {} statements ({} calls) in copies of exit tails; {} instructions ({} calls) in copies of joins",
            d[0], d[1], d[2], d[3]
        );
        let _ = writeln!(
            s,
            "callee summaries: {} seen, {} missing, {} recursive",
            self.summaries_seen, self.summaries_missing, self.recursive_callees
        );
        let e = &self.exits;
        let _ = writeln!(
            s,
            "cycles: {} functions in call-graph cycles ({} instructions), {} in tail cycles ({} instructions); calls {} in the component, {} unknown; tail calls {} in the component, {} in the tail cycle, {} unknown; {} unresolved jumps",
            e.cycle_functions,
            e.cycle_insts,
            e.tail_cycle_functions,
            e.tail_cycle_insts,
            e.component_calls,
            e.unknown_calls,
            e.component_tails,
            e.cycle_tails,
            e.unknown_tails,
            e.ijumps
        );
        let f = &self.fixpoint;
        let _ = writeln!(
            s,
            "tail-cycle fixpoints: {} cycles of {} functions, {} rounds (at most {}), {} functions processed in rounds, {} without a fixpoint; calls inside cycles (premise P1): {}, of callees reading a volatile register beyond the arguments {}, a callee-saved register {}, not proven to preserve one {}",
            f.cycles,
            f.members,
            f.rounds,
            f.max_rounds,
            f.passes,
            f.unconverged,
            self.recursion.calls,
            self.recursion.reads_volatile,
            self.recursion.reads_saved,
            self.recursion.saved_unproven
        );
        s
    }

    /// The same as JSON (one object).
    pub fn json(&self, file: &str) -> String {
        let mut j = JsonWriter::new();
        let secs = |d: Duration| d.as_secs_f64();
        j.begin_object();
        j.str_field("file", file);
        j.u64_field("functions", self.functions);
        j.object_field("states");
        for state in State::ALL {
            j.u64_field(state.name(), self.states[state as usize]);
        }
        j.end_object();
        j.u64_field("code_bytes", self.code_bytes);
        j.u64_field("blocks", self.blocks);
        j.u64_field("machine_insts", self.machine_insts);
        j.u64_field("insts_exact", self.insts_exact);
        j.u64_field("insts_intrinsic", self.insts_intrinsic);
        j.u64_field("insts_unknown", self.insts_unknown);
        j.u64_field("lifted_insts", self.lifted_insts);
        j.u64_field("ssa_insts", self.ssa_insts);
        j.u64_field("opt_insts", self.opt_insts);
        j.u64_field("analyzed_insts", self.analyzed_insts);
        j.u64_field("threads", self.threads as u64);
        j.object_field("wall_seconds");
        j.f64_field("load", secs(self.load), 6);
        j.f64_field("discover", secs(self.discover), 6);
        j.f64_field("schedule", secs(self.schedule), 6);
        j.f64_field("names", secs(self.names), 6);
        j.f64_field("statics", secs(self.statics), 6);
        j.f64_field("classes", secs(self.classes_time), 6);
        j.f64_field("functions", secs(self.wall), 6);
        j.f64_field("demand", secs(self.demand), 6);
        j.f64_field("unify", secs(self.unify_time), 6);
        j.f64_field("finish", secs(self.finish), 6);
        j.f64_field("total", secs(self.total()), 6);
        j.end_object();
        j.object_field("thread_seconds");
        for stage in Stage::ALL {
            j.f64_field(stage.name(), self.stage_nanos[stage as usize] as f64 / 1e9, 6);
        }
        j.f64_field("driver", self.driver_nanos as f64 / 1e9, 6);
        j.f64_field("critical_path", self.critical_path as f64 / 1e9, 6);
        j.end_object();
        match self.cpu {
            Some(cpu) => j.f64_field("cpu_seconds", secs(cpu), 6),
            None => j.null_field("cpu_seconds"),
        }
        j.f64_field("functions_per_second", self.functions_per_second(), 1);
        j.f64_field("insts_per_second", self.insts_per_second(), 1);
        match self.peak_rss {
            Some(rss) => j.u64_field("peak_rss_bytes", rss),
            None => j.null_field("peak_rss_bytes"),
        }
        j.u64_field("output_bytes", self.output_bytes);
        let m = &self.structure;
        j.object_field("not_understood");
        j.u64_field("unlifted_insts", self.insts_unknown);
        j.u64_field("unresolved_jumps", self.unresolved_jumps);
        j.u64_field("unknown_block_ends", self.unknown_ends);
        j.u64_field("unproven_tables", self.unproven_tables);
        j.u64_field("gotos", u64::from(m.gotos));
        j.u64_field("c_gotos", u64::from(m.c_gotos()));
        j.u64_field("labels", u64::from(m.labels));
        j.u64_field("internal_errors", self.internal_errors());
        j.u64_field("verify_failures", self.verify_failures());
        j.object_field("unlifted_by_mnemonic");
        for (mnemonic, count) in &self.unlifted {
            j.u64_field(mnemonic, *count);
        }
        j.end_object();
        j.end_object();
        j.object_field("structure");
        j.u64_field("ifs", u64::from(m.ifs));
        j.u64_field("switches", u64::from(m.switches));
        j.u64_field("loops", u64::from(m.loops_endless + m.loops_while + m.loops_do_while));
        j.u64_field("short_circuit_conditions", u64::from(m.short_circuit_conditions));
        j.u64_field("unthread_functions", self.unthread_functions);
        j.u64_field("unthread_merged", self.unthread_merged);
        j.u64_field("unthread_redirected", self.unthread_redirected);
        j.u64_field("unthread_copies", self.unthread_copies);
        j.u64_field("unthread_dropped", self.unthread_dropped);
        j.u64_field("unthread_refused", self.unthread_refused);
        j.u64_field("unthread_dropped_functions", self.unthread_dropped_functions);
        j.u64_field("copied_statements", self.duplicated[0]);
        j.u64_field("copied_calls", self.duplicated[1]);
        j.u64_field("split_insts", self.duplicated[2]);
        j.u64_field("split_calls", self.duplicated[3]);
        j.end_object();
        j.object_field("interface");
        for (name, value) in self.interface.fields() {
            j.u64_field(name, value);
        }
        j.u64_field("demand_reruns", self.demand_reruns);
        j.end_object();
        let t = &self.types;
        j.object_field("types");
        j.u64_field("pointer_values", t.pointer_values);
        j.u64_field("float_values", t.float_values);
        j.u64_field("signed_values", t.signed_values);
        j.u64_field("conflicts", t.conflicts);
        j.u64_field("views", t.views);
        j.u64_field("adopted", t.adopted);
        j.u64_field("library_views", t.library_views);
        j.u64_field("fields", t.fields);
        j.u64_field("tags", u64::from(self.unify.tags));
        j.u64_field("structs", u64::from(self.unify.structs));
        j.u64_field("merged_fields", u64::from(self.unify.fields));
        j.u64_field("merges_refused", u64::from(self.unify.refused));
        j.u64_field("merges_refused_classes", u64::from(self.unify.refused_classes));
        j.u64_field("object_pairs", u64::from(self.unify.object_pairs));
        j.u64_field("struct_groups", u64::from(self.struct_groups[0]));
        j.u64_field("struct_group_functions", u64::from(self.struct_groups[1]));
        j.u64_field("struct_group_by_callers", u64::from(self.struct_groups[2]));
        j.u64_field("struct_group_constructor_like", u64::from(self.struct_groups[3]));
        j.f64_field("merge_seconds", secs(self.unify_time), 6);
        j.u64_field("types_h_bytes", self.types_bytes);
        j.end_object();
        let (l, v, p) = (&self.class_layouts, &self.vcalls, &self.vcalls_printed);
        j.object_field("class_types");
        j.u64_field("this_typed", t.this_typed);
        j.u64_field("class_views", t.class_views);
        j.u64_field("layouts", l.classes);
        j.u64_field("layout_fields", l.fields);
        j.u64_field("moved_to_base", l.moved);
        j.u64_field("copied_to_subobject", l.copied);
        j.u64_field("beyond_size", l.beyond_size);
        j.u64_field("pointer_fields", l.pointer_fields);
        j.u64_field("vcalls", t.vcalls);
        j.u64_field("vcalls_class", t.vcalls_class);
        j.u64_field("vcalls_exact", t.vcalls_exact);
        j.u64_field("printed_class", p[0]);
        j.u64_field("printed_generic", p[1]);
        j.u64_field("printed_resolved", p[2]);
        j.u64_field("sites", v.sites);
        j.u64_field("site_functions", v.functions);
        j.u64_field("sites_with_class", v.with_class);
        j.u64_field("sites_resolved", v.resolved);
        j.u64_field("args_agree", v.args_agree);
        j.u64_field("args_differ", v.args_differ);
        j.u64_field("rerun_functions", v.rerun_functions);
        j.f64_field("rerun_seconds", v.rerun_nanos as f64 / 1e9, 6);
        j.end_object();
        let f = &self.classflow;
        j.object_field("class_flow");
        j.u64_field("records", f.records);
        j.u64_field("locals", f.locals);
        j.u64_field("facts", f.facts);
        j.u64_field("bytes", f.bytes);
        j.u64_field("evaluations", f.evaluations);
        j.u64_field("capped", f.capped);
        j.f64_field("seconds", f.seconds, 6);
        j.u64_field("params", f.params);
        j.u64_field("params_conflict", f.params_conflict);
        j.u64_field("results", f.results);
        j.u64_field("results_conflict", f.results_conflict);
        j.u64_field("fields", f.fields);
        j.u64_field("fields_conflict", f.fields_conflict);
        j.u64_field("globals", f.globals);
        j.u64_field("derefs", f.derefs);
        j.u64_field("typed", f.typed);
        j.u64_field("refined", f.refined);
        j.u64_field("results_typed", f.results_typed);
        j.u64_field("narrowed", f.narrowed);
        j.u64_field("methods", f.methods);
        j.u64_field("methods_or_base", f.methods_or_base);
        j.u64_field("downcasts", f.downcasts);
        j.u64_field("beyond", f.beyond);
        j.u64_field("receivers", f.receivers);
        j.u64_field("functions", f.functions);
        j.u64_field("functions_receivers", f.functions_receivers);
        j.u64_field("functions_only", f.functions_only);
        j.u64_field("rounds_total", f.rounds_total);
        j.u64_field("rounds_phase1", f.rounds_phase1);
        j.array_field("receivers_by_round");
        for &n in &f.rounds {
            j.u64_element(n);
        }
        j.end_array();
        j.object_field("untyped_by_cause");
        for (u, &n) in crate::classflow::Untyped::ALL.iter().zip(&f.untyped) {
            j.u64_field(u.name(), n);
        }
        j.end_object();
        j.u64_field("flow_views", t.flow_views);
        j.object_field("untyped_receivers");
        for (o, &n) in fd_analysis::types::Origin::ALL.iter().zip(&t.untyped_receivers) {
            j.u64_field(o.name(), n);
        }
        j.end_object();
        j.end_object();
        j.object_field("data");
        j.u64_field("loads_folded", self.loads_folded);
        j.u64_field("calls_made_direct", self.calls_made_direct);
        if let Some(d) = &self.data {
            j.u64_field("strings_referenced", d.strings_referenced);
            j.u64_field("strings_scanned", d.strings_scanned);
            j.u64_field("globals", d.globals);
            j.u64_field("vtables", d.vtables);
            j.u64_field("vtables_rtti", d.vtables_rtti);
            j.u64_field("vtables_stored", d.vtables_stored);
            j.u64_field("vtable_entries", d.vtable_entries);
            j.u64_field("xrefs", d.xrefs);
            j.f64_field("index_seconds", secs(self.data_time), 6);
        }
        j.end_object();
        j.object_field("classes");
        if let Some(c) = &self.classes {
            j.u64_field("classes", c.classes);
            j.u64_field("with_rtti", c.with_rtti);
            j.u64_field("rtti_only", c.rtti_only);
            j.u64_field("tables", c.tables);
            j.u64_field("edges_rtti", c.edges_rtti);
            j.u64_field("edges_likely", c.edges_likely);
            for (name, n) in [
                "introduced",
                "override",
                "inherited",
                "pure",
                "destructor",
                "deleting_destructor",
                "thunk",
                "unknown",
            ]
            .iter()
            .zip(c.methods)
            {
                j.u64_field(name, n);
            }
            j.u64_field("folded", c.folded);
            j.u64_field("constructors", c.constructors);
            j.u64_field("destructors", c.destructors);
            j.u64_field("sizes", c.sizes);
            j.u64_field("derived_names", c.derived_names);
            j.f64_field("seconds", secs(self.classes_time), 6);
        }
        j.end_object();
        j.object_field("strings");
        if let Some(c) = &self.strings {
            j.u64_field("reporters", c.reporters);
            j.u64_field("reporter_calls", c.reporter_calls);
            j.u64_field("functions_with_file", c.functions_with_file);
            j.u64_field("named", c.named);
            j.u64_field("named_from_sub", c.named_from_sub);
            j.u64_field("named_from_vtable", c.named_from_vtable);
            j.u64_field("candidates_only", c.candidates_only);
            j.u64_field("tables", c.tables);
            j.u64_field("registrations", c.registrations);
            j.u64_field("named_from_tables", c.named_from_tables);
            j.u64_field("unnamed", c.unnamed);
            j.f64_field("seconds", secs(self.strings_time), 6);
        }
        j.end_object();
        j.object_field("summaries");
        j.u64_field("seen", self.summaries_seen);
        j.u64_field("missing", self.summaries_missing);
        j.u64_field("recursive", self.recursive_callees);
        for (name, value) in self.exits.fields() {
            j.u64_field(name, value);
        }
        let f = &self.fixpoint;
        j.u64_field("fixpoint_cycles", f.cycles);
        j.u64_field("fixpoint_members", f.members);
        j.u64_field("fixpoint_rounds", f.rounds);
        j.u64_field("fixpoint_max_rounds", f.max_rounds);
        j.u64_field("fixpoint_passes", f.passes);
        j.u64_field("fixpoint_unconverged", f.unconverged);
        j.u64_field("recursive_calls", self.recursion.calls);
        j.u64_field("recursive_reads_volatile", self.recursion.reads_volatile);
        j.u64_field("recursive_reads_saved", self.recursion.reads_saved);
        j.u64_field("recursive_saved_unproven", self.recursion.saved_unproven);
        j.end_object();
        j.end_object();
        j.finish()
    }
}
