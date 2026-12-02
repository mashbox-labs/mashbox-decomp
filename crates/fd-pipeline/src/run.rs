//! The whole-program run: every (selected) function through the pipeline, bottom-up and in
//! parallel, text to a sink, statistics out.

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use fd_core::Diagnostic;
use fd_discover::FuncId;

use fd_analysis::interface::ResultDemand;
use fd_analysis::types::unify::{TypeRecord, unify_classes};

use crate::classflow::{self, FlowRecord};
use crate::data::DataCtx;
use crate::demand::{self, DemandRecord};
use crate::fixpoint::Rounds;
use crate::schedule::{Pass, Schedule};
use crate::session::{FuncOptions, Session};
use crate::sink::{Entry, Sink};
use crate::stats::{FuncStats, RunStats, State, Timeline};
use crate::sys;
use crate::worker::{Callees, Demand, Summary, Work, Worker};
use fd_data::DataIndex;

/// What a run processes and how.
#[derive(Clone, Debug, Default)]
pub struct RunOptions {
    pub func: FuncOptions,
    /// The functions whose text is wanted; `None` for all. Their callees are processed too, as
    /// far as their summaries need.
    pub select: Option<Vec<FuncId>>,
    /// Skip return demand (INTERFACE.md section 5): no second pass over the functions whose
    /// result the callers' use decides. Return demand needs every caller, so it runs only when
    /// every function is processed (`select` is `None`).
    pub no_demand: bool,
    /// Only build the data index: every function is analysed (summary-only), no text is
    /// written. `select` is ignored.
    pub index_only: bool,
}

/// What the run keeps of a function's last text in the second pass.
struct SecondRun {
    state: State,
    stats: FuncStats,
    types: Option<TypeRecord>,
    /// The class flow gave the run values.
    flowed: bool,
    /// The run's diagnostics: they replace the first text's (the diagnostics of a function are
    /// those of the run that printed its text).
    diagnostics: Box<[Diagnostic]>,
}

use crate::project::UserOut;
use fd_analysis::types::Tag;
use fd_project::ctype::RecordId;

/// The second pass's demand and class-flow values of one function.
pub(crate) type SecondInputs = (Demand, Box<[(fd_ir::Inst, u32)]>);

/// What a resident session keeps of a run over every function (`docs/reference/SERVE.md`): every input
/// of each function's last text beyond the function itself, so that processing the function
/// again gives that text.
pub(crate) struct Kept {
    pub schedule: Schedule,
    pub summaries: Vec<OnceLock<Summary>>,
    /// `Callees::overrides` of the second pass.
    pub overrides: Vec<(FuncId, Summary)>,
    /// `Callees::presented` of the run (return demand on: every text presents the calls inside
    /// its component).
    pub presented: bool,
    pub rounds: Rounds,
    /// The second pass's demand and class-flow values of the functions it processed.
    pub second: Vec<Option<SecondInputs>>,
    /// Per function, (site, argument slots) of its virtual calls (empty without demand).
    pub virtual_args: Vec<Vec<(fd_core::Va, u16)>>,
    /// The anchor record of each function's first run (the run that publishes its anchors).
    pub anchor_records: Vec<OnceLock<crate::project::AnchorRecord>>,
    /// The anchor record of each function's last run before the project's pass, when it is
    /// not the first run's (`same_record`: it is).
    pub text_records: Vec<Option<crate::project::AnchorRecord>>,
    pub same_record: Vec<bool>,
    /// Tag → component of the structure merge.
    pub components: rustc_hash::FxHashMap<Tag, u32>,
    /// What the project's pass printed again, with which tags.
    pub user_tags: Vec<(FuncId, Vec<(Tag, RecordId)>)>,
    /// The groups of functions by the structure of their first parameter.
    pub groups: crate::structgroups::StructGroups,
}

/// Tag → component of the structure merge (aliases included).
pub(crate) fn components_of(table: &fd_analysis::types::unify::TypeTable) -> rustc_hash::FxHashMap<Tag, u32> {
    let mut component = rustc_hash::FxHashMap::default();
    for (c, st) in table.structs.iter().enumerate() {
        component.insert(st.tag, c as u32);
        for &alias in table.struct_aliases(st) {
            component.insert(alias, c as u32);
        }
    }
    component
}

/// A text the project's pass printed again: its state, diagnostics.
type Rerun = (FuncId, State, Vec<Diagnostic>);

/// What the project's pass needs of the run.
struct ProjectPassInputs<'a> {
    work: Work,
    callees: Callees<'a>,
    data: DataCtx<'a>,
    /// The second pass's demand and class-flow values of the functions it processed.
    second: &'a [Mutex<Option<SecondInputs>>],
    virtual_args: &'a [Vec<(fd_core::Va, u16)>],
    text_lens: &'a [AtomicU64],
    user_out: &'a [Mutex<UserOut>],
}

/// The functions to print again for the project (`docs/reference/PROJECT.md`, "Anchors"), with the tags
/// to print as which structure: a component of the structure merge whose tags some text printed
/// as one project structure (and none as another) is that structure; a function with a view of
/// such a component that its text did not print as it is printed again.
fn project_reruns(
    table: &fd_analysis::types::unify::TypeTable,
    first: &[OnceLock<TypeRecord>],
    second: &[OnceLock<TypeRecord>],
    second_ids: &[FuncId],
    user_out: &[Mutex<UserOut>],
) -> Vec<(FuncId, Vec<(Tag, RecordId)>)> {
    let component = components_of(table);
    // Each function's last type record.
    let mut last: Vec<Option<&TypeRecord>> = first.iter().map(OnceLock::get).collect();
    for (k, &id) in second_ids.iter().enumerate() {
        if let Some(slot) = last.get_mut(id.index()) {
            *slot = second.get(k).and_then(OnceLock::get);
        }
    }
    let views = |f: usize, each: &mut dyn FnMut(Tag)| -> bool {
        let Some(Some(record)) = last.get(f) else { return false };
        record.views.iter().for_each(|v| each(v.0));
        true
    };
    let printed = |f: usize, out: &mut Vec<(Tag, RecordId)>| {
        out.clear();
        if let Some(cell) = user_out.get(f) {
            out.extend_from_slice(&cell.lock().unwrap_or_else(|e| e.into_inner()).tags);
        }
    };
    reruns_of(&component, user_out.len(), &views, &printed)
}

/// Per function, calls its argument with the tags of its last text's views; `false`: no record.
pub(crate) type ViewTags<'a> = dyn Fn(usize, &mut dyn FnMut(Tag)) -> bool + 'a;
/// Per function, the tags its last text printed as a project's structure.
pub(crate) type PrintedTags<'a> = dyn Fn(usize, &mut Vec<(Tag, RecordId)>) + 'a;

/// [`project_reruns`] from its inputs: the merge's components, per function the tags of its last
/// text's views (`false`: no record) and the tags that text printed as a project structure.
pub(crate) fn reruns_of(
    component: &rustc_hash::FxHashMap<Tag, u32>,
    n: usize,
    views: &ViewTags<'_>,
    printed: &PrintedTags<'_>,
) -> Vec<(FuncId, Vec<(Tag, RecordId)>)> {
    use rustc_hash::FxHashMap;
    // Component → the one structure the texts printed it as (`None`: two disagree).
    let mut anchored: FxHashMap<u32, Option<RecordId>> = FxHashMap::default();
    let mut tags_printed = Vec::new();
    for f in 0..n {
        printed(f, &mut tags_printed);
        for &(tag, r) in &tags_printed {
            let Some(&c) = component.get(&tag) else { continue };
            anchored
                .entry(c)
                .and_modify(|e| {
                    if *e != Some(r) {
                        *e = None;
                    }
                })
                .or_insert(Some(r));
        }
    }
    if anchored.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for f in 0..n {
        printed(f, &mut tags_printed);
        let mut tags: Vec<(Tag, RecordId)> = Vec::new();
        let has = views(f, &mut |tag| {
            if tag.class_id().is_some() {
                return;
            }
            let Some(Some(r)) = component.get(&tag).and_then(|c| anchored.get(c)) else { return };
            if !tags_printed.iter().any(|&(t, p)| t == tag && p == *r) && !tags.iter().any(|e| e.0 == tag) {
                tags.push((tag, *r));
            }
        });
        if has && !tags.is_empty() {
            tags.sort_unstable();
            out.push((FuncId::from_u32(f as u32), tags));
        }
    }
    out
}

/// One worker thread's state during a run.
struct Slot {
    worker: Worker,
    /// The diagnostics of the first pass's texts.
    diagnostics: Vec<(FuncId, Diagnostic)>,
    /// Thread time of component tasks, stages included.
    busy: Duration,
}

/// Records the resident memory at `point` when the phase timers are on.
fn checkpoint(memory: &mut Vec<(&'static str, u64, u64)>, point: &'static str) {
    if fd_core::prof::enabled()
        && let Some((anon, file)) = sys::rss_now()
    {
        memory.push((point, anon, file));
    }
}

impl Session {
    /// The schedule in which no callee inside a component is done when the first pass prints
    /// its callers (tests force it: `tests.rs`).
    fn late_callees(&self) -> bool {
        #[cfg(test)]
        return self.test.late_callees;
        #[cfg(not(test))]
        false
    }

    /// Prints again the functions of `list` with their anchored tags (the project's pass);
    /// returns how many.
    fn project_pass(
        &self,
        list: &[(FuncId, Vec<(Tag, RecordId)>)],
        inputs: &ProjectPassInputs<'_>,
        sink: &dyn Sink,
    ) -> io::Result<(u64, Vec<Rerun>)> {
        use rayon::prelude::*;
        if list.is_empty() {
            return Ok((0, Vec::new()));
        }
        let changed: Mutex<Vec<Rerun>> = Mutex::new(Vec::new());
        let workers = self.threads();
        let slots: Vec<Mutex<Worker>> = (0..workers).map(|_| Mutex::new(Worker::new())).collect();
        let failure: Mutex<Option<io::Error>> = Mutex::new(None);
        self.pool().install(|| {
            list.par_iter().for_each(|(id, tags)| {
                let index = rayon::current_thread_index().unwrap_or(0).min(workers - 1);
                let mut worker = slots[index].lock().unwrap_or_else(|e| e.into_inner());
                let second = inputs
                    .second
                    .get(id.index())
                    .and_then(|c| c.lock().unwrap_or_else(|e| e.into_inner()).clone());
                let (demand, flow) = second.unwrap_or_default();
                worker.flow_values.clear();
                worker.flow_values.extend_from_slice(&flow);
                worker.virtual_args.clear();
                if let Some(args) = inputs.virtual_args.get(id.index()) {
                    worker.virtual_args.extend_from_slice(args);
                }
                worker.user_tags.clone_from(tags);
                let work = match inputs.work {
                    Work::Full { verify, text, declarations, .. } => {
                        Work::Full { verify, text, demand, declarations }
                    }
                    other => other,
                };
                let output = worker.run(self, *id, work, Some(inputs.callees), inputs.data, &mut |_| {});
                if let Some(cell) = inputs.user_out.get(id.index()) {
                    let mut cell = cell.lock().unwrap_or_else(|e| e.into_inner());
                    cell.tags = output.user_tags.into();
                    cell.gaps = output.user_gaps.into();
                }
                changed.lock().unwrap_or_else(|e| e.into_inner()).push((
                    *id,
                    output.state,
                    output.diagnostics.to_vec(),
                ));
                let function = self.program().function(*id);
                let entry = Entry {
                    id: *id,
                    entry: function.entry(),
                    size: function.code_size(),
                    name: self.names().function(*id),
                    names: self.names().function_name(*id),
                    state: output.state,
                };
                let old = inputs.text_lens[id.index()].swap(output.text.len() as u64, Ordering::Relaxed);
                if let Err(error) = sink.replace(index, &entry, output.text, old) {
                    failure.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(error);
                }
                worker.user_tags.clear();
            });
        });
        match failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(error) => Err(error),
            None => {
                let mut changed = changed.into_inner().unwrap_or_else(|e| e.into_inner());
                changed.sort_by_key(|c| c.0);
                Ok((list.len() as u64, changed))
            }
        }
    }

    /// Processes every selected function and hands the text to `sink`. The text, the order in
    /// which `finish` sees the functions, and every counter of the statistics are the same for
    /// any number of threads.
    pub fn run(&self, options: &RunOptions, sink: &mut dyn Sink) -> io::Result<RunStats> {
        self.run_kept(options, sink, false).map(|(stats, _)| stats)
    }

    /// [`run`](Self::run); with `keep`, a run over every function also returns what a resident
    /// session needs to print any function's text again exactly as this run did (`Kept`).
    pub(crate) fn run_kept(
        &self,
        options: &RunOptions,
        sink: &mut dyn Sink,
        keep: bool,
    ) -> io::Result<(RunStats, Option<Kept>)> {
        let n = self.program().num_functions();
        let mut memory = Vec::new();
        checkpoint(&mut memory, "start of the run (image, program)");
        let mut timeline = Timeline::new(self.discover_start);
        timeline.add("discover", Duration::ZERO, self.discover_time, self.discover_cpu);
        timeline.mark("between discovery and the run");
        let clock = Instant::now();
        let select = if options.index_only { &None } else { &options.select };
        let keep = keep && select.is_none() && !options.index_only;
        let (schedule, wanted) = match select {
            None if options.index_only => (Schedule::all(self.program()), vec![false; n]),
            None => (Schedule::all(self.program()), vec![true; n]),
            Some(ids) => {
                let mut wanted = vec![false; n];
                for id in ids {
                    wanted[id.index()] = true;
                }
                (Schedule::closure(self.program(), ids), wanted)
            }
        };
        let selected: Vec<FuncId> =
            (0..n as u32).map(FuncId::from_u32).filter(|id| wanted[id.index()]).collect();
        let schedule_time = clock.elapsed();
        timeline.mark("schedule");

        let workers = self.threads();
        sink.start(self, &selected, workers)?;
        let shared: &dyn Sink = &*sink;
        let slots: Vec<Mutex<Slot>> = (0..workers)
            .map(|_| {
                Mutex::new(Slot { worker: Worker::new(), diagnostics: Vec::new(), busy: Duration::ZERO })
            })
            .collect();
        let summaries: Vec<OnceLock<Summary>> = (0..n).map(|_| OnceLock::new()).collect();
        let records: Vec<OnceLock<(State, FuncStats)>> = (0..n).map(|_| OnceLock::new()).collect();
        let with_demand = select.is_none() && !options.no_demand && !options.index_only;
        // The data index is built by every run over the whole program.
        let with_data = select.is_none();
        let data_clock = Instant::now();
        let view = self.view();
        // The name table (the headers use it) and what the image says about its data are
        // independent: built side by side before the function phase. The names' time is what
        // they add to the run: the wall time beyond the data statics'.
        let statics_built_here = self.statics_time.get().is_none();
        let classes_built_here = self.classes_time.get().is_none();
        let strings_built_here = self.strnames_time.get().is_none();
        // The class model and the reporter calls' names need the statics, and the name table
        // both (it names the functions only vtables or strings know): the names' demangling
        // runs beside them.
        let (names_built, statics) = self.pool().install(|| {
            rayon::join(
                || self.build_names(),
                || {
                    let statics = self.statics(&view);
                    rayon::join(|| self.class_index(), || self.string_names());
                    statics
                },
            )
        });
        let both = data_clock.elapsed();
        let statics_wall = if statics_built_here {
            self.statics_time.get().copied().unwrap_or_default()
        } else {
            Duration::ZERO
        };
        let classes_wall = if classes_built_here {
            self.classes_time.get().copied().unwrap_or_default()
        } else {
            Duration::ZERO
        };
        let strings_wall = if strings_built_here {
            self.strnames_time.get().copied().unwrap_or_default()
        } else {
            Duration::ZERO
        };
        // (And the debug information's reading, at open.) The class model and the strings run
        // side by side: the longer of the two is theirs.
        let names_time = if names_built {
            both.saturating_sub(statics_wall + classes_wall.max(strings_wall)) + self.debug_time()
        } else {
            Duration::ZERO
        };
        let data = DataCtx { view: &view, statics, names: self.names(), classes: self.classes(&view) };
        timeline.mark("names, data statics, class model, string names");
        // The class model's C types (every function's analysis asks them): built here, not by
        // the first worker while the others wait.
        self.class_types();
        timeline.mark("class types");
        checkpoint(&mut memory, "names and data statics built");
        let mut data_time = data_clock.elapsed() + self.statics_time.get().copied().unwrap_or_default();
        let data_uses: Vec<OnceLock<Box<[fd_data::Use]>>> =
            (0..if with_data { n } else { 0 }).map(|_| OnceLock::new()).collect();
        let vcall_sites: Vec<OnceLock<Box<[fd_data::VcallSite]>>> =
            (0..if with_data { n } else { 0 }).map(|_| OnceLock::new()).collect();
        let demand_records: Vec<OnceLock<DemandRecord>> =
            (0..if with_demand { n } else { 0 }).map(|_| OnceLock::new()).collect();
        // The class flow's records (CLASSES.md part 2): solved with the demands, after the
        // bottom-up pass.
        let flow_records: Vec<OnceLock<FlowRecord>> =
            (0..if with_demand { n } else { 0 }).map(|_| OnceLock::new()).collect();
        let flow_unknown: Vec<std::sync::atomic::AtomicU16> =
            (0..if with_demand { n } else { 0 }).map(|_| Default::default()).collect();
        let text_lens: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
        let failure: Mutex<Option<io::Error>> = Mutex::new(None);
        let rounds = Rounds::new(&schedule, self.program());
        let anchors = self.anchor_cells();
        // A resident session's capture: the anchor record of each function's first run and of
        // its last run before the project's pass.
        let anchor_records: Vec<OnceLock<crate::project::AnchorRecord>> =
            (0..if keep { n } else { 0 }).map(|_| OnceLock::new()).collect();
        let text_records: Vec<Mutex<Option<crate::project::AnchorRecord>>> =
            (0..if keep { n } else { 0 }).map(|_| Mutex::new(None)).collect();
        let keep_record = |id: FuncId, output: &crate::worker::FuncOutput<'_>| {
            if let Some(cell) = text_records.get(id.index()) {
                *cell.lock().unwrap_or_else(|e| e.into_inner()) = output.anchor_record.cloned();
            }
        };
        let callees = Callees {
            schedule: &schedule,
            summaries: &summaries,
            rounds: Some(&rounds),
            pass: Pass::Final,
            anchors: anchors.as_deref(),
            anchor_records: keep.then_some(&anchor_records[..]),
            overrides: &[],
            // With return demand, a second pass prints again every function whose first text
            // could not present such a call (its callee was not done yet): what each text
            // presents is then the same for any order of the threads. Without, no call is.
            presented: with_demand && !self.late_callees(),
        };
        let declarations = sink.inline_declarations();
        let inline_declarations = declarations;
        let type_records: Vec<OnceLock<TypeRecord>> = (0..n).map(|_| OnceLock::new()).collect();
        // The project's structures (`docs/reference/PROJECT.md`, "Anchors"): what each function's last text
        // printed as one, for the project's pass after the structure merge; and the second pass's
        // inputs of each function it processed (the project's pass reproduces them).
        let with_project =
            select.is_none() && !options.index_only && self.project().is_some_and(|b| b.record_count > 0);
        let user_out: Vec<Mutex<UserOut>> =
            (0..if with_project { n } else { 0 }).map(|_| Mutex::new(UserOut::default())).collect();
        let second_inputs: Vec<Mutex<Option<SecondInputs>>> =
            (0..if with_project || keep { n } else { 0 }).map(|_| Mutex::new(None)).collect();
        let keep_user = |id: FuncId, output: &crate::worker::FuncOutput<'_>| {
            if let Some(cell) = user_out.get(id.index()) {
                let mut cell = cell.lock().unwrap_or_else(|e| e.into_inner());
                cell.tags = output.user_tags.into();
                cell.gaps = output.user_gaps.into();
            }
        };
        let full = Work::Full {
            verify: options.func.verify,
            text: options.func.text,
            demand: Demand::default(),
            declarations,
        };

        let durations: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
        let cpu_before = sys::process_cpu_nanos();
        let clock = Instant::now();
        let work = |id: FuncId, pass: Pass, release: &mut dyn FnMut()| {
            let start = Instant::now();
            let index = rayon::current_thread_index().unwrap_or(0).min(workers - 1);
            // Each pool thread has its own slot: the lock is never contended (no stage uses
            // rayon, so a thread never starts another function while it holds its slot).
            let mut slot = slots[index].lock().unwrap_or_else(|e| e.into_inner());
            let slot = &mut *slot;
            if let Pass::Round(round) = pass {
                // A round of a tail cycle's fixpoint: the summary, for the next round.
                if !rounds.needs(id, round) {
                    return;
                }
                let callees = Callees { pass, ..callees };
                let mut store = |summary| rounds.store(id, round, summary);
                let output = slot.worker.run(self, id, Work::SummaryOnly, Some(callees), data, &mut store);
                rounds.add_nanos(id, &output.stats.nanos);
                let elapsed = start.elapsed();
                slot.busy += elapsed;
                durations[id.index()].fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
                return;
            }
            let wanted = wanted[id.index()];
            let work = if wanted { full } else { Work::SummaryOnly };
            let mut publish = |summary| {
                let _ = summaries[id.index()].set(summary);
                release();
            };
            let output = slot.worker.run(self, id, work, Some(callees), data, &mut publish);
            if let Some(cell) = data_uses.get(id.index()) {
                let _ = cell.set(output.data_uses.into());
            }
            if let Some(cell) = vcall_sites.get(id.index())
                && !output.vcalls.is_empty()
            {
                let _ = cell.set(output.vcalls.into());
            }
            // The rounds' stage times count with the final pass's.
            let mut func_stats = output.stats;
            for (total, n) in func_stats.nanos.iter_mut().zip(rounds.nanos(id)) {
                *total += n;
            }
            if options.index_only {
                let _ = records[id.index()].set((output.state, func_stats));
            }
            if let Some(cell) = demand_records.get(id.index()) {
                let kinds = output.types.map_or(&[][..], |t| &t.calls[..]);
                let record = DemandRecord::new(
                    self.program(),
                    output.uses,
                    output.guesses,
                    output.vcall_uses,
                    output.addresses,
                    output.demand_sensitive,
                    kinds,
                );
                let _ = cell.set(record);
            }
            if let Some(record) = output.types.and_then(TypeRecord::of) {
                let _ = type_records[id.index()].set(record);
            }
            if let Some(cell) = flow_records.get(id.index())
                && let Some(record) = output
                    .types
                    .and_then(|t| FlowRecord::of(self.program(), self.image(), id, t, &flow_unknown))
            {
                let _ = cell.set(record);
            }
            text_lens[id.index()].store(output.text.len() as u64, Ordering::Relaxed);
            if wanted {
                keep_user(id, &output);
                keep_record(id, &output);
                let _ = records[id.index()].set((output.state, func_stats));
                slot.diagnostics.extend(output.diagnostics.iter().map(|d| (id, d.clone())));
                let function = self.program().function(id);
                let entry = Entry {
                    id,
                    entry: function.entry(),
                    size: function.code_size(),
                    name: self.names().function(id),
                    names: self.names().function_name(id),
                    state: output.state,
                };
                if let Err(error) = shared.function(index, &entry, output.text) {
                    let mut failure = failure.lock().unwrap_or_else(|e| e.into_inner());
                    failure.get_or_insert(error);
                }
            }
            let elapsed = start.elapsed();
            slot.busy += elapsed;
            durations[id.index()].fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
        };
        timeline.mark("function phase: set-up");
        schedule.execute(self.pool(), work, |u, round| rounds.settle(&schedule, self.program(), u, round));
        timeline.mark("bottom-up pass");
        checkpoint(&mut memory, "bottom-up pass done");
        // The virtual call sites (CLASSES.md part 2): their index, and the sites whose printed
        // arguments differ from their implementations' parameters (known now: every summary is).
        let mut vcall_counts = crate::vcalls::VcallCounts::default();
        let mut differing = Vec::new();
        if with_data && self.vcalls.get().is_none() {
            vcall_counts = crate::vcalls::build_index(self, &vcall_sites);
            crate::vcalls::measure_arguments(self, &summaries, &durations, &mut vcall_counts, &mut differing);
        }
        drop(vcall_sites);
        // Per function, (site, argument slots), sorted.
        let mut virtual_args: Vec<Vec<(fd_core::Va, u16)>> =
            vec![Vec::new(); if with_demand { n } else { 0 }];
        for &(f, site, args) in &differing {
            if let Some(list) = virtual_args.get_mut(f as usize) {
                list.push((fd_core::Va(site), args));
            }
        }
        drop(differing);
        timeline.mark("virtual call index and arguments");
        // Return demand: the functions whose result decision the callers' use changes get their
        // text again (their summaries are unchanged).
        let mut demand_reruns = 0u64;
        let demand_clock = Instant::now();
        // The type records of the second texts: a function whose result became `void` may
        // number its structure tags differently, and its new text uses those.
        let mut rerun_types: Vec<OnceLock<TypeRecord>> = Vec::new();
        let mut rerun_ids: Vec<FuncId> = Vec::new();
        let mut overrides: Vec<(FuncId, (State, FuncStats))> = Vec::new();
        let mut flow_stats = classflow::FlowStats::default();
        let mut flow_fields = Vec::new();
        let mut flow_methods: Vec<(u32, u32)> = Vec::new();
        // The diagnostics of the functions the second pass printed again, by function: those of
        // the run that printed the last text.
        let mut second_diagnostics: Vec<(FuncId, Box<[Diagnostic]>)> = Vec::new();
        let mut gained_summaries: Vec<(FuncId, Summary)> = Vec::new();
        if with_demand {
            let t = fd_core::phase!("run.demand");
            let all: Vec<Option<&DemandRecord>> = demand_records.iter().map(OnceLock::get).collect();
            let keeps_unread = self.keeps_unread_results();
            // The functions that print an integer result whatever their callers do.
            let prints = |f: usize| {
                keeps_unread
                    && summaries[f].get().is_some_and(|s| {
                        let r = s.result;
                        r.kind == fd_analysis::interface::ResultKind::Value
                            && !r.weak
                            && r.reg == self.abi().int_results.first().copied()
                            && all[f].is_some_and(|rec| rec.sensitive != Some(demand::UNUSED_VOIDS))
                    })
            };
            let (demands, complete, slot_void) = {
                let families = crate::vcalls::slot_families(self, &all);
                let proven_void = |f: usize| {
                    summaries[f].get().is_some_and(|s| {
                        let r = s.result;
                        r.kind == fd_analysis::interface::ResultKind::Void
                            && r.evidence == fd_analysis::interface::Evidence::Proven
                    })
                };
                demand::compute(
                    self.program(),
                    self.image(),
                    &all,
                    &prints,
                    &proven_void,
                    keeps_unread,
                    &families,
                )
            };
            let kinds = demand::kinds(n, &all);
            // The two rules feed each other (a slot a function gains inside its component is
            // one its callers outside may pass their own parameter into): to a fixpoint.
            let mut extra_params = vec![0u16; n];
            for _ in 0..8 {
                let before = extra_params.clone();
                demand::passed_on_params(self.abi(), &summaries, &all, keeps_unread, &mut extra_params);
                demand::forwarded_params(self.abi(), &schedule, &summaries, &all, &mut extra_params);
                if extra_params == before {
                    break;
                }
            }
            // The functions whose calls inside their own component print other arguments once
            // their callees' parameters are known.
            let presented_reruns =
                demand::presented_reruns(self.abi(), &schedule, &summaries, &all, &extra_params);
            // The callers of a function that gained passed-on parameters print them: their
            // second texts see its summary with those parameters, and each is processed again.
            gained_summaries = (0..n)
                .filter(|&f| extra_params[f] != 0)
                .filter_map(|f| {
                    let mut summary = *summaries[f].get()?;
                    let gained = extra_params[f];
                    summary.params.present |= gained;
                    summary.params.likely |= gained;
                    summary.params.extra &= !gained;
                    Some((FuncId::from_u32(f as u32), summary))
                })
                .collect();
            let mut calls_gained = vec![false; n];
            if !gained_summaries.is_empty() {
                for (f, record) in all.iter().enumerate() {
                    let Some(record) = record else { continue };
                    calls_gained[f] = record
                        .uses
                        .iter()
                        .any(|&(callee, _)| extra_params.get(callee.index()).is_some_and(|&e| e != 0));
                }
            }
            // Per function, its demand and whether it has virtual calls' arguments (`None`: not
            // processed again whatever the flow says: no summary or no record).
            let demand_of = |f: usize| -> Option<(Demand, bool)> {
                // What changes a decision (INTERFACE.md section 5): a caller that reads the
                // register a weak candidate leaves (the first text printed `void`), or callers
                // that compute with the other result register and none with the printed one.
                let result = all[f]
                    .and_then(|r| r.sensitive)
                    .map(|class| (class, demands[f]))
                    .filter(|&(class, d)| match class {
                        demand::WEAK_CANDIDATE => {
                            matches!(d.int, ResultDemand::Used | ResultDemand::UsedProven)
                        }
                        // Another implementation of the function's virtual slot is proven
                        // `void`: nobody reading it, so is this one.
                        0 | demand::UNUSED_VOIDS if slot_void[f] => d.int == ResultDemand::Unused,
                        demand::UNUSED_VOIDS => d.int == ResultDemand::Unused,
                        // Where the compiler drops unread results, nobody reading it is `void`.
                        0 if !keeps_unread => d.int == ResultDemand::Unused,
                        _ if !keeps_unread => d.vec == ResultDemand::Unused,
                        0 => d.int == ResultDemand::Unused && d.vec == ResultDemand::UsedProven,
                        _ => d.vec == ResultDemand::Unused && d.int == ResultDemand::UsedProven,
                    })
                    .map(|(_, d)| d);
                // Kind demand where the function's own evidence decided nothing.
                let summary = summaries[f].get().filter(|_| all[f].is_some())?;
                let kinds = demand::new_kinds(self.abi(), summary, kinds[f]);
                let extra_params = extra_params[f];
                let others = result.is_some()
                    || kinds != Default::default()
                    || extra_params != 0
                    || calls_gained[f]
                    || !virtual_args[f].is_empty();
                let others = others || presented_reruns[f];
                let slot_void = slot_void[f] && result.is_some_and(|d| d.int == ResultDemand::Unused);
                Some((Demand { result: result.unwrap_or_default(), kinds, extra_params, slot_void }, others))
            };
            let known: Vec<(FuncId, Demand)> = (0..n)
                .filter_map(|f| match demand_of(f) {
                    Some((demand, true)) => Some((FuncId::from_u32(f as u32), demand)),
                    _ => None,
                })
                .collect();
            drop(t);
            timeline.mark("return and kind demand");
            // The class flow is solved on one thread while the others process the functions
            // with a demand (`rerun.rs`).
            let (demand_of, flow_unknown) = (&demand_of, &flow_unknown);
            let solve = move || {
                let mut known = complete;
                let mut method_candidate = vec![false; known.len()];
                for (f, known) in known.iter_mut().enumerate() {
                    let entry = self.program().function(FuncId::from_u32(f as u32)).entry();
                    method_candidate[f] = *known && self.class_index().roles(entry.0).next().is_none();
                    *known |=
                        self.class_index().roles(entry.0).any(|r| matches!(r, fd_classes::Role::Slot { .. }));
                }
                let flows: Vec<Option<&FlowRecord>> = flow_records.iter().map(OnceLock::get).collect();
                let function_at = |va: u64| self.program().function_at(fd_core::Va(va));
                let image = self.image();
                let initial = |rva: u32| image.read_pointer(image.image_base().wrapping_add(u64::from(rva)));
                let program = classflow::ProgramFacts {
                    unknown: flow_unknown,
                    known_callers: &known,
                    method_candidate: &method_candidate,
                    function_at: &function_at,
                    initial: &initial,
                };
                let mut solution = classflow::solve(&flows, &program, self.class_index(), self.class_types());
                // The records go at once (the second pass's texts are the peak of the run).
                drop(flows);
                drop(flow_records);
                let mut flow_only = Vec::new();
                for f in 0..n {
                    let id = FuncId::from_u32(f as u32);
                    if let Some((demand, false)) = demand_of(f)
                        && solution.of(id).next().is_some()
                    {
                        flow_only.push((id, demand));
                    }
                }
                solution.stats.functions_only = flow_only.len() as u64;
                (solution, flow_only)
            };
            // The final run of each function processed again.
            let second: Vec<Mutex<Option<Box<SecondRun>>>> = (0..n).map(|_| Mutex::new(None)).collect();
            let callees = Callees { overrides: &gained_summaries, presented: true, ..callees };
            let process = |id: FuncId, demand: Demand, flow: Option<&classflow::FlowSolution>| {
                let _t = fd_core::phase!("rerun");
                let start = Instant::now();
                let index = rayon::current_thread_index().unwrap_or(0).min(workers - 1);
                let mut slot = slots[index].lock().unwrap_or_else(|e| e.into_inner());
                let slot = &mut *slot;
                let work =
                    Work::Full { verify: options.func.verify, text: options.func.text, demand, declarations };
                slot.worker.virtual_args.clone_from(&virtual_args[id.index()]);
                slot.worker.flow_values.clear();
                if let Some(solution) = flow {
                    slot.worker.flow_values.extend(solution.of(id));
                }
                // (Its unlifted instructions were counted by its first run.)
                let unlifted = slot.worker.unlifted_counts();
                if let Some(cell) = second_inputs.get(id.index()) {
                    *cell.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((demand, slot.worker.flow_values.clone().into_boxed_slice()));
                }
                let flowed = !slot.worker.flow_values.is_empty();
                let output = slot.worker.run(self, id, work, Some(callees), data, &mut |_| {});
                keep_user(id, &output);
                keep_record(id, &output);
                let mut result = Box::new(SecondRun {
                    state: output.state,
                    stats: output.stats,
                    types: output.types.and_then(TypeRecord::of),
                    flowed,
                    diagnostics: output.diagnostics.into(),
                });
                let function = self.program().function(id);
                let entry = Entry {
                    id,
                    entry: function.entry(),
                    size: function.code_size(),
                    name: self.names().function(id),
                    names: self.names().function_name(id),
                    state: output.state,
                };
                let old = text_lens[id.index()].swap(output.text.len() as u64, Ordering::Relaxed);
                if let Err(error) = shared.replace(index, &entry, output.text, old) {
                    let mut failure = failure.lock().unwrap_or_else(|e| e.into_inner());
                    failure.get_or_insert(error);
                }
                let mut cell = second[id.index()].lock().unwrap_or_else(|e| e.into_inner());
                // A run before the solve that the flow made useless: its time still counts (its
                // text and diagnostics are replaced).
                if let Some(earlier) = cell.take() {
                    for (total, &nanos) in result.stats.nanos.iter_mut().zip(&earlier.stats.nanos) {
                        *total += nanos;
                    }
                }
                *cell = Some(result);
                drop(cell);
                slot.worker.restore_unlifted(unlifted);
                slot.busy += start.elapsed();
            };
            let mut solution =
                crate::rerun::Pass::new(known, &durations).run(self.pool(), workers, solve, &process);
            flow_stats = solution.stats;
            flow_fields = std::mem::take(&mut solution.fields);
            flow_methods = std::mem::take(&mut solution.methods);
            drop(solution);
            // The second texts' counters replace the first ones (stage times add up); their type
            // records in function order.
            for (f, cell) in second.into_iter().enumerate() {
                let Some(result) = cell.into_inner().unwrap_or_else(|e| e.into_inner()) else { continue };
                let SecondRun { state, mut stats, types, flowed, diagnostics } = *result;
                demand_reruns += 1;
                let id = FuncId::from_u32(f as u32);
                second_diagnostics.push((id, diagnostics));
                if let Some(&(_, first)) = records[id.index()].get() {
                    for (total, &nanos) in stats.nanos.iter_mut().zip(&first.nanos) {
                        *total += nanos;
                    }
                    overrides.push((id, (state, stats)));
                }
                // A function processed again only to present the calls inside its component
                // (which of them is a matter of thread order) has the type record of its first
                // run (the type stage reads the guessed lists): the merge does not count it twice.
                let presented_only = presented_reruns[f]
                    && !flowed
                    && demand_of(f).is_some_and(|(d, _)| {
                        d == Demand::default() && !calls_gained[f] && virtual_args[f].is_empty()
                    });
                if !presented_only {
                    rerun_types.push(types.map_or_else(OnceLock::new, OnceLock::from));
                    rerun_ids.push(id);
                }
            }
            timeline.mark("class flow solve and second pass");
        }
        let wall = clock.elapsed();
        checkpoint(&mut memory, "return demand done");
        let demand_time = if with_demand { demand_clock.elapsed() } else { Duration::ZERO };
        let cpu = sys::process_cpu_nanos()
            .zip(cpu_before)
            .map(|(after, before)| Duration::from_nanos(after.saturating_sub(before)));
        if let Some(error) = failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(error);
        }
        // The workers' buffers (sized for the largest function each one saw), the demand
        // records and then the data uses go before the structure merge, the peak of the run.
        let mut unlifted = Vec::new();
        let mut diagnostics = Vec::new();
        let mut busy = Duration::ZERO;
        for slot in slots {
            let slot = slot.into_inner().unwrap_or_else(|e| e.into_inner());
            slot.worker.unlifted(&mut unlifted);
            diagnostics.extend(slot.diagnostics);
            busy += slot.busy;
        }
        // A function's diagnostics are those of the run that printed its text: a function the
        // second pass printed again has its last run's, never its first text's (which functions
        // the second pass processes depends on the order of the threads, its texts do not).
        if !second_diagnostics.is_empty() {
            diagnostics.retain(|(f, _)| second_diagnostics.binary_search_by_key(f, |s| s.0).is_err());
            for (id, diags) in std::mem::take(&mut second_diagnostics) {
                diagnostics.extend(diags.into_vec().into_iter().map(|d| (id, d)));
            }
        }
        drop(demand_records);
        timeline.mark("workers dropped");
        checkpoint(&mut memory, "workers dropped");

        let clock = Instant::now();
        let mut stats = RunStats {
            load: self.load_time,
            discover: self.discover_time,
            schedule: schedule_time,
            names: names_time,
            statics: statics_wall,
            classes: Some(crate::classes::counts(self)),
            vcalls: vcall_counts,
            classes_time: classes_wall,
            strings: Some(crate::strnames::counts(self)),
            strings_time: strings_wall,
            demand: demand_time,
            wall,
            cpu,
            threads: workers,
            demand_reruns,
            classflow: flow_stats,
            ..RunStats::default()
        };
        // The structure merge (serial) on one thread; the statistics, the data index and the
        // virtual callers' header lines beside it.
        let takes_types = sink.takes_types();
        let merge_types = || {
            // The structures of connected functions, merged (TYPES.md section 3).
            let unify_clock = Instant::now();
            let t = fd_core::phase!("run.unify");
            let all_types = type_records.iter().chain(&rerun_types).filter_map(OnceLock::get);
            let shape_of = |va| {
                let id = self.program().function_at(va)?;
                summaries.get(id.index())?.get().map(|s| s.types)
            };
            let class_size = |c: u32| self.class_index().get(fd_classes::ClassId(c)).and_then(|k| k.size);
            let table = unify_classes(all_types, shape_of, class_size);
            let components = if keep { components_of(&table) } else { Default::default() };
            // The functions that share the structure of their first parameter.
            let groups = if takes_types || keep {
                let _t = fd_core::phase!("run.groups");
                let view = crate::structgroups::FunctionView {
                    tag: &|id: FuncId| {
                        summaries.get(id.index()).and_then(|s| s.get()).map_or(Tag::NONE, |s| s.types.tag(0))
                    },
                    role: &|id: FuncId| {
                        type_records.get(id.index()).and_then(OnceLock::get).map_or(0, |r| r.first_role)
                    },
                    in_class: &|id: FuncId| {
                        self.class_index().roles(self.program().function(id).entry().0).next().is_some()
                            || flow_methods.binary_search_by_key(&id.as_u32(), |m| m.0).is_ok()
                    },
                };
                crate::structgroups::groups(self, &table, &view)
            } else {
                Default::default()
            };
            let project_reruns = if with_project {
                let _t = fd_core::phase!("run.project");
                project_reruns(&table, &type_records, &rerun_types, &rerun_ids, &user_out)
            } else {
                Vec::new()
            };
            let mut declarations = String::new();
            let classes = (self.class_index(), self.class_types());
            // The records (hundreds of thousands of small vectors) are freed beside the text.
            let free = || {
                drop(type_records);
                drop(rerun_types);
            };
            let write = |declarations: &mut String| {
                if !table.structs.is_empty() && takes_types {
                    crate::typedecl::write_table(
                        declarations,
                        &table,
                        self.imports.records(),
                        Some(classes),
                        &flow_fields,
                    )
                } else {
                    // The class layouts' counters (a sink without declarations: a benchmark).
                    let mut scratch = String::new();
                    crate::classdecl::write_classes(
                        &mut scratch,
                        &table,
                        classes.0,
                        classes.1,
                        self.imports.records(),
                        &flow_fields,
                    )
                }
            };
            let (layouts, ()) = rayon::join(|| write(&mut declarations), free);
            let unify_stats = table.stats;
            drop(table);
            drop(t);
            (declarations, layouts, unify_stats, unify_clock.elapsed(), project_reruns, components, groups)
        };
        let mut caller_lines: Vec<(usize, String)> = Vec::new();
        let rest = |stats: &mut RunStats| {
            stats.set_unlifted_named(&unlifted);
            stats.fixpoint = rounds.stats();
            stats.recursion = crate::fixpoint::recursive_calls(self, &schedule, &summaries);
            // Members of a unit run in parallel: a unit costs its slowest member.
            stats.critical_path = schedule.critical_path(|u| {
                schedule
                    .unit_members(u)
                    .iter()
                    .map(|f| durations[f.index()].load(Ordering::Relaxed))
                    .max()
                    .unwrap_or(0)
            });
            // One function's diagnostics come from one worker, in order: a stable sort by
            // function keeps that order.
            diagnostics.sort_by_key(|&(id, _)| id);
            if options.index_only {
                // Every function was analysed; none was selected for text.
                for f in self.program().functions() {
                    let (state, func_stats) = records[f.id().index()].get().copied().unwrap_or_default();
                    stats.add_function(&func_stats, state, f.code_size());
                }
            }
            let mut entries = Vec::with_capacity(selected.len());
            for &id in &selected {
                let function = self.program().function(id);
                let rerun = overrides.binary_search_by_key(&id, |o| o.0).ok().map(|at| overrides[at].1);
                let (state, func_stats) =
                    rerun.or_else(|| records[id.index()].get().copied()).unwrap_or_default();
                stats.add_function(&func_stats, state, function.code_size());
                entries.push(Entry {
                    id,
                    entry: function.entry(),
                    size: function.code_size(),
                    name: self.names().function(id),
                    names: self.names().function_name(id),
                    state,
                });
            }
            drop(records);
            drop(overrides);
            if with_data {
                let clock = Instant::now();
                let t = fd_core::phase!("run.index");
                if self.data.get().is_none() {
                    let lists: Vec<&[fd_data::Use]> =
                        data_uses.iter().map(|cell| cell.get().map_or(&[][..], |b| &b[..])).collect();
                    let index = DataIndex::build(&view, statics.clone(), &lists);
                    drop(lists);
                    let _ = self.data.set(index);
                }
                drop(data_uses);
                drop(t);
                data_time += clock.elapsed();
                stats.data = self.data.get().map(crate::data::counts);
                stats.data_time = data_time;
            }
            // The virtual callers of the methods (known once every function ran), by entry.
            if with_data && self.vcalls.get().is_some() {
                use rayon::prelude::*;
                caller_lines = entries
                    .par_iter()
                    .enumerate()
                    .filter(|(_, entry)| self.class_index().roles(entry.entry.0).next().is_some())
                    .filter_map(|(k, entry)| {
                        let mut lines = String::new();
                        crate::vcalls::caller_lines(self, entry.entry.0, &mut lines);
                        (!lines.is_empty()).then_some((k, lines))
                    })
                    .collect();
            }
            entries
        };
        let (
            (mut declarations, layouts, unify_stats, unify_time, project_reruns, components, groups),
            mut entries,
        ) = self.pool().install(|| rayon::join(merge_types, || rest(&mut stats)));
        // The project's pass: the functions that share an anchored structure the whole-program
        // merge found, and whose text did not print it, are printed again with it.
        if with_project {
            let t = fd_core::phase!("run.project");
            let project_clock = Instant::now();
            let full = Work::Full {
                verify: options.func.verify,
                text: options.func.text,
                demand: Demand::default(),
                declarations: inline_declarations,
            };
            let inputs = ProjectPassInputs {
                work: full,
                // (The second pass's summaries of the functions that gained passed-on
                // parameters: a text printed again matches the second pass's and a session's.)
                callees: Callees { overrides: &gained_summaries, presented: with_demand, ..callees },
                data,
                second: &second_inputs,
                virtual_args: &virtual_args,
                text_lens: &text_lens,
                user_out: &user_out,
            };
            let (reran, changed) = self.project_pass(&project_reruns, &inputs, shared)?;
            stats.project_reruns = reran;
            stats.project_rerun_bytes =
                project_reruns.iter().map(|(id, _)| self.program().function(*id).code_size()).sum();
            // A text printed again: its state and diagnostics replace the earlier ones (a
            // checker under `--verify` may fail on it, its likely facts may be taken back or
            // no longer be).
            // (`changed` and `entries` are sorted by function.)
            diagnostics.retain(|(f, _)| changed.binary_search_by_key(f, |c| c.0).is_err());
            for (id, state, diags) in changed {
                if let Ok(at) = entries.binary_search_by_key(&id, |e| e.id) {
                    let entry = &mut entries[at];
                    stats.states[entry.state as usize] = stats.states[entry.state as usize].saturating_sub(1);
                    stats.states[state as usize] += 1;
                    entry.state = state;
                }
                diagnostics.extend(diags.into_iter().map(|d| (id, d)));
            }
            diagnostics.sort_by_key(|&(id, _)| id);
            drop(t);
            stats.project_time = project_clock.elapsed();
            let user = crate::project::user_declarations(self, &user_out);
            if !user.is_empty() && takes_types {
                declarations.insert_str(0, &user);
            }
        }
        stats.class_layouts = layouts;
        stats.types_bytes = declarations.len() as u64;
        stats.unify = unify_stats;
        stats.unify_time = unify_time;
        checkpoint(&mut memory, "statistics, data index and structures merged");
        timeline.mark("structure merge beside statistics, data index, virtual callers");

        if let Some(index) = self.data.get().filter(|_| with_data) {
            stats.output_bytes += sink.data(self, index)?;
            timeline.mark("data files");
        }
        let stage_nanos: u64 = stats.stage_nanos.iter().sum();
        stats.driver_nanos = (busy.as_nanos() as u64).saturating_sub(stage_nanos);
        if !declarations.is_empty() {
            sink.types(self, &declarations)?;
            timeline.mark("types.h");
        }
        // The header lines known only now: the structure group, the virtual callers of the
        // methods; one annotation per function.
        if !groups.members.is_empty() && takes_types {
            let mut lines: Vec<(usize, String)> = Vec::with_capacity(groups.members.len());
            for (k, member) in groups.members.iter().enumerate() {
                let Ok(at) = entries.binary_search_by_key(&member.func, |e| e.id) else { continue };
                let mut line = String::new();
                groups.header_line(self, k, &mut line);
                lines.push((at, line));
            }
            lines.append(&mut caller_lines);
            // (Stable: a function's group line stays before its callers.)
            lines.sort_by_key(|l| l.0);
            for (at, line) in lines {
                match caller_lines.last_mut() {
                    Some(last) if last.0 == at => last.1.push_str(&line),
                    _ => caller_lines.push((at, line)),
                }
            }
            sink.structures(self, &groups.index(self))?;
        }
        stats.struct_groups = groups.counts();
        let items: Vec<(&Entry<'_>, &str)> =
            caller_lines.iter().map(|(k, lines)| (&entries[*k], lines.as_str())).collect();
        sink.annotate_all(self, &items)?;
        drop(items);
        timeline.mark("structure groups, virtual callers");
        // A function without a name that its callers' objects show a method of a class is
        // listed as `Class::sub_<hex>` (CLASSES.md section 14b); its identifier stays.
        let method_names: Vec<(usize, String, String)> = entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.names.forms.is_none())
            .filter_map(|(k, e)| {
                let at = flow_methods.binary_search_by_key(&e.id.as_u32(), |m| m.0).ok()?;
                let class = self.class_index().get(fd_classes::ClassId(flow_methods[at].1))?;
                let ident = e.name.to_string();
                Some((k, format!("{}::{ident}", class.name), ident))
            })
            .collect();
        let mut entries: Vec<Entry<'_>> = entries;
        for (k, full, ident) in &method_names {
            entries[*k].names.forms = Some(crate::names::NameForms {
                raw: ident,
                full,
                short: full,
                ident,
                scheme: Default::default(),
                kind: fd_names::Kind::FUNCTION,
            });
        }
        let t = fd_core::phase!("run.finish");
        stats.output_bytes += sink.finish(self, &entries, &diagnostics)?;
        drop(t);
        timeline.mark("finish");
        // The index, the data files, the declarations and the sink's end (the merge is apart).
        stats.finish = clock.elapsed().saturating_sub(stats.unify_time);
        checkpoint(&mut memory, "finished");
        stats.memory = memory;
        stats.timeline = std::mem::take(&mut timeline.sections);
        stats.peak_rss = sys::peak_rss_bytes();
        let kept = keep.then(|| {
            let take = |m: Mutex<Option<SecondInputs>>| m.into_inner().unwrap_or_else(|e| e.into_inner());
            let same_record: Vec<bool> = text_records
                .iter()
                .zip(&anchor_records)
                .map(|(m, first)| {
                    let last = m.lock().unwrap_or_else(|e| e.into_inner());
                    last.is_some() && last.as_ref() == first.get()
                })
                .collect();
            let text_records: Vec<Option<crate::project::AnchorRecord>> = text_records
                .into_iter()
                .zip(&anchor_records)
                .map(|(m, first)| {
                    let last = m.into_inner().unwrap_or_else(|e| e.into_inner());
                    last.filter(|r| Some(r) != first.get())
                })
                .collect();
            Kept {
                summaries,
                overrides: gained_summaries,
                presented: with_demand,
                rounds,
                second: second_inputs.into_iter().map(take).collect(),
                virtual_args,
                anchor_records,
                same_record,
                text_records,
                components,
                groups,
                user_tags: project_reruns,
                schedule,
            }
        });
        Ok((stats, kept))
    }
}
