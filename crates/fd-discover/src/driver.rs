//! The whole-image driver: seeds, parallel exploration rounds, and the passes that make the
//! result consistent (function boundaries, shared code, noreturn). See `docs/internals/DISCOVERY.md` for
//! the rules; this file is their implementation.
//!
//! Every parallel phase is a pure map over functions whose results are merged in a fixed order,
//! or a set of order-independent atomic bit operations, so the outcome does not depend on the
//! number of threads.

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::time::Instant;

use fd_core::DiagCode;
use fd_image::{Format, HintFlags, HintSource, Image, SymbolKind, Table};
use rayon::prelude::*;

use crate::Options;
use crate::code::{AddrMap, AddrSet, AtomicBits, Bits, NONE};
use crate::ctx::{Ctx, normalize_ranges};
use crate::data::{Diag, FuncData, IMPORT_TAG, Kind, flag};
use crate::depth;
use crate::explore::Explorer;
use crate::isa::{Cursor, Flow, Isa};
use crate::program::Source;

/// Instructions a pointer or code-reference candidate is followed for before it is accepted
/// as code. (Targets of an unresolved jump table come by the hundred and each reaches the same
/// large function; the accepted ones are explored in full afterwards, bounded by each other.)
const CANDIDATE_BUDGET: u32 = 2048;
/// Consistency iterations of one `settle` before it gives up with a diagnostic. Each iteration
/// adds entries or noreturn facts, so real inputs need a handful.
const MAX_SETTLE_ITERATIONS: usize = 256;
/// Rounds of pointer-candidate and of gap scanning.
const MAX_CANDIDATE_ROUNDS: usize = 8;
/// Marks a weak entry that more than one function jumps to.
const MANY: u32 = u32::MAX - 1;

/// How firmly the evidence says that an entry starts a function of its own.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum Evidence {
    /// A fragment unless the jump structure says otherwise: merged into the one function that
    /// jumps to it when it is never called and its address is not taken.
    Weak,
    /// An unwind record that starts with the frame of a function entry, or code that two
    /// functions were found to share: a function, unless a proven jump table of exactly one
    /// function targets it.
    Hinted,
    /// A function start whatever leads to it: named by the image or the target of a call.
    Strong,
}

pub(crate) struct Func {
    pub entry: u32,
    pub source: Source,
    pub evidence: Evidence,
    pub stage: u8,
    /// False once the function was merged into another one.
    pub alive: bool,
    pub explored: bool,
    /// Its instructions overlap another function's at different boundaries; accepted as is.
    pub overlap: bool,
    /// It was made a function because two functions reach its code (a shared-code head, or a
    /// part another function left for). The stack depth does not merge it back: whatever
    /// shared it would only share it again.
    shared: bool,
    /// Its blocks are marked in the driver's `owned` bitmap.
    claimed: bool,
    pub data: FuncData,
}

/// Wall-clock time per phase of one run, in first-use order: `(name, seconds, times run)`.
#[derive(Clone, Default, Debug)]
pub struct Timings {
    pub phases: Vec<(&'static str, f64, u32)>,
}

impl Timings {
    pub(crate) fn add(&mut self, phase: &'static str, seconds: f64) {
        fd_core::prof::add(phase, std::time::Duration::from_secs_f64(seconds));
        match self.phases.iter_mut().find(|(name, ..)| *name == phase) {
            Some(entry) => {
                entry.1 += seconds;
                entry.2 += 1;
            }
            None => self.phases.push((phase, seconds, 1)),
        }
    }
}

#[derive(Default)]
pub(crate) struct Work {
    pub explorations: u64,
    pub instructions_decoded: u64,
    pub merged_fragments: u64,
    pub interior_calls: u64,
    pub rejected_candidates: u64,
}

pub(crate) struct Driver<'a, I: Isa> {
    pub ctx: Ctx<'a>,
    pub funcs: Vec<Func>,
    pub by_entry: AddrMap<u32>,
    pub work: Work,
    pub timings: Timings,
    pub diags: Vec<Diag>,
    stage: u8,
    dirty: Vec<u32>,
    /// Executable addresses stored in data, sorted: evidence that an address is taken.
    pointer_targets: Vec<u32>,
    /// Executable addresses materialised by explored code.
    code_refs: AddrSet,
    /// Ranges whose unwind record names a handler: code there can be entered by the unwinder.
    handler_ranges: Vec<(u32, u32)>,
    unwind_unreliable: bool,
    /// Linker-generated stub sections (ELF PLT): their entries are functions when the image
    /// declares them as import stubs; the rest (the lazy-binding code) is not scanned.
    stub_ranges: Vec<(u32, u32)>,
    /// The address ranges that sized unwind records and symbols give to known functions
    /// (merged). Unclaimed code inside them belongs to a known function without being reached
    /// by its static control flow (exception landing pads, cases of an unresolved jump table):
    /// no function is made of it.
    hint_ranges: Vec<(u32, u32)>,
    /// PE chained unwind records: the start of each part and the start of the primary record
    /// of its function (`UnwindInfo::chain_root`).
    chain_roots: AddrMap<u32>,
    /// A PE image with `.pdata`: code outside every unwind range is unwound as a leaf, with the
    /// return address at `[rsp]` (see `entry_depth_outside_records`).
    leaf_unwinding: bool,
    /// Candidate bytes that were tried and rejected.
    junk: Bits,
    /// Code that directly follows a call proven not to return and that nothing else reaches:
    /// unreachable, so no function is made of it.
    dead: Bits,
    /// The addresses right after such calls (as of the last freeze).
    noreturn_ends: Bits,
    /// Entries added since the last check for functions that run over one.
    new_entries: Vec<u32>,
    weak_dirty: bool,
    shared_dirty: bool,
    /// The bytes of the blocks of every function whose `claimed` flag is set.
    owned: AtomicBits,
    /// Every explored function is claimed, except the ones in `unclaimed`.
    owned_complete: bool,
    /// Functions with overlapping instructions exist: releasing one's bytes may clear the
    /// other's, so `owned` is rebuilt whenever it is needed.
    owned_inexact: bool,
    /// Functions explored since they were last claimed.
    unclaimed: Vec<u32>,
    /// Functions explored since the last noreturn inference.
    unchecked: Vec<u32>,
    _isa: PhantomData<I>,
}

impl<'a, I: Isa> Driver<'a, I> {
    pub fn new(image: &'a Image, options: &Options<'_>) -> Self {
        let ctx = Ctx::new(image, options.noreturn_import, options.unproven_tables);
        let mut handler_ranges: Vec<(u32, u32)> = image
            .function_hints()
            .iter()
            .filter(|h| h.flags.contains(HintFlags::HANDLER) || h.flags.contains(HintFlags::LSDA))
            .filter_map(|h| Some((ctx.space.rva(h.start)?, ctx.space.rva(h.end()?)?)))
            .collect();
        normalize_ranges(&mut handler_ranges);
        let stub_hints = image.function_hints().iter().filter(|h| h.flags.contains(HintFlags::STUBS));
        let stub_sections = image
            .sections()
            .filter(|s| image.format() == Format::Elf && (s.name == ".iplt" || s.name.starts_with(".plt")))
            .map(|s| (s.va, s.va.checked_add(s.size)));
        let mut stub_ranges: Vec<(u32, u32)> = stub_hints
            .map(|h| (h.start, h.end()))
            .chain(stub_sections)
            .filter_map(|(start, end)| Some((ctx.space.rva(start)?, ctx.space.rva(end?)?)))
            .collect();
        normalize_ranges(&mut stub_ranges);
        let mut hint_ranges: Vec<(u32, u32)> = image
            .function_hints()
            .iter()
            .filter(|h| options.use_hints && !h.flags.contains(HintFlags::STUBS))
            .filter_map(|h| Some((ctx.space.code_rva(h.start)?, ctx.space.rva(h.end()?)?)))
            .collect();
        normalize_ranges(&mut hint_ranges);
        let junk = Bits::new(&ctx.space);
        let (dead, noreturn_ends) = (junk.clone(), junk.clone());
        Driver {
            funcs: Vec::new(),
            by_entry: AddrMap::default(),
            work: Work::default(),
            timings: Timings::default(),
            diags: Vec::new(),
            stage: 1,
            dirty: Vec::new(),
            pointer_targets: Vec::new(),
            code_refs: AddrSet::default(),
            handler_ranges,
            unwind_unreliable: image.warnings().iter().any(|w| w.table == Table::Unwind),
            stub_ranges,
            chain_roots: image
                .function_hints()
                .iter()
                .filter(|h| options.use_hints && h.flags.contains(HintFlags::CHAINED))
                .filter_map(|h| {
                    let root = image.unwind_info(h)?.chain_root;
                    Some((ctx.space.code_rva(h.start)?, ctx.space.code_rva(root)?))
                })
                .filter(|(part, root)| part != root)
                .collect(),
            leaf_unwinding: image.format() == Format::Pe
                && options.use_hints
                && image.function_hints().iter().any(|h| h.source == HintSource::Pdata),
            hint_ranges,
            junk,
            dead,
            noreturn_ends,
            new_entries: Vec::new(),
            weak_dirty: false,
            shared_dirty: false,
            owned: AtomicBits::new(&ctx.space),
            owned_complete: false,
            owned_inexact: false,
            unclaimed: Vec::new(),
            unchecked: Vec::new(),
            ctx,
            _isa: PhantomData,
        }
    }

    pub fn run(&mut self, options: &Options<'_>) {
        if self.ctx.space.dropped > 0 {
            self.diags.push(Diag {
                code: DiagCode::Unsupported,
                at: NONE,
                what: "executable memory beyond 2 GiB from the image base was ignored",
            });
        }
        self.timed("discover.scan thunks", Self::find_noreturn_thunks);
        self.timed("discover.scan pointers", Self::find_pointer_targets);
        self.timed("discover.seed", |d| d.seed(options));
        self.settle();
        if options.pointer_scan {
            self.stage = 2;
            self.pointer_stage();
        }
        if options.gap_scan {
            self.stage = 3;
            self.gap_stage();
        }
    }

    /// Explores one exact address as a standalone function without scanning the rest of the image.
    pub fn run_single(&mut self, va: u64) -> bool {
        let Some(rva) = self.ctx.space.code_rva(va) else {
            return false;
        };
        self.add_function(rva, Source::User, Evidence::Strong);
        let mut explorer = Explorer::<I>::new(&self.ctx);
        let data = explorer.explore(rva, false);
        if let Some(func) = self.funcs.first_mut() {
            func.data = data;
            func.explored = true;
        }
        self.dirty.clear();
        true
    }

    /// Runs `f` and adds its wall time to `phase`.
    pub fn timed<T>(&mut self, phase: &'static str, f: impl FnOnce(&mut Self) -> T) -> T {
        let start = Instant::now();
        let result = f(self);
        self.timings.add(phase, start.elapsed().as_secs_f64());
        result
    }

    // ---- seeds -----------------------------------------------------------------------------

    /// Records the function at `entry`. Returns whether it is new (or was revived).
    fn add_function(&mut self, entry: u32, source: Source, evidence: Evidence) -> bool {
        if evidence == Evidence::Strong {
            self.ctx.strong.set(entry);
            // Named or called: entered with only the return address on the stack.
            self.ctx.entry_depth.remove(&entry);
        }
        if self.ctx.part_owner.remove(&entry).is_some() {
            self.ctx.parts.clear(entry);
        }
        if let Some(&id) = self.by_entry.get(&entry) {
            let func = &mut self.funcs[id as usize];
            func.source = func.source.min(source);
            func.evidence = func.evidence.max(evidence);
            if func.alive {
                return false;
            }
            func.alive = true;
            func.explored = false;
            func.stage = self.stage;
            self.dirty.push(id);
        } else {
            let id = self.funcs.len() as u32;
            self.funcs.push(Func {
                entry,
                source,
                evidence,
                stage: self.stage,
                alive: true,
                explored: false,
                overlap: false,
                shared: false,
                claimed: false,
                data: FuncData::default(),
            });
            self.by_entry.insert(entry, id);
            self.dirty.push(id);
        }
        self.ctx.entries.set(entry);
        self.new_entries.push(entry);
        true
    }

    fn seed(&mut self, options: &Options<'_>) {
        let image = self.ctx.image;
        let code = |d: &Self, va: u64| d.ctx.space.code_rva(va);
        // Most seeds are unwind records and symbols: room for them at once (godot: 141,000).
        let expected = image.function_hints().len() + image.symbols().len() / 2;
        self.funcs.reserve(expected);
        self.by_entry.reserve(expected);
        self.dirty.reserve(expected);
        self.new_entries.reserve(expected);
        self.ctx.prologue_depth.reserve(image.function_hints().len());
        for entry in image.entry_points() {
            if let Some(rva) = code(self, entry.va) {
                self.add_function(rva, Source::EntryPoint, Evidence::Strong);
            }
        }
        for &va in options.extra_entries {
            if let Some(rva) = code(self, va) {
                self.add_function(rva, Source::User, Evidence::Strong);
            }
        }
        for export in image.exports() {
            if export.kind == fd_image::SymbolKind::Object {
                continue;
            }
            if let Some(rva) = export.va.and_then(|va| code(self, va)) {
                self.add_function(rva, Source::Export, Evidence::Strong);
            }
        }
        let stubs: Vec<u32> = self.ctx.imports.stubs.iter().map(|s| s.0).collect();
        for rva in stubs {
            self.add_function(rva, Source::ImportStub, Evidence::Strong);
        }
        if !options.use_hints {
            return;
        }
        for &va in options.debug_entries {
            if let Some(rva) = code(self, va) {
                self.add_function(rva, Source::Debug, Evidence::Strong);
            }
        }
        // Addresses whose only symbols are gcc's names for split-off cold parts: the name says
        // what an unwind record there describes.
        let mut cold = AddrSet::default();
        for symbol in image.symbols().filter(|s| s.kind == SymbolKind::Function) {
            let Some(rva) = code(self, symbol.va) else { continue };
            if is_cold_name(symbol.name) {
                cold.insert(rva);
                self.add_function(rva, Source::Symbol, Evidence::Weak);
            } else {
                self.add_function(rva, Source::Symbol, Evidence::Strong);
            }
            if options.noreturn_symbol.is_some_and(|known| known(symbol.name)) {
                self.ctx.noreturn.insert(rva);
            }
        }
        for hint in image.function_hints() {
            let Some(rva) = code(self, hint.start) else { continue };
            // A record whose frame exists before its first instruction (gcc's `.cold` parts) or
            // that continues another record describes a fragment.
            let fragment = hint.flags.contains(HintFlags::FRAME_AT_START)
                || hint.flags.contains(HintFlags::CHAINED)
                || cold.contains(&rva);
            let evidence = match hint.source {
                HintSource::EhFrame if hint.flags.contains(HintFlags::STUBS) => continue,
                HintSource::Pdata | HintSource::EhFrame if fragment => Evidence::Weak,
                HintSource::Pdata | HintSource::EhFrame => Evidence::Hinted,
                HintSource::FunctionStarts | HintSource::CfGuard | HintSource::IfuncResolver => {
                    Evidence::Strong
                }
                HintSource::Symbol => continue,
            };
            self.add_function(rva, Source::UnwindHint, evidence);
        }
        // A funclet is called by the exception-handling runtime (`_CallSettingFrame`): it is
        // entered like a function, whether or not it has an unwind record of its own.
        for funclet in image.funclets() {
            if let Some(rva) = code(self, funclet.start) {
                self.add_function(rva, Source::UnwindHint, Evidence::Strong);
            }
        }
        // A fragment runs on the frame of the function it was split off: its depth at the entry
        // is what its unwind record says, or unknown.
        let mut fragments: Vec<(u32, i32)> = cold.iter().map(|&rva| (rva, depth::UNKNOWN)).collect();
        for hint in image.function_hints() {
            let Some(rva) = code(self, hint.start) else { continue };
            let unwind = I::unwind_depth(image, hint);
            if hint.flags.contains(HintFlags::FRAME_AT_START) || hint.flags.contains(HintFlags::CHAINED) {
                fragments.push((rva, unwind.filter(|u| u.0 == 0).map_or(depth::UNKNOWN, |u| u.1)));
            } else if let Some((offset, at)) = unwind.filter(|u| u.0 > 0 && u.1 > 0) {
                self.ctx.prologue_depth.insert(rva, (offset, at));
            }
        }
        // A known depth wins over an unknown one; two different ones make it unknown.
        fragments.sort_unstable();
        fragments.dedup();
        for &(rva, at_start) in &fragments {
            if self.ctx.strong.get(rva) {
                continue;
            }
            let known = self.ctx.entry_depth.entry(rva).or_insert(at_start);
            if *known != at_start {
                *known = if *known == depth::UNKNOWN || at_start == depth::UNKNOWN {
                    (*known).max(at_start)
                } else {
                    depth::UNKNOWN
                };
            }
        }
    }

    /// Addresses that hold `jmp [import slot]` for an import that never returns: a call of
    /// such an address ends its block even before the thunk itself is explored.
    fn find_noreturn_thunks(&mut self) {
        let imports = &self.ctx.imports;
        let stubs = imports.stubs.iter().filter(|s| imports.is_noreturn(s.1)).map(|s| s.0);
        self.ctx.noreturn.extend(stubs);
        let ctx = &self.ctx;
        if ctx.imports.is_empty() || !ctx.imports.noreturn.iter().any(|&n| n) {
            return;
        }
        const CHUNK: usize = 1 << 20;
        let found: Vec<u32> = ctx
            .space
            .ranges
            .par_iter()
            .flat_map(|range| {
                (0..range.bytes.len().div_ceil(CHUNK))
                    .into_par_iter()
                    .map(move |chunk| (range, chunk * CHUNK))
            })
            .flat_map_iter(|(range, from)| {
                let mut hits = Vec::new();
                I::scan_slot_jumps(
                    range.bytes,
                    ctx.space.va(range.rva),
                    from,
                    from + CHUNK,
                    &mut |at, slot| {
                        if ctx.imports.by_slot(slot).is_some_and(|import| ctx.imports.is_noreturn(import)) {
                            hits.push(range.rva + at as u32);
                        }
                    },
                );
                hits
            })
            .collect();
        self.ctx.noreturn.extend(found);
    }

    /// Collects the executable addresses stored in data: the targets of relocated pointers, or,
    /// in an image without relocations, every aligned 8-byte word of non-executable file-backed
    /// memory whose value is an executable address.
    fn find_pointer_targets(&mut self) {
        let ctx = &self.ctx;
        let image = ctx.image;
        let mut targets: Vec<u32> = if ctx.absolute {
            if image.arch() == fd_image::Arch::X86 {
                image
                    .mappings()
                    .par_iter()
                    .filter(|m| !m.perm.executable() && m.file_size >= 4)
                    .flat_map_iter(|m| {
                        let bytes = image.bytes_from(m.va).unwrap_or(&[]);
                        let skew = (m.va.wrapping_neg() & 3) as usize;
                        bytes
                            .get(skew..)
                            .unwrap_or(&[])
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .filter_map(|word| ctx.space.code_rva(u64::from(u32::from_le_bytes(*word))))
                    })
                    .collect()
            } else {
                image
                    .mappings()
                    .par_iter()
                    .filter(|m| !m.perm.executable() && m.file_size >= 8)
                    .flat_map_iter(|m| {
                        let bytes = image.bytes_from(m.va).unwrap_or(&[]);
                        let skew = (m.va.wrapping_neg() & 7) as usize;
                        bytes
                            .get(skew..)
                            .unwrap_or(&[])
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .filter_map(|word| ctx.space.code_rva(u64::from_le_bytes(*word)))
                    })
                    .collect()
            }
        } else {
            image.pointer_slots().par_iter().filter_map(|slot| ctx.space.code_rva(slot.target)).collect()
        };
        targets.par_sort_unstable();
        targets.dedup();
        self.pointer_targets = targets;
    }

    fn address_taken(&self, rva: u32) -> bool {
        self.pointer_targets.binary_search(&rva).is_ok() || self.code_refs.contains(&rva)
    }

    // ---- exploration and consistency ---------------------------------------------------------

    /// Explores the dirty functions in parallel and records what they call.
    fn explore_dirty(&mut self) {
        let mut ids = std::mem::take(&mut self.dirty);
        let funcs = &self.funcs;
        ids.retain(|&id| funcs[id as usize].alive);
        ids.sort_unstable_by_key(|&id| funcs[id as usize].entry);
        ids.dedup();
        let ctx = &self.ctx;
        let t = fd_core::phase!("discover.explore (parallel part)");
        let results: Vec<FuncData> = ids
            .par_iter()
            .map_init(
                || Explorer::<I>::new(ctx),
                |explorer, &id| {
                    let func = &funcs[id as usize];
                    explorer.explore(func.entry, func.stage > 1)
                },
            )
            .collect();
        drop(t);
        let _t = fd_core::phase!("discover.explore (merge)");
        let mut called = Vec::new();
        let mut tail_targets = Vec::new();
        for (&id, data) in ids.iter().zip(results) {
            self.work.explorations += 1;
            self.work.instructions_decoded += u64::from(data.insns);
            called
                .extend(data.calls.iter().filter_map(|c| c.direct()).filter(|&t| self.ctx.space.is_code(t)));
            tail_targets.extend_from_slice(&data.tail_targets);
            self.code_refs.extend(data.refs.iter().copied());
            self.release(id);
            let func = &mut self.funcs[id as usize];
            func.data = data;
            func.explored = true;
            self.unclaimed.push(id);
            self.unchecked.push(id);
        }
        called.sort_unstable();
        called.dedup();
        for target in called {
            if self.ctx.entries.get(target) {
                // A direct call makes a weakly evidenced fragment a function.
                self.add_function(target, Source::CallTarget, Evidence::Strong);
            } else if self.stage > 1 && self.ctx.frozen.get(target) {
                self.work.interior_calls += 1;
            } else if !self.junk.get(target) || self.stage == 1 {
                self.add_function(target, Source::CallTarget, Evidence::Strong);
            }
        }
        // Code entered by a jump as a function is entered, where a linker places functions: a
        // function only tail-called (a leaf without an unwind record that nothing calls, MSVC's
        // destructors that unwind funclets jump to), not a fragment of the jumper (an entry of
        // weak evidence, a gap candidate, becomes `Hinted`). Not a part of a function, which
        // the jump structure decided already.
        tail_targets.sort_unstable();
        tail_targets.dedup();
        for target in tail_targets {
            if !self.ctx.parts.get(target) && !self.junk.get(target) {
                self.add_function(target, Source::TailTarget, Evidence::Hinted);
            }
        }
        self.weak_dirty = true;
        self.shared_dirty = true;
    }

    /// Takes the blocks of function `id` out of `owned` (before they change or go away).
    fn release(&mut self, id: u32) {
        let func = &mut self.funcs[id as usize];
        if std::mem::take(&mut func.claimed) {
            func.data.blocks.iter().for_each(|b| self.owned.release(b.start, b.end()));
        }
    }

    /// Brings the function set to a state where no pass has anything left to do.
    fn settle(&mut self) {
        let mut iterations = 0;
        loop {
            if !self.dirty.is_empty() {
                self.timed("discover.explore", Self::explore_dirty);
                continue;
            }
            iterations += 1;
            if iterations > MAX_SETTLE_ITERATIONS {
                self.diags.push(Diag {
                    code: DiagCode::SizeCutoff,
                    at: NONE,
                    what: "function boundaries did not settle: consistency passes stopped",
                });
                break;
            }
            if self.timed("discover.stale entries", Self::requeue_stale)
                || self.timed("discover.table entries", Self::drop_entries_in_tables)
                || self.timed("discover.merge fragments", Self::merge_weak)
                || self.timed("discover.shared code", Self::split_shared)
                || self.timed("discover.noreturn", Self::infer_noreturn)
            {
                continue;
            }
            break;
        }
    }

    fn live(&self) -> impl ParallelIterator<Item = (u32, &Func)> {
        self.funcs.par_iter().enumerate().filter(|(_, f)| f.alive && f.explored).map(|(i, f)| (i as u32, f))
    }

    /// An entry of weak evidence inside the bytes of a jump table whose bound another function
    /// proves is no function: MSVC places tables in `.text` after the code, and a chained unwind
    /// record of the function's last part can start on them (OpenTTD: two records whose
    /// "code" was a table of image-relative offsets).
    fn drop_entries_in_tables(&mut self) -> bool {
        let ctx = &self.ctx;
        let mut inside: Vec<u32> = self
            .live()
            .flat_map_iter(|(_, f)| {
                f.data.tables.iter().filter(|t| !t.truncated).flat_map(|t| t.extent).filter(|e| e.1 != 0)
            })
            .filter_map(|(va, len)| Some((ctx.space.code_rva(va)?, ctx.space.rva(va.checked_add(len)?)?)))
            .flat_map_iter(|(start, end)| {
                let mut found = Vec::new();
                let mut at = start;
                while let Some(entry) = ctx.entries.next_set(at, end) {
                    if !ctx.strong.get(entry) {
                        found.push(entry);
                    }
                    at = entry + 1;
                }
                found
            })
            .collect();
        if inside.is_empty() {
            return false;
        }
        inside.sort_unstable();
        inside.dedup();
        for entry in inside {
            let Some(&id) = self.by_entry.get(&entry) else { continue };
            if !self.funcs[id as usize].alive {
                continue;
            }
            self.release(id);
            self.funcs[id as usize].alive = false;
            self.ctx.entries.clear(entry);
            self.diags.push(Diag {
                code: DiagCode::FunctionBoundary,
                at: entry,
                what: "an entry inside a jump table that another function proves is no function",
            });
        }
        true
    }

    /// A function explored before one of the entries inside it was known is explored again: it
    /// now stops there.
    fn requeue_stale(&mut self) -> bool {
        let mut added = std::mem::take(&mut self.new_entries);
        if added.is_empty() {
            return false;
        }
        added.sort_unstable();
        let entries = &self.ctx.entries;
        let stale: Vec<u32> = self
            .live()
            .filter(|(_, f)| {
                // Cheap test first: a new entry within the function's address span.
                let (Some(first), Some(last)) = (f.data.blocks.first(), f.data.blocks.last()) else {
                    return false;
                };
                let next = added.partition_point(|&e| e < first.start);
                added.get(next).is_some_and(|&e| e < last.end())
                    && f.data.blocks.iter().any(|b| {
                        let from = if b.start == f.entry { b.start + 1 } else { b.start };
                        entries.any(from, b.end())
                    })
            })
            .map(|(id, _)| id)
            .collect();
        self.dirty.extend(&stale);
        !stale.is_empty()
    }

    /// Boundary rule for weak entries: a fragment that is never called, whose address is not
    /// taken, and that exactly one other function jumps to belongs to that function.
    fn merge_weak(&mut self) -> bool {
        if !std::mem::take(&mut self.weak_dirty)
            || (self.ctx.part_owner.is_empty()
                && !self.funcs.iter().any(|f| f.alive && f.evidence != Evidence::Strong))
        {
            return false;
        }
        #[derive(Clone, Copy)]
        struct Incoming {
            jumper: u32,
            /// Some reference is a jump or fall-in.
            direct: bool,
            /// Some reference is an entry of a jump table that is blocked by this fragment. The
            /// table's slots then explain why the fragment's address is stored in data.
            table: bool,
            /// Some jump or fall-in leaves with the stack not at the jumper's entry depth: the
            /// code it enters runs on the jumper's frame, it is no function entry.
            on_frame: bool,
        }
        let ctx = &self.ctx;
        // Every entry short of `Strong` may turn out to be a fragment; and a part merged into
        // one function that another one leaves for is reached from two functions.
        let wanted = |rva: u32| (ctx.entries.get(rva) && !ctx.strong.get(rva)) || ctx.parts.get(rva);
        // A part of a function that a chained unwind record names refers to the function's
        // other parts on that function's behalf: the unwind data says they are one function.
        let (funcs, by_entry, roots) = (&self.funcs, &self.by_entry, &self.chain_roots);
        let on_behalf_of = |id: u32, entry: u32| -> u32 {
            roots
                .get(&entry)
                .and_then(|root| by_entry.get(root))
                .filter(|&&root| funcs.get(root as usize).is_some_and(|f| f.alive))
                .copied()
                .unwrap_or(id)
        };
        // (target, function, by a jump rather than a blocked table, on the jumper's frame), in
        // function order.
        let references: Vec<(u32, u32, bool, bool)> = self
            .live()
            .flat_map_iter(|(id, func)| {
                let id = on_behalf_of(id, func.entry);
                let data = &func.data;
                let jumps = data
                    .exits
                    .iter()
                    .map(|&(target, depth)| (target, true, depth != 0 && depth != depth::UNKNOWN));
                let tables = data.blocked.iter().map(|&t| (t, false, false));
                jumps
                    .chain(tables)
                    .filter(|&(target, ..)| target != func.entry && wanted(target))
                    .map(move |(target, direct, on_frame)| (target, id, direct, on_frame))
            })
            .collect();
        // Such a part becomes a function again (as shared code); merging waits until the
        // functions that contain it have been explored again.
        let owner_id =
            |part: u32| ctx.part_owner.get(&part).and_then(|owner| self.by_entry.get(owner)).copied();
        let mut revived: Vec<u32> = references
            .iter()
            .filter(|r| ctx.parts.get(r.0) && !ctx.entries.get(r.0) && owner_id(r.0) != Some(r.1))
            .map(|r| r.0)
            .collect();
        if !revived.is_empty() {
            revived.sort_unstable();
            revived.dedup();
            for part in revived {
                self.add_function(part, Source::SharedTail, Evidence::Hinted);
                self.mark_shared(part);
            }
            return true;
        }
        let mut incoming: AddrMap<Incoming> = AddrMap::default();
        for (target, id, direct, on_frame) in references {
            let entry = incoming.entry(target).or_insert(Incoming {
                jumper: id,
                direct: false,
                table: false,
                on_frame: false,
            });
            entry.direct |= direct;
            entry.table |= !direct;
            entry.on_frame |= on_frame;
            if entry.jumper != id {
                entry.jumper = MANY;
            }
        }
        let merges = |id: usize, fragment: &Func| -> Option<u32> {
            if !fragment.alive || fragment.evidence == Evidence::Strong {
                return None;
            }
            let reference = incoming.get(&fragment.entry)?;
            // Code that releases a frame it did not allocate, or that its one jumper enters
            // with a frame on the stack, is no function entry whatever its unwind record says.
            let on_frame =
                !fragment.shared && (reference.on_frame || fragment.data.flags & flag::UNDERFLOW != 0);
            if fragment.evidence == Evidence::Hinted && !reference.table && !on_frame {
                return None;
            }
            let jumper = self.funcs.get(reference.jumper as usize)?;
            let ok = reference.jumper != id as u32
                && jumper.stage <= fragment.stage
                && (reference.table || !self.address_taken(fragment.entry));
            ok.then_some(reference.jumper)
        };
        let mut demote: Vec<(u32, u32)> = incoming
            .keys()
            .filter_map(|entry| self.by_entry.get(entry))
            .filter_map(|&id| Some((id, merges(id as usize, &self.funcs[id as usize])?)))
            .collect();
        demote.sort_unstable();
        // A jump table resolves only if every fragment it targets can be merged.
        let merged: AddrSet = demote.iter().map(|&(id, _)| self.funcs[id as usize].entry).collect();
        demote.retain(|&(id, jumper)| {
            let entry = self.funcs[id as usize].entry;
            let by_table_only = incoming.get(&entry).is_some_and(|r| !r.direct);
            !by_table_only || self.funcs[jumper as usize].data.blocked.iter().all(|t| merged.contains(t))
        });
        for &(id, jumper) in &demote {
            self.release(id);
            let owner = self.funcs[jumper as usize].entry;
            let fragment = &mut self.funcs[id as usize];
            fragment.alive = false;
            let entry = fragment.entry;
            self.ctx.entries.clear(entry);
            self.ctx.parts.set(entry);
            self.ctx.part_owner.insert(entry, owner);
            // It runs on its owner's frame: at a depth its unwind record may give, else unknown.
            self.ctx.entry_depth.entry(entry).or_insert(depth::UNKNOWN);
            self.dirty.push(jumper);
            self.work.merged_fragments += 1;
        }
        !demote.is_empty()
    }

    fn mark_shared(&mut self, entry: u32) {
        if let Some(&id) = self.by_entry.get(&entry) {
            self.funcs[id as usize].shared = true;
        }
    }

    /// Marks the bytes of every function from scratch; returns the bytes two functions cover.
    fn claim_all(&mut self) -> AtomicBits {
        self.owned = AtomicBits::new(&self.ctx.space);
        let twice = AtomicBits::new(&self.ctx.space);
        let owned = &self.owned;
        self.funcs.par_iter_mut().filter(|f| f.alive && f.explored).for_each(|f| {
            f.claimed = true;
            f.data.blocks.iter().for_each(|b| owned.claim(b.start, b.end(), &twice));
        });
        self.unclaimed.clear();
        self.owned_complete = true;
        twice
    }

    /// The bytes owned by functions, as a bitmap.
    fn owned_bytes(&mut self) -> Bits {
        if !self.owned_complete || self.owned_inexact || !self.unclaimed.is_empty() {
            self.claim_all();
        }
        self.owned.to_bits()
    }

    /// Ownership rule: code that two functions reach becomes a function of its own. Its entries
    /// ("heads") are the addresses where a function's own code enters the shared bytes: by a
    /// jump from an instruction that is not shared, or by running straight into them.
    fn split_shared(&mut self) -> bool {
        if !std::mem::take(&mut self.shared_dirty) {
            return false;
        }
        let twice = if self.owned_complete && !self.owned_inexact {
            // Only the functions explored since the last check can have brought new overlaps,
            // and the bytes they claim a second time are all the shared bytes: the functions
            // claimed before them were disjoint.
            let mut ids = std::mem::take(&mut self.unclaimed);
            ids.sort_unstable();
            ids.dedup();
            let twice = AtomicBits::new(&self.ctx.space);
            let owned = &self.owned;
            let funcs = &self.funcs;
            ids.par_iter().map(|&id| &funcs[id as usize]).filter(|f| f.alive && !f.claimed).for_each(|f| {
                f.data.blocks.iter().for_each(|b| owned.claim(b.start, b.end(), &twice));
            });
            for &id in &ids {
                let func = &mut self.funcs[id as usize];
                func.claimed = func.alive;
            }
            twice
        } else {
            self.claim_all()
        };
        if !twice.overlapped() {
            return false;
        }
        let twice = twice.to_bits();
        let ctx = &self.ctx;
        let sharers: Vec<(u32, Vec<u32>)> = self
            .live()
            .filter(|(_, f)| !f.overlap && f.data.blocks.iter().any(|b| twice.any(b.start, b.end())))
            .map(|(id, f)| (id, shared_heads(f, &twice)))
            .collect();
        let mut heads: Vec<u32> = sharers.iter().flat_map(|(_, heads)| heads.iter().copied()).collect();
        heads.sort_unstable();
        heads.dedup();
        // A head must be an instruction boundary for every function that contains it. Where two
        // functions decode the same bytes at different boundaries nothing can be reconciled:
        // they are flagged and left as they are.
        let misaligned: Vec<u32> = sharers
            .par_iter()
            .filter(|(id, _)| {
                self.funcs[*id as usize].data.blocks.iter().any(|block| {
                    let first = heads.partition_point(|&h| h <= block.start);
                    heads[first..]
                        .iter()
                        .take_while(|&&h| h < block.end())
                        .any(|&h| !is_boundary::<I>(ctx, block.start, h))
                })
            })
            .map(|(id, _)| *id)
            .collect();
        let mut vetoed = Bits::new(&ctx.space);
        for &id in &misaligned {
            let func = &mut self.funcs[id as usize];
            func.overlap = true;
            func.data.blocks.iter().for_each(|b| vetoed.set_range(b.start, b.end()));
            self.owned_inexact = true;
            self.diags.push(Diag {
                code: DiagCode::FunctionBoundary,
                at: func.entry,
                what: "instructions overlap those of another function at different boundaries",
            });
        }
        heads.retain(|&h| !vetoed.get(h));
        if heads.is_empty() {
            return false;
        }
        for head in heads {
            // Not `Weak`: a head that later has one function jumping to it (because another
            // one runs into it after a conditional jump, which leaves no reference) would be
            // merged back, and the same code would be shared again.
            self.add_function(head, Source::SharedTail, Evidence::Hinted);
            self.mark_shared(head);
            // Shared code may run on the frames of the functions that reach it.
            let at = self.entry_depth_outside_records(head);
            self.ctx.entry_depth.entry(head).or_insert(at);
        }
        self.dirty.extend(sharers.iter().map(|(id, _)| *id).filter(|id| !misaligned.contains(id)));
        true
    }

    // ---- noreturn ----------------------------------------------------------------------------

    /// Proves functions noreturn to a fixpoint and queues the callers whose graphs still
    /// continue after a call to one of them.
    fn infer_noreturn(&mut self) -> bool {
        let mut candidates = std::mem::take(&mut self.unchecked);
        candidates.sort_unstable();
        candidates.dedup();
        let mut proven: Vec<u32> = Vec::new();
        // (callee entry, calling or jumping function), sorted; built when first needed.
        let mut reached_from: Option<Vec<(u32, u32)>> = None;
        loop {
            let ctx = &self.ctx;
            let funcs = &self.funcs;
            let (handlers, unreliable) = (&self.handler_ranges, self.unwind_unreliable);
            let round: Vec<u32> = candidates
                .par_iter()
                .map(|&id| &funcs[id as usize])
                .filter(|f| f.alive && f.explored && !ctx.noreturn.contains(&f.entry))
                .filter(|f| !may_return(f, ctx) && !unwinder_may_enter(f, handlers, unreliable))
                .map(|f| f.entry)
                .collect();
            if round.is_empty() {
                break;
            }
            self.ctx.noreturn.extend(round.iter().copied());
            let index = reached_from.get_or_insert_with(|| {
                let mut pairs: Vec<(u32, u32)> = self
                    .live()
                    .flat_map_iter(|(id, f)| {
                        let calls = f.data.calls.iter().filter_map(|c| c.direct());
                        let exits = f.data.exits.iter().map(|e| e.0);
                        calls.chain(exits).map(move |target| (target, id))
                    })
                    .collect();
                pairs.par_sort_unstable();
                pairs.dedup();
                pairs
            });
            // Only functions that reach a newly proven one can change.
            candidates.clear();
            for &entry in &round {
                let from = index.partition_point(|p| p.0 < entry);
                candidates.extend(index[from..].iter().take_while(|p| p.0 == entry).map(|p| p.1));
            }
            candidates.sort_unstable();
            candidates.dedup();
            proven.extend(round);
        }
        let Some(index) = reached_from else { return false };
        let mut callers = Vec::new();
        for &entry in &proven {
            let from = index.partition_point(|p| p.0 < entry);
            callers.extend(index[from..].iter().take_while(|p| p.0 == entry).map(|p| p.1));
        }
        callers.sort_unstable();
        callers.dedup();
        let proven: AddrSet = proven.into_iter().collect();
        let funcs = &self.funcs;
        let affected: Vec<u32> = callers
            .into_par_iter()
            .filter(|&id| {
                let f = &funcs[id as usize];
                (0..f.data.blocks.len()).any(|index| {
                    let calls = f.data.calls_of(index);
                    let ends = f.data.blocks[index].kind() == Kind::NoReturnCall;
                    let checked = if ends { &calls[..calls.len().saturating_sub(1)] } else { calls };
                    checked.iter().filter_map(|c| c.direct()).any(|t| proven.contains(&t))
                })
            })
            .collect();
        self.dirty.extend(&affected);
        !affected.is_empty()
    }

    // ---- lower-confidence stages --------------------------------------------------------------

    /// Freezes the bytes of every current function and turns recovered jump tables that lie in
    /// executable memory into data ranges.
    fn freeze(&mut self) {
        self.ctx.frozen = self.owned_bytes();
        let ends: Vec<u32> = self
            .live()
            .flat_map_iter(|(_, f)| {
                f.data.blocks.iter().filter(|b| b.kind() == Kind::NoReturnCall).map(|b| b.end())
            })
            .collect();
        let mut noreturn_ends = Bits::new(&self.ctx.space);
        ends.into_iter().for_each(|end| noreturn_ends.set(end));
        self.noreturn_ends = noreturn_ends;
        let ctx = &self.ctx;
        let mut data = ctx.data.clone();
        for func in self.funcs.iter().filter(|f| f.alive) {
            for &(va, bytes) in func.data.tables.iter().flat_map(|t| &t.extent).filter(|e| e.1 != 0) {
                let start = ctx.space.rva(va);
                let end = va.checked_add(bytes).and_then(|end| ctx.space.rva(end));
                if let (Some(start), Some(end)) = (start, end)
                    && ctx.space.is_code(start)
                {
                    data.push((start, end));
                }
            }
        }
        normalize_ranges(&mut data);
        self.ctx.data = data;
    }

    /// The stack depth at an entry that nothing but its code evidences. Unknown, except in a PE
    /// image with `.pdata` for an address outside every unwind range: the Win64 unwinder takes
    /// such code to be a leaf, with the return address at `[rsp]` and every nonvolatile register
    /// untouched (code that ran there with a frame on the stack could not be unwound through, and
    /// the ABI requires a function table entry for every function that allocates stack, saves a
    /// register or calls), so it is entered at depth 0.
    fn entry_depth_outside_records(&self, rva: u32) -> i32 {
        if self.leaf_unwinding && range_containing(&self.hint_ranges, rva).is_none() {
            0
        } else {
            depth::UNKNOWN
        }
    }

    /// In an image without relocations any data word may look like a code address; ask for a
    /// sign that a function starts there.
    fn plausible_start(&self, rva: u32) -> bool {
        let ctx = &self.ctx;
        if !ctx.absolute || rva.is_multiple_of(16) {
            return true;
        }
        let Some(before) = rva.checked_sub(1).filter(|&b| ctx.space.is_code(b)) else { return true };
        let byte = ctx.space.bytes_from(before).and_then(|b| b.first().copied());
        ctx.frozen.get(before) || matches!(byte, Some(0xCC | 0x90 | 0xC3 | 0x00))
    }

    /// Validates `candidates` (sorted) by exploring each against the frozen state; returns the
    /// ones that decode cleanly.
    fn validate(&mut self, candidates: &[u32]) -> Vec<u32> {
        let ctx = &self.ctx;
        let verdicts: Vec<(bool, u32)> = candidates
            .par_iter()
            .map_init(
                || Explorer::<I>::new(ctx),
                |explorer, &rva| {
                    let clean = explorer.looks_like_code(rva, CANDIDATE_BUDGET);
                    (clean, explorer.decoded())
                },
            )
            .collect();
        let mut accepted = Vec::new();
        for (&rva, (clean, insns)) in candidates.iter().zip(verdicts) {
            self.work.explorations += 1;
            self.work.instructions_decoded += u64::from(insns);
            if clean {
                accepted.push(rva);
            } else {
                self.junk.set(rva);
                self.work.rejected_candidates += 1;
            }
        }
        accepted
    }

    /// Stage 2: addresses stored in data or materialised by code become functions when they
    /// are unclaimed and decode cleanly.
    fn pointer_stage(&mut self) {
        for _ in 0..MAX_CANDIDATE_ROUNDS {
            self.timed("discover.freeze", Self::freeze);
            let ctx = &self.ctx;
            let open = |rva: &u32| {
                ctx.space.is_code(*rva)
                    && !ctx.frozen.get(*rva)
                    && !ctx.entries.get(*rva)
                    && !self.junk.get(*rva)
            };
            let mut candidates: Vec<u32> =
                self.pointer_targets.iter().chain(self.code_refs.iter()).copied().filter(open).collect();
            candidates.sort_unstable();
            candidates.dedup();
            candidates.retain(|&rva| {
                ctx.data_boundary(rva, rva + 1).is_none()
                    && range_containing(&self.hint_ranges, rva).is_none()
                    && self.plausible_start(rva)
                    && ctx.space.bytes_from(rva).is_some_and(|bytes| {
                        I::padding_len(bytes) == 0
                            || (I::is_hotpatch_nop(bytes)
                                && ctx.follows_function_fill::<I>(rva)
                                && !ctx.frozen.get(rva - 1))
                    })
            });
            let accepted = self.timed("discover.pointer candidates", |d| d.validate(&candidates));
            if accepted.is_empty() {
                break;
            }
            for rva in accepted {
                let source = if self.pointer_targets.binary_search(&rva).is_ok() {
                    Source::Pointer
                } else {
                    Source::CodeRef
                };
                self.add_function(rva, source, Evidence::Weak);
                // A stored address is not always entered by a call (the targets of a label
                // array run on the frame of the code that jumps to them).
                let at = self.entry_depth_outside_records(rva);
                self.ctx.entry_depth.insert(rva, at);
            }
            self.settle();
        }
    }

    /// The maximal runs of executable bytes no function owns, outside linker stub sections.
    fn gaps(&self) -> Vec<(u32, u32)> {
        let frozen = &self.ctx.frozen;
        let mut gaps = Vec::new();
        for range in &self.ctx.space.ranges {
            let mut from = range.rva;
            while let Some(start) = frozen.next_clear(from, range.end()) {
                let end = frozen.next_set(start, range.end()).unwrap_or(range.end());
                // Cut the stub ranges out of [start, end).
                let mut at = start;
                let first = self.stub_ranges.partition_point(|r| r.1 <= start);
                for &(stub_start, stub_end) in self.stub_ranges[first..].iter().take_while(|r| r.0 < end) {
                    if stub_start > at {
                        gaps.push((at, stub_start));
                    }
                    at = at.max(stub_end);
                }
                if at < end {
                    gaps.push((at, end));
                }
                from = end;
            }
        }
        gaps
    }

    /// Stage 3: unclaimed executable bytes that are not padding and decode cleanly.
    fn gap_stage(&mut self) {
        for _ in 0..MAX_CANDIDATE_ROUNDS {
            self.timed("discover.freeze", Self::freeze);
            let scan_start = Instant::now();
            let gaps = self.gaps();
            let ctx = &self.ctx;
            let marks = GapMarks {
                junk: &self.junk,
                dead: &self.dead,
                noreturn_ends: &self.noreturn_ends,
                hint_ranges: &self.hint_ranges,
            };
            let found: Vec<GapScan> = gaps
                .par_iter()
                .map_init(|| Explorer::<I>::new(ctx), |explorer, &gap| scan_gap(explorer, ctx, &marks, gap))
                .collect();
            let mut accepted = Vec::new();
            for scan in found {
                self.work.explorations += scan.explorations;
                self.work.instructions_decoded += scan.decoded;
                self.work.rejected_candidates += scan.rejected.len() as u64;
                for (start, end) in scan.rejected {
                    self.junk.set_range(start, end);
                }
                for (start, end) in scan.dead {
                    self.dead.set_range(start, end);
                }
                accepted.extend(scan.accepted);
            }
            self.timings.add("discover.gap scan", scan_start.elapsed().as_secs_f64());
            if accepted.is_empty() {
                break;
            }
            for rva in accepted {
                self.add_function(rva, Source::GapScan, Evidence::Weak);
                // Nothing says how such code is entered.
                let at = self.entry_depth_outside_records(rva);
                self.ctx.entry_depth.insert(rva, at);
            }
            self.settle();
        }
    }

    /// Coverage of the executable bytes by the final function set: `[in functions, padding,
    /// data, unreached inside known function ranges, unreachable after noreturn calls,
    /// unexplained]`. Unclaimed bytes of linker stub sections are in none of them.
    pub fn coverage(&mut self) -> [u64; 6] {
        self.freeze();
        let ctx = &self.ctx;
        let in_functions = ctx.frozen.count();
        let gaps = self.gaps();
        let (dead_bits, hint_ranges) = (&self.dead, &self.hint_ranges);
        let counts = gaps
            .par_iter()
            .map(|&(start, end)| {
                // padding, data, unreached, dead, other
                let mut counts = [0u64; 5];
                let mut at = start;
                while at < end {
                    if let Some(range) = range_containing(&ctx.data, at) {
                        let stop = range.1.min(end);
                        counts[1] += u64::from(stop - at);
                        at = stop;
                        continue;
                    }
                    let bytes = ctx.space.bytes_from(at).unwrap_or(&[]);
                    let bytes = bytes.get(..(end - at) as usize).unwrap_or(bytes);
                    let padding = I::padding_len(bytes) as u32;
                    if padding > 0 {
                        counts[0] += u64::from(padding);
                        at += padding;
                        continue;
                    }
                    // One instruction (or one undecodable byte) at a time.
                    let len = match I::cursor(bytes, ctx.space.va(at)).step() {
                        step if step.flow == Flow::Invalid => 1,
                        step => step.len,
                    };
                    let kind = if range_containing(hint_ranges, at).is_some() {
                        2
                    } else if dead_bits.get(at) {
                        3
                    } else {
                        4
                    };
                    counts[kind] += u64::from(len);
                    at += len;
                }
                counts
            })
            .reduce(|| [0; 5], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        [in_functions, counts[0], counts[1], counts[2], counts[3], counts[4]]
    }
}

/// Whether the exception unwinder may enter `func` at a landing pad: some of its code lies in a
/// range whose unwind record names a handler, or the unwind tables could not be read and the
/// function makes calls. Paths from the entry then say nothing about whether it returns.
fn unwinder_may_enter(func: &Func, handlers: &[(u32, u32)], unreliable: bool) -> bool {
    if unreliable && !func.data.calls.is_empty() {
        return true;
    }
    func.data.blocks.iter().any(|b| {
        let index = handlers.partition_point(|r| r.1 <= b.start);
        handlers.get(index).is_some_and(|r| r.0 < b.end())
    })
}

/// The addresses where `func` enters bytes that another function covers too (`twice`).
fn shared_heads(func: &Func, twice: &Bits) -> Vec<u32> {
    let data = &func.data;
    let mut heads = Vec::new();
    let mut enter = |target: u32| {
        if target != func.entry && twice.get(target) {
            heads.push(target);
        }
    };
    for block in &data.blocks {
        // Straight-line entry: a shared stretch that begins inside the block.
        let mut from = block.start;
        while let Some(start) = twice.next_set(from, block.end()) {
            if start > block.start && !twice.get(start - 1) {
                enter(start);
            }
            from = twice.next_clear(start, block.end()).unwrap_or(block.end());
        }
        // Entry by a control transfer from an instruction that is not shared.
        if twice.get(block.end() - 1) {
            continue;
        }
        match block.kind() {
            Kind::Fallthrough | Kind::CondTail => enter(block.end()),
            Kind::Jump | Kind::CondFallOut => enter(block.payload),
            Kind::CondJump => {
                enter(block.payload);
                enter(block.end());
            }
            Kind::Switch => data.table_targets_of(block.payload).iter().for_each(|&t| enter(t)),
            _ => {}
        }
    }
    heads
}

/// Whether decoding from `start` reaches `target` exactly.
fn is_boundary<I: Isa>(ctx: &Ctx<'_>, start: u32, target: u32) -> bool {
    let Some(bytes) = ctx.space.bytes_from(start) else { return false };
    let mut cursor = I::cursor(bytes, ctx.space.va(start));
    let mut at = start;
    while at < target {
        match cursor.step() {
            step if step.flow == Flow::Invalid => return false,
            step => at += step.len,
        }
    }
    at == target
}

/// Whether some path from the entry of `func` may return to its caller, taking calls of
/// functions already known not to return (and of the function itself) as ends of their paths.
fn may_return(func: &Func, ctx: &Ctx<'_>) -> bool {
    let data = &func.data;
    let never = |target: u32| target == func.entry || ctx.noreturn.contains(&target);
    let Some(entry) = data.block_at(func.entry) else { return true };
    let mut seen = vec![false; data.blocks.len()];
    let mut work = vec![entry];
    seen[entry] = true;
    while let Some(index) = work.pop() {
        let block = &data.blocks[index];
        let cut = block.kind() == Kind::NoReturnCall
            || data.calls_of(index).iter().any(|c| match (c.direct(), c.import()) {
                (Some(target), _) => never(target),
                (_, Some(import)) => ctx.imports.is_noreturn(import),
                _ => false,
            });
        if cut {
            continue;
        }
        let mut follow = |target: u32| {
            if let Some(next) = data.block_at(target)
                && !std::mem::replace(&mut seen[next], true)
            {
                work.push(next);
            }
        };
        match block.kind() {
            Kind::Return | Kind::IndirectJump | Kind::Invalid | Kind::Unknown | Kind::TrapBreak => {
                return true;
            }
            Kind::TrapUndefined | Kind::NoReturnCall => {}
            Kind::TailCall | Kind::FallInto => {
                let ends = match block.payload {
                    NONE => false,
                    tagged if tagged & IMPORT_TAG != 0 => {
                        ctx.imports.is_noreturn(tagged & !IMPORT_TAG)
                            || data
                                .noreturn_tails
                                .iter()
                                .any(|&jump| block.start <= jump && jump < block.end())
                    }
                    target => never(target),
                };
                if !ends {
                    return true;
                }
            }
            Kind::CondTail => {
                if !never(block.payload) {
                    return true;
                }
                follow(block.end());
            }
            Kind::CondFallOut => {
                if !never(block.end()) {
                    return true;
                }
                follow(block.payload);
            }
            Kind::CondOut => {
                if !never(block.payload) || !never(block.end()) {
                    return true;
                }
            }
            Kind::Fallthrough => follow(block.end()),
            Kind::Jump => follow(block.payload),
            Kind::CondJump => {
                follow(block.payload);
                follow(block.end());
            }
            Kind::Switch => data.table_targets_of(block.payload).iter().for_each(|&t| follow(t)),
        }
    }
    false
}

/// What the gap scan knows about unclaimed bytes from earlier rounds.
struct GapMarks<'m> {
    junk: &'m Bits,
    dead: &'m Bits,
    noreturn_ends: &'m Bits,
    hint_ranges: &'m [(u32, u32)],
}

/// The range of the sorted, disjoint `ranges` that contains `rva`.
fn range_containing(ranges: &[(u32, u32)], rva: u32) -> Option<(u32, u32)> {
    ranges.get(ranges.partition_point(|r| r.1 <= rva)).copied().filter(|r| r.0 <= rva)
}

struct GapScan {
    accepted: Vec<u32>,
    rejected: Vec<(u32, u32)>,
    /// Clean code right after a call that does not return.
    dead: Vec<(u32, u32)>,
    explorations: u64,
    decoded: u64,
}

/// Walks one gap from its start: padding is skipped; the first other byte is a function
/// candidate; after an accepted candidate the walk continues behind its code.
fn scan_gap<I: Isa>(
    explorer: &mut Explorer<'_, '_, I>,
    ctx: &Ctx<'_>,
    marks: &GapMarks<'_>,
    gap: (u32, u32),
) -> GapScan {
    let mut out =
        GapScan { accepted: Vec::new(), rejected: Vec::new(), dead: Vec::new(), explorations: 0, decoded: 0 };
    // Blocks of the functions accepted in this gap: start -> end.
    let mut local: BTreeMap<u32, u32> = BTreeMap::new();
    explorer.overlay_reset();
    let mut at = gap.0;
    while at < gap.1 {
        if let Some((_, &end)) = local.range(..=at).next_back().filter(|(_, end)| **end > at) {
            at = end;
            continue;
        }
        let skip = range_containing(&ctx.data, at).or_else(|| range_containing(marks.hint_ranges, at));
        if let Some(range) = skip {
            at = range.1;
            continue;
        }
        if marks.junk.get(at) || marks.dead.get(at) {
            at += 1;
            continue;
        }
        let Some(bytes) = ctx.space.bytes_from(at) else { break };
        let bytes = bytes.get(..(gap.1 - at) as usize).unwrap_or(bytes);
        let padding = I::padding_len(bytes);
        // The fill in front of a hot-patch start is padding of this gap, not a byte of the code
        // before it.
        if padding > 0 && !(at > gap.0 && I::is_hotpatch_nop(bytes) && ctx.follows_function_fill::<I>(at)) {
            at += padding as u32;
            continue;
        }
        let probe = explorer.probe(at);
        out.explorations += 1;
        out.decoded += u64::from(explorer.decoded());
        match probe {
            Ok(data) => {
                // Code that only a returning call could have reached, after a call that does
                // not return, is unreachable: it bounds later candidates but is no function.
                let dead = marks.noreturn_ends.get(at);
                for block in &data.blocks {
                    local.insert(block.start, block.end());
                    if dead {
                        out.dead.push((block.start, block.end()));
                    }
                }
                if !dead {
                    out.accepted.push(at);
                }
                explorer.overlay_claim(&data);
            }
            Err(skip) => {
                let skip = skip.clamp(at + 1, gap.1);
                out.rejected.push((at, skip));
                at = skip;
            }
        }
    }
    out
}

/// `foo.cold`, `foo.cold.3`: gcc's name for the unlikely part it split off `foo`.
pub(crate) fn is_cold_name(name: &str) -> bool {
    let Some(at) = name.rfind(".cold") else { return false };
    match name[at + 5..].strip_prefix('.') {
        Some(digits) => !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()),
        None => name.len() == at + 5,
    }
}

#[cfg(test)]
mod tests {
    use super::is_cold_name;

    #[test]
    fn cold_names() {
        assert!(is_cold_name("sqlite3VdbeExec.cold"));
        assert!(is_cold_name("foo.cold.12"));
        assert!(is_cold_name("foo.isra.0.cold"));
        assert!(!is_cold_name("foo.cold.x"));
        assert!(!is_cold_name("foo.coldness"));
        assert!(!is_cold_name("cold"));
        assert!(!is_cold_name("foo.part.0"));
    }
}
