//! The fixpoint over the summaries of a tail cycle's members (INTERFACE.md section 2, "Tail
//! cycles"): the members of a unit that tail-call each other are processed in rounds, each
//! round with the summaries the previous one computed for the others, from
//! [`bottom_summary`] up, until a round changes no sound set; then once more for good with
//! those summaries. A member none of whose tail callees in the cycle changed in the last round
//! would compute the same again: a round carries its summary over instead of processing it.
//! After [`MAX_ROUNDS`] rounds without a fixpoint the final pass takes [`opaque_summary`] for
//! every member instead (sound whatever the members do).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use fd_analysis::interface::{Summary, bottom_summary};
use fd_discover::{FuncId, Program};

use crate::schedule::{Pass, Schedule};
use crate::stats::Stage;

/// Rounds after which a tail cycle without a fixpoint is given up (measured: INTERFACE.md).
pub(crate) const MAX_ROUNDS: u32 = 32;

/// What the members of a tail cycle assume about each other's summaries in one pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Assume {
    /// Round 1: [`bottom_summary`].
    Bottom,
    /// The summaries the previous round stored at this parity.
    Round(u8),
    /// [`fd_analysis::interface::opaque_summary`]: no fixpoint within [`MAX_ROUNDS`].
    Opaque,
}

const UNSETTLED: u8 = 0;
const OPAQUE: u8 = 3;

/// The round results of the members of every tail cycle of a schedule.
pub(crate) struct Rounds {
    /// Per function: its index in `cells` when it is a member of a tail cycle.
    slot: Vec<u32>,
    /// Per member: its summary of the last two rounds, by round parity.
    cells: Vec<[Mutex<Summary>; 2]>,
    /// Per member: the stage times of its rounds, added to its final pass's.
    nanos: Vec<Mutex<[u64; Stage::COUNT]>>,
    /// Per member: the next round must process it (a tail callee in its cycle changed).
    dirty: Vec<AtomicBool>,
    /// Per unit: how its final pass assumes (`UNSETTLED`, `1 + parity`, `OPAQUE`).
    outcome: Vec<AtomicU8>,
    stats: RoundCounters,
}

/// What the fixpoints of a run did.
#[derive(Default)]
struct RoundCounters {
    cycles: AtomicU64,
    members: AtomicU64,
    rounds: AtomicU64,
    max_rounds: AtomicU64,
    passes: AtomicU64,
    unconverged: AtomicU64,
}

/// [`Rounds`]' counters, for `RunStats`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct FixpointStats {
    /// Tail cycles and their members.
    pub cycles: u64,
    pub members: u64,
    /// Rounds run, over all cycles, and the most one cycle needed.
    pub rounds: u64,
    pub max_rounds: u64,
    /// Functions processed in rounds (a member whose tail callees did not change is carried
    /// over, not processed).
    pub passes: u64,
    /// Cycles that reached [`MAX_ROUNDS`] without a fixpoint (final pass with the opaque
    /// summary).
    pub unconverged: u64,
}

impl Rounds {
    pub(crate) fn new(schedule: &Schedule, program: &Program) -> Rounds {
        let mut slot = vec![u32::MAX; program.num_functions()];
        let mut cells = Vec::new();
        let mut nanos = Vec::new();
        let mut dirty = Vec::new();
        for u in 0..schedule.num_units() as u32 {
            if !schedule.is_tail_cycle(u) {
                continue;
            }
            for &member in schedule.unit_members(u) {
                slot[member.index()] = cells.len() as u32;
                cells.push([Mutex::new(Summary::default()), Mutex::new(Summary::default())]);
                nanos.push(Mutex::new([0; Stage::COUNT]));
                dirty.push(AtomicBool::new(true));
            }
        }
        let outcome = (0..schedule.num_units()).map(|_| AtomicU8::new(UNSETTLED)).collect();
        Rounds { slot, cells, nanos, dirty, outcome, stats: RoundCounters::default() }
    }

    /// What `f`'s pass assumes about the other members of its tail cycle.
    pub(crate) fn assume(&self, schedule: &Schedule, f: FuncId, pass: Pass) -> Assume {
        match pass {
            Pass::Round(1) => Assume::Bottom,
            Pass::Round(round) => Assume::Round(((round - 1) % 2) as u8),
            Pass::Final => {
                let outcome = schedule
                    .unit_of(f)
                    .and_then(|u| self.outcome.get(u as usize))
                    .map_or(OPAQUE, |o| o.load(Ordering::Acquire));
                match outcome {
                    1 | 2 => Assume::Round(outcome - 1),
                    _ => Assume::Opaque,
                }
            }
        }
    }

    /// The summary member `g` computed in the round stored at `parity`; `None` when `g` is no
    /// member of a tail cycle.
    pub(crate) fn get(&self, g: FuncId, parity: u8) -> Option<Summary> {
        let cell = self.cells.get(*self.slot.get(g.index())? as usize)?;
        let guard = cell[usize::from(parity & 1)].lock().unwrap_or_else(|e| e.into_inner());
        Some(*guard)
    }

    /// Stores what `f` computed in round `round`.
    pub(crate) fn store(&self, f: FuncId, round: u32, summary: Summary) {
        let Some(cell) = self.slot.get(f.index()).and_then(|&s| self.cells.get(s as usize)) else { return };
        *cell[(round % 2) as usize].lock().unwrap_or_else(|e| e.into_inner()) = summary;
    }

    /// Whether round `round` must process `f`; when not, carries its summary of the previous
    /// round over (it would compute the same: nothing it assumes changed).
    pub(crate) fn needs(&self, f: FuncId, round: u32) -> bool {
        let Some(&s) = self.slot.get(f.index()) else { return true };
        if self.dirty.get(s as usize).is_none_or(|d| d.load(Ordering::Acquire)) {
            self.stats.passes.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if let Some(previous) = self.get(f, ((round - 1) % 2) as u8) {
            self.store(f, round, previous);
        }
        false
    }

    /// Adds the stage times of a round of `f`.
    pub(crate) fn add_nanos(&self, f: FuncId, add: &[u64; Stage::COUNT]) {
        let Some(cell) = self.slot.get(f.index()).and_then(|&s| self.nanos.get(s as usize)) else { return };
        let mut nanos = cell.lock().unwrap_or_else(|e| e.into_inner());
        for (total, &n) in nanos.iter_mut().zip(add) {
            *total += n;
        }
    }

    /// The stage times of the rounds of `f` (zero for a function that had none).
    pub(crate) fn nanos(&self, f: FuncId) -> [u64; Stage::COUNT] {
        self.slot
            .get(f.index())
            .and_then(|&s| self.nanos.get(s as usize))
            .map_or([0; Stage::COUNT], |cell| *cell.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// After round `round` of the tail cycle `u`: whether another round is wanted. Decides how
    /// the final pass assumes: the last round's summaries when it changed no sound set (a
    /// fixpoint), the opaque summary when [`MAX_ROUNDS`] are done without one.
    pub(crate) fn settle(&self, schedule: &Schedule, program: &Program, u: u32, round: u32) -> bool {
        let members = schedule.unit_members(u);
        let parity = (round % 2) as u8;
        let changed = |f: FuncId| {
            let now = self.get(f, parity).unwrap_or_default();
            let before = if round == 1 {
                bottom_summary(program.function(f).is_noreturn())
            } else {
                self.get(f, 1 - parity).unwrap_or_default()
            };
            !same_sound_sets(&now, &before)
        };
        let mut stable = true;
        for &f in members {
            // `f` assumes the summaries of its tail callees in the unit.
            let callee_changed = program
                .callees(f)
                .iter()
                .filter(|e| e.is_tail() && schedule.unit_of(e.function()) == Some(u))
                .any(|e| changed(e.function()));
            stable &= !changed(f);
            if let Some(d) = self.slot.get(f.index()).and_then(|&s| self.dirty.get(s as usize)) {
                d.store(callee_changed, Ordering::Release);
            }
        }
        let again = !stable && round < MAX_ROUNDS;
        if !again {
            let outcome = if stable { 1 + parity } else { OPAQUE };
            if let Some(o) = self.outcome.get(u as usize) {
                o.store(outcome, Ordering::Release);
            }
            let s = &self.stats;
            s.cycles.fetch_add(1, Ordering::Relaxed);
            s.members.fetch_add(members.len() as u64, Ordering::Relaxed);
            s.rounds.fetch_add(u64::from(round), Ordering::Relaxed);
            s.max_rounds.fetch_max(u64::from(round), Ordering::Relaxed);
            s.unconverged.fetch_add(u64::from(!stable), Ordering::Relaxed);
        }
        again
    }

    pub(crate) fn stats(&self) -> FixpointStats {
        let s = &self.stats;
        FixpointStats {
            cycles: s.cycles.load(Ordering::Relaxed),
            members: s.members.load(Ordering::Relaxed),
            rounds: s.rounds.load(Ordering::Relaxed),
            max_rounds: s.max_rounds.load(Ordering::Relaxed),
            passes: s.passes.load(Ordering::Relaxed),
            unconverged: s.unconverged.load(Ordering::Relaxed),
        }
    }
}

/// The two summaries agree on every fact a caller's lifting and summary depend on.
fn same_sound_sets(a: &Summary, b: &Summary) -> bool {
    a.known == b.known
        && a.reads == b.reads
        && a.writes == b.writes
        && a.clobbers == b.clobbers
        && a.noreturn == b.noreturn
        && a.read_widths == b.read_widths
}

/// The calls inside call-graph components against premise P1 (ARCHITECTURE.md: a direct callee in
/// the caller's own component reads only the argument registers and preserves the callee-saved
/// ones; such calls are lifted with the ABI's defaults). Measured once every summary is known.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct RecursionStats {
    /// Direct calls (call-graph edges) from a function to another member of its component.
    pub calls: u64,
    /// Calls of a callee whose summary reads a volatile register beyond the argument registers
    /// (and `al` on System V), and one whose summary reads a callee-saved register. Both are
    /// what the summary over-approximates (upper vector bits a partial write keeps, the save of
    /// a callee-saved register kept in memory, everything an unresolved jump's continuation
    /// may read) as well as what a custom convention would pass.
    pub reads_volatile: u64,
    pub reads_saved: u64,
    /// Calls of a callee whose summary does not prove a callee-saved register preserved.
    pub saved_unproven: u64,
}

/// [`RecursionStats`] of a run.
pub(crate) fn recursive_calls(
    session: &crate::session::Session,
    schedule: &Schedule,
    summaries: &[std::sync::OnceLock<Summary>],
) -> RecursionStats {
    let program = session.program();
    let abi = session.abi();
    let mut allowed = fd_ir::RegSet::from_regs(abi.int_args).union(fd_ir::RegSet::from_regs(abi.vec_args));
    if !abi.args_share_positions && session.image().arch() == fd_image::Arch::X86_64 {
        allowed.insert(fd_x86::regs::RAX);
    }
    let mut out = RecursionStats::default();
    for f in program.functions() {
        let own = schedule.component_of(f.id());
        if own.is_none_or(|c| !schedule.is_cyclic(c)) {
            continue;
        }
        for edge in program.callees(f.id()).iter().filter(|e| !e.is_tail()) {
            let g = edge.function();
            if schedule.component_of(g) != own {
                continue;
            }
            out.calls += 1;
            let Some(summary) = summaries.get(g.index()).and_then(|s| s.get()).filter(|s| s.known) else {
                continue;
            };
            let beyond = summary.reads.difference(allowed);
            out.reads_volatile += u64::from(!beyond.intersection(abi.call_clobbers).is_empty());
            out.reads_saved += u64::from(!beyond.intersection(abi.callee_saved).is_empty());
            out.saved_unproven += u64::from(!summary.writes.intersection(abi.callee_saved).is_empty());
        }
    }
    out
}
