//! Checks against the external corpus (`FD_CORPUS`); every test skips with a notice without it.
//! Run with `--nocapture` to see the measurements quoted in `docs/internals/DISCOVERY.md`.

mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use fd_discover::{Program, Source};
use fd_image::{Image, SymbolKind};
use fd_testkit::corpus::{Target, Tier, binaries_for};
use fd_testkit::iced_x86::{Decoder, DecoderOptions, Mnemonic};
use fd_testkit::{oracle, skip_without_corpus};

fn open(path: &Path) -> Image {
    Image::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The ELF binaries that still have their symbol table.
fn unstripped_elf(corpus: &Path) -> Vec<fd_testkit::corpus::CorpusBinary> {
    binaries_for(corpus, Target::ElfX64, &[Tier::Small, Tier::Bin])
        .into_iter()
        .filter(|b| !b.name.contains("stripped"))
        .collect()
}

/// Requirement: every instruction address inside a function is an instruction boundary for
/// objdump too (on binaries with symbols, where objdump's linear sweep restarts at every symbol).
#[test]
fn instructions_agree_with_objdump() {
    let corpus = skip_without_corpus!();
    if !oracle::objdump_available() {
        eprintln!("skipped: objdump is not installed");
        return;
    }
    for binary in unstripped_elf(&corpus) {
        let image = open(&binary.path);
        let program = support::run(&image);
        let ours = support::check_graphs(&image, &program);
        let listing = oracle::disasm_file(&binary.path, 0, u64::MAX >> 1).expect("objdump");
        let theirs: BTreeSet<u64> = listing.iter().map(|line| line.addr).collect();
        let missing: Vec<u64> = ours.difference(&theirs).copied().collect();
        println!(
            "{:<26} {:>7} instructions, {} not objdump boundaries",
            binary.name,
            ours.len(),
            missing.len()
        );
        assert!(
            missing.is_empty(),
            "{}: {} decoded addresses are not instruction boundaries for objdump, first {:#x?}",
            binary.name,
            missing.len(),
            &missing[..missing.len().min(8)]
        );
    }
}

/// The same for the PE binaries. They have no symbols, so objdump sweeps `.text` in one go;
/// the compiler pads with `int3`, which keeps the sweep in step.
#[test]
fn pe_instructions_agree_with_objdump() {
    let corpus = skip_without_corpus!();
    if !oracle::objdump_available() {
        eprintln!("skipped: objdump is not installed");
        return;
    }
    for binary in binaries_for(&corpus, Target::PeX64, &[Tier::Small, Tier::Bin]) {
        let image = open(&binary.path);
        let program = support::run(&image);
        let ours = support::check_graphs(&image, &program);
        let listing = oracle::disasm_file(&binary.path, 0, u64::MAX >> 1).expect("objdump");
        let theirs: BTreeSet<u64> = listing.iter().map(|line| line.addr).collect();
        let missing: Vec<u64> = ours.difference(&theirs).copied().collect();
        let stats = program.stats();
        println!(
            "{:<18} {:>7} instructions, {} not objdump boundaries; {} functions ({} unwind-hint, {} call-target, \
             {} pointer, {} gap-scan), {} import thunks, {} noreturn",
            binary.name,
            ours.len(),
            missing.len(),
            stats.functions,
            stats.by_source[Source::UnwindHint as usize],
            stats.by_source[Source::CallTarget as usize],
            stats.by_source[Source::Pointer as usize],
            stats.by_source[Source::GapScan as usize],
            stats.import_thunks,
            stats.noreturn_functions,
        );
        assert!(missing.is_empty(), "{}: first {:#x?}", binary.name, &missing[..missing.len().min(8)]);
    }
}

/// The contract with the lifter: `fd-x86` lifts every graph of the corpus without finding the
/// bytes at odds with the graph (its `Internal` diagnostic) and the result verifies.
#[test]
fn the_lifter_accepts_every_graph() {
    let corpus = skip_without_corpus!();
    let mut all = binaries_for(&corpus, Target::ElfX64, &[Tier::Small, Tier::Bin]);
    all.extend(binaries_for(&corpus, Target::PeX64, &[Tier::Small, Tier::Bin]));
    let mut builder = fd_core::FuncGraphBuilder::new();
    let mut graph = fd_core::FuncGraph::new();
    let mut ir = fd_ir::Function::new(&fd_x86::ISA);
    let mut scratch = fd_x86::LiftScratch::new();
    for binary in &all {
        let image = open(&binary.path);
        let abi = if image.abi() == fd_image::Abi::Win64 { &fd_x86::WIN64 } else { &fd_x86::SYSV };
        let code = |va: fd_core::Va, len: usize| image.bytes_from(va.0).and_then(|bytes| bytes.get(..len));
        let program = support::run(&image);
        let (mut internal, mut unverified, mut other) = (0, 0, BTreeMap::new());
        for function in program.functions() {
            function.graph(&mut builder, &mut graph).expect("valid graph");
            fd_x86::lift(&graph, &code, abi, &mut ir, &mut scratch);
            unverified += usize::from(fd_ir::verify(&ir).is_err());
            for diagnostic in &scratch.diagnostics {
                if matches!(diagnostic.code, fd_core::DiagCode::Internal | fd_core::DiagCode::GraphMismatch) {
                    internal += 1;
                    if internal <= 3 {
                        println!("  {} {:x?}: {}", binary.name, diagnostic.va, diagnostic.message);
                    }
                } else {
                    *other.entry(diagnostic.code.name()).or_insert(0usize) += 1;
                }
            }
        }
        println!(
            "{:<26} {:>5} functions lifted; lifter diagnostics: {other:?}",
            binary.name,
            program.num_functions()
        );
        assert_eq!((internal, unverified), (0, 0), "{}: graphs the lifter could not follow", binary.name);
    }
}

/// AArch64 Mach-O images are discovered without panicking.
#[test]
fn arm64_macho_is_discovered() {
    let corpus = skip_without_corpus!();
    for binary in binaries_for(&corpus, Target::MachoArm64, &[Tier::Small]) {
        let image = open(&binary.path);
        let program = fd_discover::discover(&image, &fd_discover::Options::default()).expect("arm64");
        assert!(program.num_functions() > 0, "{}: no functions discovered", binary.name);
    }
}

fn is_padding(bytes: &[u8]) -> usize {
    match bytes {
        [0xCC | 0x00, ..] => 1,
        _ => {
            let instruction =
                Decoder::new(64, bytes.get(..15).unwrap_or(bytes), DecoderOptions::NONE).decode();
            if matches!(instruction.mnemonic(), Mnemonic::Nop | Mnemonic::Ud2) {
                instruction.len()
            } else {
                0
            }
        }
    }
}

/// How the bytes of the sized function symbols are accounted for.
#[derive(Default, Debug)]
struct Coverage {
    symbols: usize,
    /// Symbols with a function at their address.
    with_function: usize,
    /// `.cold` symbols whose bytes belong to another function (merged fragments).
    cold_merged: usize,
    /// Other symbols without a function at their address.
    missed: Vec<String>,
    bytes: u64,
    /// Bytes in blocks of the function that starts at the symbol.
    own: u64,
    /// Bytes in blocks of another function (merged fragments, shared tails).
    other_function: u64,
    padding: u64,
    /// Bytes in no function that are not padding.
    uncovered: u64,
    uncovered_at: Vec<u64>,
}

fn symbol_coverage(image: &Image, program: &Program) -> Coverage {
    // Byte ownership: block start -> (end, function entry).
    let mut blocks: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for function in program.functions() {
        for (start, end) in function.block_ranges() {
            blocks.insert(start.0, (end.0, function.entry().0));
        }
    }
    let mut coverage = Coverage::default();
    let mut seen = BTreeSet::new();
    for symbol in image.symbols().filter(|s| s.kind == SymbolKind::Function && s.size > 0) {
        if !image.is_executable(symbol.va) || !seen.insert(symbol.va) {
            continue;
        }
        coverage.symbols += 1;
        coverage.bytes += symbol.size;
        let has_function = program.function_at(fd_core::Va(symbol.va)).is_some();
        match (has_function, symbol.name.contains(".cold")) {
            (true, _) => coverage.with_function += 1,
            (false, true) => coverage.cold_merged += 1,
            (false, false) => coverage.missed.push(format!("{:#x} {}", symbol.va, symbol.name)),
        }
        let end = symbol.va + symbol.size;
        let mut at = symbol.va;
        while at < end {
            if let Some((&start, &(block_end, owner))) = blocks.range(..=at).next_back()
                && block_end > at
            {
                let _ = start;
                let stop = block_end.min(end);
                if owner == symbol.va {
                    coverage.own += stop - at
                } else {
                    coverage.other_function += stop - at
                }
                at = stop;
                continue;
            }
            let bytes = image.bytes_from(at).unwrap_or(&[]);
            let bytes = &bytes[..bytes.len().min((end - at) as usize)];
            match is_padding(bytes) {
                0 => {
                    coverage.uncovered += 1;
                    if coverage.uncovered_at.last().is_none_or(|&last| last + 1 != at) {
                        coverage.uncovered_at.push(at);
                    }
                    at += 1;
                }
                n => {
                    coverage.padding += n as u64;
                    at += n as u64;
                }
            }
        }
    }
    coverage
}

/// Requirement: every function symbol with a size is covered by one function, or the
/// difference is explained. The numbers are printed; the bounds assert what was measured.
#[test]
fn function_symbols_are_covered() {
    let corpus = skip_without_corpus!();
    for binary in unstripped_elf(&corpus) {
        let image = open(&binary.path);
        let program = support::run(&image);
        let c = symbol_coverage(&image, &program);
        let stats = program.stats();
        println!(
            "{:<22} symbols {:>4}  function {:>4}  cold merged {:>3}  missed {:>2}  bytes {:>7}  own {:>7}  \
             other fn {:>6}  padding {:>5}  uncovered {:>5} (run: unreached {} / after noreturn {} / unexplained {})",
            binary.name,
            c.symbols,
            c.with_function,
            c.cold_merged,
            c.missed.len(),
            c.bytes,
            c.own,
            c.other_function,
            c.padding,
            c.uncovered,
            stats.bytes_unreached,
            stats.bytes_unreachable,
            stats.bytes_unexplained,
        );
        assert!(c.missed.is_empty(), "{}: function symbols without a function: {:?}", binary.name, c.missed);
        // Every uncovered byte is code the run itself reports as not reached by static control
        // flow: exception landing pads and code after calls that do not return.
        assert_eq!(stats.bytes_unexplained, 0, "{}: unexplained executable bytes", binary.name);
        assert!(
            c.uncovered <= stats.bytes_unreached + stats.bytes_unreachable,
            "{}: {} uncovered symbol bytes, first at {:#x?}",
            binary.name,
            c.uncovered,
            &c.uncovered_at[..c.uncovered_at.len().min(8)]
        );
    }
}

/// The entries found in a stripped binary against the function symbols of the same code.
#[test]
fn stripped_sqlite_matches_its_symbols() {
    let corpus = skip_without_corpus!();
    let stripped = open(&corpus.join("bin/sqlite-gcc-O2-stripped"));
    let reference = open(&corpus.join("bin/sqlite-gcc-O2"));
    let symbols: BTreeMap<u64, &str> = reference
        .symbols()
        .filter(|s| s.kind == SymbolKind::Function && reference.is_executable(s.va))
        .map(|s| (s.va, s.name))
        .collect();
    for (label, hints) in [("with .eh_frame", true), ("code only", false)] {
        let program = support::run_setup(&stripped, support::Setup { hints, ..Default::default() });
        support::check_graphs(&stripped, &program);
        let entries: BTreeSet<u64> = program.functions().map(|f| f.entry().0).collect();
        let missed: Vec<_> = symbols.iter().filter(|(va, _)| !entries.contains(va)).collect();
        let cold = missed.iter().filter(|(_, name)| name.contains(".cold")).count();
        let extra: Vec<_> = program.functions().filter(|f| !symbols.contains_key(&f.entry().0)).collect();
        let stubs = extra.iter().filter(|f| f.thunk_import().is_some()).count();
        let mut by_source = [0usize; Source::ALL.len()];
        extra.iter().filter(|f| f.thunk_import().is_none()).for_each(|f| by_source[f.source() as usize] += 1);
        let extra_sources: Vec<String> = Source::ALL
            .iter()
            .filter(|s| by_source[**s as usize] > 0)
            .map(|s| format!("{} {}", s.name(), by_source[*s as usize]))
            .collect();
        println!(
            "sqlite-gcc-O2-stripped {label}: {} functions; of {} symbols {} missed ({} .cold, {} other); \
             {} extra ({} import stubs; {})",
            entries.len(),
            symbols.len(),
            missed.len(),
            cold,
            missed.len() - cold,
            extra.len(),
            stubs,
            extra_sources.join(", "),
        );
        for (va, name) in missed.iter().filter(|(_, name)| !name.contains(".cold")).take(40) {
            println!("    missed {va:#x} {name}");
        }
        for f in extra.iter().filter(|f| f.thunk_import().is_none()).take(40) {
            println!("    extra  {:#x} {} ({} bytes)", f.entry().0, f.source().name(), f.code_size());
        }
        if hints {
            // What is missed has no FDE of its own (crtstuff's `register_tm_clones`, which
            // `frame_dummy` jumps to) or is a `.cold` part merged into its function.
            let with_fde: Vec<_> = missed
                .iter()
                .filter(|(va, name)| {
                    !name.contains(".cold") && !stripped.function_hints_in(**va..**va + 1).is_empty()
                })
                .collect();
            assert!(with_fde.is_empty(), "functions with an FDE were not found: {with_fde:x?}");
            assert_eq!(extra.len(), stubs, "a function that is none in the symbol table");
        }
    }
}

/// Jump-table recovery per binary, and the specific tables that must be found.
#[test]
fn jump_tables() {
    let corpus = skip_without_corpus!();
    let mut all = binaries_for(&corpus, Target::ElfX64, &[Tier::Small, Tier::Bin]);
    all.extend(binaries_for(&corpus, Target::PeX64, &[Tier::Small, Tier::Bin]));
    for binary in &all {
        let image = open(&binary.path);
        let program = support::run(&image);
        support::check_graphs(&image, &program);
        let s = program.stats();
        println!(
            "{:<26} tables {:>3} ({} with unproven bound)  unresolved: {:>2} table-like, {:>3} other  import tail jumps {:>3}",
            binary.name,
            s.jump_tables,
            s.jump_tables_unproven,
            s.unresolved_table_like,
            s.unresolved_other,
            s.import_tail_jumps
        );
        if binary.name == "lua-gcc-O2" {
            // The VM dispatch: `disptab` has 83 entries and is reached through five jumps.
            let execute = program
                .functions()
                .find(|f| f.name() == Some("luaV_execute"))
                .expect("luaV_execute is a function");
            let mut builder = fd_core::FuncGraphBuilder::new();
            let mut graph = fd_core::FuncGraph::new();
            execute.graph(&mut builder, &mut graph).expect("valid graph");
            let dispatch: Vec<_> =
                graph.tables().ids().filter(|&t| graph.table_targets(t).len() == 83).collect();
            assert!(dispatch.len() >= 3, "the Lua VM dispatch tables were not recovered");
            assert!(execute.has_unproven_table());
            assert!(!execute.has_unresolved_jump());
            assert!(graph.num_blocks() > 500);
        }
    }
}

/// Requirement: the same `Program` for one thread and for many.
#[test]
fn deterministic_across_thread_counts() {
    let corpus = skip_without_corpus!();
    for name in ["bin/sqlite-gcc-O2", "bin/sqlite-gcc-O2-stripped", "bin/lua-gcc-O2", "bin/sqlite-pe-O2.exe"]
    {
        let image = open(&corpus.join(name));
        let mut programs = Vec::new();
        for threads in [1, 2, 5] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("pool");
            programs.push(pool.install(|| support::run(&image)));
            programs.push(pool.install(|| {
                support::run_setup(&image, support::Setup { hints: false, ..Default::default() })
            }));
        }
        for pair in programs.chunks(2).skip(1) {
            assert!(pair[0] == programs[0], "{name}: result depends on the thread count");
            assert!(pair[1] == programs[1], "{name} (code only): result depends on the thread count");
            assert_eq!(pair[0].fingerprint(), programs[0].fingerprint());
        }
    }
}

/// Control Flow Guard's dispatch reached through a register (`mov rdx,
/// [__guard_dispatch_icall_fptr]; call rdx`, the target in `rax`): the call is a direct call of
/// the function the load configuration's slot holds (the `jmp rax` stub), as `call [slot]` is, so
/// the lifter makes it a call through `rax`. OpenTTD's `eh vector destructor iterator` printed
/// it as a call of the stub with the stub as its argument, the destructor called nowhere.
#[test]
fn a_call_through_the_guard_dispatch_register_reaches_its_stub() {
    let corpus = skip_without_corpus!();
    let path = corpus.join("msvc/openttd-14.1/openttd.exe");
    if !path.exists() {
        println!("{}: not in the corpus, skipped", path.display());
        return;
    }
    let image = open(&path);
    let dispatch = image.guard_slots()[1].and_then(|slot| image.read_u64(slot)).expect("dispatch slot");
    let program = support::run(&image);
    let iterator = program.function_at(fd_core::Va(0x1_40a1_37c4)).expect("the iterator");
    let sites: Vec<_> = program.function(iterator).call_sites().collect();
    assert!(sites.contains(&(fd_core::Va(0x1_40a1_381c), Some(fd_core::Va(dispatch)))), "{sites:x?}");
}
