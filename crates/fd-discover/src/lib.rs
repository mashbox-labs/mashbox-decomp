//! Whole-image function discovery and control-flow recovery: [`discover`] turns an
//! [`fd_image::Image`] into a [`Program`] (functions with their block graphs, the direct call
//! graph, import call sites, noreturn facts, diagnostics and counters).
//!
//! The algorithms, their rules and their measured results are documented in
//! `docs/internals/DISCOVERY.md`.

mod arm64;
mod code;
mod ctx;
mod data;
mod depth;
mod driver;
mod explore;
mod finalize;
mod isa;
mod program;
mod x86;
mod x86_tables;

use std::fmt;

use fd_image::{Arch, Image};

pub use driver::Timings;
pub use program::{CallEdge, Confidence, FuncId, Function, Program, Source, Stats, Thunk};

/// What the caller knows and wants.
#[derive(Clone, Copy)]
pub struct Options<'a> {
    /// Says whether the import `(name, library)` never returns. `name` is the raw import name;
    /// `library` is the DLL, soname or install path when the image binds the import to one.
    /// (`Sync` so that `Options` can be handed to a thread pool; it is only called from the
    /// calling thread, once per import.)
    pub noreturn_import: &'a (dyn Fn(&str, Option<&str>) -> bool + Sync),
    /// Says whether a function *defined in the image* with this symbol name never returns
    /// (statically linked `abort`, `__rust_start_panic`...). Name evidence only; `None` relies
    /// on what discovery proves from the code.
    pub noreturn_symbol: Option<&'a (dyn Fn(&str) -> bool + Sync)>,
    /// Addresses the caller knows to be function starts.
    pub extra_entries: &'a [u64],
    /// The function addresses of the image's debug information (a matching PDB, DWARF): seeds
    /// as strong as symbols, used with the other hints (`use_hints`).
    pub debug_entries: &'a [u64],
    /// Use function symbols and unwind / function-start records as seeds. Without them only
    /// entry points, exports, import stubs and `extra_entries` seed discovery (the "code only"
    /// path every image without such records takes anyway).
    pub use_hints: bool,
    /// Recover jump tables whose selector the code does not check (a computed goto over a label
    /// array, a switch whose default the compiler knew to be unreachable) from where their
    /// plausible entries end. Heuristic: such a table is marked (`JumpTable::bound_proven` is
    /// false, the function reports `has_unproven_table`, a `heuristic` diagnostic names the
    /// jump). Without it these jumps stay `IndirectJump` and the code behind them is not reached.
    pub unproven_tables: bool,
    /// Stage 2: make functions of unclaimed addresses stored in data or materialised by code.
    pub pointer_scan: bool,
    /// Stage 3: make functions of unclaimed executable bytes that decode cleanly.
    pub gap_scan: bool,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options {
            noreturn_import: &default_noreturn_import,
            noreturn_symbol: None,
            extra_entries: &[],
            debug_entries: &[],
            use_hints: true,
            unproven_tables: true,
            pointer_scan: true,
            gap_scan: true,
        }
    }
}

/// A small built-in answer for [`Options::noreturn_import`]: the C, C++ runtime and Windows
/// functions that never return, by name. The pipeline passes `fd-libdata`'s catalogue instead.
pub fn default_noreturn_import(name: &str, _library: Option<&str>) -> bool {
    const NAMES: &[&str] = &[
        "abort",
        "exit",
        "_exit",
        "_Exit",
        "quick_exit",
        "__stack_chk_fail",
        "__stack_chk_fail_local",
        "__assert_fail",
        "__assert",
        "__assert_rtn",
        "_assert",
        "_wassert",
        "__cxa_throw",
        "__cxa_rethrow",
        "__cxa_bad_cast",
        "__cxa_bad_typeid",
        "__cxa_pure_virtual",
        "__cxa_throw_bad_array_new_length",
        "_Unwind_Resume",
        "_ZSt9terminatev",
        "longjmp",
        "_longjmp",
        "siglongjmp",
        "__longjmp_chk",
        "__fortify_fail",
        "__chk_fail",
        "pthread_exit",
        "err",
        "errx",
        "verr",
        "verrx",
        "ExitProcess",
        "ExitThread",
        "FatalExit",
        "RaiseFailFastException",
        "_CxxThrowException",
        "_invalid_parameter_noinfo_noreturn",
        "terminate",
    ];
    let name = name.strip_prefix("__imp_").unwrap_or(name);
    let name = name.split('@').next().unwrap_or(name);
    NAMES.contains(&name)
        || kernel_noreturn_import(name)
        || (name.starts_with("_ZSt") && name.contains("__throw_"))
}

/// Well-known Linux and Windows kernel functions that never return.
pub fn kernel_noreturn_import(name: &str) -> bool {
    const KERNEL_NORETURN: &[&str] = &[
        "panic",
        "fortify_panic",
        "__fortify_panic",
        "do_exit",
        "kthread_exit",
        "kthread_complete_and_exit",
        "complete_and_exit",
        "KeBugCheck",
        "KeBugCheckEx",
        "ExRaiseStatus",
        "ExRaiseAccessViolation",
        "ExRaiseDatatypeMisalignment",
        "RtlRaiseStatus",
        "HalReturnToFirmware",
    ];
    let name = name.strip_prefix("__imp_").unwrap_or(name);
    let name = name.split('@').next().unwrap_or(name);
    KERNEL_NORETURN.contains(&name)
}

/// Why an image cannot be analysed at all.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DiscoverError {
    /// Only x86-64 images are supported so far.
    UnsupportedArch(Arch),
}

impl fmt::Display for DiscoverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DiscoverError::UnsupportedArch(arch) => {
                write!(
                    f,
                    "unsupported architecture: function discovery handles x86-64 only, the image is {arch:?}"
                )
            }
        }
    }
}

impl std::error::Error for DiscoverError {}

/// Discovers the functions of `image`.
///
/// Runs on the current `rayon` thread pool; the result is the same for any number of threads.
/// Never panics on the image's content: what cannot be decoded or followed is represented in
/// the graphs (`Invalid`, `Unknown`, `IndirectJump`) and reported in
/// [`Program::diagnostics`].
pub fn discover(image: &Image, options: &Options<'_>) -> Result<Program, DiscoverError> {
    discover_timed(image, options).map(|(program, _)| program)
}

/// [`discover`], also returning how long each phase took.
pub fn discover_timed(image: &Image, options: &Options<'_>) -> Result<(Program, Timings), DiscoverError> {
    match image.arch() {
        Arch::X86 => {
            let mut driver = driver::Driver::<x86::X86<32>>::new(image, options);
            driver.run(options);
            Ok(driver.finish())
        }
        Arch::X86_64 => {
            let mut driver = driver::Driver::<x86::X86<64>>::new(image, options);
            driver.run(options);
            Ok(driver.finish())
        }
        Arch::Aarch64 => {
            let mut driver = driver::Driver::<arm64::Arm64>::new(image, options);
            driver.run(options);
            Ok(driver.finish())
        }
    }
}

/// Discovers a single standalone function starting at the exact virtual address `entry`
/// (even if `entry` lies inside another function or in an undiscovered gap).
pub fn discover_single(image: &Image, entry: u64, options: &Options<'_>) -> Result<Program, DiscoverError> {
    match image.arch() {
        Arch::X86 => {
            let mut driver = driver::Driver::<x86::X86<32>>::new(image, options);
            driver.run_single(entry);
            Ok(driver.finish().0)
        }
        Arch::X86_64 => {
            let mut driver = driver::Driver::<x86::X86<64>>::new(image, options);
            driver.run_single(entry);
            Ok(driver.finish().0)
        }
        Arch::Aarch64 => {
            let mut driver = driver::Driver::<arm64::Arm64>::new(image, options);
            driver.run_single(entry);
            Ok(driver.finish().0)
        }
    }
}
