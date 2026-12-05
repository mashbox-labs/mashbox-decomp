//! A loaded and discovered image, and what can be asked of it.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use fd_core::Va;
use fd_discover::{DiscoverError, FuncId, Program};
use fd_image::{Abi, Image, LoadError};
use fd_ir::AbiDesc;
use fd_libdata::Library;

use crate::cnames::Classes;
use crate::context::AnalysisFacts;
use crate::data::DataCtx;
use crate::names::{FuncName, NameTable, Names};
use crate::resolver::ImportSpecs;
use fd_classes::ClassIndex;
use fd_data::DataIndex;
use fd_data::View;
use fd_data::index::Statics;
use fd_names::debug::{DebugFunction, DebugInfo};

use crate::fixpoint::Rounds;
use crate::schedule::{Pass, Schedule};
use crate::worker::{Callees, FuncOutput, IrStage, Summary, TextOptions, VerifyOptions, Work, Worker};

/// How a session is opened.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Worker threads for discovery and for runs; 0 means one per CPU.
    pub jobs: usize,
    /// Functions with more machine instructions than this are not decompiled: they get a
    /// `size-cutoff` diagnostic and state. `None` (the default): no cut-off. No stage needs one
    /// today (every stage is near-linear; discovery itself cuts at 16 M instructions).
    pub max_function_insts: Option<u32>,
    /// Skip the type stage (TYPES.md): the text has no types and no structures beyond what the
    /// interface stage gives (for comparisons and measurements).
    pub no_types: bool,
    /// The PDB of a PE image. It must match the image's CodeView record (GUID and age), else
    /// opening fails. Without it, the PDB the record names is looked for next to the image.
    pub pdb: Option<PathBuf>,
    /// Ignore debug information (PDB, DWARF): names come from the image's tables only.
    pub no_debug: bool,
    /// Ignore what the image's metadata says about C++ classes (RTTI, `_ZTV` symbols, vtable
    /// headers): vtables and classes come from the code alone, as for an image built without
    /// RTTI and stripped (CLASSES.md section 4; for measuring that case on any image).
    pub no_class_metadata: bool,
    /// Structure the IR as the analysis leaves it, without the CFG rewrites that undo jump
    /// threading and tail duplication (`fd_opt::unthread_structured`, OPT.md section 5).
    pub no_unthread: bool,
    /// The project whose names, types and comments the output shows (`docs/reference/PROJECT.md`),
    /// already read; else `project_dir`, read at open.
    pub project: Option<std::sync::Arc<fd_project::Project>>,
    /// The directory of the project to read at open (the image's ABI fixes its layouts).
    pub project_dir: Option<PathBuf>,
    /// Keep the image's own names demangled for the life of the session, so that a project
    /// change rebuilds the name table from a copy (a resident session, `docs/reference/SERVE.md`).
    pub keep_names: bool,
    /// Apply a project that describes another binary (by address, every record unverified)
    /// instead of refusing to open.
    pub project_force: bool,
    /// Library recognition: which signature files, or none (docs/internals/LIBID.md).
    pub libsig: crate::libsig::LibsigOptions,
    /// The compiler family, instead of what the image says (`Image::toolchain`): for an image
    /// whose marks are missing or wrong, and for measurements.
    pub compiler: Option<fd_image::Compiler>,
}

/// Per-function processing options shared by `decompile_one` and `run`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FuncOptions {
    /// Run the checkers after every stage (slow).
    pub verify: Option<VerifyOptions>,
    pub text: TextOptions,
}

/// Why a file cannot be opened.
#[derive(Debug)]
pub enum Error {
    Load(LoadError),
    Discover(DiscoverError),
    ThreadPool(String),
    /// The debug information the user named cannot be used (missing, not a PDB, not the
    /// image's).
    Debug(String),
    /// The project cannot be read, or describes another binary.
    Project(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Load(e) => e.fmt(f),
            Error::Discover(e) => e.fmt(f),
            Error::ThreadPool(e) => write!(f, "cannot start the worker threads: {e}"),
            Error::Debug(e) | Error::Project(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for Error {}

/// A function to look up.
#[derive(Clone, Copy, Debug)]
pub enum Selector<'a> {
    /// A name in any of its forms: raw (the symbol, the import of a thunk, `sub_<hex>`),
    /// demangled, short (`Rect::area`), or the C identifier (`Rect__area`).
    Name(&'a str),
    /// The entry address or any address inside the function's blocks.
    Address(Va),
}

/// Why a [`Selector`] matched no single function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectError {
    NotFound,
    /// Several functions have this name: their ids, by address.
    Ambiguous(Vec<FuncId>),
}

/// One row of [`Session::functions`].
#[derive(Clone, Copy, Debug)]
pub struct FuncInfo<'s> {
    pub id: FuncId,
    pub entry: Va,
    /// Bytes of code in the function's blocks.
    pub size: u64,
    pub instructions: u32,
    pub name: FuncName<'s>,
}

/// An image, its discovered program and a thread pool.
pub struct Session {
    image: Image,
    program: Program,
    abi: &'static AbiDesc,
    toolchain: fd_image::Toolchain,
    library: Option<&'static Library>,
    options: Options,
    pool: rayon::ThreadPool,
    analysis: AnalysisFacts,
    /// The image's own names (symbols, exports, imports, debug names) demangled, with their C
    /// identifiers: built on first use and kept when the project changes (the tables below
    /// start from a copy of it: demangling is most of their cost).
    image_names: OnceLock<NameTable>,
    /// Every name demangled, with its C identifier: built on first use.
    name_table: OnceLock<NameTable>,
    /// The image's own names and the project's, without the names the class model and the
    /// strings derive (which yield to the project's): what `annotate` checks a new name against,
    /// without building the class model.
    base_names: OnceLock<NameTable>,
    /// The demangled classes of the vtables and their C names, built with `statics`.
    classes: OnceLock<Classes>,
    /// The names of the debug information, when there is some.
    debug: Option<DebugInfo>,
    debug_file: Option<PathBuf>,
    debug_messages: Vec<String>,
    pub(crate) debug_time: Duration,
    pub(crate) load_time: Duration,
    pub(crate) discover_time: Duration,
    /// When discovery started (the origin of `RunStats::timeline`) and, with the phase timers
    /// on, the CPU time the process used during it.
    pub(crate) discover_start: Instant,
    pub(crate) discover_cpu: Option<Duration>,
    /// Call facts of the imports, and the prototypes of own functions named like library ones.
    pub(crate) imports: ImportSpecs,
    /// (function, index into `imports`' own prototypes), sorted by function.
    pub(crate) own_protos: Vec<(FuncId, u32)>,
    /// Entries of the functions that are `jmp rax` (`fd_discover::Thunk::JumpRax`), sorted: calls
    /// of them are lifted as calls through `rax`.
    pub(crate) through_rax: Vec<Va>,
    /// Per import: the C declaration line an import thunk's text shows, built on first use.
    thunk_decls: Vec<OnceLock<String>>,
    /// What the image alone says about its data (string runs, vtable runs), built on first use.
    statics: OnceLock<Statics>,
    /// The data index of the first run over every function.
    pub(crate) data: OnceLock<DataIndex>,
    /// The virtual call sites of that run (CLASSES.md part 2).
    pub(crate) vcalls: OnceLock<fd_data::VcallIndex>,
    pub(crate) statics_time: OnceLock<Duration>,
    /// The class model (`docs/internals/CLASSES.md`), built on first use after the statics; and the wall
    /// time it took.
    class_index: OnceLock<ClassIndex>,
    pub(crate) classes_time: OnceLock<Duration>,
    /// What the reporter calls say (NAMES.md, "Names from strings"), built on first use after
    /// the statics; its wall time; how many functions it named that had no name, that had the
    /// class model's, and how many registration tables named.
    string_names: OnceLock<fd_names::strnames::StringNames>,
    pub(crate) strnames_time: OnceLock<Duration>,
    pub(crate) strings_named: OnceLock<(u32, u32, u32)>,
    /// What the strings say the synthetic classes are called (`strnames::synthetic_class_hints`).
    class_hints: OnceLock<Vec<(fd_classes::ClassId, String, u32, u32)>>,
    /// The C types of the class model (CLASSES.md part 2), built on first use after it.
    class_types: OnceLock<crate::classtypes::ClassTypes>,
    /// (parent, funclet, kind) of the funclets of the image, by parent; built on first use.
    funclets: OnceLock<Vec<(FuncId, FuncId, fd_image::FuncletKind)>>,
    /// The project, bound to the program (`docs/reference/PROJECT.md`).
    project: Option<crate::project::Bound>,
    /// The library functions recognised by their code (docs/internals/LIBID.md); `None` when
    /// recognition is off or no signature file applies.
    libsig: Option<crate::libsig::Recognition>,
    /// The classes the project's structures are named like (`user_classes`).
    user_classes: OnceLock<Vec<(u32, fd_project::ctype::RecordId)>>,
    /// Sorted basic-block spans for O(log B) address -> owning function lookup.
    block_index: OnceLock<crate::hw::BlockIndex>,
    /// Whole-program index of instruction immediates and displacements, sorted by value.
    const_index: OnceLock<crate::hw::ConstIndex>,
    /// Per-function activity & hardware signal metrics for deep call-tree exploration.
    activity_index: OnceLock<crate::tree::ActivityIndex>,
    /// The schedules and outcomes the crate's tests force (`tests.rs`).
    #[cfg(test)]
    pub(crate) test: crate::tests::Hooks,
}

/// The ISA descriptor for an image architecture.
pub(crate) fn isa_for(arch: fd_image::Arch) -> &'static fd_ir::IsaDesc {
    match arch {
        fd_image::Arch::X86 | fd_image::Arch::X86_64 => &fd_x86::ISA,
        fd_image::Arch::Aarch64 => &fd_arm64::ISA,
    }
}

/// The default call write/clobber sets for an image architecture and ABI.
pub(crate) fn call_sets_for(arch: fd_image::Arch, abi: &AbiDesc) -> (fd_ir::RegSet, fd_ir::RegSet) {
    match arch {
        fd_image::Arch::X86 | fd_image::Arch::X86_64 => fd_x86::call_sets(abi),
        fd_image::Arch::Aarch64 => fd_arm64::call_sets(abi),
    }
}

/// Loads only the image (any supported format and architecture, no discovery).
pub fn load_image(path: impl AsRef<Path>) -> Result<Image, Error> {
    Image::open(path).map_err(Error::Load)
}

/// Loads `path`, picks the ABI from the image and discovers its functions; reads the debug
/// information it has or names (`Options::pdb`).
pub fn open(path: impl AsRef<Path>, options: &Options) -> Result<Session, Error> {
    let clock = Instant::now();
    let path = path.as_ref();
    let image = load_image(path)?;
    Session::open_image(image, options, clock.elapsed(), path.parent())
}

/// Loads `path` and discovers only a single standalone function starting at exact virtual address `va`.
pub fn open_exact(path: impl AsRef<Path>, va: u64, options: &Options) -> Result<Session, Error> {
    let clock = Instant::now();
    let path = path.as_ref();
    let image = load_image(path)?;
    Session::open_image_exact(image, va, options, clock.elapsed(), path.parent())
}

impl Session {
    /// Discovers the functions of an image loaded by the caller (a PDB is only read when
    /// `Options::pdb` names it).
    pub fn from_image(image: Image, options: &Options, load_time: Duration) -> Result<Session, Error> {
        Session::open_image(image, options, load_time, None)
    }

    /// [`from_image`](Self::from_image) for an image whose file is in `dir`, where its PDB is
    /// looked for.
    pub fn open_image(
        image: Image,
        options: &Options,
        load_time: Duration,
        dir: Option<&Path>,
    ) -> Result<Session, Error> {
        Session::open_image_inner(image, options, load_time, dir, None)
    }

    /// Opens a single-function session discovered starting at exact virtual address `exact_va`.
    pub fn open_image_exact(
        image: Image,
        exact_va: u64,
        options: &Options,
        load_time: Duration,
        dir: Option<&Path>,
    ) -> Result<Session, Error> {
        Session::open_image_inner(image, options, load_time, dir, Some(exact_va))
    }

    fn open_image_inner(
        image: Image,
        options: &Options,
        load_time: Duration,
        dir: Option<&Path>,
        exact_va: Option<u64>,
    ) -> Result<Session, Error> {
        let clock = Instant::now();
        let debug = if options.no_debug {
            crate::debuginfo::Loaded::default()
        } else {
            crate::debuginfo::load(&image, dir, options.pdb.as_deref()).map_err(Error::Debug)?
        };
        let debug_time = clock.elapsed();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(options.jobs)
            .thread_name(|i| format!("fd-worker-{i}"))
            .build()
            .map_err(|e| Error::ThreadPool(e.to_string()))?;
        let toolchain = match options.compiler {
            Some(compiler) => fd_image::Toolchain { compiler, evidence: "stated on the command line" },
            None => image.toolchain(),
        };
        let (abi, library): (&'static AbiDesc, _) = match (image.arch(), image.abi()) {
            (fd_image::Arch::X86, Abi::Win32) => {
                (&fd_x86::WIN32, Some(Library::for_abi(fd_libdata::Abi::Win64)))
            }
            (fd_image::Arch::X86, _) => (&fd_x86::WIN32, None),
            (fd_image::Arch::X86_64, Abi::Win64) => {
                (&fd_x86::WIN64, Some(Library::for_abi(fd_libdata::Abi::Win64)))
            }
            (fd_image::Arch::X86_64, _) => (&fd_x86::SYSV, Some(Library::for_abi(fd_libdata::Abi::SysV))),
            (fd_image::Arch::Aarch64, Abi::Darwin) => {
                (&fd_arm64::DARWIN, Some(Library::for_abi(fd_libdata::Abi::DarwinArm64)))
            }
            (fd_image::Arch::Aarch64, _) => {
                (&fd_arm64::AAPCS64, Some(Library::for_abi(fd_libdata::Abi::SysV)))
            }
        };
        let clock = Instant::now();
        let cpu_before = if fd_core::prof::enabled() { crate::sys::process_cpu_nanos() } else { None };
        let is_driver = image.is_kernel_driver();
        let noreturn = |name: &str, lib: Option<&str>| {
            let base = match library {
                Some(library) => library.is_noreturn(name, lib),
                None => fd_discover::default_noreturn_import(name, lib),
            };
            base || (is_driver && fd_discover::kernel_noreturn_import(name))
        };
        // The debug information's functions start functions (a PDB names the ones discovery
        // cannot find from the code: leaves reached only by a tail jump, starts behind a
        // hot-patch `nop`).
        let debug_entries: Vec<u64> =
            debug.info.as_ref().map_or_else(Vec::new, |info| info.functions.iter().map(|f| f.va).collect());
        let discover_options = fd_discover::Options {
            noreturn_import: &noreturn,
            debug_entries: &debug_entries,
            ..fd_discover::Options::default()
        };
        let program = if let Some(va) = exact_va {
            pool.install(|| fd_discover::discover_single(&image, va, &discover_options))
                .map_err(Error::Discover)?
        } else {
            pool.install(|| fd_discover::discover(&image, &discover_options)).map_err(Error::Discover)?
        };
        let analysis = AnalysisFacts::new(&image, &program);
        let image_imports = image.imports().len();
        let mut debug_messages = debug.messages;
        let libsig = if exact_va.is_some() || debug.info.is_some() || image.arch() != fd_image::Arch::X86_64 {
            None
        } else {
            crate::libsig::recognize(
                &image,
                &program,
                &options.libsig,
                options.project_dir.as_deref(),
                &pool,
                &mut debug_messages,
                false,
            )
        };
        let mut imports = ImportSpecs::build(&image, library, abi);
        imports.compute_func_stack_pops(&image, &program);
        imports.recognise_helpers(&program, analysis.cookie_checks(), abi);
        let own_protos = imports.own_prototypes(&program, &image, library, abi, libsig.as_ref());
        let through_rax: Vec<Va> = program
            .functions()
            .filter(|f| f.thunk() == Some(fd_discover::Thunk::JumpRax))
            .map(|f| f.entry())
            .collect();
        let discover_cpu = cpu_before
            .zip(crate::sys::process_cpu_nanos())
            .map(|(before, after)| Duration::from_nanos(after.saturating_sub(before)));
        let project = crate::project::open(&image, options)?.map(|(project, unverified)| {
            crate::project::Bound::bind(project, &image, &program, abi, unverified)
        });
        Ok(Session {
            image,
            program,
            abi,
            toolchain,
            library,
            options: options.clone(),
            pool,
            analysis,
            image_names: OnceLock::new(),
            name_table: OnceLock::new(),
            base_names: OnceLock::new(),
            classes: OnceLock::new(),
            debug: debug.info,
            debug_file: debug.file,
            debug_messages,
            debug_time,
            load_time,
            discover_time: clock.elapsed(),
            discover_start: clock,
            discover_cpu,
            thunk_decls: (0..image_imports).map(|_| OnceLock::new()).collect(),
            imports,
            own_protos,
            through_rax,
            statics: OnceLock::new(),
            data: OnceLock::new(),
            statics_time: OnceLock::new(),
            class_index: OnceLock::new(),
            classes_time: OnceLock::new(),
            class_types: OnceLock::new(),
            string_names: OnceLock::new(),
            strnames_time: OnceLock::new(),
            strings_named: OnceLock::new(),
            class_hints: OnceLock::new(),
            vcalls: OnceLock::new(),
            funclets: OnceLock::new(),
            project,
            user_classes: OnceLock::new(),
            block_index: OnceLock::new(),
            const_index: OnceLock::new(),
            activity_index: OnceLock::new(),
            libsig,
            #[cfg(test)]
            test: Default::default(),
        })
    }

    /// The funclets whose parent is `parent` (catch blocks, unwind actions, SEH filters and
    /// `__finally` blocks of its exception-handling data), by address.
    pub(crate) fn funclets_of(&self, parent: FuncId) -> &[(FuncId, FuncId, fd_image::FuncletKind)] {
        let all = self.funclets.get_or_init(|| {
            let mut all: Vec<_> = self
                .program
                .functions()
                .filter_map(|f| f.funclet().map(|(p, kind)| (p, f.id(), kind)))
                .collect();
            all.sort_unstable_by_key(|&(p, f, _)| (p, f));
            all
        });
        let start = all.partition_point(|f| f.0 < parent);
        let end = start + all[start..].partition_point(|f| f.0 == parent);
        &all[start..end]
    }

    /// The declaration of import `import` as an import thunk's text shows it (`size_t strlen(const
    /// char *s);`, marked when only the name binds it), or nothing when the library does not know
    /// it.
    pub(crate) fn thunk_declaration(&self, import: u32) -> &str {
        let Some(cell) = self.thunk_decls.get(import as usize) else { return "" };
        cell.get_or_init(|| {
            let Some(row) = self.image.import_by_index(import) else { return String::new() };
            let lib = (!row.library.is_empty()).then_some(row.library);
            // The library name (an ELF version's file, a DLL) binds the import.
            match self.library.and_then(|library| library.lookup(row.name, lib).map(|p| (library, p))) {
                Some((library, proto)) => {
                    let mark = if lib.is_none() { "/* likely (by name) */ " } else { "" };
                    format!("{mark}{};\n", library.declaration(proto))
                }
                None => String::new(),
            }
        })
    }

    /// What library recognition found (`None`: off, or no signature file applies).
    pub fn libsig(&self) -> Option<&crate::libsig::Recognition> {
        self.libsig.as_ref()
    }

    /// The library name signatures give function `id`.
    pub fn library_name(&self, id: FuncId) -> Option<crate::libsig::LibName<'_>> {
        self.libsig.as_ref()?.name(id)
    }

    /// The index of function `id`'s own prototype, if it has one.
    pub(crate) fn own_proto(&self, id: FuncId) -> Option<u32> {
        let at = self.own_protos.binary_search_by_key(&id, |p| p.0).ok()?;
        Some(self.own_protos[at].1)
    }

    pub fn image(&self) -> &Image {
        &self.image
    }

    /// The project the session shows, bound to its program.
    pub fn project(&self) -> Option<&crate::project::Bound> {
        self.project.as_ref()
    }

    /// Shows `project` instead of the current one (or none): binds it and forgets what depends
    /// on names (the name table, the class types). What a long-lived process does after a
    /// record changes; discovery, the class model and the data statics stay.
    pub fn set_project(&mut self, project: Option<std::sync::Arc<fd_project::Project>>, unverified: bool) {
        self.rebind_project(project, unverified, true, true);
    }

    /// [`set_project`](Self::set_project), forgetting the names only when `names` (the
    /// project's names changed) and the class types only when `names` or `types` (its
    /// structures changed): what a resident session does after a smaller change.
    pub(crate) fn rebind_project(
        &mut self,
        project: Option<std::sync::Arc<fd_project::Project>>,
        unverified: bool,
        names: bool,
        types: bool,
    ) {
        self.project =
            project.map(|p| crate::project::Bound::bind(p, &self.image, &self.program, self.abi, unverified));
        if names {
            self.name_table.take();
            self.base_names.take();
        }
        if names || types {
            self.class_types.take();
        }
        if types {
            self.user_classes.take();
        }
    }

    /// The image's own names and the project's (see `base_names`).
    fn base_names(&self) -> &NameTable {
        if let Some(full) = self.name_table.get() {
            return full;
        }
        self.base_names.get_or_init(|| {
            let mut table = self.fresh_image_names();
            if let Some(bound) = &self.project {
                table.add_user(&self.program, bound, &self.pool);
            }
            table
        })
    }

    /// The name of function `id` among the image's own names and the project's (no class model
    /// is built for it).
    pub fn plain_name(&self, id: FuncId) -> String {
        Names::new(&self.image, &self.program, self.base_names()).function(id).to_string()
    }

    /// What the project's names could not be as written (reserved, already another name's):
    /// (line of the record, message).
    pub fn name_issues(&self) -> &[(u32, String)] {
        &self.base_names().user_issues
    }

    /// The C identifier a project's name gets when it is free (`Player::take_damage` →
    /// `Player__take_damage`).
    pub fn spell_identifier(&self, name: &str) -> String {
        let (mut ident, mut tmp) = (String::new(), String::new());
        fd_names::from_qualified(name, &mut ident, &mut tmp);
        ident
    }

    /// Why identifier `ident` cannot be a new name: reserved by the text, or the name of
    /// another function or global of the image (the owner said). `None`: it is free.
    pub fn identifier_problem(&self, ident: &str, except: Option<Va>) -> Option<String> {
        self.identifier_problem_with(self.base_names(), self.project.as_ref(), ident, except)
    }

    /// A name table of the image's own names and those of project `bound` (what `annotate`
    /// checks a candidate project's names against).
    pub(crate) fn candidate_names(&self, bound: Option<&crate::project::Bound>) -> NameTable {
        let mut table = self.fresh_image_names();
        if let Some(bound) = bound {
            table.add_user(&self.program, bound, &self.pool);
        }
        table
    }

    /// [`identifier_problem`](Self::identifier_problem) against name table `table` of project
    /// `bound`.
    pub(crate) fn identifier_problem_with(
        &self,
        table: &NameTable,
        bound: Option<&crate::project::Bound>,
        ident: &str,
        except: Option<Va>,
    ) -> Option<String> {
        if !crate::cnames::usable(ident) {
            return Some(format!(
                "`{ident}` is a name the decompiled text uses itself (a keyword, a type, or the emitter's `v1`, `a1`, `local_18`, `sub_...`, `g_...` forms)"
            ));
        }
        if !table.is_taken(ident) {
            return None;
        }
        let names = Names::new(&self.image, &self.program, table);
        for f in self.program.functions() {
            if Some(f.entry()) == except {
                continue;
            }
            if names.function_name(f.id()).forms.is_some_and(|n| n.ident == ident) {
                return Some(format!(
                    "`{ident}` is already the name of the function at {} ({})",
                    f.entry(),
                    names.function(f.id())
                ));
            }
        }
        for symbol in self.image.symbols() {
            if Some(Va(symbol.va)) != except && names.symbol_ident(Va(symbol.va)) == Some(ident) {
                return Some(format!("`{ident}` is already the name of the symbol at {:#x}", symbol.va));
            }
        }
        if let Some(bound) = bound {
            for (va, _) in bound.globals() {
                if Some(Va(va)) != except && names.data_ident(Va(va)) == Some(ident) {
                    return Some(format!("`{ident}` is already the project's name of the global at {va:#x}"));
                }
            }
        }
        match except {
            Some(at)
                if self
                    .program
                    .function_at(at)
                    .is_some_and(|id| names.function_name(id).forms.is_some_and(|n| n.ident == ident)) =>
            {
                None
            }
            Some(at) if names.data_ident(at) == Some(ident) => None,
            _ => Some(format!(
                "`{ident}` is already the name of something in the image (an import or a data name)"
            )),
        }
    }

    /// One cell per function for the anchors it publishes, when the project has structures.
    pub(crate) fn anchor_cells(&self) -> Option<Vec<OnceLock<crate::worker::AnchorList>>> {
        self.project
            .as_ref()
            .filter(|b| b.record_count > 0)
            .map(|_| (0..self.program.num_functions()).map(|_| OnceLock::new()).collect())
    }

    /// The classes of the class model a project's structure is named like (its demangled
    /// name or its identifier): (class, structure), sorted by class.
    pub(crate) fn user_classes(&self) -> &[(u32, fd_project::ctype::RecordId)] {
        self.user_classes.get_or_init(|| {
            let Some(bound) = &self.project else { return Vec::new() };
            let index = self.class_index();
            let mut out = Vec::new();
            for (r, record) in bound.store().records.iter().enumerate() {
                if record.name.is_empty() {
                    continue;
                }
                let mut found = index.find(&record.name);
                if found.is_empty() {
                    found = index.find(&fd_project::ctype::ident_of(&record.name));
                }
                if let [one] = found.as_slice() {
                    out.push((one.0, fd_project::ctype::RecordId(r as u32)));
                }
            }
            out.sort_unstable();
            out
        })
    }

    pub fn program(&self) -> &Program {
        &self.program
    }

    /// The calling convention of the image (System V for ELF, Windows x64 for PE, Darwin ARM64 for Mach-O).
    pub fn abi(&self) -> &'static AbiDesc {
        self.abi
    }

    /// The instruction-set descriptor of the image.
    pub fn isa(&self) -> &'static fd_ir::IsaDesc {
        isa_for(self.image.arch())
    }

    /// The write and clobber sets of a call to an unknown callee on this session's architecture.
    pub(crate) fn call_sets(&self) -> (fd_ir::RegSet, fd_ir::RegSet) {
        call_sets_for(self.image.arch(), self.abi)
    }

    /// The compiler family the image was built with and what says so (the image's marks, or
    /// `Options::compiler`).
    pub fn toolchain(&self) -> fd_image::Toolchain {
        self.toolchain
    }

    /// Whether the program's compiler keeps, in a function, the result no caller reads:
    /// Microsoft's compiler without link-time code generation compiles a function for callers
    /// it cannot see; gcc and clang remove the unread result of a local function. Unknown on a
    /// PE: as Microsoft's (INTERFACE.md section 5).
    pub fn keeps_unread_results(&self) -> bool {
        match self.toolchain.compiler {
            fd_image::Compiler::Msvc => true,
            fd_image::Compiler::Gnu => false,
            fd_image::Compiler::Unknown => self.abi.args_share_positions,
        }
    }

    /// The library knowledge of the image's ABI.
    pub fn library(&self) -> Option<&'static Library> {
        self.library
    }

    pub fn options(&self) -> &Options {
        &self.options
    }

    pub fn names(&self) -> Names<'_> {
        Names::new(&self.image, &self.program, self.name_table())
    }

    /// A table of the image's own names, without the project's and the derived ones: a copy of
    /// the kept one in a resident session (`Options::keep_names`), else built anew (a one-shot
    /// command builds one table and does not pay for keeping a second).
    fn fresh_image_names(&self) -> NameTable {
        if !self.options.keep_names {
            return NameTable::build(
                &self.image,
                &self.program,
                self.debug.as_ref(),
                self.libsig.as_ref(),
                &self.pool,
            );
        }
        self.image_names
            .get_or_init(|| {
                NameTable::build(
                    &self.image,
                    &self.program,
                    self.debug.as_ref(),
                    self.libsig.as_ref(),
                    &self.pool,
                )
            })
            .clone()
    }

    /// The session's name table, built on first use (on the session's pool), with the names the
    /// class model gives functions that have none.
    pub(crate) fn name_table(&self) -> &NameTable {
        self.name_table.get_or_init(|| {
            let mut table = self.fresh_image_names();
            // The project's names first: they are the most trusted, and the names the class
            // model and the strings derive take what is left (`_2` where a project's name took
            // theirs).
            if let Some(bound) = &self.project {
                table.add_user(&self.program, bound, &self.pool);
            }
            table.add_derived(&self.program, self.class_index());
            let (from_sub, from_vtable) =
                table.add_strings(&self.program, self.string_names(), self.class_index());
            let from_tables = table.add_tables(&self.program, self.string_names());
            let _ = self.strings_named.set((from_sub, from_vtable, from_tables));
            table
        })
    }

    /// The class model of the image (`docs/internals/CLASSES.md`): built on first use, from the image's
    /// vtables and RTTI and the code of the functions around them, on the session's pool.
    pub fn class_index(&self) -> &ClassIndex {
        self.class_index.get_or_init(|| {
            if self.image.arch() != fd_image::Arch::X86_64 {
                let _ = self.classes_time.set(Duration::ZERO);
                return ClassIndex::default();
            }
            let view = self.view();
            let statics = self.statics(&view);
            let clock = Instant::now();
            let input = fd_classes::Input {
                view: &view,
                vtables: &statics.vtables,
                program: &self.program,
                image: &self.image,
                options: fd_classes::BuildOptions { use_rtti: !self.options.no_class_metadata },
            };
            let index = self.pool.install(|| ClassIndex::build(&input));
            let _ = self.classes_time.set(clock.elapsed());
            index
        })
    }

    /// What the program's reporter calls say about its functions (`docs/internals/NAMES.md`, "Names
    /// from strings"): source files and lines, names, the reporters. Built on first use from the
    /// machine code (no function is decompiled), on the session's pool.
    pub fn string_names(&self) -> &fd_names::strnames::StringNames {
        self.string_names.get_or_init(|| {
            if self.image.arch() != fd_image::Arch::X86_64 {
                let _ = self.strnames_time.set(Duration::ZERO);
                return fd_names::strnames::StringNames::default();
            }
            let view = self.view();
            let statics = self.statics(&view);
            let clock = Instant::now();
            let names = self.pool.install(|| {
                crate::strnames::build(
                    &self.image,
                    &self.program,
                    &view,
                    &statics.runs,
                    self.toolchain.compiler,
                )
            });
            let _ = self.strnames_time.set(clock.elapsed());
            names
        })
    }

    /// The class model's synthetic classes (`class_<hex>`) whose string-named methods agree on a
    /// class name: (class, name, methods agreeing, methods with a qualified name), by class.
    pub fn class_hints(&self) -> &[(fd_classes::ClassId, String, u32, u32)] {
        self.class_hints.get_or_init(|| crate::strnames::synthetic_class_hints(self))
    }

    /// The C names and vtable types of the class model's classes (CLASSES.md part 2).
    pub(crate) fn class_types(&self) -> &crate::classtypes::ClassTypes {
        self.class_types.get_or_init(|| {
            let records = self.imports.records();
            let taken = |name: &str| {
                records.records.iter().any(|r| r.name.strip_prefix("struct ").unwrap_or(r.name) == name)
            };
            let mut types = crate::classtypes::ClassTypes::build(
                self.class_index(),
                &self.program,
                &self.names(),
                &taken,
            );
            if let Some(bound) = &self.project {
                types.set_user_fields(bound.store(), self.user_classes());
            }
            types
        })
    }

    /// Builds the name table if no query did yet; whether this call built it.
    pub(crate) fn build_names(&self) -> bool {
        if self.name_table.get().is_some() {
            return false;
        }
        self.name_table();
        true
    }

    /// The vtables' demangled classes and C names (built once, with [`statics`](Self::statics)).
    pub(crate) fn classes(&self, view: &View<'_>) -> &Classes {
        self.classes.get_or_init(|| Classes::build(view, self.statics(view)))
    }

    /// The names the debug information gives (PDB or DWARF), when the image has some.
    pub fn debug_info(&self) -> Option<&DebugInfo> {
        self.debug.as_ref()
    }

    /// The PDB the names come from.
    pub fn debug_file(&self) -> Option<&Path> {
        self.debug_file.as_deref()
    }

    /// What opening found about debug information that a user should know: a PDB next to the
    /// image that does not match it, what was not read.
    pub fn debug_messages(&self) -> &[String] {
        &self.debug_messages
    }

    pub fn debug_time(&self) -> Duration {
        self.debug_time
    }

    /// What the debug information says about function `id` (its parameters in declaration
    /// order, its return type).
    pub fn debug_function(&self, id: FuncId) -> Option<&DebugFunction> {
        crate::names::debug_function(self.debug.as_ref(), self.program.function(id).entry())
    }

    /// The name of parameter `index` (declaration order) of function `id`, from the debug
    /// information, when it has one.
    pub fn param_name(&self, id: FuncId, index: usize) -> Option<&str> {
        let p = self.debug_function(id)?.params.as_ref()?.get(index)?;
        (!p.name.is_empty()).then_some(p.name.as_str())
    }

    /// The name the debug information gives the parameter function `id` receives in argument
    /// register `reg`: on Win64 the parameter at the register's position (`rcx`/`xmm0` first),
    /// on System V the `k`-th integer (or floating-point) parameter for the `k`-th integer (or
    /// vector) argument register. `None` when a structure or `long double` comes first (its
    /// registers are not known from its class), for stack arguments, and without debug names.
    pub fn param_name_in(&self, id: FuncId, reg: fd_ir::RegId) -> Option<&str> {
        use fd_names::debug::ParamClass;
        let params = self.debug_function(id)?.params.as_ref()?;
        let int = self.abi.int_args.iter().position(|&r| r == reg);
        let vec = self.abi.vec_args.iter().position(|&r| r == reg);
        let index = if self.abi.args_share_positions {
            int.or(vec)?
        } else {
            let (k, class) = match (int, vec) {
                (Some(k), _) => (k, ParamClass::Int),
                (None, Some(k)) => (k, ParamClass::Float),
                _ => return None,
            };
            let mut seen = 0;
            let mut found = None;
            for (j, p) in params.iter().enumerate() {
                if p.class == ParamClass::Other {
                    return None;
                }
                if p.class == class {
                    if seen == k {
                        found = Some(j);
                        break;
                    }
                    seen += 1;
                }
            }
            found?
        };
        let p = params.get(index)?;
        (!p.name.is_empty()).then_some(p.name.as_str())
    }

    /// The image as the data index reads it (`fd_data::View`): built in about a millisecond per
    /// 100,000 functions, so callers make one per run.
    pub fn view(&self) -> View<'_> {
        View::of(&self.image, self.program.functions().map(|f| f.entry().0))
    }

    /// The string and vtable runs of the image (built on first use from `view`, which must be
    /// [`view`](Self::view)'s), with the vtables' code evidence (CLASSES.md section 4).
    pub fn statics(&self, view: &View<'_>) -> &Statics {
        self.statics.get_or_init(|| {
            let clock = Instant::now();
            let statics = self.pool.install(|| {
                let mut statics = Statics::build(view);
                if self.options.no_class_metadata {
                    statics.vtables =
                        fd_data::Vtables::find_with(view, fd_data::FindOptions { metadata: false });
                }
                if self.image.arch() == fd_image::Arch::X86_64 {
                    fd_classes::add_code_evidence(view, &self.program, &self.image, &mut statics.vtables);
                }
                statics
            });
            let _ = self.statics_time.set(clock.elapsed());
            statics
        })
    }

    /// The data index (strings, globals, vtables, cross references) of the whole program: the
    /// one the first run over every function built, else built now by a run that analyses every
    /// function without writing text.
    pub fn data_index(&self) -> std::io::Result<&DataIndex> {
        if let Some(index) = self.data.get() {
            return Ok(index);
        }
        let options = crate::RunOptions { index_only: true, ..crate::RunOptions::default() };
        self.run(&options, &mut crate::NullSink::default())?;
        self.data.get().ok_or_else(|| std::io::Error::other("the data index was not built"))
    }

    /// The image facts of the analysis context (stack-protector sources and check functions).
    pub(crate) fn analysis_facts(&self) -> &AnalysisFacts {
        &self.analysis
    }

    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    pub(crate) fn pool(&self) -> &rayon::ThreadPool {
        &self.pool
    }

    pub fn load_time(&self) -> Duration {
        self.load_time
    }

    pub fn discover_time(&self) -> Duration {
        self.discover_time
    }

    /// Every function, by address.
    pub fn functions(&self) -> impl ExactSizeIterator<Item = FuncInfo<'_>> + '_ {
        let names = self.names();
        self.program.functions().map(move |f| FuncInfo {
            id: f.id(),
            entry: f.entry(),
            size: f.code_size(),
            instructions: f.num_instructions(),
            name: names.function(f.id()),
        })
    }

    /// The names of the discovery flags of function `id` (`noreturn`, `unresolved-jump`, …).
    pub fn flags(&self, id: FuncId) -> impl Iterator<Item = &'static str> {
        crate::text::flag_names(self, id)
    }

    /// Finds one function.
    pub fn select(&self, selector: Selector<'_>) -> Result<FuncId, SelectError> {
        match selector {
            Selector::Name(name) => {
                let names = self.names();
                let mut text = String::new();
                let mut found = Vec::new();
                for f in self.program.functions() {
                    use std::fmt::Write;
                    text.clear();
                    let _ = write!(text, "{}", names.function(f.id()));
                    let forms = names.function_name(f.id()).forms;
                    let matches = text == name
                        || forms.is_some_and(|n| n.full == name || n.short == name || n.ident == name);
                    if matches {
                        found.push(f.id());
                    }
                }
                match found.len() {
                    0 => Err(SelectError::NotFound),
                    1 => Ok(found[0]),
                    _ => Err(SelectError::Ambiguous(found)),
                }
            }
            Selector::Address(va) => self.program.function_at(va).map_or_else(
                || {
                    self.program
                        .functions()
                        .find(|f| f.block_ranges().any(|(start, end)| start <= va && va < end))
                        .map(|f| f.id())
                        .ok_or(SelectError::NotFound)
                },
                Ok,
            ),
        }
    }

    /// A worker: the reusable state for processing functions on one thread.
    pub fn new_worker(&self) -> Worker {
        Worker::new()
    }

    /// Decompiles one function. Its callees are processed first (bottom-up, only as far as
    /// their summaries need), so the result is the one a whole-program [`run`](Session::run)
    /// gives for this function.
    pub fn decompile_one<'w>(
        &self,
        id: FuncId,
        worker: &'w mut Worker,
        options: &FuncOptions,
    ) -> FuncOutput<'w> {
        let schedule = Schedule::closure(&self.program, &[id]);
        let view = self.view();
        let data = DataCtx::new(self, &view);
        let summaries: Vec<OnceLock<Summary>> =
            (0..self.program.num_functions()).map(|_| OnceLock::new()).collect();
        let rounds = Rounds::new(&schedule, &self.program);
        let anchors = self.anchor_cells();
        let callees = Callees {
            schedule: &schedule,
            summaries: &summaries,
            rounds: Some(&rounds),
            pass: Pass::Final,
            anchors: anchors.as_deref(),
            anchor_records: None,
            overrides: &[],
            presented: false,
        };
        let summaries = &summaries;
        let work = Work::Full {
            verify: options.verify,
            text: options.text,
            demand: Default::default(),
            declarations: true,
        };
        // The units in order (dependencies first) up to the selected function's, whose text
        // needs nothing after it; the selected function's final pass in full, last (its
        // output borrows the worker).
        let last = schedule.unit_of(id);
        let worker = std::cell::RefCell::new(worker);
        schedule.execute_here(
            |f, pass, _| {
                if schedule.unit_of(f) > last || (f == id && pass == Pass::Final) {
                    return;
                }
                if let Pass::Round(round) = pass
                    && !rounds.needs(f, round)
                {
                    return;
                }
                let callees = Callees { pass, ..callees };
                let mut worker = worker.borrow_mut();
                let mut publish = |summary| match pass {
                    Pass::Round(round) => rounds.store(f, round, summary),
                    Pass::Final => {
                        let _ = summaries[f.index()].set(summary);
                    }
                };
                worker.run(self, f, Work::SummaryOnly, Some(callees), data, &mut publish);
            },
            |u, round| rounds.settle(&schedule, &self.program, u, round),
        );
        let worker = worker.into_inner();
        worker.run(self, id, work, Some(callees), data, &mut |summary| {
            let _ = summaries[id.index()].set(summary);
        })
    }

    /// Lifts function `id` to `stage` inside `worker` and returns the borrowed IR function.
    pub fn lift_ir<'w>(
        &self,
        id: FuncId,
        stage: IrStage,
        worker: &'w mut Worker,
    ) -> Result<&'w fd_ir::Function, String> {
        worker.lift_ir(self, id, stage)
    }

    /// Appends the IR of function `id` at `stage` to `out`.
    pub fn ir_text(
        &self,
        id: FuncId,
        stage: IrStage,
        options: TextOptions,
        worker: &mut Worker,
        out: &mut String,
    ) -> Result<(), String> {
        worker.ir_text(self, id, stage, options, out)
    }

    /// Appends the disassembly of function `id` to `out`, block by block with the edges.
    pub fn disassemble(&self, id: FuncId, out: &mut String) -> Result<(), String> {
        crate::text::disassemble(self, id, out)
    }

    /// Appends a bounded disassembly window of function `id` starting at `start_va` (or entry when
    /// `None`), stopping cleanly at an instruction boundary once `max_bytes` would be exceeded.
    /// Returns the VA of the next undisplayed instruction when truncated.
    pub fn disassemble_window(
        &self,
        id: FuncId,
        start_va: Option<u64>,
        max_bytes: usize,
        out: &mut String,
    ) -> Result<Option<u64>, String> {
        crate::text::disassemble_window(self, id, start_va, max_bytes, out)
    }

    /// Sorted basic-block index for `O(log B)` address -> owning function lookup.
    pub fn block_index(&self) -> &crate::hw::BlockIndex {
        self.block_index.get_or_init(|| crate::hw::BlockIndex::build(&self.program))
    }

    /// The function whose basic block contains `va`, if any.
    pub fn owner_of(&self, va: u64) -> Option<FuncId> {
        self.block_index().owner(va)
    }

    /// Whole-program constant index (immediates, displacements, folded read-only scalars),
    /// built once in parallel on first query.
    pub fn const_index(&self) -> &crate::hw::ConstIndex {
        self.const_index.get_or_init(|| crate::hw::ConstIndex::build(&self.image, &self.program, &self.pool))
    }

    /// Per-function activity & hardware signal metrics, built once in parallel on first query.
    pub fn activity_index(&self) -> &crate::tree::ActivityIndex {
        self.activity_index.get_or_init(|| crate::tree::ActivityIndex::build(self))
    }
}
