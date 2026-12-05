//! The public data model. See `docs/internals/IMAGE.md` for what each format contributes to each table.

use std::fmt;

/// Container format of the loaded file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Pe,
    Elf,
    MachO,
}

/// Instruction set of the loaded image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arch {
    X86,
    X86_64,
    Aarch64,
}

impl Arch {
    /// Register/decoder bitness (32 for x86, 64 for x86-64 and AArch64).
    pub const fn bitness(self) -> u32 {
        match self {
            Arch::X86 => 32,
            Arch::X86_64 | Arch::Aarch64 => 64,
        }
    }

    /// Pointer size in bytes (4 for x86, 8 for x86-64 and AArch64).
    pub const fn pointer_size(self) -> usize {
        match self {
            Arch::X86 => 4,
            Arch::X86_64 | Arch::Aarch64 => 8,
        }
    }

    /// Whether the architecture belongs to the x86 family (32-bit or 64-bit).
    pub const fn is_x86(self) -> bool {
        matches!(self, Arch::X86 | Arch::X86_64)
    }
}

/// Platform ABI family, which fixes the calling convention later stages assume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Abi {
    /// Microsoft x86 (PE32).
    Win32,
    /// Microsoft x64 (PE32+).
    Win64,
    /// System V AMD64 (ELF: Linux and the other SysV systems).
    SysV,
    /// Apple arm64 (Mach-O).
    Darwin,
}

/// The compiler family that made the image, as far as the file says ([`Toolchain`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Compiler {
    /// Microsoft's compiler (`cl`), or one that cannot be told from it by the file (clang-cl
    /// uses the same runtime and linker).
    Msvc,
    /// gcc or clang with the GNU runtime: every ELF, and a PE built for mingw-w64.
    Gnu,
    /// A PE that carries no mark of either.
    Unknown,
}

impl Compiler {
    pub fn name(self) -> &'static str {
        match self {
            Compiler::Msvc => "msvc",
            Compiler::Gnu => "gnu",
            Compiler::Unknown => "unknown",
        }
    }
}

/// The compiler family and what in the file says so (`Image::toolchain`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Toolchain {
    pub compiler: Compiler,
    pub evidence: &'static str,
}

/// Access rights of a mapping or section.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Perm(u8);

impl Perm {
    pub const NONE: Perm = Perm(0);
    pub const R: Perm = Perm(1);
    pub const W: Perm = Perm(2);
    pub const X: Perm = Perm(4);
    /// Written by the dynamic loader while it applies relocations, read-only afterwards
    /// (ELF `PT_GNU_RELRO`, Mach-O `SG_READ_ONLY` segments). Such memory never has [`Perm::W`].
    pub const RELRO: Perm = Perm(8);

    pub const fn union(self, other: Perm) -> Perm {
        Perm(self.0 | other.0)
    }

    pub const fn without(self, other: Perm) -> Perm {
        Perm(self.0 & !other.0)
    }

    pub const fn contains(self, other: Perm) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn readable(self) -> bool {
        self.contains(Perm::R)
    }

    pub const fn writable(self) -> bool {
        self.contains(Perm::W)
    }

    pub const fn executable(self) -> bool {
        self.contains(Perm::X)
    }

    pub const fn relro(self) -> bool {
        self.contains(Perm::RELRO)
    }
}

impl fmt::Debug for Perm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for Perm {
    /// `r-x`, `rw-`, and `r--+relro` for memory the loader writes once.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bit = |p: Perm, c: char| if self.contains(p) { c } else { '-' };
        write!(f, "{}{}{}", bit(Perm::R, 'r'), bit(Perm::W, 'w'), bit(Perm::X, 'x'))?;
        if self.relro() {
            f.write_str("+relro")?;
        }
        Ok(())
    }
}

/// One contiguous range of the address space and the file bytes behind it.
///
/// The first `file_size` bytes come from the file at `file_off`; the remaining
/// `mem_size - file_size` bytes are zero-fill. Mappings of an [`Image`](crate::Image) are sorted by
/// address and never overlap; `va + mem_size` does not overflow and `file_size <= mem_size`.
/// `file_off + file_size` may lie past the end of the file (a truncated or packed file): reads there
/// report [`Bytes::Truncated`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub va: u64,
    pub mem_size: u64,
    pub file_off: u64,
    pub file_size: u64,
    pub perm: Perm,
}

impl Mapping {
    /// One past the last address of the mapping.
    pub fn end(&self) -> u64 {
        self.va + self.mem_size
    }

    pub fn contains(&self, va: u64) -> bool {
        va >= self.va && va - self.va < self.mem_size
    }
}

/// Result of reading `len` bytes at an address, see [`Image::bytes_at`](crate::Image::bytes_at).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bytes<'a> {
    /// Every byte is backed by the file.
    Mapped(&'a [u8]),
    /// The range starts in file-backed bytes (returned) and its remaining bytes are zero-fill.
    MappedThenZero(&'a [u8]),
    /// Every byte is zero-fill (`.bss`, the tail of a segment).
    ZeroFill,
    /// Some byte of the range is not mapped at all.
    Unmapped,
    /// The range is mapped but the file ends before its bytes.
    Truncated,
}

/// A file-backed executable range, see [`Image::executable_ranges`](crate::Image::executable_ranges).
#[derive(Clone, Copy, Debug)]
pub struct ExecRange<'a> {
    pub va: u64,
    /// The file-backed bytes at `va`. Executable zero-fill and truncated bytes are not included.
    pub bytes: &'a [u8],
}

/// What a section holds, as far as its header says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SectionKind {
    Code,
    ReadOnlyData,
    /// Writable initialised data. Sections the loader makes read-only after relocation stay
    /// `Data`; the mapping permissions carry [`Perm::RELRO`].
    Data,
    Bss,
    /// Loader metadata, thread-local templates, discardable or unreadable sections.
    Other,
}

/// A named section. Sections describe; only [`Mapping`]s back bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Section<'a> {
    pub name: &'a str,
    /// Mach-O segment name (`__TEXT`); empty for PE and ELF.
    pub segment: &'a str,
    pub va: u64,
    /// Size in memory.
    pub size: u64,
    pub file_off: u64,
    /// Bytes the section has in the file (0 for bss-like sections).
    pub file_size: u64,
    pub kind: SectionKind,
    pub perm: Perm,
    /// The native flags field: PE `Characteristics`, ELF `sh_flags`, Mach-O `flags`.
    pub flags: u64,
}

impl Section<'_> {
    pub fn contains(&self, va: u64) -> bool {
        va >= self.va && va - self.va < self.size
    }
}

/// Why the loader runs code at an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EntryKind {
    /// PE `AddressOfEntryPoint`, ELF `e_entry`, Mach-O `LC_MAIN` / `LC_UNIXTHREAD`.
    Main,
    /// ELF `DT_INIT`.
    Init,
    /// ELF `DT_FINI`.
    Fini,
    /// ELF `DT_PREINIT_ARRAY` element.
    PreinitArray,
    /// ELF `DT_INIT_ARRAY` / `.init_array` element, Mach-O `__mod_init_func` element.
    InitArray,
    /// ELF `DT_FINI_ARRAY` / `.fini_array` element, Mach-O `__mod_term_func` element.
    FiniArray,
    /// PE TLS callback.
    TlsCallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryPoint {
    pub va: u64,
    pub kind: EntryKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SymbolKind {
    Function,
    Object,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Binding {
    Global,
    Weak,
    Local,
}

/// The table a symbol was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SymbolSource {
    ElfSymtab,
    ElfDynsym,
    PeCoff,
    PeExport,
    MachoSymtab,
    /// Synthesised by the loader when the format implies a well-known symbol (e.g., Windows
    /// native driver `DriverEntry`).
    Synthetic,
}

/// A symbol defined in the image. `name` is the raw linkage name (no demangling).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Symbol<'a> {
    pub va: u64,
    /// 0 when the format does not record a size.
    pub size: u64,
    pub name: &'a str,
    pub kind: SymbolKind,
    pub binding: Binding,
    pub source: SymbolSource,
}

/// One imported symbol bound to one slot.
///
/// A symbol referenced through several slots (a GOT entry and a PLT slot, an IAT entry per DLL)
/// has one record per slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Import<'a> {
    /// PE DLL name, ELF version-requirement file (`libc.so.6`) when the symbol is versioned,
    /// Mach-O dylib install name. Empty when unknown.
    pub library: &'a str,
    /// Empty for an import by ordinal.
    pub name: &'a str,
    /// ELF symbol version (`GLIBC_2.2.5`); empty otherwise.
    pub version: &'a str,
    /// PE import by ordinal.
    pub ordinal: Option<u32>,
    /// Address of the pointer the loader fills (IAT entry, GOT entry, lazy or non-lazy pointer).
    /// With `data_copy` it is the address of the imported object itself.
    pub slot: u64,
    /// Address of the code stub that jumps through `slot` (ELF PLT entry, Mach-O `__stubs` entry).
    pub stub: Option<u64>,
    /// ELF: the image itself defines the symbol at this address; the loader binds the slot there
    /// unless another module interposes.
    pub defined_at: Option<u64>,
    /// The slot receives the symbol's address plus this (Mach-O binds and ELF `R_X86_64_64` may
    /// carry one; 0 for every PLT, GOT and IAT slot).
    pub addend: i64,
    pub weak: bool,
    /// PE delay-load import.
    pub delay: bool,
    /// ELF `R_X86_64_COPY`: the object is copied into the image at `slot`.
    pub data_copy: bool,
}

/// A symbol the image offers to other modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Export<'a> {
    /// Empty for a PE export by ordinal only.
    pub name: &'a str,
    /// `None` for a forwarder / re-export.
    pub va: Option<u64>,
    /// PE export ordinal.
    pub ordinal: Option<u32>,
    /// PE forwarder string (`NTDLL.RtlAllocateHeap`) or the Mach-O re-exported symbol name.
    pub forwarder: Option<&'a str>,
    pub kind: SymbolKind,
}

/// An address that holds a pointer the loader rebases, and what it points to when the image is
/// loaded at its preferred base.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PointerSlot {
    pub slot: u64,
    pub target: u64,
}

/// Where a function hint comes from. The order is the sort order of hints at the same address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HintSource {
    /// PE `.pdata` `RUNTIME_FUNCTION`.
    Pdata,
    /// ELF `.eh_frame` FDE.
    EhFrame,
    /// Mach-O `LC_FUNCTION_STARTS`.
    FunctionStarts,
    /// PE load-config Control Flow Guard function table.
    CfGuard,
    /// A symbol of kind [`SymbolKind::Function`].
    Symbol,
    /// ELF `R_X86_64_IRELATIVE` resolver.
    IfuncResolver,
}

/// Properties of a [`FuncHint`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct HintFlags(u8);

impl HintFlags {
    pub const NONE: HintFlags = HintFlags(0);
    /// PE: the entry has `UNW_FLAG_CHAININFO`. Its range belongs to another function (see
    /// [`UnwindInfo::chain_root`]); `start` is not a function start.
    pub const CHAINED: HintFlags = HintFlags(1);
    /// An exception handler / personality data is attached, see [`UnwindInfo`].
    pub const HANDLER: HintFlags = HintFlags(2);
    /// ELF: the FDE has a language-specific data area.
    pub const LSDA: HintFlags = HintFlags(4);
    /// The range is an array of import stubs (an FDE covering a PLT section), not one function.
    pub const STUBS: HintFlags = HintFlags(8);
    /// The unwind record describes a frame that already exists at the first instruction of the
    /// range (an FDE whose call-frame instructions redefine the CFA before any code runs; a PE
    /// entry with unwind codes and a zero-length prologue). Code entered by a call or a tail
    /// jump starts with only the return address on the stack, so such a range is a part split
    /// off another function (gcc's `.cold` sections) and not a function entry.
    pub const FRAME_AT_START: HintFlags = HintFlags(16);

    pub const fn union(self, other: HintFlags) -> HintFlags {
        HintFlags(self.0 | other.0)
    }

    pub const fn contains(self, other: HintFlags) -> bool {
        self.0 & other.0 == other.0
    }
}

impl fmt::Debug for HintFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = [
            (HintFlags::CHAINED, "CHAINED"),
            (HintFlags::HANDLER, "HANDLER"),
            (HintFlags::LSDA, "LSDA"),
            (HintFlags::STUBS, "STUBS"),
            (HintFlags::FRAME_AT_START, "FRAME_AT_START"),
        ];
        let mut first = true;
        for (flag, name) in names {
            if self.contains(flag) {
                if !first {
                    f.write_str("|")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        if first {
            f.write_str("-")?;
        }
        Ok(())
    }
}

/// A function start (and range when known) claimed by image metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuncHint {
    pub start: u64,
    /// One past the last byte, or 0 when the source gives no range.
    pub end: u64,
    pub source: HintSource,
    pub flags: HintFlags,
    pub(crate) unwind: u32,
}

impl FuncHint {
    pub fn end(&self) -> Option<u64> {
        (self.end != 0).then_some(self.end)
    }

    /// False for ranges that are known not to begin a function (chained unwind entries, stub arrays).
    pub fn is_function_start(&self) -> bool {
        !self.flags.contains(HintFlags::CHAINED) && !self.flags.contains(HintFlags::STUBS)
    }
}

/// Unwind details of a `Pdata` or `EhFrame` hint, see [`Image::unwind_info`](crate::Image::unwind_info).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnwindInfo {
    /// PE: address of the `UNWIND_INFO`. ELF: address of the FDE.
    pub record: u64,
    /// PE: language-specific handler. 0 when absent (always 0 for ELF: the personality routine is
    /// not resolved).
    pub handler: u64,
    /// PE: address of the handler's language-specific data. ELF: the LSDA. 0 when absent.
    pub lsda: u64,
    /// PE chained entry: start address of the primary entry at the end of the chain. 0 otherwise.
    pub chain_root: u64,
    /// PE `SizeOfProlog`.
    pub prolog_size: u8,
    /// PE frame register number (x86 encoding: 5 = rbp); `None` when the function uses rsp.
    pub frame_reg: Option<u8>,
    /// PE frame register offset from rsp, in bytes (the scaled `FrameOffset` field).
    pub frame_offset: u8,
    /// PE `UNWIND_INFO` version (1 or 2); 0 for ELF.
    pub version: u8,
}

/// What a PE language-specific exception handler is, recognised by the data its unwind
/// records give it (the handlers are statically linked code without names).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HandlerKind {
    /// `__CxxFrameHandler3` (and `__GSHandlerCheck_EH`): `FuncInfo` with its magic.
    CxxFh3,
    /// `__CxxFrameHandler4` (and `__GSHandlerCheck_EH4`): compressed `FuncInfo4`.
    CxxFh4,
    /// `__C_specific_handler` (and `__GSHandlerCheck_SEH`): a scope table.
    Seh,
}

/// A language-specific handler and how many function records name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExceptionHandler {
    pub va: u64,
    pub kind: HandlerKind,
    pub functions: u32,
}

/// What a funclet does for its parent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FuncletKind {
    /// A C++ `catch` block (FH3 `HandlerType::addressOfHandler`, FH4 `dispOfHandler`).
    Catch,
    /// A C++ unwind action: destroys objects of the parent's frame (FH3 unwind map, FH4 unwind
    /// map entries of type "RVA").
    Unwind,
    /// An SEH `__except` filter expression.
    SehFilter,
    /// An SEH `__finally` block (termination handler).
    SehFinally,
}

/// Code an exception handler calls on behalf of `parent` with the parent's frame (the
/// establisher frame) in `rdx`: not a function of its own in the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Funclet {
    pub start: u64,
    /// Start of the function whose handler data lists it.
    pub parent: u64,
    pub kind: FuncletKind,
}

/// Why a range inside an executable section is known to be data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DataKind {
    /// A PE data directory or a table it refers to (import, export, exception, debug, ...).
    PeDirectory,
    /// Mach-O `LC_DATA_IN_CODE`: plain data.
    Data,
    /// Mach-O `LC_DATA_IN_CODE` jump table with 8, 16 or 32-bit entries.
    JumpTable8,
    JumpTable16,
    JumpTable32,
    AbsJumpTable32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataRange {
    pub va: u64,
    pub size: u64,
    pub kind: DataKind,
}

/// Thread-local storage template of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tls {
    /// Address of the initialisation image.
    pub template_va: u64,
    /// Size of the initialisation image.
    pub template_size: u64,
    /// Size of one thread's block: the template plus its zero-fill.
    pub mem_size: u64,
    /// Alignment of the block; 0 when the format does not say.
    pub align: u64,
    /// PE: address of the module's TLS index.
    pub index_va: Option<u64>,
}

/// PE CodeView (RSDS) record: where the PDB is and which one matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeView<'a> {
    pub pdb_path: &'a str,
    /// The GUID bytes as stored in the file.
    pub guid: [u8; 16],
    pub age: u32,
}

/// ELF `.gnu_debuglink`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DebugLink<'a> {
    pub file: &'a str,
    pub crc32: u32,
}

/// Pointers to debug information. The debug information itself is not parsed by this crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DebugInfo<'a> {
    pub codeview: Option<CodeView<'a>>,
    /// ELF `NT_GNU_BUILD_ID` descriptor.
    pub build_id: Option<&'a [u8]>,
    pub debuglink: Option<DebugLink<'a>>,
    /// The file has a `.debug_info` section (ELF, mingw PE) or a `__DWARF` segment (Mach-O).
    pub has_dwarf: bool,
    /// Mach-O `LC_UUID`.
    pub uuid: Option<[u8; 16]>,
}

/// The optional table a [`LoadWarning`] is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Table {
    Headers,
    Mappings,
    Sections,
    Symbols,
    Dynamic,
    Imports,
    Exports,
    Relocations,
    Unwind,
    FunctionStarts,
    Entries,
    Tls,
    Debug,
    DataInCode,
}

/// A part of the file that was malformed and skipped. The image is usable without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadWarning {
    pub table: Table,
    pub what: &'static str,
    /// File offset or virtual address of the first offending record (0 when it has none).
    pub at: u64,
    /// How many records were affected.
    pub count: u32,
}

impl fmt::Display for LoadWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {} (at {:#x}", self.table, self.what, self.at)?;
        if self.count > 1 {
            write!(f, ", {} records", self.count)?;
        }
        f.write_str(")")
    }
}

/// Why a file could not be loaded at all.
#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    /// A recognised file of a kind this crate does not load; `found` names it.
    Unsupported {
        found: String,
    },
    /// The headers needed to find the mappings are missing or inconsistent.
    Malformed {
        what: &'static str,
        at: u64,
    },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "cannot read the file: {e}"),
            LoadError::Unsupported { found } => write!(
                f,
                "unsupported file: {found} (supported: PE32+ x86-64, ELF64 x86-64, Mach-O 64 arm64)"
            ),
            LoadError::Malformed { what, at } => write!(f, "malformed file: {what} (at offset {at:#x})"),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoadError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        LoadError::Io(e)
    }
}
