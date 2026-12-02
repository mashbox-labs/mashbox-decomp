//! [`Image`]: the loaded file and the queries later stages run on it.

use std::fs::File;
use std::ops::Range;
use std::path::Path;

use crate::build::{
    Builder, ExportRow, IMPORT_COPY, IMPORT_DELAY, IMPORT_WEAK, ImportRow, NO_ADDR, NO_INDEX, SectionRow,
    SymbolRow, Tables,
};
use crate::types::*;
use crate::{elf, macho, pe};

enum Data {
    Mapped(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Data {
    fn bytes(&self) -> &[u8] {
        match self {
            Data::Mapped(map) => map,
            Data::Owned(vec) => vec,
        }
    }
}

/// A loaded PE, ELF or Mach-O file: its bytes and the tables built from them once, at load.
///
/// Every address is a virtual address at the preferred image base; nothing is relocated or
/// executed. All accessors are read-only and cheap (slices, or binary searches over sorted tables),
/// so an `Image` can be shared freely between threads.
pub struct Image {
    data: Data,
    t: Tables,
}

impl Image {
    /// Memory-maps and loads a file.
    ///
    /// The file must not be modified while the `Image` is alive: the mapping shares its pages.
    pub fn open(path: impl AsRef<Path>) -> Result<Image, LoadError> {
        let file = File::open(path)?;
        if file.metadata()?.len() == 0 {
            // An empty file cannot be mapped.
            return Image::parse(Vec::new());
        }
        // SAFETY: the map is read-only and private to this `Image`. `Mmap::map` is unsafe only
        // because another process may truncate or rewrite the file underneath; that hazard is
        // documented above and accepted, as for every memory-mapped reader.
        #[allow(unsafe_code)]
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Image::load(Data::Mapped(map))
    }

    /// Loads a file already in memory.
    pub fn parse(bytes: Vec<u8>) -> Result<Image, LoadError> {
        Image::load(Data::Owned(bytes))
    }

    fn load(mut data: Data) -> Result<Image, LoadError> {
        if let Some(decompressed) = maybe_decompress_elf(data.bytes())? {
            data = Data::Owned(decompressed);
        }
        let t = load_tables(data.bytes())?;
        Ok(Image { data, t })
    }

    /// The backing slice indexed by [`Mapping::file_off`]: either the relocated/synthesised
    /// buffer (ELF `ET_REL`) or the raw file bytes (zero-copy).
    fn mapped_data(&self) -> &[u8] {
        self.t.mapped.as_deref().unwrap_or_else(|| self.data.bytes())
    }

    // ---- identity --------------------------------------------------------------------------

    /// The whole file. File offsets reported by this crate index this slice.
    pub fn data(&self) -> &[u8] {
        self.data.bytes()
    }

    pub fn format(&self) -> Format {
        self.t.format
    }

    pub fn arch(&self) -> Arch {
        self.t.arch
    }

    pub fn abi(&self) -> Abi {
        self.t.abi
    }

    /// The compiler family that made the image, read from the file on each call (a PE without
    /// a Rich header has its data searched for the GNU runtime's strings): keep the answer.
    pub fn toolchain(&self) -> Toolchain {
        crate::toolchain::identify(self)
    }

    /// Preferred load address: PE `ImageBase`, the lowest `PT_LOAD` address of an ELF, the address
    /// of the Mach-O header.
    pub fn image_base(&self) -> u64 {
        self.t.image_base
    }

    /// Parts of the file that were malformed and skipped.
    pub fn warnings(&self) -> &[LoadWarning] {
        &self.t.warnings
    }

    /// Code the loader runs, in the order the format lists it; `Main` comes first when present.
    pub fn entry_points(&self) -> &[EntryPoint] {
        &self.t.entries
    }

    /// The program entry point.
    pub fn entry(&self) -> Option<u64> {
        self.t.entries.iter().find(|e| e.kind == EntryKind::Main).map(|e| e.va)
    }

    // ---- address space ---------------------------------------------------------------------

    /// The mappings, sorted by address, disjoint.
    pub fn mappings(&self) -> &[Mapping] {
        self.t.map.mappings()
    }

    pub fn mapping_at(&self, va: u64) -> Option<&Mapping> {
        self.t.map.find(va)
    }

    pub fn is_executable(&self, va: u64) -> bool {
        self.t.map.is_executable(va)
    }

    /// Reads `len` bytes at `va`. See [`Bytes`] for the possible outcomes and `docs/internals/IMAGE.md` for
    /// the exact rules at mapping boundaries.
    pub fn bytes_at(&self, va: u64, len: u64) -> Bytes<'_> {
        self.t.map.bytes(self.mapped_data(), va, len)
    }

    /// The file-backed bytes from `va` to the end of the file-backed part of its mapping: what a
    /// decoder can consume starting at `va`, never empty. `None` when `va` is unmapped, zero-fill
    /// or past the end of a truncated file.
    pub fn bytes_from(&self, va: u64) -> Option<&[u8]> {
        self.t.map.tail(self.mapped_data(), va)
    }

    pub fn read_u8(&self, va: u64) -> Option<u8> {
        self.t.map.read::<1>(self.mapped_data(), va).map(|[b]| b)
    }

    pub fn read_u16(&self, va: u64) -> Option<u16> {
        self.t.map.read(self.mapped_data(), va).map(u16::from_le_bytes)
    }

    pub fn read_u32(&self, va: u64) -> Option<u32> {
        self.t.map.u32(self.mapped_data(), va)
    }

    /// The raw 8 bytes at `va` (zero-fill reads as 0). For a value that may be a pointer use
    /// [`Image::read_pointer`]: raw bytes of a relocated slot are not always its target.
    pub fn read_u64(&self, va: u64) -> Option<u64> {
        self.t.map.u64(self.mapped_data(), va)
    }

    /// The pointer stored at `va` once the image is loaded at its preferred base.
    ///
    /// A [pointer slot](Image::pointer_slots) yields its resolved target (the relocation addend of
    /// an ELF, the decoded target of a Mach-O chained fixup). An import slot and an ifunc slot
    /// yield `None`: their value exists only at run time, see [`Image::import_by_slot`] and
    /// [`Image::ifunc_slots`]. Any other mapped address yields its raw 8 bytes.
    pub fn read_pointer(&self, va: u64) -> Option<u64> {
        // The import test comes first: a lazily bound slot is also rebased (it starts out
        // pointing at the binding helper), but what it holds when code reads it is the import.
        if self.t.import_index_by_slot(va).is_some() {
            return None;
        }
        if self.t.ifunc_slots.binary_search_by_key(&va, |p| p.slot).is_ok() {
            return None;
        }
        self.t.pointer_slot(va).or_else(|| self.read_u64(va))
    }

    /// The file-backed parts of the executable mappings, in address order.
    pub fn executable_ranges(&self) -> impl Iterator<Item = ExecRange<'_>> {
        let backing = self.mapped_data();
        self.mappings().iter().filter(|m| m.perm.executable() && m.file_size > 0).filter_map(move |m| {
            let bytes = self.t.map.tail(backing, m.va)?;
            Some(ExecRange { va: m.va, bytes })
        })
    }

    /// File offset of a file-backed address.
    pub fn va_to_file_offset(&self, va: u64) -> Option<u64> {
        self.t.map.file_offset(va)
    }

    /// Address a file offset is mapped at (the lowest one if it is mapped twice). Linear in the
    /// number of mappings.
    pub fn file_offset_to_va(&self, off: u64) -> Option<u64> {
        self.mappings()
            .iter()
            .find(|m| off >= m.file_off && off - m.file_off < m.file_size)
            .map(|m| m.va + (off - m.file_off))
    }

    // ---- sections --------------------------------------------------------------------------

    /// The sections in file order.
    pub fn sections(&self) -> impl ExactSizeIterator<Item = Section<'_>> + Clone {
        self.t.sections.iter().map(|row| self.section(row))
    }

    /// The section containing `va`. With overlapping sections (malformed files) the one that
    /// starts last at or before `va` is tested.
    pub fn section_at(&self, va: u64) -> Option<Section<'_>> {
        let start_of = |&i: &u32| self.t.sections.get(i as usize).map_or(NO_ADDR, |s| s.va);
        let pos = self.t.sections_by_va.partition_point(|i| start_of(i) <= va).checked_sub(1)?;
        let row = self.t.sections.get(*self.t.sections_by_va.get(pos)? as usize)?;
        (va - row.va < row.size).then(|| self.section(row))
    }

    /// The first section with this name.
    pub fn section_by_name(&self, name: &str) -> Option<Section<'_>> {
        self.sections().find(|s| s.name == name)
    }

    fn section(&self, row: &SectionRow) -> Section<'_> {
        Section {
            name: self.name(row.name),
            segment: self.name(row.segment),
            va: row.va,
            size: row.size,
            file_off: row.file_off,
            file_size: row.file_size,
            kind: row.kind,
            perm: row.perm,
            flags: row.flags,
        }
    }

    fn name(&self, name: crate::build::Name) -> &str {
        self.t.name(self.data(), name)
    }

    // ---- symbols ---------------------------------------------------------------------------

    /// Symbols defined in the image, sorted by address. At one address, functions come before
    /// objects and global before weak before local.
    pub fn symbols(&self) -> impl ExactSizeIterator<Item = Symbol<'_>> + DoubleEndedIterator + Clone {
        self.symbol_rows(&self.t.symbols)
    }

    /// The preferred symbol that starts exactly at `va`.
    pub fn symbol_at(&self, va: u64) -> Option<Symbol<'_>> {
        self.symbols_at(va).next()
    }

    /// Every symbol that starts exactly at `va`, preferred first.
    pub fn symbols_at(&self, va: u64) -> impl ExactSizeIterator<Item = Symbol<'_>> + Clone {
        let lo = self.t.symbols.partition_point(|s| s.va < va);
        let hi = self.t.symbols.partition_point(|s| s.va <= va);
        self.symbol_rows(self.t.symbols.get(lo..hi).unwrap_or(&[]))
    }

    /// Symbols whose start address is in `range`, in address order.
    pub fn symbols_in(&self, range: Range<u64>) -> impl ExactSizeIterator<Item = Symbol<'_>> + Clone {
        let lo = self.t.symbols.partition_point(|s| s.va < range.start);
        let hi = self.t.symbols.partition_point(|s| s.va < range.end).max(lo);
        self.symbol_rows(self.t.symbols.get(lo..hi).unwrap_or(&[]))
    }

    /// ELF thread-local symbols. Their `va` is an offset into the TLS block, not an address, which
    /// is why they are not part of [`Image::symbols`].
    pub fn tls_symbols(&self) -> impl ExactSizeIterator<Item = Symbol<'_>> + Clone {
        self.symbol_rows(&self.t.tls_symbols)
    }

    fn symbol_rows<'a>(
        &'a self,
        rows: &'a [SymbolRow],
    ) -> impl ExactSizeIterator<Item = Symbol<'a>> + DoubleEndedIterator + Clone {
        rows.iter().map(|row| Symbol {
            va: row.va,
            size: row.size,
            name: self.name(row.name),
            kind: row.kind,
            binding: row.binding,
            source: row.source,
        })
    }

    // ---- imports and exports ---------------------------------------------------------------

    /// Libraries the image links against, in file order (PE import and delay-import DLLs, ELF
    /// `DT_NEEDED`, Mach-O dylib load commands; a Mach-O bind ordinal `n` names entry `n - 1`).
    pub fn libraries(&self) -> impl ExactSizeIterator<Item = &str> + Clone {
        self.t.libraries.iter().map(|&name| self.name(name))
    }

    /// One record per imported symbol and slot, in file order.
    pub fn imports(&self) -> impl ExactSizeIterator<Item = Import<'_>> + Clone {
        self.t.imports.iter().map(|row| self.import(row))
    }

    /// The import at position `index` of [`imports`](Self::imports) (the index other crates
    /// store, e.g. `fd_discover::Program::import_at`).
    pub fn import_by_index(&self, index: u32) -> Option<Import<'_>> {
        self.t.imports.get(index as usize).map(|row| self.import(row))
    }

    /// The import whose slot is at `va`: the target of `call [rip+slot]` / `jmp [rip+slot]`, or of
    /// a load from the GOT.
    pub fn import_by_slot(&self, va: u64) -> Option<Import<'_>> {
        let index = self.t.import_index_by_slot(va)?;
        self.t.imports.get(index as usize).map(|row| self.import(row))
    }

    /// The import whose callable stub starts at `va` (ELF PLT entry, Mach-O `__stubs` entry).
    pub fn import_by_stub(&self, va: u64) -> Option<Import<'_>> {
        let i = self.t.import_stubs.binary_search_by_key(&va, |&(stub, _)| stub).ok()?;
        let &(_, index) = self.t.import_stubs.get(i)?;
        self.t.imports.get(index as usize).map(|row| self.import(row))
    }

    /// Every `(stub address, import)` pair, sorted by stub address. An import can have more stubs
    /// than the one in [`Import::stub`].
    pub fn import_stubs(&self) -> impl Iterator<Item = (u64, Import<'_>)> + Clone {
        self.t.import_stubs.iter().filter_map(|&(stub, index)| {
            self.t.imports.get(index as usize).map(|row| (stub, self.import(row)))
        })
    }

    fn import(&self, row: &ImportRow) -> Import<'_> {
        Import {
            library: self.name(row.library),
            name: self.name(row.name),
            version: self.name(row.version),
            ordinal: (row.ordinal != NO_INDEX).then_some(row.ordinal),
            slot: row.slot,
            stub: (row.stub != NO_ADDR).then_some(row.stub),
            defined_at: (row.defined_at != NO_ADDR).then_some(row.defined_at),
            addend: row.addend,
            weak: row.flags & IMPORT_WEAK != 0,
            delay: row.flags & IMPORT_DELAY != 0,
            data_copy: row.flags & IMPORT_COPY != 0,
        }
    }

    /// Symbols the image offers to other modules, in file order.
    pub fn exports(&self) -> impl ExactSizeIterator<Item = Export<'_>> + Clone {
        self.t.exports.iter().map(|row: &ExportRow| Export {
            name: self.name(row.name),
            va: (row.va != NO_ADDR).then_some(row.va),
            ordinal: (row.ordinal != NO_INDEX).then_some(row.ordinal),
            forwarder: row.forwarder.map(|name| self.name(name)),
            kind: row.kind,
        })
    }

    // ---- relocated pointers ----------------------------------------------------------------

    /// Every address that holds a pointer rebased by the loader, with its target at the preferred
    /// base; sorted by slot address, one record per slot.
    pub fn pointer_slots(&self) -> &[PointerSlot] {
        &self.t.pointer_slots
    }

    /// Target of the pointer slot at exactly `va`.
    pub fn pointer_slot(&self, va: u64) -> Option<u64> {
        self.t.pointer_slot(va)
    }

    pub fn is_pointer_slot(&self, va: u64) -> bool {
        self.t.pointer_slot(va).is_some()
    }

    /// The pointer slots whose address is in `range`.
    pub fn pointer_slots_in(&self, range: Range<u64>) -> &[PointerSlot] {
        let lo = self.t.pointer_slots.partition_point(|p| p.slot < range.start);
        let hi = self.t.pointer_slots.partition_point(|p| p.slot < range.end).max(lo);
        self.t.pointer_slots.get(lo..hi).unwrap_or(&[])
    }

    /// ELF `R_X86_64_IRELATIVE` slots: `target` is the resolver the loader calls to compute the
    /// value of `slot`. Sorted by slot.
    pub fn ifunc_slots(&self) -> &[PointerSlot] {
        &self.t.ifunc_slots
    }

    // ---- function and data hints -----------------------------------------------------------

    /// Function starts and ranges claimed by unwind tables, function-start tables and function
    /// symbols; sorted by start address, then by [`HintSource`]. All starts are executable.
    pub fn function_hints(&self) -> &[FuncHint] {
        &self.t.hints
    }

    /// The hints whose start is in `range`.
    pub fn function_hints_in(&self, range: Range<u64>) -> &[FuncHint] {
        let lo = self.t.hints.partition_point(|h| h.start < range.start);
        let hi = self.t.hints.partition_point(|h| h.start < range.end).max(lo);
        self.t.hints.get(lo..hi).unwrap_or(&[])
    }

    /// Unwind details of a hint: every `Pdata` hint has them, an `EhFrame` hint has them when its
    /// FDE has an LSDA.
    pub fn unwind_info(&self, hint: &FuncHint) -> Option<&UnwindInfo> {
        self.t.unwind.get(hint.unwind as usize)
    }

    /// Ranges inside executable mappings that are known to hold data; sorted by address.
    pub fn data_ranges(&self) -> &[DataRange] {
        &self.t.data_ranges
    }

    // ---- debug, TLS ------------------------------------------------------------------------

    pub fn debug_info(&self) -> DebugInfo<'_> {
        let d = &self.t.debug;
        DebugInfo {
            codeview: d.codeview.map(|(path, guid, age)| CodeView { pdb_path: self.name(path), guid, age }),
            build_id: d.build_id.and_then(|(off, len)| crate::read::slice(self.data(), off, len)),
            debuglink: d.debuglink.map(|(file, crc32)| DebugLink { file: self.name(file), crc32 }),
            has_dwarf: d.has_dwarf,
            uuid: d.uuid,
        }
    }

    pub fn tls(&self) -> Option<Tls> {
        self.t.tls
    }

    /// PE: the language-specific exception handlers that unwind records name, with what their
    /// data shows them to be (`msvc_eh`); sorted by address.
    pub fn exception_handlers(&self) -> &[ExceptionHandler] {
        &self.t.exception_handlers
    }

    /// PE: the funclets the handlers' data lists (catch blocks, unwind actions, SEH filters and
    /// `__finally` blocks), sorted by start; one start can belong to several parents.
    pub fn funclets(&self) -> &[Funclet] {
        &self.t.funclets
    }

    /// The first funclet record starting at `va`.
    pub fn funclet_at(&self, va: u64) -> Option<&Funclet> {
        let at = self.t.funclets.partition_point(|f| f.start < va);
        self.t.funclets.get(at).filter(|f| f.start == va)
    }

    /// PE: the slots the load configuration names for Control Flow Guard's check function
    /// (`__guard_check_icall_fptr`: validates the target in `rcx`) and dispatch function
    /// (`__guard_dispatch_icall_fptr`: validates and jumps to the target in `rax`). The file holds
    /// the no-op forms (`ret`, `jmp rax`); a loader with Control Flow Guard on puts its own in.
    pub fn guard_slots(&self) -> [Option<u64>; 2] {
        self.t.guard_slots
    }

    /// PE: address of the stack cookie (`__security_cookie`) named by the load configuration.
    pub fn security_cookie(&self) -> Option<u64> {
        self.t.security_cookie
    }

    /// PE: optional-header `Subsystem` value (`1` is `IMAGE_SUBSYSTEM_NATIVE`, a kernel driver).
    pub fn pe_subsystem(&self) -> Option<u16> {
        self.t.pe_subsystem
    }

    /// True when the loaded image is an ELF relocatable object (`ET_REL`, e.g. a Linux `.ko`
    /// kernel module or `.o` object file).
    pub fn is_relocatable_object(&self) -> bool {
        self.t.is_relocatable_object
    }

    /// Linux kernel module `.modinfo` `key=value` entries, in file order. Empty for other images.
    pub fn modinfo(&self) -> impl ExactSizeIterator<Item = (&str, &str)> + Clone {
        self.t.modinfo.iter().map(|&(k, v)| (self.name(k), self.name(v)))
    }

    /// First `.modinfo` value for `key` (for example `"license"` or `"version"`).
    pub fn modinfo_value(&self, key: &str) -> Option<&str> {
        self.modinfo().find(|&(k, _)| k == key).map(|(_, v)| v)
    }

    /// True when the image identifies itself as a kernel driver: a Windows PE with
    /// `IMAGE_SUBSYSTEM_NATIVE` (`1`), or an ELF `ET_REL` module carrying `.modinfo` or
    /// `init_module`/`cleanup_module`/`.gnu.linkonce.this_module`.
    pub fn is_kernel_driver(&self) -> bool {
        if self.t.pe_subsystem == Some(1) {
            return true;
        }
        if self.t.is_relocatable_object {
            return !self.t.modinfo.is_empty()
                || self.section_by_name(".gnu.linkonce.this_module").is_some()
                || self.symbols().any(|s| matches!(s.name, "init_module" | "cleanup_module"));
        }
        false
    }
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image")
            .field("format", &self.t.format)
            .field("arch", &self.t.arch)
            .field("image_base", &format_args!("{:#x}", self.t.image_base))
            .field("file_size", &self.data().len())
            .finish_non_exhaustive()
    }
}

/// Picks the loader from the magic number.
fn load_tables(data: &[u8]) -> Result<Tables, LoadError> {
    let magic = crate::read::u32(data, 0);
    let builder: Builder<'_> = match (magic, data) {
        (_, [b'M', b'Z', ..]) => pe::load(data)?,
        (_, [0x7f, b'E', b'L', b'F', ..]) => elf::load(data)?,
        (Some(m), _) if macho::is_macho_magic(m) => macho::load(data)?,
        _ => return Err(LoadError::Unsupported { found: describe_unknown(data) }),
    };
    Ok(builder.finish())
}

/// Maximum decompressed size accepted for `.ko.zst` / `.ko.xz` inputs (512 MiB).
const MAX_DECOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;

/// Transparently decompresses a `.ko.zst` or `.ko.xz` stream when the decompressed payload is an
/// ELF file. Returns `Ok(None)` when `data` does not start with a recognised compression magic, or
/// when decompression yields a non-ELF payload (letting `load_tables` report `Unsupported`).
fn maybe_decompress_elf(data: &[u8]) -> Result<Option<Vec<u8>>, LoadError> {
    let (program, args): (&str, &[&str]) = if data.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        ("zstd", &["-d", "-q", "-c"])
    } else if data.starts_with(&[0xfd, 0x37, 0x7a, 0x58, 0x5a, 0x00]) {
        ("xz", &["-d", "-q", "-c"])
    } else {
        return Ok(None);
    };

    use std::io::{Read, Write};
    use std::process::{Command, Stdio};

    let Ok(mut child) = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return Ok(None);
    };

    let mut stdin = child.stdin.take();
    let mut stdout = child.stdout.take();
    let mut out = Vec::new();
    let read_ok = std::thread::scope(|scope| {
        let writer = scope.spawn(move || {
            if let Some(mut s) = stdin.take() {
                let _ = s.write_all(data);
            }
        });
        let read_res = if let Some(s) = stdout.take() {
            s.take(MAX_DECOMPRESSED_BYTES + 1).read_to_end(&mut out).is_ok()
        } else {
            false
        };
        let _ = writer.join();
        read_res
    });
    let status = child.wait().ok();
    if !read_ok || out.len() as u64 > MAX_DECOMPRESSED_BYTES {
        return Ok(None);
    }
    if status.is_some_and(|s| s.success()) && out.starts_with(b"\x7fELF") { Ok(Some(out)) } else { Ok(None) }
}

fn describe_unknown(data: &[u8]) -> String {
    let known: &[(&[u8], &str)] = &[
        (b"!<arch>\n", "ar archive (static library)"),
        (b"!<thin>\n", "thin ar archive"),
        (b"\0asm", "WebAssembly module"),
        (b"PK\x03\x04", "zip archive"),
        (b"\x1f\x8b", "gzip stream"),
        (b"\x28\xb5\x2f\xfd", "zstd stream"),
        (b"\xfd7zXZ\0", "xz stream"),
        (b"#!", "script"),
        (b"dex\n", "Android DEX file"),
        (b"\x64\x86", "COFF object file (x86-64), not a linked image"),
    ];
    if let Some((_, what)) = known.iter().find(|(magic, _)| data.starts_with(magic)) {
        return (*what).to_string();
    }
    match data {
        [] => "empty file".to_string(),
        [a, b, c, d, ..] => format!("unknown format (magic {a:02x} {b:02x} {c:02x} {d:02x})"),
        _ => format!("unknown format ({} bytes)", data.len()),
    }
}
