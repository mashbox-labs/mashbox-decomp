//! The tables an [`Image`](crate::Image) is made of and the builder the three loaders fill.
//!
//! Rows are plain data. A name is a `(offset, length)` reference into the file (or, for the few
//! names that do not exist as one byte range of the file, into a small arena), so building a table
//! never allocates per entry.

use crate::map::AddrMap;
use crate::read;
use crate::types::*;

/// Sentinel for "no address" in row fields. Not 0: address 0 exists in images linked at base 0.
pub(crate) const NO_ADDR: u64 = u64::MAX;
pub(crate) const NO_INDEX: u32 = u32::MAX;

/// Most distinct warnings kept per image. Repeats of a warning only count.
const MAX_WARNINGS: usize = 64;

/// A string reference: `len` bytes at `off` in the file, or in the arena when the top bit of `len`
/// is set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Name {
    off: u32,
    len: u32,
}

const ARENA_BIT: u32 = 1 << 31;

impl Name {
    pub(crate) const EMPTY: Name = Name { off: 0, len: 0 };

    pub(crate) fn is_empty(self) -> bool {
        self.len & !ARENA_BIT == 0
    }
}

pub(crate) struct SectionRow {
    pub name: Name,
    pub segment: Name,
    pub va: u64,
    pub size: u64,
    pub file_off: u64,
    pub file_size: u64,
    pub flags: u64,
    pub kind: SectionKind,
    pub perm: Perm,
    /// False for a section that occupies no address space of its own (ELF `.tbss`).
    pub addressable: bool,
}

pub(crate) struct SymbolRow {
    pub va: u64,
    pub size: u64,
    pub name: Name,
    pub kind: SymbolKind,
    pub binding: Binding,
    pub source: SymbolSource,
}

pub(crate) const IMPORT_WEAK: u8 = 1;
pub(crate) const IMPORT_DELAY: u8 = 2;
pub(crate) const IMPORT_COPY: u8 = 4;

pub(crate) struct ImportRow {
    pub library: Name,
    pub name: Name,
    pub version: Name,
    pub slot: u64,
    pub stub: u64,
    pub defined_at: u64,
    pub addend: i64,
    pub ordinal: u32,
    pub flags: u8,
}

impl ImportRow {
    pub(crate) fn new(library: Name, name: Name, slot: u64) -> ImportRow {
        ImportRow {
            library,
            name,
            version: Name::EMPTY,
            slot,
            stub: NO_ADDR,
            defined_at: NO_ADDR,
            addend: 0,
            ordinal: NO_INDEX,
            flags: 0,
        }
    }
}

pub(crate) struct ExportRow {
    pub name: Name,
    pub forwarder: Option<Name>,
    pub va: u64,
    pub ordinal: u32,
    pub kind: SymbolKind,
}

#[derive(Default)]
pub(crate) struct DebugRows {
    pub codeview: Option<(Name, [u8; 16], u32)>,
    /// File range of the build id.
    pub build_id: Option<(u64, u64)>,
    pub debuglink: Option<(Name, u32)>,
    pub has_dwarf: bool,
    pub uuid: Option<[u8; 16]>,
}

/// Everything an image knows besides its bytes.
pub(crate) struct Tables {
    pub format: Format,
    pub arch: Arch,
    pub abi: Abi,
    pub image_base: u64,
    pub map: AddrMap,
    pub entries: Vec<EntryPoint>,
    pub sections: Vec<SectionRow>,
    /// Indices of the address-bearing sections, sorted by address.
    pub sections_by_va: Vec<u32>,
    pub symbols: Vec<SymbolRow>,
    pub tls_symbols: Vec<SymbolRow>,
    pub libraries: Vec<Name>,
    pub imports: Vec<ImportRow>,
    /// `(slot, import index)` sorted by slot, one entry per slot.
    pub import_slots: Vec<(u64, u32)>,
    /// `(stub, import index)` sorted by stub.
    pub import_stubs: Vec<(u64, u32)>,
    pub exports: Vec<ExportRow>,
    pub pointer_slots: Vec<PointerSlot>,
    pub ifunc_slots: Vec<PointerSlot>,
    pub hints: Vec<FuncHint>,
    pub unwind: Vec<UnwindInfo>,
    pub data_ranges: Vec<DataRange>,
    pub debug: DebugRows,
    pub tls: Option<Tls>,
    pub security_cookie: Option<u64>,
    /// PE load configuration: the slots of Control Flow Guard's check and dispatch functions.
    pub guard_slots: [Option<u64>; 2],
    /// Sorted by handler address.
    pub exception_handlers: Vec<ExceptionHandler>,
    /// Sorted by `(start, parent, kind)`.
    pub funclets: Vec<Funclet>,
    /// Synthesised / relocated backing bytes for mappings when the loader materialises virtual
    /// memory (ELF `ET_REL` relocatable objects). When `None`, mappings index directly into the
    /// raw file.
    pub mapped: Option<Vec<u8>>,
    /// Linux kernel module `.modinfo` `key=value` entries, in file order.
    pub modinfo: Vec<(Name, Name)>,
    /// PE optional-header `Subsystem` value (e.g., `1` for `IMAGE_SUBSYSTEM_NATIVE`).
    pub pe_subsystem: Option<u16>,
    /// True for ELF `ET_REL` relocatable objects (e.g. Linux `.ko` modules).
    pub is_relocatable_object: bool,
    pub arena: String,
    pub warnings: Vec<LoadWarning>,
}

impl Tables {
    fn new(format: Format, arch: Arch, abi: Abi) -> Tables {
        Tables {
            format,
            arch,
            abi,
            image_base: 0,
            map: AddrMap::default(),
            entries: Vec::new(),
            sections: Vec::new(),
            sections_by_va: Vec::new(),
            symbols: Vec::new(),
            tls_symbols: Vec::new(),
            libraries: Vec::new(),
            imports: Vec::new(),
            import_slots: Vec::new(),
            import_stubs: Vec::new(),
            exports: Vec::new(),
            pointer_slots: Vec::new(),
            ifunc_slots: Vec::new(),
            hints: Vec::new(),
            unwind: Vec::new(),
            data_ranges: Vec::new(),
            debug: DebugRows::default(),
            tls: None,
            security_cookie: None,
            guard_slots: [None; 2],
            exception_handlers: Vec::new(),
            funclets: Vec::new(),
            mapped: None,
            modinfo: Vec::new(),
            pe_subsystem: None,
            is_relocatable_object: false,
            arena: String::new(),
            warnings: Vec::new(),
        }
    }

    /// Bytes of a name, given the whole file.
    pub(crate) fn name_bytes<'a>(&'a self, file: &'a [u8], name: Name) -> &'a [u8] {
        let (off, len) = (name.off as usize, (name.len & !ARENA_BIT) as usize);
        let source = if name.len & ARENA_BIT != 0 { self.arena.as_bytes() } else { file };
        source.get(off..off + len).unwrap_or(&[])
    }

    /// A name as text. A name that is not UTF-8 is cut at its first invalid byte.
    pub(crate) fn name<'a>(&'a self, file: &'a [u8], name: Name) -> &'a str {
        let bytes = self.name_bytes(file, name);
        match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => bytes.get(..e.valid_up_to()).and_then(|b| std::str::from_utf8(b).ok()).unwrap_or(""),
        }
    }

    pub(crate) fn import_index_by_slot(&self, slot: u64) -> Option<u32> {
        let i = self.import_slots.binary_search_by_key(&slot, |&(s, _)| s).ok()?;
        self.import_slots.get(i).map(|&(_, index)| index)
    }

    pub(crate) fn pointer_slot(&self, slot: u64) -> Option<u64> {
        let i = self.pointer_slots.binary_search_by_key(&slot, |p| p.slot).ok()?;
        self.pointer_slots.get(i).map(|p| p.target)
    }
}

/// Loader-side view: the file bytes plus the tables being filled.
pub(crate) struct Builder<'d> {
    /// The whole file. The Mach-O loader parses a slice of it but stores whole-file offsets.
    pub data: &'d [u8],
    pub t: Tables,
    /// Bytes of string scanning still allowed, see [`Builder::cstr_in`].
    scan_budget: u64,
}

impl<'d> Builder<'d> {
    pub(crate) fn new(data: &'d [u8], format: Format, arch: Arch, abi: Abi) -> Builder<'d> {
        // Strings of a well-formed file are disjoint, so scanning them all costs at most the file
        // size. The budget only stops a hostile table whose entries all name one huge
        // unterminated region.
        let scan_budget = (data.len() as u64).saturating_mul(4).saturating_add(1 << 16);
        Builder { data, t: Tables::new(format, arch, abi), scan_budget }
    }

    /// Records a skipped piece of the file. Repeats of the same warning are counted, not stored.
    pub(crate) fn warn(&mut self, table: Table, what: &'static str, at: u64) {
        if let Some(w) = self.t.warnings.iter_mut().find(|w| w.table == table && w.what == what) {
            w.count = w.count.saturating_add(1);
        } else if self.t.warnings.len() < MAX_WARNINGS {
            self.t.warnings.push(LoadWarning { table, what, at, count: 1 });
        }
    }

    pub(crate) fn set_mappings(&mut self, raw: Vec<Mapping>) {
        let (map, repairs) = AddrMap::build(raw);
        self.t.map = map;
        for _ in 0..repairs.invalid.min(1) {
            self.warn(Table::Mappings, "empty or address-wrapping mapping dropped", 0);
        }
        if repairs.overlapping > 0 {
            self.warn(Table::Mappings, "overlapping mappings clipped", repairs.first_overlap);
        }
    }

    // ---- names -------------------------------------------------------------------------------

    /// Reference to `bytes` inside `self.data` at file offset `off`, falling back to the arena.
    pub(crate) fn name_ref(&mut self, off: u64, bytes: &[u8]) -> Name {
        let len = bytes.len();
        if len == 0 {
            return Name::EMPTY;
        }
        match (u32::try_from(off), u32::try_from(len)) {
            (Ok(off), Ok(len)) if len < ARENA_BIT => Name { off, len },
            // Past 4 GiB the reference does not fit; keep a copy instead.
            _ => self.arena_name(&String::from_utf8_lossy(bytes)),
        }
    }

    /// Stores a name that is not one byte range of the file.
    pub(crate) fn arena_name(&mut self, s: &str) -> Name {
        let (off, len) = (self.t.arena.len(), s.len());
        match (u32::try_from(off), u32::try_from(len)) {
            (Ok(off), Ok(len)) if len < ARENA_BIT && off < ARENA_BIT => {
                self.t.arena.push_str(s);
                Name { off, len: len | ARENA_BIT }
            }
            _ => Name::EMPTY,
        }
    }

    /// The NUL-terminated string at file offset `off`, not reaching `end`.
    /// `None` when the offset is out of range, the terminator is missing, or the scan budget of
    /// the file is spent.
    pub(crate) fn cstr_in(&mut self, off: u64, end: u64) -> Option<Name> {
        let end = end.min(self.data.len() as u64);
        let bytes = read::slice(self.data, off, end.checked_sub(off)?)?;
        let len = read::cstr_len(bytes)?;
        self.scan_budget = self.scan_budget.checked_sub(len as u64 + 1)?;
        Some(self.name_ref(off, bytes.get(..len)?))
    }

    /// The NUL-terminated string at a virtual address; it must end inside its mapping.
    pub(crate) fn cstr_va(&mut self, va: u64) -> Option<Name> {
        let off = self.t.map.file_offset(va)?;
        let avail = self.t.map.tail(self.data, va)?.len() as u64;
        self.cstr_in(off, off.checked_add(avail)?)
    }

    /// A fixed-width name field at a file offset, cut at its first NUL.
    pub(crate) fn fixed_name(&mut self, off: u64, width: u64) -> Name {
        let Some(field) = read::slice(self.data, off, width) else { return Name::EMPTY };
        let len = field.iter().position(|&b| b == 0).unwrap_or(field.len());
        self.name_ref(off, field.get(..len).unwrap_or(field))
    }

    pub(crate) fn name_bytes(&self, name: Name) -> &[u8] {
        self.t.name_bytes(self.data, name)
    }

    /// Backing bytes for address-space reads (relocated buffer when present, else the raw file).
    pub(crate) fn mapped_data(&self) -> &[u8] {
        self.t.mapped.as_deref().unwrap_or(self.data)
    }

    // ---- address-space reads -----------------------------------------------------------------

    /// `len` file-backed bytes at `va` from the raw file.
    pub(crate) fn va_slice(&self, va: u64, len: u64) -> Option<&'d [u8]> {
        self.t.map.slice(self.data, va, len)
    }

    /// `len` file-backed bytes at `va` from the mapped backing buffer (relocated buffer when
    /// present, else the raw file).
    pub(crate) fn mapped_slice(&self, va: u64, len: u64) -> Option<&[u8]> {
        self.t.map.slice(self.mapped_data(), va, len)
    }

    pub(crate) fn va_u32(&self, va: u64) -> Option<u32> {
        self.t.map.u32(self.mapped_data(), va)
    }

    pub(crate) fn va_u64(&self, va: u64) -> Option<u64> {
        self.t.map.u64(self.mapped_data(), va)
    }

    /// The pointer stored at `va` as the loaded image would see it: the rebased target when `va`
    /// is a pointer slot, the raw bytes otherwise. Needs sorted pointer slots.
    pub(crate) fn va_pointer(&self, va: u64) -> Option<u64> {
        self.t.pointer_slot(va).or_else(|| self.va_u64(va))
    }

    // ---- rows --------------------------------------------------------------------------------

    pub(crate) fn entry(&mut self, va: u64, kind: EntryKind) {
        self.t.entries.push(EntryPoint { va, kind });
    }

    /// Most elements an array of pointers stored in the file can have. Loops over arrays whose
    /// length comes from a header use it: the array may lie in zero-fill, where every read
    /// succeeds and the claimed length is the only bound.
    pub(crate) fn max_pointers(&self) -> u64 {
        self.data.len() as u64 / 8 + 1
    }

    pub(crate) fn hint(&mut self, start: u64, end: u64, source: HintSource, flags: HintFlags) {
        self.t.hints.push(FuncHint { start, end, source, flags, unwind: NO_INDEX });
    }

    pub(crate) fn hint_with_unwind(&mut self, mut hint: FuncHint, unwind: UnwindInfo) {
        if let Ok(index) = u32::try_from(self.t.unwind.len()) {
            hint.unwind = index;
            self.t.unwind.push(unwind);
        }
        self.t.hints.push(hint);
    }

    /// Records `[va, va + size)` as data if it lies in executable memory.
    pub(crate) fn data_in_code(&mut self, va: u64, size: u64, kind: DataKind) {
        if size > 0 && self.t.map.is_executable(va) {
            self.t.data_ranges.push(DataRange { va, size, kind });
        }
    }

    /// Sorts the pointer slots and drops duplicates (the first record of a slot wins).
    pub(crate) fn sort_pointer_slots(&mut self) {
        let slots = &mut self.t.pointer_slots;
        if !slots.is_sorted_by(|a, b| a.slot < b.slot) {
            slots.sort_by_key(|p| p.slot);
            slots.dedup_by_key(|p| p.slot);
        }
    }

    /// Builds the slot index of the imports pushed so far.
    pub(crate) fn index_import_slots(&mut self) {
        let mut index: Vec<(u64, u32)> =
            self.t.imports.iter().enumerate().map(|(i, imp)| (imp.slot, i as u32)).collect();
        index.sort_unstable();
        index.dedup_by_key(|&mut (slot, _)| slot);
        self.t.import_slots = index;
    }

    /// Attaches a callable stub to an import.
    pub(crate) fn stub(&mut self, stub: u64, import: u32) {
        if let Some(row) = self.t.imports.get_mut(import as usize) {
            if row.stub == NO_ADDR {
                row.stub = stub;
            }
            self.t.import_stubs.push((stub, import));
        }
    }

    /// Sorts and indexes every table. Loaders call it last.
    pub(crate) fn finish(mut self) -> Tables {
        self.sort_pointer_slots();
        self.index_import_slots();
        let t = &mut self.t;

        // Entry points keep their order; an address listed twice for the same reason counts once.
        let mut order: Vec<u32> = (0..t.entries.len() as u32).collect();
        let key = |&i: &u32| t.entries.get(i as usize).map(|e| (e.va, e.kind));
        order.sort_by_key(key);
        order.dedup_by_key(|i| key(i));
        order.sort_unstable();
        t.entries = order.iter().filter_map(|&i| t.entries.get(i as usize).copied()).collect();

        t.import_stubs.sort_unstable();
        t.import_stubs.dedup_by_key(|&mut (stub, _)| stub);
        t.ifunc_slots.sort_unstable();
        t.ifunc_slots.dedup_by_key(|p| p.slot);

        let mut by_va: Vec<u32> = (0..t.sections.len() as u32)
            .filter(|&i| t.sections.get(i as usize).is_some_and(|s| s.size > 0 && s.addressable))
            .collect();
        by_va.sort_by_key(|&i| t.sections.get(i as usize).map(|s| s.va));
        t.sections_by_va = by_va;

        // Function symbols are hints too; they are added here so every format gets the same rule.
        for s in &t.symbols {
            if s.kind == SymbolKind::Function && t.map.is_executable(s.va) {
                let end = if s.size > 0 { s.va.saturating_add(s.size) } else { 0 };
                t.hints.push(FuncHint {
                    start: s.va,
                    end,
                    source: HintSource::Symbol,
                    flags: HintFlags::NONE,
                    unwind: NO_INDEX,
                });
            }
        }
        // The first symbol at an address is the preferred one: functions before objects, global
        // before weak before local, then table order (the sort is stable).
        t.symbols.sort_by_key(|s| (s.va, s.kind, s.binding, s.source));
        t.hints.sort_by_key(|h| (h.start, h.source, h.end));
        t.hints.dedup_by_key(|h| (h.start, h.source, h.end));

        t.data_ranges.sort_by_key(|r| (r.va, r.size));
        t.data_ranges.dedup();
        self.t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn builder(data: &[u8]) -> Builder<'_> {
        Builder::new(data, Format::Elf, Arch::X86_64, Abi::SysV)
    }

    #[test]
    fn names_reference_the_file_or_the_arena() {
        let data = b"\0main\0caf\xc3\xa9\0bad\xff\xfename\0unterminated";
        let mut b = builder(data);
        let main = b.cstr_in(1, u64::MAX).unwrap();
        let cafe = b.cstr_in(6, u64::MAX).unwrap();
        let bad = b.cstr_in(12, u64::MAX).unwrap();
        let built = b.arena_name("assembled");
        assert_eq!(b.cstr_in(0, u64::MAX), Some(Name::EMPTY));
        assert_eq!(b.cstr_in(22, u64::MAX), None, "no terminator");
        assert_eq!(b.cstr_in(1, 4), None, "the terminator is outside the table");
        assert_eq!(b.cstr_in(1, 6), Some(main));
        assert_eq!(b.cstr_in(99, u64::MAX), None);
        let fixed = b.fixed_name(1, 8);
        let t = b.finish();
        assert_eq!(t.name(data, main), "main");
        assert_eq!(t.name(data, fixed), "main", "cut at the first NUL");
        assert_eq!(t.name(data, cafe), "café");
        // Not UTF-8: the text stops at the first invalid byte; the bytes are all there.
        assert_eq!(t.name(data, bad), "bad");
        assert_eq!(t.name_bytes(data, bad), b"bad\xff\xfename");
        assert_eq!(t.name(data, built), "assembled");
        assert_eq!(t.name(data, Name::EMPTY), "");
        assert!(Name::EMPTY.is_empty() && !main.is_empty() && !built.is_empty());
    }

    #[test]
    fn string_scanning_has_a_budget() {
        // 100 KB without a terminator until the very end: a table naming it again and again
        // must not rescan it each time.
        let mut data = vec![b'x'; 100_000];
        data.push(0);
        let mut b = builder(&data);
        let mut scans = 0;
        while b.cstr_in(0, u64::MAX).is_some() {
            scans += 1;
            assert!(scans < 100, "the budget never ran out");
        }
        assert!(scans >= 4, "legitimate strings are never refused: {scans}");
        // What is left of the budget still serves short strings: it counts bytes, not calls.
        assert!(b.cstr_in(99_999, u64::MAX).is_some());
    }

    #[test]
    fn warnings_are_counted_and_capped() {
        let data = [];
        let mut b = builder(&data);
        for at in 0..1000 {
            b.warn(Table::Symbols, "bad symbol", at);
        }
        b.warn(Table::Imports, "bad symbol", 7);
        assert_eq!(
            b.t.warnings,
            [
                LoadWarning { table: Table::Symbols, what: "bad symbol", at: 0, count: 1000 },
                LoadWarning { table: Table::Imports, what: "bad symbol", at: 7, count: 1 },
            ]
        );
        assert_eq!(b.t.warnings[0].to_string(), "Symbols: bad symbol (at 0x0, 1000 records)");
        assert_eq!(b.t.warnings[1].to_string(), "Imports: bad symbol (at 0x7)");
        // Distinct warnings stop being stored at the cap.
        static TEXTS: [&str; 80] = ["w"; 80];
        let tables = [Table::Headers, Table::Mappings, Table::Sections, Table::Dynamic, Table::Exports];
        for (i, text) in TEXTS.iter().enumerate() {
            // The same text under different tables and distinct texts are distinct warnings.
            b.warn(tables[i % tables.len()], if i < 40 { text } else { "v" }, i as u64);
        }
        assert!(b.t.warnings.len() <= MAX_WARNINGS);
    }

    #[test]
    fn finish_sorts_and_indexes() {
        let data = b"\0a\0b\0c\0";
        let mut b = builder(data);
        b.set_mappings(vec![Mapping {
            va: 0x1000,
            mem_size: 0x1000,
            file_off: 0,
            file_size: 7,
            perm: Perm::R.union(Perm::X),
        }]);
        let names: Vec<Name> = [1, 3, 5].iter().map(|&off| b.cstr_in(off, u64::MAX).unwrap()).collect();
        let symbol = |va, name, kind, binding, source| SymbolRow { va, size: 4, name, kind, binding, source };
        let (f, o) = (SymbolKind::Function, SymbolKind::Object);
        b.t.symbols.push(symbol(0x1010, names[0], o, Binding::Global, SymbolSource::ElfSymtab));
        b.t.symbols.push(symbol(0x1010, names[1], f, Binding::Local, SymbolSource::ElfSymtab));
        b.t.symbols.push(symbol(0x1010, names[2], f, Binding::Global, SymbolSource::ElfDynsym));
        b.t.symbols.push(symbol(0x1000, names[2], f, Binding::Weak, SymbolSource::ElfSymtab));
        b.t.symbols.push(symbol(0x5000, names[0], f, Binding::Global, SymbolSource::ElfSymtab));
        for (slot, target) in [(0x30, 3), (0x10, 1), (0x10, 9), (0x20, 2)] {
            b.t.pointer_slots.push(PointerSlot { slot, target });
        }
        b.t.imports.push(ImportRow::new(Name::EMPTY, names[0], 0x2008));
        b.t.imports.push(ImportRow::new(Name::EMPTY, names[1], 0x2000));
        b.t.imports.push(ImportRow::new(Name::EMPTY, names[2], 0x2008));
        b.stub(0x1100, 1);
        b.stub(0x1080, 1);
        b.stub(0x1080, 0);
        b.stub(0x1200, 99);
        for (va, kind) in
            [(0x1010, EntryKind::InitArray), (0x1000, EntryKind::Main), (0x1010, EntryKind::InitArray)]
        {
            b.entry(va, kind);
        }
        b.hint(0x1010, 0, HintSource::FunctionStarts, HintFlags::NONE);
        b.data_in_code(0x1020, 8, DataKind::Data);
        b.data_in_code(0x1020, 8, DataKind::Data);
        b.data_in_code(0x9000, 8, DataKind::Data);
        b.data_in_code(0x1030, 0, DataKind::Data);
        let t = b.finish();

        // Symbols: by address; at one address functions first, then global before local.
        let order: Vec<_> = t.symbols.iter().map(|s| (s.va, t.name(data, s.name))).collect();
        assert_eq!(order, [(0x1000, "c"), (0x1010, "c"), (0x1010, "b"), (0x1010, "a"), (0x5000, "a")]);
        // Pointer slots: sorted, the first record of a slot wins.
        assert_eq!(
            t.pointer_slots.iter().map(|p| (p.slot, p.target)).collect::<Vec<_>>(),
            [(0x10, 1), (0x20, 2), (0x30, 3)]
        );
        assert_eq!((t.pointer_slot(0x20), t.pointer_slot(0x28)), (Some(2), None));
        // Import slots: one entry per slot, the first import of a slot wins.
        assert_eq!(t.import_slots, [(0x2000, 1), (0x2008, 0)]);
        assert_eq!((t.import_index_by_slot(0x2008), t.import_index_by_slot(0x2004)), (Some(0), None));
        // Stubs: sorted; an import keeps its first stub; a stub for no import is ignored.
        assert_eq!(t.import_stubs, [(0x1080, 0), (0x1100, 1)]);
        assert_eq!((t.imports[0].stub, t.imports[1].stub, t.imports[2].stub), (0x1080, 0x1100, NO_ADDR));
        // Entry points keep their order without repeats.
        assert_eq!(t.entries.iter().map(|e| e.va).collect::<Vec<_>>(), [0x1010, 0x1000]);
        // Hints: executable function symbols are added; sorted by start, then source.
        let hints: Vec<_> = t.hints.iter().map(|h| (h.start, h.end, h.source)).collect();
        assert_eq!(
            hints,
            [
                (0x1000, 0x1004, HintSource::Symbol),
                (0x1010, 0, HintSource::FunctionStarts),
                (0x1010, 0x1014, HintSource::Symbol)
            ],
            "the function symbol outside executable memory is not a hint; equal hints are merged"
        );
        assert_eq!(t.data_ranges, [DataRange { va: 0x1020, size: 8, kind: DataKind::Data }]);
    }
}
