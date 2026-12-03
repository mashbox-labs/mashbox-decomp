//! The whole-program data index: strings, globals, vtables and cross references.
//!
//! Built in two steps. [`Statics`] needs only the image: the string runs and the vtable runs
//! (the pipeline builds it before the function phase, so that the emitter's string literals and
//! the function headers can use it). [`DataIndex::build`] adds what the functions' IR says: one
//! sorted list of [`Use`]s per function, merged in function order, so the result does not depend
//! on the order in which the functions were processed.

use fd_image::SectionKind;
use rayon::prelude::*;

use crate::scan::{RefKinds, Use};
use crate::strings::{self, Encoding, MAX_RUN, MIN_REFERENCED, Run};
use crate::view::View;
use crate::vtables::{Evidence, Vtables};

/// Longest string the emitter prints as a literal, in bytes.
pub const MAX_LITERAL: usize = 4096;
/// Shortest string the emitter prints as a literal, in bytes.
pub const MIN_LITERAL: usize = 4;

/// What the image alone says: string runs and vtable runs.
#[derive(Clone, Debug, Default)]
pub struct Statics {
    pub runs: Vec<Run>,
    pub vtables: Vtables,
}

impl Statics {
    pub fn build(view: &View<'_>) -> Statics {
        let (runs, vtables) = rayon::join(|| strings::scan(view), || Vtables::find(view));
        Statics { runs, vtables }
    }

    /// The bytes of the UTF-8 string literal at `va` as the emitter prints it: `va` starts a run
    /// or a character of one, in a read-only data section of a mapping that is not writable, and
    /// the text from `va` to the run's end is [`MIN_LITERAL`] to [`MAX_LITERAL`] bytes.
    pub fn string_literal<'a>(&self, view: &View<'a>, va: u64) -> Option<&'a [u8]> {
        let run = strings::run_containing(&self.runs, va).filter(|r| r.encoding == Encoding::Utf8)?;
        let len = (run.end() - va) as usize;
        if !(MIN_LITERAL..=MAX_LITERAL).contains(&len) || !read_only_data(view, va) {
            return None;
        }
        let text = view.bytes_from(va).get(..len)?;
        // Not inside a multi-byte character.
        (text.first().is_some_and(|&b| b & 0xc0 != 0x80)).then_some(text)
    }
}

/// `va` is in a read-only data section of a mapping that is not writable.
pub fn read_only_data(view: &View<'_>, va: u64) -> bool {
    view.section_at(va).is_some_and(|s| s.kind == SectionKind::ReadOnlyData)
        && view.region_at(va).is_some_and(|r| r.perm.readable() && !r.perm.writable())
}

/// The string that starts at `va`, read from the image: a UTF-8 text of at least
/// [`MIN_REFERENCED`] characters up to a NUL, else (at an even address) a UTF-16LE one; its
/// length in bytes.
pub fn string_at(view: &View<'_>, va: u64) -> Option<(u32, Encoding)> {
    let bytes = view.bytes_from(va);
    let bytes = &bytes[..bytes.len().min(MAX_RUN as usize + 2)];
    let mut i = 0;
    let mut chars = 0;
    while let Some(&b) = bytes.get(i) {
        if b == 0 {
            if chars >= MIN_REFERENCED {
                return Some((i as u32, Encoding::Utf8));
            }
            break;
        }
        let Some(n) = strings::utf8_char(&bytes[i..]) else { break };
        i += n;
        chars += 1;
    }
    if !va.is_multiple_of(2) {
        return None;
    }
    let units = bytes.as_chunks::<2>().0.iter().map(|&p| u16::from_le_bytes(p));
    for (count, unit) in units.enumerate() {
        let count = count as u32;
        if unit == 0 {
            return (count >= MIN_REFERENCED).then_some((2 * count, Encoding::Utf16));
        }
        if !matches!(unit, 0x09 | 0x0a | 0x0d | 0x20..=0x7e | 0xa0..=0xff) {
            return None;
        }
    }
    None
}

/// One string of the index.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StringEntry {
    pub va: u64,
    /// Bytes, without the terminator.
    pub len: u32,
    pub encoding: Encoding,
    /// Some function uses the address (else: found by scanning, plausible text).
    pub referenced: bool,
    /// In writable data: the program may change it.
    pub writable: bool,
}

/// One global: an address in a data section that code reads, writes or takes (a sized object
/// symbol stands for every address inside it).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Global {
    pub va: u64,
    pub section: SectionKind,
    /// In a mapping the loader makes read-only after relocating.
    pub relro: bool,
    /// The object symbol's size; 0 when there is no sized symbol.
    pub size: u64,
    /// Access widths (see [`crate::scan::widths`]).
    pub widths: u8,
    /// Union of the uses of the global and of every address inside it.
    pub kinds: RefKinds,
}

impl Global {
    pub fn written(&self) -> bool {
        self.kinds.contains(RefKinds::WRITE)
    }

    pub fn read(&self) -> bool {
        self.kinds.contains(RefKinds::READ)
    }
}

/// One use of an address by a function.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Xref {
    /// The function's index (its `FuncId`).
    pub function: u32,
    pub va: u64,
    pub kinds: RefKinds,
    pub widths: u8,
}

#[derive(Clone, Debug, Default)]
pub struct DataIndex {
    pub strings: Vec<StringEntry>,
    pub globals: Vec<Global>,
    pub vtables: Vtables,
    /// Sorted by function, then address.
    pub xrefs: Vec<Xref>,
    /// Indices into `xrefs`, sorted by address, then function.
    by_target: Vec<u32>,
    /// `xrefs[starts[f]..starts[f + 1]]` are function `f`'s.
    starts: Vec<u32>,
}

impl DataIndex {
    /// Merges the uses of every function (`uses[f]` sorted by address, as
    /// [`scan_function`](crate::scan_function) leaves them) with what the image says.
    pub fn build(view: &View<'_>, statics: Statics, uses: &[&[Use]]) -> DataIndex {
        let Statics { runs, mut vtables, .. } = statics;
        let total: usize = uses.iter().map(|u| u.len()).sum();
        let mut xrefs = Vec::with_capacity(total);
        let mut starts = Vec::with_capacity(uses.len() + 1);
        for (f, list) in uses.iter().enumerate() {
            starts.push(xrefs.len() as u32);
            xrefs.extend(list.iter().map(|u| Xref {
                function: f as u32,
                va: u.va,
                kinds: u.kinds,
                widths: u.widths,
            }));
        }
        starts.push(xrefs.len() as u32);
        let mut by_target: Vec<u32> = (0..xrefs.len() as u32).collect();
        by_target.par_sort_unstable_by_key(|&i| {
            let x = &xrefs[i as usize];
            (x.va, x.function)
        });

        // Per referenced address: the union of its uses.
        let mut targets: Vec<(u64, RefKinds, u8)> = Vec::new();
        for &i in &by_target {
            let x = &xrefs[i as usize];
            match targets.last_mut() {
                Some(last) if last.0 == x.va => {
                    last.1 = last.1.union(x.kinds);
                    last.2 |= x.widths;
                }
                _ => targets.push((x.va, x.kinds, x.widths)),
            }
        }
        let classified: Vec<Target> =
            targets.par_iter().map(|&(va, kinds, widths)| classify(view, va, kinds, widths)).collect();

        let mut referenced = Vec::new();
        let mut globals: Vec<Global> = Vec::new();
        for (&(va, kinds, _), class) in targets.iter().zip(&classified) {
            if kinds.contains(RefKinds::STORED) {
                vtables.mark_stored(va);
            }
            match *class {
                Target::String(entry) => referenced.push(entry),
                Target::Global(global) => globals.push(global),
                Target::Other => {}
            }
        }
        // A string some function uses as a table is a global of that function too.
        for list in uses {
            for u in list.iter() {
                let Ok(i) = targets.binary_search_by_key(&u.va, |t| t.0) else { continue };
                if let Target::String(s) = classified[i]
                    && used_as_table(list, s.va, s.len as usize, s.encoding)
                    && let Target::Global(global) = classify_as(view, u.va, u.kinds, u.widths, false)
                {
                    globals.push(global);
                }
            }
        }
        globals.sort_by_key(|g| g.va);
        globals.dedup_by(|later, kept| {
            if later.va != kept.va {
                return false;
            }
            kept.widths |= later.widths;
            kept.kinds = kept.kinds.union(later.kinds);
            true
        });

        referenced.sort_by_key(|s| (s.va, s.encoding));
        split_adjacent_strings(view, &mut referenced);

        // Scanned strings nobody references, where they are plausible text.
        let scanned: Vec<StringEntry> = runs
            .par_iter()
            .filter(|run| referenced.binary_search_by_key(&run.va, |s: &StringEntry| s.va).is_err())
            .filter(|run| {
                view.bytes_from(run.va)
                    .get(..run.len as usize)
                    .is_some_and(|t| strings::plausible(t, run.encoding))
            })
            .map(|run| StringEntry {
                va: run.va,
                len: run.len,
                encoding: run.encoding,
                referenced: false,
                writable: view.region_at(run.va).is_some_and(|r| r.perm.writable()),
            })
            .collect();
        let mut strings = referenced;
        strings.extend(scanned);
        strings.sort_by_key(|s| (s.va, s.encoding));
        strings.dedup_by_key(|s| s.va);

        DataIndex { strings, globals, vtables, xrefs, by_target, starts }
    }

    /// The uses of function `f`, by address.
    pub fn uses_of(&self, f: u32) -> &[Xref] {
        let (Some(&a), Some(&b)) = (self.starts.get(f as usize), self.starts.get(f as usize + 1)) else {
            return &[];
        };
        &self.xrefs[a as usize..b as usize]
    }

    /// The uses of the addresses in `[lo, hi)`, by address then function.
    pub fn uses_in(&self, lo: u64, hi: u64) -> impl Iterator<Item = &Xref> + '_ {
        let a = self.by_target.partition_point(|&i| self.xrefs[i as usize].va < lo);
        let b = self.by_target.partition_point(|&i| self.xrefs[i as usize].va < hi).max(a);
        self.by_target[a..b].iter().map(|&i| &self.xrefs[i as usize])
    }

    /// The uses of `va`.
    pub fn uses_at(&self, va: u64) -> impl Iterator<Item = &Xref> + '_ {
        self.uses_in(va, va.saturating_add(1))
    }

    pub fn string(&self, va: u64) -> Option<&StringEntry> {
        self.strings.binary_search_by_key(&va, |s| s.va).ok().map(|i| &self.strings[i])
    }

    pub fn global(&self, va: u64) -> Option<&Global> {
        self.globals.binary_search_by_key(&va, |g| g.va).ok().map(|i| &self.globals[i])
    }

    /// The global that `va` is or lies in (a sized symbol's interior).
    pub fn global_containing(&self, va: u64) -> Option<&Global> {
        let i = self.globals.partition_point(|g| g.va <= va).checked_sub(1)?;
        let g = &self.globals[i];
        (g.va == va || va - g.va < g.size).then_some(g)
    }

    /// The tables listed: those with evidence.
    pub fn listed_vtables(&self) -> impl Iterator<Item = &crate::Vtable> + '_ {
        self.vtables.tables.iter().filter(|t| !t.evidence.is_empty())
    }

    /// The functions that store the address point of the table at `va` (constructor and
    /// destructor candidates), by function.
    pub fn installers(&self, va: u64) -> impl Iterator<Item = u32> + '_ {
        self.uses_at(va).filter(|x| x.kinds.contains(RefKinds::STORED)).map(|x| x.function)
    }

    /// Counts for reports: (referenced strings, scanned strings).
    pub fn string_counts(&self) -> (usize, usize) {
        let referenced = self.strings.iter().filter(|s| s.referenced).count();
        (referenced, self.strings.len() - referenced)
    }
}

/// Split concatenated non-NUL-terminated string blobs (such as packed Rust `&str` literals in
/// `.rdata`/`.rodata`) at interior referenced string boundaries while preserving classic C
/// suffix-merged strings (e.g. `"hello, world"` + `"world"`).
pub fn split_adjacent_strings(view: &View<'_>, strings: &mut [StringEntry]) {
    let mut i = 0;
    while i < strings.len() {
        let enc = strings[i].encoding;
        let end = strings[i].va + u64::from(strings[i].len);
        // Find all entries with the same encoding that share this exact NUL-terminated end.
        let mut j = i + 1;
        while j < strings.len()
            && strings[j].encoding == enc
            && strings[j].va < end
            && strings[j].va + u64::from(strings[j].len) == end
        {
            j += 1;
        }
        let group_len = j - i;
        if group_len >= 2 {
            let unit = u64::from(enc.unit());
            let min_bytes = u64::from(MIN_REFERENCED) * unit;
            for k in i..(j - 1) {
                let va = strings[k].va;
                let next_va = strings[k + 1].va;
                let span = next_va.saturating_sub(va);
                if span < min_bytes {
                    continue;
                }
                let prev_is_space = match enc {
                    Encoding::Utf8 => {
                        view.bytes_from(next_va - 1).first().is_some_and(|b| b.is_ascii_whitespace())
                    }
                    Encoding::Utf16 => view.bytes_from(next_va - 2).get(..2).is_some_and(|p| {
                        matches!(u16::from_le_bytes([p[0], p[1]]), 0x09 | 0x0a | 0x0d | 0x20)
                    }),
                };
                if group_len >= 3 || !prev_is_space {
                    strings[k].len = span as u32;
                }
            }
        }
        i = j;
    }
}

impl DataIndex {
    /// Tables listed, and how many have each kind of evidence.
    pub fn vtable_counts(&self) -> (usize, [usize; Evidence::NAMES.len()]) {
        let mut by = [0; Evidence::NAMES.len()];
        let mut n = 0;
        for t in self.listed_vtables() {
            n += 1;
            for (k, &(e, _)) in Evidence::NAMES.iter().enumerate() {
                if t.evidence.contains(e) {
                    by[k] += 1;
                }
            }
        }
        (n, by)
    }
}

/// What a referenced address is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    String(StringEntry),
    Global(Global),
    /// Code, loader data, or a call target.
    Other,
}

/// What a referenced address is: a string (in a data section, text up to a NUL, and not the
/// inside of a data object symbol), a global (an address in a data section), or neither (code,
/// loader data). `kinds` and `widths` are the uses of `va`.
pub fn classify(view: &View<'_>, va: u64, kinds: RefKinds, widths: u8) -> Target {
    classify_as(view, va, kinds, widths, true)
}

/// [`classify`] for a function's use of `va` among its `uses` (by address): a string that the
/// function uses as a table ([`used_as_table`]) is a global.
pub fn classify_use(view: &View<'_>, uses: &[Use], va: u64, kinds: RefKinds, widths: u8) -> Target {
    match classify(view, va, kinds, widths) {
        Target::String(s) if used_as_table(uses, s.va, s.len as usize, s.encoding) => {
            classify_as(view, va, kinds, widths, false)
        }
        other => other,
    }
}

/// Whether a function whose uses are `uses` (by address) uses the `len` bytes of text at `va`
/// (and its terminator) as a table rather than as characters: it reads or writes them wider
/// than a character, or computes an address from the text's start with an index scaled past
/// one byte ([`RefKinds::INDEXED`] without an access); or the text is UTF-16 and the function
/// indexes it at all (measured against the PDBs of three MSVC games: 34 indexed UTF-16 runs, all
/// tables of 16-bit values). Such bytes print as a global (DATA.md section 2, "Strings").
pub fn used_as_table(uses: &[Use], va: u64, len: usize, encoding: Encoding) -> bool {
    let char_bytes: u8 = if encoding == Encoding::Utf16 { 2 } else { 1 };
    let end = va.saturating_add(len as u64 + u64::from(char_bytes));
    let first = uses.partition_point(|u| u.va < va);
    let narrow = char_bytes | (char_bytes - 1);
    uses[first..].iter().take_while(|u| u.va < end).any(|u| {
        let indexed = u.va == va && u.kinds.contains(RefKinds::INDEXED);
        u.widths & !narrow != 0 || (indexed && (u.widths == 0 || char_bytes > 1))
    })
}

fn classify_as(view: &View<'_>, va: u64, kinds: RefKinds, widths: u8, text: bool) -> Target {
    let Some(section) = view.section_at(va) else { return Target::Other };
    // An import slot holds the import, not a variable of the program.
    if !view.runtime_slots_in(va, va.saturating_add(1)).is_empty() {
        return Target::Other;
    }
    let data_like = RefKinds::READ
        .union(RefKinds::WRITE)
        .union(RefKinds::ADDRESS)
        .union(RefKinds::ARG)
        .union(RefKinds::STORED);
    if !kinds.intersects(data_like) {
        return Target::Other;
    }
    let region = view.region_at(va);
    let writable = region.is_some_and(|r| r.perm.writable());
    let symbol = view
        .symbol_containing(va)
        .filter(|s| s.object)
        .or_else(|| view.symbols_at(va).iter().find(|s| s.object));
    match section.kind {
        SectionKind::ReadOnlyData | SectionKind::Data
            if symbol.is_none() || !kinds.intersects(RefKinds::WRITE) =>
        {
            if text
                && symbol.is_none()
                && let Some((len, encoding)) = string_at(view, va)
            {
                return Target::String(StringEntry { va, len, encoding, referenced: true, writable });
            }
        }
        SectionKind::ReadOnlyData | SectionKind::Data | SectionKind::Bss => {}
        _ => return Target::Other,
    }
    if !matches!(section.kind, SectionKind::ReadOnlyData | SectionKind::Data | SectionKind::Bss) {
        return Target::Other;
    }
    let (start, size) = match symbol {
        Some(s) => (s.va, s.size),
        None => (va, 0),
    };
    Target::Global(Global {
        va: start,
        section: section.kind,
        relro: region.is_some_and(|r| r.perm.contains(fd_image::Perm::RELRO)),
        size,
        widths,
        kinds,
    })
}

#[cfg(test)]
mod tests {
    use fd_image::Perm;

    use super::*;

    #[test]
    fn text_used_as_a_table() {
        let u = |va: u64, kinds: RefKinds, widths: u8| Use { va, kinds, widths };
        let read = RefKinds::READ;
        let indexed = RefKinds::READ.union(RefKinds::ADDRESS).union(RefKinds::INDEXED);
        // Characters read a byte at a time, or passed: text.
        assert!(!used_as_table(&[u(0x100, indexed, 1)], 0x100, 4, Encoding::Utf8));
        assert!(!used_as_table(&[u(0x100, RefKinds::ARG, 0)], 0x100, 4, Encoding::Utf8));
        // Four bytes at a time, at the start or inside (up to the terminator): a table.
        assert!(used_as_table(&[u(0x100, indexed, 4)], 0x100, 2, Encoding::Utf8));
        assert!(used_as_table(&[u(0x100, RefKinds::ARG, 0), u(0x102, read, 4)], 0x100, 2, Encoding::Utf8));
        assert!(!used_as_table(&[u(0x100, RefKinds::ARG, 0), u(0x104, read, 4)], 0x100, 2, Encoding::Utf8));
        // A base with a scaled index and no access of its own.
        assert!(used_as_table(
            &[u(0x100, RefKinds::ADDRESS.union(RefKinds::INDEXED), 0)],
            0x100,
            2,
            Encoding::Utf8
        ));
        // UTF-16: indexed at all is a table; two bytes at a time otherwise are characters.
        assert!(used_as_table(&[u(0x100, indexed, 2)], 0x100, 8, Encoding::Utf16));
        assert!(!used_as_table(&[u(0x100, read, 2)], 0x100, 8, Encoding::Utf16));
    }

    fn view(rodata: &[u8], data: &[u8]) -> View<'static> {
        let rodata: &'static [u8] = Box::leak(rodata.to_vec().into_boxed_slice());
        let data: &'static [u8] = Box::leak(data.to_vec().into_boxed_slice());
        View::new(0)
            .with_region(0x1000, 0x100, &[], Perm::R.union(Perm::X))
            .with_section(".text", 0x1000, 0x100, SectionKind::Code)
            .with_function(0x1000)
            .with_function(0x1010)
            .with_region(0x2000, rodata.len() as u64, rodata, Perm::R)
            .with_section(".rodata", 0x2000, rodata.len() as u64, SectionKind::ReadOnlyData)
            .with_region(0x3000, 0x100, data, Perm::R.union(Perm::W))
            .with_section(".data", 0x3000, data.len() as u64, SectionKind::Data)
            .with_section(".bss", 0x3000 + data.len() as u64, 0x100 - data.len() as u64, SectionKind::Bss)
    }

    fn use_(va: u64, kinds: RefKinds, widths: u8) -> Use {
        Use { va, kinds, widths }
    }

    #[test]
    fn strings_globals_and_xrefs() {
        let rodata = b"player_health\0rb\0\x01\x02\x03\x04\x05\x06\x07\x08unused text\0@@@@\0";
        let v = view(rodata, &[0u8; 0x10]);
        let statics = Statics::build(&v);
        let f0 = [
            use_(0x2000, RefKinds::ARG, 0),
            use_(0x200e, RefKinds::ADDRESS, 0),
            use_(0x3008, RefKinds::WRITE, 4),
        ];
        let f1 = [
            use_(0x1000, RefKinds::CALL, 0),
            use_(0x2000, RefKinds::ARG, 0),
            use_(0x2011, RefKinds::READ, 8),
            use_(0x3008, RefKinds::READ, 4),
            use_(0x3020, RefKinds::READ, 1),
        ];
        let index = DataIndex::build(&v, statics, &[&f0, &f1]);
        let strings: Vec<_> = index.strings.iter().map(|s| (s.va, s.len, s.referenced)).collect();
        // "player_health" and "rb" are referenced; "unused text" is plausible; "@@@@" is not.
        assert_eq!(strings, vec![(0x2000, 13, true), (0x200e, 2, true), (0x2019, 11, false)]);
        let globals: Vec<_> =
            index.globals.iter().map(|g| (g.va, g.section, g.widths, format!("{:?}", g.kinds))).collect();
        assert_eq!(
            globals,
            vec![
                (0x2011, SectionKind::ReadOnlyData, 8, "read".to_string()),
                (0x3008, SectionKind::Data, 4, "read|write".to_string()),
                (0x3020, SectionKind::Bss, 1, "read".to_string()),
            ]
        );
        assert_eq!(index.uses_at(0x2000).map(|x| x.function).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(index.uses_of(1).len(), 5);
        assert_eq!(index.string_counts(), (2, 1));
    }

    #[test]
    fn a_sized_object_stands_for_its_interior() {
        let v = view(b"\0\0\0\0\0\0\0\0", &[0u8; 0x40]).with_symbol(0x3010, 0x20, "table", true);
        let statics = Statics::build(&v);
        let f0 = [
            use_(0x3010, RefKinds::READ, 8),
            use_(0x3018, RefKinds::WRITE, 4),
            use_(0x3030, RefKinds::READ, 2),
        ];
        let index = DataIndex::build(&v, statics, &[&f0]);
        let globals: Vec<_> = index.globals.iter().map(|g| (g.va, g.size, g.widths)).collect();
        assert_eq!(globals, vec![(0x3010, 0x20, 8 | 4), (0x3030, 0, 2)]);
        assert_eq!(index.global_containing(0x301c).map(|g| g.va), Some(0x3010));
        assert!(index.global(0x3018).is_none());
    }

    #[test]
    fn emitter_literals_follow_the_old_rule() {
        let v = view(b"\x01hello world\0caf\xc3\xa9!\0ab\0", &[0u8; 8]);
        let statics = Statics::build(&v);
        assert_eq!(statics.string_literal(&v, 0x2001), Some(&b"hello world"[..]));
        assert_eq!(statics.string_literal(&v, 0x2007), Some(&b"world"[..]), "a suffix (merged strings)");
        assert_eq!(statics.string_literal(&v, 0x2009), None, "fewer than 4 bytes");
        assert_eq!(statics.string_literal(&v, 0x2010), None, "inside a character");
        assert_eq!(statics.string_literal(&v, 0x200d), Some("caf\u{e9}!".as_bytes()));
        assert_eq!(statics.string_literal(&v, 0x2014), None);
        let data = view(b"", b"writable\0");
        let statics = Statics::build(&data);
        assert_eq!(statics.string_literal(&data, 0x3000), None, "writable data can change");
    }

    #[test]
    fn splits_concatenated_rust_strings_but_keeps_c_suffixes() {
        let packed = b"AlphaErrorBetaErrorGammaError\0hello, world\0";
        let v = view(packed, &[0u8; 8]);
        let mut entries = vec![
            StringEntry { va: 0x2000, len: 29, encoding: Encoding::Utf8, referenced: true, writable: false },
            StringEntry { va: 0x200a, len: 19, encoding: Encoding::Utf8, referenced: true, writable: false },
            StringEntry { va: 0x2013, len: 10, encoding: Encoding::Utf8, referenced: true, writable: false },
            StringEntry { va: 0x201e, len: 12, encoding: Encoding::Utf8, referenced: true, writable: false },
            StringEntry { va: 0x2025, len: 5, encoding: Encoding::Utf8, referenced: true, writable: false },
        ];
        split_adjacent_strings(&v, &mut entries);
        assert_eq!(entries[0].len, 10, "AlphaError");
        assert_eq!(entries[1].len, 9, "BetaError");
        assert_eq!(entries[2].len, 10, "GammaError");
        assert_eq!(entries[3].len, 12, "hello, world preserved");
        assert_eq!(entries[4].len, 5, "world suffix preserved");
    }
}
