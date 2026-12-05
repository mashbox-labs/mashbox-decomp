//! Program-level data in the pipeline (`docs/internals/DATA.md`): the simplifier's constant memory, the
//! per-function scan and its evidence that a constant is an address, the lines a function's
//! header gets, and the files of the data index in an export.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use fd_core::Va;
use fd_data::index::{Statics, Target, classify_use};
use fd_data::scan::widths;
use fd_data::vtables::{ClassName, class_name};
use fd_data::{DataIndex, Encoding, RefKinds, Use, View, Vtable, Word};
use fd_discover::FuncId;
use fd_image::SectionKind;
use iced_x86::{Decoder, DecoderOptions, OpKind};

use crate::cnames::Classes;
use crate::names::Names;
use crate::session::Session;
use crate::text::comment;

/// What the worker gets for the data stages of one run: the image view, what it says alone,
/// and the names.
#[derive(Clone, Copy)]
pub(crate) struct DataCtx<'a> {
    pub view: &'a View<'a>,
    pub statics: &'a Statics,
    pub names: Names<'a>,
    pub classes: &'a Classes,
}

impl<'a> DataCtx<'a> {
    pub(crate) fn new(session: &'a Session, view: &'a View<'a>) -> DataCtx<'a> {
        DataCtx {
            view,
            statics: session.statics(view),
            names: session.names(),
            classes: session.classes(view),
        }
    }
}

/// The simplifier's constant memory: the image's rule (`View::read_constant`), and a record of
/// what was read, for the equivalence check of `--verify`.
pub(crate) struct Constants<'a> {
    pub view: &'a View<'a>,
    pub reads: &'a RefCell<Vec<(u64, u8)>>,
}

impl fd_opt::ConstMemory for Constants<'_> {
    fn read(&self, va: u64, out: &mut [u8]) -> bool {
        if !self.view.read_constant(va, out) {
            return false;
        }
        #[cfg(test)]
        crate::tests::maybe_lie(out);
        self.reads.borrow_mut().push((va, out.len() as u8));
        true
    }
}

/// Whether `value` is an address in a section of the image (not in its headers: a PIE is mapped
/// from address 0, where small numbers are).
pub(crate) fn in_image(view: &View<'_>, value: u64) -> bool {
    let (lo, hi) = view.span();
    lo <= value
        && value < hi
        && view.section_at(value).is_some_and(|s| s.kind != SectionKind::Other)
        && view.region_at(value).is_some()
}

/// Whether the machine instruction at `at` materialises the address `value`: a RIP-relative
/// operand that is `value` (`lea`) or a pointer slot holding it (a load the simplifier folded);
/// an immediate or displacement equal to `value` where absolute addresses are addresses (an
/// image without relocations, or a relocation inside the instruction).
pub(crate) fn is_address(arch: fd_image::Arch, view: &View<'_>, at: Va, value: u64) -> bool {
    if arch == fd_image::Arch::Aarch64 {
        return is_address_arm64(view, at, value);
    }
    let bytes = view.bytes_from(at.0);
    if bytes.is_empty() {
        return false;
    }
    let mut decoder = Decoder::with_ip(arch.bitness(), &bytes[..bytes.len().min(15)], at.0, DecoderOptions::NONE);
    let ins = decoder.decode();
    if ins.is_invalid() {
        return false;
    }
    if ins.is_ip_rel_memory_operand() {
        let operand = ins.ip_rel_memory_address();
        return operand == value || view.word(operand) == Some(Word::Slot(value));
    }
    let absolute = !view.relocatable() || !view.slots_in(at.0, at.0 + ins.len() as u64).is_empty();
    if !absolute {
        return false;
    }
    (0..ins.op_count()).any(|i| match ins.op_kind(i) {
        OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64 => ins.immediate(i) == value,
        OpKind::Memory => ins.memory_displacement64() == value,
        _ => false,
    })
}

/// Checks whether the AArch64 instruction at `at` materialises `value` (`adr`, `adrp`, `ldr`
/// literal, `adrp + add`, or `adrp + ldr` of a pointer slot).
fn is_address_arm64(view: &View<'_>, at: Va, value: u64) -> bool {
    let bytes = view.bytes_from(at.0);
    if bytes.len() < 4 {
        return false;
    }
    let raw = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let ins = fd_arm64::decode(raw, at.0);
    let matches_addr = |addr: u64| addr == value || view.word(addr) == Some(Word::Slot(value));
    let find_adrp = |reg: u8| -> Option<u64> {
        for back in 1..=12u64 {
            let prev_va = at.0.checked_sub(back * 4)?;
            let pb = view.bytes_from(prev_va);
            if pb.len() < 4 {
                break;
            }
            let pr = u32::from_le_bytes([pb[0], pb[1], pb[2], pb[3]]);
            match fd_arm64::decode(pr, prev_va).op {
                fd_arm64::Op::Adrp { rd, target } if rd == reg => return Some(target),
                fd_arm64::Op::Adr { rd, target } if rd == reg => return Some(target),
                _ => {}
            }
        }
        None
    };
    match ins.op {
        fd_arm64::Op::Adr { target, .. }
        | fd_arm64::Op::Adrp { target, .. }
        | fd_arm64::Op::LdrLit { target, .. }
        | fd_arm64::Op::LdrLitFp { target, .. } => matches_addr(target),
        fd_arm64::Op::AddImm { width: fd_arm64::Width::W64, sub, set_flags: false, rn, imm, .. }
            if rn < 31 =>
        {
            if let Some(base) = find_adrp(rn) {
                let addr = if sub { base.wrapping_sub(imm) } else { base.wrapping_add(imm) };
                if matches_addr(addr) {
                    return true;
                }
            }
            // Fallback: page-offset add where `imm` equals the low 12 bits of `value`.
            !sub && imm < 4096 && (value & 0xfff) == imm
        }
        fd_arm64::Op::Ldr { rn, mode: fd_arm64::AddrMode::Offset(off), .. }
        | fd_arm64::Op::Str { rn, mode: fd_arm64::AddrMode::Offset(off), .. }
        | fd_arm64::Op::LdrFp { rn, mode: fd_arm64::AddrMode::Offset(off), .. }
        | fd_arm64::Op::StrFp { rn, mode: fd_arm64::AddrMode::Offset(off), .. }
            if rn < 31 =>
        {
            if let Some(base) = find_adrp(rn) {
                let addr = base.wrapping_add(off as u64);
                if matches_addr(addr) {
                    return true;
                }
            }
            off >= 0 && (off as u64) < 4096 && (value & 0xfff) == (off as u64)
        }
        _ => false,
    }
}

/// The addresses `value` would be made from by the instruction at `at` (`fd_data::scan`): `value`
/// minus the instruction's displacement, minus its immediate (0 for none). A constant the
/// simplifier folded from a register holding an address and the displacement of the access
/// (`[r13 + rax*8 + 8]` after `lea r13, [table]`) is `table + 8`.
pub(crate) fn derived_bases(arch: fd_image::Arch, view: &View<'_>, at: Va, value: u64) -> [u64; 2] {
    let bytes = view.bytes_from(at.0);
    if bytes.is_empty() {
        return [0; 2];
    }
    if arch == fd_image::Arch::Aarch64 {
        if bytes.len() < 4 {
            return [0; 2];
        }
        let raw = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let mut bases = [0; 2];
        match fd_arm64::decode(raw, at.0).op {
            fd_arm64::Op::Ldr { mode: fd_arm64::AddrMode::Offset(off), .. }
            | fd_arm64::Op::Str { mode: fd_arm64::AddrMode::Offset(off), .. }
            | fd_arm64::Op::Ldp { mode: fd_arm64::AddrMode::Offset(off), .. }
            | fd_arm64::Op::Stp { mode: fd_arm64::AddrMode::Offset(off), .. }
            | fd_arm64::Op::LdrFp { mode: fd_arm64::AddrMode::Offset(off), .. }
            | fd_arm64::Op::StrFp { mode: fd_arm64::AddrMode::Offset(off), .. }
                if off != 0 =>
            {
                bases[0] = value.wrapping_sub(off as u64);
            }
            fd_arm64::Op::AddImm { sub: false, imm, .. } if imm != 0 => {
                bases[1] = value.wrapping_sub(imm);
            }
            _ => {}
        }
        return bases;
    }
    let mut decoder = Decoder::with_ip(arch.bitness(), &bytes[..bytes.len().min(15)], at.0, DecoderOptions::NONE);
    let ins = decoder.decode();
    if ins.is_invalid() {
        return [0; 2];
    }
    let mut bases = [0; 2];
    for i in 0..ins.op_count() {
        match ins.op_kind(i) {
            OpKind::Memory if !ins.is_ip_rel_memory_operand() && ins.memory_displacement64() != 0 => {
                bases[0] = value.wrapping_sub(ins.memory_displacement64());
            }
            OpKind::Immediate8to64
            | OpKind::Immediate32
            | OpKind::Immediate32to64
            | OpKind::Immediate8to32
                if ins.immediate(i) != 0 =>
            {
                bases[1] = value.wrapping_sub(ins.immediate(i));
            }
            _ => {}
        }
    }
    bases
}

/// Fills `out` with the uses of the working function.
pub(crate) fn scan(func: &fd_ir::Function, view: &View<'_>, out: &mut Vec<Use>) {
    let arch = if func.isa().name == "aarch64" { fd_image::Arch::Aarch64 } else { fd_image::Arch::X86_64 };
    fd_data::scan_function(
        func,
        &|c| in_image(view, c),
        &|at, c| is_address(arch, view, at, c),
        &|at, c| derived_bases(arch, view, at, c),
        out,
    );
}

/// Strings and globals listed in a header, at most.
const HEADER_LIMIT: usize = 16;
/// Characters of a string shown in a header.
const HEADER_TEXT: usize = 60;

/// The header lines of a function about data: the strings and globals it uses (at most
/// [`HEADER_LIMIT`] each), its roles in the class model, and the vtable slots that hold it.
/// `targets` is scratch (the uses' classes, reused so that a header allocates nothing).
pub(crate) fn write_header_lines(
    out: &mut String,
    session: &Session,
    ctx: DataCtx<'_>,
    entry: Va,
    uses: &[Use],
    targets: &mut Vec<Target>,
) {
    let view = ctx.view;
    targets.clear();
    targets.extend(uses.iter().map(|u| classify_use(view, uses, u.va, u.kinds, u.widths)));
    let strings = || {
        targets.iter().filter_map(|t| match t {
            Target::String(s) => Some(*s),
            _ => None,
        })
    };
    let globals =
        || uses.iter().zip(targets.iter()).filter(|(_, t)| matches!(t, Target::Global(_))).map(|(u, _)| u);
    let n = strings().count();
    if n > 0 {
        out.push_str(" * strings:\n");
        for s in strings().take(HEADER_LIMIT) {
            out.push_str(" *   ");
            crate::text::push_va(out, Va(s.va));
            out.push(' ');
            let text = view.bytes_from(s.va).get(..s.len as usize).unwrap_or(&[]);
            comment(out, Quoted(text, s.encoding, HEADER_TEXT));
            out.push('\n');
        }
        more(out, n);
    }
    let n = globals().count();
    if n > 0 {
        out.push_str(" * globals:\n");
        for u in globals().take(HEADER_LIMIT) {
            out.push_str(" *   ");
            crate::text::push_va(out, Va(u.va));
            out.push(' ');
            comment(out, GlobalName(ctx, u.va));
            out.push(' ');
            access(out, u.kinds, u.widths);
            out.push('\n');
        }
        more(out, n);
    }
    // What the class model knows of the function (its slots, constructor and destructor roles).
    crate::classes::write_header_lines(out, session, entry);
    let mut slots = ctx.statics.vtables.slots_of(entry.0).peekable();
    if slots.peek().is_some() {
        out.push_str(" * vtable slots:\n");
        for (table, slot) in slots.take(HEADER_LIMIT) {
            let _ = write!(out, " *   slot {slot} of {} ", Va(table.va));
            comment(out, TableName(ctx, table));
            out.push_str(" [");
            evidence(out, table);
            out.push_str("]\n");
        }
    }
}

fn more(out: &mut String, n: usize) {
    if n > HEADER_LIMIT {
        let _ = writeln!(out, " *   ({} more)", n - HEADER_LIMIT);
    }
}

fn evidence(out: &mut String, table: &Vtable) {
    for (i, name) in table.evidence.names().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(name);
    }
}

/// `read|write 4,8`: the kinds of a use and its access widths.
fn access(out: &mut String, kinds: RefKinds, mask: u8) {
    for (i, name) in kinds.names().enumerate() {
        if i > 0 {
            out.push('|');
        }
        out.push_str(name);
    }
    let mut first = true;
    for w in widths(mask) {
        out.push(if first { ' ' } else { ',' });
        let _ = write!(out, "{w}");
        first = false;
    }
}

/// The C name a global has in the index and the text: the identifier of the data symbol (else
/// any symbol but a function's) at its address, else the vtable's name, else `g_<hex>`.
struct GlobalName<'a>(DataCtx<'a>, u64);

impl std::fmt::Display for GlobalName<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (ctx, va) = (self.0, self.1);
        if let Some(name) = global_ident(ctx, va) {
            return f.write_str(name);
        }
        // Inside a sized object (a field, an element): the object and the offset.
        match ctx.view.symbol_containing(va).filter(|s| s.object) {
            Some(s) => {
                let name = ctx.names.symbol_ident(Va(s.va)).unwrap_or(s.name);
                write!(f, "{name}+{:#x}", va - s.va)
            }
            None => write!(f, "g_{va:x}"),
        }
    }
}

/// The identifier of the global at `va`: its symbol's (an object's first), else its vtable's.
fn global_ident<'a>(ctx: DataCtx<'a>, va: u64) -> Option<&'a str> {
    ctx.names.symbol_ident(Va(va)).or_else(|| ctx.classes.ident(va))
}

/// A table's name: its class (demangled), else `vtable_<hex>`.
struct TableName<'a>(DataCtx<'a>, &'a Vtable);

impl std::fmt::Display for TableName<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.classes.class(self.1.va) {
            Some(class) => f.write_str(class),
            None => match class_name(self.0.view, self.1.class) {
                // A class name no demangler reads: as the image writes it.
                Some(name) => {
                    let prefix = if matches!(self.1.class, ClassName::Symbol(_)) { "_ZTV" } else { "" };
                    write!(f, "{prefix}{}", String::from_utf8_lossy(name))
                }
                None => write!(f, "vtable_{:x}", self.1.va),
            },
        }
    }
}

/// `"text"` (`u"…"` for UTF-16) with C escapes, cut after `limit` characters (`...` marks a cut).
pub fn quoted(out: &mut String, text: &[u8], encoding: Encoding, limit: usize) {
    let _ = write!(out, "{}", Quoted(text, encoding, limit));
}

/// See [`quoted`].
struct Quoted<'a>(&'a [u8], Encoding, usize);

impl std::fmt::Display for Quoted<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Quoted(text, encoding, limit) = *self;
        if encoding == Encoding::Utf16 {
            f.write_str("u")?;
        }
        f.write_str("\"")?;
        for (n, c) in fd_data::strings::chars(text, encoding).enumerate() {
            if n == limit {
                f.write_str("...")?;
                break;
            }
            match c {
                '"' => f.write_str("\\\"")?,
                '\\' => f.write_str("\\\\")?,
                '\n' => f.write_str("\\n")?,
                '\t' => f.write_str("\\t")?,
                '\r' => f.write_str("\\r")?,
                c if (c as u32) < 0x20 || c == '\u{7f}' => write!(f, "\\x{:02x}", c as u32)?,
                c => write!(f, "{c}")?,
            }
        }
        f.write_str("\"")
    }
}

// ---- the export's data files ---------------------------------------------------------------

/// Functions listed per string or global row in the TSV files, at most.
const ROW_FUNCTIONS: usize = 32;

/// Writes `strings.tsv`, `globals.tsv`, `xrefs.tsv`, `vtables.tsv` and `globals.h` into `dir`;
/// returns the bytes written.
pub fn write_files(dir: &Path, session: &Session, index: &DataIndex) -> io::Result<u64> {
    let view = session.view();
    let ctx = DataCtx::new(session, &view);
    let mut total = 0;
    for (name, write) in [
        ("strings.tsv", write_all_strings as Writer),
        ("globals.tsv", write_globals),
        ("xrefs.tsv", write_xrefs),
        ("vtables.tsv", write_all_vtables),
        ("classes.tsv", write_all_classes),
        ("methods.tsv", write_all_methods),
        (crate::sink::GLOBALS_FILE, write_globals_h),
    ] {
        let mut out =
            Counting { inner: BufWriter::with_capacity(1 << 20, File::create(dir.join(name))?), bytes: 0 };
        write(&mut out, session, ctx, index)?;
        out.inner.flush()?;
        total += out.bytes;
    }
    Ok(total)
}

/// `globals.h` alone, at `path` (next to a single-file export); returns the bytes written.
pub(crate) fn write_globals_file(path: &Path, session: &Session, index: &DataIndex) -> io::Result<u64> {
    let view = session.view();
    let ctx = DataCtx::new(session, &view);
    let mut out = Counting { inner: BufWriter::with_capacity(1 << 20, File::create(path)?), bytes: 0 };
    write_globals_h(&mut out, session, ctx, index)?;
    out.inner.flush()?;
    Ok(out.bytes)
}

type Writer = fn(&mut dyn Write, &Session, DataCtx<'_>, &DataIndex) -> io::Result<()>;

struct Counting<W> {
    inner: W,
    bytes: u64,
}

impl<W: Write> Write for Counting<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.bytes += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn section_name(kind: SectionKind, relro: bool) -> &'static str {
    match kind {
        SectionKind::ReadOnlyData => "rodata",
        SectionKind::Data if relro => "relro",
        SectionKind::Data => "data",
        SectionKind::Bss => "bss",
        SectionKind::Code => "code",
        SectionKind::Other => "other",
    }
}

/// `name,name,... (+N)`: the functions of a row, by their C identifiers.
fn function_list(out: &mut String, session: &Session, functions: impl Iterator<Item = u32>) {
    let names = session.names();
    let mut n = 0;
    let mut last = None;
    for f in functions {
        if last == Some(f) {
            continue;
        }
        last = Some(f);
        if n < ROW_FUNCTIONS {
            if n > 0 {
                out.push(',');
            }
            let id = FuncId::from_u32(f);
            c_name(out, names, id);
        }
        n += 1;
    }
    if n > ROW_FUNCTIONS {
        let _ = write!(out, ",(+{})", n - ROW_FUNCTIONS);
    }
}

fn tsv_clean(text: &mut String, start: usize) {
    let tail: String =
        text[start..].chars().map(|c| if matches!(c, '\t' | '\n' | '\r') { ' ' } else { c }).collect();
    text.truncate(start);
    text.push_str(&tail);
}

/// The C identifier of function `id` (`sub_<hex>` without a name).
fn c_name(out: &mut String, names: Names<'_>, id: FuncId) {
    match names.function_name(id).forms {
        Some(forms) => out.push_str(forms.ident),
        None => {
            let _ = write!(out, "{}", names.function(id));
        }
    }
}

fn write_all_strings(
    out: &mut dyn Write,
    session: &Session,
    ctx: DataCtx<'_>,
    index: &DataIndex,
) -> io::Result<()> {
    write_strings(out, session, ctx.view, index, None)
}

/// The rows of `strings.tsv`; with `grep`, only the strings whose text contains it (ignoring
/// ASCII case).
pub fn write_strings(
    out: &mut dyn Write,
    session: &Session,
    view: &View<'_>,
    index: &DataIndex,
    grep: Option<&str>,
) -> io::Result<()> {
    let grep = grep.map(str::to_lowercase);
    let mut text = String::new();
    let mut keep = |s: &fd_data::StringEntry| {
        let Some(grep) = &grep else { return true };
        text.clear();
        let bytes = view.bytes_from(s.va).get(..s.len as usize).unwrap_or(&[]);
        text.extend(fd_data::strings::chars(bytes, s.encoding).map(|c| c.to_ascii_lowercase()));
        text.contains(grep.as_str())
    };
    let chosen: Vec<usize> = (0..index.strings.len()).filter(|&k| keep(&index.strings[k])).collect();
    write_string_rows(out, session, view, index, &chosen)
}

/// The rows of `strings.tsv` of the strings `chosen` (indices into `DataIndex::strings`), with
/// the header line.
pub fn write_string_rows(
    out: &mut dyn Write,
    session: &Session,
    view: &View<'_>,
    index: &DataIndex,
    chosen: &[usize],
) -> io::Result<()> {
    writeln!(out, "address\tencoding\tlength\treferenced\tsection\ttext\tfunctions")?;
    let mut row = String::new();
    for s in chosen.iter().filter_map(|&k| index.strings.get(k)) {
        row.clear();
        let section = view.section_at(s.va).map_or(SectionKind::Other, |sec| sec.kind);
        let relro = view.region_at(s.va).is_some_and(|r| r.perm.contains(fd_image::Perm::RELRO));
        let _ = write!(
            row,
            "{}\t{}\t{}\t{}\t{}\t",
            Va(s.va),
            s.encoding.name(),
            s.len,
            if s.referenced { "yes" } else { "no" },
            section_name(section, relro)
        );
        quoted(&mut row, view.bytes_from(s.va).get(..s.len as usize).unwrap_or(&[]), s.encoding, usize::MAX);
        row.push('\t');
        let start = row.len();
        function_list(&mut row, session, index.uses_at(s.va).map(|x| x.function));
        tsv_clean(&mut row, start);
        row.push('\n');
        out.write_all(row.as_bytes())?;
    }
    Ok(())
}

/// The rows of `globals.tsv` (with its header line).
pub fn write_globals_tsv(out: &mut dyn Write, session: &Session, index: &DataIndex) -> io::Result<()> {
    let view = session.view();
    write_globals(out, session, DataCtx::new(session, &view), index)
}

fn write_globals(
    out: &mut dyn Write,
    session: &Session,
    ctx: DataCtx<'_>,
    index: &DataIndex,
) -> io::Result<()> {
    writeln!(out, "address\tname\tsection\tsize\twidths\taccess\tfunctions\tdemangled")?;
    let mut row = String::new();
    for g in &index.globals {
        row.clear();
        let _ = write!(row, "{}\t", Va(g.va));
        let start = row.len();
        let _ = write!(row, "{}", GlobalName(ctx, g.va));
        tsv_clean(&mut row, start);
        let _ = write!(row, "\t{}\t{}\t", section_name(g.section, g.relro), g.size);
        let mut first = true;
        for w in widths(g.widths) {
            if !first {
                row.push(',');
            }
            let _ = write!(row, "{w}");
            first = false;
        }
        if first {
            row.push('-');
        }
        row.push('\t');
        let mut first = true;
        for name in g.kinds.names() {
            if !first {
                row.push('|');
            }
            row.push_str(name);
            first = false;
        }
        row.push('\t');
        let end = if g.size > 0 { g.va + g.size } else { g.va + 1 };
        let mut functions: Vec<u32> = index.uses_in(g.va, end).map(|x| x.function).collect();
        functions.sort_unstable();
        function_list(&mut row, session, functions.into_iter());
        // The demangled name of the symbol, when it is mangled.
        row.push('\t');
        let start = row.len();
        match ctx.names.symbol_forms(Va(g.va)) {
            Some(forms) if forms.full != forms.raw => row.push_str(forms.full),
            _ => match ctx.classes.class(g.va) {
                Some(class) => {
                    let _ = write!(row, "vtable for {class}");
                }
                None => row.push('-'),
            },
        }
        tsv_clean(&mut row, start);
        row.push('\n');
        out.write_all(row.as_bytes())?;
    }
    Ok(())
}

/// One row per (function, address it uses), and per call-graph edge of discovery.
fn write_xrefs(
    out: &mut dyn Write,
    session: &Session,
    ctx: DataCtx<'_>,
    index: &DataIndex,
) -> io::Result<()> {
    let view = ctx.view;
    writeln!(out, "function\tname\taddress\tkind\twidths\ttarget")?;
    let names = session.names();
    let program = session.program();
    let mut row = String::new();
    let mut edges = Vec::new();
    let mut vrows = Vec::new();
    for f in program.functions() {
        // Discovery's call edges, plus calls the data stage found (through constant tables).
        edges.clear();
        for edge in program.callees(f.id()) {
            let kind = if edge.is_tail() { RefKinds::TAIL } else { RefKinds::CALL };
            edges.push((program.function(edge.function()).entry().0, kind, 0u8));
        }
        for x in index.uses_of(f.id().index() as u32) {
            edges.push((x.va, x.kinds, x.widths));
        }
        edges.sort_unstable_by_key(|e| e.0);
        edges.dedup_by(|later, kept| {
            if later.0 != kept.0 {
                return false;
            }
            kept.1 = kept.1.union(later.1);
            kept.2 |= later.2;
            true
        });
        vcall_rows(session, f.id(), &mut vrows);
        let mut v = 0;
        for &(va, kinds, mask) in &edges {
            // The function's virtual call rows, at their place in address order.
            while let Some((at, text)) = vrows.get(v).filter(|r| r.0 < va) {
                let _ = at;
                out.write_all(text.as_bytes())?;
                v += 1;
            }
            row.clear();
            let _ = write!(row, "{}\t", f.entry());
            let start = row.len();
            c_name(&mut row, names, f.id());
            tsv_clean(&mut row, start);
            let _ = write!(row, "\t{}\t", Va(va));
            access(&mut row, kinds, 0);
            row.push('\t');
            let mut first = true;
            for w in widths(mask) {
                if !first {
                    row.push(',');
                }
                let _ = write!(row, "{w}");
                first = false;
            }
            if first {
                row.push('-');
            }
            row.push('\t');
            let start = row.len();
            target_name(&mut row, session, view, index, va);
            tsv_clean(&mut row, start);
            row.push('\n');
            out.write_all(row.as_bytes())?;
        }
        for (_, text) in &vrows[v..] {
            out.write_all(text.as_bytes())?;
        }
    }
    Ok(())
}

/// The `xrefs.tsv` rows of function `f`'s virtual calls (CLASSES.md part 2), by address: a
/// call through a slot of a known class (`vcall`, the address of that class's vtable, the slot
/// as `Control::vf35`), and the direct call a proven receiver resolves to (`call`).
fn vcall_rows(session: &Session, f: FuncId, rows: &mut Vec<(u64, String)>) {
    rows.clear();
    let Some(index) = session.vcalls.get() else { return };
    let classes = session.class_index();
    let types = session.class_types();
    let names = session.names();
    let program = session.program();
    for site in index.of_function(f.index() as u32) {
        let mut row = String::new();
        let _ = write!(row, "{}\t", program.function(f).entry());
        let start = row.len();
        c_name(&mut row, names, f);
        tsv_clean(&mut row, start);
        if site.resolved != 0 {
            let _ = write!(row, "\t{}\tcall\t-\t", Va(site.resolved));
            match program.function_at(Va(site.resolved)) {
                Some(id) => c_name(&mut row, names, id),
                None => row.push('-'),
            }
            row.push('\n');
            rows.push((site.resolved, row));
            continue;
        }
        let Some(class) = site.class() else { continue };
        let Some(table) = classes.table(fd_classes::ClassId(class), site.offset) else { continue };
        let _ = write!(row, "\t{}\tvcall\t-\t", Va(table.address));
        let start = row.len();
        crate::vcalls::slot_display(&mut row, classes, types, site);
        tsv_clean(&mut row, start);
        row.push('\n');
        rows.push((table.address, row));
    }
    rows.sort();
}

/// What is at `va`: a function (its C identifier), a string (quoted), a vtable (its class), a
/// global, else `-`.
pub fn target_name(out: &mut String, session: &Session, view: &View<'_>, index: &DataIndex, va: u64) {
    let ctx = DataCtx::new(session, view);
    if let Some(id) = session.program().function_at(Va(va)) {
        c_name(out, session.names(), id);
    } else if let Some(s) = index.string(va) {
        quoted(out, view.bytes_from(va).get(..s.len as usize).unwrap_or(&[]), s.encoding, HEADER_TEXT);
    } else if let Some(t) =
        index.vtables.at(va).map(|t| &index.vtables.tables[t]).filter(|t| !t.evidence.is_empty())
    {
        let _ = write!(out, "{}", TableName(ctx, t));
    } else if let Some(g) = index.global_containing(va) {
        let _ = write!(out, "{}", GlobalName(ctx, g.va));
        if g.va != va {
            let _ = write!(out, "+{:#x}", va - g.va);
        }
    } else {
        out.push('-');
    }
}

fn write_all_classes(
    out: &mut dyn Write,
    session: &Session,
    _: DataCtx<'_>,
    _: &DataIndex,
) -> io::Result<()> {
    crate::classes::write_classes(out, session)
}

fn write_all_methods(
    out: &mut dyn Write,
    session: &Session,
    _: DataCtx<'_>,
    _: &DataIndex,
) -> io::Result<()> {
    crate::classes::write_methods(out, session)
}

fn write_all_vtables(
    out: &mut dyn Write,
    session: &Session,
    ctx: DataCtx<'_>,
    index: &DataIndex,
) -> io::Result<()> {
    write_vtables(out, session, ctx.view, index)
}

/// The rows of `vtables.tsv`: one per slot of every table with evidence.
pub fn write_vtables(
    out: &mut dyn Write,
    session: &Session,
    view: &View<'_>,
    index: &DataIndex,
) -> io::Result<()> {
    let ctx = DataCtx::new(session, view);
    writeln!(out, "table\tclass\tevidence\tslot\tfunction\tname\tinstallers\tclass_raw\tc_name\tclass_id")?;
    let classes = session.class_index();
    let names = session.names();
    let mut row = String::new();
    let mut installers = String::new();
    for table in index.listed_vtables() {
        installers.clear();
        function_list(&mut installers, session, index.installers(table.va));
        if installers.is_empty() {
            installers.push('-');
        }
        for (slot, entry) in index.vtables.entries_of(table).iter().enumerate() {
            row.clear();
            let _ = write!(row, "{}\t", Va(table.va));
            let start = row.len();
            match ctx.classes.class(table.va) {
                Some(class) => row.push_str(class),
                None => match class_name(view, table.class) {
                    Some(name) => row.push_str(&String::from_utf8_lossy(name)),
                    None => row.push('-'),
                },
            }
            tsv_clean(&mut row, start);
            row.push('\t');
            evidence(&mut row, table);
            let _ = write!(row, "\t{slot}\t");
            if entry.function == 0 {
                row.push_str("-\t(pure virtual)");
            } else {
                let _ = write!(row, "{}\t", Va(entry.function));
                // The function's short demangled name (`Rect::area`).
                let start = row.len();
                match session
                    .program()
                    .function_at(Va(entry.function))
                    .and_then(|id| names.function_name(id).forms)
                {
                    Some(forms) => row.push_str(forms.short),
                    None => row.push('-'),
                }
                tsv_clean(&mut row, start);
            }
            row.push('\t');
            row.push_str(&installers);
            row.push('\t');
            let start = row.len();
            match class_name(view, table.class) {
                Some(name) => row.push_str(&String::from_utf8_lossy(name)),
                None => row.push('-'),
            }
            tsv_clean(&mut row, start);
            row.push('\t');
            row.push_str(ctx.classes.ident(table.va).unwrap_or("-"));
            match classes.table_at(table.va) {
                Some((id, _)) => {
                    let _ = write!(row, "\t{}", id.0);
                }
                None => row.push_str("\t-"),
            }
            row.push('\n');
            out.write_all(row.as_bytes())?;
        }
    }
    Ok(())
}

/// `extern` declarations of every global, typed by its access width: the names the C text uses.
fn write_globals_h(
    out: &mut dyn Write,
    session: &Session,
    ctx: DataCtx<'_>,
    index: &DataIndex,
) -> io::Result<()> {
    writeln!(out, "/* fast-decomp: the globals the functions use, typed by their access width only */")?;
    writeln!(out, "#include \"{}\"\n", crate::sink::PRELUDE_FILE)?;
    let mut line = String::new();
    for g in &index.globals {
        line.clear();
        // The names the text uses: object symbols and vtables.
        let named = ctx.names.data_ident(Va(g.va)).or_else(|| ctx.classes.ident(g.va));
        let mut sizes = widths(g.widths);
        let single = match (sizes.next(), sizes.next()) {
            (Some(w), None) => Some(w),
            _ => None,
        };
        // An indexed global is an array of bytes: the text does byte arithmetic on its name.
        let indexed = g.kinds.contains(RefKinds::INDEXED);
        let ty = match single {
            _ if indexed => "uint8_t",
            Some(16) => "v128_t",
            Some(32) => "v256_t",
            Some(64) => "v512_t",
            Some(8) => "uint64_t",
            Some(4) => "uint32_t",
            Some(2) => "uint16_t",
            _ => "uint8_t",
        };
        let constant = g.section == SectionKind::ReadOnlyData || g.relro;
        let _ = write!(line, "extern {}{ty} ", if constant { "const " } else { "" });
        match named {
            Some(name) => line.push_str(name),
            None => {
                let _ = write!(line, "g_{:x}", g.va);
            }
        }
        if single.is_none() || g.kinds.contains(RefKinds::INDEXED) {
            if g.size > 0 {
                let _ = write!(line, "[{}]", g.size);
            } else {
                line.push_str("[]");
            }
        }
        let _ = write!(line, "; /* {} {}", Va(g.va), section_name(g.section, g.relro));
        if indexed && let Some(bytes) = single.filter(|&w| w > 1) {
            let _ = write!(line, ", accessed {bytes} bytes at a time");
        }
        // What the project says of it: its declared type, its comment.
        if let Some(user) = session.project().and_then(|b| b.global(g.va).map(|u| (b, u))) {
            let (bound, u) = user;
            if let Some(ty) = u.ty {
                let _ = write!(line, "; project's type {}", bound.store().spell(ty).replace("*/", "* /"));
            }
            if let Some(c) = &u.comment {
                let _ = write!(line, "; {}", c.replace("*/", "* /").replace('\n', " "));
            }
        }
        line.push_str(" */\n");
        out.write_all(line.as_bytes())?;
    }
    Ok(())
}

/// The number of functions of the export that use the data index (for reports).
pub(crate) fn counts(index: &DataIndex) -> crate::stats::DataCounts {
    let (referenced, scanned) = index.string_counts();
    let (vtables, by) = index.vtable_counts();
    let entries = index.listed_vtables().map(|t| u64::from(t.len)).sum();
    crate::stats::DataCounts {
        strings_referenced: referenced as u64,
        strings_scanned: scanned as u64,
        globals: index.globals.len() as u64,
        vtables: vtables as u64,
        vtables_rtti: (by[1] + by[2]) as u64,
        vtables_stored: by[4] as u64,
        vtable_entries: entries,
        xrefs: index.xrefs.len() as u64,
    }
}

/// Writes one row of the xrefs report: direction, function, address, kinds, widths.
type XrefLine<'a> = dyn FnMut(&mut dyn Write, &str, FuncId, u64, RefKinds, u8) -> io::Result<()> + 'a;

/// What `fast-decomp xrefs` asks about.
#[derive(Clone, Copy, Debug)]
pub enum XrefQuery<'a> {
    /// The uses of an address (and the callers, when it is a function).
    Address(u64),
    /// What a function uses, and its callers.
    Function(FuncId),
    /// The strings whose text contains this (ignoring ASCII case), each with its users.
    String(&'a str),
    /// The users of these strings (indices into `DataIndex::strings`, chosen by the caller).
    Strings(&'a [usize]),
    /// The uses of a class's vtables, and the callers of its constructor and destructor
    /// candidates.
    Class(fd_classes::ClassId),
}

/// The report of `fast-decomp xrefs`: tab-separated rows `direction`, `function address`,
/// `function name`, `address`, `kind`, `widths`, `target` (CLI.md).
pub fn write_xref_report(
    out: &mut dyn Write,
    session: &Session,
    view: &View<'_>,
    index: &DataIndex,
    query: XrefQuery<'_>,
) -> io::Result<()> {
    writeln!(out, "direction\tfunction\tname\taddress\tkind\twidths\ttarget")?;
    let names = session.names();
    let program = session.program();
    let mut row = String::new();
    let mut line =
        |out: &mut dyn Write, dir: &str, f: FuncId, va: u64, kinds: RefKinds, mask: u8| -> io::Result<()> {
            row.clear();
            let entry = program.function(f).entry();
            let _ = write!(row, "{dir}\t{entry}\t");
            let start = row.len();
            c_name(&mut row, names, f);
            tsv_clean(&mut row, start);
            let _ = write!(row, "\t{}\t", Va(va));
            access(&mut row, kinds, 0);
            row.push('\t');
            let mut first = true;
            for w in widths(mask) {
                if !first {
                    row.push(',');
                }
                let _ = write!(row, "{w}");
                first = false;
            }
            if first {
                row.push('-');
            }
            row.push('\t');
            let start = row.len();
            target_name(&mut row, session, view, index, va);
            tsv_clean(&mut row, start);
            row.push('\n');
            out.write_all(row.as_bytes())
        };
    let callers = |out: &mut dyn Write, line: &mut XrefLine<'_>, id: FuncId| -> io::Result<()> {
        let mut seen: Vec<(FuncId, RefKinds)> = program
            .callers(id)
            .iter()
            .map(|e| (e.function(), if e.is_tail() { RefKinds::TAIL } else { RefKinds::CALL }))
            .collect();
        seen.sort_unstable_by_key(|e| e.0);
        seen.dedup_by(|later, kept| {
            if later.0 != kept.0 {
                return false;
            }
            kept.1 = kept.1.union(later.1);
            true
        });
        let entry = program.function(id).entry().0;
        for (caller, kinds) in seen {
            line(out, "from", caller, entry, kinds, 0)?;
        }
        Ok(())
    };
    match query {
        XrefQuery::Address(va) => {
            let end = index.global(va).filter(|g| g.size > 0).map_or(va + 1, |g| va + g.size);
            for x in index.uses_in(va, end) {
                line(out, "from", FuncId::from_u32(x.function), x.va, x.kinds, x.widths)?;
            }
            if let Some(id) = program.function_at(Va(va)) {
                callers(out, &mut line, id)?;
            }
        }
        XrefQuery::Function(id) => {
            for edge in program.callees(id) {
                let kind = if edge.is_tail() { RefKinds::TAIL } else { RefKinds::CALL };
                line(out, "to", id, program.function(edge.function()).entry().0, kind, 0)?;
            }
            for x in index.uses_of(id.index() as u32) {
                if x.kinds.intersects(RefKinds::CALL.union(RefKinds::TAIL))
                    && program.function_at(Va(x.va)).is_some()
                {
                    // Listed above when discovery knows the edge.
                    if program.callees(id).iter().any(|e| program.function(e.function()).entry().0 == x.va) {
                        continue;
                    }
                }
                line(out, "to", id, x.va, x.kinds, x.widths)?;
            }
            callers(out, &mut line, id)?;
            virtual_callers(out, session, id)?;
        }
        XrefQuery::Class(class) => {
            let classes = session.class_index();
            for t in classes.tables(class) {
                for x in index.uses_at(t.address) {
                    line(out, "from", FuncId::from_u32(x.function), x.va, x.kinds, x.widths)?;
                }
            }
            for s in classes.structors(class) {
                if let Some(id) = program.function_at(Va(s.function)) {
                    callers(out, &mut line, id)?;
                }
            }
        }
        XrefQuery::String(text) => {
            let grep = text.to_lowercase();
            let mut lower = String::new();
            for s in &index.strings {
                lower.clear();
                let bytes = view.bytes_from(s.va).get(..s.len as usize).unwrap_or(&[]);
                lower.extend(fd_data::strings::chars(bytes, s.encoding).map(|c| c.to_ascii_lowercase()));
                if !lower.contains(grep.as_str()) {
                    continue;
                }
                for x in index.uses_at(s.va) {
                    line(out, "from", FuncId::from_u32(x.function), x.va, x.kinds, x.widths)?;
                }
            }
        }
        XrefQuery::Strings(chosen) => {
            for s in chosen.iter().filter_map(|&k| index.strings.get(k)) {
                for x in index.uses_at(s.va) {
                    line(out, "from", FuncId::from_u32(x.function), x.va, x.kinds, x.widths)?;
                }
            }
        }
    }
    Ok(())
}

/// The `xrefs --function` rows of the virtual call sites that can reach function `id`
/// (CLASSES.md part 2): a site through slot `k` of a class whose objects may be one that holds
/// `id` in that slot (`likely`: the hierarchy below the static class may be incomplete).
fn virtual_callers(out: &mut dyn Write, session: &Session, id: FuncId) -> io::Result<()> {
    let program = session.program();
    let names = session.names();
    let classes = session.class_index();
    let types = session.class_types();
    let index = session.vcall_index();
    let mut row = String::new();
    for site in crate::vcalls::sites_reaching(session, program.function(id).entry().0, usize::MAX) {
        let site = &index.sites()[site];
        row.clear();
        let caller = FuncId::from_u32(site.function);
        let _ = write!(row, "from\t{}\t", program.function(caller).entry());
        let start = row.len();
        c_name(&mut row, names, caller);
        tsv_clean(&mut row, start);
        let _ = write!(row, "\t{}\tvcall\t-\t", Va(site.site));
        let start = row.len();
        crate::vcalls::slot_display(&mut row, classes, types, site);
        tsv_clean(&mut row, start);
        row.push_str(" (likely)\n");
        out.write_all(row.as_bytes())?;
    }
    Ok(())
}
