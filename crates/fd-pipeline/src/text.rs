//! Text the pipeline writes itself: the comment header of a function, the disassembly listing,
//! the image summary.

use std::fmt::Write;

use fd_core::{BlockEnd, Diagnostic, EdgeKind, FuncGraph, FuncGraphBuilder, Va};
use fd_discover::{FuncId, Thunk};
use fd_image::{Bytes, FuncletKind, Image, SectionKind};
use iced_x86::{Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter};

use crate::names::NameSource;
use crate::session::Session;
use crate::stats::{FuncStats, State};

/// Appends `value` with every `*/` broken (`* /`), so that it cannot end the comment it is
/// written in.
pub(crate) fn comment(out: &mut String, value: impl std::fmt::Display) {
    let _ = write!(CommentWriter { out, star: false }, "{value}");
}

/// A writer that breaks `*/`, also across pieces.
struct CommentWriter<'a> {
    out: &'a mut String,
    /// The last character written was `*`.
    star: bool,
}

impl std::fmt::Write for CommentWriter<'_> {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        // Names and texts rarely hold a `/`: those go in one piece.
        if !text.contains('/') {
            self.out.push_str(text);
            self.star = text.ends_with('*') || (text.is_empty() && self.star);
            return Ok(());
        }
        for c in text.chars() {
            if c == '/' && self.star {
                self.out.push(' ');
            }
            self.out.push(c);
            self.star = c == '*';
        }
        Ok(())
    }
}

/// Appends `va` as `Va`'s `Display` writes it (`0x` and lower-case hex digits), without the
/// formatting machinery (headers print several addresses per function).
pub(crate) fn push_va(out: &mut String, va: Va) {
    out.push_str("0x");
    push_hex(out, va.0);
}

/// Lower-case hex digits of `value`, no prefix (`{:x}`).
pub(crate) fn push_hex(out: &mut String, value: u64) {
    let digits = (64 - value.leading_zeros()).div_ceil(4).max(1);
    for i in (0..digits).rev() {
        let nibble = (value >> (4 * i)) & 0xf;
        out.push(char::from(b"0123456789abcdef"[nibble as usize]));
    }
}

/// Decimal digits of `value` (`{}`).
pub(crate) fn push_dec(out: &mut String, value: u64) {
    let mut buf = [0u8; 20];
    let mut at = buf.len();
    let mut v = value;
    loop {
        at -= 1;
        buf[at] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    for &b in &buf[at..] {
        out.push(char::from(b));
    }
}

/// Appends the name a header shows for function `id`: demangled (`Rect::area() const`), else
/// as the image writes it (`sub_<hex>` without a name).
pub(crate) fn display_name(out: &mut String, names: crate::names::Names<'_>, id: FuncId) {
    match names.function_name(id).forms {
        Some(forms) => comment(out, forms.full),
        None => comment(out, names.function(id)),
    }
}

/// An import as a header shows it: demangled, else its name (`ordinal_<n>`).
fn import_name(out: &mut String, names: crate::names::Names<'_>, import: crate::names::ImportName<'_>) {
    match names.forms(import.name) {
        Some(forms) => comment(out, forms.full),
        None => comment(out, import),
    }
}

/// `/* name @ 0xaddr`, what the name is, and the size line shared by every header.
fn title(out: &mut String, session: &Session, id: FuncId, state: State) {
    let function = session.program().function(id);
    let names = session.names();
    out.push_str("/* ");
    display_name(out, names, id);
    out.push_str(" @ ");
    push_va(out, function.entry());
    out.push('\n');
    let name = names.function_name(id);
    if let Some(forms) = name.forms {
        // The raw name and its source when they say more than the title, the C name when the
        // text spells it otherwise.
        let trusted =
            matches!(name.source, Some(NameSource::Symbol | NameSource::Export | NameSource::Import));
        if forms.full != forms.raw || !trusted {
            out.push_str(" * name: ");
            comment(out, forms.raw);
            match name.source {
                Some(NameSource::String) => out.push_str(" (string, likely)"),
                Some(NameSource::Table) => out.push_str(" (registration table, likely)"),
                Some(NameSource::Library) => {
                    out.push_str(" (library signature, likely");
                    if let Some(n) = session.library_name(id) {
                        // `MSVC 14.38 libcpmt`; a UCRT file names its build (`19.30.30795`).
                        out.push_str(": ");
                        out.push_str(&n.family.to_ascii_uppercase());
                        let version = if n.toolsets.is_empty() { n.builds } else { n.toolsets };
                        if !version.is_empty() {
                            out.push(' ');
                            out.push_str(&version.join("/"));
                        }
                        if !n.library.is_empty() {
                            out.push(' ');
                            comment(out, n.library);
                        }
                    }
                    out.push(')');
                }
                source => {
                    let _ = write!(out, " ({})", source.map_or("unknown", NameSource::name));
                }
            }
            if forms.ident != forms.raw {
                out.push_str("; C name ");
                comment(out, forms.ident);
            }
            if name.source == Some(NameSource::User)
                && let Some(old) = names.replaced_name(id).and_then(|n| Some((n.forms?, n.source)))
            {
                out.push_str("; replaces ");
                comment(out, old.0.raw);
                let _ = write!(out, " ({})", old.1.map_or("unknown", NameSource::name));
            }
            out.push('\n');
        } else if forms.ident != forms.raw {
            out.push_str(" * C name: ");
            comment(out, forms.ident);
            out.push('\n');
        }
    }
    debug_prototype(out, session, id);
    library_lines(out, session, id, name.forms.is_none());
    if let Some(user) = session.project().and_then(|b| b.func(id)) {
        crate::project::title_lines(out, session, user);
    }
    crate::strnames::header(out, session, id);
    let _ = writeln!(
        out,
        " * {} bytes, {} blocks, {} instructions; found by {:?} ({:?} confidence); state {}",
        function.code_size(),
        function.num_blocks(),
        function.num_instructions(),
        function.source(),
        function.confidence(),
        state.name()
    );
    role(out, session, id);
    let mut flags = flag_names(session, id).peekable();
    if flags.peek().is_some() {
        out.push_str(" * flags:");
        for flag in flags {
            out.push(' ');
            out.push_str(flag);
        }
        out.push('\n');
    }
}

/// What library recognition says beyond the name: how it was recognised, and for a function
/// without a name the library functions whose code it has (`docs/internals/LIBID.md`).
fn library_lines(out: &mut String, session: &Session, id: FuncId, unnamed: bool) {
    let Some(r) = session.libsig() else { return };
    if let Some(n) = r.name(id)
        && session.names().function_name(id).source == Some(NameSource::Library)
    {
        let _ = writeln!(out, " * library signature: {}", crate::libsig::evidence_text(n.evidence));
    } else if unnamed && let Some(cands) = r.shown_candidates(id) {
        out.push_str(" * library candidates (likely; the code of each):");
        for (k, c) in cands.iter().enumerate() {
            out.push_str(if k == 0 { " " } else { ", " });
            comment(out, c);
        }
        out.push('\n');
    }
}

/// The `fd-libdata` prototype of a function library recognition names, and whether its C types
/// go to the function's calls: only when it agrees with what the code proves (`summary`); the
/// function's own parameters are always its code's.
pub(crate) fn write_library_prototype(
    out: &mut String,
    session: &Session,
    id: FuncId,
    summary: &fd_analysis::interface::Summary,
) {
    if session.imports.recognised(id).is_none() {
        return;
    }
    let (Some(library), Some(name)) = (session.library(), session.library_name(id)) else { return };
    let Some(decl) = library.lookup_c_name(name.name) else { return };
    out.push_str(" * library prototype (fd-libdata, likely): ");
    comment(out, library.declaration(decl));
    match session.imports.recognised_agrees(id, summary, session.isa(), session.abi()) {
        Ok(()) => out.push_str("; its C types go to the calls\n"),
        Err(why) => {
            out.push_str("; not used: ");
            comment(out, &why);
            out.push('\n');
        }
    }
}

/// The prototype the debug information gives: ` * debug info (pdb): int f(int a, char* s)`.
fn debug_prototype(out: &mut String, session: &Session, id: FuncId) {
    let Some(debug) = session.debug_function(id) else { return };
    let Some(params) = &debug.params else { return };
    let source = session.debug_info().map_or("debug", |d| d.source.name());
    let _ = write!(out, " * debug info ({source}): ");
    if !debug.ret.is_empty() {
        comment(out, &debug.ret);
        out.push(' ');
    }
    match session.names().function_name(id).forms {
        Some(forms) => comment(out, forms.short),
        None => comment(out, &debug.name),
    }
    out.push('(');
    for (i, p) in params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        comment(out, if p.ty.is_empty() { "?" } else { &p.ty });
        if !p.name.is_empty() {
            out.push(' ');
            comment(out, &p.name);
        }
    }
    if debug.variadic {
        out.push_str(if params.is_empty() { "..." } else { ", ..." });
    }
    out.push_str(")\n");
}

/// What the function is beyond a function: a funclet of another one, or a thunk.
fn role(out: &mut String, session: &Session, id: FuncId) {
    let program = session.program();
    let function = program.function(id);
    let names = session.names();
    if let Some((parent, kind)) = function.funclet() {
        let what = match kind {
            FuncletKind::Catch => "catch block",
            FuncletKind::Unwind => "unwind action (destroys objects of the parent's frame)",
            FuncletKind::SehFilter => "SEH __except filter",
            FuncletKind::SehFinally => "SEH __finally block",
        };
        out.push_str(" * funclet: ");
        out.push_str(what);
        out.push_str(" of ");
        display_name(out, names, parent);
        out.push_str("; the exception handler calls it with that function's frame in rdx\n");
    }
    let funclets = session.funclets_of(id);
    if !funclets.is_empty() {
        out.push_str(" * funclets:");
        for (i, &(_, funclet, kind)) in funclets.iter().enumerate() {
            if i == 8 {
                let _ = write!(out, " (+{})", funclets.len() - 8);
                break;
            }
            let what = match kind {
                FuncletKind::Catch => "catch",
                FuncletKind::Unwind => "unwind",
                FuncletKind::SehFilter => "__except filter",
                FuncletKind::SehFinally => "__finally",
            };
            let _ = write!(out, "{} {what} ", if i == 0 { "" } else { "," });
            comment(out, names.function(funclet));
        }
        out.push('\n');
    }
    let name_at = |out: &mut String, va: Va| match program.function_at(va) {
        Some(target) => display_name(out, names, target),
        None => {
            let _ = write!(out, "{va}");
        }
    };
    match function.thunk() {
        Some(Thunk::Jump { target }) => {
            out.push_str(" * thunk: jumps to ");
            name_at(out, target);
            out.push('\n');
        }
        Some(Thunk::ThisAdjust { target, delta }) => {
            out.push_str(" * thunk to ");
            name_at(out, target);
            let _ = writeln!(
                out,
                ", this-adjust {}{:#x}",
                if delta < 0 { "-" } else { "+" },
                delta.unsigned_abs()
            );
        }
        Some(Thunk::VirtualCall { offset }) => {
            let _ = writeln!(
                out,
                " * vcall thunk: jumps to slot {} (offset {offset:#x}) of the vtable of the object in rcx",
                offset / 8
            );
        }
        Some(Thunk::JumpRax) => out.push_str(
            " * thunk: jumps to the address in rax (Control Flow Guard's dispatch without the check); calls of it are shown as calls through rax\n",
        ),
        None => {}
    }
}

/// The names of the discovery flags function `id` has.
pub fn flag_names(session: &Session, id: FuncId) -> impl Iterator<Item = &'static str> {
    let f = session.program().function(id);
    let all = [
        (f.is_noreturn(), "noreturn"),
        (f.thunk_import().is_some(), "import-thunk"),
        (f.has_invalid_code(), "invalid-code"),
        (f.has_unknown_flow(), "unknown-flow"),
        (f.has_unresolved_jump(), "unresolved-jump"),
        (f.has_dangling_exit(), "dangling-exit"),
        (f.has_unproven_table(), "unproven-table"),
        (f.overlaps_other(), "overlaps-other"),
    ];
    all.into_iter().filter(|(on, _)| *on).map(|(_, name)| name)
}

fn diagnostics(out: &mut String, diagnostics: &[Diagnostic]) {
    if diagnostics.is_empty() {
        return;
    }
    out.push_str(" * diagnostics:\n");
    for d in diagnostics {
        out.push_str(" *   ");
        comment(out, d);
        out.push('\n');
    }
}

/// The header of a function whose stages ran: identity, call sites with their targets,
/// structure counters, diagnostics.
pub(crate) fn write_header(
    out: &mut String,
    session: &Session,
    id: FuncId,
    state: State,
    graph: &FuncGraph,
    stats: &FuncStats,
    diags: &[Diagnostic],
) {
    title(out, session, id, state);
    let names = session.names();
    let calls = graph.all_calls();
    if !calls.is_empty() {
        out.push_str(" * calls:\n");
        for call in calls {
            out.push_str(" *   ");
            push_va(out, call.va);
            out.push(' ');
            if let Some(import) = names.import_at(call.va) {
                import_name(out, names, import);
                out.push_str(" (import)");
            } else if let Some(target) = call.target {
                match session.program().function_at(target) {
                    Some(callee) => display_name(out, names, callee),
                    None => {
                        let _ = write!(out, "{target}");
                    }
                }
            } else {
                out.push_str("(indirect)");
            }
            if call.noreturn {
                out.push_str(" noreturn");
            }
            out.push('\n');
        }
    }
    let mut tail_header = false;
    for block in graph.blocks().iter() {
        let target = match block.end_kind {
            BlockEnd::TailCall { target } => target,
            BlockEnd::CondTailCall { target } => Some(target),
            _ => continue,
        };
        if !tail_header {
            out.push_str(" * tail calls:\n");
            tail_header = true;
        }
        out.push_str(" *   ");
        match target {
            Some(target) => match session.program().function_at(target) {
                Some(callee) => display_name(out, names, callee),
                None => {
                    let _ = write!(out, "{target}");
                }
            },
            // `jmp [rip+slot]` is 6 bytes, 7 with a REX prefix; arm64 `br`/`braa` is 4 bytes.
            None => {
                let offsets: &[u64] =
                    if session.image().arch() == fd_image::Arch::Aarch64 { &[4] } else { &[6, 7] };
                match offsets.iter().find_map(|&n| names.import_at(Va(block.end.0.wrapping_sub(n)))) {
                    Some(import) => {
                        import_name(out, names, import);
                        out.push_str(" (import)");
                    }
                    None => out.push_str("(through a pointer)"),
                }
            }
        }
        out.push('\n');
    }
    let m = &stats.structure;
    let counts = [
        (" * structure: ", u64::from(m.ifs)),
        (" ifs, ", u64::from(m.switches)),
        (" switches, ", u64::from(m.loops_endless + m.loops_while + m.loops_do_while)),
        (" loops, ", u64::from(m.c_gotos())),
        (" gotos, ", u64::from(m.labels)),
    ];
    for (text, n) in counts {
        out.push_str(text);
        push_dec(out, n);
    }
    out.push_str(" labels\n");
    let premises = &stats.premises;
    let used = [
        (premises.call_frame, "P4/P8(a) calls keep the frame"),
        (premises.compiler_slots, "P8(b) saved-register slots are private"),
        (
            premises.reloaded_saves,
            "P1/P8(b) a callee-saved register reloaded from its save slot holds its entry value",
        ),
        (premises.escape_floor, "P8(c) escape floor"),
        (premises.protector, "P9 stack protector removed"),
    ];
    if used.iter().any(|&(on, _)| on) || stats.loads_folded > 0 {
        out.push_str(" * premises:");
        let mut first = true;
        for (_, note) in used.iter().filter(|&&(on, _)| on) {
            out.push_str(if first { " " } else { "; " });
            out.push_str(note);
            first = false;
        }
        if stats.loads_folded > 0 {
            out.push_str(if first { " " } else { "; " });
            let _ = write!(out, "P5 {} loads from read-only memory folded", stats.loads_folded);
        }
        out.push('\n');
    }
    diagnostics(out, diags);
}

/// Ends the header [`write_header`] (and [`write_interface`]) began.
pub(crate) fn close_header(out: &mut String) {
    out.push_str(" * body: C (types and helpers: fd_prelude.h)\n */\n");
}

/// The text of an import thunk (a PLT stub, a `jmp [rip+IAT]` thunk): its identity, the import it
/// jumps to, and the import's declaration when the library knows it (bound by the import's
/// identity, else marked as name evidence).
pub(crate) fn write_thunk(
    out: &mut String,
    session: &Session,
    id: FuncId,
    import: u32,
    state: State,
    diags: &[Diagnostic],
) {
    title(out, session, id, state);
    let Some(row) = session.image().import_by_index(import) else {
        out.push_str(" * import thunk\n */\n");
        return;
    };
    out.push_str(" * import thunk: jumps to ");
    import_name(out, session.names(), crate::names::ImportName::of(row));
    if !row.library.is_empty() {
        out.push_str(" from ");
        comment(out, row.library);
    }
    out.push('\n');
    diagnostics(out, diags);
    out.push_str(" */\n");
    out.push_str(session.thunk_declaration(import));
}

/// The header of a function whose stages did not all run: identity, state and why.
pub(crate) fn write_failed_header(
    out: &mut String,
    session: &Session,
    id: FuncId,
    state: State,
    diags: &[Diagnostic],
) {
    title(out, session, id, state);
    diagnostics(out, diags);
    out.push_str(" */\n");
}

/// Removes the ` ; @0x…` provenance comments the IR printer puts at the end of lines, in
/// `text[start..]`.
pub(crate) fn strip_provenance(text: &mut String, start: usize) {
    const MARK: &str = " ; @0x";
    let Some(first) = text[start..].find(MARK).map(|at| at + start) else { return };
    // Compact in place: bytes are only ever moved to lower positions.
    let mut bytes = std::mem::take(text).into_bytes();
    let (mut read, mut write) = (first, first);
    while read < bytes.len() {
        if bytes[read..].starts_with(MARK.as_bytes()) {
            read += MARK.len();
            while read < bytes.len() && bytes[read].is_ascii_hexdigit() {
                read += 1;
            }
            continue;
        }
        bytes[write] = bytes[read];
        write += 1;
        read += 1;
    }
    bytes.truncate(write);
    // Only ASCII sequences were removed whole, so the rest is still UTF-8.
    *text = String::from_utf8(bytes).unwrap_or_default();
}

/// Appends the disassembly of function `id`: one paragraph per block with its instructions
/// (Intel syntax), its end and its successor edges; call targets are named.
pub fn disassemble(session: &Session, id: FuncId, out: &mut String) -> Result<(), String> {
    let _ = disassemble_window(session, id, None, usize::MAX, out)?;
    Ok(())
}

/// Appends a bounded disassembly window of function `id` starting at `start_va` (or entry),
/// stopping cleanly at an instruction boundary once `max_bytes` would be exceeded. Returns the VA
/// of the next undisplayed instruction when truncated.
pub fn disassemble_window(
    session: &Session,
    id: FuncId,
    start_va: Option<u64>,
    max_bytes: usize,
    out: &mut String,
) -> Result<Option<u64>, String> {
    let mut graph = FuncGraph::new();
    session
        .program()
        .function(id)
        .graph(&mut FuncGraphBuilder::new(), &mut graph)
        .map_err(|e| format!("discovery produced an invalid graph: {e}"))?;
    let names = session.names();
    let image = session.image();
    let mut formatter = IntelFormatter::new();
    formatter.options_mut().set_first_operand_char_index(8);
    let mut instruction = Instruction::default();
    let mut line = String::new();
    let mut row = String::new();
    let start_pos = out.len();
    let mut emitted_insns = 0usize;
    let entry_va = graph.entry().0;
    let floor = start_va.filter(|&v| v > entry_va);
    if let Some(v) = floor {
        let _ = writeln!(out, "; {} @ {} (from {v:#x})", names.function(id), graph.entry());
    } else {
        let _ = writeln!(out, "; {} @ {}", names.function(id), graph.entry());
    }
    let mut blocks: Vec<(usize, fd_core::FgBlockData)> =
        graph.blocks().iter().copied().enumerate().collect();
    if floor.is_some() {
        blocks.sort_by_key(|(_, b)| b.start.0);
    }
    for (index, block) in blocks {
        if let Some(min_va) = floor
            && block.end.0 <= min_va
        {
            continue;
        }
        if max_bytes < usize::MAX && emitted_insns > 0 && out.len() - start_pos + 32 > max_bytes {
            return Ok(Some(floor.map_or(block.start.0, |m| m.max(block.start.0))));
        }
        let _ = writeln!(out, "\nblock {} .. {}:", block.start, block.end);
        let len = block.end.0.saturating_sub(block.start.0);
        let bytes = match image.bytes_at(block.start.0, len) {
            Bytes::Mapped(bytes) => bytes,
            _ => {
                out.push_str("    (bytes not in the file)\n");
                &[]
            }
        };
        if image.arch() == fd_image::Arch::Aarch64 {
            let mut off = 0usize;
            while off < bytes.len() {
                let pc = block.start.0.wrapping_add(off as u64);
                let Some(raw_bytes) = bytes.get(off..off + 4) else { break };
                off += 4;
                if let Some(min_va) = floor
                    && pc < min_va
                {
                    continue;
                }
                let raw = u32::from_le_bytes([raw_bytes[0], raw_bytes[1], raw_bytes[2], raw_bytes[3]]);
                let ins = fd_arm64::decode(raw, pc);
                line.clear();
                fd_arm64::format_inst(&ins, &mut line);
                row.clear();
                let _ = write!(row, "  {pc:#x}  {raw:08x}        {line}");
                let va = Va(pc);
                if let Some(import) = names.import_at(va) {
                    let _ = write!(row, "    ; {import}");
                } else if let Some(name) = graph
                    .all_calls()
                    .iter()
                    .find(|c| c.va == va)
                    .and_then(|call| call.target.and_then(|t| names.function_at(t)))
                {
                    let _ = write!(row, "    ; {name}");
                }
                row.push('\n');
                if max_bytes < usize::MAX
                    && emitted_insns > 0
                    && out.len() - start_pos + row.len() > max_bytes
                {
                    return Ok(Some(pc));
                }
                out.push_str(&row);
                emitted_insns += 1;
            }
        } else {
            let mut decoder =
                Decoder::with_ip(image.arch().bitness(), bytes, block.start.0, DecoderOptions::NONE);
            while decoder.can_decode() {
                decoder.decode_out(&mut instruction);
                let ip = instruction.ip();
                if let Some(min_va) = floor
                    && ip < min_va
                {
                    continue;
                }
                line.clear();
                formatter.format(&instruction, &mut line);
                let at = (ip - block.start.0) as usize;
                let raw = bytes.get(at..at + instruction.len()).unwrap_or(&[]);
                row.clear();
                let _ = write!(row, "  {ip:#x}  ");
                for b in raw {
                    let _ = write!(row, "{b:02x}");
                }
                let pad = 24usize.saturating_sub(raw.len() * 2);
                let _ = write!(row, "{:pad$}{line}", "");
                let va = Va(ip);
                if let Some(import) = names.import_at(va) {
                    let _ = write!(row, "    ; {import}");
                } else if let Some(name) = graph
                    .all_calls()
                    .iter()
                    .find(|c| c.va == va)
                    .and_then(|call| call.target.and_then(|t| names.function_at(t)))
                {
                    let _ = write!(row, "    ; {name}");
                }
                row.push('\n');
                if max_bytes < usize::MAX
                    && emitted_insns > 0
                    && out.len() - start_pos + row.len() > max_bytes
                {
                    return Ok(Some(ip));
                }
                out.push_str(&row);
                emitted_insns += 1;
            }
        }
        let block_id = fd_core::FgBlock::from_u32(index as u32);
        let _ = write!(out, "  end: {}", end_name(&block.end_kind));
        match block.end_kind {
            BlockEnd::TailCall { target: Some(t) }
            | BlockEnd::CondTailCall { target: t }
            | BlockEnd::FallOut { target: t }
            | BlockEnd::CondFallOut { target: t } => match names.function_at(t) {
                Some(name) => {
                    let _ = write!(out, " {t} {name}");
                }
                None => {
                    let _ = write!(out, " {t}");
                }
            },
            _ => {}
        }
        out.push('\n');
        let succs = graph.succs(block_id);
        if !succs.is_empty() {
            out.push_str("  ->");
            for edge in succs {
                let target = graph.block(edge.target).start;
                let kind = match edge.kind {
                    EdgeKind::Fallthrough => "fallthrough".to_string(),
                    EdgeKind::Jump => "jump".to_string(),
                    EdgeKind::CondTaken => "taken".to_string(),
                    EdgeKind::CondNotTaken => "not-taken".to_string(),
                    EdgeKind::SwitchCase(i) => format!("case {i}"),
                };
                let _ = write!(out, " {target} ({kind})");
            }
            out.push('\n');
        }
    }
    Ok(None)
}

fn end_name(end: &BlockEnd) -> &'static str {
    match end {
        BlockEnd::Fallthrough => "fallthrough",
        BlockEnd::Jump => "jump",
        BlockEnd::CondJump => "conditional jump",
        BlockEnd::CondTailCall { .. } => "conditional tail call",
        BlockEnd::CondFallOut { .. } => "conditional jump, else falls into",
        BlockEnd::Switch { .. } => "switch",
        BlockEnd::Return => "return",
        BlockEnd::TailCall { target: Some(_) } => "tail call",
        BlockEnd::TailCall { target: None } => "tail call through a pointer",
        BlockEnd::FallOut { .. } => "falls into",
        BlockEnd::IndirectJump => "unresolved indirect jump",
        BlockEnd::Trap => "trap",
        BlockEnd::NoReturnCall => "call that does not return",
        BlockEnd::Invalid => "invalid instruction bytes",
        BlockEnd::Unknown => "unknown (not followed)",
    }
}

/// Appends a summary of the image: format, sections, imports, hints, debug pointers.
pub fn image_info(image: &Image, out: &mut String) {
    let _ = writeln!(out, "format       {:?}, {:?}, ABI {:?}", image.format(), image.arch(), image.abi());
    if image.is_relocatable_object() {
        let _ = writeln!(out, "kind         relocatable object (ET_REL)");
    } else if let Some(subsys) = image.pe_subsystem()
        && subsys == 1
    {
        let _ = writeln!(out, "subsystem    native (Windows kernel driver)");
    }
    let toolchain = image.toolchain();
    let _ = writeln!(out, "compiler     {} ({})", toolchain.compiler.name(), toolchain.evidence);
    let _ = writeln!(out, "image base   {:#x}", image.image_base());
    let _ = writeln!(out, "file size    {} bytes", image.data().len());
    for entry in image.entry_points() {
        let _ = writeln!(out, "entry        {:#x} ({:?})", entry.va, entry.kind);
    }
    let _ = writeln!(out, "\nsections ({}):", image.sections().len());
    let _ = writeln!(out, "  {:<24} {:>18} {:>12} {:<13} perm", "name", "address", "size", "kind");
    for s in image.sections() {
        let kind = match s.kind {
            SectionKind::Code => "code",
            SectionKind::ReadOnlyData => "read-only",
            SectionKind::Data => "data",
            SectionKind::Bss => "bss",
            SectionKind::Other => "other",
        };
        let name =
            if s.segment.is_empty() { s.name.to_string() } else { format!("{},{}", s.segment, s.name) };
        let _ = writeln!(out, "  {:<24} {:>#18x} {:>12} {:<13} {:?}", name, s.va, s.size, kind, s.perm);
    }
    let imports = image.imports();
    let _ = writeln!(out, "\nimports      {} from {} libraries", imports.len(), image.libraries().len());
    for library in image.libraries() {
        let count = image.imports().filter(|i| i.library == library).count();
        let _ = writeln!(out, "  {library}: {count}");
    }
    let unbound = image.imports().filter(|i| i.library.is_empty()).count();
    if unbound > 0 {
        let _ = writeln!(out, "  (no library recorded): {unbound}");
    }
    let _ = writeln!(out, "exports      {}", image.exports().len());
    let _ = writeln!(out, "symbols      {}", image.symbols().len());
    let mut hints: Vec<(String, usize)> = Vec::new();
    for hint in image.function_hints() {
        let source = format!("{:?}", hint.source);
        match hints.iter_mut().find(|(s, _)| *s == source) {
            Some((_, n)) => *n += 1,
            None => hints.push((source, 1)),
        }
    }
    let hints: Vec<String> = hints.iter().map(|(s, n)| format!("{s} {n}")).collect();
    let _ = writeln!(
        out,
        "hints        {}",
        if hints.is_empty() { "none".to_string() } else { hints.join(", ") }
    );
    let debug = image.debug_info();
    if let Some(cv) = debug.codeview {
        let _ = writeln!(
            out,
            "pdb          {} (guid {}, age {})",
            cv.pdb_path,
            fd_names::pdb::guid_text(&cv.guid),
            cv.age
        );
    }
    if let Some(id) = debug.build_id {
        let id: String = id.iter().map(|b| format!("{b:02x}")).collect();
        let _ = writeln!(out, "build id     {id}");
    }
    if let Some(link) = debug.debuglink {
        let _ = writeln!(out, "debuglink    {} (crc {:#010x})", link.file, link.crc32);
    }
    if let Some(uuid) = debug.uuid {
        let uuid: String = uuid.iter().map(|b| format!("{b:02x}")).collect();
        let _ = writeln!(out, "uuid         {uuid}");
    }
    let _ = writeln!(out, "dwarf        {}", if debug.has_dwarf { "yes" } else { "no" });
    let modinfo = image.modinfo();
    if modinfo.len() > 0 {
        let _ = writeln!(out, "modinfo      {} entries", modinfo.len());
        for key in ["name", "version", "license", "description", "author", "vermagic", "depends"] {
            if let Some(val) = image.modinfo_value(key)
                && !val.is_empty()
            {
                let _ = writeln!(out, "  {key:<11} {val}");
            }
        }
    }
    for warning in image.warnings() {
        let _ = writeln!(out, "warning      {warning}");
    }
}

/// The interface lines of the header (until `fd-emit` prints them as C): the signature with its
/// evidence, the summary's sets, and every call's argument list.
pub(crate) fn write_interface(
    out: &mut String,
    session: &Session,
    func: &fd_ir::Function,
    facts: &fd_analysis::Facts,
) {
    use fd_analysis::interface::{Evidence, Loc, ResultKind, ValueClass};
    let isa = func.isa();
    let reg_name = |reg: fd_ir::RegId| isa.reg(reg).map_or("?", |d| d.name);
    let ty = |class: ValueClass, bits: u16| match (class, bits) {
        (ValueClass::Pointer, _) => "ptr",
        (ValueClass::Float, 32) => "f32",
        (ValueClass::Float, 64) => "f64",
        (ValueClass::Float, _) => "v128",
        (ValueClass::Int, 8) => "i8",
        (ValueClass::Int, 16) => "i16",
        (ValueClass::Int, 32) => "i32",
        (ValueClass::Int, _) => "i64",
    };
    let names = session.names();
    let i = &facts.interface;
    let s = &facts.summary;
    if !s.known {
        return;
    }
    out.push_str(" * interface:\n *   signature: ");
    let result = i.result.shape;
    match (result.kind, result.reg) {
        (ResultKind::Void, _) => out.push_str("void"),
        (ResultKind::Value, Some(reg)) => {
            let class =
                if isa.reg(reg).is_some_and(|d| d.bits > 64) { ValueClass::Float } else { ValueClass::Int };
            out.push_str(ty(class, result.bits));
            out.push('@');
            out.push_str(reg_name(reg));
        }
        _ => out.push('?'),
    }
    out.push(' ');
    // The C name, as the text declares the function.
    let id = session.program().function_at(Va(func.va.0)).unwrap_or_else(|| FuncId::from_u32(0));
    match names.function_name(id).forms {
        Some(forms) => comment(out, forms.ident),
        None => comment(out, names.function(id)),
    }
    out.push('(');
    for (k, p) in i.params.iter().enumerate() {
        if k > 0 {
            out.push_str(", ");
        }
        out.push_str(ty(p.class, p.bits));
        out.push(' ');
        match p.name {
            Some(name) => comment(out, name),
            None => {
                out.push('a');
                push_dec(out, k as u64);
            }
        }
        match p.loc {
            Loc::Reg(reg) => {
                out.push('@');
                out.push_str(reg_name(reg));
            }
            Loc::Stack(off) => {
                let _ = write!(out, "@stack+{off:#x}");
            }
        }
        match (p.used, p.evidence) {
            (false, Evidence::Likely) => out.push_str(" (unused, likely)"),
            (false, Evidence::Proven) => out.push_str(" (unused)"),
            (true, Evidence::Likely) => out.push_str(" (likely)"),
            (true, Evidence::Proven) => {}
        }
    }
    if i.variadic {
        out.push_str(if i.params.is_empty() { "..." } else { ", ..." });
    }
    out.push_str(")  [parameters ");
    params_status(out, i, session.isa());
    out.push_str("; result ");
    out.push_str(if result.kind == ResultKind::Unknown { "undecided" } else { result.evidence.name() });
    out.push_str(if result.forwarded { ", forwarded from a callee" } else { "" });
    if let Some(reg) = i.result.candidate.and_then(|c| c.reg) {
        // A weak candidate left out (INTERFACE.md section 3, "Set for the caller").
        out.push_str(", ");
        out.push_str(reg_name(reg));
        out.push_str(
            " holds a value at every return that nothing sets for a caller and no known caller reads",
        );
    }
    out.push_str(if i.result.from_prototype { ", from the prototype of its name" } else { "" });
    out.push_str("]\n");
    let set = |out: &mut String, label: &str, set: fd_ir::RegSet| {
        out.push_str(label);
        out.push_str(" {");
        for (n, reg) in set.iter().enumerate() {
            if n > 0 {
                out.push_str(", ");
            }
            out.push_str(reg_name(reg));
        }
        out.push('}');
    };
    let abi = session.abi();
    let visible = abi.call_clobbers.union(abi.callee_saved);
    out.push_str(" *   summary: ");
    set(out, "reads", s.reads);
    set(out, "; writes", s.writes.intersection(visible));
    set(out, "; preserves", s.preserved(visible).difference(abi.callee_saved));
    if s.noreturn {
        out.push_str("; noreturn");
    }
    if !s.balanced {
        out.push_str("; stack not proven balanced");
    }
    if s.stack_bytes > 0 {
        let _ = write!(out, "; {} bytes of stack arguments", s.stack_bytes);
    }
    out.push('\n');
}

/// The status of a printed parameter list (INTERFACE.md section 3, "The status of the list"):
/// `proven` (every parameter is read, and the summary reads no other argument register), `likely`
/// (some parameter is a heuristic), and `at least these (...)` when the summary reads argument
/// registers the list leaves out, with where they go.
pub(crate) fn params_status(out: &mut String, i: &fd_analysis::interface::Interface, isa: &fd_ir::IsaDesc) {
    use fd_analysis::interface::{
        EXTRA_CALL, EXTRA_INDIRECT_CALL, EXTRA_JUMP, EXTRA_OTHER, EXTRA_TAIL_CALL, Evidence,
    };
    if i.params_extra.is_empty() {
        out.push_str(i.params_evidence.name());
        return;
    }
    if i.params_evidence == Evidence::Likely {
        out.push_str("likely, ");
    }
    out.push_str("at least these (");
    let why = i.params_extra_why;
    let mut first = true;
    for (bit, what) in [
        (EXTRA_INDIRECT_CALL, "an indirect call"),
        (EXTRA_CALL, "a call without a summary"),
        (EXTRA_TAIL_CALL, "a tail call"),
        (EXTRA_JUMP, "an unresolved jump"),
        (EXTRA_OTHER, "code the analysis does not follow"),
    ] {
        if why & bit != 0 {
            if !std::mem::replace(&mut first, false) {
                out.push_str(" or ");
            }
            out.push_str(what);
        }
    }
    out.push_str(" may also read ");
    for (n, reg) in i.params_extra.iter().enumerate() {
        if n > 0 {
            out.push_str(", ");
        }
        out.push_str(isa.reg_name(reg));
    }
    out.push(')');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_writers_match_the_formatter() {
        for v in [0u64, 1, 9, 10, 15, 16, 255, 4096, 0x1_4000_1000, u64::from(u32::MAX), u64::MAX] {
            let (mut hex, mut dec, mut va) = (String::new(), String::new(), String::new());
            push_hex(&mut hex, v);
            push_dec(&mut dec, v);
            push_va(&mut va, Va(v));
            assert_eq!((hex, dec, va), (format!("{v:x}"), format!("{v}"), format!("{}", Va(v))));
        }
    }

    #[test]
    fn comments_break_their_end_across_pieces() {
        let mut out = String::new();
        comment(&mut out, format_args!("{}{}{}", "a*", "/b", "c"));
        comment(&mut out, "no slash*");
        comment(&mut out, "/x");
        assert_eq!(out, "a* /bcno slash*/x");
    }

    #[test]
    fn provenance_is_stripped() {
        let mut text =
            String::from("keep ; @0x1\n  v1:64 = add v0, v0 ; @0x401abc\n  return [] ; @0x401abf\nend");
        strip_provenance(&mut text, 10);
        assert_eq!(text, "keep ; @0x1\n  v1:64 = add v0, v0\n  return []\nend");
    }

    #[test]
    fn comments_cannot_close() {
        let mut out = String::new();
        comment(&mut out, "a*/b*/");
        comment(&mut out, format_args!("{}{}", "*", "/"));
        assert_eq!(out, "a* /b* /* /");
    }
}
