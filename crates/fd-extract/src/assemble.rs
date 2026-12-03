//! Assembly of a clean, self-contained, compilable C11 file from decompiled functions.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use fd_core::Va;
use fd_data::RefKinds;
use fd_discover::FuncId;
use fd_image::SectionKind;
use fd_pipeline::Session;

use crate::collect::ExternalDep;
use crate::verify::DecompiledAndVerified;

/// Standard `<string.h>` function names whose declarations would conflict if redefined or
/// redeclared with incompatible signatures.
const STRING_H_NAMES: &[&str] = &[
    "memcpy", "memmove", "memset", "memcmp", "memchr", "strlen", "strnlen", "strcmp", "strncmp",
    "strcpy", "strncpy", "strcat", "strncat", "strchr", "strrchr", "strstr", "strtok", "strerror",
    "strdup", "strspn", "strcspn", "strpbrk",
];

/// Parsed pieces of a single `Session::decompile_one` output text.
#[derive(Clone, Debug)]
pub(crate) struct ParsedFunctionText {
    /// Inline struct declarations emitted between the header comment and `// 0x...`.
    pub struct_blocks: Vec<StructDecl>,
    /// Function signature line (e.g. `int32_t foo(int32_t a1)` without trailing `{`).
    pub signature: Option<String>,
    /// Clean function definition text starting at `// 0x...` through the closing `}\n`.
    pub body: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StructDecl {
    /// Tag identifier after `struct ` (e.g. `s_1000_0` or `Player`).
    pub name: String,
    /// True if this block contains a full `{ ... }` body (not just `struct Foo;`).
    pub is_definition: bool,
    /// Full C text of the declaration (including `_Static_assert(...)` when present).
    pub text: String,
}

/// Splits a `decompile_one` output string into its inline struct declarations, signature, and
/// body (with the duplicate `/* ... */` header comment stripped).
pub(crate) fn parse_decompiled_text(raw: &str) -> ParsedFunctionText {
    // 1. Strip leading `/* ... */` pipeline header comment.
    let after_header = strip_leading_block_comment(raw);

    // 2. Find the start of the emitter output (`// 0x...`).
    let body_start = find_body_start(after_header);
    let decl_region = &after_header[..body_start];
    let body_raw = after_header[body_start..].trim_start_matches('\n');

    let struct_blocks = parse_struct_decls(decl_region);
    let signature = extract_signature(body_raw);
    let mut body = body_raw.trim_end().to_string();
    if !body.is_empty() {
        body.push('\n');
    }

    ParsedFunctionText { struct_blocks, signature, body }
}

fn strip_leading_block_comment(text: &str) -> &str {
    let trimmed = text.trim_start();
    if !trimmed.starts_with("/*") {
        return text;
    }
    match trimmed.find("*/") {
        Some(end) => {
            let rest = &trimmed[end + 2..];
            rest.strip_prefix('\n').unwrap_or(rest)
        }
        None => text,
    }
}

fn find_body_start(text: &str) -> usize {
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        if line.starts_with("// 0x") {
            return offset;
        }
        offset += line.len();
    }
    // Fallback: if no `// 0x` marker (e.g. failed function header only), return end.
    text.len()
}

/// Extracts top-level `struct <name> ...;` blocks from `typedecl::write_views` output.
pub(crate) fn parse_struct_decls(region: &str) -> Vec<StructDecl> {
    let mut out = Vec::new();
    let lines: Vec<&str> = region.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        if let Some(rest) = trimmed.strip_prefix("struct ") {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if name.is_empty() {
                i += 1;
                continue;
            }
            let after_name = rest[name.len()..].trim_start();
            if after_name.starts_with(';') {
                // Forward declaration / reminder line: `struct Foo; /* ... */`
                out.push(StructDecl {
                    name,
                    is_definition: false,
                    text: format!("struct {};", rest[..rest.find(';').unwrap_or(rest.len())].trim()),
                });
                i += 1;
                continue;
            }
            if after_name.starts_with('{') {
                // Full struct definition ending at `} __attribute__((packed));` plus optional
                // `_Static_assert(...)` on the next line.
                let mut block = String::new();
                let mut depth = 0i32;
                while i < lines.len() {
                    let l = lines[i];
                    block.push_str(l);
                    block.push('\n');
                    for ch in l.chars() {
                        match ch {
                            '{' => depth += 1,
                            '}' => depth -= 1,
                            _ => {}
                        }
                    }
                    i += 1;
                    if depth <= 0 && l.contains(';') {
                        break;
                    }
                }
                if i < lines.len() && lines[i].trim_start().starts_with("_Static_assert(") {
                    block.push_str(lines[i]);
                    block.push('\n');
                    i += 1;
                }
                out.push(StructDecl { name, is_definition: true, text: block });
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Extracts the C function signature line (without trailing `{`) from an emitted function body.
pub(crate) fn extract_signature(body: &str) -> Option<String> {
    for line in body.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if let Some(sig) = t.strip_suffix('{') {
            return Some(sig.trim_end().to_string());
        }
        return Some(t.to_string());
    }
    None
}

/// Returns true if `ident` appears as a whole C identifier token in `text`.
pub(crate) fn body_contains_ident(text: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let bytes = text.as_bytes();
    let ibytes = ident.as_bytes();
    let mut start = 0;
    while let Some(pos) = text[start..].find(ident) {
        let abs = start + pos;
        let end = abs + ibytes.len();
        let before_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
        let after_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Assembles the complete, self-contained C11 source file.
pub(crate) fn assemble_c_source(
    session: &Session,
    root_name: &str,
    root_va: u64,
    verdict: &str,
    ordered_ids: &[FuncId],
    items: &[DecompiledAndVerified],
    external_deps: &[ExternalDep],
) -> String {
    let parsed: Vec<ParsedFunctionText> = items.iter().map(|it| parse_decompiled_text(&it.raw_text)).collect();

    // Check whether including `<string.h>` would collide with any extracted function's C name.
    let extracted_names: HashSet<&str> = items.iter().map(|it| it.c_name.as_str()).collect();
    let include_string_h = !extracted_names.iter().any(|n| STRING_H_NAMES.contains(n));

    let mut out = String::with_capacity(fd_emit::PRELUDE.len() + 4096);

    // 1. Top banner.
    let _ = writeln!(out, "/* Extracted by fast-decomp (fd-extract)");
    let _ = writeln!(out, " * Root: {root_name} @ 0x{root_va:x}");
    let _ = writeln!(out, " * Functions: {}", items.len());
    let _ = writeln!(out, " * Verdict: {verdict}");
    let _ = writeln!(out, " */\n");

    // 2. Exact fast-decomp C prelude (`fd_prelude.h`) + `uint8_u`/`int8_u` + `<string.h>`.
    out.push_str(fd_emit::PRELUDE);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str("\n/* Additional alignment-1 aliases and standard helpers */\n");
    out.push_str("typedef uint8_t uint8_u;\n");
    out.push_str("typedef int8_t int8_u;\n");
    if include_string_h {
        out.push_str("#include <string.h>\n");
    }
    out.push('\n');

    // 3. Project `types.h` structs if a project is bound.
    let mut user_struct_names: HashSet<String> = HashSet::new();
    if let Some(bound) = session.project() {
        let store = bound.store();
        if !store.records.is_empty() {
            let mut rendered = String::new();
            let mut done = HashSet::new();
            for idx in 0..store.records.len() {
                let rid = fd_project::ctype::RecordId(idx as u32);
                let rec = store.record(rid);
                if rec.name.is_empty() {
                    continue;
                }
                user_struct_names.insert(fd_project::ctype::ident_of(&rec.name));
                fd_project::ctype::render::render(store, rid, &[], &mut rendered, &mut done);
            }
            if !rendered.is_empty() {
                out.push_str("/* ---- Project types (types.h) ---- */\n");
                out.push_str(&rendered);
                out.push('\n');
            }
        }
    }

    // 4. Deduplicated recovered inline struct declarations.
    let mut structs: BTreeMap<String, StructDecl> = BTreeMap::new();
    for p in &parsed {
        for decl in &p.struct_blocks {
            if user_struct_names.contains(&decl.name) {
                continue;
            }
            match structs.get(&decl.name) {
                None => {
                    structs.insert(decl.name.clone(), decl.clone());
                }
                Some(existing) => {
                    // Prefer a full definition over a forward declaration, and if both are full
                    // definitions, keep the richer (longer) layout so all accessed fields exist.
                    let replace = (!existing.is_definition && decl.is_definition)
                        || (existing.is_definition
                            && decl.is_definition
                            && decl.text.len() > existing.text.len());
                    if replace {
                        structs.insert(decl.name.clone(), decl.clone());
                    }
                }
            }
        }
    }
    if !structs.is_empty() {
        out.push_str("/* ---- Recovered structure declarations ---- */\n");
        // Forward-declare all structs first so pointer fields compile in any order.
        for name in structs.keys() {
            let _ = writeln!(out, "struct {name};");
        }
        out.push('\n');
        for decl in structs.values() {
            if decl.is_definition {
                out.push_str(&decl.text);
                if !decl.text.ends_with('\n') {
                    out.push('\n');
                }
                out.push('\n');
            }
        }
    }

    // 5. External / import function declarations.
    let mut emitted_externs = Vec::new();
    for dep in external_deps {
        if extracted_names.contains(dep.c_ident.as_str()) {
            continue;
        }
        if include_string_h && STRING_H_NAMES.contains(&dep.c_ident.as_str()) {
            continue;
        }
        let ret = dep
            .import_index
            .map_or("uint64_t", |idx| extern_return_type(session, idx));
        let sep = if ret.ends_with('*') { "" } else { " " };
        emitted_externs.push(format!(
            "extern {ret}{sep}{}(); /* {} ({}) */",
            dep.c_ident, dep.display_name, dep.kind
        ));
    }
    if !emitted_externs.is_empty() {
        out.push_str("/* ---- External dependencies ---- */\n");
        for line in &emitted_externs {
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
    }

    // 6. Referenced external global declarations (only those actually referenced in bodies).
    let global_decls = collect_global_decls(session, items, &parsed, &extracted_names);
    if !global_decls.is_empty() {
        out.push_str("/* ---- Referenced globals ---- */\n");
        for decl in &global_decls {
            out.push_str(decl);
            out.push('\n');
        }
        out.push('\n');
    }

    // 7. Forward declarations for all extracted functions.
    let mut fwd_decls = Vec::new();
    for p in &parsed {
        if let Some(sig) = &p.signature {
            fwd_decls.push(format!("{sig};"));
        }
    }
    if !fwd_decls.is_empty() {
        out.push_str("/* ---- Forward declarations ---- */\n");
        for decl in &fwd_decls {
            out.push_str(decl);
            out.push('\n');
        }
        out.push('\n');
    }

    // 8. Function bodies in topological/address order.
    out.push_str("/* ---- Extracted functions ---- */\n\n");
    for ((&_id, item), p) in ordered_ids.iter().zip(items.iter()).zip(parsed.iter()) {
        let _ = writeln!(
            out,
            "/* 0x{:x} {}: verdict={} ({}/{} vectors) */",
            item.va, item.name, item.verdict, item.matched_vectors, item.verified_vectors
        );
        if p.body.is_empty() {
            let _ = writeln!(out, "/* (no body emitted for {}) */\n", item.name);
        } else {
            out.push_str(&p.body);
            out.push('\n');
        }
    }

    out
}

/// Determines a C11-safe primitive return type for an external import declaration.
fn extern_return_type(session: &Session, import_idx: u32) -> &'static str {
    let Some(row) = session.image().import_by_index(import_idx) else {
        return "uint64_t";
    };
    let Some(lib) = session.library() else {
        return "uint64_t";
    };
    let lib_name = (!row.library.is_empty()).then_some(row.library);
    let Some(proto) = lib.lookup(row.name, lib_name) else {
        return "uint64_t";
    };
    let table = lib.types(proto);
    let mut ty = proto.ret;
    for _ in 0..32 {
        match table.get(ty) {
            fd_libdata::Type::Typedef { to, .. } => ty = to,
            fd_libdata::Type::Pointer { .. } | fd_libdata::Type::FnPtr(_) => return "void *",
            fd_libdata::Type::Float(fd_libdata::FloatKind::Float) => return "float",
            fd_libdata::Type::Float(_) => return "double",
            fd_libdata::Type::Void => return "void",
            _ => return "uint64_t",
        }
    }
    "uint64_t"
}

/// Collects `extern` declarations for data globals referenced by the extracted function bodies.
fn collect_global_decls(
    session: &Session,
    items: &[DecompiledAndVerified],
    parsed: &[ParsedFunctionText],
    extracted_names: &HashSet<&str>,
) -> Vec<String> {
    let names = session.names();
    let program = session.program();
    let image = session.image();

    // Map ident -> (va, is_const, is_indexed, widths_mask)
    let mut globals: BTreeMap<String, (u64, bool, bool, u8)> = BTreeMap::new();

    for (item, p) in items.iter().zip(parsed.iter()) {
        for u in &item.data_uses {
            let va = Va(u.va);
            if names.string_literal(va).is_some() || program.function_at(va).is_some() {
                continue;
            }
            let Some(sec) = image.section_at(u.va) else {
                continue;
            };
            if !matches!(sec.kind, SectionKind::ReadOnlyData | SectionKind::Data | SectionKind::Bss) {
                continue;
            }
            let named = names.data_ident(va);
            let ident = named.map_or_else(|| format!("g_{:x}", u.va), str::to_string);
            if extracted_names.contains(ident.as_str()) {
                continue;
            }
            if !body_contains_ident(&p.body, &ident) {
                continue;
            }
            let is_const = sec.kind == SectionKind::ReadOnlyData;
            let indexed = named.is_none() && u.kinds.contains(RefKinds::INDEXED);
            let entry = globals.entry(ident).or_insert((u.va, is_const, indexed, 0));
            entry.1 &= is_const;
            entry.2 |= indexed;
            entry.3 |= u.widths;
        }
    }

    let mut out = Vec::with_capacity(globals.len());
    for (ident, (va, is_const, indexed, _widths)) in globals {
        let kw = if is_const { "const " } else { "" };
        if indexed {
            out.push(format!("extern {kw}uint8_t {ident}[]; /* 0x{va:x} */"));
        } else {
            out.push(format!("extern {kw}uint64_t {ident}; /* 0x{va:x} */"));
        }
    }
    out
}
