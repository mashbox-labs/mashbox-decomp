//! `decompile --json` (CLI.md): one function's text and the facts an agent wants without
//! parsing C: its names by source, the signature with each parameter's location and status,
//! callees and callers by name, the strings and globals it uses, its class roles, what the
//! project asserts about it, and the diagnostics.

use fd_core::Va;
use fd_emit::ParamLoc;

use crate::json::JsonWriter;
use crate::names::NameSource;
use crate::session::Session;
use crate::worker::FuncOutput;

/// The JSON object of one decompiled function.
pub fn decompile_json(session: &Session, output: &FuncOutput<'_>) -> String {
    let mut j = JsonWriter::new();
    j.begin_object();
    write_decompile_fields(&mut j, session, output, output.text);
    j.str_field("text", output.text);
    j.end_object();
    j.finish()
}

/// The fields of [`decompile_json`] but `text`, into the object `j` has open, with `text` as
/// the function's text (the export's, which adds header lines to the worker's).
pub fn write_decompile_fields(j: &mut JsonWriter, session: &Session, output: &FuncOutput<'_>, text: &str) {
    let id = output.id;
    let program = session.program();
    let function = program.function(id);
    let names = session.names();
    j.str_field("address", &function.entry().to_string());
    j.str_field("name", &names.function(id).to_string());
    let name = names.function_name(id);
    match name.forms {
        Some(f) => {
            j.str_field("c_name", f.ident);
            j.str_field("demangled", f.full);
        }
        None => {
            j.str_field("c_name", &names.function(id).to_string());
            j.null_field("demangled");
        }
    }
    match name.source {
        Some(source) => j.str_field("name_source", source.name()),
        None => j.null_field("name_source"),
    }
    if name.source == Some(NameSource::User)
        && let Some(old) = names.replaced_name(id).and_then(|n| Some((n.forms?, n.source)))
    {
        j.object_field("replaces");
        j.str_field("name", old.0.raw);
        j.str_field("source", old.1.map_or("unknown", NameSource::name));
        j.end_object();
    }
    j.str_field("state", output.state.name());
    j.u64_field("size", function.code_size());
    j.u64_field("instructions", u64::from(function.num_instructions()));
    // The signature as the text declares it.
    j.object_field("signature");
    j.str_field("text", signature_line(text).unwrap_or(""));
    let user = session.project().and_then(|b| b.func(id));
    let asserted = user.is_some_and(|u| u.sig.is_some());
    j.str_field("source", if asserted { "project" } else { "analysis" });
    j.array_field("params");
    for (k, p) in output.facts.printed_params().enumerate() {
        j.begin_object();
        let fallback = format!("a{}", k + 1);
        j.str_field("name", p.name.unwrap_or(&fallback));
        j.str_field("location", &location(session.isa(), p.loc));
        let user_named = user.is_some_and(|u| u.params.iter().any(|q| q.0 as usize == k + 1));
        let status = if asserted || user_named {
            "asserted"
        } else if p.likely {
            "likely"
        } else {
            "proven"
        };
        j.str_field("status", status);
        j.end_object();
    }
    j.end_array();
    // The list as a whole: "complete" only when the summary reads no other argument register.
    let (evidence, extra, why) = output.facts.params_status();
    j.object_field("params_list");
    j.str_field(
        "status",
        if asserted {
            "asserted"
        } else if !extra.is_empty() {
            "at least these"
        } else if evidence == fd_analysis::interface::Evidence::Likely {
            "likely"
        } else {
            "complete"
        },
    );
    j.array_field("also_read");
    for reg in extra.iter() {
        j.str_element(session.isa().reg_name(reg));
    }
    j.end_array();
    j.array_field("also_read_by");
    for (bit, what) in [
        (fd_analysis::interface::EXTRA_INDIRECT_CALL, "indirect call"),
        (fd_analysis::interface::EXTRA_CALL, "call without a summary"),
        (fd_analysis::interface::EXTRA_TAIL_CALL, "tail call"),
        (fd_analysis::interface::EXTRA_JUMP, "unresolved jump"),
        (fd_analysis::interface::EXTRA_OTHER, "other"),
    ] {
        if why & bit != 0 {
            j.str_element(what);
        }
    }
    j.end_array();
    j.end_object();
    match output.facts.printed_result() {
        Some((regs, likely)) => {
            j.object_field("result");
            match regs.first() {
                Some(&r) => j.str_field("location", session.isa().reg_name(r)),
                None => j.null_field("location"),
            }
            j.bool_field("void", regs.is_empty());
            j.str_field(
                "status",
                if asserted {
                    "asserted"
                } else if likely {
                    "likely"
                } else {
                    "proven"
                },
            );
            j.end_object();
        }
        None => j.null_field("result"),
    }
    j.end_object();
    // Callees: direct calls and tail calls, then imports.
    j.array_field("callees");
    for (site, target) in function.call_sites() {
        j.begin_object();
        j.str_field("site", &site.to_string());
        if let Some(import) = names.import_at(site) {
            j.str_field("kind", "import");
            j.str_field("name", &import.to_string());
        } else if let Some(t) = target {
            j.str_field("kind", "call");
            j.str_field("address", &t.to_string());
            match program.function_at(t) {
                Some(callee) => j.str_field("name", &names.function(callee).to_string()),
                None => j.null_field("name"),
            }
        } else {
            j.str_field("kind", "indirect");
        }
        j.end_object();
    }
    for edge in program.callees(id).iter().filter(|e| e.is_tail()) {
        let callee = program.function(edge.function());
        j.begin_object();
        j.str_field("kind", "tail");
        j.str_field("address", &callee.entry().to_string());
        j.str_field("name", &names.function(edge.function()).to_string());
        j.end_object();
    }
    j.end_array();
    j.array_field("callers");
    let mut seen = Vec::new();
    for edge in program.callers(id) {
        let caller = edge.function();
        if seen.contains(&caller) {
            continue;
        }
        seen.push(caller);
        j.begin_object();
        j.str_field("address", &program.function(caller).entry().to_string());
        j.str_field("name", &names.function(caller).to_string());
        j.str_field("kind", if edge.is_tail() { "tail" } else { "call" });
        j.end_object();
    }
    j.end_array();
    // Strings and globals the function uses.
    j.array_field("strings");
    for u in output.data_uses {
        if let Some(text) = names.string_literal(Va(u.va)) {
            j.begin_object();
            j.str_field("address", &format!("{:#x}", u.va));
            j.str_field("text", &String::from_utf8_lossy(text));
            j.end_object();
        }
    }
    j.end_array();
    j.array_field("globals");
    for u in output.data_uses {
        if names.string_literal(Va(u.va)).is_some() || program.function_at(Va(u.va)).is_some() {
            continue;
        }
        let in_data = session.image().section_at(u.va).is_some_and(|s| {
            matches!(
                s.kind,
                fd_image::SectionKind::ReadOnlyData
                    | fd_image::SectionKind::Data
                    | fd_image::SectionKind::Bss
            )
        });
        if !in_data {
            continue;
        }
        j.begin_object();
        j.str_field("address", &format!("{:#x}", u.va));
        let ident = names.data_ident(Va(u.va)).map_or_else(|| format!("g_{:x}", u.va), str::to_string);
        j.str_field("name", &ident);
        let source = if names.user_data(Va(u.va)).is_some() {
            "user"
        } else if names.data(Va(u.va)).is_some() {
            "symbol"
        } else {
            "address"
        };
        j.str_field("name_source", source);
        j.array_field("kinds");
        for k in u.kinds.names() {
            j.str_element(k);
        }
        j.end_array();
        if let Some(c) = session.project().and_then(|b| b.global(u.va)).and_then(|g| g.comment.as_deref()) {
            j.str_field("comment", c);
        }
        j.end_object();
    }
    j.end_array();
    // The class model's roles.
    j.array_field("classes");
    let index = session.class_index();
    for role in index.roles(function.entry().0) {
        j.begin_object();
        match role {
            fd_classes::Role::Slot { class, table, slot } => {
                j.str_field("role", "slot");
                j.str_field("class", &index.class(class).name);
                j.u64_field("table", u64::from(table));
                j.u64_field("slot", u64::from(slot));
            }
            fd_classes::Role::Structor(k) => {
                let s = index.structor(k);
                j.str_field("role", &format!("{:?}", s.kind).to_lowercase());
                j.str_field("class", &index.class(s.class).name);
            }
        }
        j.end_object();
    }
    j.end_array();
    // What the project says.
    j.object_field("project");
    match user {
        Some(u) => {
            match &u.comment {
                Some(c) => j.str_field("comment", c),
                None => j.null_field("comment"),
            }
            j.array_field("line_comments");
            for (va, text) in &u.lines {
                j.begin_object();
                j.str_field("address", &va.to_string());
                j.str_field("comment", text);
                j.end_object();
            }
            j.end_array();
        }
        None => j.null_field("comment"),
    }
    j.array_field("notes");
    for line in text.lines().take_while(|l| !l.starts_with(" */")) {
        if let Some(note) = line.strip_prefix(" * project: ") {
            j.str_element(note);
        }
    }
    j.end_array();
    j.end_object();
    j.array_field("diagnostics");
    for d in output.diagnostics {
        j.begin_object();
        j.str_field("severity", &format!("{:?}", d.severity).to_lowercase());
        j.str_field("code", &format!("{:?}", d.code));
        j.str_field("message", &d.message);
        match d.va {
            Some(va) => j.str_field("address", &va.to_string()),
            None => j.null_field("address"),
        }
        j.end_object();
    }
    j.end_array();
}

/// The function's declaration line in its text (after `// 0x… name (N bytes)` and the
/// optional `// likely:` line).
fn signature_line(text: &str) -> Option<&str> {
    let mut lines = text.lines();
    lines.find(|l| l.starts_with("// 0x"))?;
    lines.find(|l| !l.starts_with("//")).map(str::trim)
}

fn location(isa: &fd_ir::IsaDesc, loc: ParamLoc) -> String {
    match loc {
        ParamLoc::Reg(r) => isa.reg_name(r).to_string(),
        ParamLoc::Stack(off) => format!("stack+{off:#x}"),
    }
}
