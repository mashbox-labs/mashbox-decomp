//! `fast-decomp mcp` (docs/reference/SERVE.md): the resident session of `serve` as a Model Context
//! Protocol server on standard input and output (JSON-RPC 2.0, one message per line, nothing
//! else on standard output), tools only. Every operation of `serve::OPS` but `help` and
//! `batch` is a tool, with the same parameters as its JSON schema and the same handler.
//!
//! Both eras of the protocol are served (modelcontextprotocol.io, "Versioning"): a request
//! whose `_meta` names a protocol version is served statelessly by revision 2026-07-28
//! (`server/discover`, per-request versions, `resultType`); an `initialize` request selects
//! the handshake of the earlier revisions (2024-11-05 to 2025-11-25) for the process.

use std::io::Write;
use std::process::ExitCode;

use fd_pipeline::JsonWriter;
use fd_pipeline::fd_project::json::{self as pjson, Json};

use crate::serve::{self, Kind, OPS, Server};
use crate::{Args, Failure};

/// The per-request revision this server implements.
const MODERN: &str = "2026-07-28";
/// The handshake revisions it answers `initialize` with, latest first.
const LEGACY: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const VERSION_KEY: &str = "io.modelcontextprotocol/protocolVersion";
const CAPABILITIES_KEY: &str = "io.modelcontextprotocol/clientCapabilities";

const INSTRUCTIONS: &str = "fast-decomp: a decompiler session on one binary, analysed once as a whole. \
Find functions with `functions` (name, regex, source file, class), `strings` (grep or regex, with the \
functions using each), `xrefs`, `callers`/`callees` (to a depth) and `common_refs`; inspect drivers and \
hardware surfaces with `hw_scan`, `search_const` (exact value or MMIO range), `search_bytes` (masked hex \
pattern) and `read_mem` (hex, integers, resolved `ptrs`, ascii, utf16); explore deep call trees with \
`hot_trees` (hottest entry/worker hubs), `decompile_tree` (multi-layer heatmap + bundled C) and \
`call_path` (shortest path to any function or import, with optional one-shot decompilation); read functions with \
`decompile`: its text is exactly what a full export writes with the current project. Record what you \
learn with `annotate` (names, signatures using structures declared with `types`, field names, \
comments): it validates like the command line and every later read shows it, in the function and in \
every function it reaches. Each answer carries `token`; after annotating, `changes_since` with the token \
of your last reads lists the texts to read again. Addresses are hex strings (\"0x140001000\"). \
Listings are paged (`limit`, `cursor`/`next`); long texts come in windows (`max_bytes`, `offset`/`next_offset`).";

/// Tools: every operation but those the protocol itself covers.
fn is_tool(name: &str) -> bool {
    name != "help" && name != "batch"
}

fn schema_type(kind: Kind) -> &'static str {
    match kind {
        Kind::Str => r#"{"type":"string""#,
        Kind::Int => r#"{"type":"integer","minimum":0"#,
        Kind::Bool => r#"{"type":"boolean""#,
        Kind::Address => r#"{"type":["string","integer"]"#,
        Kind::Object => r#"{"type":"object""#,
        Kind::Array => r#"{"type":"array","items":{"type":"object"}"#,
    }
}

/// The `tools` array of `tools/list`.
fn tools() -> String {
    let mut out = String::from("[");
    for (k, op) in OPS.iter().filter(|o| is_tool(o.name)).enumerate() {
        if k > 0 {
            out.push(',');
        }
        out.push_str(r#"{"name":"#);
        pjson::push_quoted(&mut out, op.name);
        out.push_str(r#","description":"#);
        pjson::push_quoted(&mut out, op.about);
        out.push_str(r#","inputSchema":{"type":"object","properties":{"#);
        for (i, p) in op.params.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            pjson::push_quoted(&mut out, p.name);
            out.push(':');
            out.push_str(schema_type(p.kind));
            out.push_str(r#","description":"#);
            pjson::push_quoted(&mut out, p.about);
            out.push('}');
        }
        out.push_str(r#"},"additionalProperties":false"#);
        let required: Vec<&str> = op.params.iter().filter(|p| p.required).map(|p| p.name).collect();
        if !required.is_empty() {
            out.push_str(r#","required":["#);
            for (i, r) in required.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                pjson::push_quoted(&mut out, r);
            }
            out.push(']');
        }
        let read_only = !matches!(op.name, "annotate" | "import_defs" | "project_init");
        out.push_str(&format!(
            r#"}},"annotations":{{"readOnlyHint":{read_only},"idempotentHint":{read_only}}}}}"#
        ));
    }
    out.push(']');
    out
}

/// A JSON-RPC error answer.
fn error(id: Option<&Json>, code: i64, message: &str, data: Option<&str>) -> String {
    let mut j = JsonWriter::compact();
    j.begin_object();
    j.str_field("jsonrpc", "2.0");
    write_id(&mut j, id);
    j.object_field("error");
    j.i64_field("code", code);
    j.str_field("message", message);
    if let Some(data) = data {
        j.raw_field("data", data);
    }
    j.end_object();
    j.end_object();
    j.into_line()
}

fn write_id(j: &mut JsonWriter, id: Option<&Json>) {
    match id {
        Some(id) => {
            let mut text = String::new();
            pjson::write(&mut text, id);
            j.raw_field("id", &text);
        }
        None => j.null_field("id"),
    }
}

fn server_info(j: &mut JsonWriter, key: &str) {
    j.object_field(key);
    j.str_field("name", "fast-decomp");
    j.str_field("version", env!("CARGO_PKG_VERSION"));
    j.end_object();
}

/// The MCP server: the session and the era the client opened with.
struct Mcp {
    server: Server,
}

impl Mcp {
    /// The answer to one message (`None` for a notification).
    fn message(&mut self, line: &str) -> Option<String> {
        let message = match pjson::parse(line) {
            Ok(m) => m,
            Err(e) => {
                return Some(error(
                    None,
                    -32700,
                    &format!("Parse error at byte {}: {}", e.offset, e.message),
                    None,
                ));
            }
        };
        let id = message.get("id").filter(|i| matches!(i, Json::String(_) | Json::Number(_)));
        let Some(method) = message.get("method").and_then(Json::as_str) else {
            return Some(error(id, -32600, "Invalid Request: no method", None));
        };
        if message.get("jsonrpc").and_then(Json::as_str) != Some("2.0") {
            return Some(error(id, -32600, "Invalid Request: jsonrpc must be \"2.0\"", None));
        }
        let Some(id) = id else {
            // Notifications (initialized, cancelled): requests are answered in order, there is
            // nothing to do.
            return None;
        };
        let empty = Json::Object(Vec::new());
        let params = message.get("params").unwrap_or(&empty);
        let meta = params.get("_meta");
        // A modern request names its revision in `_meta`.
        let modern = match meta.and_then(|m| m.get(VERSION_KEY)) {
            None => false,
            Some(v) => {
                let requested = v.as_str().unwrap_or("");
                if requested != MODERN && !LEGACY.contains(&requested) {
                    let mut data = String::from(r#"{"supported":["#);
                    for (i, s) in std::iter::once(MODERN).chain(LEGACY.iter().copied()).enumerate() {
                        if i > 0 {
                            data.push(',');
                        }
                        pjson::push_quoted(&mut data, s);
                    }
                    data.push_str(r#"],"requested":"#);
                    pjson::push_quoted(&mut data, requested);
                    data.push('}');
                    return Some(error(Some(id), -32022, "Unsupported protocol version", Some(&data)));
                }
                if requested == MODERN && meta.and_then(|m| m.get(CAPABILITIES_KEY)).is_none() {
                    return Some(error(
                        Some(id),
                        -32602,
                        &format!("Invalid params: _meta needs {CAPABILITIES_KEY}"),
                        None,
                    ));
                }
                requested == MODERN
            }
        };
        let mut j = JsonWriter::compact();
        j.begin_object();
        j.str_field("jsonrpc", "2.0");
        write_id(&mut j, Some(id));
        j.object_field("result");
        if modern {
            j.str_field("resultType", "complete");
            j.object_field("_meta");
            server_info(&mut j, "io.modelcontextprotocol/serverInfo");
            j.end_object();
        }
        match method {
            "initialize" => {
                let requested = params.get("protocolVersion").and_then(Json::as_str).unwrap_or("");
                let version = if LEGACY.contains(&requested) { requested } else { LEGACY[0] };
                j.str_field("protocolVersion", version);
                j.raw_field("capabilities", r#"{"tools":{"listChanged":false}}"#);
                server_info(&mut j, "serverInfo");
                j.str_field("instructions", INSTRUCTIONS);
            }
            "server/discover" => {
                let mut versions = String::from("[");
                for (i, s) in std::iter::once(MODERN).chain(LEGACY.iter().copied()).enumerate() {
                    if i > 0 {
                        versions.push(',');
                    }
                    pjson::push_quoted(&mut versions, s);
                }
                versions.push(']');
                if !modern {
                    j.str_field("resultType", "complete");
                }
                j.raw_field("supportedVersions", &versions);
                j.raw_field("capabilities", r#"{"tools":{}}"#);
                j.str_field("instructions", INSTRUCTIONS);
            }
            "ping" => {}
            "tools/list" => j.raw_field("tools", &tools()),
            "tools/call" => {
                let Some(name) = params.get("name").and_then(Json::as_str) else {
                    return Some(error(Some(id), -32602, "Invalid params: tools/call needs `name`", None));
                };
                if !is_tool(name) || !OPS.iter().any(|o| o.name == name) {
                    return Some(error(Some(id), -32602, &format!("Unknown tool: {name}"), None));
                }
                let arguments = params.get("arguments").unwrap_or(&empty);
                if !matches!(arguments, Json::Object(_)) {
                    return Some(error(Some(id), -32602, "Invalid params: `arguments` is an object", None));
                }
                call_result(&mut j, self.server.call(name, arguments), self.server.token());
            }
            other => return Some(error(Some(id), -32601, &format!("Method not found: {other}"), None)),
        }
        j.end_object();
        j.end_object();
        Some(j.into_line())
    }
}

/// A tool's result: the text of the answer first when it has one (C, disassembly), then the
/// rest as JSON; the whole answer as `structuredContent`. A failed operation is a tool error
/// (`isError`) whose text says what to change.
fn call_result(j: &mut JsonWriter, result: Result<String, serve::OpError>, token: u64) {
    match result {
        Ok(text) => {
            let parsed = pjson::parse(&text).ok();
            j.array_field("content");
            let mut rest = parsed.clone();
            if let Some(Json::Object(members)) = &mut rest
                && let Some(at) = members.iter().position(|(k, _)| k == "text")
                && let (_, Json::String(body)) = members.remove(at)
            {
                j.begin_object();
                j.str_field("type", "text");
                j.str_field("text", &body);
                j.end_object();
                members.push(("token".into(), Json::Number(token.to_string())));
            } else if let Some(Json::Object(members)) = &mut rest {
                members.push(("token".into(), Json::Number(token.to_string())));
            }
            j.begin_object();
            j.str_field("type", "text");
            let mut json = String::new();
            match &rest {
                Some(value) => pjson::write(&mut json, value),
                None => json.push_str(&text),
            }
            j.str_field("text", &json);
            j.end_object();
            j.end_array();
            if let Some(Json::Object(mut members)) = parsed {
                members.push(("token".into(), Json::Number(token.to_string())));
                let mut whole = String::new();
                pjson::write(&mut whole, &Json::Object(members));
                j.raw_field("structuredContent", &whole);
            }
            j.bool_field("isError", false);
        }
        Err(e) => {
            j.array_field("content");
            j.begin_object();
            j.str_field("type", "text");
            let mut detail = JsonWriter::compact();
            detail.begin_object();
            serve::write_error(&mut detail, &e);
            detail.end_object();
            j.str_field("text", &detail.into_line());
            j.end_object();
            j.end_array();
            j.bool_field("isError", true);
        }
    }
}

/// `fast-decomp mcp FILE`.
pub(crate) fn cmd_mcp(args: &Args) -> Result<ExitCode, Failure> {
    let mut mcp = Mcp { server: Server::open(args)? };
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut buf = Vec::new();
    let stdout = std::io::stdout();
    loop {
        let reply = match serve::read_request(&mut input, &mut buf, serve::REQUEST_BYTES_MAX) {
            Ok(None) => break,
            Err(e) => {
                eprintln!("fast-decomp: cannot read standard input: {e}");
                break;
            }
            Ok(Some(false)) => Some(error(None, -32600, "Invalid Request: message too long", None)),
            Ok(Some(true)) => match std::str::from_utf8(&buf) {
                Err(_) => Some(error(None, -32700, "Parse error: not UTF-8", None)),
                Ok(text) if text.trim().is_empty() => None,
                Ok(text) => mcp.message(text.trim()),
            },
        };
        if let Some(reply) = reply {
            let mut out = stdout.lock();
            if out
                .write_all(reply.as_bytes())
                .and_then(|_| out.write_all(b"\n"))
                .and_then(|_| out.flush())
                .is_err()
            {
                break;
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}
