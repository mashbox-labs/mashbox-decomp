//! `fast-decomp serve` (docs/reference/SERVE.md): a resident session answering newline-delimited JSON
//! requests on standard input, one JSON response per line on standard output. The operations
//! are the command line's vocabulary (same names and fields), plus what a long loop needs:
//! index-backed searches, call graphs to a depth, functions referencing several things,
//! batches, and `changes_since` to refresh what an agent has read after annotating.
//!
//! The operations are described once (`OPS`): the protocol's `help`, the parameter checks and
//! the MCP tools (`mcp.rs`) all read that table.

use std::io::{BufRead, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use fd_pipeline::fd_project::json::{self as pjson, Json};
use fd_pipeline::fd_project::{self, Project};
use fd_pipeline::{FuncId, JsonWriter, Resident, Selector, Session, TextOptions, Va};

use crate::search::Blob;
use crate::{Args, Failure, usage_error};

/// The kind of a parameter's value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Str,
    Int,
    Bool,
    /// A hexadecimal string (`"0x1400a1b20"`) or a number.
    Address,
    Object,
    Array,
}

pub(crate) struct Param {
    pub name: &'static str,
    pub kind: Kind,
    pub about: &'static str,
    pub required: bool,
}

pub(crate) struct Op {
    pub name: &'static str,
    pub about: &'static str,
    pub params: &'static [Param],
}

const fn p(name: &'static str, kind: Kind, about: &'static str) -> Param {
    Param { name, kind, about, required: false }
}

const fn req(name: &'static str, kind: Kind, about: &'static str) -> Param {
    Param { name, kind, about, required: true }
}

/// Rows of a listing, by default and at most.
pub(crate) const LIMIT: usize = 100;
pub(crate) const LIMIT_MAX: usize = 5000;
/// Bytes of a text (decompiled C, disassembly) in one answer, by default and at most.
pub(crate) const TEXT_BYTES: usize = 60_000;
pub(crate) const TEXT_BYTES_MAX: usize = 2_000_000;
/// Depth of `callers`/`callees`, at most; requests of a `batch`, at most; bytes of a request.
pub(crate) const DEPTH_MAX: u64 = 8;
pub(crate) const BATCH_MAX: usize = 64;
pub(crate) const REQUEST_BYTES_MAX: usize = 16 << 20;

const FUNCTION: Param = p(
    "function",
    Kind::Str,
    "the function: a name in any form (raw, demangled, Class::method, C identifier) or an address `0x...` anywhere inside it",
);
const ADDRESS: Param = p("address", Kind::Address, "the function by an address anywhere inside it");
const LIMIT_P: Param = p("limit", Kind::Int, "rows to return (default 100, at most 5000)");
const CURSOR: Param = p("cursor", Kind::Str, "the `next` of the previous page");
const MAX_BYTES: Param =
    p("max_bytes", Kind::Int, "bytes of text to return (default 60000, at most 2000000)");
const OFFSET: Param =
    p("offset", Kind::Int, "byte offset in the text to start from: the `next_offset` of the previous answer");

pub(crate) const OPS: &[Op] = &[
    Op {
        name: "info",
        about: "The binary, the session (functions, time to open, memory), the project directory and the current change token.",
        params: &[],
    },
    Op { name: "help", about: "Every operation with its parameters (this table).", params: &[] },
    Op {
        name: "functions",
        about: "Functions by address, with name, C name, demangled name, name source, source file, flags and caller count. Filters combine: name (substring of any name form), regex (on any name form), source (source file substring), class (functions holding a slot of, or constructing/destroying, classes whose name contains it), flag. Paged.",
        params: &[
            p("address", Kind::Address, "keep the function starting at or containing this address"),
            p("name", Kind::Str, "keep names containing this, in any form, ignoring case"),
            p(
                "regex",
                Kind::Str,
                "keep names matching this regular expression (any form; `(?i)` ignores case)",
            ),
            p("source", Kind::Str, "keep functions whose reporter calls name a source file containing this"),
            p(
                "class",
                Kind::Str,
                "keep methods, constructors and destructors of classes whose name contains this",
            ),
            p(
                "flag",
                Kind::Str,
                "keep functions with this discovery flag (noreturn, import-thunk, unresolved-jump, ...)",
            ),
            LIMIT_P,
            CURSOR,
        ],
    },
    Op {
        name: "decompile",
        about: "One function's C text, exactly as a full export writes it with the current project, and its facts (signature with each parameter's location and status, callees, callers, strings, globals, class roles, the project's notes, diagnostics). Long texts come in windows of max_bytes; `changed_in` is the change token of its last change. Pass `exact: true` with an address to split and decompile a standalone function starting at that exact address.",
        params: &[
            FUNCTION,
            ADDRESS,
            p("exact", Kind::Bool, "discover and decompile a standalone function starting at the exact `address` (default false)"),
            p("addresses", Kind::Bool, "end every statement with the address of its machine instruction"),
            p("facts", Kind::Bool, "include the facts (default true); false returns the text only"),
            MAX_BYTES,
            OFFSET,
        ],
    },
    Op {
        name: "disasm",
        about: "One function's disassembly, block by block, with each block's end and edges. When an interior `address` is given, starts at that address; `offset` is a byte offset from function entry (or an absolute VA).",
        params: &[FUNCTION, ADDRESS, MAX_BYTES, OFFSET],
    },
    Op {
        name: "xrefs",
        about: "Cross references, one of: address (who uses it, who calls it), function (what it calls and uses, then its callers and the virtual calls that can reach it), string (who uses the strings containing it), class (who uses its vtables, who calls its constructors and destructors), global (by name or address: who uses it). Rows: direction, function, name, address, kind, widths, target. Paged.",
        params: &[
            p("address", Kind::Address, "an address"),
            FUNCTION,
            p("string", Kind::Str, "text the strings contain (ignoring ASCII case)"),
            p("class", Kind::Str, "a class: demangled name, C identifier or RTTI name, exactly"),
            p("global", Kind::Str, "a global by name (as the text prints it) or address"),
            LIMIT_P,
            CURSOR,
        ],
    },
    Op {
        name: "strings",
        about: "Strings of the data index with the functions that use them: address, encoding, length, referenced, section, text, functions. Filters: grep (substring, ignoring ASCII case) or regex. Paged.",
        params: &[
            p("grep", Kind::Str, "keep strings containing this (ignoring ASCII case)"),
            p("regex", Kind::Str, "keep strings matching this regular expression"),
            p("referenced", Kind::Bool, "keep only strings some function uses"),
            LIMIT_P,
            CURSOR,
        ],
    },
    Op {
        name: "globals",
        about: "Globals the code uses: address, name, section, size, widths, access, functions, demangled. Paged.",
        params: &[
            p("name", Kind::Str, "keep globals whose name contains this (ignoring case)"),
            LIMIT_P,
            CURSOR,
        ],
    },
    Op {
        name: "classes",
        about: "C++ classes: id, name, hierarchy, bases, tables, slots, size, constructors, destructors. Paged.",
        params: &[
            p("name", Kind::Str, "keep classes whose name contains this (ignoring case)"),
            LIMIT_P,
            CURSOR,
        ],
    },
    Op {
        name: "class",
        about: "One class: names, bases, derived classes, every vtable slot with its function and owner, constructor and destructor candidates, the functions referring to its tables (text).",
        params: &[
            p("name", Kind::Str, "demangled name, C identifier or RTTI name, exactly"),
            p("id", Kind::Int, "the class id of `classes`"),
        ],
    },
    Op {
        name: "vtables",
        about: "Virtual function tables: table, class, evidence, slot, function, name, installers. Paged.",
        params: &[
            p("class", Kind::Str, "keep tables whose class contains this (ignoring case)"),
            LIMIT_P,
            CURSOR,
        ],
    },
    Op {
        name: "callers",
        about: "The functions that call a function (calls and tail calls), to a depth (1: direct callers; at most 8), breadth first: address, name, depth, kind, from.",
        params: &[FUNCTION, ADDRESS, p("depth", Kind::Int, "levels (default 1, at most 8)"), LIMIT_P],
    },
    Op {
        name: "callees",
        about: "The functions a function calls (calls and tail calls), to a depth (default 1, at most 8), breadth first.",
        params: &[FUNCTION, ADDRESS, p("depth", Kind::Int, "levels (default 1, at most 8)"), LIMIT_P],
    },
    Op {
        name: "common_refs",
        about: "The functions that reference all of 2 to 8 things: each a {\"function\": ...}, {\"address\": ...}, {\"string\": ...} (substring), {\"global\": ...} or {\"class\": ...}. A function is referenced by its callers and the users of its address. Paged.",
        params: &[req("refs", Kind::Array, "the things, as objects with one key each"), LIMIT_P, CURSOR],
    },
    Op {
        name: "search_const",
        about: "Search all decoded instructions (and folded read-only scalars) for integer immediates or displacements: an exact `value` (hex or integer, e.g. \"0x10200c\", \"0xc020462a\") or an inclusive `min`..`max` range (e.g. an MMIO BAR window \"0x100000\"..\"0x10ffff\"). Rows: function, name, insn_addr, value, kind (imm|disp|mem_disp), disasm. Paged.",
        params: &[
            p("value", Kind::Address, "exact constant value to match (hex string or integer)"),
            p("min", Kind::Address, "inclusive range lower bound (use with `max`)"),
            p("max", Kind::Address, "inclusive range upper bound (use with `min`)"),
            FUNCTION,
            p("name", Kind::Str, "keep hits in functions whose name contains this (ignoring case)"),
            p("kind", Kind::Str, "filter by operand kind: imm, disp or mem_disp"),
            LIMIT_P,
            CURSOR,
        ],
    },
    Op {
        name: "search_bytes",
        about: "Scan mapped sections for a masked byte pattern (IDA/Ghidra style, e.g. \"48 8B 05 ?? ?? ?? ?? 81\" or \"48 8b 05 ? ? ? ?\"). Returns address, section, owning function (or null) and matched_hex. Paged.",
        params: &[
            req("pattern", Kind::Str, "hex byte pattern with wildcards (`?`, `??`, or nibble `4?`)"),
            p("section", Kind::Str, "restrict scan to the named section (e.g. \".text\", \".rdata\")"),
            p("exec_only", Kind::Bool, "scan executable sections only (default false)"),
            LIMIT_P,
            CURSOR,
        ],
    },
    Op {
        name: "read_mem",
        about: "Read raw bytes from the binary image at a virtual address and format as hex, u8, u16, u32, u64, ptrs (aligned 64-bit pointers resolved against functions, imports, symbols and strings), ascii or utf16, with section, perms and an ASCII preview.",
        params: &[
            req("address", Kind::Address, "virtual address to read from (e.g. \"0x1c0028000\")"),
            p("length", Kind::Int, "bytes to read (default 64, at most 4096)"),
            p("format", Kind::Str, "output view: hex (default), u8, u16, u32, u64, ptrs, ascii or utf16"),
        ],
    },
    Op {
        name: "hw_scan",
        about: "One-shot hardware, GPU, FPGA and kernel driver surface map: groups calls/xrefs to MMIO/PCI/DMA/IRQ/IOCTL/firmware/GPU APIs, detects base+large-displacement MMIO register offset clusters per function, identifies Linux _IO* / Windows CTL_CODE / switch dispatch IOCTL candidates, and locates candidate function-pointer dispatch and PCI-ID data tables.",
        params: &[p("limit", Kind::Int, "items per category (default 25, at most 200)")],
    },
    Op {
        name: "decompile_tree",
        about: "Walks the call tree several layers deep from a target function, scores reachable branches by activity/signal density (subtree reachability, MMIO/large constants, hardware APIs, strings, indirect calls, instructions), and returns an indented ASCII heatmap, structured nodes, and bundled multi-layer C pseudocode for the root and top-ranked functions.",
        params: &[
            FUNCTION,
            ADDRESS,
            p("depth", Kind::Int, "call-tree depth (default 2, at most 5)"),
            p("direction", Kind::Str, "callees (default), callers or both"),
            p("max_functions", Kind::Int, "functions to decompile into `text` (default 12, at most 40)"),
            MAX_BYTES,
            p(
                "skip_library",
                Kind::Bool,
                "skip external imports, library functions and tiny <16B thunks (default true)",
            ),
            p("rank_by", Kind::Str, "branch ranking: activity (default) or bfs"),
        ],
    },
    Op {
        name: "hot_trees",
        about: "Scores every function's depth-bounded call subtree across the whole binary by reachable activity (unique functions, hardware APIs, MMIO/large constants, strings, jump tables), distinguishing entry/dispatch hubs from core worker hubs, with top APIs, strings and a mini tree preview.",
        params: &[
            p("depth", Kind::Int, "subtree depth to score (default 3, at most 5)"),
            p("limit", Kind::Int, "top trees to return (default 15, at most 100)"),
            p("role", Kind::Str, "filter hub role: all (default), entry (low callers) or hub (high callers)"),
            p(
                "skip_library",
                Kind::Bool,
                "skip external imports, library functions and tiny <16B thunks (default true)",
            ),
        ],
    },
    Op {
        name: "call_path",
        about: "BFS shortest call path(s) from `from` (function/address) to `to` (function, address or imported API name such as \"MmMapIoSpace\" or \"ioctl\"). With `decompile: true`, decompiles every function along the shortest chain in one shot.",
        params: &[
            req("from", Kind::Str, "starting function name or hex address"),
            req("to", Kind::Str, "target function name, hex address, or imported API name"),
            p("max_depth", Kind::Int, "maximum call depth (default 8, at most 16)"),
            p("max_paths", Kind::Int, "shortest paths to return (default 3, at most 10)"),
            p("decompile", Kind::Bool, "decompile every function along the shortest path (default false)"),
            MAX_BYTES,
        ],
    },
    Op {
        name: "annotate",
        about: "Records into the project after validating them exactly as `fast-decomp annotate` does (written to annotations.jsonl), then the session shows them: one `record`, several `records` (annotations.jsonl objects: {\"func\":\"0x..\",\"name\":..}, {\"func\":..,\"sig\":\"int f(struct S *p)\"}, {\"field\":{\"struct\":\"S\",\"offset\":\"0x10\"},\"name\":..,\"type\":..}, {\"line\":..,\"comment\":..}, {\"global\":..,\"name\":..,\"type\":..}, {\"local\":{\"func\":..,\"param\":N},\"name\":..}, \"delete\":true retracts), or `types` (C declarations appended to types.h). Answers each record's result and how many texts may have changed (changes_since lists them).",
        params: &[
            p("record", Kind::Object, "one record"),
            p("records", Kind::Array, "several records, validated together"),
            p("types", Kind::Str, "C declarations for types.h"),
            p("dry_run", Kind::Bool, "validate without writing"),
        ],
    },
    Op {
        name: "import_defs",
        about: "Imports C `#define` register/constant definitions from `header_text`, `header_path` (a .h file or directory), or `dir` into the project's defs.jsonl so non-trivial integer constants print with inline `/* NAME */` comments.",
        params: &[
            p("header_path", Kind::Str, "path to a C header file (or directory of headers)"),
            p("header_text", Kind::Str, "inline C header text containing #define directives"),
            p("dir", Kind::Str, "directory of C headers (.h/.hh/.hpp/.inc) to scan recursively"),
            p(
                "prefix",
                Kind::Str,
                "keep only macro names starting with this prefix (other macros still fold)",
            ),
            p("group", Kind::Str, "optional logical group name stored on imported entries"),
            p("include_small", Kind::Bool, "include trivial constants 0..=15 (default false)"),
            p("dry_run", Kind::Bool, "parse and report counts without writing defs.jsonl"),
        ],
    },
    Op {
        name: "defs",
        about: "Lists imported C register/constant #define entries in the project: name, value, group, source. Filter by name (case-insensitive substring), value (exact hex/int), or group. Paged.",
        params: &[
            p("name", Kind::Str, "keep defs whose name contains this (ignoring ASCII case)"),
            p("value", Kind::Address, "keep defs with this exact numeric value (\"0x10200c\" or integer)"),
            p("group", Kind::Str, "keep defs whose group contains this (ignoring ASCII case)"),
            LIMIT_P,
            CURSOR,
        ],
    },
    Op {
        name: "project_init",
        about: "Creates the project of the binary (BINARY.fdproj next to it, or the --project directory) when there is none, with its AGENTS.md.",
        params: &[],
    },
    Op {
        name: "project_check",
        about: "Every finding about the project against the binary, with file, line and code (as `project check --json`).",
        params: &[],
    },
    Op {
        name: "project_status",
        about: "The project's records by kind and how much of the binary they name (as `project status --json`).",
        params: &[],
    },
    Op {
        name: "changes_since",
        about: "The functions whose text changed after change token `token` (every answer carries the current token): re-read those you have read. Paged.",
        params: &[req("token", Kind::Int, "a token from an earlier answer"), LIMIT_P, CURSOR],
    },
    Op {
        name: "batch",
        about: "Several requests in one round trip, answered in order: `requests` is an array of request objects (with `op`), at most 64; no nested batch.",
        params: &[req("requests", Kind::Array, "the requests")],
    },
    Op {
        name: "diff",
        about: "Structural and pseudocode diff of the open session binary against a second binary `other`. Without `function`, returns added, removed, unchanged_count, and changed functions ranked by semantic delta (constants, MMIO, strings, callees). With `function`, returns a unified C pseudocode diff.",
        params: &[
            req("other", Kind::Str, "path to the second binary to diff against the open session binary"),
            p("function", Kind::Str, "function name or address `0x...` to produce a unified C diff for"),
            p("only_changed", Kind::Bool, "omit added and removed function lists (default false)"),
            LIMIT_P,
        ],
    },
    Op {
        name: "inspect_container",
        about: "Inspect GPU and firmware containers (CUDA fatbin/cubin/PTX, AMD AMDGPU/HSACO and Clang offload bundles, PCI Option ROM and NVIDIA VBIOS BIT tables). Inspects `path` when given, else the currently open binary.",
        params: &[
            p(
                "path",
                Kind::Str,
                "optional path to inspect (standalone .rom/.vbios/.fatbin/.cubin/.hsaco/ELF/PE; defaults to the open binary)",
            ),
            p("extract_dir", Kind::Str, "optional directory to extract discovered container slices into"),
        ],
    },
    Op {
        name: "deobf",
        about: "Verified IR-level deobfuscation on one function: test-vector-verified MBA simplification, opaque branch detection, CFF detection, bounded string-decryptor emulation, and API hash resolution.",
        params: &[
            FUNCTION,
            ADDRESS,
            p("mba", Kind::Bool, "enable verified MBA simplification (default true)"),
            p("opaque", Kind::Bool, "enable opaque predicate detection (default true)"),
            p("cff", Kind::Bool, "enable CFF dispatcher detection (default true)"),
            p(
                "emu_strings",
                Kind::Bool,
                "enable bounded string decryptor & stack-string recovery (default true)",
            ),
            p("resolve_hashes", Kind::Bool, "enable API hash resolution (default true)"),
        ],
    },
    Op {
        name: "slice",
        about: "Static SSA backward/forward slicing on one function, or inter-procedural source-to-sink dataflow analysis with dominating guard detection.",
        params: &[
            FUNCTION,
            ADDRESS,
            p("direction", Kind::Str, "backward, forward, or dataflow"),
            p("var", Kind::Str, "anchor SSA var, register, or callee name for backward/forward slice"),
            p("profile", Kind::Str, "dataflow profile: io-memory, command-exec, or config-flow"),
            p("source", Kind::Str, "comma-separated source function names"),
            p("sink", Kind::Str, "comma-separated sink function names"),
            p("depth", Kind::Int, "max inter-procedural call depth (default 4)"),
            LIMIT_P,
        ],
    },
    Op {
        name: "trace",
        about: "Dynamic execution trace ingestion (drcov v2 or JSON), differential coverage (diff), and inline C trace annotation (annotate).",
        params: &[
            req("mode", Kind::Str, "import, diff, or annotate"),
            p("trace", Kind::Str, "trace file path or saved trace name (for import/annotate)"),
            p("trace_a", Kind::Str, "first trace path or saved name (for diff/annotate)"),
            p("trace_b", Kind::Str, "second trace path or saved name (for diff/annotate)"),
            p("name", Kind::Str, "optional label when importing a trace"),
            FUNCTION,
            ADDRESS,
        ],
    },
    Op {
        name: "extract",
        about: "Extract one function and its local callees into standalone compilable C11 source, verified against the IR/AST oracle on corner and random inputs.",
        params: &[
            FUNCTION,
            ADDRESS,
            p("depth", Kind::Int, "max local callee depth (default 3)"),
            p("max_functions", Kind::Int, "max extracted functions (default 16)"),
            p("verify", Kind::Bool, "verify via IR/AST oracle (default true)"),
            p("vectors", Kind::Int, "verification vector count (default 64)"),
            p(
                "compile_check",
                Kind::Bool,
                "run `cc -std=c11 -fsyntax-only` check if available (default false)",
            ),
        ],
    },
    Op {
        name: "migrate",
        about: "Port an existing `.fdproj/` from `old_binary` onto the currently open binary using semantic matching, reloading the session project unless `dry_run` is true.",
        params: &[
            req(
                "old_binary",
                Kind::Str,
                "path to the previous binary build whose `.fdproj/` should be migrated",
            ),
            p(
                "old_project",
                Kind::Str,
                "optional path to old `.fdproj/` directory (default `<old_binary>.fdproj`)",
            ),
            p("dry_run", Kind::Bool, "preview migration without writing to disk (default false)"),
            p("force", Kind::Bool, "overwrite existing target `.fdproj/` (default false)"),
        ],
    },
    Op {
        name: "sig_info",
        about: "Read-only code-signature and binary hardening inspection (PE Authenticode/HVCI, Linux .ko module sig/.modinfo/RELRO/NX/PIE, Mach-O LC_CODE_SIGNATURE/Team ID/CDHash/entitlements). Inspects `path` when given, else the currently open binary.",
        params: &[p("path", Kind::Str, "optional binary path (defaults to the open binary)")],
    },
];

/// Why a request was not answered: a stable code, a message, the command line's exit code for
/// the same failure (1: problems found, 2: bad usage or input), and details as JSON.
#[derive(Debug)]
pub(crate) struct OpError {
    pub code: &'static str,
    pub message: String,
    pub exit: u8,
    pub detail: Option<String>,
}

fn bad(code: &'static str, message: impl Into<String>) -> OpError {
    OpError { code, message: message.into(), exit: 2, detail: None }
}

fn failed(code: &'static str, message: impl Into<String>) -> OpError {
    OpError { code, message: message.into(), exit: 1, detail: None }
}

/// The modification state of the project's files, to notice edits made behind the session.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Stamp(Vec<Option<(u64, SystemTime)>>);

fn stamp(dir: &Path) -> Stamp {
    let files =
        [fd_project::META_FILE, fd_project::ANNOTATIONS_FILE, fd_project::TYPES_FILE, fd_project::DEFS_FILE];
    Stamp(
        files
            .iter()
            .map(|f| std::fs::metadata(dir.join(f)).ok().and_then(|m| Some((m.len(), m.modified().ok()?))))
            .collect(),
    )
}

/// The parameters of a request.
struct Params<'a>(&'a Json);

impl<'a> Params<'a> {
    fn get(&self, key: &str) -> Option<&'a Json> {
        self.0.get(key).filter(|v| **v != Json::Null)
    }

    fn str(&self, key: &str) -> Result<Option<&'a str>, OpError> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v
                .as_str()
                .map(Some)
                .ok_or_else(|| bad("bad-param", format!("`{key}`: a string, not {}", v.describe()))),
        }
    }

    fn uint(&self, key: &str) -> Result<Option<u64>, OpError> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => {
                v.as_u64().or_else(|| v.as_str().and_then(crate::parse_number)).map(Some).ok_or_else(|| {
                    bad("bad-param", format!("`{key}`: a non-negative integer, not {}", v.describe()))
                })
            }
        }
    }

    fn flag(&self, key: &str, default: bool) -> Result<bool, OpError> {
        match self.get(key) {
            None => Ok(default),
            Some(Json::Bool(b)) => Ok(*b),
            Some(v) => Err(bad("bad-param", format!("`{key}`: true or false, not {}", v.describe()))),
        }
    }

    fn address(&self, key: &str) -> Result<Option<u64>, OpError> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => {
                v.as_u64().or_else(|| v.as_str().and_then(crate::parse_number)).map(Some).ok_or_else(|| {
                    bad(
                        "bad-param",
                        format!("`{key}`: an address such as \"0x401000\", not {}", v.describe()),
                    )
                })
            }
        }
    }

    fn limit(&self) -> Result<usize, OpError> {
        Ok((self.uint("limit")?.unwrap_or(LIMIT as u64) as usize).clamp(1, LIMIT_MAX))
    }

    fn cursor(&self) -> Result<usize, OpError> {
        match self.str("cursor")? {
            None => Ok(0),
            Some(c) => c
                .parse()
                .map_err(|_| bad("bad-param", format!("`cursor`: `{c}` is no cursor this session gave"))),
        }
    }
}

/// Checks a request's parameters against the operation's table: unknown keys (with the closest
/// known one), kinds, required ones.
fn check_params(op: &Op, params: &Json) -> Result<(), OpError> {
    let Json::Object(members) = params else { return Err(bad("bad-request", "a request is a JSON object")) };
    for (key, value) in members {
        if key == "id" || key == "op" {
            continue;
        }
        let Some(param) = op.params.iter().find(|p| p.name == key) else {
            let known: Vec<&str> = op.params.iter().map(|p| p.name).collect();
            let hint = fd_project::record::suggest(key, known.iter().copied())
                .map(|k| format!(" (did you mean `{k}`?)"))
                .unwrap_or_default();
            return Err(bad(
                "bad-param",
                format!(
                    "`{}` takes no parameter `{key}`{hint}; it takes: {}",
                    op.name,
                    if known.is_empty() { "none".to_string() } else { known.join(", ") }
                ),
            ));
        };
        let fits = match (param.kind, value) {
            (_, Json::Null) => true,
            (Kind::Str, Json::String(_)) | (Kind::Bool, Json::Bool(_)) | (Kind::Object, Json::Object(_)) => {
                true
            }
            (Kind::Array, Json::Array(_)) => true,
            (Kind::Int, Json::Number(_)) => true,
            (Kind::Int | Kind::Address, Json::String(s)) => crate::parse_number(s).is_some(),
            (Kind::Address, Json::Number(_)) => true,
            _ => false,
        };
        if !fits {
            return Err(bad(
                "bad-param",
                format!("`{key}` of `{}`: {}, not {}", op.name, kind_name(param.kind), value.describe()),
            ));
        }
    }
    for param in op.params.iter().filter(|p| p.required) {
        if params.get(param.name).is_none_or(|v| *v == Json::Null) {
            return Err(bad("bad-param", format!("`{}` needs `{}`: {}", op.name, param.name, param.about)));
        }
    }
    Ok(())
}

pub(crate) fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Str => "a string",
        Kind::Int => "a non-negative integer",
        Kind::Bool => "true or false",
        Kind::Address => "an address (\"0x401000\" or a number)",
        Kind::Object => "an object",
        Kind::Array => "an array",
    }
}

/// A page of `total` rows from `start`: the rows' range and the next cursor.
fn page(total: usize, start: usize, limit: usize) -> (std::ops::Range<usize>, Option<String>) {
    let start = start.min(total);
    let end = (start + limit).min(total);
    (start..end, (end < total).then(|| end.to_string()))
}

fn write_page_end(j: &mut JsonWriter, total: usize, next: Option<String>) {
    j.u64_field("total", total as u64);
    match next {
        Some(n) => j.str_field("next", &n),
        None => j.null_field("next"),
    }
}

/// Rows of a tab-separated listing (its first line the header) as JSON objects with the
/// header's column names (`-` is `null`): those `keep` keeps, a page of them.
fn tsv_rows(
    j: &mut JsonWriter,
    key: &str,
    tsv: &str,
    keep: &dyn Fn(&[&str], &[&str]) -> bool,
    start: usize,
    limit: usize,
) {
    let mut lines = tsv.lines();
    let header: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
    let rows: Vec<Vec<&str>> =
        lines.map(|l| l.split('\t').collect::<Vec<_>>()).filter(|r| keep(&header, r)).collect();
    let (range, next) = page(rows.len(), start, limit);
    tsv_array(j, key, &header, &rows[range]);
    write_page_end(j, rows.len(), next);
}

/// `rows` as an array of objects with the `header`'s names.
fn tsv_array(j: &mut JsonWriter, key: &str, header: &[&str], rows: &[Vec<&str>]) {
    j.array_field(key);
    for row in rows {
        j.begin_object();
        for (k, name) in header.iter().enumerate() {
            match row.get(k) {
                Some(&"-") | None => j.null_field(name),
                Some(v) => j.str_field(name, v),
            }
        }
        j.end_object();
    }
    j.end_array();
}

fn column<'r>(header: &[&str], row: &'r [&str], name: &str) -> &'r str {
    header.iter().position(|h| *h == name).and_then(|k| row.get(k)).copied().unwrap_or("")
}

/// A window of `text` from `offset`, at most `max` bytes, cut at a line end when one is in it.
fn window(text: &str, offset: usize, max: usize) -> (&str, Option<usize>) {
    let mut start = offset.min(text.len());
    while !text.is_char_boundary(start) {
        start += 1;
    }
    let rest = &text[start..];
    if rest.len() <= max {
        return (rest, None);
    }
    let mut cut = max;
    while !rest.is_char_boundary(cut) {
        cut -= 1;
    }
    if let Some(nl) = rest[..cut].rfind('\n') {
        cut = nl + 1;
    }
    (&rest[..cut], Some(start + cut))
}

fn write_window(j: &mut JsonWriter, text: &str, params: &Params<'_>) -> Result<(), OpError> {
    let max = (params.uint("max_bytes")?.unwrap_or(TEXT_BYTES as u64) as usize).clamp(256, TEXT_BYTES_MAX);
    let offset = params.uint("offset")?.unwrap_or(0) as usize;
    let (part, next) = window(text, offset, max);
    j.str_field("text", part);
    j.u64_field("text_bytes", text.len() as u64);
    j.u64_field("offset", offset.min(text.len()) as u64);
    j.bool_field("truncated", next.is_some());
    match next {
        Some(n) => j.u64_field("next_offset", n as u64),
        None => j.null_field("next_offset"),
    }
    Ok(())
}

/// Whether function `id`'s name in any form contains `lower` (lower case).
fn name_contains(session: &Session, id: FuncId, lower: &str) -> bool {
    let names = session.names();
    names.function(id).to_string().to_lowercase().contains(lower)
        || names
            .function_name(id)
            .forms
            .is_some_and(|n| [n.full, n.short, n.ident].iter().any(|t| t.to_lowercase().contains(lower)))
}

fn regex(pattern: &str) -> Result<regex_lite::Regex, OpError> {
    regex_lite::RegexBuilder::new(pattern)
        .size_limit(1 << 20)
        .build()
        .map_err(|e| bad("bad-param", format!("`regex`: {e}")))
}

/// The resident session and what the protocol keeps around it.
pub(crate) struct Server {
    resident: Resident,
    file: String,
    /// The project directory: `--project`, else `FILE.fdproj` (which may not exist yet).
    dir: PathBuf,
    force: bool,
    stamp: Stamp,
    sha256: Option<String>,
    /// The strings' texts (as written, and ASCII-lower-cased) and the functions' names in every
    /// form, lower-cased, with the change token they were built at: for searches.
    strings_text: std::cell::OnceCell<(Blob, Blob)>,
    names_text: std::cell::RefCell<Option<(u64, std::rc::Rc<Blob>)>>,
    /// Cached second binary session and summary for repeated `diff` queries in one session.
    diff_cache: Option<(String, Option<SystemTime>, Session, fd_diff::DiffSummary)>,
}

impl Server {
    /// Opens FILE and analyses the whole program (progress on standard error).
    pub(crate) fn open(args: &Args) -> Result<Server, Failure> {
        let options = args.options()?;
        let dir = match args.value("--project") {
            Some(d) => PathBuf::from(d),
            None => fd_project::default_dir(Path::new(&args.file)),
        };
        eprintln!("fast-decomp: {}: analysing the whole program (once)...", args.file);
        let clock = Instant::now();
        let resident =
            Resident::open(&args.file, &options).map_err(|e| usage_error(format!("{}: {e}", args.file)))?;
        for message in resident.session().debug_messages() {
            eprintln!("fast-decomp: {}: {message}", args.file);
        }
        fd_pipeline::release_free_memory();
        eprintln!(
            "fast-decomp: {}: ready: {} functions in {:.2} s{}",
            args.file,
            resident.session().program().num_functions(),
            clock.elapsed().as_secs_f64(),
            resident
                .session()
                .project()
                .map_or(String::new(), |b| format!(", project {}", b.project.dir.display()))
        );
        let stamp = stamp(&dir);
        Ok(Server {
            resident,
            file: args.file.clone(),
            dir,
            force: args.has("--force"),
            stamp,
            sha256: None,
            strings_text: std::cell::OnceCell::new(),
            names_text: std::cell::RefCell::new(None),
            diff_cache: None,
        })
    }

    pub(crate) fn token(&self) -> u64 {
        self.resident.generation()
    }

    /// Takes the project files as they are on disk now when they changed since the session
    /// last read them (an agent's own edits of `annotations.jsonl` or `types.h`).
    fn refresh(&mut self) -> Result<(), OpError> {
        let now = stamp(&self.dir);
        if now == self.stamp {
            return Ok(());
        }
        self.reload()
    }

    /// Reads the project directory again and shows it.
    fn reload(&mut self) -> Result<(), OpError> {
        self.stamp = stamp(&self.dir);
        if !self.dir.join(fd_project::META_FILE).exists() {
            if self.resident.session().project().is_some() {
                self.resident.set_project(None, false);
            }
            return Ok(());
        }
        let session = self.resident.session();
        let (project, unverified) = fd_pipeline::read_project(session, &self.dir, self.force)
            .map_err(|e| failed("project", format!("the project could not be read again: {e}")))?;
        let update = self.resident.set_project(Some(Arc::new(project)), unverified);
        // The tables the change rebuilt (names, class types) leave their old copies free:
        // returned to the system, so that hours of annotations do not keep them resident.
        fd_pipeline::release_free_memory();
        eprintln!(
            "fast-decomp: project read again ({} texts may have changed; {:.1} ms; token {})",
            update.affected,
            update.time.as_secs_f64() * 1e3,
            update.generation
        );
        Ok(())
    }

    /// Answers one operation: its result as a compact JSON object, or why not. Panics are
    /// caught and reported for this request alone.
    pub(crate) fn call(&mut self, op: &str, params: &Json) -> Result<String, OpError> {
        let Some(spec) = OPS.iter().find(|o| o.name == op) else {
            let hint = fd_project::record::suggest(op, OPS.iter().map(|o| o.name))
                .map(|k| format!(" (did you mean `{k}`?)"))
                .unwrap_or_default();
            return Err(bad("unknown-op", format!("no operation `{op}`{hint}; `help` lists them")));
        };
        check_params(spec, params)?;
        self.refresh()?;
        match catch_unwind(AssertUnwindSafe(|| self.dispatch(op, &Params(params)))) {
            Ok(result) => result,
            Err(payload) => {
                let message = payload
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied())
                    .unwrap_or("panic");
                Err(failed("internal", format!("internal error (a bug): {message}")))
            }
        }
    }

    fn dispatch(&mut self, op: &str, params: &Params<'_>) -> Result<String, OpError> {
        if op == "inspect_container" {
            return self.op_inspect_container(params);
        }
        if op == "deobf" {
            return self.op_deobf(params);
        }
        if op == "slice" {
            return self.op_slice(params);
        }
        if op == "trace" {
            return self.op_trace(params);
        }
        if op == "extract" {
            return self.op_extract(params);
        }
        if op == "migrate" {
            return self.op_migrate(params);
        }
        if op == "sig_info" {
            return self.op_sig_info(params);
        }
        let mut j = JsonWriter::compact();
        j.begin_object();
        match op {
            "info" => self.info(&mut j),
            "help" => help(&mut j),
            "functions" => self.functions(&mut j, params)?,
            "decompile" => self.decompile(&mut j, params)?,
            "disasm" => self.disasm(&mut j, params)?,
            "xrefs" => self.xrefs(&mut j, params)?,
            "strings" => self.strings(&mut j, params)?,
            "globals" => self.globals(&mut j, params)?,
            "classes" => self.classes(&mut j, params)?,
            "class" => self.class(&mut j, params)?,
            "vtables" => self.vtables(&mut j, params)?,
            "callers" => self.graph(&mut j, params, true)?,
            "callees" => self.graph(&mut j, params, false)?,
            "common_refs" => self.common_refs(&mut j, params)?,
            "search_const" => self.search_const(&mut j, params)?,
            "search_bytes" => self.search_bytes(&mut j, params)?,
            "read_mem" => self.read_mem(&mut j, params)?,
            "hw_scan" => self.hw_scan(&mut j, params)?,
            "decompile_tree" => self.decompile_tree(&mut j, params)?,
            "hot_trees" => self.hot_trees(&mut j, params)?,
            "call_path" => self.call_path(&mut j, params)?,
            "annotate" => self.annotate(&mut j, params)?,
            "import_defs" => self.import_defs(&mut j, params)?,
            "defs" => self.defs(&mut j, params)?,
            "project_init" => self.project_init(&mut j)?,
            "project_check" => self.project_check(&mut j)?,
            "project_status" => self.project_status(&mut j)?,
            "changes_since" => self.changes_since(&mut j, params)?,
            "batch" => self.batch(&mut j, params)?,
            "diff" => self.op_diff(&mut j, params)?,
            _ => return Err(bad("unknown-op", format!("no operation `{op}`"))),
        }
        j.end_object();
        Ok(j.into_line())
    }

    fn session(&self) -> &Session {
        self.resident.session()
    }

    /// The function a request names (`function` or `address`).
    fn select(&self, params: &Params<'_>) -> Result<FuncId, OpError> {
        let session = self.session();
        let by_address = |va: u64| {
            session
                .select(Selector::Address(Va(va)))
                .map_err(|_| bad("not-found", format!("no function starts at or contains {va:#x}")))
        };
        match (params.str("function")?, params.address("address")?) {
            (Some(name), None) => match session.select(Selector::Name(name)) {
                Ok(id) => Ok(id),
                Err(fd_pipeline::SelectError::Ambiguous(ids)) => {
                    let mut e = bad(
                        "ambiguous",
                        format!(
                            "{} functions are named `{name}`: choose one by its address or C name",
                            ids.len()
                        ),
                    );
                    e.detail = Some(candidates(session, &ids));
                    Err(e)
                }
                Err(fd_pipeline::SelectError::NotFound) => {
                    if let Some(va) = crate::parse_number(name).filter(|_| name.starts_with("0x")) {
                        return by_address(va);
                    }
                    let lower = name.to_lowercase();
                    let similar: Vec<FuncId> = session
                        .functions()
                        .filter(|f| name_contains(session, f.id, &lower))
                        .take(10)
                        .map(|f| f.id)
                        .collect();
                    let mut e = bad(
                        "not-found",
                        if similar.is_empty() {
                            format!(
                                "no function is named `{name}` (functions with `name` or `regex` searches names)"
                            )
                        } else {
                            format!("no function is named `{name}`; `candidates` lists names containing it")
                        },
                    );
                    e.detail = Some(candidates(session, &similar));
                    Err(e)
                }
            },
            (None, Some(va)) => by_address(va),
            _ => Err(bad("bad-param", "give exactly one of `function` and `address`")),
        }
    }

    fn info(&self, j: &mut JsonWriter) {
        let session = self.session();
        let stats = self.resident.open_stats();
        j.str_field("binary", &self.file);
        j.str_field("format", &format!("{:?}", session.image().format()));
        j.str_field("abi", session.abi().name);
        j.u64_field("functions", session.program().num_functions() as u64);
        match session.project() {
            Some(b) => j.str_field("project", &b.project.dir.display().to_string()),
            None => j.null_field("project"),
        }
        j.str_field("project_dir", &self.dir.display().to_string());
        j.u64_field("token", self.token());
        j.f64_field("open_seconds", stats.total.as_secs_f64(), 2);
        if let Some((anon, file)) = fd_pipeline::rss_now() {
            j.u64_field("resident_mb", (anon + file) / 1_000_000);
        }
        j.object_field("limits");
        j.u64_field("rows_default", LIMIT as u64);
        j.u64_field("rows_max", LIMIT_MAX as u64);
        j.u64_field("text_bytes_default", TEXT_BYTES as u64);
        j.u64_field("text_bytes_max", TEXT_BYTES_MAX as u64);
        j.u64_field("depth_max", DEPTH_MAX);
        j.u64_field("batch_max", BATCH_MAX as u64);
        j.u64_field("request_bytes_max", REQUEST_BYTES_MAX as u64);
        j.end_object();
        j.str_field(
            "guarantee",
            "every decompile text is the text a full export writes with the current project, before and after annotations",
        );
    }

    fn functions(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let session = self.session();
        let address = params.address("address")?;
        let name = params.str("name")?.map(str::to_lowercase);
        let addr_from_name = if address.is_none() {
            name.as_deref().filter(|s| s.starts_with("0x")).and_then(crate::parse_number)
        } else {
            None
        };
        let target_va = address.or(addr_from_name);
        let target_func = target_va.and_then(|va| session.select(Selector::Address(Va(va))).ok());
        let re = params.str("regex")?.map(regex).transpose()?;
        let from_source = params.str("source")?.map(|s| fd_pipeline::functions_from_source(session, s));
        let class_ids = params.str("class")?.map(|c| fd_pipeline::matching_classes(session, Some(c)));
        let flag = params.str("flag")?;
        let names = session.names();
        let classes = session.class_index();
        let named = name.as_ref().map(|n| self.names_containing(n));
        let keep = |id: FuncId| {
            let addr_ok = if address.is_some() { target_func == Some(id) } else { true };
            let name_ok = named.as_ref().is_none_or(|ids| {
                ids.binary_search(&id.index()).is_ok()
                    || (addr_from_name.is_some() && target_func == Some(id))
            });
            addr_ok
                && name_ok
                && re.as_ref().is_none_or(|re| {
                    re.is_match(&names.function(id).to_string())
                        || names.function_name(id).forms.is_some_and(|n| {
                            re.is_match(n.full) || re.is_match(n.short) || re.is_match(n.ident)
                        })
                })
                && from_source.as_ref().is_none_or(|ids| ids.binary_search(&id).is_ok())
                && flag.is_none_or(|f| session.flags(id).any(|g| g == f))
                && class_ids.as_ref().is_none_or(|ids| {
                    classes.roles(session.program().function(id).entry().0).any(|role| {
                        let class = match role {
                            fd_pipeline::fd_classes::Role::Slot { class, .. } => class,
                            fd_pipeline::fd_classes::Role::Structor(k) => classes.structor(k).class,
                        };
                        ids.contains(&class)
                    })
                })
        };
        let ids: Vec<FuncId> = session.functions().map(|f| f.id).filter(|&id| keep(id)).collect();
        let (range, next) = page(ids.len(), params.cursor()?, params.limit()?);
        j.array_field("functions");
        for &id in &ids[range] {
            function_row(j, session, id);
        }
        j.end_array();
        write_page_end(j, ids.len(), next);
        Ok(())
    }

    fn decompile(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let exact = params.flag("exact", false)?;
        let req_va = params.address("address")?.or_else(|| {
            params
                .str("function")
                .ok()
                .flatten()
                .filter(|s| s.starts_with("0x") || s.starts_with("0X"))
                .and_then(crate::parse_number)
        });
        let text_options = TextOptions { addresses: params.flag("addresses", false)? };
        if exact {
            let va = req_va.ok_or_else(|| bad("bad-param", "`exact: true` requires a hex `address`"))?;
            let mut opts = self.session().options().clone();
            opts.jobs = 1;
            let exact_session = fd_pipeline::open_exact(&self.file, va, &opts)
                .map_err(|e| failed("internal", e.to_string()))?;
            let id = exact_session
                .program()
                .function_at(Va(va))
                .ok_or_else(|| bad("not-found", format!("{va:#x} is not in executable memory")))?;
            let mut worker = exact_session.new_worker();
            let output = exact_session.decompile_one(
                id,
                &mut worker,
                &fd_pipeline::FuncOptions { verify: None, text: text_options },
            );
            let text = output.text.to_string();
            if params.flag("facts", true)? {
                fd_pipeline::write_decompile_fields(j, &exact_session, &output, &text);
            } else {
                j.str_field("address", &Va(va).to_string());
                j.str_field("name", &exact_session.names().function(id).to_string());
                j.str_field("state", output.state.name());
            }
            j.bool_field("exact", true);
            j.u64_field("changed_in", self.token());
            return write_window(j, &text, params);
        }
        let id = self.select(params)?;
        let entry = self.session().program().function(id).entry().0;
        let mut worker = self.resident.worker();
        let rendered = self.resident.render(id, &mut worker, text_options);
        if params.flag("facts", true)? {
            fd_pipeline::write_decompile_fields(j, self.session(), &rendered.output, &rendered.text);
        } else {
            j.str_field("address", &self.session().program().function(id).entry().to_string());
            j.str_field("name", &self.session().names().function(id).to_string());
            j.str_field("state", rendered.output.state.name());
        }
        if let Some(va) = req_va.filter(|&va| va != entry) {
            j.str_field("resolved_from", &format!("{va:#x}"));
        }
        j.u64_field("changed_in", self.resident.text_state(id).1);
        write_window(j, &rendered.text, params)
    }

    fn disasm(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let id = self.select(params)?;
        let session = self.session();
        let func = session.program().function(id);
        let entry = func.entry().0;
        let req_va = params.address("address")?.or_else(|| {
            params
                .str("function")
                .ok()
                .flatten()
                .filter(|s| s.starts_with("0x") || s.starts_with("0X"))
                .and_then(crate::parse_number)
        });
        let max = (params.uint("max_bytes")?.unwrap_or(TEXT_BYTES as u64) as usize).clamp(256, TEXT_BYTES_MAX);
        // `offset` is a byte offset from function entry, or an absolute VA (`>= entry` or `"0x..."`).
        let explicit_offset = match params.address("offset") {
            Ok(Some(v)) => Some(v),
            Ok(None) => None,
            Err(_) => params.uint("offset")?,
        };
        let start_va = match explicit_offset {
            Some(off) if off >= entry => Some(off),
            Some(off) if off > 0 => Some(entry.saturating_add(off)),
            Some(_) => Some(entry),
            None => req_va.filter(|&va| va > entry),
        };
        let mut text = String::new();
        let next_va = session
            .disassemble_window(id, start_va, max, &mut text)
            .map_err(|e| failed("internal", e))?;
        let effective_start = start_va.unwrap_or(entry);
        j.str_field("address", &func.entry().to_string());
        j.str_field("start_address", &format!("{effective_start:#x}"));
        j.str_field("name", &session.names().function(id).to_string());
        j.str_field("text", &text);
        j.u64_field("text_bytes", text.len() as u64);
        j.u64_field("offset", effective_start.saturating_sub(entry));
        j.bool_field("truncated", next_va.is_some());
        match next_va {
            Some(va) => {
                j.str_field("next_address", &format!("{va:#x}"));
                j.u64_field("next_offset", va.saturating_sub(entry));
            }
            None => {
                j.null_field("next_address");
                j.null_field("next_offset");
            }
        }
        Ok(())
    }

    /// The strings' texts as written and ASCII-lower-cased, built on first use.
    fn strings_text(&self) -> Result<&(Blob, Blob), OpError> {
        if let Some(both) = self.strings_text.get() {
            return Ok(both);
        }
        let index = self.index()?;
        let session = self.session();
        let view = session.view();
        let text = |k: usize, out: &mut String| {
            if let Some(s) = index.strings.get(k) {
                let bytes = view.bytes_from(s.va).get(..s.len as usize).unwrap_or(&[]);
                out.extend(fd_pipeline::fd_data::strings::chars(bytes, s.encoding));
            }
        };
        let texts = Blob::build(index.strings.len(), text);
        let lower =
            Blob::build(index.strings.len(), |k, out| out.push_str(&texts.get(k).to_ascii_lowercase()));
        Ok(self.strings_text.get_or_init(|| (texts, lower)))
    }

    /// The strings containing `text`, ignoring ASCII case (indices into the index's strings).
    fn strings_containing(&self, text: &str) -> Result<Vec<usize>, OpError> {
        Ok(self.strings_text()?.1.containing(&text.to_ascii_lowercase()))
    }

    /// The functions (by index) whose name in any form contains `lower` (lower case): from the
    /// names' text, built again after the project changed.
    fn names_containing(&self, lower: &str) -> Vec<usize> {
        let token = self.token();
        let blob = {
            let cached = self.names_text.borrow();
            cached.as_ref().filter(|(t, _)| *t == token).map(|(_, b)| b.clone())
        };
        let blob = blob.unwrap_or_else(|| {
            let session = self.session();
            let names = session.names();
            let blob = std::rc::Rc::new(Blob::build(session.program().num_functions(), |k, out| {
                let id = FuncId::from_u32(k as u32);
                out.push_str(&names.function(id).to_string().to_lowercase());
                if let Some(n) = names.function_name(id).forms {
                    for form in [n.full, n.short, n.ident] {
                        out.push('\u{1}');
                        out.push_str(&form.to_lowercase());
                    }
                }
            }));
            *self.names_text.borrow_mut() = Some((token, blob.clone()));
            blob
        });
        blob.containing(lower)
    }

    fn index(&self) -> Result<&fd_pipeline::fd_data::DataIndex, OpError> {
        self.session().data_index().map_err(|e| failed("internal", e.to_string()))
    }

    /// The address of a global named `name` as the text prints it (or an address).
    fn global(&self, name: &str) -> Result<u64, OpError> {
        if let Some(va) = crate::parse_number(name).filter(|_| name.starts_with("0x")) {
            return Ok(va);
        }
        let session = self.session();
        let names = session.names();
        let index = self.index()?;
        index
            .globals
            .iter()
            .map(|g| g.va)
            .find(|&va| {
                names.data_ident(Va(va)) == Some(name)
                    || names.symbol_ident(Va(va)) == Some(name)
                    || name.strip_prefix("g_").and_then(|h| u64::from_str_radix(h, 16).ok()) == Some(va)
            })
            .ok_or_else(|| {
                bad("not-found", format!("no global is named `{name}` (globals with `name` searches them)"))
            })
    }

    fn xrefs(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let session = self.session();
        let given = ["address", "function", "string", "class", "global"]
            .iter()
            .filter(|k| params.get(k).is_some())
            .count();
        if given != 1 {
            return Err(bad(
                "bad-param",
                "give exactly one of `address`, `function`, `string`, `class` and `global`",
            ));
        }
        let chosen;
        let query = if let Some(va) = params.address("address")? {
            fd_pipeline::XrefQuery::Address(va)
        } else if params.get("function").is_some() {
            fd_pipeline::XrefQuery::Function(self.select(params)?)
        } else if let Some(text) = params.str("string")? {
            chosen = self.strings_containing(text)?;
            fd_pipeline::XrefQuery::Strings(&chosen)
        } else if let Some(name) = params.str("class")? {
            fd_pipeline::XrefQuery::Class(self.class_id(Some(name), None)?)
        } else {
            let name = params.str("global")?.unwrap_or("");
            fd_pipeline::XrefQuery::Address(self.global(name)?)
        };
        let index = self.index()?;
        let view = session.view();
        let mut buffer = Vec::new();
        fd_pipeline::write_xref_report(&mut buffer, session, &view, index, query)
            .map_err(|e| failed("internal", e.to_string()))?;
        tsv_rows(
            j,
            "xrefs",
            &String::from_utf8_lossy(&buffer),
            &|_, _| true,
            params.cursor()?,
            params.limit()?,
        );
        Ok(())
    }

    fn strings(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let session = self.session();
        let index = self.index()?;
        let view = session.view();
        let re = params.str("regex")?.map(regex).transpose()?;
        let referenced = params.flag("referenced", false)?;
        let (texts, lower) = self.strings_text()?;
        let mut chosen = match params.str("grep")? {
            Some(grep) => lower.containing(&grep.to_ascii_lowercase()),
            None => (0..texts.len()).collect(),
        };
        chosen.retain(|&k| {
            (!referenced || index.strings.get(k).is_some_and(|s| s.referenced))
                && re.as_ref().is_none_or(|re| re.is_match(texts.get(k)))
        });
        let (range, next) = page(chosen.len(), params.cursor()?, params.limit()?);
        let mut buffer = Vec::new();
        fd_pipeline::write_string_rows(&mut buffer, session, &view, index, &chosen[range])
            .map_err(|e| failed("internal", e.to_string()))?;
        let tsv = String::from_utf8_lossy(&buffer);
        let mut lines = tsv.lines();
        let header: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
        let rows: Vec<Vec<&str>> = lines.map(|l| l.split('\t').collect()).collect();
        tsv_array(j, "strings", &header, &rows);
        write_page_end(j, chosen.len(), next);
        Ok(())
    }

    fn globals(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let index = self.index()?;
        let mut buffer = Vec::new();
        fd_pipeline::write_globals_tsv(&mut buffer, self.session(), index)
            .map_err(|e| failed("internal", e.to_string()))?;
        let name = params.str("name")?.map(str::to_lowercase);
        let keep = |header: &[&str], row: &[&str]| {
            name.as_ref().is_none_or(|n| {
                column(header, row, "name").to_lowercase().contains(n)
                    || column(header, row, "demangled").to_lowercase().contains(n)
            })
        };
        tsv_rows(j, "globals", &String::from_utf8_lossy(&buffer), &keep, params.cursor()?, params.limit()?);
        Ok(())
    }

    fn classes(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let session = self.session();
        let ids = fd_pipeline::matching_classes(session, params.str("name")?);
        let mut buffer = Vec::new();
        fd_pipeline::write_class_list(&mut buffer, session, &ids, false)
            .map_err(|e| failed("internal", e.to_string()))?;
        tsv_rows(
            j,
            "classes",
            &String::from_utf8_lossy(&buffer),
            &|_, _| true,
            params.cursor()?,
            params.limit()?,
        );
        Ok(())
    }

    fn class_id(
        &self,
        name: Option<&str>,
        id: Option<u64>,
    ) -> Result<fd_pipeline::fd_classes::ClassId, OpError> {
        crate::select_class(self.session(), name, id).map_err(|f| OpError {
            code: if f.message.contains("classes are named") { "ambiguous" } else { "not-found" },
            message: f.message,
            exit: 2,
            detail: None,
        })
    }

    fn class(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let (name, id) = (params.str("name")?, params.uint("id")?);
        if name.is_none() && id.is_none() {
            return Err(bad("bad-param", "give `name` or `id`"));
        }
        let class = self.class_id(name, id)?;
        let session = self.session();
        let mut buffer = Vec::new();
        fd_pipeline::write_class_page(&mut buffer, session, class)
            .map_err(|e| failed("internal", e.to_string()))?;
        j.u64_field("id", u64::from(class.0));
        j.str_field("name", &session.class_index().class(class).name);
        j.str_field("text", &String::from_utf8_lossy(&buffer));
        Ok(())
    }

    fn vtables(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let session = self.session();
        let index = self.index()?;
        let view = session.view();
        let mut buffer = Vec::new();
        fd_pipeline::write_vtables(&mut buffer, session, &view, index)
            .map_err(|e| failed("internal", e.to_string()))?;
        let class = params.str("class")?.map(str::to_lowercase);
        let keep = |header: &[&str], row: &[&str]| {
            class.as_ref().is_none_or(|c| column(header, row, "class").to_lowercase().contains(c))
        };
        tsv_rows(j, "vtables", &String::from_utf8_lossy(&buffer), &keep, params.cursor()?, params.limit()?);
        Ok(())
    }

    /// Callers (or callees) breadth first to a depth.
    fn graph(&self, j: &mut JsonWriter, params: &Params<'_>, up: bool) -> Result<(), OpError> {
        let root = self.select(params)?;
        let depth = params.uint("depth")?.unwrap_or(1).clamp(1, DEPTH_MAX) as u32;
        let limit = params.limit()?;
        let session = self.session();
        let program = session.program();
        let mut seen = vec![false; program.num_functions()];
        seen[root.index()] = true;
        let mut frontier = vec![root];
        let mut rows: Vec<(FuncId, u32, bool, FuncId)> = Vec::new();
        let mut truncated = false;
        'levels: for level in 1..=depth {
            let mut next = Vec::new();
            for &f in &frontier {
                let edges = if up { program.callers(f) } else { program.callees(f) };
                for e in edges {
                    let g = e.function();
                    if seen[g.index()] {
                        continue;
                    }
                    if rows.len() >= limit {
                        truncated = true;
                        break 'levels;
                    }
                    seen[g.index()] = true;
                    rows.push((g, level, e.is_tail(), f));
                    next.push(g);
                }
            }
            frontier = next;
        }
        let names = session.names();
        j.str_field("root", &program.function(root).entry().to_string());
        j.str_field("root_name", &names.function(root).to_string());
        j.array_field(if up { "callers" } else { "callees" });
        for (g, level, tail, from) in rows {
            j.begin_object();
            j.str_field("address", &program.function(g).entry().to_string());
            j.str_field("name", &names.function(g).to_string());
            j.u64_field("depth", u64::from(level));
            j.str_field("kind", if tail { "tail" } else { "call" });
            j.str_field("from", &program.function(from).entry().to_string());
            j.end_object();
        }
        j.end_array();
        j.bool_field("truncated", truncated);
        Ok(())
    }

    /// The functions referencing one thing of `common_refs`.
    fn referencing(&self, thing: &Json) -> Result<Vec<FuncId>, OpError> {
        let session = self.session();
        let program = session.program();
        let index = self.index()?;
        let Json::Object(members) = thing else {
            return Err(bad(
                "bad-param",
                format!("`refs`: each thing is an object with one key, not {}", thing.describe()),
            ));
        };
        let [(key, value)] = members.as_slice() else {
            return Err(bad(
                "bad-param",
                "`refs`: each thing has exactly one key: function, address, string, global or class",
            ));
        };
        let params = Params(thing);
        let mut out: Vec<FuncId> = Vec::new();
        let users = |va: u64, end: u64, out: &mut Vec<FuncId>| {
            out.extend(index.uses_in(va, end).map(|x| FuncId::from_u32(x.function)));
            if let Some(id) = program.function_at(Va(va)) {
                out.extend(program.callers(id).iter().map(|e| e.function()));
            }
        };
        match key.as_str() {
            "function" => {
                let id = self.select(&params)?;
                let entry = program.function(id).entry().0;
                users(entry, entry + 1, &mut out);
            }
            "address" | "global" => {
                let va = match key.as_str() {
                    "address" => params.address("address")?.unwrap_or(0),
                    _ => self.global(value.as_str().unwrap_or(""))?,
                };
                let end = index.global(va).filter(|g| g.size > 0).map_or(va + 1, |g| va + g.size);
                users(va, end, &mut out);
            }
            "string" => {
                let text = value.as_str().ok_or_else(|| bad("bad-param", "`string`: a string"))?;
                for k in self.strings_containing(text)? {
                    if let Some(s) = index.strings.get(k) {
                        out.extend(index.uses_at(s.va).map(|x| FuncId::from_u32(x.function)));
                    }
                }
            }
            "class" => {
                let class = self.class_id(value.as_str(), None)?;
                let classes = session.class_index();
                for t in classes.tables(class) {
                    out.extend(index.uses_at(t.address).map(|x| FuncId::from_u32(x.function)));
                }
                for s in classes.structors(class) {
                    if let Some(id) = program.function_at(Va(s.function)) {
                        out.extend(program.callers(id).iter().map(|e| e.function()));
                    }
                }
            }
            other => {
                return Err(bad(
                    "bad-param",
                    format!(
                        "`refs`: `{other}` is no kind of thing: function, address, string, global or class"
                    ),
                ));
            }
        }
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    fn common_refs(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let Some(Json::Array(things)) = params.get("refs") else {
            return Err(bad("bad-param", "`refs`: an array"));
        };
        if !(2..=8).contains(&things.len()) {
            return Err(bad("bad-param", "`refs`: 2 to 8 things"));
        }
        let mut common: Option<Vec<FuncId>> = None;
        for thing in things {
            let set = self.referencing(thing)?;
            common = Some(match common {
                None => set,
                Some(prev) => prev.into_iter().filter(|f| set.binary_search(f).is_ok()).collect(),
            });
        }
        let ids = common.unwrap_or_default();
        let (range, next) = page(ids.len(), params.cursor()?, params.limit()?);
        j.array_field("functions");
        for &id in &ids[range] {
            function_row(j, self.session(), id);
        }
        j.end_array();
        write_page_end(j, ids.len(), next);
        Ok(())
    }

    fn search_const(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let value = params.address("value")?;
        let min_p = params.address("min")?;
        let max_p = params.address("max")?;
        let (min, max) = match (value, min_p, max_p) {
            (Some(v), None, None) => (v, v),
            (None, Some(lo), Some(hi)) => {
                if lo > hi {
                    return Err(bad("bad-param", format!("`min` ({lo:#x}) must be <= `max` ({hi:#x})")));
                }
                (lo, hi)
            }
            (Some(_), _, _) => {
                return Err(bad("bad-param", "give either `value` or `min`+`max`, not both"));
            }
            _ => {
                return Err(bad("bad-param", "give `value` or both `min` and `max`"));
            }
        };
        let func = if params.get("function").is_some() { Some(self.select(params)?) } else { None };
        let name_lower = params.str("name")?.map(str::to_lowercase);
        let kind = match params.str("kind")? {
            None => None,
            Some(k) => Some(fd_pipeline::hw::ConstKind::parse(k).ok_or_else(|| {
                bad("bad-param", format!("`kind`: expected imm, disp or mem_disp, not `{k}`"))
            })?),
        };
        let query = fd_pipeline::hw::ConstQuery {
            min,
            max,
            func,
            name_lower: name_lower.as_deref(),
            kind,
            cursor: params.cursor()?,
            limit: params.limit()?,
        };
        let res = fd_pipeline::hw::search_const(self.session(), &query);
        j.array_field("matches");
        for hit in &res.hits {
            j.begin_object();
            j.str_field("function", &hit.func_addr.to_string());
            j.str_field("name", &hit.name);
            j.str_field("insn_addr", &hit.insn_addr.to_string());
            j.str_field("value", &format!("{:#x}", hit.value));
            j.str_field("kind", hit.kind.name());
            j.str_field("disasm", &hit.disasm);
            j.end_object();
        }
        j.end_array();
        write_page_end(j, res.total, res.next);
        Ok(())
    }

    fn search_bytes(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let pat_str =
            params.str("pattern")?.ok_or_else(|| bad("bad-param", "`search_bytes` needs `pattern`"))?;
        let pattern = fd_pipeline::hw::BytePattern::parse(pat_str)
            .map_err(|e| bad("bad-param", format!("`pattern`: {e}")))?;
        let section = params.str("section")?;
        let exec_only = params.flag("exec_only", false)?;
        let res = fd_pipeline::hw::search_bytes(
            self.session(),
            &pattern,
            section,
            exec_only,
            params.cursor()?,
            params.limit()?,
        );
        j.array_field("matches");
        for hit in &res.hits {
            j.begin_object();
            j.str_field("address", &hit.address.to_string());
            match &hit.section {
                Some(s) => j.str_field("section", s),
                None => j.null_field("section"),
            }
            match &hit.function {
                Some((va, name)) => {
                    j.object_field("function");
                    j.str_field("address", &va.to_string());
                    j.str_field("name", name);
                    j.end_object();
                }
                None => j.null_field("function"),
            }
            j.str_field("matched_hex", &hit.matched_hex);
            j.end_object();
        }
        j.end_array();
        j.bool_field("truncated", res.truncated);
        write_page_end(j, res.total, res.next);
        Ok(())
    }

    fn read_mem(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let va = params.address("address")?.ok_or_else(|| bad("bad-param", "`read_mem` needs `address`"))?;
        let length = match params.uint("length")? {
            None => fd_pipeline::hw::READ_MEM_DEFAULT,
            Some(0) => return Err(bad("bad-param", "`length` must be at least 1")),
            Some(n) => (n as usize).min(fd_pipeline::hw::READ_MEM_MAX),
        };
        let format = match params.str("format")? {
            None => fd_pipeline::hw::MemFormat::Hex,
            Some(f) => fd_pipeline::hw::MemFormat::parse(f).ok_or_else(|| {
                bad(
                    "bad-param",
                    format!("`format`: expected hex, u8, u16, u32, u64, ptrs, ascii or utf16, not `{f}`"),
                )
            })?,
        };
        let res =
            fd_pipeline::hw::read_mem(self.session(), va, length, format).map_err(|e| bad("not-found", e))?;
        fd_pipeline::hw::write_read_mem_json(j, &res);
        Ok(())
    }

    fn hw_scan(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let limit = match params.uint("limit")? {
            None => fd_pipeline::hw::HW_SCAN_DEFAULT_LIMIT,
            Some(n) => (n as usize).clamp(1, fd_pipeline::hw::HW_SCAN_MAX_LIMIT),
        };
        let report = fd_pipeline::hw::hw_scan(self.session(), limit);
        fd_pipeline::hw::write_hw_scan_json(j, &report);
        Ok(())
    }

    fn decompile_tree(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let root = self.select(params)?;
        let depth = (params.uint("depth")?.unwrap_or(fd_pipeline::tree::TREE_DEFAULT_DEPTH as u64) as usize)
            .clamp(1, fd_pipeline::tree::TREE_MAX_DEPTH);
        let direction = match params.str("direction")? {
            None => fd_pipeline::tree::TreeDirection::Callees,
            Some(d) => fd_pipeline::tree::TreeDirection::parse(d).ok_or_else(|| {
                bad("bad-param", format!("`direction`: expected callees, callers or both, not `{d}`"))
            })?,
        };
        let max_functions =
            (params.uint("max_functions")?.unwrap_or(fd_pipeline::tree::TREE_DEFAULT_MAX_FUNCS as u64)
                as usize)
                .clamp(1, fd_pipeline::tree::TREE_MAX_FUNCS);
        let max_bytes =
            (params.uint("max_bytes")?.unwrap_or(TEXT_BYTES as u64) as usize).clamp(256, TEXT_BYTES_MAX);
        let skip_library = params.flag("skip_library", true)?;
        let rank_by = match params.str("rank_by")? {
            None => fd_pipeline::tree::RankBy::Activity,
            Some(r) => fd_pipeline::tree::RankBy::parse(r)
                .ok_or_else(|| bad("bad-param", format!("`rank_by`: expected activity or bfs, not `{r}`")))?,
        };
        let opts = fd_pipeline::tree::DecompileTreeOptions {
            root,
            depth,
            direction,
            max_functions,
            max_bytes,
            skip_library,
            rank_by,
        };
        let mut worker = self.resident.worker();
        let res = fd_pipeline::tree::decompile_tree(self.session(), &opts, |fid| {
            self.resident.render(fid, &mut worker, TextOptions::default()).text
        });
        fd_pipeline::tree::write_decompile_tree_json(j, &res);
        Ok(())
    }

    fn hot_trees(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let depth = (params.uint("depth")?.unwrap_or(fd_pipeline::tree::HOT_DEFAULT_DEPTH as u64) as usize)
            .clamp(1, fd_pipeline::tree::TREE_MAX_DEPTH);
        let limit = (params.uint("limit")?.unwrap_or(fd_pipeline::tree::HOT_DEFAULT_LIMIT as u64) as usize)
            .clamp(1, fd_pipeline::tree::HOT_MAX_LIMIT);
        let role = match params.str("role")? {
            None => fd_pipeline::tree::HotRoleFilter::All,
            Some(r) => fd_pipeline::tree::HotRoleFilter::parse(r)
                .ok_or_else(|| bad("bad-param", format!("`role`: expected all, entry or hub, not `{r}`")))?,
        };
        let skip_library = params.flag("skip_library", true)?;
        let res = fd_pipeline::tree::hot_trees(self.session(), depth, limit, role, skip_library);
        fd_pipeline::tree::write_hot_trees_json(j, &res);
        Ok(())
    }

    fn call_path(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let from_str = params.str("from")?.ok_or_else(|| bad("bad-param", "`call_path` needs `from`"))?;
        let to_str = params.str("to")?.ok_or_else(|| bad("bad-param", "`call_path` needs `to`"))?;
        let from = fd_pipeline::tree::resolve_func_target(self.session(), from_str)
            .map_err(|e| bad("not-found", format!("`from`: {e}")))?;
        let max_depth = (params.uint("max_depth")?.unwrap_or(fd_pipeline::tree::PATH_DEFAULT_DEPTH as u64)
            as usize)
            .clamp(1, fd_pipeline::tree::PATH_MAX_DEPTH);
        let max_paths =
            (params.uint("max_paths")?.unwrap_or(fd_pipeline::tree::PATH_DEFAULT_MAX_PATHS as u64) as usize)
                .clamp(1, fd_pipeline::tree::PATH_MAX_PATHS);
        let decompile = params.flag("decompile", false)?;
        let max_bytes =
            (params.uint("max_bytes")?.unwrap_or(TEXT_BYTES as u64) as usize).clamp(256, TEXT_BYTES_MAX);
        let mut worker = self.resident.worker();
        let opts = fd_pipeline::tree::CallPathOptions {
            from,
            to: to_str,
            max_depth,
            max_paths,
            decompile,
            max_bytes,
        };
        let res = fd_pipeline::tree::call_path(self.session(), &opts, |fid| {
            self.resident.render(fid, &mut worker, TextOptions::default()).text
        })
        .map_err(|e| bad("not-found", format!("`to`: {e}")))?;
        fd_pipeline::tree::write_call_path_json(j, &res);
        Ok(())
    }

    fn need_project(&self) -> Result<(), OpError> {
        if self.dir.join(fd_project::META_FILE).exists() {
            return Ok(());
        }
        Err(bad(
            "no-project",
            format!("no project ({} does not exist): `project_init` creates it", self.dir.display()),
        ))
    }

    fn annotate(&mut self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        self.need_project()?;
        let dry = params.flag("dry_run", false)?;
        let given = ["record", "records", "types"].iter().filter(|k| params.get(k).is_some()).count();
        if given != 1 {
            return Err(bad("bad-param", "give exactly one of `record`, `records` and `types`"));
        }
        let session = self.resident.session();
        let (project, unverified) =
            fd_pipeline::read_project(session, &self.dir, self.force).map_err(|e| bad("project", e))?;
        let clock = Instant::now();
        let wrote = if let Some(decl) = params.str("types")? {
            let added = fd_pipeline::annotate_types(session, &self.dir, &project, decl, dry)
                .map_err(|e| OpError { code: "refused", message: e, exit: 1, detail: None })?;
            j.bool_field("dry_run", added.dry_run);
            match added.line {
                Some(line) => j.u64_field("line", u64::from(line)),
                None => j.null_field("line"),
            }
            j.array_field("added");
            for a in &added.added {
                j.str_element(a);
            }
            j.end_array();
            !dry
        } else {
            let records: Vec<&Json> = match (params.get("record"), params.get("records")) {
                (Some(r), None) => vec![r],
                (None, Some(Json::Array(rs))) => rs.iter().collect(),
                _ => return Err(bad("bad-param", "`records`: an array of record objects")),
            };
            let inputs: Vec<fd_pipeline::AnnotateInput> = records
                .iter()
                .enumerate()
                .map(|(k, r)| {
                    let mut line = String::new();
                    pjson::write(&mut line, r);
                    let label = if params.get("record").is_some() {
                        "record".to_string()
                    } else {
                        format!("records[{k}]")
                    };
                    fd_pipeline::input_line(label, &line)
                })
                .collect();
            let result = fd_pipeline::annotate(session, &self.dir, &project, unverified, &inputs, dry)
                .map_err(|e| failed("io", e))?;
            j.raw_field("result", &{
                let mut r = JsonWriter::compact();
                result.write_json(&mut r);
                r.into_line()
            });
            result.written() > 0
        };
        if wrote {
            self.reload()?;
        }
        j.u64_field("token", self.token());
        j.f64_field("ms", clock.elapsed().as_secs_f64() * 1e3, 1);
        Ok(())
    }

    fn import_defs(&mut self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        self.need_project()?;
        let dry = params.flag("dry_run", false)?;
        let include_small = params.flag("include_small", false)?;
        let header_path = params.str("header_path")?;
        let header_text = params.str("header_text")?;
        let dir = params.str("dir")?;
        let given =
            [header_path.is_some(), header_text.is_some(), dir.is_some()].into_iter().filter(|&b| b).count();
        if given != 1 {
            return Err(bad("bad-param", "give exactly one of `header_path`, `header_text` and `dir`"));
        }
        let session = self.resident.session();
        let (project, _) =
            fd_pipeline::read_project(session, &self.dir, self.force).map_err(|e| bad("project", e))?;
        let clock = Instant::now();
        let seed_env: std::collections::HashMap<String, u64> =
            project.defs.entries().map(|e| (e.name.clone(), e.value)).collect();
        let opts = fd_project::ImportOptions {
            prefix: params.str("prefix")?,
            group: params.str("group")?,
            source: header_text.map(|_| "<inline>"),
            include_small,
        };
        let extracted = match (header_path, header_text, dir) {
            (Some(path), None, None) => {
                let p = Path::new(path);
                if p.is_dir() {
                    fd_project::defs::extract_c_dir(p, &opts, Some(&seed_env))
                } else {
                    fd_project::defs::extract_c_file(p, &opts, Some(&seed_env))
                }
                .map_err(|e| bad("io", e))?
            }
            (None, Some(text), None) => fd_project::defs::extract_c_defs(text, &opts, Some(&seed_env)),
            (None, None, Some(d)) => fd_project::defs::extract_c_dir(Path::new(d), &opts, Some(&seed_env))
                .map_err(|e| bad("io", e))?,
            _ => unreachable!(),
        };
        let imported =
            fd_pipeline::annotate_defs(&self.dir, &project, extracted, dry).map_err(|e| failed("io", e))?;
        if imported.written > 0 {
            self.reload()?;
        }
        j.bool_field("dry_run", imported.dry_run);
        j.u64_field("scanned", imported.stats.scanned_defines as u64);
        j.u64_field("imported", imported.stats.imported as u64);
        j.u64_field("written", imported.written as u64);
        j.u64_field("added", imported.added as u64);
        j.u64_field("updated", imported.updated as u64);
        j.u64_field("unchanged", imported.unchanged as u64);
        j.u64_field("skipped_function_like", imported.stats.skipped_function_like as u64);
        j.u64_field("skipped_small", imported.stats.skipped_small as u64);
        j.u64_field("skipped_prefix", imported.stats.skipped_prefix as u64);
        j.u64_field("skipped_unevaluable", imported.stats.skipped_unevaluable as u64);
        j.u64_field("total_defs", imported.total_defs as u64);
        j.array_field("sample");
        for (name, val) in &imported.sample {
            j.begin_object();
            j.str_field("name", name);
            j.str_field("value", &format!("{val:#x}"));
            j.end_object();
        }
        j.end_array();
        j.u64_field("token", self.token());
        j.f64_field("ms", clock.elapsed().as_secs_f64() * 1e3, 1);
        Ok(())
    }

    fn defs(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let name = params.str("name")?;
        let value = params.address("value")?;
        let group = params.str("group")?;
        let empty = fd_project::DefTable::default();
        let table = self.session().project().map_or(&empty, |b| &b.project.defs);
        let rows = table.query(name, value, group);
        let (range, next) = page(rows.len(), params.cursor()?, params.limit()?);
        j.array_field("defs");
        for e in &rows[range] {
            j.begin_object();
            j.str_field("name", &e.name);
            j.str_field("value", &format!("{:#x}", e.value));
            match &e.group {
                Some(g) => j.str_field("group", g),
                None => j.null_field("group"),
            }
            match &e.source {
                Some(s) => j.str_field("source", s),
                None => j.null_field("source"),
            }
            j.end_object();
        }
        j.end_array();
        write_page_end(j, rows.len(), next);
        Ok(())
    }

    fn project_init(&mut self, j: &mut JsonWriter) -> Result<(), OpError> {
        if self.dir.join(fd_project::META_FILE).exists() {
            return Err(bad("project-exists", format!("{} already holds a project", self.dir.display())));
        }
        let data = self.session().image().data();
        let meta = fd_project::Meta {
            format: fd_project::FORMAT,
            binary: Path::new(&self.file)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            size: data.len() as u64,
            sha256: fd_project::sha256::hex(data),
            quick_hash: fd_project::quick_hash(data),
            created_by: format!("fast-decomp {}", env!("CARGO_PKG_VERSION")),
        };
        Project::create(&self.dir, &meta)
            .map_err(|e| failed("io", format!("cannot create {}: {e}", self.dir.display())))?;
        let agents = crate::agents::generate(self.session(), &self.file);
        std::fs::write(self.dir.join(fd_project::AGENTS_FILE), agents)
            .map_err(|e| failed("io", format!("cannot write AGENTS.md: {e}")))?;
        self.reload()?;
        j.str_field("project", &self.dir.display().to_string());
        j.str_field("agents_md", &self.dir.join(fd_project::AGENTS_FILE).display().to_string());
        Ok(())
    }

    fn project_check(&mut self, j: &mut JsonWriter) -> Result<(), OpError> {
        self.need_project()?;
        if self.sha256.is_none() {
            self.sha256 = Some(fd_project::sha256::hex(self.session().image().data()));
        }
        let sha = self.sha256.clone().unwrap_or_default();
        let problems = crate::project::check_problems(self.session(), &sha, self.force);
        j.raw_field("check", &{
            let mut c = JsonWriter::compact();
            crate::project::write_check_json(&mut c, self.session(), &problems, &sha);
            c.into_line()
        });
        Ok(())
    }

    fn project_status(&self, j: &mut JsonWriter) -> Result<(), OpError> {
        self.need_project()?;
        let st = crate::project::status(self.session()).ok_or_else(|| bad("no-project", "no project"))?;
        j.raw_field("status", &{
            let mut c = JsonWriter::compact();
            crate::project::write_status_json(&mut c, self.session(), &st);
            c.into_line()
        });
        Ok(())
    }

    fn changes_since(&self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let token = params.uint("token")?.unwrap_or(0);
        if token > self.token() {
            return Err(bad(
                "bad-param",
                format!("`token`: {token} is later than the session's {}", self.token()),
            ));
        }
        let changed = self.resident.changes_since(token);
        let (range, next) = page(changed.len(), params.cursor()?, params.limit()?);
        let session = self.session();
        j.u64_field("since", token);
        j.array_field("functions");
        for &id in &changed[range] {
            j.begin_object();
            j.str_field("address", &session.program().function(id).entry().to_string());
            j.str_field("name", &session.names().function(id).to_string());
            j.u64_field("changed_in", self.resident.text_state(id).1);
            j.end_object();
        }
        j.end_array();
        write_page_end(j, changed.len(), next);
        Ok(())
    }

    fn batch(&mut self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let Some(Json::Array(requests)) = params.get("requests") else {
            return Err(bad("bad-param", "`requests`: an array"));
        };
        if requests.len() > BATCH_MAX {
            return Err(bad("bad-param", format!("`requests`: at most {BATCH_MAX} requests")));
        }
        j.array_field("responses");
        for request in requests {
            let line = self.respond(request, true);
            j.raw_element(&line);
        }
        j.end_array();
        Ok(())
    }

    fn op_diff(&mut self, j: &mut JsonWriter, params: &Params<'_>) -> Result<(), OpError> {
        let other = params.str("other")?.ok_or_else(|| bad("bad-param", "`diff` needs `other`"))?;
        let only_changed = params.flag("only_changed", false)?;
        let limit = params.limit()?;
        let function = params.str("function")?;

        let mtime = std::fs::metadata(other).and_then(|m| m.modified()).ok();
        let cache_hit = self
            .diff_cache
            .as_ref()
            .is_some_and(|(cached_path, cached_mtime, _, _)| cached_path == other && *cached_mtime == mtime);

        if !cache_hit {
            let mut opts_b = self.resident.session().options().clone();
            opts_b.project = None;
            opts_b.project_dir = None;
            opts_b.keep_names = false;
            let session_b = fd_pipeline::open(other, &opts_b)
                .map_err(|e| bad("bad-input", format!("cannot open `{other}`: {e}")))?;
            let summary = fd_diff::diff_sessions(
                self.resident.session(),
                &session_b,
                &self.file,
                other,
                &fd_diff::DiffOptions::default(),
            );
            self.diff_cache = Some((other.to_string(), mtime, session_b, summary));
        }

        let (_, _, session_b, summary) = self.diff_cache.as_ref().expect("diff cache populated");
        if let Some(query) = function {
            let resident = &self.resident;
            let render_a = |id: FuncId| {
                let mut worker = resident.worker();
                resident.render(id, &mut worker, TextOptions::default()).text
            };
            let Some(fdiff) = fd_diff::diff_function_with_renderer(
                resident.session(),
                session_b,
                summary,
                query,
                3,
                Some(&render_a),
            ) else {
                return Err(bad("not-found", format!("no function `{query}` found in either binary")));
            };
            fdiff.write_json_fields(j);
        } else {
            summary.write_json_fields(j, only_changed, limit);
        }
        Ok(())
    }

    fn op_inspect_container(&self, params: &Params<'_>) -> Result<String, OpError> {
        let target = params.str("path")?.unwrap_or(&self.file);
        let (data, report) = fd_containers::inspect_file(target)
            .map_err(|e| bad("bad-input", format!("cannot read `{target}`: {e}")))?;
        let extracted = if let Some(dir) = params.str("extract_dir")? {
            fd_containers::extract_slices(&data, &report, dir)
                .map_err(|e| failed("extract", format!("cannot extract slices to `{dir}`: {e}")))?
        } else {
            Vec::new()
        };
        Ok(report.to_json(true, &extracted))
    }

    fn compact_report_json(raw: &str) -> Result<String, OpError> {
        let parsed =
            pjson::parse(raw).map_err(|e| failed("internal", format!("invalid report JSON: {e:?}")))?;
        let mut out = String::with_capacity(raw.len());
        pjson::write(&mut out, &parsed);
        Ok(out)
    }

    fn op_deobf(&self, params: &Params<'_>) -> Result<String, OpError> {
        let id = self.select(params)?;
        let opts = fd_deobf::DeobfOptions {
            mba_simplify: params.flag("mba", true)?,
            fold_opaque: params.flag("opaque", true)?,
            detect_cff: params.flag("cff", true)?,
            emu_strings: params.flag("emu_strings", true)?,
            resolve_hashes: params.flag("resolve_hashes", true)?,
            verify_equiv: true,
            max_emu_steps: 4096,
        };
        let mut worker = self.resident.worker();
        let report = fd_deobf::analyze_function(self.session(), id, &mut worker, &opts)
            .map_err(|e| failed("deobf", e))?;
        Self::compact_report_json(&report.to_json())
    }

    fn op_slice(&self, params: &Params<'_>) -> Result<String, OpError> {
        let has_target = params.get("function").is_some() || params.get("address").is_some();
        let direction = match params.str("direction")? {
            Some("backward") => fd_slice::SliceDirection::Backward,
            Some("forward") => fd_slice::SliceDirection::Forward,
            Some("dataflow") => fd_slice::SliceDirection::Dataflow,
            Some(other) => {
                return Err(bad(
                    "bad-param",
                    format!("`direction`: expected backward, forward, or dataflow, got `{other}`"),
                ));
            }
            None => {
                if params.get("profile").is_some()
                    || params.get("source").is_some()
                    || params.get("sink").is_some()
                    || !has_target
                {
                    fd_slice::SliceDirection::Dataflow
                } else {
                    fd_slice::SliceDirection::Backward
                }
            }
        };
        let target_id = if has_target { Some(self.select(params)?) } else { None };
        let split_csv = |key: &str| -> Result<Vec<String>, OpError> {
            Ok(match params.str(key)? {
                None => Vec::new(),
                Some(s) => {
                    s.split(',').map(str::trim).filter(|x| !x.is_empty()).map(str::to_string).collect()
                }
            })
        };
        let opts = fd_slice::SliceOptions {
            direction,
            target_var: params.str("var")?.map(str::to_string),
            target_inst_va: None,
            sources: split_csv("source")?,
            sinks: split_csv("sink")?,
            profile: params.str("profile")?.map(str::to_string),
            max_depth: params.uint("depth")?.unwrap_or(4) as usize,
            max_paths: params.uint("limit")?.unwrap_or(40).clamp(1, 500) as usize,
        };
        let report = match direction {
            fd_slice::SliceDirection::Dataflow => {
                fd_slice::trace_dataflow(self.session(), target_id, &opts).map_err(|e| failed("slice", e))?
            }
            fd_slice::SliceDirection::Backward | fd_slice::SliceDirection::Forward => {
                let id = target_id.ok_or_else(|| {
                    bad("bad-param", "backward/forward slice needs `function` or `address`")
                })?;
                let mut worker = self.resident.worker();
                fd_slice::slice_function(self.session(), id, &mut worker, &opts)
                    .map_err(|e| failed("slice", e))?
            }
        };
        Self::compact_report_json(&report.to_json())
    }

    fn op_trace(&self, params: &Params<'_>) -> Result<String, OpError> {
        let mode = params.str("mode")?.ok_or_else(|| bad("bad-param", "`trace` needs `mode`"))?;
        let session = self.session();
        let image_base = session.image().image_base();
        let mod_hint = Path::new(&self.file).file_name().and_then(|s| s.to_str());
        let project_dir = self.dir.as_path();

        match mode {
            "import" => {
                let path_s = params
                    .str("trace")?
                    .or(params.str("trace_a")?)
                    .ok_or_else(|| bad("bad-param", "trace `import` needs `trace` file path"))?;
                let mut trace = fd_trace::load_trace(Path::new(path_s), image_base, mod_hint)
                    .map_err(|e| bad("bad-input", e))?;
                if let Some(label) = params.str("name")? {
                    trace.name = label.to_string();
                }
                let report = fd_trace::import_trace(session, &mut trace, Some(project_dir))
                    .map_err(|e| failed("trace", e))?;
                Self::compact_report_json(&report.to_json())
            }
            "diff" => {
                let path_a =
                    params.str("trace_a")?.ok_or_else(|| bad("bad-param", "trace `diff` needs `trace_a`"))?;
                let path_b =
                    params.str("trace_b")?.ok_or_else(|| bad("bad-param", "trace `diff` needs `trace_b`"))?;
                let trace_a = fd_trace::load_saved_or_file(path_a, Some(project_dir), image_base, mod_hint)
                    .map_err(|e| bad("bad-input", e))?;
                let trace_b = fd_trace::load_saved_or_file(path_b, Some(project_dir), image_base, mod_hint)
                    .map_err(|e| bad("bad-input", e))?;
                let report = fd_trace::diff_traces(session, &trace_a, &trace_b);
                Self::compact_report_json(&report.to_json())
            }
            "annotate" => {
                let path_a = params
                    .str("trace")?
                    .or(params.str("trace_a")?)
                    .ok_or_else(|| bad("bad-param", "trace `annotate` needs `trace` or `trace_a`"))?;
                let trace_a = fd_trace::load_saved_or_file(path_a, Some(project_dir), image_base, mod_hint)
                    .map_err(|e| bad("bad-input", e))?;
                let trace_b = match params.str("trace_b")? {
                    Some(pb) => Some(
                        fd_trace::load_saved_or_file(pb, Some(project_dir), image_base, mod_hint)
                            .map_err(|e| bad("bad-input", e))?,
                    ),
                    None => None,
                };
                let id = self.select(params)?;
                let func_va = session.program().function(id).entry().0;
                let mut worker = self.resident.worker();
                let rendered = self.resident.render(id, &mut worker, TextOptions { addresses: true });
                let annotated =
                    fd_trace::annotate_c_text(&rendered.text, func_va, &trace_a, trace_b.as_ref());
                let mut j = JsonWriter::compact();
                j.begin_object();
                j.str_field("function", &session.plain_name(id));
                j.str_field("address", &format!("{func_va:#x}"));
                j.str_field("trace_a", &trace_a.name);
                if let Some(tb) = &trace_b {
                    j.str_field("trace_b", &tb.name);
                }
                j.str_field("text", &annotated);
                j.end_object();
                Ok(j.into_line())
            }
            other => {
                Err(bad("bad-param", format!("`mode`: expected import, diff, or annotate, got `{other}`")))
            }
        }
    }

    fn op_extract(&self, params: &Params<'_>) -> Result<String, OpError> {
        let id = self.select(params)?;
        let opts = fd_extract::ExtractOptions {
            max_depth: params.uint("depth")?.unwrap_or(3).clamp(0, 8) as usize,
            max_functions: params.uint("max_functions")?.unwrap_or(16).clamp(1, 64) as usize,
            verify: params.flag("verify", true)?,
            verify_vectors: params.uint("vectors")?.unwrap_or(64).clamp(1, 512) as u32,
            compile_check: params.flag("compile_check", false)?,
        };
        let report =
            fd_extract::extract_function(self.session(), id, &opts).map_err(|e| failed("extract", e))?;
        Self::compact_report_json(&report.to_json())
    }

    fn op_migrate(&mut self, params: &Params<'_>) -> Result<String, OpError> {
        let old_bin =
            params.str("old_binary")?.ok_or_else(|| bad("bad-param", "`migrate` needs `old_binary`"))?;
        let old_path = Path::new(old_bin);
        let new_path = Path::new(&self.file);
        let old_proj = match params.str("old_project")? {
            Some(d) => PathBuf::from(d),
            None => fd_project::default_dir(old_path),
        };
        let new_proj = self.dir.clone();
        let mut opts_old = self.session().options().clone();
        opts_old.project = None;
        opts_old.project_dir = None;
        opts_old.keep_names = false;
        let old_session = fd_pipeline::open(old_path, &opts_old)
            .map_err(|e| bad("bad-input", format!("cannot open `{old_bin}`: {e}")))?;

        let dry_run = params.flag("dry_run", false)?;
        let force_overwrite = params.flag("force", false)?;
        let mopts = fd_migrate::MigrateOptions { dry_run, min_confidence: 0.70, force_overwrite };
        let report = fd_migrate::migrate_project(
            &old_session,
            self.session(),
            old_path,
            new_path,
            &old_proj,
            &new_proj,
            &mopts,
        )
        .map_err(|e| failed("migrate", e))?;
        if !dry_run {
            let _ = self.refresh();
        }
        Self::compact_report_json(&report.to_json())
    }

    fn op_sig_info(&self, params: &Params<'_>) -> Result<String, OpError> {
        let target = params.str("path")?.unwrap_or(&self.file);
        let report = fd_sig::inspect_file(Path::new(target))
            .map_err(|e| bad("bad-input", format!("cannot inspect `{target}`: {e}")))?;
        Self::compact_report_json(&report.to_json())
    }

    /// The response line to one request object.
    pub(crate) fn respond(&mut self, request: &Json, nested: bool) -> String {
        let id = request.get("id");
        let result = match request.get("op").map(|o| o.as_str()) {
            Some(Some("batch")) if nested => Err(bad("bad-request", "a batch cannot hold a batch")),
            Some(Some(op)) => self.call(op, request),
            Some(None) => Err(bad("bad-request", "`op`: a string")),
            None => Err(bad("bad-request", "a request needs `op` (the operation; `help` lists them)")),
        };
        envelope(id, self.token(), result)
    }

    /// The response line to one line of input.
    pub(crate) fn respond_line(&mut self, line: &str) -> String {
        if line.len() > REQUEST_BYTES_MAX {
            return envelope(
                None,
                self.token(),
                Err(bad("bad-request", format!("a request of more than {REQUEST_BYTES_MAX} bytes"))),
            );
        }
        match pjson::parse(line) {
            Ok(request) => self.respond(&request, false),
            Err(e) => envelope(
                None,
                self.token(),
                Err(bad("bad-request", format!("not JSON at byte {}: {}", e.offset, e.message))),
            ),
        }
    }
}

/// `{"id":…,"ok":true,"token":N,"result":{…}}` or `{"id":…,"ok":false,"token":N,"error":{…}}`.
pub(crate) fn envelope(id: Option<&Json>, token: u64, result: Result<String, OpError>) -> String {
    let mut j = JsonWriter::compact();
    j.begin_object();
    match id {
        Some(id) => {
            let mut text = String::new();
            pjson::write(&mut text, id);
            j.raw_field("id", &text);
        }
        None => j.null_field("id"),
    }
    match result {
        Ok(result) => {
            j.bool_field("ok", true);
            j.u64_field("token", token);
            j.raw_field("result", &result);
        }
        Err(e) => {
            j.bool_field("ok", false);
            j.u64_field("token", token);
            j.object_field("error");
            write_error(&mut j, &e);
            j.end_object();
        }
    }
    j.end_object();
    j.into_line()
}

pub(crate) fn write_error(j: &mut JsonWriter, e: &OpError) {
    j.str_field("code", e.code);
    j.str_field("message", &e.message);
    j.u64_field("exit", u64::from(e.exit));
    if let Some(detail) = &e.detail {
        j.raw_field("candidates", detail);
    }
}

fn candidates(session: &Session, ids: &[FuncId]) -> String {
    let mut j = JsonWriter::compact();
    j.begin_array();
    for &id in ids {
        function_row(&mut j, session, id);
    }
    j.end_array();
    j.into_line()
}

/// One function as `functions --json` lists it, with its number of callers.
fn function_row(j: &mut JsonWriter, session: &Session, id: FuncId) {
    let names = session.names();
    let program = session.program();
    let f = program.function(id);
    j.begin_object();
    j.str_field("address", &f.entry().to_string());
    j.u64_field("size", f.code_size());
    j.u64_field("instructions", u64::from(f.num_instructions()));
    j.str_field("name", &names.function(id).to_string());
    let name = names.function_name(id);
    if let Some(forms) = name.forms {
        j.str_field("c_name", forms.ident);
        j.str_field("demangled", forms.full);
        j.str_field("short", forms.short);
    }
    if let Some(source) = name.source {
        j.str_field("source", source.name());
    }
    if let Some(file) = fd_pipeline::source_of(session, id) {
        j.str_field("source_file", &file);
    }
    j.array_field("flags");
    for flag in session.flags(id) {
        j.str_element(flag);
    }
    j.end_array();
    let mut callers: Vec<FuncId> = program.callers(id).iter().map(|e| e.function()).collect();
    callers.dedup();
    j.u64_field("callers", callers.len() as u64);
    j.end_object();
}

fn help(j: &mut JsonWriter) {
    j.str_field(
        "protocol",
        "one JSON request per line on standard input: {\"id\": any, \"op\": \"name\", ...parameters}; one JSON response per line on standard output: {\"id\", \"ok\": true, \"token\", \"result\"} or {\"id\", \"ok\": false, \"token\", \"error\": {\"code\", \"message\", \"exit\"}}",
    );
    j.array_field("ops");
    for op in OPS {
        j.begin_object();
        j.str_field("op", op.name);
        j.str_field("about", op.about);
        j.array_field("params");
        for p in op.params {
            j.begin_object();
            j.str_field("name", p.name);
            j.str_field("kind", kind_name(p.kind));
            j.bool_field("required", p.required);
            j.str_field("about", p.about);
            j.end_object();
        }
        j.end_array();
        j.end_object();
    }
    j.end_array();
}

/// Reads one line (without its line break) into `buf`, at most `max` bytes of it kept:
/// `None` at the end of the input, `Some(false)` for a line longer than `max` (skipped).
pub(crate) fn read_request(
    input: &mut impl BufRead,
    buf: &mut Vec<u8>,
    max: usize,
) -> std::io::Result<Option<bool>> {
    buf.clear();
    let mut fits = true;
    let mut any = false;
    loop {
        let chunk = input.fill_buf()?;
        if chunk.is_empty() {
            return Ok(any.then_some(fits));
        }
        any = true;
        let (used, done) = match chunk.iter().position(|&b| b == b'\n') {
            Some(at) => (at + 1, true),
            None => (chunk.len(), false),
        };
        let take = if done { used - 1 } else { used };
        if fits && buf.len() + take <= max {
            buf.extend_from_slice(&chunk[..take]);
        } else {
            fits = false;
            buf.clear();
        }
        input.consume(used);
        if done {
            return Ok(Some(fits));
        }
    }
}

/// `fast-decomp serve FILE`: the request loop.
pub(crate) fn cmd_serve(args: &Args) -> Result<ExitCode, Failure> {
    let mut server = Server::open(args)?;
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let mut buf = Vec::new();
    let stdout = std::io::stdout();
    loop {
        let reply = match read_request(&mut input, &mut buf, REQUEST_BYTES_MAX) {
            Ok(None) => break,
            Err(e) => {
                eprintln!("fast-decomp: cannot read standard input: {e}");
                break;
            }
            Ok(Some(false)) => envelope(
                None,
                server.token(),
                Err(bad("bad-request", format!("a request of more than {REQUEST_BYTES_MAX} bytes"))),
            ),
            Ok(Some(true)) => match std::str::from_utf8(&buf) {
                Err(e) => envelope(None, server.token(), Err(bad("bad-request", format!("not UTF-8: {e}")))),
                Ok(text) if text.trim().is_empty() => continue,
                Ok(text) => server.respond_line(text.trim()),
            },
        };
        if write_line(&stdout, &reply).is_err() {
            break;
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn write_line(stdout: &std::io::Stdout, reply: &str) -> std::io::Result<()> {
    let mut out = stdout.lock();
    out.write_all(reply.as_bytes())?;
    out.write_all(b"\n")?;
    out.flush()
}
