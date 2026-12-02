//! Project register and constant definitions (`defs.jsonl` inside `<binary>.fdproj/`).
//!
//! Lets reverse engineers and AI agents ingest C preprocessor `#define` headers (GPU register
//! maps, PCI/IOCTL tables, kernel/firmware headers) so that `fd-emit` annotates non-trivial
//! integer constants inline (`0x10200c /* NV_PMC_BOOT_0 */`) without changing C semantics.

use std::collections::{BTreeMap, HashMap};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use crate::ctype::parse::is_c_identifier;
use crate::json::{self, Json};
use crate::{Level, MAX_FILE, MAX_LINE, Problem};

/// The project file storing imported `#define` register/constant definitions.
pub const DEFS_FILE: &str = "defs.jsonl";

/// Values strictly below this threshold (`0..=15`) are skipped by default during header import
/// so common loop counters, booleans, and small offsets do not spam decompiled C.
pub const DEFAULT_MIN_VALUE: u64 = 16;

/// Maximum number of colliding macro names shown in one inline `/* A | B */` comment.
pub const MAX_INLINE_NAMES: usize = 2;

/// One named integer constant in a project's `defs.jsonl`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DefEntry {
    pub name: String,
    pub value: u64,
    pub group: Option<String>,
    pub source: Option<String>,
}

/// All constant definitions loaded for a project, indexed by name and by value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DefTable {
    /// Current definitions by name (last record wins).
    entries: BTreeMap<String, DefEntry>,
    /// Pre-formatted inline comments sorted by `value`: `"NAME"` or `"NAME1 | NAME2"`.
    by_value: Vec<(u64, String)>,
}

/// Options controlling C header `#define` extraction.
#[derive(Clone, Debug, Default)]
pub struct ImportOptions<'a> {
    /// Keep only macro names starting with this prefix (other macros still populate the
    /// constant-folding environment so derived macros resolve).
    pub prefix: Option<&'a str>,
    /// Optional logical group tag stored on imported entries (e.g., `"nv_pmc"`, `"ioctl"`).
    pub group: Option<&'a str>,
    /// Optional source file label stored on imported entries.
    pub source: Option<&'a str>,
    /// Include trivial small constants `0..=15` (skipped by default).
    pub include_small: bool,
}

/// Counters returned by header extraction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExtractStats {
    pub scanned_defines: usize,
    pub imported: usize,
    pub skipped_function_like: usize,
    pub skipped_small: usize,
    pub skipped_prefix: usize,
    pub skipped_unevaluable: usize,
}

/// Result of extracting `#define` constants from one or more C headers.
#[derive(Clone, Debug, Default)]
pub struct ExtractedDefs {
    pub entries: Vec<DefEntry>,
    pub stats: ExtractStats,
}

impl DefTable {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn entries(&self) -> impl Iterator<Item = &DefEntry> {
        self.entries.values()
    }

    pub fn get(&self, name: &str) -> Option<&DefEntry> {
        self.entries.get(name)
    }

    /// Pre-formatted inline comment text for `value` (`"NAME"` or `"NAME1 | NAME2"`), O(log N)
    /// and allocation-free for the emitter hot path.
    pub fn comment_for(&self, value: u64) -> Option<&str> {
        let idx = self.by_value.binary_search_by_key(&value, |e| e.0).ok()?;
        Some(self.by_value[idx].1.as_str())
    }

    /// All entries with exact `value`, sorted by name.
    pub fn by_value(&self, value: u64) -> Vec<&DefEntry> {
        self.entries.values().filter(|e| e.value == value).collect()
    }

    /// Queries entries filtered by optional case-insensitive name substring, exact value, and
    /// optional case-insensitive group substring.
    pub fn query<'a>(
        &'a self,
        name_substr: Option<&str>,
        value: Option<u64>,
        group_substr: Option<&str>,
    ) -> Vec<&'a DefEntry> {
        let name_lower = name_substr.filter(|s| !s.is_empty()).map(str::to_ascii_lowercase);
        let group_lower = group_substr.filter(|s| !s.is_empty()).map(str::to_ascii_lowercase);
        self.entries
            .values()
            .filter(|e| value.is_none_or(|v| e.value == v))
            .filter(|e| name_lower.as_ref().is_none_or(|q| e.name.to_ascii_lowercase().contains(q)))
            .filter(|e| {
                group_lower
                    .as_ref()
                    .is_none_or(|g| e.group.as_deref().is_some_and(|eg| eg.to_ascii_lowercase().contains(g)))
            })
            .collect()
    }

    /// Inserts or replaces entries and rebuilds the sorted value index.
    pub fn extend(&mut self, entries: impl IntoIterator<Item = DefEntry>) {
        for entry in entries {
            if is_c_identifier(&entry.name) {
                self.entries.insert(entry.name.clone(), entry);
            }
        }
        self.rebuild_index();
    }

    fn rebuild_index(&mut self) {
        let mut grouped: BTreeMap<u64, Vec<&str>> = BTreeMap::new();
        for entry in self.entries.values() {
            grouped.entry(entry.value).or_default().push(entry.name.as_str());
        }
        self.by_value.clear();
        self.by_value.reserve(grouped.len());
        for (value, names) in grouped {
            let formatted = match names.as_slice() {
                [] => continue,
                [one] => (*one).to_string(),
                [first, second, ..] => format!("{first} | {second}"),
            };
            self.by_value.push((value, formatted));
        }
    }

    /// Reads `defs.jsonl` text into a [`DefTable`] plus any located problems.
    pub fn parse_jsonl(text: &str) -> (DefTable, Vec<Problem>) {
        let mut table = DefTable::default();
        let mut problems = Vec::new();
        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx as u32 + 1;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with("//") {
                continue;
            }
            if line.len() > MAX_LINE {
                problems.push(Problem {
                    level: Level::Error,
                    file: DEFS_FILE,
                    line: line_no,
                    column: 1,
                    code: "too-long",
                    message: format!("the line is longer than {} KiB: skipped", MAX_LINE >> 10),
                });
                continue;
            }
            match parse_def_line(line) {
                Ok(DefRecord::Set(entry)) => {
                    table.entries.insert(entry.name.clone(), entry);
                }
                Ok(DefRecord::Delete(name)) => {
                    table.entries.remove(&name);
                }
                Err((col, code, msg)) => {
                    problems.push(Problem {
                        level: Level::Error,
                        file: DEFS_FILE,
                        line: line_no,
                        column: col,
                        code,
                        message: msg,
                    });
                }
            }
        }
        table.rebuild_index();
        (table, problems)
    }

    /// Appends `entries` as canonical JSONL lines to `<dir>/defs.jsonl`.
    pub fn append(dir: &Path, entries: &[DefEntry]) -> std::io::Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let path = dir.join(DEFS_FILE);
        let needs_newline = match std::fs::read(&path) {
            Ok(bytes) => !bytes.is_empty() && !bytes.ends_with(b"\n"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(e),
        };
        let mut out = String::new();
        if needs_newline {
            out.push('\n');
        }
        for entry in entries {
            out.push_str(&write_def_line(entry));
            out.push('\n');
        }
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        file.write_all(out.as_bytes())
    }

    /// Compacts `defs.jsonl` to one canonical line per current definition.
    pub fn compacted(&self) -> String {
        let mut out = String::new();
        for entry in self.entries.values() {
            out.push_str(&write_def_line(entry));
            out.push('\n');
        }
        out
    }
}

enum DefRecord {
    Set(DefEntry),
    Delete(String),
}

/// Serializes one [`DefEntry`] as a canonical JSONL line.
pub fn write_def_line(entry: &DefEntry) -> String {
    let mut members: Vec<(String, Json)> = vec![
        ("name".into(), Json::String(entry.name.clone())),
        ("value".into(), Json::String(format!("{:#x}", entry.value))),
    ];
    if let Some(group) = &entry.group
        && !group.is_empty()
    {
        members.push(("group".into(), Json::String(group.clone())));
    }
    if let Some(source) = &entry.source
        && !source.is_empty()
    {
        members.push(("source".into(), Json::String(source.clone())));
    }
    let mut out = String::new();
    json::write(&mut out, &Json::Object(members));
    out
}

fn parse_def_line(line: &str) -> Result<DefRecord, (u32, &'static str, String)> {
    let val = json::parse(line).map_err(|e| {
        let col = line.get(..e.offset.min(line.len())).map_or(1, |s| s.chars().count() as u32 + 1);
        (col, "json", format!("not JSON: {}", e.message))
    })?;
    let Json::Object(members) = &val else {
        return Err((1, "schema", "a def record is a JSON object `{...}`".to_string()));
    };
    for (k, _) in members {
        if !matches!(k.as_str(), "name" | "value" | "group" | "source" | "delete") {
            return Err((1, "unknown-key", format!("unknown key `{k}` in defs.jsonl")));
        }
    }
    let Some(name) = val.get("name").and_then(Json::as_str) else {
        return Err((1, "schema", "a def record needs string `name`".to_string()));
    };
    if !is_c_identifier(name) {
        return Err((1, "name", format!("`{name}` is not a C identifier")));
    }
    if matches!(val.get("delete"), Some(Json::Bool(true))) {
        return Ok(DefRecord::Delete(name.to_string()));
    }
    let Some(raw_val) = val.get("value") else {
        return Err((1, "schema", "a def record needs `value` (hex string or integer)".to_string()));
    };
    let value = match raw_val {
        Json::Number(_) => raw_val
            .as_u64()
            .ok_or_else(|| (1, "schema", "`value` must be a non-negative integer".to_string()))?,
        Json::String(s) => {
            parse_u64_str(s).ok_or_else(|| (1, "schema", format!("`value` `{s}` is not a valid integer")))?
        }
        other => {
            return Err((
                1,
                "schema",
                format!("`value` must be a hex string or integer, not {}", other.describe()),
            ));
        }
    };
    let group = match val.get("group") {
        None | Some(Json::Null) => None,
        Some(Json::String(s)) => Some(s.clone()),
        Some(other) => {
            return Err((1, "schema", format!("`group` must be a string, not {}", other.describe())));
        }
    };
    let source = match val.get("source") {
        None | Some(Json::Null) => None,
        Some(Json::String(s)) => Some(s.clone()),
        Some(other) => {
            return Err((1, "schema", format!("`source` must be a string, not {}", other.describe())));
        }
    };
    Ok(DefRecord::Set(DefEntry { name: name.to_string(), value, group, source }))
}

fn parse_u64_str(s: &str) -> Option<u64> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        u64::from_str_radix(bin, 2).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

/// Extracts `#define` integer constants from C header source text.
///
/// Handles hex/octal/binary/decimal literals with C integer suffixes (`U`, `UL`, `ULL`, `L`, `LL`),
/// parenthesized expressions, C integer casts, `BIT(n)`/`NVBIT(n)`/`GENMASK(h,l)`, char/4CC
/// literals, line continuations, and constant folding of earlier `#define`s (including those in
/// `seed_env`). Function-like macros (`#define FOO(x) ...`) are skipped; values `< 16` are
/// skipped unless `opts.include_small` is true.
pub fn extract_c_defs(
    header_text: &str,
    opts: &ImportOptions<'_>,
    seed_env: Option<&HashMap<String, u64>>,
) -> ExtractedDefs {
    let mut env: HashMap<String, u64> = seed_env.cloned().unwrap_or_default();
    let mut stats = ExtractStats::default();
    let mut ordered: Vec<(String, DefEntry)> = Vec::new();
    let mut positions: HashMap<String, usize> = HashMap::new();

    let cleaned = preprocess_lines(header_text);
    let mut raw_macros: Vec<(String, String)> = Vec::new();
    for line in cleaned.lines() {
        if let Some(parsed) = parse_define_directive(line) {
            stats.scanned_defines += 1;
            match parsed {
                Directive::FunctionLike => {
                    stats.skipped_function_like += 1;
                }
                Directive::Object { name, rhs } => {
                    raw_macros.push((name, rhs));
                }
            }
        }
    }

    extract_from_macros(&raw_macros, &mut env, opts, &mut stats, &mut ordered, &mut positions);

    let entries: Vec<DefEntry> = ordered.into_iter().map(|(_, e)| e).collect();
    stats.imported = entries.len();
    ExtractedDefs { entries, stats }
}

/// Extracts `#define` constants from a single C header file on disk.
pub fn extract_c_file(
    path: &Path,
    opts: &ImportOptions<'_>,
    seed_env: Option<&HashMap<String, u64>>,
) -> Result<ExtractedDefs, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.len() > MAX_FILE {
        return Err(format!("{}: larger than {} MiB", path.display(), MAX_FILE >> 20));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = String::from_utf8_lossy(&bytes);
    let default_source = path.file_name().map(|n| n.to_string_lossy().into_owned());
    let file_opts = ImportOptions { source: opts.source.or(default_source.as_deref()), ..opts.clone() };
    Ok(extract_c_defs(&text, &file_opts, seed_env))
}

/// Recursively extracts `#define` constants from all `.h`/`.hh`/`.hpp`/`.inc` files under `dir`.
/// Runs a two-pass evaluation across files so macros referencing base addresses defined in
/// sibling headers resolve deterministically regardless of filename order.
pub fn extract_c_dir(
    dir: &Path,
    opts: &ImportOptions<'_>,
    seed_env: Option<&HashMap<String, u64>>,
) -> Result<ExtractedDefs, String> {
    let mut files = Vec::new();
    collect_header_files(dir, 0, &mut files)?;
    files.sort();
    if files.is_empty() {
        return Err(format!("{}: no C header files (.h/.hh/.hpp/.inc) found", dir.display()));
    }

    let mut env: HashMap<String, u64> = seed_env.cloned().unwrap_or_default();
    let mut stats = ExtractStats::default();
    let mut all_macros: Vec<(String, String, String)> = Vec::new();

    for path in &files {
        let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if meta.len() > MAX_FILE {
            continue;
        }
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let text = String::from_utf8_lossy(&bytes);
        let rel = path.strip_prefix(dir).unwrap_or(path).to_string_lossy().into_owned();
        let cleaned = preprocess_lines(&text);
        for line in cleaned.lines() {
            if let Some(parsed) = parse_define_directive(line) {
                stats.scanned_defines += 1;
                match parsed {
                    Directive::FunctionLike => stats.skipped_function_like += 1,
                    Directive::Object { name, rhs } => all_macros.push((name, rhs, rel.clone())),
                }
            }
        }
    }

    // Pass 1: seed `env` with everything directly evaluable across all headers.
    let mut resolved: Vec<Option<u64>> = vec![None; all_macros.len()];
    for (i, (name, rhs, _)) in all_macros.iter().enumerate() {
        if let Some(val) = eval_const_expr(rhs, &env) {
            env.insert(name.clone(), val);
            resolved[i] = Some(val);
        }
    }
    // Pass 2: resolve macros that referenced symbols defined in later headers.
    for (i, (name, rhs, _)) in all_macros.iter().enumerate() {
        if resolved[i].is_none()
            && let Some(val) = eval_const_expr(rhs, &env)
        {
            env.insert(name.clone(), val);
            resolved[i] = Some(val);
        }
    }

    let mut ordered: Vec<(String, DefEntry)> = Vec::new();
    let mut positions: HashMap<String, usize> = HashMap::new();
    for ((name, _, rel), val_opt) in all_macros.into_iter().zip(resolved) {
        let Some(value) = val_opt else {
            stats.skipped_unevaluable += 1;
            continue;
        };
        if let Some(prefix) = opts.prefix
            && !name.starts_with(prefix)
        {
            stats.skipped_prefix += 1;
            continue;
        }
        if !opts.include_small && value < DEFAULT_MIN_VALUE {
            stats.skipped_small += 1;
            continue;
        }
        let entry = DefEntry {
            name: name.clone(),
            value,
            group: opts.group.filter(|s| !s.is_empty()).map(str::to_string),
            source: Some(opts.source.map_or(rel, str::to_string)),
        };
        if let Some(&pos) = positions.get(&name) {
            ordered[pos].1 = entry;
        } else {
            positions.insert(name.clone(), ordered.len());
            ordered.push((name, entry));
        }
    }

    let entries: Vec<DefEntry> = ordered.into_iter().map(|(_, e)| e).collect();
    stats.imported = entries.len();
    Ok(ExtractedDefs { entries, stats })
}

fn collect_header_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if depth > 12 {
        return Ok(());
    }
    let read_dir = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in read_dir {
        let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            collect_header_files(&path, depth + 1, out)?;
        } else if path.is_file()
            && let Some(ext) = path.extension().and_then(|e| e.to_str())
            && matches!(ext.to_ascii_lowercase().as_str(), "h" | "hh" | "hpp" | "inc")
        {
            out.push(path);
        }
    }
    Ok(())
}

fn extract_from_macros(
    raw_macros: &[(String, String)],
    env: &mut HashMap<String, u64>,
    opts: &ImportOptions<'_>,
    stats: &mut ExtractStats,
    ordered: &mut Vec<(String, DefEntry)>,
    positions: &mut HashMap<String, usize>,
) {
    for (name, rhs) in raw_macros {
        let Some(value) = eval_const_expr(rhs, env) else {
            stats.skipped_unevaluable += 1;
            continue;
        };
        // Always record in `env` even if filtered out by prefix or min-value, so later macros
        // referencing it (e.g. `#define NV_PMC_REG (BASE + 0x40)`) fold cleanly.
        env.insert(name.clone(), value);
        if let Some(prefix) = opts.prefix
            && !name.starts_with(prefix)
        {
            stats.skipped_prefix += 1;
            continue;
        }
        if !opts.include_small && value < DEFAULT_MIN_VALUE {
            stats.skipped_small += 1;
            continue;
        }
        let entry = DefEntry {
            name: name.clone(),
            value,
            group: opts.group.filter(|s| !s.is_empty()).map(str::to_string),
            source: opts.source.filter(|s| !s.is_empty()).map(str::to_string),
        };
        if let Some(&pos) = positions.get(name) {
            ordered[pos].1 = entry;
        } else {
            positions.insert(name.clone(), ordered.len());
            ordered.push((name.clone(), entry));
        }
    }
}

enum Directive {
    FunctionLike,
    Object { name: String, rhs: String },
}

/// Joins backslash-newline continuations and strips C `/* ... */` and `// ...` comments while
/// keeping line boundaries and string/char literals intact.
fn preprocess_lines(input: &str) -> String {
    // Pass 1: join `\\\n` and `\\\r\n` continuations.
    let bytes = input.as_bytes();
    let mut joined = String::with_capacity(input.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if bytes.get(i + 1) == Some(&b'\n') {
                i += 2;
                continue;
            }
            if bytes.get(i + 1) == Some(&b'\r') && bytes.get(i + 2) == Some(&b'\n') {
                i += 3;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        joined.push(ch);
        i += ch.len_utf8();
    }

    // Pass 2: strip comments, respecting string and character literals.
    let jb = joined.as_bytes();
    let mut out = String::with_capacity(joined.len());
    let mut j = 0;
    while j < jb.len() {
        match jb[j] {
            b'"' | b'\'' => {
                let quote = jb[j];
                out.push(quote as char);
                j += 1;
                while j < jb.len() {
                    let b = jb[j];
                    if b == b'\\' && j + 1 < jb.len() {
                        let ch1 = joined[j..].chars().next().unwrap();
                        out.push(ch1);
                        j += ch1.len_utf8();
                        if j < jb.len() {
                            let ch2 = joined[j..].chars().next().unwrap();
                            out.push(ch2);
                            j += ch2.len_utf8();
                        }
                        continue;
                    }
                    let ch = joined[j..].chars().next().unwrap();
                    out.push(ch);
                    j += ch.len_utf8();
                    if b == quote || b == b'\n' {
                        break;
                    }
                }
            }
            b'/' if jb.get(j + 1) == Some(&b'/') => {
                j += 2;
                while j < jb.len() && jb[j] != b'\n' {
                    j += 1;
                }
            }
            b'/' if jb.get(j + 1) == Some(&b'*') => {
                j += 2;
                out.push(' ');
                while j < jb.len() {
                    if jb[j] == b'*' && jb.get(j + 1) == Some(&b'/') {
                        j += 2;
                        break;
                    }
                    if jb[j] == b'\n' {
                        out.push('\n');
                    }
                    j += 1;
                }
            }
            _ => {
                let ch = joined[j..].chars().next().unwrap();
                out.push(ch);
                j += ch.len_utf8();
            }
        }
    }
    out
}

fn parse_define_directive(line: &str) -> Option<Directive> {
    let rest = line.trim_start_matches([' ', '\t', '\r']);
    let rest = rest.strip_prefix('#')?;
    let rest = rest.trim_start_matches([' ', '\t']);
    let rest = rest.strip_prefix("define")?;
    // `define` must be followed by horizontal whitespace.
    let first = rest.as_bytes().first().copied()?;
    if !matches!(first, b' ' | b'\t') {
        return None;
    }
    let rest = rest.trim_start_matches([' ', '\t']);
    let name_len = rest.bytes().take_while(|&b| b == b'_' || b.is_ascii_alphanumeric()).count();
    if name_len == 0 {
        return None;
    }
    let name = &rest[..name_len];
    if !is_c_identifier(name) {
        return None;
    }
    let after = &rest[name_len..];
    // C preprocessor rule: `(` with NO intervening whitespace is a function-like macro.
    if after.starts_with('(') {
        return Some(Directive::FunctionLike);
    }
    let rhs = after.trim();
    Some(Directive::Object { name: name.to_string(), rhs: rhs.to_string() })
}

// ---- Pure-Rust C integer constant expression evaluator ----

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Num(u64),
    Ident(String),
    LParen,
    RParen,
    Comma,
    Question,
    Colon,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Tilde,
    Bang,
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,
    AndAnd,
    OrOr,
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

fn tokenize_expr(s: &str) -> Option<Vec<Tok>> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < b.len() {
        match b[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            b',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            b'?' => {
                toks.push(Tok::Question);
                i += 1;
            }
            b':' => {
                toks.push(Tok::Colon);
                i += 1;
            }
            b'+' => {
                toks.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                toks.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                toks.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                toks.push(Tok::Slash);
                i += 1;
            }
            b'%' => {
                toks.push(Tok::Percent);
                i += 1;
            }
            b'~' => {
                toks.push(Tok::Tilde);
                i += 1;
            }
            b'^' => {
                toks.push(Tok::Caret);
                i += 1;
            }
            b'&' if b.get(i + 1) == Some(&b'&') => {
                toks.push(Tok::AndAnd);
                i += 2;
            }
            b'&' => {
                toks.push(Tok::Amp);
                i += 1;
            }
            b'|' if b.get(i + 1) == Some(&b'|') => {
                toks.push(Tok::OrOr);
                i += 2;
            }
            b'|' => {
                toks.push(Tok::Pipe);
                i += 1;
            }
            b'!' if b.get(i + 1) == Some(&b'=') => {
                toks.push(Tok::Ne);
                i += 2;
            }
            b'!' => {
                toks.push(Tok::Bang);
                i += 1;
            }
            b'=' if b.get(i + 1) == Some(&b'=') => {
                toks.push(Tok::EqEq);
                i += 2;
            }
            b'<' if b.get(i + 1) == Some(&b'<') => {
                toks.push(Tok::Shl);
                i += 2;
            }
            b'<' if b.get(i + 1) == Some(&b'=') => {
                toks.push(Tok::Le);
                i += 2;
            }
            b'<' => {
                toks.push(Tok::Lt);
                i += 1;
            }
            b'>' if b.get(i + 1) == Some(&b'>') => {
                toks.push(Tok::Shr);
                i += 2;
            }
            b'>' if b.get(i + 1) == Some(&b'=') => {
                toks.push(Tok::Ge);
                i += 2;
            }
            b'>' => {
                toks.push(Tok::Gt);
                i += 1;
            }
            b'\'' => {
                let (v, next) = parse_char_literal(b, i)?;
                toks.push(Tok::Num(v));
                i = next;
            }
            c if c.is_ascii_digit() => {
                let (v, next) = parse_int_literal(s, i)?;
                toks.push(Tok::Num(v));
                i = next;
            }
            c if c == b'_' || c.is_ascii_alphabetic() => {
                let start = i;
                while i < b.len() && (b[i] == b'_' || b[i].is_ascii_alphanumeric()) {
                    i += 1;
                }
                toks.push(Tok::Ident(s[start..i].to_string()));
            }
            _ => return None,
        }
    }
    Some(toks)
}

fn parse_char_literal(b: &[u8], start: usize) -> Option<(u64, usize)> {
    let mut i = start + 1;
    let mut val = 0u64;
    let mut count = 0usize;
    while i < b.len() && b[i] != b'\'' {
        let byte = if b[i] == b'\\' {
            i += 1;
            let esc = *b.get(i)?;
            match esc {
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                b'0' => 0,
                b'\\' => b'\\',
                b'\'' => b'\'',
                b'"' => b'"',
                _ => return None,
            }
        } else {
            b[i]
        };
        if count >= 8 {
            return None;
        }
        val = (val << 8) | u64::from(byte);
        count += 1;
        i += 1;
    }
    if count == 0 || b.get(i) != Some(&b'\'') {
        return None;
    }
    Some((val, i + 1))
}

fn parse_int_literal(s: &str, start: usize) -> Option<(u64, usize)> {
    let b = s.as_bytes();
    let mut i = start;
    // Reject floating-point literals like `1.0` or `1e5`.
    let (radix, digit_start) = if b[i] == b'0' && matches!(b.get(i + 1), Some(b'x' | b'X')) {
        i += 2;
        (16u32, i)
    } else if b[i] == b'0' && matches!(b.get(i + 1), Some(b'b' | b'B')) {
        i += 2;
        (2u32, i)
    } else if b[i] == b'0' && b.get(i + 1).is_some_and(|c| c.is_ascii_digit()) {
        i += 1;
        (8u32, i)
    } else {
        (10u32, i)
    };
    while i < b.len() {
        let ok = match radix {
            16 => b[i].is_ascii_hexdigit(),
            10 => b[i].is_ascii_digit(),
            8 => (b'0'..=b'7').contains(&b[i]),
            2 => matches!(b[i], b'0' | b'1'),
            _ => false,
        };
        if ok {
            i += 1;
        } else {
            break;
        }
    }
    if i == digit_start {
        return None;
    }
    let digits = &s[digit_start..i];
    // Reject floats (`1.5`, `1e3`) or invalid digits (`08`).
    if radix != 16 && matches!(b.get(i), Some(b'.' | b'e' | b'E')) {
        return None;
    }
    if radix == 8 && b.get(i).is_some_and(|c| c.is_ascii_digit()) {
        return None;
    }
    // Optional integer suffix: u/U, l/L, ul/UL, lu/LU, ll/LL, ull/ULL, llu/LLU.
    let suf_start = i;
    while i < b.len() && (b[i] == b'_' || b[i].is_ascii_alphanumeric()) {
        i += 1;
    }
    let suf = &s[suf_start..i];
    if !suf.is_empty() && !valid_int_suffix(suf) {
        return None;
    }
    let value = u64::from_str_radix(digits, radix).ok()?;
    Some((value, i))
}

fn valid_int_suffix(suf: &str) -> bool {
    let lower = suf.to_ascii_lowercase();
    matches!(lower.as_str(), "u" | "l" | "ul" | "lu" | "ll" | "ull" | "llu")
}

/// Evaluates a C integer constant expression with macro lookup in `env`.
pub fn eval_const_expr(rhs: &str, env: &HashMap<String, u64>) -> Option<u64> {
    if rhs.trim().is_empty() {
        return None;
    }
    let toks = tokenize_expr(rhs)?;
    if toks.is_empty() {
        return None;
    }
    let mut p = ExprParser { toks: &toks, pos: 0, env, depth: 0 };
    let val = p.parse_ternary()?;
    if p.pos != p.toks.len() {
        return None;
    }
    Some(val)
}

struct ExprParser<'a> {
    toks: &'a [Tok],
    pos: usize,
    env: &'a HashMap<String, u64>,
    depth: usize,
}

impl<'a> ExprParser<'a> {
    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos)
    }

    fn eat(&mut self, expected: &Tok) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_ternary(&mut self) -> Option<u64> {
        let cond = self.parse_lor()?;
        if self.eat(&Tok::Question) {
            let then_v = self.parse_ternary()?;
            if !self.eat(&Tok::Colon) {
                return None;
            }
            let else_v = self.parse_ternary()?;
            Some(if cond != 0 { then_v } else { else_v })
        } else {
            Some(cond)
        }
    }

    fn parse_lor(&mut self) -> Option<u64> {
        let mut v = self.parse_land()?;
        while self.eat(&Tok::OrOr) {
            let r = self.parse_land()?;
            v = u64::from(v != 0 || r != 0);
        }
        Some(v)
    }

    fn parse_land(&mut self) -> Option<u64> {
        let mut v = self.parse_bor()?;
        while self.eat(&Tok::AndAnd) {
            let r = self.parse_bor()?;
            v = u64::from(v != 0 && r != 0);
        }
        Some(v)
    }

    fn parse_bor(&mut self) -> Option<u64> {
        let mut v = self.parse_bxor()?;
        while self.eat(&Tok::Pipe) {
            let r = self.parse_bxor()?;
            v |= r;
        }
        Some(v)
    }

    fn parse_bxor(&mut self) -> Option<u64> {
        let mut v = self.parse_band()?;
        while self.eat(&Tok::Caret) {
            let r = self.parse_band()?;
            v ^= r;
        }
        Some(v)
    }

    fn parse_band(&mut self) -> Option<u64> {
        let mut v = self.parse_eq()?;
        while self.eat(&Tok::Amp) {
            let r = self.parse_eq()?;
            v &= r;
        }
        Some(v)
    }

    fn parse_eq(&mut self) -> Option<u64> {
        let mut v = self.parse_rel()?;
        loop {
            if self.eat(&Tok::EqEq) {
                let r = self.parse_rel()?;
                v = u64::from(v == r);
            } else if self.eat(&Tok::Ne) {
                let r = self.parse_rel()?;
                v = u64::from(v != r);
            } else {
                break;
            }
        }
        Some(v)
    }

    fn parse_rel(&mut self) -> Option<u64> {
        let mut v = self.parse_shift()?;
        loop {
            if self.eat(&Tok::Lt) {
                let r = self.parse_shift()?;
                v = u64::from(v < r);
            } else if self.eat(&Tok::Le) {
                let r = self.parse_shift()?;
                v = u64::from(v <= r);
            } else if self.eat(&Tok::Gt) {
                let r = self.parse_shift()?;
                v = u64::from(v > r);
            } else if self.eat(&Tok::Ge) {
                let r = self.parse_shift()?;
                v = u64::from(v >= r);
            } else {
                break;
            }
        }
        Some(v)
    }

    fn parse_shift(&mut self) -> Option<u64> {
        let mut v = self.parse_add()?;
        loop {
            if self.eat(&Tok::Shl) {
                let r = self.parse_add()?;
                if r >= 64 {
                    return None;
                }
                v = v.wrapping_shl(r as u32);
            } else if self.eat(&Tok::Shr) {
                let r = self.parse_add()?;
                if r >= 64 {
                    return None;
                }
                v = v.wrapping_shr(r as u32);
            } else {
                break;
            }
        }
        Some(v)
    }

    fn parse_add(&mut self) -> Option<u64> {
        let mut v = self.parse_mul()?;
        loop {
            if self.eat(&Tok::Plus) {
                let r = self.parse_mul()?;
                v = v.wrapping_add(r);
            } else if self.eat(&Tok::Minus) {
                let r = self.parse_mul()?;
                v = v.wrapping_sub(r);
            } else {
                break;
            }
        }
        Some(v)
    }

    fn parse_mul(&mut self) -> Option<u64> {
        let mut v = self.parse_unary()?;
        loop {
            if self.eat(&Tok::Star) {
                let r = self.parse_unary()?;
                v = v.wrapping_mul(r);
            } else if self.eat(&Tok::Slash) {
                let r = self.parse_unary()?;
                if r == 0 {
                    return None;
                }
                v /= r;
            } else if self.eat(&Tok::Percent) {
                let r = self.parse_unary()?;
                if r == 0 {
                    return None;
                }
                v %= r;
            } else {
                break;
            }
        }
        Some(v)
    }

    fn parse_unary(&mut self) -> Option<u64> {
        if self.depth > 64 {
            return None;
        }
        self.depth += 1;
        let res = match self.peek() {
            Some(Tok::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(Tok::Minus) => {
                self.pos += 1;
                self.parse_unary().map(u64::wrapping_neg)
            }
            Some(Tok::Tilde) => {
                self.pos += 1;
                self.parse_unary().map(|v| !v)
            }
            Some(Tok::Bang) => {
                self.pos += 1;
                self.parse_unary().map(|v| u64::from(v == 0))
            }
            Some(Tok::LParen) => {
                if let Some((mask, after_cast)) = self.try_c_int_cast() {
                    let saved = self.pos;
                    self.pos = after_cast;
                    if let Some(v) = self.parse_unary() {
                        Some(v & mask)
                    } else {
                        self.pos = saved;
                        self.parse_primary()
                    }
                } else {
                    self.parse_primary()
                }
            }
            _ => self.parse_primary(),
        };
        self.depth -= 1;
        res
    }

    /// Recognizes a C integer cast `(uint32_t)`, `(unsigned long)`, `(u32)`, etc.
    fn try_c_int_cast(&self) -> Option<(u64, usize)> {
        if self.toks.get(self.pos) != Some(&Tok::LParen) {
            return None;
        }
        let mut i = self.pos + 1;
        let mut saw_type = false;
        let mut bits = 64u32;
        while let Some(Tok::Ident(word)) = self.toks.get(i) {
            match word.as_str() {
                "const" | "volatile" | "unsigned" | "signed" => {
                    saw_type = true;
                }
                "uint8_t" | "int8_t" | "u8" | "s8" | "char" | "NvU8" | "NvS8" | "BYTE" | "UCHAR" => {
                    saw_type = true;
                    bits = 8;
                }
                "uint16_t" | "int16_t" | "u16" | "s16" | "short" | "NvU16" | "NvS16" | "WORD" | "USHORT" => {
                    saw_type = true;
                    bits = 16;
                }
                "uint32_t" | "int32_t" | "u32" | "s32" | "int" | "NvU32" | "NvS32" | "DWORD" | "ULONG" => {
                    saw_type = true;
                    bits = 32;
                }
                "uint64_t" | "int64_t" | "u64" | "s64" | "long" | "size_t" | "uintptr_t" | "intptr_t"
                | "NvU64" | "NvS64" | "QWORD" | "ULONGLONG" => {
                    saw_type = true;
                    bits = 64;
                }
                _ => return None,
            }
            i += 1;
        }
        if saw_type && self.toks.get(i) == Some(&Tok::RParen) {
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            Some((mask, i + 1))
        } else {
            None
        }
    }

    fn parse_primary(&mut self) -> Option<u64> {
        match self.peek()? {
            Tok::Num(n) => {
                let v = *n;
                self.pos += 1;
                Some(v)
            }
            Tok::LParen => {
                self.pos += 1;
                let v = self.parse_ternary()?;
                if !self.eat(&Tok::RParen) {
                    return None;
                }
                Some(v)
            }
            Tok::Ident(name) => {
                let ident = name.as_str();
                self.pos += 1;
                if self.peek() == Some(&Tok::LParen) {
                    return self.parse_builtin_call(ident);
                }
                self.env.get(ident).copied()
            }
            _ => None,
        }
    }

    /// Supports common Linux/NVIDIA bit-mask helper macros inside `#define` bodies.
    fn parse_builtin_call(&mut self, name: &str) -> Option<u64> {
        self.pos += 1; // consume '('
        match name {
            "BIT" | "BIT_ULL" | "_BIT" | "NVBIT" | "NVBIT32" | "NVBIT64" => {
                let bit = self.parse_ternary()?;
                if !self.eat(&Tok::RParen) || bit >= 64 {
                    return None;
                }
                Some(1u64 << bit)
            }
            "GENMASK" | "GENMASK_ULL" => {
                let hi = self.parse_ternary()?;
                if !self.eat(&Tok::Comma) {
                    return None;
                }
                let lo = self.parse_ternary()?;
                if !self.eat(&Tok::RParen) || hi >= 64 || lo > hi {
                    return None;
                }
                let width = hi - lo + 1;
                let mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
                Some(mask << lo)
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NVIDIA_HEADER: &str = r#"
/* NVIDIA-style register map header */
#ifndef _DEV_PMC_H_
#define _DEV_PMC_H_

#define NV_ZERO                  0
#define NV_SMALL_FLAG            7
#define NV_PMC_BASE              0x00000000
#define NV_PMC_BOOT_0            0x0010200c /* R--4R */
#define NV_PMC_BOOT_1            (0x0010200cU + 0x4U)
#define NV_PMC_ENABLE            (0x00000200UL)
#define NV_PBUS_BASE             0x00088000U
#define NV_PBUS_PCI_NV_0         (NV_PBUS_BASE + 0x40)
#define NV_PBUS_PCI_NV_1         (NV_PBUS_BASE + \
                                  0x44)
#define NV_IRQ_MASK              (NVBIT(12) | NVBIT(16))
#define NV_GENMASK_TEST          GENMASK(15, 8)
#define NV_CAST_REG              ((uint32_t)0xdeadbeefULL)
#define NV_FOURCC                'NVRM'
#define NV_COLLISION_A           0x0010200c
#define NV_COLLISION_B           0x0010200c
#define NV_COLLISION_C           0x0010200c
#define NV_FUNC_MACRO(x)         ((x) + 0x10200c)
#define NV_STRING_MACRO          "nvidia"
#define NV_FLOAT_MACRO           3.14159
#define NV_UNDEF_REF             (UNKNOWN_BASE + 0x10)
#define NV_DERIVED_FROM_SMALL    (NV_SMALL_FLAG << 8)
#endif
"#;

    #[test]
    fn extracts_nvidia_style_header_and_folds_constants() {
        let opts = ImportOptions { group: Some("nv_pmc"), source: Some("dev_pmc.h"), ..Default::default() };
        let res = extract_c_defs(NVIDIA_HEADER, &opts, None);
        assert_eq!(res.stats.skipped_function_like, 1);
        assert!(res.stats.skipped_small >= 3); // 0, 7, 0x0
        assert!(res.stats.skipped_unevaluable >= 3); // guard, string, float, undef

        let mut table = DefTable::default();
        table.extend(res.entries);

        // Trivial small constants skipped by default.
        assert!(table.get("NV_ZERO").is_none());
        assert!(table.get("NV_SMALL_FLAG").is_none());
        assert!(table.get("NV_PMC_BASE").is_none());
        assert!(table.get("NV_FUNC_MACRO").is_none());

        // Hex, suffixes, expressions, line continuations, bit macros, casts, 4CC, derived-from-small.
        assert_eq!(table.get("NV_PMC_BOOT_0").map(|e| e.value), Some(0x10200c));
        assert_eq!(table.get("NV_PMC_BOOT_1").map(|e| e.value), Some(0x102010));
        assert_eq!(table.get("NV_PMC_ENABLE").map(|e| e.value), Some(0x200));
        assert_eq!(table.get("NV_PBUS_PCI_NV_0").map(|e| e.value), Some(0x88040));
        assert_eq!(table.get("NV_PBUS_PCI_NV_1").map(|e| e.value), Some(0x88044));
        assert_eq!(table.get("NV_IRQ_MASK").map(|e| e.value), Some((1 << 12) | (1 << 16)));
        assert_eq!(table.get("NV_GENMASK_TEST").map(|e| e.value), Some(0xff00));
        assert_eq!(table.get("NV_CAST_REG").map(|e| e.value), Some(0xdead_beef));
        assert_eq!(table.get("NV_FOURCC").map(|e| e.value), Some(0x4e56_524d));
        assert_eq!(table.get("NV_DERIVED_FROM_SMALL").map(|e| e.value), Some(0x700));

        // Collision capped cleanly at 2 names (sorted deterministically).
        assert_eq!(table.comment_for(0x10200c), Some("NV_COLLISION_A | NV_COLLISION_B"));
        assert_eq!(table.comment_for(0x88040), Some("NV_PBUS_PCI_NV_0"));
        assert_eq!(table.comment_for(0), None);
    }

    #[test]
    fn prefix_filter_still_folds_unprefixed_bases() {
        let opts = ImportOptions { prefix: Some("NV_PBUS_"), ..Default::default() };
        let res = extract_c_defs(NVIDIA_HEADER, &opts, None);
        let mut table = DefTable::default();
        table.extend(res.entries);
        assert!(table.get("NV_PMC_BOOT_0").is_none());
        assert_eq!(table.get("NV_PBUS_PCI_NV_0").map(|e| e.value), Some(0x88040));
        assert_eq!(table.get("NV_PBUS_PCI_NV_1").map(|e| e.value), Some(0x88044));
    }

    #[test]
    fn include_small_flag_keeps_small_constants() {
        let opts = ImportOptions { include_small: true, ..Default::default() };
        let res = extract_c_defs("#define ZERO 0\n#define SEVEN 7\n", &opts, None);
        let mut table = DefTable::default();
        table.extend(res.entries);
        assert_eq!(table.get("ZERO").map(|e| e.value), Some(0));
        assert_eq!(table.get("SEVEN").map(|e| e.value), Some(7));
    }

    #[test]
    fn jsonl_round_trip_and_query() {
        let entries = vec![
            DefEntry {
                name: "NV_PMC_BOOT_0".into(),
                value: 0x10200c,
                group: Some("pmc".into()),
                source: Some("dev_pmc.h".into()),
            },
            DefEntry {
                name: "NV_PBUS_BAR0".into(),
                value: 0x88040,
                group: Some("pbus".into()),
                source: None,
            },
        ];
        let mut t = DefTable::default();
        t.extend(entries);
        let text = t.compacted();
        let (parsed, problems) = DefTable::parse_jsonl(&text);
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!(parsed, t);
        assert_eq!(parsed.query(Some("boot"), None, None).len(), 1);
        assert_eq!(parsed.query(None, Some(0x88040), None).len(), 1);
        assert_eq!(parsed.query(None, None, Some("pmc")).len(), 1);
    }
}
