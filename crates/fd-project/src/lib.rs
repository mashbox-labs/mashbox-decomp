//! The project of a binary: what a reverse engineer (most often an AI agent) has learned about
//! it — names, signatures, types, comments — kept in a directory of plain text next to the
//! binary so that it survives re-runs and shows in every output (`docs/reference/PROJECT.md`).
//!
//! ```text
//! game.exe.fdproj/
//!   project.toml        the binary's file name, size and SHA-256; the format; the ABI
//!   annotations.jsonl   one record per line, append-only by convention, last record wins
//!   types.h             the user's C declarations (with `@ offset` and `@size(N)`)
//!   AGENTS.md           how to work with it, with examples from this binary
//! ```
//!
//! This crate reads and validates the directory without the binary ([`Project::load`]): JSON
//! records, the C dialect, layouts, merging field records into `types.h`'s structures. What needs
//! the binary (addresses, identifiers, anchors) is `fd-pipeline`'s.

pub mod ctype;
pub mod defs;
pub mod json;
pub mod record;
pub mod sha256;

use std::collections::BTreeMap;
use std::fmt;
use std::io::Write as _;
use std::path::{Path, PathBuf};

pub use defs::{DEFS_FILE, DefEntry, DefTable, ExtractStats, ExtractedDefs, ImportOptions};
pub use record::{Prop, Record, Subject};

use ctype::{Abi, Signature, TypeId, TypeStore};

/// The directory suffix: `game.exe` → `game.exe.fdproj`.
pub const DIR_SUFFIX: &str = ".fdproj";
pub const META_FILE: &str = "project.toml";
pub const ANNOTATIONS_FILE: &str = "annotations.jsonl";
pub const TYPES_FILE: &str = "types.h";
pub const AGENTS_FILE: &str = "AGENTS.md";
/// The format of the directory this version writes and reads.
pub const FORMAT: u32 = 1;
/// Longest line of `annotations.jsonl` read (longer ones are reported and skipped).
pub const MAX_LINE: usize = 1 << 20;
/// Largest `annotations.jsonl` or `types.h` read.
pub const MAX_FILE: u64 = 256 << 20;

/// How sure a finding is that something is wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    /// The record or declaration does not apply.
    Error,
    /// It applies, but probably not as meant (a shadowed record, a mismatching fingerprint).
    Warning,
    /// For information (what was ignored, what a later record replaced).
    Note,
}

impl Level {
    pub fn name(self) -> &'static str {
        match self {
            Level::Error => "error",
            Level::Warning => "warning",
            Level::Note => "note",
        }
    }
}

/// One finding about the project's files, located.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Problem {
    pub level: Level,
    /// `annotations.jsonl`, `types.h`, `project.toml`.
    pub file: &'static str,
    /// 1-based; 0 when the finding is about the whole file.
    pub line: u32,
    /// 1-based, in characters; 0 when not known.
    pub column: u32,
    /// A stable identifier of the kind of finding (`json`, `unknown-key`, `name-taken`...).
    pub code: &'static str,
    pub message: String,
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.file)?;
        if self.line > 0 {
            write!(f, ":{}", self.line)?;
            if self.column > 0 {
                write!(f, ":{}", self.column)?;
            }
        }
        write!(f, ": {} [{}]: {}", self.level.name(), self.code, self.message)
    }
}

/// `project.toml`: which binary the project describes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Meta {
    pub format: u32,
    /// The binary's file name (no directory).
    pub binary: String,
    pub size: u64,
    pub sha256: String,
    /// [`quick_hash`] of the binary: what every command checks (SHA-256 takes 0.7 s on a
    /// 133 MB game; `init` and `project check` verify it).
    pub quick_hash: String,
    /// The tool version that created the project.
    pub created_by: String,
}

impl Meta {
    pub fn to_toml(&self) -> String {
        format!(
            "# A fast-decomp project: what is known about one binary. See AGENTS.md.\n\
             format = {}\nbinary = {}\nsize = {}\nsha256 = \"{}\"\nquick_hash = \"{}\"\ncreated_by = {}\n",
            self.format,
            toml_string(&self.binary),
            self.size,
            self.sha256,
            self.quick_hash,
            toml_string(&self.created_by)
        )
    }

    pub fn parse(text: &str) -> Result<Meta, (u32, String)> {
        let mut values: BTreeMap<&str, (u32, String)> = BTreeMap::new();
        for (i, line) in text.lines().enumerate() {
            let n = i as u32 + 1;
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                return Err((n, format!("expected `key = value`, found `{line}`")));
            };
            let value = value.trim();
            let value = if let Some(inner) = value.strip_prefix('"') {
                let inner = inner.strip_suffix('"').ok_or((n, "the string is not closed".to_string()))?;
                unescape_toml(inner).ok_or((n, "unsupported escape in the string".to_string()))?
            } else {
                value.to_string()
            };
            values.insert(key.trim(), (n, value));
        }
        let get = |k: &str| values.get(k).ok_or((0, format!("`{k}` is missing")));
        let number = |k: &str| -> Result<u64, (u32, String)> {
            let (n, v) = get(k)?;
            v.parse().map_err(|_| (*n, format!("`{k}` is a number, not `{v}`")))
        };
        let format = number("format")?;
        if format != u64::from(FORMAT) {
            return Err((get("format")?.0, format!("format {format}: this version reads format {FORMAT}")));
        }
        let (n, quick) = get("quick_hash")?;
        if quick.len() != 16 || !quick.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err((*n, "`quick_hash` is 16 hexadecimal digits".to_string()));
        }
        let (n, sha) = get("sha256")?;
        if sha.len() != 64 || !sha.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err((*n, "`sha256` is 64 hexadecimal digits".to_string()));
        }
        Ok(Meta {
            format: FORMAT,
            binary: get("binary")?.1.clone(),
            size: number("size")?,
            sha256: sha.to_ascii_lowercase(),
            quick_hash: quick.to_ascii_lowercase(),
            created_by: values.get("created_by").map(|v| v.1.clone()).unwrap_or_default(),
        })
    }
}

/// A fast 64-bit hash of a binary's bytes (four multiply-rotate lanes over 64-bit words, about
/// 20 ms for 133 MB): what every command compares against `project.toml` to know the project
/// is this binary's. Not cryptographic; SHA-256 is the identity `init` and `check` verify.
pub fn quick_hash(data: &[u8]) -> String {
    const K: [u64; 4] =
        [0x9e37_79b9_7f4a_7c15, 0xc2b2_ae3d_27d4_eb4f, 0x1656_67b1_9e37_79f9, 0x27d4_eb2f_1656_67c5];
    let mut h = [K[0] ^ data.len() as u64, K[1], K[2], K[3]];
    let mix = |h: &mut [u64; 4], chunk: &[u8; 32]| {
        for (i, (lane, word)) in h.iter_mut().zip(chunk.as_chunks::<8>().0).enumerate() {
            *lane = (*lane ^ u64::from_le_bytes(*word)).wrapping_mul(K[i]).rotate_left(29);
        }
    };
    let (chunks, rest) = data.as_chunks::<32>();
    for chunk in chunks {
        mix(&mut h, chunk);
    }
    let mut tail = [0u8; 32];
    tail[..rest.len()].copy_from_slice(rest);
    mix(&mut h, &tail);
    let mut x = h[0] ^ h[1].rotate_left(17) ^ h[2].rotate_left(31) ^ h[3].rotate_left(47);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    format!("{x:016x}")
}

fn toml_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn unescape_toml(s: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next()? {
            '"' => out.push('"'),
            '\\' => out.push('\\'),
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'u' => {
                let hex: String = chars.by_ref().take(4).collect();
                out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
            }
            _ => return None,
        }
    }
    Some(out)
}

/// The value of one (subject, property), with where it was set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assertion {
    pub value: String,
    /// The line of `annotations.jsonl` that set it.
    pub line: u32,
    pub by: Option<String>,
    pub note: Option<String>,
    pub fp: Option<String>,
    pub size: Option<u64>,
}

/// A parsed `sig`, `type` of a global or parameter, bound to the project's types.
#[derive(Clone, Debug)]
pub enum Typed {
    Sig(Signature),
    Type(TypeId),
}

/// A project directory, read and validated (everything that needs no binary).
#[derive(Debug)]
pub struct Project {
    pub dir: PathBuf,
    pub meta: Meta,
    /// What the records assert now: every (subject, property) the last record for it set.
    pub state: BTreeMap<(Subject, Prop), Assertion>,
    /// Lines that were read as records (`annotations.jsonl` lines), and how many set a value a
    /// later record replaced (shadowed) or retracted.
    pub records: u32,
    pub shadowed: u32,
    pub retracted: u32,
    /// `types.h` and the field records, laid out.
    pub types: TypeStore,
    /// The C of each `sig` and `type` record, read against `types` (only those that read).
    pub typed: BTreeMap<(Subject, Prop), Typed>,
    /// Imported C register/constant `#define` map (`defs.jsonl`), for inline emitter comments.
    pub defs: DefTable,
    /// Every finding, sorted by file and line.
    pub problems: Vec<Problem>,
}

/// Why a project cannot be opened at all.
#[derive(Debug)]
pub enum OpenError {
    /// No project directory there.
    Missing(PathBuf),
    Io(PathBuf, std::io::Error),
    /// `project.toml` does not read.
    Meta(PathBuf, u32, String),
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpenError::Missing(p) => write!(f, "{}: no project here ({} is missing)", p.display(), META_FILE),
            OpenError::Io(p, e) => write!(f, "{}: {e}", p.display()),
            OpenError::Meta(p, 0, m) => write!(f, "{}: {m}", p.display()),
            OpenError::Meta(p, line, m) => write!(f, "{}:{line}: {m}", p.display()),
        }
    }
}

impl std::error::Error for OpenError {}

/// The project directory of `binary` by default: `<binary>.fdproj` next to it.
pub fn default_dir(binary: &Path) -> PathBuf {
    let mut name = binary.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(DIR_SUFFIX);
    binary.with_file_name(name)
}

fn read_bounded(path: &Path) -> Result<Option<String>, OpenError> {
    match std::fs::metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(OpenError::Io(path.to_path_buf(), e)),
        Ok(m) if m.len() > MAX_FILE => {
            return Err(OpenError::Io(
                path.to_path_buf(),
                std::io::Error::other(format!("larger than {} MiB", MAX_FILE >> 20)),
            ));
        }
        Ok(_) => {}
    }
    let bytes = std::fs::read(path).map_err(|e| OpenError::Io(path.to_path_buf(), e))?;
    Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
}

impl Project {
    /// Reads the project in `dir`; `abi` is its binary's (it fixes the sizes of `long`,
    /// `wchar_t`, `long double`).
    pub fn load(dir: &Path, abi: Abi) -> Result<Project, OpenError> {
        let meta_path = dir.join(META_FILE);
        let Some(meta_text) = read_bounded(&meta_path)? else {
            return Err(OpenError::Missing(dir.to_path_buf()));
        };
        let meta = Meta::parse(&meta_text).map_err(|(l, m)| OpenError::Meta(meta_path.clone(), l, m))?;
        let types = read_bounded(&dir.join(TYPES_FILE))?.unwrap_or_default();
        let annotations = read_bounded(&dir.join(ANNOTATIONS_FILE))?.unwrap_or_default();
        let defs = read_bounded(&dir.join(DEFS_FILE))?.unwrap_or_default();
        Ok(Project::from_texts_with_defs(dir.to_path_buf(), meta, abi, &types, &annotations, &defs))
    }

    /// A project from the texts of its files (`load` reads them; tests and `annotate` build
    /// one in memory).
    pub fn from_texts(dir: PathBuf, meta: Meta, abi: Abi, types_h: &str, annotations: &str) -> Project {
        Project::from_texts_with_defs(dir, meta, abi, types_h, annotations, "")
    }

    /// Like [`from_texts`](Self::from_texts), also reading `defs.jsonl` text.
    pub fn from_texts_with_defs(
        dir: PathBuf,
        meta: Meta,
        abi: Abi,
        types_h: &str,
        annotations: &str,
        defs_jsonl: &str,
    ) -> Project {
        let (defs, def_problems) = DefTable::parse_jsonl(defs_jsonl);
        let mut project = Project {
            dir,
            types: TypeStore::new(abi),
            meta,
            state: BTreeMap::new(),
            records: 0,
            shadowed: 0,
            retracted: 0,
            typed: BTreeMap::new(),
            defs,
            problems: def_problems,
        };
        let lines: Vec<(u32, &str)> = annotations
            .lines()
            .enumerate()
            .map(|(i, line)| (i as u32 + 1, line.trim()))
            .filter(|(_, text)| !text.is_empty() && !text.starts_with("//"))
            .collect();
        // `types.h` and the records are read side by side (they meet when the records' C is
        // read against the types).
        let ((header, layout), parsed) = std::thread::scope(|scope| {
            let types = &mut project.types;
            let reader = scope.spawn(move || {
                let header = ctype::parse::parse_header(types_h, types);
                let layout = ctype::layout::finish(types);
                (header, layout)
            });
            let parsed = parse_lines(&lines);
            let types = match reader.join() {
                Ok(done) => done,
                Err(payload) => std::panic::resume_unwind(payload),
            };
            (types, parsed)
        });
        for p in header.into_iter().chain(layout) {
            project.problems.push(Problem {
                level: match p.level {
                    ctype::parse::Level::Error => Level::Error,
                    ctype::parse::Level::Warning => Level::Warning,
                    ctype::parse::Level::Note => Level::Note,
                },
                file: TYPES_FILE,
                line: p.loc.line,
                column: p.loc.column,
                code: "types",
                message: p.message,
            });
        }
        let mut records = Vec::with_capacity(lines.len());
        for ((number, text), parsed) in lines.iter().zip(parsed) {
            if text.len() > MAX_LINE {
                project.problem(
                    Level::Error,
                    ANNOTATIONS_FILE,
                    *number,
                    1,
                    "too-long",
                    format!("the line is longer than {} KiB: skipped", MAX_LINE >> 10),
                );
                continue;
            }
            match parsed {
                Ok(r) => records.push((*number, r)),
                Err(e) => {
                    project.problem(Level::Error, ANNOTATIONS_FILE, *number, e.column, e.code, e.message)
                }
            }
        }
        project.apply_all(records);
        project.bind_types();
        project.problems.sort_by(|a, b| {
            (a.file, a.line, a.column, a.level, &a.message)
                .cmp(&(b.file, b.line, b.column, b.level, &b.message))
        });
        project
    }

    fn problem(
        &mut self,
        level: Level,
        file: &'static str,
        line: u32,
        column: u32,
        code: &'static str,
        message: String,
    ) {
        self.problems.push(Problem { level, file, line, column, code, message });
    }

    /// Applies records in file order (as [`apply`](Self::apply) one after the other).
    pub fn apply_all(&mut self, records: Vec<(u32, Record)>) {
        for (line, r) in records {
            self.apply(r, line);
        }
    }

    /// Applies one record (in file order): sets its properties, or retracts them.
    pub fn apply(&mut self, r: Record, line: u32) {
        self.records += 1;
        if r.delete {
            let props: Vec<Prop> = if r.props.is_empty() {
                r.subject.props().to_vec()
            } else {
                r.props.iter().map(|p| p.0).collect()
            };
            let mut removed = 0;
            for p in props {
                if self.state.remove(&(r.subject.clone(), p)).is_some() {
                    removed += 1;
                }
            }
            self.retracted += removed;
            if removed == 0 {
                self.problem(
                    Level::Note,
                    ANNOTATIONS_FILE,
                    line,
                    0,
                    "retracts-nothing",
                    format!("this retraction removes nothing: no earlier record sets it ({})", r.subject),
                );
            }
            return;
        }
        let Record { subject, props, by, note, fp, size, .. } = r;
        let last = props.len().saturating_sub(1);
        let (mut by, mut note, mut fp) = (Some(by), Some(note), Some(fp));
        for (k, (prop, value)) in props.into_iter().enumerate() {
            // The metadata moves into the last property's assertion; the others get copies.
            let take = |x: &mut Option<Option<String>>| {
                if k == last { x.take().flatten() } else { x.clone().flatten() }
            };
            let assertion =
                Assertion { value, line, by: take(&mut by), note: take(&mut note), fp: take(&mut fp), size };
            if self.state.insert((subject.clone(), prop), assertion).is_some() {
                self.shadowed += 1;
            }
        }
    }

    /// Reads the C of the `sig` and `type` records against `types.h`, and merges the field
    /// records into the structures.
    fn bind_types(&mut self) {
        // Field records first (in subject order): a `sig` may point to the structures they make.
        let fields: Vec<(Subject, Assertion, Option<Assertion>, Option<Assertion>)> = self
            .state
            .iter()
            .filter(|((s, p), _)| matches!(s, Subject::Field { .. }) && *p == Prop::Type)
            .map(|((s, _), a)| {
                (
                    s.clone(),
                    a.clone(),
                    self.state.get(&(s.clone(), Prop::Name)).cloned(),
                    self.state.get(&(s.clone(), Prop::Comment)).cloned(),
                )
            })
            .collect();
        for (subject, ty, name, comment) in fields {
            let Subject::Field { record, offset } = &subject else { continue };
            let Some(name) = name else { continue };
            let line = ty.line;
            let parsed = self.parse_c_type(&ty.value, line);
            let Some(t) = parsed else { continue };
            let id = match ctype::parse::record_for_field(&mut self.types, record, line) {
                Ok(id) => id,
                Err(m) => {
                    self.problem(Level::Error, ANNOTATIONS_FILE, line, 0, "field", m);
                    continue;
                }
            };
            if !ctype::parse::is_c_identifier(&name.value) || reserved_member(&name.value) {
                self.problem(
                    Level::Error,
                    ANNOTATIONS_FILE,
                    name.line,
                    0,
                    "name",
                    format!(
                        "`{}` cannot name a member (it looks like a recovered field or padding name)",
                        name.value
                    ),
                );
                continue;
            }
            match ctype::layout::add_field(
                &mut self.types,
                id,
                *offset,
                &name.value,
                t,
                line,
                comment.map(|c| c.value),
            ) {
                Ok(ctype::layout::FieldEffect::Added) => {
                    self.typed.insert((subject.clone(), Prop::Type), Typed::Type(t));
                }
                Ok(ctype::layout::FieldEffect::Replaced { previous, origin }) => {
                    self.typed.insert((subject.clone(), Prop::Type), Typed::Type(t));
                    if previous != name.value || matches!(origin, ctype::Origin::Header(_)) {
                        self.problem(
                            Level::Note,
                            ANNOTATIONS_FILE,
                            line,
                            0,
                            "shadowed",
                            format!(
                                "this field replaces `{previous}` of struct {record} ({})",
                                origin.describe()
                            ),
                        );
                    }
                }
                Err(m) => self.problem(
                    Level::Error,
                    ANNOTATIONS_FILE,
                    line,
                    0,
                    "field-conflict",
                    format!("field {offset:#x} of struct {record}: {m}: not applied"),
                ),
            }
        }
        let typed: Vec<((Subject, Prop), Assertion)> = self
            .state
            .iter()
            .filter(|((s, p), _)| !matches!(s, Subject::Field { .. }) && matches!(p, Prop::Sig | Prop::Type))
            .map(|(k, a)| (k.clone(), a.clone()))
            .collect();
        for ((subject, prop), a) in typed {
            let before = self.types.records.len();
            let value = if prop == Prop::Sig {
                match ctype::parse::parse_signature(&a.value, &mut self.types) {
                    Ok(sig) => Some(Typed::Sig(sig)),
                    Err((loc, m)) => {
                        self.problem(
                            Level::Error,
                            ANNOTATIONS_FILE,
                            a.line,
                            0,
                            "sig",
                            format!("the signature does not read (column {} of it): {m}", loc.column),
                        );
                        None
                    }
                }
            } else {
                self.parse_c_type(&a.value, a.line).map(Typed::Type)
            };
            self.undeclared_since(before, a.line);
            if let Some(v) = value {
                if let (Typed::Type(t), Subject::Global(_)) = (&v, &subject)
                    && self.types.size_align(*t).is_none()
                {
                    self.problem(
                        Level::Error,
                        ANNOTATIONS_FILE,
                        a.line,
                        0,
                        "type",
                        format!("a global's type needs a known size, `{}` has none", self.types.spell(*t)),
                    );
                    continue;
                }
                if let Typed::Type(t) = &v
                    && matches!(subject, Subject::Param { .. })
                    && self.types.scalar(*t).is_none()
                {
                    self.problem(Level::Error, ANNOTATIONS_FILE, a.line, 0, "type", format!("a parameter record takes a scalar type (an integer, a float, a pointer, an enum), not `{}`; write the function's `sig` for a structure passed by value", self.types.spell(*t)));
                    continue;
                }
                self.typed.insert((subject, prop), v);
            }
        }
        // The leaves are computed once the store is final.
        let _ = ctype::layout::leaves(&self.types, ctype::RecordId(0));
    }

    fn parse_c_type(&mut self, text: &str, line: u32) -> Option<TypeId> {
        let before = self.types.records.len();
        let result = ctype::parse::parse_type(text, &mut self.types);
        self.undeclared_since(before, line);
        match result {
            Ok(t) => Some(t),
            Err((loc, m)) => {
                self.problem(
                    Level::Error,
                    ANNOTATIONS_FILE,
                    line,
                    0,
                    "type",
                    format!("the type `{text}` does not read (column {}): {m}", loc.column),
                );
                None
            }
        }
    }

    /// Records a record's C named that `types.h` does not declare (C makes them incomplete
    /// types): probably a misspelling.
    fn undeclared_since(&mut self, before: usize, line: u32) {
        let new: Vec<String> = self.types.records[before..].iter().map(|r| r.name.clone()).collect();
        for name in new {
            let known = self.types.records[..before].iter().map(|r| r.name.as_str());
            let hint =
                record::suggest(&name, known).map(|k| format!(" (did you mean `{k}`?)")).unwrap_or_default();
            self.problem(
                Level::Warning,
                ANNOTATIONS_FILE,
                line,
                0,
                "undeclared-type",
                format!("struct {name} is not declared in types.h{hint}: it is an incomplete type, printed without fields"),
            );
        }
    }

    pub fn get(&self, subject: &Subject, prop: Prop) -> Option<&Assertion> {
        self.state.get(&(subject.clone(), prop))
    }

    /// The errors (findings of level [`Level::Error`]).
    pub fn errors(&self) -> impl Iterator<Item = &Problem> {
        self.problems.iter().filter(|p| p.level == Level::Error)
    }

    /// The records of the current state, one line per subject and metadata, in a stable order:
    /// what `compact` writes.
    pub fn compacted(&self) -> String {
        let mut out = String::new();
        let mut current: Option<Record> = None;
        let flush = |out: &mut String, r: Option<Record>| {
            if let Some(r) = r {
                out.push_str(&record::write_line(&r));
                out.push('\n');
            }
        };
        for ((subject, prop), a) in &self.state {
            let same = current.as_ref().is_some_and(|c| {
                c.subject == *subject && c.by == a.by && c.note == a.note && c.fp == a.fp && c.size == a.size
            });
            if same {
                if let Some(c) = current.as_mut() {
                    c.props.push((*prop, a.value.clone()));
                }
            } else {
                flush(&mut out, current.take());
                current = Some(Record {
                    subject: subject.clone(),
                    props: vec![(*prop, a.value.clone())],
                    delete: false,
                    by: a.by.clone(),
                    note: a.note.clone(),
                    fp: a.fp.clone(),
                    size: a.size,
                });
            }
        }
        flush(&mut out, current);
        out
    }

    /// Rewrites `annotations.jsonl` as [`compacted`](Self::compacted) (through a temporary file
    /// renamed over it). Lines that did not read are dropped: run `check` first.
    pub fn compact(&self) -> std::io::Result<()> {
        let path = self.dir.join(ANNOTATIONS_FILE);
        let tmp = self.dir.join(format!("{ANNOTATIONS_FILE}.tmp"));
        std::fs::write(&tmp, self.compacted())?;
        std::fs::rename(&tmp, &path)
    }

    /// Appends records to `annotations.jsonl` (each one line), after a newline if the file does
    /// not end with one.
    pub fn append(dir: &Path, records: &[Record]) -> std::io::Result<()> {
        let path = dir.join(ANNOTATIONS_FILE);
        let needs_newline = match std::fs::read(&path) {
            Ok(bytes) => !bytes.is_empty() && !bytes.ends_with(b"\n"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(e),
        };
        let mut text = String::new();
        if needs_newline {
            text.push('\n');
        }
        for r in records {
            text.push_str(&record::write_line(r));
            text.push('\n');
        }
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        file.write_all(text.as_bytes())
    }

    /// Creates a project directory (`project.toml`, an empty `annotations.jsonl`, a `types.h`
    /// with a comment); refuses an existing one.
    pub fn create(dir: &Path, meta: &Meta) -> std::io::Result<()> {
        if dir.join(META_FILE).exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("{} already holds a project", dir.display()),
            ));
        }
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join(META_FILE), meta.to_toml())?;
        let annotations = dir.join(ANNOTATIONS_FILE);
        if !annotations.exists() {
            std::fs::write(&annotations, "")?;
        }
        let types = dir.join(TYPES_FILE);
        if !types.exists() {
            std::fs::write(&types, TYPES_TEMPLATE)?;
        }
        Ok(())
    }

    /// Counts of the current state by subject kind and property.
    pub fn counts(&self) -> BTreeMap<(&'static str, &'static str), u32> {
        let mut counts = BTreeMap::new();
        for (subject, prop) in self.state.keys() {
            let kind = match subject {
                Subject::Param { .. } => "param",
                Subject::Frame { .. } => "frame",
                s => s.kind(),
            };
            *counts.entry((kind, prop.key())).or_insert(0) += 1;
        }
        counts
    }
}

/// Reads the lines as records, on several threads when there are many (each line stands alone;
/// the results keep the lines' order). 50,000 records: about 50 ms on one thread.
fn parse_lines(lines: &[(u32, &str)]) -> Vec<Result<Record, record::LineError>> {
    let read = |(_, text): &(u32, &str)| {
        if text.len() > MAX_LINE {
            return Err(record::LineError { column: 1, code: "too-long", message: String::new() });
        }
        record::parse_line(text)
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    if lines.len() < 4096 || threads < 2 {
        return lines.iter().map(read).collect();
    }
    let chunk = lines.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let handles: Vec<_> = lines
            .chunks(chunk)
            .map(|part| scope.spawn(move || part.iter().map(read).collect::<Vec<_>>()))
            .collect();
        let mut out = Vec::with_capacity(lines.len());
        for (k, h) in handles.into_iter().enumerate() {
            match h.join() {
                Ok(part) => out.extend(part),
                // A reader that panicked (a bug): its lines are read again here, so that the
                // panic surfaces on this thread with the line.
                Err(_) => out.extend(lines.chunks(chunk).nth(k).unwrap_or(&[]).iter().map(read)),
            }
        }
        out
    })
}

/// Member names reserved for what the text declares itself (recovered fields, padding).
pub fn reserved_member(name: &str) -> bool {
    let recovered = name.strip_prefix("f0x").is_some_and(|rest| {
        rest.split_once('_').is_some_and(|(off, bits)| {
            !off.is_empty()
                && off.chars().all(|c| c.is_ascii_hexdigit())
                && bits.trim_start_matches('f').parse::<u32>().is_ok()
        })
    });
    recovered || name.starts_with("_pad") || name.starts_with("_at_0x") || name == "vt"
}

/// What `init` writes into `types.h`.
pub const TYPES_TEMPLATE: &str = "\
/* The types of this binary, in C (see AGENTS.md).
 *
 * Declare structures, unions, enums and typedefs here. Extensions for what a reverse engineer
 * knows: a member's offset (`int32_t health @ 0x10;`), a structure's size
 * (`struct Player @size(0x240) { ... };`), an enum whose values combine (`enum Mask @flags`).
 * Members without an offset follow C's layout rules from the previous one. A structure takes
 * effect where a value is anchored to it: a `sig`'s parameter or result, a global's or a field's
 * type, or a C++ class of the same name.
 */
";

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> Meta {
        Meta {
            format: FORMAT,
            binary: "game \"x\".exe".into(),
            size: 42,
            sha256: "ab".repeat(32),
            quick_hash: "0123456789abcdef".into(),
            created_by: "fast-decomp 0.1.0".into(),
        }
    }

    #[test]
    fn meta_round_trip() {
        let m = meta();
        assert_eq!(Meta::parse(&m.to_toml()).unwrap(), m);
        assert!(Meta::parse("format = 2\n").unwrap_err().1.contains("format 2"));
        assert!(Meta::parse("format = 1\n").unwrap_err().1.contains("missing"));
    }

    #[test]
    fn last_record_wins_and_compaction_is_stable() {
        let annotations = "\
{\"func\":\"0x20\",\"name\":\"b\"}
{\"func\":\"0x10\",\"name\":\"a\",\"comment\":\"first\"}
not json
{\"func\":\"0x10\",\"name\":\"a2\"}
{\"global\":\"0x30\",\"name\":\"g\",\"type\":\"int32_t\"}
{\"func\":\"0x20\",\"delete\":true}
{\"func\":\"0x40\",\"name\":\"x\",\"delete\":true}
{\"field\":{\"struct\":\"P\",\"offset\":\"0x4\"},\"name\":\"hp\",\"type\":\"int32_t\"}
";
        let p = Project::from_texts(
            PathBuf::from("."),
            meta(),
            Abi::SysV,
            "struct P { int32_t id; int32_t h; };",
            annotations,
        );
        assert_eq!(p.get(&Subject::Func(0x10), Prop::Name).unwrap().value, "a2");
        assert_eq!(p.get(&Subject::Func(0x10), Prop::Comment).unwrap().value, "first");
        assert!(p.get(&Subject::Func(0x20), Prop::Name).is_none());
        assert_eq!((p.records, p.shadowed, p.retracted), (7, 1, 1));
        let codes: Vec<(u32, &str)> = p.problems.iter().map(|x| (x.line, x.code)).collect();
        assert_eq!(codes, [(3, "json"), (7, "retracts-nothing"), (8, "shadowed")]);
        let compact = p.compacted();
        assert_eq!(
            compact,
            "{\"func\":\"0x10\",\"name\":\"a2\",\"comment\":\"first\"}\n{\"global\":\"0x30\",\"name\":\"g\",\"type\":\"int32_t\"}\n{\"field\":{\"struct\":\"P\",\"offset\":\"0x4\"},\"name\":\"hp\",\"type\":\"int32_t\"}\n"
        );
        let again = Project::from_texts(
            PathBuf::from("."),
            meta(),
            Abi::SysV,
            "struct P { int32_t id; int32_t h; };",
            &compact,
        );
        assert_eq!(again.compacted(), compact);
        assert_eq!(again.state, {
            let mut s = p.state.clone();
            for (k, a) in s.iter_mut() {
                a.line = again.state[k].line;
            }
            s
        });
    }

    #[test]
    fn types_bind_and_misspellings_are_reported() {
        let p = Project::from_texts(
            PathBuf::from("."),
            meta(),
            Abi::SysV,
            "struct Player { int32_t hp; };",
            "{\"func\":\"0x10\",\"sig\":\"void f(struct Playr *p, int n)\"}\n{\"global\":\"0x20\",\"type\":\"struct Player\"}\n{\"local\":{\"func\":\"0x10\",\"param\":1},\"type\":\"struct Player\"}\n",
        );
        assert!(matches!(p.typed.get(&(Subject::Func(0x10), Prop::Sig)), Some(Typed::Sig(_))));
        assert!(matches!(p.typed.get(&(Subject::Global(0x20), Prop::Type)), Some(Typed::Type(_))));
        let msgs: Vec<&str> = p.problems.iter().map(|x| x.message.as_str()).collect();
        assert!(msgs[0].contains("did you mean `Player`"), "{msgs:?}");
        assert!(msgs[1].contains("scalar type"), "{msgs:?}");
    }

    #[test]
    fn reserved_member_names() {
        for n in ["f0x10_32", "f0x8_f64", "_pad_0x4", "vt"] {
            assert!(reserved_member(n), "{n}");
        }
        for n in ["f0", "fox_1", "health", "f0x_1"] {
            assert!(!reserved_member(n), "{n}");
        }
    }
}
