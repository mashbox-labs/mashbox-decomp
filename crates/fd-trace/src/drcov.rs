//! DynamoRIO `drcov` v2 trace parser (binary and ASCII BB tables).

use std::path::Path;

use crate::TraceData;

#[derive(Clone, Debug)]
struct ModuleEntry {
    id: u16,
    base: u64,
    end: u64,
    path: String,
}

/// Returns `true` if `bytes` begins with a `drcov` header (allowing an optional UTF-8 BOM).
pub(crate) fn looks_like_drcov(bytes: &[u8]) -> bool {
    let body = strip_utf8_bom(bytes);
    body.starts_with(b"DRCOV VERSION:")
}

/// Parses a DynamoRIO `drcov` v2 trace (binary or ASCII basic-block table).
pub(crate) fn parse_drcov(
    bytes: &[u8],
    path: &Path,
    image_base: u64,
    module_hint: Option<&str>,
) -> Result<TraceData, String> {
    let body = strip_utf8_bom(bytes);
    let mut cursor = ByteLines::new(body);

    // 1. Header: DRCOV VERSION: 2
    let version_line = cursor
        .next_line_str()
        .ok_or_else(|| "drcov trace is empty".to_string())??;
    let version_str = version_line
        .trim()
        .strip_prefix("DRCOV VERSION:")
        .ok_or_else(|| format!("expected `DRCOV VERSION: 2`, got `{}`", version_line.trim()))?
        .trim();
    if version_str != "2" {
        return Err(format!("unsupported drcov version `{version_str}` (expected 2)"));
    }

    // 2. Optional DRCOV FLAVOR and Module Table header
    let module_header = loop {
        let line = cursor
            .next_line_str()
            .ok_or_else(|| "drcov trace ended before `Module Table:`".to_string())??;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("DRCOV FLAVOR:") {
            continue;
        }
        if trimmed.starts_with("Module Table:") {
            break trimmed.to_string();
        }
        return Err(format!("unexpected drcov header line before Module Table: `{trimmed}`"));
    };

    let (table_version, module_count) = parse_module_table_header(&module_header)?;

    // 3. Optional Columns: line, then `module_count` module rows.
    let mut col_map = ColumnMap::default_for_version(table_version);
    let mut modules = Vec::with_capacity(module_count);
    let mut first_row_line: Option<String> = None;

    if module_count > 0 {
        while let Some(res) = cursor.next_line_str() {
            let line = res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(cols_str) = trimmed.strip_prefix("Columns:") {
                col_map = ColumnMap::from_columns_header(cols_str)?;
                break;
            }
            first_row_line = Some(trimmed.to_string());
            break;
        }
    } else {
        // Consume optional `Columns:` line even if module_count == 0.
        if let Some(peek) = cursor.peek_line_str()
            && peek.trim().starts_with("Columns:")
        {
            let _ = cursor.next_line_str();
        }
    }

    if let Some(first) = first_row_line {
        modules.push(parse_module_row(&first, &col_map)?);
    }

    while modules.len() < module_count {
        let line = cursor
            .next_line_str()
            .ok_or_else(|| {
                format!(
                    "drcov Module Table truncated: expected {module_count} entries, found {}",
                    modules.len()
                )
            })??;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        modules.push(parse_module_row(trimmed, &col_map)?);
    }

    if modules.is_empty() {
        return Err("drcov Module Table has 0 modules".to_string());
    }

    let selected = select_module(&modules, module_hint)?;

    // 4. BB Table header: `BB Table: N bbs`
    let bb_header = loop {
        let line = cursor
            .next_line_str()
            .ok_or_else(|| "drcov trace ended before `BB Table:`".to_string())??;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("BB Table:") {
            break trimmed.to_string();
        }
        return Err(format!("expected `BB Table: <N> bbs`, got `{trimmed}`"));
    };

    let expected_bbs = parse_bb_table_count(&bb_header)?;
    let rest = cursor.remaining();

    // 5. Parse BB Table (auto-detect ASCII vs binary)
    let mut executed_blocks = if expected_bbs == 0 {
        Vec::new()
    } else if looks_like_ascii_bb_table(rest) {
        parse_ascii_bb_table(rest, selected.id, image_base)?
    } else {
        parse_binary_bb_table(rest, expected_bbs, selected.id, image_base)?
    };

    executed_blocks.sort_unstable();
    executed_blocks.dedup();

    let name = file_stem_or_default(path);
    let module_name = if selected.path.is_empty() {
        None
    } else {
        Some(selected.path.clone())
    };

    Ok(TraceData {
        name,
        format: "drcov-v2".to_string(),
        module_name,
        base_va: image_base,
        executed_blocks,
        indirect_calls: Vec::new(),
    })
}

fn strip_utf8_bom(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes)
}

struct ByteLines<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteLines<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }

    fn peek_line_str(&self) -> Option<&'a str> {
        if self.pos >= self.bytes.len() {
            return None;
        }
        let rest = &self.bytes[self.pos..];
        let end = rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
        let line = rest[..end].strip_suffix(b"\r").unwrap_or(&rest[..end]);
        std::str::from_utf8(line).ok()
    }

    fn next_line_str(&mut self) -> Option<Result<&'a str, String>> {
        if self.pos >= self.bytes.len() {
            return None;
        }
        let rest = &self.bytes[self.pos..];
        let (line_bytes, advance) = match rest.iter().position(|&b| b == b'\n') {
            Some(nl) => (&rest[..nl], nl + 1),
            None => (rest, rest.len()),
        };
        self.pos += advance;
        let line_bytes = line_bytes.strip_suffix(b"\r").unwrap_or(line_bytes);
        Some(
            std::str::from_utf8(line_bytes)
                .map_err(|e| format!("drcov header line is not valid UTF-8: {e}")),
        )
    }
}

fn parse_module_table_header(line: &str) -> Result<(u32, usize), String> {
    let body = line
        .strip_prefix("Module Table:")
        .ok_or_else(|| format!("invalid Module Table header: `{line}`"))?
        .trim();

    let mut version = 2u32;
    let mut count: Option<usize> = None;

    for part in body.split(',') {
        let part = part.trim();
        if let Some(v) = part.strip_prefix("version") {
            version = v
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("invalid Module Table version in `{line}`"))?;
        } else if let Some(c) = part.strip_prefix("count") {
            count = Some(
                c.trim()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid Module Table count in `{line}`"))?,
            );
        }
    }

    let count = count.ok_or_else(|| format!("missing `count` in `{line}`"))?;
    Ok((version, count))
}

#[derive(Clone, Debug)]
struct ColumnMap {
    id_col: usize,
    base_col: usize,
    end_col: usize,
    path_col: Option<usize>,
    num_cols: Option<usize>,
}

impl ColumnMap {
    fn default_for_version(version: u32) -> Self {
        match version {
            // v2: id, base, end, entry, [checksum, timestamp,] path
            2 => Self { id_col: 0, base_col: 1, end_col: 2, path_col: None, num_cols: None },
            // v3+: id, containing_id, start, end, entry, [offset,] path
            3.. => Self { id_col: 0, base_col: 2, end_col: 3, path_col: None, num_cols: None },
            _ => Self { id_col: 0, base_col: 1, end_col: 2, path_col: None, num_cols: None },
        }
    }

    fn from_columns_header(cols_str: &str) -> Result<Self, String> {
        let cols: Vec<String> = cols_str
            .split(',')
            .map(|c| c.trim().to_ascii_lowercase())
            .filter(|c| !c.is_empty())
            .collect();
        if cols.is_empty() {
            return Err("empty `Columns:` header in drcov Module Table".to_string());
        }
        let id_col = cols.iter().position(|c| c == "id").unwrap_or(0);
        let base_col = cols
            .iter()
            .position(|c| c == "base" || c == "start")
            .ok_or_else(|| format!("drcov Columns header missing `base`/`start`: `{cols_str}`"))?;
        let end_col = cols
            .iter()
            .position(|c| c == "end")
            .ok_or_else(|| format!("drcov Columns header missing `end`: `{cols_str}`"))?;
        let path_col = cols.iter().position(|c| c == "path");
        Ok(Self {
            id_col,
            base_col,
            end_col,
            path_col,
            num_cols: Some(cols.len()),
        })
    }
}

fn parse_module_row(line: &str, cols: &ColumnMap) -> Result<ModuleEntry, String> {
    let parts: Vec<&str> = match cols.num_cols {
        Some(n) if n > 0 => line.splitn(n, ',').map(str::trim).collect(),
        _ => line.split(',').map(str::trim).collect(),
    };

    let min_needed = cols.id_col.max(cols.base_col).max(cols.end_col) + 1;
    if parts.len() < min_needed {
        return Err(format!("malformed drcov module row (too few columns): `{line}`"));
    }

    let id = parts[cols.id_col]
        .parse::<u16>()
        .map_err(|_| format!("invalid module id `{}` in `{line}`", parts[cols.id_col]))?;
    let base = parse_u64_addr(parts[cols.base_col])
        .ok_or_else(|| format!("invalid module base `{}` in `{line}`", parts[cols.base_col]))?;
    let end = parse_u64_addr(parts[cols.end_col])
        .ok_or_else(|| format!("invalid module end `{}` in `{line}`", parts[cols.end_col]))?;

    let path = match cols.path_col {
        Some(idx) if idx < parts.len() => parts[idx].to_string(),
        _ if parts.len() > min_needed => parts[parts.len() - 1].to_string(),
        _ => String::new(),
    };

    Ok(ModuleEntry { id, base, end, path })
}

fn select_module<'a>(
    modules: &'a [ModuleEntry],
    module_hint: Option<&str>,
) -> Result<&'a ModuleEntry, String> {
    if let Some(hint) = module_hint.map(str::trim).filter(|s| !s.is_empty()) {
        let hint_base = basename(hint);

        // 1. Exact full path match
        if let Some(m) = modules.iter().find(|m| m.path == hint) {
            return Ok(m);
        }
        // 2. Exact basename match
        if let Some(m) = modules.iter().find(|m| basename(&m.path) == hint_base) {
            return Ok(m);
        }
        // 3. Case-insensitive basename match (helpful for Windows paths)
        let hint_lower = hint_base.to_ascii_lowercase();
        if let Some(m) = modules
            .iter()
            .find(|m| basename(&m.path).to_ascii_lowercase() == hint_lower)
        {
            return Ok(m);
        }
        let avail: Vec<String> = modules
            .iter()
            .map(|m| format!("[{}] {} ({:#x}..{:#x})", m.id, m.path, m.base, m.end))
            .collect();
        return Err(format!(
            "module `{hint}` not found in drcov Module Table; available: {}",
            avail.join(", ")
        ));
    }

    // Default: module id 0, or first entry if id 0 is absent.
    modules
        .iter()
        .find(|m| m.id == 0)
        .or_else(|| modules.first())
        .ok_or_else(|| "drcov Module Table is empty".to_string())
}

fn parse_bb_table_count(line: &str) -> Result<usize, String> {
    let body = line
        .strip_prefix("BB Table:")
        .ok_or_else(|| format!("invalid BB Table header: `{line}`"))?
        .trim();
    let count_tok = body
        .split_whitespace()
        .next()
        .ok_or_else(|| format!("missing basic block count in `{line}`"))?;
    count_tok
        .parse::<usize>()
        .map_err(|_| format!("invalid basic block count `{count_tok}` in `{line}`"))
}

fn looks_like_ascii_bb_table(rest: &[u8]) -> bool {
    let trimmed = trim_ascii_start(rest);
    if trimmed.is_empty() {
        return false;
    }
    let prefix = &trimmed[..trimmed.len().min(32)];
    let Ok(s) = std::str::from_utf8(prefix) else {
        return false;
    };
    let lower = s.to_ascii_lowercase();
    lower.starts_with("module[") || lower.starts_with("module id")
}

fn parse_ascii_bb_table(
    rest: &[u8],
    selected_mod_id: u16,
    image_base: u64,
) -> Result<Vec<u64>, String> {
    let text = std::str::from_utf8(rest)
        .map_err(|e| format!("ASCII drcov BB Table is not valid UTF-8: {e}"))?;
    let mut blocks = Vec::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.to_ascii_lowercase().starts_with("module id") {
            continue;
        }
        // Expected form: `module[  0]: 0x00001234,  12`
        let after_prefix = line
            .strip_prefix("module[")
            .ok_or_else(|| format!("malformed ASCII drcov BB line {}: `{line}`", idx + 1))?;
        let (mod_str, after_bracket) = after_prefix
            .split_once(']')
            .ok_or_else(|| format!("missing `]` on ASCII drcov BB line {}: `{line}`", idx + 1))?;
        let mod_id = mod_str
            .trim()
            .parse::<u16>()
            .map_err(|_| format!("invalid module id `{}` on line {}", mod_str.trim(), idx + 1))?;

        let after_colon = after_bracket
            .trim_start()
            .strip_prefix(':')
            .ok_or_else(|| format!("missing `:` on ASCII drcov BB line {}: `{line}`", idx + 1))?;
        let (offset_str, size_str) = after_colon
            .split_once(',')
            .ok_or_else(|| format!("missing `,` on ASCII drcov BB line {}: `{line}`", idx + 1))?;

        let start_offset = parse_u64_addr(offset_str.trim())
            .ok_or_else(|| format!("invalid offset `{}` on line {}", offset_str.trim(), idx + 1))?;
        // Validate size is a number (even though we only need the block start VA).
        let _size = parse_u64_addr(size_str.trim())
            .ok_or_else(|| format!("invalid size `{}` on line {}", size_str.trim(), idx + 1))?;

        if mod_id == selected_mod_id {
            let va = image_base
                .checked_add(start_offset)
                .ok_or_else(|| format!("rebased VA overflow: {image_base:#x} + {start_offset:#x}"))?;
            blocks.push(va);
        }
    }

    Ok(blocks)
}

fn parse_binary_bb_table(
    rest: &[u8],
    expected_bbs: usize,
    selected_mod_id: u16,
    image_base: u64,
) -> Result<Vec<u64>, String> {
    let needed = expected_bbs
        .checked_mul(8)
        .ok_or_else(|| format!("drcov BB count {expected_bbs} overflows byte size"))?;
    if rest.len() < needed {
        return Err(format!(
            "binary drcov BB Table truncated: header declared {expected_bbs} bbs ({needed} bytes), got {} bytes",
            rest.len()
        ));
    }

    let mut blocks = Vec::new();
    for chunk in rest[..needed].chunks_exact(8) {
        let start_offset = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let _size = u16::from_le_bytes([chunk[4], chunk[5]]);
        let mod_id = u16::from_le_bytes([chunk[6], chunk[7]]);
        if mod_id == selected_mod_id {
            let va = image_base
                .checked_add(u64::from(start_offset))
                .ok_or_else(|| format!("rebased VA overflow: {image_base:#x} + {start_offset:#x}"))?;
            blocks.push(va);
        }
    }

    Ok(blocks)
}

fn trim_ascii_start(mut bytes: &[u8]) -> &[u8] {
    while let Some(&b) = bytes.first() {
        if b.is_ascii_whitespace() {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    bytes
}

pub(crate) fn parse_u64_addr(text: &str) -> Option<u64> {
    let s = text.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

pub(crate) fn basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

pub(crate) fn file_stem_or_default(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("trace")
        .to_string()
}
