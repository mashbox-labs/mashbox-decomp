//! Agent-friendly JSON trace parser, address rebasing, and normalized JSON writer.

use std::path::Path;

use fd_pipeline::JsonWriter;
use fd_project::json::{self as pjson, Json};
use rustc_hash::FxHashMap;

use crate::drcov::{file_stem_or_default, parse_u64_addr};
use crate::{IndirectCallEdge, TraceData};

/// Threshold below which an address with no explicit base is treated as a relative offset (RVA)
/// when `image_base >= 0x400000`.
const RELATIVE_VA_CUTOFF: u64 = 0x100000;
const HIGH_IMAGE_BASE_THRESHOLD: u64 = 0x400000;

/// Rebases a single virtual address from a JSON trace onto `image_base`.
///
/// Rules:
/// - If `trace_base` is `Some(tb)` with `tb != 0`:
///   - When `tb == image_base`, returns `va` unchanged.
///   - When `tb != image_base`, returns `va - tb + image_base` (error if `va < tb` or overflow).
/// - If `trace_base` is `None` or `Some(0)`:
///   - When `image_base >= 0x400000` and `va < 0x100000`, treats `va` as a relative offset and
///     returns `image_base + va`.
///   - Otherwise treats `va` as already matching `image_base`.
pub(crate) fn rebase_va(va: u64, trace_base: Option<u64>, image_base: u64) -> Result<u64, String> {
    match trace_base {
        Some(tb) if tb != 0 => {
            if tb == image_base {
                Ok(va)
            } else {
                let offset = va.checked_sub(tb).ok_or_else(|| {
                    format!("trace address {va:#x} is below trace base {tb:#x}")
                })?;
                image_base.checked_add(offset).ok_or_else(|| {
                    format!("rebased address overflow: {image_base:#x} + {offset:#x}")
                })
            }
        }
        _ => {
            if image_base >= HIGH_IMAGE_BASE_THRESHOLD && va < RELATIVE_VA_CUTOFF {
                image_base.checked_add(va).ok_or_else(|| {
                    format!("rebased relative address overflow: {image_base:#x} + {va:#x}")
                })
            } else {
                Ok(va)
            }
        }
    }
}

/// Parses an agent-friendly JSON trace file and rebases all VAs onto `image_base`.
pub(crate) fn parse_json_trace(
    text: &str,
    path: &Path,
    image_base: u64,
    module_hint: Option<&str>,
) -> Result<TraceData, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let root = pjson::parse(text)
        .map_err(|e| format!("invalid JSON trace at byte {}: {}", e.offset, e.message))?;
    if !matches!(root, Json::Object(_)) {
        return Err(format!("expected top-level JSON object, got {}", root.describe()));
    }

    let name = match root.get("name") {
        Some(Json::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
        Some(Json::Null) | None => file_stem_or_default(path),
        Some(other) => return Err(format!("`name` must be a string, got {}", other.describe())),
    };

    let format = match root.get("format") {
        Some(Json::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
        Some(Json::Null) | None => "json".to_string(),
        Some(other) => return Err(format!("`format` must be a string, got {}", other.describe())),
    };

    let module_name = match root.get("module").or_else(|| root.get("module_name")) {
        Some(Json::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Some(Json::Null) | None => module_hint.map(str::to_string),
        Some(other) => return Err(format!("`module` must be a string, got {}", other.describe())),
    };

    let trace_base = match root.get("base").or_else(|| root.get("base_va")) {
        Some(Json::Null) | None => None,
        Some(val) => Some(parse_json_addr(val, "base")?),
    };

    let mut executed_blocks = Vec::new();
    let block_sources = [
        ("executed_blocks", root.get("executed_blocks")),
        ("blocks", root.get("blocks")),
    ];
    for (field_name, maybe_val) in block_sources {
        let Some(blocks_val) = maybe_val else { continue };
        if matches!(blocks_val, Json::Null) {
            continue;
        }
        let Json::Array(items) = blocks_val else {
            return Err(format!("`{field_name}` must be an array, got {}", blocks_val.describe()));
        };
        executed_blocks.reserve(items.len());
        for (i, item) in items.iter().enumerate() {
            let addr_val = match item {
                Json::Object(_) => item
                    .get("address")
                    .or_else(|| item.get("va"))
                    .or_else(|| item.get("start"))
                    .ok_or_else(|| {
                        format!("`{field_name}[{i}]` object is missing `address`, `va`, or `start`")
                    })?,
                other => other,
            };
            let raw = parse_json_addr(addr_val, &format!("{field_name}[{i}]"))?;
            executed_blocks.push(rebase_va(raw, trace_base, image_base)?);
        }
    }
    executed_blocks.sort_unstable();
    executed_blocks.dedup();

    let mut raw_calls = Vec::new();
    if let Some(calls_val) = root.get("indirect_calls") {
        let Json::Array(items) = calls_val else {
            return Err(format!("`indirect_calls` must be an array, got {}", calls_val.describe()));
        };
        raw_calls.reserve(items.len());
        for (i, item) in items.iter().enumerate() {
            if !matches!(item, Json::Object(_)) {
                return Err(format!(
                    "`indirect_calls[{i}]` must be an object, got {}",
                    item.describe()
                ));
            }
            let from_val = item
                .get("from")
                .or_else(|| item.get("from_va"))
                .ok_or_else(|| format!("`indirect_calls[{i}]` is missing `from`"))?;
            let to_val = item
                .get("to")
                .or_else(|| item.get("to_va"))
                .ok_or_else(|| format!("`indirect_calls[{i}]` is missing `to`"))?;

            let from_va = rebase_va(
                parse_json_addr(from_val, &format!("indirect_calls[{i}].from"))?,
                trace_base,
                image_base,
            )?;
            let to_va = rebase_va(
                parse_json_addr(to_val, &format!("indirect_calls[{i}].to"))?,
                trace_base,
                image_base,
            )?;

            let count = match item.get("count") {
                None | Some(Json::Null) => 1,
                Some(v) => v.as_u64().ok_or_else(|| {
                    format!("`indirect_calls[{i}].count` must be a non-negative integer, got {}", v.describe())
                })?,
            };

            let from_func = parse_opt_string(item.get("from_func"), &format!("indirect_calls[{i}].from_func"))?;
            let to_func = parse_opt_string(item.get("to_func"), &format!("indirect_calls[{i}].to_func"))?;

            raw_calls.push(IndirectCallEdge {
                from_va,
                to_va,
                count,
                from_func,
                to_func,
            });
        }
    }

    let indirect_calls = merge_indirect_calls(raw_calls);

    Ok(TraceData {
        name,
        format,
        module_name,
        base_va: image_base,
        executed_blocks,
        indirect_calls,
    })
}

/// Merges duplicate `(from_va, to_va)` indirect-call edges by summing counts and sorts
/// deterministically by `(from_va, to_va)`.
pub(crate) fn merge_indirect_calls(edges: Vec<IndirectCallEdge>) -> Vec<IndirectCallEdge> {
    let mut by_pair: FxHashMap<(u64, u64), IndirectCallEdge> = FxHashMap::default();
    for edge in edges {
        by_pair
            .entry((edge.from_va, edge.to_va))
            .and_modify(|existing| {
                existing.count = existing.count.saturating_add(edge.count);
                if existing.from_func.is_none() {
                    existing.from_func = edge.from_func.clone();
                }
                if existing.to_func.is_none() {
                    existing.to_func = edge.to_func.clone();
                }
            })
            .or_insert(edge);
    }
    let mut merged: Vec<IndirectCallEdge> = by_pair.into_values().collect();
    merged.sort_unstable_by(|a, b| a.from_va.cmp(&b.from_va).then_with(|| a.to_va.cmp(&b.to_va)));
    merged
}

/// Serializes normalized [`TraceData`] into the canonical JSON trace format for persistence.
pub(crate) fn trace_to_json(trace: &TraceData) -> String {
    let mut w = JsonWriter::new();
    w.begin_object();
    w.str_field("name", &trace.name);
    w.str_field("format", &trace.format);
    match &trace.module_name {
        Some(m) => w.str_field("module", m),
        None => w.null_field("module"),
    }
    w.str_field("base", &format!("{:#x}", trace.base_va));

    w.array_field("executed_blocks");
    for &va in &trace.executed_blocks {
        w.str_element(&format!("{va:#x}"));
    }
    w.end_array();

    w.array_field("indirect_calls");
    for edge in &trace.indirect_calls {
        w.begin_object();
        w.str_field("from", &format!("{:#x}", edge.from_va));
        w.str_field("to", &format!("{:#x}", edge.to_va));
        w.u64_field("count", edge.count);
        match &edge.from_func {
            Some(f) => w.str_field("from_func", f),
            None => w.null_field("from_func"),
        }
        match &edge.to_func {
            Some(t) => w.str_field("to_func", t),
            None => w.null_field("to_func"),
        }
        w.end_object();
    }
    w.end_array();

    w.end_object();
    w.finish()
}

fn parse_json_addr(value: &Json, field: &str) -> Result<u64, String> {
    match value {
        Json::Number(_) => value.as_u64().ok_or_else(|| {
            format!("`{field}` must be an unsigned integer or hex string, got {}", value.describe())
        }),
        Json::String(s) => parse_u64_addr(s).ok_or_else(|| {
            format!("`{field}` is not a valid address: `{s}`")
        }),
        other => Err(format!(
            "`{field}` must be an integer or address string, got {}",
            other.describe()
        )),
    }
}

fn parse_opt_string(value: Option<&Json>, field: &str) -> Result<Option<String>, String> {
    match value {
        None | Some(Json::Null) => Ok(None),
        Some(Json::String(s)) if !s.is_empty() => Ok(Some(s.clone())),
        Some(Json::String(_)) => Ok(None),
        Some(other) => Err(format!("`{field}` must be a string or null, got {}", other.describe())),
    }
}
