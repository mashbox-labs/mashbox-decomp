//! Parallel per-function feature extraction for fast binary diffing.
//!
//! Extracts CFG counts, normalized instruction hashes (exact and constant-agnostic shape),
//! named callees multiset, referenced strings set, immediate constants set, and mnemonic
//! histograms without needing full-binary decompilation.

use std::collections::{BTreeMap, BTreeSet};

use fd_core::{FgBlock, FuncGraph, FuncGraphBuilder, Va};
use fd_data::View;
use fd_data::index::Statics;
use fd_discover::FuncId;
use fd_pipeline::{FuncName, NameSource, Session};
use iced_x86::{Decoder, DecoderOptions, Instruction, OpKind, Register};
use rayon::prelude::*;

/// Extracted structural and semantic fingerprint of one function.
#[derive(Clone, Debug)]
pub struct FuncFeatures {
    pub id: FuncId,
    pub entry: Va,
    pub size: u64,
    pub instructions: u32,
    pub name: String,
    /// Canonical non-generic name for exact symbol matching (None for `sub_*` and weak derived names).
    pub symbol_key: Option<String>,
    pub basic_blocks: usize,
    pub edges: usize,
    /// Hash of normalized instruction stream (ignores RIP-relative displacements & branch targets,
    /// keeps opcodes, registers, non-RIP struct displacements, non-address immediates, referenced
    /// strings, and named callees).
    pub exact_norm_hash: u64,
    /// Hash of instruction skeleton ignoring all immediates and displacements (catches constant-only
    /// patches in stripped binaries).
    pub shape_hash: u64,
    /// Multiset of named direct callees and imported APIs.
    pub callees: BTreeMap<String, u32>,
    /// Set of referenced string literals (UTF-8 / UTF-16).
    pub strings: BTreeSet<String>,
    /// Set of non-trivial immediate constants (excluding addresses pointing into the binary's own
    /// mapped address ranges).
    pub immediates: BTreeSet<u64>,
    /// Mnemonic histogram (`mnemonic as u16 -> count`) for stripped structural similarity.
    pub opcode_hist: BTreeMap<u16, u32>,
}

/// Extracts features for every function in `session` in parallel.
pub fn extract_all(session: &Session) -> Vec<FuncFeatures> {
    let program = session.program();
    let image = session.image();
    let names = session.names();
    let view = session.view();
    let statics = session.statics(&view);

    let mappings: Vec<(u64, u64)> =
        image.mappings().iter().map(|m| (m.va, m.va.saturating_add(m.mem_size))).collect();

    let count = program.num_functions();
    (0..count as u32)
        .into_par_iter()
        .map_init(
            || (FuncGraphBuilder::new(), FuncGraph::new(), Instruction::default()),
            |(builder, graph, inst), raw_id| {
                let id = FuncId::from_u32(raw_id);
                extract_one(session, &names, &view, statics, &mappings, id, builder, graph, inst)
            },
        )
        .collect()
}

fn is_mapped_va(mappings: &[(u64, u64)], addr: u64) -> bool {
    mappings.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

fn is_generic_name(name: &str) -> bool {
    name.starts_with("sub_") || name.is_empty()
}

fn canonical_symbol_key(session: &Session, names: &fd_pipeline::Names<'_>, id: FuncId) -> Option<String> {
    let fn_name = names.function_name(id);
    let strong_source = matches!(
        fn_name.source,
        Some(
            NameSource::User
                | NameSource::Symbol
                | NameSource::Export
                | NameSource::Import
                | NameSource::Pdb
                | NameSource::Dwarf
                | NameSource::Library
        )
    );
    if !strong_source {
        return None;
    }
    let disp = names.function(id);
    let text = match disp {
        FuncName::Sub(_) => return None,
        other => other.to_string(),
    };
    let _ = session;
    if is_generic_name(&text) { None } else { Some(text) }
}

fn read_string_at(view: &View<'_>, statics: &Statics, va: u64) -> Option<String> {
    if let Some(bytes) = statics.string_literal(view, va) {
        let s = String::from_utf8_lossy(bytes).into_owned();
        if !s.is_empty() {
            return Some(s);
        }
    }
    let (len, enc) = fd_data::index::string_at(view, va)?;
    let raw = view.bytes_from(va).get(..len as usize)?;
    let text = match enc {
        fd_data::Encoding::Utf8 => String::from_utf8_lossy(raw).into_owned(),
        fd_data::Encoding::Utf16 => {
            let units: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
            String::from_utf16_lossy(&units)
        }
    };
    if text.len() >= 3 { Some(text) } else { None }
}

#[allow(clippy::too_many_arguments)]
fn extract_one(
    session: &Session,
    names: &fd_pipeline::Names<'_>,
    view: &View<'_>,
    statics: &Statics,
    mappings: &[(u64, u64)],
    id: FuncId,
    builder: &mut FuncGraphBuilder,
    graph: &mut FuncGraph,
    inst: &mut Instruction,
) -> FuncFeatures {
    let program = session.program();
    let image = session.image();
    let func = program.function(id);
    let entry = func.entry();
    let size = func.code_size();
    let instructions = func.num_instructions();
    let name = names.function(id).to_string();
    let symbol_key = canonical_symbol_key(session, names, id);

    graph.clear();
    let (basic_blocks, edges) = if func.graph(builder, graph).is_ok() {
        let bb = graph.num_blocks();
        let ed: usize = (0..bb).map(|i| graph.succs(FgBlock::from_u32(i as u32)).len()).sum();
        (bb, ed)
    } else {
        (func.num_blocks(), 0)
    };

    // Collect named direct callees and imported APIs.
    let mut callees: BTreeMap<String, u32> = BTreeMap::new();
    for edge in program.callees(id) {
        let target = edge.function();
        if let Some(key) = canonical_symbol_key(session, names, target) {
            *callees.entry(key).or_insert(0) += 1;
        }
    }
    for (site, _) in func.call_sites() {
        if let Some(imp_idx) = program.import_at(site)
            && let Some(imp) = image.import_by_index(imp_idx)
            && !imp.name.is_empty()
        {
            *callees.entry(imp.name.to_string()).or_insert(0) += 1;
        }
    }

    let mut exact = Hasher::new(0xcbf2_9ce4_8422_2325);
    let mut shape = Hasher::new(0x9e37_79b9_7f4a_7c15);
    let mut strings = BTreeSet::new();
    let mut immediates = BTreeSet::new();
    let mut opcode_hist: BTreeMap<u16, u32> = BTreeMap::new();

    for (start, end) in func.block_ranges() {
        let len = end.0.saturating_sub(start.0);
        if len == 0 {
            continue;
        }
        let Some(tail) = image.bytes_from(start.0) else { continue };
        let Some(bytes) = tail.get(..len as usize) else { continue };
        let mut decoder = Decoder::with_ip(64, bytes, start.0, DecoderOptions::NONE);
        while decoder.can_decode() {
            decoder.decode_out(inst);
            let mnemonic = inst.mnemonic() as u16;
            *opcode_hist.entry(mnemonic).or_insert(0) += 1;

            exact.u32(inst.code() as u32);
            shape.u32(inst.code() as u32);

            let op_count = inst.op_count();
            exact.u32(op_count);
            shape.u32(op_count);

            for op_idx in 0..op_count {
                let kind = inst.op_kind(op_idx);
                exact.u32(kind as u32);
                shape.u32(kind as u32);

                match kind {
                    OpKind::Register => {
                        let r = inst.op_register(op_idx) as u32;
                        exact.u32(r);
                        shape.u32(r);
                    }
                    OpKind::NearBranch16
                    | OpKind::NearBranch32
                    | OpKind::NearBranch64
                    | OpKind::FarBranch16
                    | OpKind::FarBranch32 => {
                        // Normalize raw branch/call target address, but include target symbol name if known.
                        let target_va = inst.near_branch_target();
                        if let Some(target_id) = program.function_at(Va(target_va))
                            && let Some(sym) = canonical_symbol_key(session, names, target_id)
                        {
                            exact.str(&sym);
                        } else if let Some(imp_idx) = program.import_at(Va(inst.ip()))
                            && let Some(imp) = image.import_by_index(imp_idx)
                        {
                            exact.str(imp.name);
                        } else {
                            exact.u64(0xBB00_0001);
                        }
                        shape.u64(0xBB00_0001);
                    }
                    OpKind::Immediate8
                    | OpKind::Immediate8_2nd
                    | OpKind::Immediate16
                    | OpKind::Immediate32
                    | OpKind::Immediate64
                    | OpKind::Immediate8to16
                    | OpKind::Immediate8to32
                    | OpKind::Immediate8to64
                    | OpKind::Immediate32to64 => {
                        let imm = inst.immediate(op_idx);
                        if is_mapped_va(mappings, imm) {
                            if let Some(s) = read_string_at(view, statics, imm) {
                                exact.str(&s);
                                strings.insert(s);
                            } else {
                                exact.u64(0xAA00_0002);
                            }
                        } else {
                            exact.u64(imm);
                            if is_interesting_constant(imm) {
                                immediates.insert(imm);
                            }
                        }
                        // Shape hash ignores exact constant value.
                        shape.u64(0xCC00_0003);
                    }
                    OpKind::Memory => {
                        let base = inst.memory_base();
                        let index = inst.memory_index();
                        let scale = inst.memory_index_scale();
                        exact.u32(base as u32);
                        exact.u32(index as u32);
                        exact.u32(scale);
                        shape.u32(base as u32);
                        shape.u32(index as u32);
                        shape.u32(scale);

                        if inst.is_ip_rel_memory_operand() {
                            let target_va = inst.ip_rel_memory_address();
                            if let Some(s) = read_string_at(view, statics, target_va) {
                                exact.str(&s);
                                strings.insert(s);
                            } else if let Some(imp_idx) = program.import_at(Va(inst.ip()))
                                && let Some(imp) = image.import_by_index(imp_idx)
                            {
                                exact.str(imp.name);
                            } else if let Some(sym) = image.symbol_at(target_va)
                                && !sym.name.is_empty()
                            {
                                exact.str(sym.name);
                            } else {
                                exact.u64(0xDD00_0004);
                            }
                        } else {
                            let disp = inst.memory_displacement64();
                            if base == Register::None && is_mapped_va(mappings, disp) {
                                if let Some(s) = read_string_at(view, statics, disp) {
                                    exact.str(&s);
                                    strings.insert(s);
                                } else {
                                    exact.u64(0xDD00_0005);
                                }
                            } else {
                                exact.u64(disp);
                                // Capture MMIO / high register offset displacements on register-base or absolute loads.
                                if base != Register::RSP
                                    && base != Register::RBP
                                    && (0x100..0x1_0000_0000).contains(&disp)
                                    && !is_mapped_va(mappings, disp)
                                {
                                    immediates.insert(disp);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    FuncFeatures {
        id,
        entry,
        size,
        instructions,
        name,
        symbol_key,
        basic_blocks,
        edges,
        exact_norm_hash: exact.finish(),
        shape_hash: shape.finish(),
        callees,
        strings,
        immediates,
        opcode_hist,
    }
}

/// Filters out trivial immediates (0, 1, -1) while keeping meaningful constants, bitmasks,
/// magic numbers, error codes, and MMIO offsets.
pub fn is_interesting_constant(v: u64) -> bool {
    !matches!(v, 0 | 1 | 2 | 4 | 8 | u64::MAX)
}

/// Heuristic for highlighting constants that look like MMIO register offsets, flags/masks, or magic values.
pub fn is_mmio_or_magic_constant(v: u64) -> bool {
    (0x100..=0xffff_ffff).contains(&v) && (v >= 0x1000 || (v & 0x3) == 0)
}

struct Hasher(u64);

impl Hasher {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.0 ^= v;
        self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.u64(u64::from(v));
    }

    fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        for &b in s.as_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}
