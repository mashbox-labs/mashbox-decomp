//! Verified IR-level deobfuscation and defensive malware forensics passes.
//!
//! Every algebraic simplification and opaque-predicate verdict is verified against deterministic
//! corner + random test vectors at the exact IR bit width so we never emit unverified or lossy
//! simplifications.

mod cff;
mod eval_dag;
mod hashes;
mod mba;
mod opaque;
mod strings;

#[cfg(test)]
mod tests;

use std::fmt::Write as _;

use fd_pipeline::{FuncId, IrStage, JsonWriter, Session, Worker};
use rustc_hash::FxHashSet;

pub use hashes::{
    API_NAMES, hash_crc32, hash_djb2, hash_fnv1a_32, hash_ror13, hash_ror13_lower, hash_ror13_upper,
    hash_sdbm, lookup_api_hash,
};

/// Options controlling which deobfuscation and forensics passes run on a function.
#[derive(Clone, Debug)]
pub struct DeobfOptions {
    pub mba_simplify: bool,
    pub fold_opaque: bool,
    pub detect_cff: bool,
    pub emu_strings: bool,
    pub resolve_hashes: bool,
    pub verify_equiv: bool,
    pub max_emu_steps: u64,
}

impl Default for DeobfOptions {
    fn default() -> Self {
        Self {
            mba_simplify: true,
            fold_opaque: true,
            detect_cff: true,
            emu_strings: true,
            resolve_hashes: true,
            verify_equiv: true,
            max_emu_steps: 4096,
        }
    }
}

/// A recognized and (when `verify_equiv` is enabled) bit-exact verified MBA simplification.
#[derive(Clone, Debug)]
pub struct MbaRewrite {
    pub inst_va: Option<u64>,
    pub pattern: String,
    pub original: String,
    pub simplified: String,
    pub verified: bool,
    pub test_vectors: usize,
}

/// An algebraically proven and test-vector verified opaque conditional branch.
#[derive(Clone, Debug)]
pub struct OpaqueBranch {
    pub block_id: usize,
    pub va: Option<u64>,
    pub condition: String,
    pub always_taken: bool,
    pub verified: bool,
}

/// Control-Flow Flattening (CFF) dispatcher summary.
#[derive(Clone, Debug)]
pub struct CffInfo {
    pub detected: bool,
    pub dispatcher_block: usize,
    pub dispatcher_va: Option<u64>,
    pub in_degree: usize,
    pub case_count: usize,
    pub confidence: String,
    pub notes: String,
}

/// A recovered stack-constructed or decrypted string.
#[derive(Clone, Debug)]
pub struct DecodedString {
    pub va: Option<u64>,
    pub method: String,
    pub text: String,
    pub confidence: String,
}

/// A resolved Win32 / NT / POSIX / libc API hash constant.
#[derive(Clone, Debug)]
pub struct ResolvedHash {
    pub inst_va: Option<u64>,
    pub hash_hex: String,
    pub algorithm: String,
    pub api_name: String,
}

/// Complete deobfuscation and defensive forensics report for one function.
#[derive(Clone, Debug)]
pub struct DeobfReport {
    pub function_name: String,
    pub function_va: u64,
    pub mba_rewrites: Vec<MbaRewrite>,
    pub opaque_branches: Vec<OpaqueBranch>,
    pub cff: Option<CffInfo>,
    pub decoded_strings: Vec<DecodedString>,
    pub resolved_hashes: Vec<ResolvedHash>,
    pub summary: String,
}

impl DeobfReport {
    /// Serializes the report as valid JSON via `fd_pipeline::JsonWriter`.
    pub fn to_json(&self) -> String {
        let mut w = JsonWriter::new();
        w.begin_object();
        w.str_field("function_name", &self.function_name);
        w.u64_field("function_va", self.function_va);

        w.array_field("mba_rewrites");
        for m in &self.mba_rewrites {
            w.begin_object();
            match m.inst_va {
                Some(va) => w.u64_field("inst_va", va),
                None => w.null_field("inst_va"),
            }
            w.str_field("pattern", &m.pattern);
            w.str_field("original", &m.original);
            w.str_field("simplified", &m.simplified);
            w.bool_field("verified", m.verified);
            w.u64_field("test_vectors", m.test_vectors as u64);
            w.end_object();
        }
        w.end_array();

        w.array_field("opaque_branches");
        for o in &self.opaque_branches {
            w.begin_object();
            w.u64_field("block_id", o.block_id as u64);
            match o.va {
                Some(va) => w.u64_field("va", va),
                None => w.null_field("va"),
            }
            w.str_field("condition", &o.condition);
            w.bool_field("always_taken", o.always_taken);
            w.bool_field("verified", o.verified);
            w.end_object();
        }
        w.end_array();

        match &self.cff {
            Some(c) => {
                w.object_field("cff");
                w.bool_field("detected", c.detected);
                w.u64_field("dispatcher_block", c.dispatcher_block as u64);
                match c.dispatcher_va {
                    Some(va) => w.u64_field("dispatcher_va", va),
                    None => w.null_field("dispatcher_va"),
                }
                w.u64_field("in_degree", c.in_degree as u64);
                w.u64_field("case_count", c.case_count as u64);
                w.str_field("confidence", &c.confidence);
                w.str_field("notes", &c.notes);
                w.end_object();
            }
            None => w.null_field("cff"),
        }

        w.array_field("decoded_strings");
        for s in &self.decoded_strings {
            w.begin_object();
            match s.va {
                Some(va) => w.u64_field("va", va),
                None => w.null_field("va"),
            }
            w.str_field("method", &s.method);
            w.str_field("text", &s.text);
            w.str_field("confidence", &s.confidence);
            w.end_object();
        }
        w.end_array();

        w.array_field("resolved_hashes");
        for h in &self.resolved_hashes {
            w.begin_object();
            match h.inst_va {
                Some(va) => w.u64_field("inst_va", va),
                None => w.null_field("inst_va"),
            }
            w.str_field("hash_hex", &h.hash_hex);
            w.str_field("algorithm", &h.algorithm);
            w.str_field("api_name", &h.api_name);
            w.end_object();
        }
        w.end_array();

        w.str_field("summary", &self.summary);
        w.end_object();
        w.finish()
    }

    /// Formats the report as concise human-readable text.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Deobfuscation report: {} ({:#x})", self.function_name, self.function_va);
        let _ = writeln!(out, "Summary: {}", self.summary);

        if !self.mba_rewrites.is_empty() {
            let _ = writeln!(out, "\nMBA Simplifications ({}):", self.mba_rewrites.len());
            for m in &self.mba_rewrites {
                let va = m.inst_va.map_or_else(|| "synthetic".to_string(), |v| format!("{v:#x}"));
                let ver = if m.verified {
                    format!("verified/{} vecs", m.test_vectors)
                } else {
                    "unverified".to_string()
                };
                let _ = writeln!(
                    out,
                    "  @ {va}: {}  [{} => {}] ({ver})",
                    m.pattern, m.original, m.simplified
                );
            }
        }

        if !self.opaque_branches.is_empty() {
            let _ = writeln!(out, "\nOpaque Predicates ({}):", self.opaque_branches.len());
            for o in &self.opaque_branches {
                let va = o.va.map_or_else(|| "synthetic".to_string(), |v| format!("{v:#x}"));
                let dir = if o.always_taken { "always-taken" } else { "never-taken" };
                let ver = if o.verified { "verified" } else { "unverified" };
                let _ = writeln!(
                    out,
                    "  b{} @ {va}: {} -> {dir} ({ver})",
                    o.block_id, o.condition
                );
            }
        }

        if let Some(c) = &self.cff {
            let va = c.dispatcher_va.map_or_else(|| "synthetic".to_string(), |v| format!("{v:#x}"));
            let _ = writeln!(out, "\nControl-Flow Flattening:");
            let _ = writeln!(
                out,
                "  dispatcher b{} @ {va}: in_degree={}, cases={}, confidence={}",
                c.dispatcher_block, c.in_degree, c.case_count, c.confidence
            );
            let _ = writeln!(out, "  notes: {}", c.notes);
        }

        if !self.decoded_strings.is_empty() {
            let _ = writeln!(out, "\nDecoded Strings ({}):", self.decoded_strings.len());
            for s in &self.decoded_strings {
                let va = s.va.map_or_else(|| "stack".to_string(), |v| format!("{v:#x}"));
                let _ = writeln!(
                    out,
                    "  @ {va} [{}] ({}): {:?}",
                    s.method, s.confidence, s.text
                );
            }
        }

        if !self.resolved_hashes.is_empty() {
            let _ = writeln!(out, "\nResolved API Hashes ({}):", self.resolved_hashes.len());
            for h in &self.resolved_hashes {
                let va = h.inst_va.map_or_else(|| "synthetic".to_string(), |v| format!("{v:#x}"));
                let _ = writeln!(
                    out,
                    "  @ {va}: {} -> {} ({})",
                    h.hash_hex, h.api_name, h.algorithm
                );
            }
        }

        out
    }
}

/// Runs the requested IR-level deobfuscation and forensics passes on function `id`.
///
/// Inspects BOTH `IrStage::Ssa` (before `fd-opt` folds trivial patterns) and `IrStage::Optimized`
/// (where stack spills and register extracts are cleaned up, exposing higher-level MBA/opaque/CFF
/// structure), merging and deduplicating all findings.
pub fn analyze_function(
    session: &Session,
    id: FuncId,
    worker: &mut Worker,
    opts: &DeobfOptions,
) -> Result<DeobfReport, String> {
    let function_name = session.plain_name(id);
    let function_va = session.program().function(id).entry().0;
    let image = session.image();
    let abi = session.abi();

    // Stage 1: IrStage::Ssa (before fd-opt folds trivial expressions)
    let (ssa_mba, ssa_opaque, ssa_cff, ssa_strings, ssa_hashes) = {
        let ssa_func = session.lift_ir(id, IrStage::Ssa, worker)?;
        run_passes(ssa_func, image, abi, opts)
    };

    // Stage 2: IrStage::Optimized (register/copy/extract simplification without stack promotion)
    let (opt_mba, opt_opaque, opt_cff, opt_strings, opt_hashes) = {
        let opt_func = session.lift_ir(id, IrStage::Optimized, worker)?;
        run_passes(opt_func, image, abi, opts)
    };

    // Stage 3: IrStage::Analyzed (stack-slot promotion turns -O0 local spills into SSA DAGs)
    let (ana_mba, ana_opaque, ana_cff, ana_strings, ana_hashes) = {
        let ana_func = session.lift_ir(id, IrStage::Analyzed, worker)?;
        run_passes(ana_func, image, abi, opts)
    };

    // Merge and deduplicate across Analyzed -> Optimized -> Ssa (cleanest SSA representation first).
    let mba_rewrites = merge_mba(merge_mba(ana_mba, opt_mba), ssa_mba);
    let opaque_branches = merge_opaque(merge_opaque(ana_opaque, opt_opaque), ssa_opaque);
    let cff = pick_best_cff(pick_best_cff(ana_cff, opt_cff), ssa_cff);
    let decoded_strings = merge_strings(merge_strings(opt_strings, ana_strings), ssa_strings);
    let resolved_hashes = merge_hashes(merge_hashes(opt_hashes, ana_hashes), ssa_hashes);

    let summary = build_summary(
        &mba_rewrites,
        &opaque_branches,
        cff.as_ref(),
        &decoded_strings,
        &resolved_hashes,
    );

    Ok(DeobfReport {
        function_name,
        function_va,
        mba_rewrites,
        opaque_branches,
        cff,
        decoded_strings,
        resolved_hashes,
        summary,
    })
}

fn run_passes(
    func: &fd_ir::Function,
    image: &fd_image::Image,
    abi: &fd_ir::AbiDesc,
    opts: &DeobfOptions,
) -> (
    Vec<MbaRewrite>,
    Vec<OpaqueBranch>,
    Option<CffInfo>,
    Vec<DecodedString>,
    Vec<ResolvedHash>,
) {
    let mba = if opts.mba_simplify {
        mba::detect_mba(func, opts.verify_equiv)
    } else {
        Vec::new()
    };
    let opaque = if opts.fold_opaque {
        opaque::detect_opaque_branches(func, opts.verify_equiv)
    } else {
        Vec::new()
    };
    let cff = if opts.detect_cff { cff::detect_cff(func) } else { None };
    let strings = if opts.emu_strings {
        strings::detect_strings(func, Some(image), Some(abi), opts.max_emu_steps)
    } else {
        Vec::new()
    };
    let hashes = if opts.resolve_hashes {
        hashes::resolve_hashes(func, Some(image))
    } else {
        Vec::new()
    };
    (mba, opaque, cff, strings, hashes)
}

fn merge_mba(primary: Vec<MbaRewrite>, secondary: Vec<MbaRewrite>) -> Vec<MbaRewrite> {
    let mut out = Vec::new();
    let mut seen_va: FxHashSet<(u64, String)> = FxHashSet::default();
    let mut seen_anon: FxHashSet<(String, String)> = FxHashSet::default();

    for m in primary.into_iter().chain(secondary) {
        let is_new = match m.inst_va {
            Some(va) => seen_va.insert((va, m.pattern.clone())),
            None => seen_anon.insert((m.pattern.clone(), m.simplified.clone())),
        };
        if is_new {
            out.push(m);
        }
    }
    out
}

fn merge_opaque(primary: Vec<OpaqueBranch>, secondary: Vec<OpaqueBranch>) -> Vec<OpaqueBranch> {
    let mut out = Vec::new();
    let mut seen_va: FxHashSet<u64> = FxHashSet::default();
    let mut seen_block: FxHashSet<(usize, bool)> = FxHashSet::default();

    for o in primary.into_iter().chain(secondary) {
        let is_new = match o.va {
            Some(va) => seen_va.insert(va),
            None => seen_block.insert((o.block_id, o.always_taken)),
        };
        if is_new {
            out.push(o);
        }
    }
    out
}

fn pick_best_cff(opt: Option<CffInfo>, ssa: Option<CffInfo>) -> Option<CffInfo> {
    let rank = |c: &CffInfo| -> (u8, usize, usize) {
        let conf = if c.confidence == "proven" { 2 } else { 1 };
        (conf, c.case_count, c.in_degree)
    };
    match (opt, ssa) {
        (Some(o), Some(s)) => {
            if rank(&o) >= rank(&s) {
                Some(o)
            } else {
                Some(s)
            }
        }
        (Some(o), None) => Some(o),
        (None, Some(s)) => Some(s),
        (None, None) => None,
    }
}

fn merge_strings(primary: Vec<DecodedString>, secondary: Vec<DecodedString>) -> Vec<DecodedString> {
    let mut out: Vec<DecodedString> = Vec::new();
    for s in primary.into_iter().chain(secondary) {
        if let Some(existing) = out.iter_mut().find(|e| e.text == s.text) {
            // Upgrade confidence or prefer named cipher over generic `ir-emu` if both found it.
            let better = (s.confidence == "proven" && existing.confidence != "proven")
                || (existing.method == "ir-emu" && s.method != "ir-emu");
            if better {
                *existing = s;
            }
        } else {
            out.push(s);
        }
    }
    out
}

fn merge_hashes(primary: Vec<ResolvedHash>, secondary: Vec<ResolvedHash>) -> Vec<ResolvedHash> {
    let mut out = Vec::new();
    let mut seen: FxHashSet<(String, String, String)> = FxHashSet::default();
    for h in primary.into_iter().chain(secondary) {
        if seen.insert((h.hash_hex.clone(), h.algorithm.clone(), h.api_name.clone())) {
            out.push(h);
        }
    }
    out
}

fn build_summary(
    mba: &[MbaRewrite],
    opaque: &[OpaqueBranch],
    cff: Option<&CffInfo>,
    strings: &[DecodedString],
    hashes: &[ResolvedHash],
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !mba.is_empty() {
        parts.push(format!("{} MBA rewrite(s)", mba.len()));
    }
    if !opaque.is_empty() {
        parts.push(format!("{} opaque predicate(s)", opaque.len()));
    }
    if let Some(c) = cff {
        parts.push(format!("CFF detected ({}, {} cases)", c.confidence, c.case_count));
    }
    if !strings.is_empty() {
        parts.push(format!("{} decoded string(s)", strings.len()));
    }
    if !hashes.is_empty() {
        parts.push(format!("{} resolved API hash(es)", hashes.len()));
    }
    if parts.is_empty() {
        "no obfuscation artifacts detected".to_string()
    } else {
        parts.join(", ")
    }
}
