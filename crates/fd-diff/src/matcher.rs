//! Multi-pass function matcher across two binaries (symbolled and stripped):
//! 1. Exact non-generic symbol name match.
//! 2. Exact normalized instruction hash match (and constant-agnostic shape hash match).
//! 3. Structural fingerprint similarity match via inverted indexes over strings, callees,
//!    immediate constants, CFG shape, and mnemonic histograms.

use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::features::FuncFeatures;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchKind {
    ExactName,
    ExactHash,
    Structural,
}

impl MatchKind {
    pub fn as_str(self) -> &'static str {
        match self {
            MatchKind::ExactName => "exact_name",
            MatchKind::ExactHash => "exact_hash",
            MatchKind::Structural => "structural",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MatchedPair {
    pub a_idx: usize,
    pub b_idx: usize,
    pub kind: MatchKind,
    pub confidence: f64,
}

#[derive(Clone, Debug, Default)]
pub struct MatchStats {
    pub by_exact_name: usize,
    pub by_exact_hash: usize,
    pub by_structural: usize,
}

#[derive(Clone, Debug)]
pub struct MatchOutput {
    pub pairs: Vec<MatchedPair>,
    pub unmatched_a: Vec<usize>,
    pub unmatched_b: Vec<usize>,
    pub stats: MatchStats,
}

struct MatchState {
    matched_a: Vec<bool>,
    matched_b: Vec<bool>,
    pairs: Vec<MatchedPair>,
    stats: MatchStats,
}

impl MatchState {
    fn new(na: usize, nb: usize) -> Self {
        Self {
            matched_a: vec![false; na],
            matched_b: vec![false; nb],
            pairs: Vec::with_capacity(na.min(nb)),
            stats: MatchStats::default(),
        }
    }

    fn commit(&mut self, ai: usize, bi: usize, kind: MatchKind, confidence: f64) {
        if self.matched_a[ai] || self.matched_b[bi] {
            return;
        }
        self.matched_a[ai] = true;
        self.matched_b[bi] = true;
        match kind {
            MatchKind::ExactName => self.stats.by_exact_name += 1,
            MatchKind::ExactHash => self.stats.by_exact_hash += 1,
            MatchKind::Structural => self.stats.by_structural += 1,
        }
        self.pairs.push(MatchedPair { a_idx: ai, b_idx: bi, kind, confidence });
    }
}

pub fn match_functions(a: &[FuncFeatures], b: &[FuncFeatures]) -> MatchOutput {
    let mut state = MatchState::new(a.len(), b.len());

    // ---- Pass 1: Exact non-generic symbol name match -------------------------------------------
    let mut names_a: FxHashMap<&str, Vec<usize>> = FxHashMap::default();
    let mut names_b: FxHashMap<&str, Vec<usize>> = FxHashMap::default();
    for (i, f) in a.iter().enumerate() {
        if let Some(key) = f.symbol_key.as_deref() {
            names_a.entry(key).or_default().push(i);
        }
    }
    for (j, f) in b.iter().enumerate() {
        if let Some(key) = f.symbol_key.as_deref() {
            names_b.entry(key).or_default().push(j);
        }
    }
    let mut sorted_names: Vec<&str> = names_a.keys().copied().collect();
    sorted_names.sort_unstable();
    for name in sorted_names {
        let Some(bs) = names_b.get(name) else { continue };
        let as_ = &names_a[name];
        if as_.len() == 1 && bs.len() == 1 {
            state.commit(as_[0], bs[0], MatchKind::ExactName, 1.0);
        } else {
            // Multiple static/overloaded functions share the same symbol name: pair by hash/similarity.
            let mut scored = Vec::new();
            for &ai in as_ {
                for &bi in bs {
                    let s = if a[ai].exact_norm_hash == b[bi].exact_norm_hash {
                        1.0
                    } else {
                        structural_similarity(&a[ai], &b[bi]).0
                    };
                    scored.push((s, ai, bi));
                }
            }
            scored
                .sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)).then_with(|| x.2.cmp(&y.2)));
            for (s, ai, bi) in scored {
                state.commit(ai, bi, MatchKind::ExactName, s.max(0.8));
            }
        }
    }

    // ---- Pass 2: Exact normalized instruction hash match ---------------------------------------
    type HashKey = (u64, usize, usize, u32);
    let mut hash_a: FxHashMap<HashKey, Vec<usize>> = FxHashMap::default();
    let mut hash_b: FxHashMap<HashKey, Vec<usize>> = FxHashMap::default();
    for (i, f) in a.iter().enumerate() {
        if !state.matched_a[i] && f.instructions > 0 {
            hash_a.entry((f.exact_norm_hash, f.basic_blocks, f.edges, f.instructions)).or_default().push(i);
        }
    }
    for (j, f) in b.iter().enumerate() {
        if !state.matched_b[j] && f.instructions > 0 {
            hash_b.entry((f.exact_norm_hash, f.basic_blocks, f.edges, f.instructions)).or_default().push(j);
        }
    }
    let mut hash_keys: Vec<HashKey> = hash_a.keys().copied().collect();
    hash_keys.sort_unstable();
    for key in hash_keys {
        let Some(bs) = hash_b.get(&key) else { continue };
        let as_ = &hash_a[&key];
        if as_.len() == 1 && bs.len() == 1 {
            state.commit(as_[0], bs[0], MatchKind::ExactHash, 1.0);
        } else if key.3 >= 3 {
            // Identical multi-instruction functions (e.g. duplicated templates/stubs): pair deterministically.
            for (&ai, &bi) in as_.iter().zip(bs.iter()) {
                state.commit(ai, bi, MatchKind::ExactHash, 0.98);
            }
        }
    }

    // ---- Pass 2b: Unique shape hash match (ignores immediates/displacements) -------------------
    // Catches constant-only patches in completely stripped binaries with high precision.
    let mut shape_a: FxHashMap<HashKey, Vec<usize>> = FxHashMap::default();
    let mut shape_b: FxHashMap<HashKey, Vec<usize>> = FxHashMap::default();
    for (i, f) in a.iter().enumerate() {
        if !state.matched_a[i] && f.instructions >= 4 {
            shape_a.entry((f.shape_hash, f.basic_blocks, f.edges, f.instructions)).or_default().push(i);
        }
    }
    for (j, f) in b.iter().enumerate() {
        if !state.matched_b[j] && f.instructions >= 4 {
            shape_b.entry((f.shape_hash, f.basic_blocks, f.edges, f.instructions)).or_default().push(j);
        }
    }
    let mut shape_keys: Vec<HashKey> = shape_a.keys().copied().collect();
    shape_keys.sort_unstable();
    for key in shape_keys {
        let Some(bs) = shape_b.get(&key) else { continue };
        let as_ = &shape_a[&key];
        if as_.len() == 1 && bs.len() == 1 {
            state.commit(as_[0], bs[0], MatchKind::Structural, 0.95);
        }
    }

    // ---- Pass 3: Structural fingerprint similarity match via inverted indexes ------------------
    let rem_a: Vec<usize> = (0..a.len()).filter(|&i| !state.matched_a[i]).collect();
    let rem_b: Vec<usize> = (0..b.len()).filter(|&j| !state.matched_b[j]).collect();

    if !rem_a.is_empty() && !rem_b.is_empty() {
        let mut by_string: FxHashMap<&str, Vec<usize>> = FxHashMap::default();
        let mut by_callee: FxHashMap<&str, Vec<usize>> = FxHashMap::default();
        let mut by_imm: FxHashMap<u64, Vec<usize>> = FxHashMap::default();
        let mut by_cfg: FxHashMap<(usize, usize), Vec<usize>> = FxHashMap::default();

        for &bi in &rem_b {
            let fb = &b[bi];
            for s in &fb.strings {
                by_string.entry(s.as_str()).or_default().push(bi);
            }
            for c in fb.callees.keys() {
                by_callee.entry(c.as_str()).or_default().push(bi);
            }
            for &imm in &fb.immediates {
                if imm >= 0x10 {
                    by_imm.entry(imm).or_default().push(bi);
                }
            }
            by_cfg.entry((fb.basic_blocks, fb.edges)).or_default().push(bi);
        }

        let small_problem = rem_a.len() * rem_b.len() <= 200_000;
        let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
        let mut seen_b: FxHashSet<usize> = FxHashSet::default();

        for &ai in &rem_a {
            let fa = &a[ai];
            seen_b.clear();
            if small_problem {
                for &bi in &rem_b {
                    seen_b.insert(bi);
                }
            } else {
                for s in &fa.strings {
                    if let Some(list) = by_string.get(s.as_str())
                        && list.len() <= 32
                    {
                        seen_b.extend(list.iter().copied());
                    }
                }
                for c in fa.callees.keys() {
                    if let Some(list) = by_callee.get(c.as_str())
                        && list.len() <= 64
                    {
                        seen_b.extend(list.iter().copied());
                    }
                }
                for &imm in &fa.immediates {
                    if imm >= 0x10
                        && let Some(list) = by_imm.get(&imm)
                        && list.len() <= 32
                    {
                        seen_b.extend(list.iter().copied());
                    }
                }
                for db in -1isize..=1 {
                    for de in -1isize..=1 {
                        let key =
                            (fa.basic_blocks.saturating_add_signed(db), fa.edges.saturating_add_signed(de));
                        if let Some(list) = by_cfg.get(&key)
                            && list.len() <= 48
                        {
                            seen_b.extend(list.iter().copied());
                        }
                    }
                }
            }

            let mut best_for_a: Vec<(f64, usize)> = Vec::new();
            for &bi in &seen_b {
                let fb = &b[bi];
                // Quick size ratio rejection to avoid absurd matches.
                let min_ins = fa.instructions.min(fb.instructions).max(1) as f64;
                let max_ins = fa.instructions.max(fb.instructions).max(1) as f64;
                if min_ins / max_ins < 0.25 {
                    continue;
                }
                let (score, has_semantic_anchor) = structural_similarity(fa, fb);
                let threshold = if has_semantic_anchor { 0.58 } else { 0.78 };
                if score >= threshold && (has_semantic_anchor || fa.instructions >= 5) {
                    best_for_a.push((score, bi));
                }
            }
            best_for_a.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
            for (score, bi) in best_for_a.into_iter().take(4) {
                candidates.push((score, ai, bi));
            }
        }

        candidates
            .sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)).then_with(|| x.2.cmp(&y.2)));
        for (score, ai, bi) in candidates {
            state.commit(ai, bi, MatchKind::Structural, score);
        }
    }

    state.pairs.sort_by_key(|p| (a[p.a_idx].entry, b[p.b_idx].entry));
    let unmatched_a = (0..a.len()).filter(|&i| !state.matched_a[i]).collect();
    let unmatched_b = (0..b.len()).filter(|&j| !state.matched_b[j]).collect();

    MatchOutput { pairs: state.pairs, unmatched_a, unmatched_b, stats: state.stats }
}

/// Computes weighted structural similarity in `[0.0, 1.0]` and whether any strong semantic anchor
/// (shared string, shared named callee, or shared non-trivial constant >= 0x10) overlapped.
pub fn structural_similarity(a: &FuncFeatures, b: &FuncFeatures) -> (f64, bool) {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut has_anchor = false;

    // 1. Referenced strings set Jaccard (strongest semantic anchor when present).
    if !a.strings.is_empty() || !b.strings.is_empty() {
        let (j, inter) = set_jaccard(&a.strings, &b.strings);
        if inter > 0 {
            has_anchor = true;
        }
        num += 0.30 * j;
        den += 0.30;
    }

    // 2. Named callees multiset Jaccard.
    if !a.callees.is_empty() || !b.callees.is_empty() {
        let (j, inter) = multiset_jaccard(&a.callees, &b.callees);
        if inter > 0 {
            has_anchor = true;
        }
        num += 0.25 * j;
        den += 0.25;
    }

    // 3. Immediate constants set Jaccard.
    if !a.immediates.is_empty() || !b.immediates.is_empty() {
        let (j, inter) = set_jaccard(&a.immediates, &b.immediates);
        if inter > 0 && a.immediates.intersection(&b.immediates).any(|&v| v >= 0x10) {
            has_anchor = true;
        }
        num += 0.15 * j;
        den += 0.15;
    }

    // 4. CFG similarity (basic blocks, edges, instruction count).
    let bb_sim = ratio_sim(a.basic_blocks as u64, b.basic_blocks as u64);
    let edge_sim = ratio_sim(a.edges as u64, b.edges as u64);
    let ins_sim = ratio_sim(u64::from(a.instructions), u64::from(b.instructions));
    let cfg_sim = (bb_sim + edge_sim + ins_sim) / 3.0;
    num += 0.15 * cfg_sim;
    den += 0.15;

    // 5. Mnemonic histogram multiset Jaccard.
    if !a.opcode_hist.is_empty() || !b.opcode_hist.is_empty() {
        let (j, _) = multiset_jaccard(&a.opcode_hist, &b.opcode_hist);
        num += 0.15 * j;
        den += 0.15;
    }

    let score = if den > 0.0 { num / den } else { 0.0 };
    (score, has_anchor)
}

fn ratio_sim(x: u64, y: u64) -> f64 {
    let max = x.max(y);
    if max == 0 { 1.0 } else { x.min(y) as f64 / max as f64 }
}

fn set_jaccard<T: Ord>(a: &BTreeSet<T>, b: &BTreeSet<T>) -> (f64, usize) {
    let inter = a.intersection(b).count();
    let union = a.len() + b.len() - inter;
    let score = if union == 0 { 1.0 } else { inter as f64 / union as f64 };
    (score, inter)
}

fn multiset_jaccard<K: Ord>(a: &BTreeMap<K, u32>, b: &BTreeMap<K, u32>) -> (f64, u64) {
    let mut inter = 0u64;
    let mut union = 0u64;
    for (k, &ca) in a {
        let cb = b.get(k).copied().unwrap_or(0);
        inter += u64::from(ca.min(cb));
        union += u64::from(ca.max(cb));
    }
    for (k, &cb) in b {
        if !a.contains_key(k) {
            union += u64::from(cb);
        }
    }
    let score = if union == 0 { 1.0 } else { inter as f64 / union as f64 };
    (score, inter)
}
