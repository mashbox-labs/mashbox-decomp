//! Bounded string decryptor, stack-string reconstructor, and sandboxed IR string emulator.
//!
//! 1. Reconstructs stack-constructed strings from contiguous immediate `Store` sequences.
//! 2. Detects loop-based XOR / ADD / SUB / ROL / ROR byte transforms over rodata/data blobs
//!    and stack buffers, executing the exact transform within `max_emu_steps`.
//! 3. Runs a strictly bounded `fd_ir::Interp` sandbox (`<= max_emu_steps`) for multi-step or
//!    position-dependent decryptors when image data is available.

use fd_image::{Bytes, Image, SectionKind};
use fd_ir::{
    AbiDesc, Block, Cfg, DomTree, Function, HashOracle, Inst, Interp, Memory, Op, RegId, RegState, Trace,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::DecodedString;
use crate::eval_dag::{as_const, inst_va_opt, mask_for_bits, peel_identity, same_value};

const MAX_BLOB_LEN: usize = 512;
const MIN_STRING_LEN: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ByteTransform {
    Xor(u8),
    Add(u8),
    Sub(u8),
    Rol(u8),
    Ror(u8),
}

impl ByteTransform {
    #[inline]
    fn apply(self, b: u8) -> u8 {
        match self {
            ByteTransform::Xor(k) => b ^ k,
            ByteTransform::Add(k) => b.wrapping_add(k),
            ByteTransform::Sub(k) => b.wrapping_sub(k),
            ByteTransform::Rol(k) => b.rotate_left(u32::from(k)),
            ByteTransform::Ror(k) => b.rotate_right(u32::from(k)),
        }
    }

    fn method_name(self, stack_prefix: bool) -> String {
        let p = if stack_prefix { "stack-" } else { "" };
        match self {
            ByteTransform::Xor(k) => format!("{p}xor(0x{k:02x})"),
            ByteTransform::Add(k) => format!("{p}add({k})"),
            ByteTransform::Sub(k) => format!("{p}sub({k})"),
            ByteTransform::Rol(k) => format!("{p}rol({k})"),
            ByteTransform::Ror(k) => format!("{p}ror({k})"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AddrBase {
    Reg(RegId),
    Inst(Inst),
}

/// Runs stack-string reconstruction, loop-based rodata/stack blob decryption, and bounded IR
/// emulation on `func`.
pub fn detect_strings(
    func: &Function,
    image: Option<&Image>,
    abi: Option<&AbiDesc>,
    max_emu_steps: u64,
) -> Vec<DecodedString> {
    let mut out = Vec::new();
    let mut seen_texts: FxHashSet<String> = FxHashSet::default();
    let mut steps_used: u64 = 0;

    // 1. Collect stack-stored byte runs (both plaintext stack strings and potential encrypted buffers).
    let (plain_stack, encrypted_stack_runs) = collect_stack_runs(func);
    for ds in plain_stack {
        if seen_texts.insert(ds.text.clone()) {
            out.push(ds);
        }
    }

    // 2. Discover byte transforms (XOR / ADD / SUB / ROL / ROR) in the IR, preferring loops.
    let mut cfg = Cfg::new();
    cfg.compute(func);
    let mut dom = DomTree::new();
    dom.compute(func, &cfg);
    let loop_blocks = collect_loop_blocks(func, &cfg, &dom);
    let transforms = discover_byte_transforms(func, &cfg, &loop_blocks, image);
    let length_hints = collect_loop_length_hints(func, &loop_blocks);

    // 2a. Apply discovered transforms to encrypted stack buffers.
    for &(va, ref raw_bytes) in &encrypted_stack_runs {
        for &(tr, _) in &transforms {
            if steps_used >= max_emu_steps {
                break;
            }
            if let Some(text) = apply_transform_bounded(raw_bytes, tr, None, &mut steps_used, max_emu_steps)
                && seen_texts.insert(text.clone())
            {
                out.push(DecodedString {
                    va,
                    method: tr.method_name(true),
                    text,
                    confidence: "proven".to_string(),
                });
            }
        }
    }

    // 2b. Decrypt rodata/data blobs referenced by the function.
    if let Some(img) = image {
        let mut linked_pairs: Vec<(u64, ByteTransform, bool)> = Vec::new();
        let mut seen_pairs: FxHashSet<(u64, ByteTransform)> = FxHashSet::default();

        // Direct links first (`confidence = "proven"`).
        for &(tr, maybe_va) in &transforms {
            if let Some(va) = maybe_va
                && is_readable_data_va(img, va)
                && seen_pairs.insert((va, tr))
            {
                linked_pairs.push((va, tr, true));
            }
        }

        // Secondary: pair other referenced rodata/data addresses with discovered loop transforms.
        let ref_vas = collect_referenced_data_vas(func, img);
        let unique_transforms: Vec<ByteTransform> = {
            let mut set = FxHashSet::default();
            transforms
                .iter()
                .map(|&(t, _)| t)
                .filter(|t| set.insert(*t))
                .collect()
        };
        for &va in &ref_vas {
            for &tr in &unique_transforms {
                if seen_pairs.insert((va, tr)) {
                    linked_pairs.push((va, tr, false));
                }
            }
        }

        for (va, tr, directly_linked) in linked_pairs {
            if steps_used >= max_emu_steps {
                break;
            }
            let Some(raw) = read_data_blob(img, va, MAX_BLOB_LEN) else {
                continue;
            };
            if raw.len() < MIN_STRING_LEN {
                continue;
            }
            // If not directly linked to the transform's Load, do not mutate an already-plaintext string.
            if !directly_linked && raw_starts_with_clean_ascii(&raw) {
                continue;
            }

            let sym_len = img
                .symbol_at(va)
                .map(|s| s.size as usize)
                .filter(|&sz| (MIN_STRING_LEN..=MAX_BLOB_LEN).contains(&sz));

            // Try explicit symbol size or loop length hints first, then general prefix/NUL scan.
            let mut decoded: Option<String> = None;
            if let Some(sz) = sym_len {
                let slice = &raw[..sz.min(raw.len())];
                decoded = apply_transform_bounded(slice, tr, Some(slice.len()), &mut steps_used, max_emu_steps);
            }
            if decoded.is_none() {
                for &hint in &length_hints {
                    if steps_used >= max_emu_steps {
                        break;
                    }
                    if hint <= raw.len() {
                        decoded = apply_transform_bounded(
                            &raw[..hint],
                            tr,
                            Some(hint),
                            &mut steps_used,
                            max_emu_steps,
                        );
                        if decoded.is_some() {
                            break;
                        }
                    }
                }
            }
            if decoded.is_none() && steps_used < max_emu_steps {
                decoded = apply_transform_bounded(&raw, tr, None, &mut steps_used, max_emu_steps);
            }

            if let Some(text) = decoded
                && seen_texts.insert(text.clone())
            {
                out.push(DecodedString {
                    va: Some(va),
                    method: tr.method_name(false),
                    text,
                    confidence: if directly_linked { "proven" } else { "likely" }.to_string(),
                });
            }
        }

        // 3. Bounded IR emulation fallback for complex/rolling decryptors.
        let emu_budget = max_emu_steps.saturating_sub(steps_used);
        if emu_budget >= 32 && !loop_blocks.is_empty() && (!ref_vas.is_empty() || !encrypted_stack_runs.is_empty()) {
            for ds in emulate_function_for_strings(func, img, abi, &ref_vas, emu_budget) {
                if seen_texts.insert(ds.text.clone()) {
                    out.push(ds);
                }
            }
        }
    }

    out
}

/// Canonicalizes `addr` into `(AddrBase, signed_byte_offset)` for stack-store clustering.
fn canonical_addr(func: &Function, inst: Inst, depth: u8) -> Option<(AddrBase, i64)> {
    let p = peel_identity(func, inst);
    if depth == 0 {
        return Some((AddrBase::Inst(p), 0));
    }
    let data = func.inst(p);
    let args = func.args(p);
    match data.op {
        Op::EntryReg => Some((AddrBase::Reg(data.reg()), 0)),
        Op::Add => {
            if let Some(c) = as_const(func, args[1]) {
                let (base, off) = canonical_addr(func, args[0], depth - 1)?;
                Some((base, off.wrapping_add(c as i64)))
            } else if let Some(c) = as_const(func, args[0]) {
                let (base, off) = canonical_addr(func, args[1], depth - 1)?;
                Some((base, off.wrapping_add(c as i64)))
            } else {
                Some((AddrBase::Inst(p), 0))
            }
        }
        Op::Sub => {
            if let Some(c) = as_const(func, args[1]) {
                let (base, off) = canonical_addr(func, args[0], depth - 1)?;
                Some((base, off.wrapping_sub(c as i64)))
            } else {
                Some((AddrBase::Inst(p), 0))
            }
        }
        Op::Const => None, // Global address, not a stack slot.
        _ => Some((AddrBase::Inst(p), 0)),
    }
}

/// Reconstructs contiguous stack-stored byte sequences from immediate `Store` instructions.
fn collect_stack_runs(func: &Function) -> (Vec<DecodedString>, Vec<(Option<u64>, Vec<u8>)>) {
    let mut by_base: FxHashMap<AddrBase, FxHashMap<i64, (u8, Option<u64>)>> = FxHashMap::default();

    for block in func.blocks() {
        for inst in func.block_insts(block) {
            if func.op(inst) != Op::Store {
                continue;
            }
            let args = func.args(inst);
            let (addr, val) = (args[0], peel_identity(func, args[1]));
            let Some(imm) = as_const(func, val) else {
                continue;
            };
            let Some(nbytes) = func.ty(val).bytes() else {
                continue;
            };
            if !matches!(nbytes, 1 | 2 | 4 | 8) {
                continue;
            }
            let Some((base, off)) = canonical_addr(func, addr, 12) else {
                continue;
            };
            let va = inst_va_opt(func, inst);
            let bytes = imm.to_le_bytes();
            let slots = by_base.entry(base).or_default();
            for (i, &b) in bytes.iter().take(nbytes as usize).enumerate() {
                slots.insert(off.wrapping_add(i as i64), (b, va));
            }
        }
    }

    let mut plain = Vec::new();
    let mut encrypted = Vec::new();

    for (_base, slots) in by_base {
        let mut entries: Vec<(i64, u8, Option<u64>)> =
            slots.into_iter().map(|(off, (b, va))| (off, b, va)).collect();
        entries.sort_unstable_by_key(|&(off, _, _)| off);

        let mut i = 0;
        while i < entries.len() {
            let mut j = i + 1;
            while j < entries.len() && entries[j].0 == entries[j - 1].0.wrapping_add(1) {
                j += 1;
            }
            let run = &entries[i..j];
            if run.len() >= MIN_STRING_LEN {
                let first_va = run[0].2;
                let mut found_plain = false;
                // Split on NUL bytes to extract clean plaintext stack strings.
                let mut start = 0usize;
                while start < run.len() {
                    while start < run.len() && run[start].1 == 0 {
                        start += 1;
                    }
                    let mut end = start;
                    while end < run.len() && run[end].1 != 0 {
                        end += 1;
                    }
                    if end - start >= MIN_STRING_LEN {
                        let raw: Vec<u8> = run[start..end].iter().map(|x| x.1).collect();
                        if let Some(text) = validate_clean_ascii(&raw) {
                            found_plain = true;
                            plain.push(DecodedString {
                                va: run[start].2.or(first_va),
                                method: "stack-string".to_string(),
                                text,
                                confidence: "proven".to_string(),
                            });
                        }
                    }
                    start = end + 1;
                }
                if !found_plain {
                    let raw: Vec<u8> = run.iter().map(|x| x.1).collect();
                    encrypted.push((first_va, raw));
                }
            }
            i = j;
        }
    }

    (plain, encrypted)
}

/// Identifies all blocks belonging to natural loops via dominator back-edges.
fn collect_loop_blocks(func: &Function, cfg: &Cfg, dom: &DomTree) -> FxHashSet<Block> {
    let mut loops = FxHashSet::default();
    for &header in cfg.rpo() {
        for &pred in cfg.preds(header) {
            if !dom.dominates(header, pred, cfg) {
                continue;
            }
            loops.insert(header);
            let mut stack = vec![pred];
            while let Some(b) = stack.pop() {
                if loops.insert(b) {
                    for &p in cfg.preds(b) {
                        if dom.dominates(header, p, cfg) {
                            stack.push(p);
                        }
                    }
                }
            }
        }
    }
    let _ = func;
    loops
}

/// Discovers byte-level XOR/ADD/SUB/ROL/ROR transforms on loaded data in `func`.
fn discover_byte_transforms(
    func: &Function,
    cfg: &Cfg,
    loop_blocks: &FxHashSet<Block>,
    image: Option<&Image>,
) -> Vec<(ByteTransform, Option<u64>)> {
    let mut out: Vec<(ByteTransform, Option<u64>)> = Vec::new();
    let mut seen: FxHashSet<(ByteTransform, Option<u64>)> = FxHashSet::default();

    // Visit loop blocks first so loop transforms take priority, then non-loop blocks (unrolled loops).
    let mut ordered_blocks: Vec<Block> = func.blocks().filter(|b| loop_blocks.contains(b)).collect();
    ordered_blocks.extend(func.blocks().filter(|b| !loop_blocks.contains(b)));

    for block in ordered_blocks {
        let in_loop = loop_blocks.contains(&block);
        for inst in func.block_insts(block) {
            let data = func.inst(inst);
            if !data.lane().is_scalar() || data.ty.bits() > 64 {
                continue;
            }
            let args = func.args(inst);
            match data.op {
                Op::Xor => {
                    for (val_arg, key_arg) in [(args[0], args[1]), (args[1], args[0])] {
                        let Some(k_raw) = as_const(func, key_arg) else {
                            continue;
                        };
                        let Some(k) = extract_byte_key(k_raw, data.ty.bits()) else {
                            continue;
                        };
                        if let Some(load_inst) = find_source_load(func, val_arg, 6) {
                            let base_va = trace_load_base_va(func, cfg, load_inst, image, 6);
                            let pair = (ByteTransform::Xor(k), base_va);
                            if seen.insert(pair) {
                                out.push(pair);
                            }
                        } else if in_loop && data.ty.bits() <= 32 {
                            // Still record loop-body byte XOR even if the load came via a block param.
                            let pair = (ByteTransform::Xor(k), None);
                            if seen.insert(pair) {
                                out.push(pair);
                            }
                        }
                    }
                }
                Op::Add => {
                    for (val_arg, key_arg) in [(args[0], args[1]), (args[1], args[0])] {
                        let Some(k_raw) = as_const(func, key_arg) else {
                            continue;
                        };
                        let k = (k_raw & 0xff) as u8;
                        if k == 0 || k_raw > 0xff {
                            continue;
                        }
                        if let Some(load_inst) = find_source_load(func, val_arg, 4)
                            && is_byte_load(func, load_inst)
                        {
                            let base_va = trace_load_base_va(func, cfg, load_inst, image, 6);
                            let pair = (ByteTransform::Add(k), base_va);
                            if seen.insert(pair) {
                                out.push(pair);
                            }
                        }
                    }
                }
                Op::Sub => {
                    let Some(k_raw) = as_const(func, args[1]) else {
                        continue;
                    };
                    let k = (k_raw & 0xff) as u8;
                    if k == 0 || k_raw > 0xff {
                        continue;
                    }
                    if let Some(load_inst) = find_source_load(func, args[0], 4)
                        && is_byte_load(func, load_inst)
                    {
                        let base_va = trace_load_base_va(func, cfg, load_inst, image, 6);
                        let pair = (ByteTransform::Sub(k), base_va);
                        if seen.insert(pair) {
                            out.push(pair);
                        }
                    }
                }
                Op::Rol | Op::Ror => {
                    let Some(k_raw) = as_const(func, args[1]) else {
                        continue;
                    };
                    let k = (k_raw % 8) as u8;
                    if k == 0 {
                        continue;
                    }
                    if let Some(load_inst) = find_source_load(func, args[0], 4)
                        && is_byte_load(func, load_inst)
                    {
                        let base_va = trace_load_base_va(func, cfg, load_inst, image, 6);
                        let tr = if data.op == Op::Rol {
                            ByteTransform::Rol(k)
                        } else {
                            ByteTransform::Ror(k)
                        };
                        let pair = (tr, base_va);
                        if seen.insert(pair) {
                            out.push(pair);
                        }
                    }
                }
                Op::Or => {
                    // Recognize C shift-or byte rotate idiom: `(b << k) | (b >> (8 - k))`.
                    if let Some((tr, src)) = match_byte_rotate_idiom(func, args[0], args[1])
                        && let Some(load_inst) = find_source_load(func, src, 4)
                        && is_byte_load(func, load_inst)
                    {
                        let base_va = trace_load_base_va(func, cfg, load_inst, image, 6);
                        let pair = (tr, base_va);
                        if seen.insert(pair) {
                            out.push(pair);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    out
}

fn extract_byte_key(val: u64, bits: u32) -> Option<u8> {
    let m = mask_for_bits(bits);
    let v = val & m;
    if v == 0 || v == m {
        return None;
    }
    if v <= 0xff {
        return Some(v as u8);
    }
    // Check if `v` is a splatted/repeated byte (e.g. 0x5a5a5a5a from vectorized/word XOR).
    let b = (v & 0xff) as u8;
    if b == 0 {
        return None;
    }
    let nbytes = (bits / 8).clamp(1, 8);
    let mut splat = 0u64;
    for i in 0..nbytes {
        splat |= u64::from(b) << (i * 8);
    }
    if v == (splat & m) { Some(b) } else { None }
}

fn match_byte_rotate_idiom(func: &Function, a: Inst, b: Inst) -> Option<(ByteTransform, Inst)> {
    for (left, right) in [(a, b), (b, a)] {
        let l = peel_identity(func, left);
        let r = peel_identity(func, right);
        if func.op(l) == Op::Shl && func.op(r) == Op::LShr {
            let la = func.args(l);
            let ra = func.args(r);
            if let (Some(k1), Some(k2)) = (as_const(func, la[1]), as_const(func, ra[1]))
                && k1 >= 1
                && k1 <= 7
                && k1 + k2 == 8
                && same_value(func, la[0], ra[0])
            {
                return Some((ByteTransform::Rol(k1 as u8), la[0]));
            }
        }
    }
    None
}

fn is_byte_load(func: &Function, load_inst: Inst) -> bool {
    func.ty(load_inst).bits() == 8
}

/// Traces `inst` back through scalar casts/masks to a `Load` instruction.
fn find_source_load(func: &Function, inst: Inst, depth: u8) -> Option<Inst> {
    let p = peel_identity(func, inst);
    if func.op(p) == Op::Load {
        return Some(p);
    }
    if depth == 0 {
        return None;
    }
    let data = func.inst(p);
    let args = func.args(p);
    match data.op {
        Op::ZExt | Op::SExt | Op::Trunc | Op::Extract => find_source_load(func, args[0], depth - 1),
        Op::And => {
            if as_const(func, args[1]) == Some(0xff) {
                find_source_load(func, args[0], depth - 1)
            } else if as_const(func, args[0]) == Some(0xff) {
                find_source_load(func, args[1], depth - 1)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Traces a `Load`'s address expression back to a constant data VA in `image` (if statically known).
fn trace_load_base_va(
    func: &Function,
    cfg: &Cfg,
    load_inst: Inst,
    image: Option<&Image>,
    depth: u8,
) -> Option<u64> {
    let addr = func.args(load_inst)[0];
    trace_addr_const_va(func, cfg, addr, image, depth)
}

fn trace_addr_const_va(
    func: &Function,
    cfg: &Cfg,
    inst: Inst,
    image: Option<&Image>,
    depth: u8,
) -> Option<u64> {
    let p = peel_identity(func, inst);
    if let Some(va) = as_const(func, p) {
        if image.is_none_or(|img| is_readable_data_va(img, va)) {
            return Some(va);
        }
        return None;
    }
    if depth == 0 {
        return None;
    }
    let data = func.inst(p);
    let args = func.args(p);
    match data.op {
        Op::Add => trace_addr_const_va(func, cfg, args[0], image, depth - 1)
            .or_else(|| trace_addr_const_va(func, cfg, args[1], image, depth - 1)),
        Op::Sub => trace_addr_const_va(func, cfg, args[0], image, depth - 1),
        Op::Load => {
            // Handle pointer loaded from GOT / static pointer slot.
            let ptr_va = as_const(func, peel_identity(func, args[0]))?;
            let target = image?.read_pointer(ptr_va)?;
            is_readable_data_va(image?, target).then_some(target)
        }
        Op::Param => {
            // Check incoming edges to the param's block for a constant initial pointer.
            let block = func.inst_block(p)?;
            let param_idx = func.block_params(block).position(|bp| bp == p)?;
            for &edge in cfg.pred_edges(block) {
                if let Some(&arg) = func.edge_args(edge).get(param_idx)
                    && let Some(va) = trace_addr_const_va(func, cfg, arg, image, depth - 1)
                {
                    return Some(va);
                }
            }
            None
        }
        _ => None,
    }
}

/// Collects constant loop bounds (6..=512) from comparisons inside loop blocks.
fn collect_loop_length_hints(func: &Function, loop_blocks: &FxHashSet<Block>) -> Vec<usize> {
    let mut hints = Vec::new();
    let mut seen = FxHashSet::default();
    for &block in loop_blocks {
        for inst in func.block_insts(block) {
            if func.op(inst) != Op::ICmp {
                continue;
            }
            let args = func.args(inst);
            for &arg in args {
                if let Some(c) = as_const(func, arg) {
                    let n = c as usize;
                    if (MIN_STRING_LEN..=MAX_BLOB_LEN).contains(&n) && seen.insert(n) {
                        hints.push(n);
                    }
                }
            }
        }
    }
    hints.sort_unstable();
    hints
}

fn is_readable_data_va(image: &Image, va: u64) -> bool {
    if va < 0x1000 {
        return false;
    }
    if let Some(sec) = image.section_at(va) {
        return matches!(sec.kind, SectionKind::ReadOnlyData | SectionKind::Data) && sec.perm.readable();
    }
    image
        .mapping_at(va)
        .is_some_and(|m| m.perm.readable() && !m.perm.executable())
}

fn collect_referenced_data_vas(func: &Function, image: &Image) -> Vec<u64> {
    let mut out = Vec::new();
    let mut seen = FxHashSet::default();
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            if func.op(inst) == Op::Const {
                let va = func.inst(inst).imm();
                if is_readable_data_va(image, va) && seen.insert(va) {
                    out.push(va);
                }
            }
        }
    }
    out
}

fn read_data_blob(image: &Image, va: u64, max_len: usize) -> Option<Vec<u8>> {
    match image.bytes_at(va, max_len as u64) {
        Bytes::Mapped(s) | Bytes::MappedThenZero(s) if !s.is_empty() => Some(s.to_vec()),
        _ => {
            // Fall back to reading byte-by-byte up to mapping boundary.
            let slice = image.bytes_from(va)?;
            let take = slice.len().min(max_len);
            if take == 0 { None } else { Some(slice[..take].to_vec()) }
        }
    }
}

fn raw_starts_with_clean_ascii(raw: &[u8]) -> bool {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    validate_clean_ascii(&raw[..end]).is_some()
}

/// Applies `tr` to `raw` in a bounded loop (`steps_used < max_steps`) and validates the resulting ASCII.
fn apply_transform_bounded(
    raw: &[u8],
    tr: ByteTransform,
    exact_len: Option<usize>,
    steps_used: &mut u64,
    max_steps: u64,
) -> Option<String> {
    let limit = raw.len().min(MAX_BLOB_LEN);
    let mut decoded = Vec::with_capacity(limit);

    for &b in &raw[..limit] {
        if *steps_used >= max_steps {
            break;
        }
        *steps_used += 1;
        let d = tr.apply(b);
        if d == 0 {
            if decoded.len() >= MIN_STRING_LEN {
                break;
            }
            // Early NUL means not a valid decoded string from offset 0.
            return None;
        }
        if exact_len.is_none() && !is_allowed_string_byte(d) {
            // Stop at the first non-ASCII byte when scanning an unframed blob.
            break;
        }
        decoded.push(d);
    }

    if let Some(want) = exact_len {
        // Trim trailing NULs if any were excluded; verify every byte in the framed length was clean.
        if decoded.len() + 1 < want && decoded.len() < MIN_STRING_LEN {
            return None;
        }
    }

    validate_clean_ascii(&decoded)
}

#[inline]
fn is_allowed_string_byte(b: u8) -> bool {
    (0x20..=0x7e).contains(&b) || matches!(b, b'\t' | b'\n' | b'\r')
}

/// Strict clean-ASCII validator:
/// - length >= 6
/// - every byte is printable ASCII (`0x20..=0x7e`) or `\t`/`\n`/`\r` (zero junk/control bytes)
/// - >= 90% strictly printable (`0x20..=0x7e`)
/// - at least 3 alphanumeric characters
pub fn validate_clean_ascii(bytes: &[u8]) -> Option<String> {
    if bytes.len() < MIN_STRING_LEN {
        return None;
    }
    let mut printable = 0usize;
    let mut alnum = 0usize;
    for &b in bytes {
        if !is_allowed_string_byte(b) {
            return None;
        }
        if (0x20..=0x7e).contains(&b) {
            printable += 1;
        }
        if b.is_ascii_alphanumeric() {
            alnum += 1;
        }
    }
    if printable * 10 < bytes.len() * 9 {
        return None;
    }
    if alnum < 3 {
        return None;
    }
    String::from_utf8(bytes.to_vec()).ok()
}

/// Bounded `fd_ir::Interp` emulation to capture decrypted strings written to output/stack buffers
/// by complex or rolling-key decryptors (strictly bounded by `step_budget`).
fn emulate_function_for_strings(
    func: &Function,
    image: &Image,
    abi: Option<&AbiDesc>,
    ref_vas: &[u64],
    step_budget: u64,
) -> Vec<DecodedString> {
    let mut regs = RegState::zeroed(func.isa());
    let sp_base: u64 = 0x0000_7fff_0000_0000;
    if let Some(a) = abi {
        regs.set_u64(a.sp, sp_base);
        for (i, &arg_reg) in a.int_args.iter().enumerate() {
            // Point pointer arguments at clean scratch buffers.
            regs.set_u64(arg_reg, 0x0000_1000_0000 + (i as u64) * 0x10000);
        }
        for &(reg, val) in a.entry_values {
            regs.set_u64(reg, val);
        }
    }

    let mut memory = Memory::new(0x5eed_de0b_f001);
    for &va in ref_vas {
        if let Some(blob) = read_data_blob(image, va, MAX_BLOB_LEN) {
            memory.write(va, &blob);
        }
    }
    memory.record_accesses(true);

    let mut oracle = HashOracle::new(0x5eed_de0b_f001);
    let mut trace = Trace::new();
    let mut interp = Interp::new();
    let _stats = interp.run(func, &regs, &mut memory, &mut oracle, step_budget, &mut trace);

    // Collect all written byte ranges from recorded accesses.
    let mut written_addrs: Vec<(u64, u32)> = memory
        .accesses()
        .iter()
        .filter(|a| a.write && a.len > 0 && a.len <= 64)
        .map(|a| (a.addr, a.len))
        .collect();
    if written_addrs.is_empty() {
        return Vec::new();
    }
    written_addrs.sort_unstable();

    // Merge contiguous address intervals (cap at 512 bytes each).
    let mut intervals: Vec<(u64, u64)> = Vec::new();
    for (addr, len) in written_addrs {
        let end = addr.saturating_add(u64::from(len));
        if let Some(last) = intervals.last_mut()
            && addr <= last.1
            && end.saturating_sub(last.0) <= MAX_BLOB_LEN as u64
        {
            last.1 = last.1.max(end);
            continue;
        }
        intervals.push((addr, end));
    }

    // Read final bytes of each written region (disabling access logging first).
    memory.record_accesses(false);
    let mut out = Vec::new();
    for (start, end) in intervals {
        let len = (end - start) as usize;
        if len < MIN_STRING_LEN || len > MAX_BLOB_LEN {
            continue;
        }
        let mut buf = vec![0u8; len];
        memory.read(start, &mut buf);

        let mut pos = 0;
        while pos < buf.len() {
            while pos < buf.len() && buf[pos] == 0 {
                pos += 1;
            }
            let mut stop = pos;
            while stop < buf.len() && buf[stop] != 0 {
                stop += 1;
            }
            if stop - pos >= MIN_STRING_LEN
                && let Some(text) = validate_clean_ascii(&buf[pos..stop])
            {
                // Make sure this wasn't just a verbatim copy of an already-plaintext rodata string.
                let copied_verbatim = ref_vas.iter().any(|&va| {
                    read_data_blob(image, va, MAX_BLOB_LEN)
                        .is_some_and(|blob| blob.windows(text.len()).any(|w| w == text.as_bytes()))
                });
                if !copied_verbatim {
                    out.push(DecodedString {
                        va: ref_vas.first().copied(),
                        method: "ir-emu".to_string(),
                        text,
                        confidence: "proven".to_string(),
                    });
                }
            }
            pos = stop + 1;
        }
    }

    out
}
