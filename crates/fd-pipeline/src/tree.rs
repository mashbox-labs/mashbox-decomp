//! Deep call-tree exploration and hot-subtree analysis:
//! - [`ActivityIndex`]: per-function signal metrics (hardware APIs, MMIO/large constants,
//!   referenced strings, indirect calls, jump tables, instruction count).
//! - [`decompile_tree`]: multi-layer call-tree heatmap + bundled C decompilation along the
//!   hottest (or BFS-ordered) branches.
//! - [`hot_trees`]: whole-binary hot-subtree finder separating entry/dispatch hubs from
//!   core worker hubs.
//! - [`call_path`]: BFS shortest call path(s) between two functions (or from a function to
//!   an imported API), optionally decompiling every function along the shortest chain.

use std::collections::VecDeque;
use std::fmt::Write as _;

use fd_core::Va;
use fd_discover::FuncId;
use fd_image::Bytes;
use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::hw::classify_hw_api;
use crate::json::JsonWriter;
use crate::names::NameSource;
use crate::session::{SelectError, Selector, Session};

/// Default / max parameters for tree exploration ops.
pub const TREE_DEFAULT_DEPTH: usize = 2;
pub const TREE_MAX_DEPTH: usize = 5;
pub const TREE_DEFAULT_MAX_FUNCS: usize = 12;
pub const TREE_MAX_FUNCS: usize = 40;
pub const HOT_DEFAULT_DEPTH: usize = 3;
pub const HOT_DEFAULT_LIMIT: usize = 15;
pub const HOT_MAX_LIMIT: usize = 100;
pub const PATH_DEFAULT_DEPTH: usize = 8;
pub const PATH_MAX_DEPTH: usize = 16;
pub const PATH_DEFAULT_MAX_PATHS: usize = 3;
pub const PATH_MAX_PATHS: usize = 10;

// ============================================================================
// ActivityIndex: per-function signal & hardware density metrics
// ============================================================================

/// Intrinsic activity metrics for one function.
#[derive(Clone, Debug, Default)]
pub struct FuncActivity {
    pub insns: u32,
    pub code_size: u64,
    pub is_library: bool,
    pub hw_consts: u16,
    pub indirect_calls: u16,
    pub jump_tables: u16,
    pub strings_count: u16,
    pub callees_count: u16,
    pub callers_count: u16,
    pub score: u32,
    pub hw_apis: Vec<String>,
    pub sample_strings: Vec<u64>,
}

/// Whole-program per-function activity table, built once in parallel.
#[derive(Debug)]
pub struct ActivityIndex {
    funcs: Vec<FuncActivity>,
}

impl ActivityIndex {
    pub fn build(session: &Session) -> ActivityIndex {
        let image = session.image();
        let program = session.program();
        let names = session.names();
        let blocks = session.block_index();
        let view = session.view();
        let data_idx = session.data.get();
        let n = program.num_functions();

        // Map each function to hardware APIs it calls via import_sites or thunks.
        let mut func_apis: Vec<Vec<String>> = vec![Vec::new(); n];
        for (site, imp_idx) in program.import_sites() {
            let Some(imp) = image.import_by_index(imp_idx) else { continue };
            if classify_hw_api(imp.name).is_none() {
                continue;
            }
            if let Some(owner) = blocks.owner(site.0) {
                if program.function(owner).thunk_import().is_some() {
                    for edge in program.callers(owner) {
                        func_apis[edge.function().index()].push(imp.name.to_string());
                    }
                } else {
                    func_apis[owner.index()].push(imp.name.to_string());
                }
            }
        }
        for f in program.functions() {
            let api_name = if let Some(imp_idx) = f.thunk_import() {
                image.import_by_index(imp_idx).map(|i| i.name)
            } else if f.code_size() <= 32 {
                f.name()
            } else {
                None
            };
            if let Some(name) = api_name
                && classify_hw_api(name).is_some()
            {
                for edge in program.callers(f.id()) {
                    func_apis[edge.function().index()].push(name.to_string());
                }
            }
        }
        for list in &mut func_apis {
            list.sort_unstable();
            list.dedup();
        }

        let funcs: Vec<FuncActivity> = session.pool().install(|| {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let id = FuncId::from_u32(i as u32);
                    let f = program.function(id);
                    let code_size = f.code_size();
                    let insns = f.num_instructions();
                    let is_library = f.thunk_import().is_some()
                        || code_size < 16
                        || names.function_name(id).source == Some(NameSource::Library);

                    let mut indirect_calls = 0u16;
                    for (site, target) in f.call_sites() {
                        if target.is_none() && program.import_at(site).is_none() {
                            indirect_calls = indirect_calls.saturating_add(1);
                        }
                    }
                    let jump_tables = f.num_jump_tables().min(u16::MAX as usize) as u16;

                    // Distinct direct callees / callers counts.
                    let mut callees: Vec<FuncId> = program.callees(id).iter().map(|e| e.function()).collect();
                    callees.sort_unstable();
                    callees.dedup();
                    let callees_count = callees.len().min(u16::MAX as usize) as u16;

                    let mut callers: Vec<FuncId> = program.callers(id).iter().map(|e| e.function()).collect();
                    callers.sort_unstable();
                    callers.dedup();
                    let callers_count = callers.len().min(u16::MAX as usize) as u16;

                    // Strings referenced by this function (DataIndex if ready, else fast RIP scan).
                    let mut sample_strings: Vec<u64> = Vec::new();
                    let mut strings_count = 0u16;
                    if let Some(idx) = data_idx {
                        for x in idx.uses_of(id.as_u32()) {
                            if idx.string(x.va).is_some() {
                                strings_count = strings_count.saturating_add(1);
                                if sample_strings.len() < 4 {
                                    sample_strings.push(x.va);
                                }
                            }
                        }
                    }

                    // Single-pass scan for hardware constants (and RIP-relative strings if DataIndex wasn't built).
                    let mut hw_consts = 0u16;
                    let mut rip_strings: FxHashSet<u64> = FxHashSet::default();
                    let mut insn = Instruction::default();
                    for (start, end) in f.block_ranges() {
                        let len = end.0.saturating_sub(start.0);
                        if len == 0 {
                            continue;
                        }
                        let bytes = match image.bytes_at(start.0, len) {
                            Bytes::Mapped(b) => b,
                            _ => continue,
                        };
                        let mut decoder = Decoder::with_ip(image.arch().bitness(), bytes, start.0, DecoderOptions::NONE);
                        while decoder.can_decode() {
                            decoder.decode_out(&mut insn);
                            if insn.is_invalid() {
                                continue;
                            }
                            let mnem = insn.mnemonic();
                            let base = insn.memory_base();
                            if matches!(base, Register::RIP | Register::EIP) {
                                if data_idx.is_none()
                                    && matches!(mnem, Mnemonic::Lea | Mnemonic::Mov)
                                    && insn.memory_displ_size() > 0
                                {
                                    let tgt = insn.memory_displacement64();
                                    if !rip_strings.contains(&tgt)
                                        && fd_data::index::string_at(&view, tgt).is_some()
                                    {
                                        rip_strings.insert(tgt);
                                        strings_count = strings_count.saturating_add(1);
                                        if sample_strings.len() < 4 {
                                            sample_strings.push(tgt);
                                        }
                                    }
                                }
                            } else if mnem != Mnemonic::Lea
                                && insn.segment_prefix() == Register::None
                                && !matches!(
                                    base,
                                    Register::None
                                        | Register::RSP
                                        | Register::ESP
                                        | Register::RBP
                                        | Register::EBP
                                )
                                && insn.memory_displ_size() > 0
                            {
                                let disp = insn.memory_displacement64() as i64;
                                if (0x1000..=0x00ff_ffff).contains(&disp) {
                                    hw_consts = hw_consts.saturating_add(1);
                                }
                            }
                            if matches!(mnem, Mnemonic::Cmp | Mnemonic::Sub) {
                                for op_idx in 0..insn.op_count() {
                                    let v = match insn.op_kind(op_idx) {
                                        OpKind::Immediate32 => Some(insn.immediate32()),
                                        OpKind::Immediate32to64 => Some(insn.immediate32to64() as u32),
                                        _ => None,
                                    };
                                    if let Some(val) = v
                                        && val >= 0x1000
                                        && !matches!(val, 0xffff | 0xffff_ffff | 0x7fff_ffff | 0x8000_0000)
                                    {
                                        hw_consts = hw_consts.saturating_add(1);
                                    }
                                }
                            }
                        }
                    }

                    let hw_apis = func_apis[i].clone();
                    let score = if is_library {
                        0
                    } else {
                        let insn_pts = (f64::from(insns.min(400)).sqrt().round() as u32) * 2;
                        let api_pts = (hw_apis.len().min(8) as u32) * 25;
                        let const_pts = u32::from(hw_consts.min(12)) * 12;
                        let str_pts = u32::from(strings_count.min(10)) * 10;
                        let ind_pts = u32::from(indirect_calls.min(8)) * 12;
                        let sw_pts = u32::from(jump_tables.min(4)) * 20;
                        let fan_pts = u32::from(callees_count.min(10)) * 3;
                        insn_pts + api_pts + const_pts + str_pts + ind_pts + sw_pts + fan_pts
                    };

                    FuncActivity {
                        insns,
                        code_size,
                        is_library,
                        hw_consts,
                        indirect_calls,
                        jump_tables,
                        strings_count,
                        callees_count,
                        callers_count,
                        score,
                        hw_apis,
                        sample_strings,
                    }
                })
                .collect()
        });

        ActivityIndex { funcs }
    }

    pub fn get(&self, id: FuncId) -> &FuncActivity {
        &self.funcs[id.index()]
    }
}

fn decode_string_snippet(view: &fd_data::View<'_>, va: u64) -> Option<String> {
    let (len, enc) = fd_data::index::string_at(view, va)?;
    let bytes = view.bytes_from(va).get(..len as usize)?;
    let s: String = fd_data::strings::chars(bytes, enc).take(80).collect();
    let trimmed = s.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

// ============================================================================
// decompile_tree
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeDirection {
    Callees,
    Callers,
    Both,
}

impl TreeDirection {
    pub fn parse(s: &str) -> Option<TreeDirection> {
        match s {
            "callees" => Some(TreeDirection::Callees),
            "callers" => Some(TreeDirection::Callers),
            "both" => Some(TreeDirection::Both),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            TreeDirection::Callees => "callees",
            TreeDirection::Callers => "callers",
            TreeDirection::Both => "both",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RankBy {
    Activity,
    Bfs,
}

impl RankBy {
    pub fn parse(s: &str) -> Option<RankBy> {
        match s {
            "activity" => Some(RankBy::Activity),
            "bfs" => Some(RankBy::Bfs),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            RankBy::Activity => "activity",
            RankBy::Bfs => "bfs",
        }
    }
}

pub struct DecompileTreeOptions {
    pub root: FuncId,
    pub depth: usize,
    pub direction: TreeDirection,
    pub max_functions: usize,
    pub max_bytes: usize,
    pub skip_library: bool,
    pub rank_by: RankBy,
}

#[derive(Clone, Debug)]
pub struct TreeNode {
    pub func: FuncId,
    pub address: Va,
    pub name: String,
    pub depth: usize,
    pub parent: Option<Va>,
    pub edge_dir: &'static str, // "root" | "callee" | "caller"
    pub score: u32,
    pub subtree_score: u32,
    pub insns: u32,
    pub strings_count: u16,
    pub hw_consts: u16,
    pub hw_apis: Vec<String>,
    pub indirect_calls: u16,
    pub callees_count: u16,
    pub callers_count: u16,
    pub decompiled: bool,
}

#[derive(Clone, Debug)]
pub struct DecompiledEntry {
    pub address: Va,
    pub name: String,
    pub depth: usize,
    pub score: u32,
    pub bytes: usize,
}

#[derive(Clone, Debug)]
pub struct DecompileTreeResult {
    pub root_addr: Va,
    pub root_name: String,
    pub depth: usize,
    pub direction: TreeDirection,
    pub rank_by: RankBy,
    pub skip_library: bool,
    pub reachable_total: usize,
    pub tree_ascii: String,
    pub nodes: Vec<TreeNode>,
    pub decompiled: Vec<DecompiledEntry>,
    pub text: String,
    pub text_bytes: usize,
    pub truncated: bool,
}

/// Walks the call tree `depth` layers deep from `opts.root`, ranks branches by activity or BFS,
/// renders an indented ASCII heatmap, and bundles multi-layer C decompilation truncated to `max_bytes`.
pub fn decompile_tree(
    session: &Session,
    opts: &DecompileTreeOptions,
    mut render_func: impl FnMut(FuncId) -> String,
) -> DecompileTreeResult {
    let program = session.program();
    let names = session.names();
    let activity = session.activity_index();

    let depth_limit = opts.depth.clamp(1, TREE_MAX_DEPTH);
    let max_functions = opts.max_functions.clamp(1, TREE_MAX_FUNCS);

    // BFS discovery of the tree up to `depth_limit`.
    // Each entry: `(id, depth, parent_idx, edge_dir)`.
    struct RawNode {
        func: FuncId,
        depth: usize,
        parent: Option<usize>,
        edge_dir: &'static str,
        children: Vec<usize>,
    }

    let mut raw: Vec<RawNode> = Vec::new();
    let mut visited: FxHashMap<FuncId, usize> = FxHashMap::default();
    let mut queue: VecDeque<usize> = VecDeque::new();

    raw.push(RawNode { func: opts.root, depth: 0, parent: None, edge_dir: "root", children: Vec::new() });
    visited.insert(opts.root, 0);
    queue.push_back(0);

    const MAX_DISCOVERED_NODES: usize = 512;

    while let Some(u_idx) = queue.pop_front() {
        let u_func = raw[u_idx].func;
        let u_depth = raw[u_idx].depth;
        if u_depth >= depth_limit || raw.len() >= MAX_DISCOVERED_NODES {
            continue;
        }
        let u_dir = raw[u_idx].edge_dir;

        let mut neighbors: Vec<(FuncId, &'static str)> = Vec::new();
        let expand_callees = match opts.direction {
            TreeDirection::Callees => true,
            TreeDirection::Callers => false,
            TreeDirection::Both => u_dir != "caller",
        };
        let expand_callers = match opts.direction {
            TreeDirection::Callees => false,
            TreeDirection::Callers => true,
            TreeDirection::Both => u_dir != "callee",
        };

        if expand_callees {
            for e in program.callees(u_func) {
                neighbors.push((e.function(), "callee"));
            }
        }
        if expand_callers {
            for e in program.callers(u_func) {
                neighbors.push((e.function(), "caller"));
            }
        }

        for (v_func, dir) in neighbors {
            if raw.len() >= MAX_DISCOVERED_NODES {
                break;
            }
            if opts.skip_library && activity.get(v_func).is_library {
                continue;
            }
            if visited.contains_key(&v_func) {
                continue;
            }
            let v_idx = raw.len();
            visited.insert(v_func, v_idx);
            raw.push(RawNode {
                func: v_func,
                depth: u_depth + 1,
                parent: Some(u_idx),
                edge_dir: dir,
                children: Vec::new(),
            });
            raw[u_idx].children.push(v_idx);
            queue.push_back(v_idx);
        }
    }

    // Bottom-up subtree score on the BFS tree (reverse index order guarantees children before parents).
    let mut subtree_scores = vec![0u32; raw.len()];
    for i in (0..raw.len()).rev() {
        let own = activity.get(raw[i].func).score;
        let child_sum: u32 = raw[i].children.iter().map(|&c| (subtree_scores[c] * 3) / 4).sum();
        subtree_scores[i] = own.saturating_add(child_sum);
    }

    // Choose which nodes to decompile (root always first, then up to max_functions - 1).
    let mut order: Vec<usize> = (1..raw.len()).collect();
    match opts.rank_by {
        RankBy::Activity => {
            order.sort_unstable_by(|&a, &b| {
                subtree_scores[b]
                    .cmp(&subtree_scores[a])
                    .then_with(|| activity.get(raw[b].func).score.cmp(&activity.get(raw[a].func).score))
                    .then_with(|| raw[a].depth.cmp(&raw[b].depth))
                    .then_with(|| {
                        program.function(raw[a].func).entry().cmp(&program.function(raw[b].func).entry())
                    })
            });
        }
        RankBy::Bfs => {}
    }
    let mut chosen_order = Vec::with_capacity(max_functions);
    chosen_order.push(0usize);
    chosen_order.extend(order.into_iter().take(max_functions.saturating_sub(1)));
    let chosen_set: FxHashSet<usize> = chosen_order.iter().copied().collect();

    // Build structured TreeNode list.
    let mut nodes: Vec<TreeNode> = Vec::with_capacity(raw.len());
    for (idx, r) in raw.iter().enumerate() {
        let act = activity.get(r.func);
        nodes.push(TreeNode {
            func: r.func,
            address: program.function(r.func).entry(),
            name: names.function(r.func).to_string(),
            depth: r.depth,
            parent: r.parent.map(|p| program.function(raw[p].func).entry()),
            edge_dir: r.edge_dir,
            score: act.score,
            subtree_score: subtree_scores[idx],
            insns: act.insns,
            strings_count: act.strings_count,
            hw_consts: act.hw_consts,
            hw_apis: act.hw_apis.clone(),
            indirect_calls: act.indirect_calls,
            callees_count: act.callees_count,
            callers_count: act.callers_count,
            decompiled: chosen_set.contains(&idx),
        });
    }

    // Build compact indented ASCII call-tree heatmap (DFS from root, children sorted by subtree_score).
    let mut tree_ascii = String::new();
    let mut lines_written = 0usize;
    const MAX_TREE_LINES: usize = 120;
    fn fmt_tree_dfs(
        idx: usize,
        raw: &[RawNode],
        nodes: &[TreeNode],
        rank_by: RankBy,
        lines_written: &mut usize,
        out: &mut String,
    ) {
        if *lines_written >= MAX_TREE_LINES {
            return;
        }
        *lines_written += 1;
        let n = &nodes[idx];
        let indent = "  ".repeat(n.depth);
        let arrow = match n.edge_dir {
            "callee" => "-> ",
            "caller" => "<- ",
            _ => "",
        };
        let apis = if n.hw_apis.is_empty() {
            String::new()
        } else {
            format!(" apis={}", n.hw_apis.iter().take(3).cloned().collect::<Vec<_>>().join(","))
        };
        let mark = if n.decompiled { " [DECOMPILED]" } else { "" };
        let _ = writeln!(
            out,
            "{indent}{arrow}[{}] {} ({}) score={} sub={} insns={} str={} hw={}{}{}",
            n.depth,
            n.name,
            n.address,
            n.score,
            n.subtree_score,
            n.insns,
            n.strings_count,
            n.hw_consts,
            apis,
            mark
        );

        let mut kids = raw[idx].children.clone();
        if rank_by == RankBy::Activity {
            kids.sort_unstable_by(|&a, &b| {
                nodes[b]
                    .subtree_score
                    .cmp(&nodes[a].subtree_score)
                    .then_with(|| nodes[b].score.cmp(&nodes[a].score))
            });
        }
        for c in kids {
            if *lines_written >= MAX_TREE_LINES {
                let _ = writeln!(out, "{indent}  ... (tree truncated at {MAX_TREE_LINES} lines)");
                break;
            }
            fmt_tree_dfs(c, raw, nodes, rank_by, lines_written, out);
        }
    }
    fmt_tree_dfs(0, &raw, &nodes, opts.rank_by, &mut lines_written, &mut tree_ascii);

    // Bundle multi-layer C decompilation for chosen functions, cleanly truncated to `max_bytes`.
    let mut full_text = String::new();
    let mut decompiled = Vec::new();
    for &idx in &chosen_order {
        let n = &nodes[idx];
        let code = render_func(n.func);
        let section = format!(
            "/* ===== [depth {} | {} | score {} | subtree {}] {} @ {} ===== */\n{}\n",
            n.depth, n.edge_dir, n.score, n.subtree_score, n.name, n.address, code
        );
        decompiled.push(DecompiledEntry {
            address: n.address,
            name: n.name.clone(),
            depth: n.depth,
            score: n.score,
            bytes: code.len(),
        });
        full_text.push_str(&section);
    }

    let text_bytes = full_text.len();
    let (text, truncated) = truncate_utf8_lines(&full_text, opts.max_bytes);

    let root_addr = nodes[0].address;
    let root_name = nodes[0].name.clone();
    let reachable_total = nodes.len();

    DecompileTreeResult {
        root_addr,
        root_name,
        depth: depth_limit,
        direction: opts.direction,
        rank_by: opts.rank_by,
        skip_library: opts.skip_library,
        reachable_total,
        tree_ascii,
        nodes,
        decompiled,
        text,
        text_bytes,
        truncated,
    }
}

fn truncate_utf8_lines(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_string(), false);
    }
    let mut cut = max_bytes;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    if let Some(nl) = text[..cut].rfind('\n') {
        cut = nl + 1;
    }
    (text[..cut].to_string(), true)
}

pub fn write_decompile_tree_json(j: &mut JsonWriter, r: &DecompileTreeResult) {
    j.object_field("root");
    j.str_field("address", &r.root_addr.to_string());
    j.str_field("name", &r.root_name);
    j.end_object();
    j.u64_field("depth", r.depth as u64);
    j.str_field("direction", r.direction.name());
    j.str_field("rank_by", r.rank_by.name());
    j.bool_field("skip_library", r.skip_library);
    j.u64_field("reachable_total", r.reachable_total as u64);
    j.u64_field("decompiled_count", r.decompiled.len() as u64);
    j.str_field("tree", &r.tree_ascii);
    j.array_field("nodes");
    for n in &r.nodes {
        j.begin_object();
        j.str_field("address", &n.address.to_string());
        j.str_field("name", &n.name);
        j.u64_field("depth", n.depth as u64);
        match n.parent {
            Some(p) => j.str_field("parent", &p.to_string()),
            None => j.null_field("parent"),
        }
        j.str_field("direction", n.edge_dir);
        j.u64_field("score", u64::from(n.score));
        j.u64_field("subtree_score", u64::from(n.subtree_score));
        j.u64_field("insns", u64::from(n.insns));
        j.u64_field("strings_count", u64::from(n.strings_count));
        j.u64_field("hw_consts", u64::from(n.hw_consts));
        j.u64_field("indirect_calls", u64::from(n.indirect_calls));
        j.u64_field("callees_count", u64::from(n.callees_count));
        j.u64_field("callers_count", u64::from(n.callers_count));
        j.array_field("hw_apis");
        for api in &n.hw_apis {
            j.str_element(api);
        }
        j.end_array();
        j.bool_field("decompiled", n.decompiled);
        j.end_object();
    }
    j.end_array();
    j.array_field("decompiled");
    for d in &r.decompiled {
        j.begin_object();
        j.str_field("address", &d.address.to_string());
        j.str_field("name", &d.name);
        j.u64_field("depth", d.depth as u64);
        j.u64_field("score", u64::from(d.score));
        j.u64_field("bytes", d.bytes as u64);
        j.end_object();
    }
    j.end_array();
    j.str_field("text", &r.text);
    j.u64_field("text_bytes", r.text_bytes as u64);
    j.bool_field("truncated", r.truncated);
}

// ============================================================================
// hot_trees: Whole-binary hottest subtree & hub finder
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotRoleFilter {
    All,
    Entry,
    Hub,
}

impl HotRoleFilter {
    pub fn parse(s: &str) -> Option<HotRoleFilter> {
        match s {
            "all" => Some(HotRoleFilter::All),
            "entry" => Some(HotRoleFilter::Entry),
            "hub" => Some(HotRoleFilter::Hub),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            HotRoleFilter::All => "all",
            HotRoleFilter::Entry => "entry",
            HotRoleFilter::Hub => "hub",
        }
    }
}

#[derive(Clone, Debug)]
pub struct HotTreeEntry {
    pub func: FuncId,
    pub address: Va,
    pub name: String,
    pub role: &'static str, // "entry_hub" | "worker_hub"
    pub score: u32,
    pub callers_count: u16,
    pub direct_callees: u16,
    pub subtree_functions: usize,
    pub subtree_insns: u64,
    pub hw_api_hits: usize,
    pub hw_consts: usize,
    pub strings_count: usize,
    pub jump_tables: usize,
    pub top_apis: Vec<String>,
    pub top_strings: Vec<String>,
    pub preview: String,
}

#[derive(Clone, Debug)]
pub struct HotTreesResult {
    pub depth: usize,
    pub role: HotRoleFilter,
    pub total_functions: usize,
    pub trees: Vec<HotTreeEntry>,
}

/// Scores every non-library function's `depth`-bounded call subtree and returns the top hottest
/// entry/dispatch hubs and core worker hubs.
pub fn hot_trees(
    session: &Session,
    depth: usize,
    limit: usize,
    role: HotRoleFilter,
    skip_library: bool,
) -> HotTreesResult {
    let program = session.program();
    let names = session.names();
    let activity = session.activity_index();
    let view = session.view();
    let depth = depth.clamp(1, TREE_MAX_DEPTH);
    let limit = limit.clamp(1, HOT_MAX_LIMIT);
    let n = program.num_functions();

    struct Scored {
        func: FuncId,
        role: &'static str,
        score: u32,
        callers_count: u16,
        direct_callees: u16,
        subtree_functions: usize,
        subtree_insns: u64,
        hw_api_hits: usize,
        hw_consts: usize,
        strings_count: usize,
        jump_tables: usize,
    }

    let mut scored: Vec<Scored> = session.pool().install(|| {
        (0..n)
            .into_par_iter()
            .filter_map(|i| {
                let root = FuncId::from_u32(i as u32);
                let root_act = activity.get(root);
                if skip_library && root_act.is_library {
                    return None;
                }
                let root_role = if root_act.callers_count <= 2 { "entry_hub" } else { "worker_hub" };
                match role {
                    HotRoleFilter::All => {}
                    HotRoleFilter::Entry if root_role != "entry_hub" => return None,
                    HotRoleFilter::Hub if root_role != "worker_hub" => return None,
                    _ => {}
                }

                // Bounded BFS up to `depth`, max 256 nodes.
                let mut seen: FxHashSet<FuncId> = FxHashSet::default();
                let mut queue: VecDeque<(FuncId, usize)> = VecDeque::new();
                seen.insert(root);
                queue.push_back((root, 0));

                let mut total_score = 0u64;
                let mut subtree_insns = 0u64;
                let mut hw_api_hits = 0usize;
                let mut hw_consts = 0usize;
                let mut strings_count = 0usize;
                let mut jump_tables = 0usize;

                while let Some((u, d)) = queue.pop_front() {
                    let act = activity.get(u);
                    // Decay deeper nodes slightly so direct work weighs more than distant shared helpers.
                    let weight = 100u64 / (100 + 25 * (d as u64));
                    total_score += (u64::from(act.score) * (100 + weight * 100)) / 200;
                    subtree_insns += u64::from(act.insns);
                    hw_api_hits += act.hw_apis.len();
                    hw_consts += usize::from(act.hw_consts);
                    strings_count += usize::from(act.strings_count);
                    jump_tables += usize::from(act.jump_tables);

                    if d >= depth || seen.len() >= 256 {
                        continue;
                    }
                    for e in program.callees(u) {
                        let v = e.function();
                        if skip_library && activity.get(v).is_library {
                            continue;
                        }
                        if seen.len() < 256 && seen.insert(v) {
                            queue.push_back((v, d + 1));
                        }
                    }
                }

                let subtree_functions = seen.len();
                // Add modest reachability bonus (and hub bonus for heavily called workers).
                let reach_bonus = (subtree_functions.min(64) as u64) * 8;
                let hub_bonus =
                    if root_role == "worker_hub" { u64::from(root_act.callers_count.min(20)) * 6 } else { 0 };
                let final_score = (total_score + reach_bonus + hub_bonus).min(u64::from(u32::MAX)) as u32;
                if final_score == 0 {
                    return None;
                }

                Some(Scored {
                    func: root,
                    role: root_role,
                    score: final_score,
                    callers_count: root_act.callers_count,
                    direct_callees: root_act.callees_count,
                    subtree_functions,
                    subtree_insns,
                    hw_api_hits,
                    hw_consts,
                    strings_count,
                    jump_tables,
                })
            })
            .collect()
    });

    scored.sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| b.subtree_functions.cmp(&a.subtree_functions))
            .then_with(|| program.function(a.func).entry().cmp(&program.function(b.func).entry()))
    });

    // When role == All, ensure a healthy mix of entry_hubs and worker_hubs if both exist.
    let chosen: Vec<Scored> = if role == HotRoleFilter::All && scored.len() > limit {
        let mut entries: Vec<Scored> = Vec::new();
        let mut hubs: Vec<Scored> = Vec::new();
        for s in scored {
            if s.role == "entry_hub" {
                entries.push(s);
            } else {
                hubs.push(s);
            }
        }
        let min_each = (limit / 3).max(1);
        let take_hubs = hubs.len().min(min_each);
        let take_entries = entries.len().min(limit.saturating_sub(take_hubs));
        let mut picked: Vec<Scored> = Vec::with_capacity(limit);
        let mut e_it = entries.into_iter();
        let mut h_it = hubs.into_iter();
        picked.extend(e_it.by_ref().take(take_entries));
        picked.extend(h_it.by_ref().take(take_hubs));
        // Fill any remaining slots from whichever pool still has higher scores.
        let mut rest: Vec<Scored> = e_it.chain(h_it).collect();
        rest.sort_unstable_by_key(|a| std::cmp::Reverse(a.score));
        for s in rest {
            if picked.len() >= limit {
                break;
            }
            picked.push(s);
        }
        picked.sort_unstable_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| b.subtree_functions.cmp(&a.subtree_functions))
                .then_with(|| program.function(a.func).entry().cmp(&program.function(b.func).entry()))
        });
        picked
    } else {
        scored.into_iter().take(limit).collect()
    };

    // Enrich only the final winners with top APIs, top strings, and mini tree preview.
    let trees = chosen
        .into_iter()
        .map(|s| {
            let mut api_counts: FxHashMap<&str, usize> = FxHashMap::default();
            let mut str_vas: Vec<u64> = Vec::new();
            let mut seen: FxHashSet<FuncId> = FxHashSet::default();
            let mut queue: VecDeque<(FuncId, usize)> = VecDeque::new();
            seen.insert(s.func);
            queue.push_back((s.func, 0));
            while let Some((u, d)) = queue.pop_front() {
                let act = activity.get(u);
                for api in &act.hw_apis {
                    *api_counts.entry(api.as_str()).or_insert(0) += 1;
                }
                for &va in &act.sample_strings {
                    if str_vas.len() < 16 && !str_vas.contains(&va) {
                        str_vas.push(va);
                    }
                }
                if d >= depth || seen.len() >= 128 {
                    continue;
                }
                for e in program.callees(u) {
                    let v = e.function();
                    if skip_library && activity.get(v).is_library {
                        continue;
                    }
                    if seen.len() < 128 && seen.insert(v) {
                        queue.push_back((v, d + 1));
                    }
                }
            }
            let mut apis: Vec<(&str, usize)> = api_counts.into_iter().collect();
            apis.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            let top_apis: Vec<String> = apis.into_iter().take(6).map(|(a, _)| a.to_string()).collect();

            let top_strings: Vec<String> =
                str_vas.into_iter().filter_map(|va| decode_string_snippet(&view, va)).take(4).collect();

            // Build compact 2-level mini tree preview.
            let mut preview = String::new();
            let root_name = names.function(s.func).to_string();
            let root_addr = program.function(s.func).entry();
            let _ = writeln!(preview, "{root_name} ({root_addr})");
            let mut kids: Vec<FuncId> = program
                .callees(s.func)
                .iter()
                .map(|e| e.function())
                .filter(|&v| v != s.func && (!skip_library || !activity.get(v).is_library))
                .collect();
            kids.sort_unstable();
            kids.dedup();
            kids.sort_unstable_by_key(|&a| std::cmp::Reverse(activity.get(a).score));
            for &kid in kids.iter().take(4) {
                let k_act = activity.get(kid);
                let _ = writeln!(
                    preview,
                    "  -> {} ({}) score={}",
                    names.function(kid),
                    program.function(kid).entry(),
                    k_act.score
                );
                if depth >= 2 {
                    let mut gkids: Vec<FuncId> = program
                        .callees(kid)
                        .iter()
                        .map(|e| e.function())
                        .filter(|&v| {
                            v != kid && v != s.func && (!skip_library || !activity.get(v).is_library)
                        })
                        .collect();
                    gkids.sort_unstable();
                    gkids.dedup();
                    gkids.sort_unstable_by_key(|&a| std::cmp::Reverse(activity.get(a).score));
                    for &gk in gkids.iter().take(2) {
                        let _ = writeln!(
                            preview,
                            "    -> {} ({}) score={}",
                            names.function(gk),
                            program.function(gk).entry(),
                            activity.get(gk).score
                        );
                    }
                }
            }

            HotTreeEntry {
                func: s.func,
                address: root_addr,
                name: root_name,
                role: s.role,
                score: s.score,
                callers_count: s.callers_count,
                direct_callees: s.direct_callees,
                subtree_functions: s.subtree_functions,
                subtree_insns: s.subtree_insns,
                hw_api_hits: s.hw_api_hits,
                hw_consts: s.hw_consts,
                strings_count: s.strings_count,
                jump_tables: s.jump_tables,
                top_apis,
                top_strings,
                preview: preview.trim_end().to_string(),
            }
        })
        .collect();

    HotTreesResult { depth, role, total_functions: n, trees }
}

pub fn write_hot_trees_json(j: &mut JsonWriter, r: &HotTreesResult) {
    j.u64_field("depth", r.depth as u64);
    j.str_field("role", r.role.name());
    j.u64_field("total_functions", r.total_functions as u64);
    j.array_field("trees");
    for t in &r.trees {
        j.begin_object();
        j.str_field("address", &t.address.to_string());
        j.str_field("name", &t.name);
        j.str_field("role", t.role);
        j.u64_field("score", u64::from(t.score));
        j.u64_field("callers_count", u64::from(t.callers_count));
        j.u64_field("direct_callees", u64::from(t.direct_callees));
        j.u64_field("subtree_functions", t.subtree_functions as u64);
        j.u64_field("subtree_insns", t.subtree_insns);
        j.u64_field("hw_api_hits", t.hw_api_hits as u64);
        j.u64_field("hw_consts", t.hw_consts as u64);
        j.u64_field("strings_count", t.strings_count as u64);
        j.u64_field("jump_tables", t.jump_tables as u64);
        j.array_field("top_apis");
        for api in &t.top_apis {
            j.str_element(api);
        }
        j.end_array();
        j.array_field("top_strings");
        for s in &t.top_strings {
            j.str_element(s);
        }
        j.end_array();
        j.str_field("preview", &t.preview);
        j.end_object();
    }
    j.end_array();
}

// ============================================================================
// call_path: BFS shortest call chain(s) + optional one-shot decompilation
// ============================================================================

#[derive(Clone, Debug)]
pub struct CallPathHop {
    pub func: Option<FuncId>,
    pub address: Option<Va>,
    pub name: String,
    pub is_import: bool,
}

#[derive(Clone, Debug)]
pub struct CallPathResult {
    pub from_addr: Va,
    pub from_name: String,
    pub to_query: String,
    pub found: bool,
    pub shortest_hops: Option<usize>,
    pub paths: Vec<Vec<CallPathHop>>,
    pub text: Option<String>,
    pub text_bytes: usize,
    pub truncated: bool,
}

fn parse_va_str(s: &str) -> Option<u64> {
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
    u64::from_str_radix(hex, 16).ok()
}

/// Resolves a `from` target (function name or hex address) to a single `FuncId`.
pub fn resolve_func_target(session: &Session, spec: &str) -> Result<FuncId, String> {
    if let Some(va) = parse_va_str(spec) {
        return session
            .select(Selector::Address(Va(va)))
            .map_err(|_| format!("no function starts at or contains {va:#x}"));
    }
    match session.select(Selector::Name(spec)) {
        Ok(id) => Ok(id),
        Err(SelectError::Ambiguous(ids)) => {
            Err(format!("{} functions are named `{spec}`; specify an address", ids.len()))
        }
        Err(SelectError::NotFound) => Err(format!("no function is named `{spec}`")),
    }
}

/// Resolves a `to` target: a function name/address OR an imported API name (including direct IAT calls).
fn resolve_to_targets(session: &Session, spec: &str) -> Result<(FxHashSet<FuncId>, Option<String>), String> {
    if let Some(va) = parse_va_str(spec) {
        let id = session
            .select(Selector::Address(Va(va)))
            .map_err(|_| format!("no function starts at or contains {va:#x}"))?;
        let mut set = FxHashSet::default();
        set.insert(id);
        return Ok((set, None));
    }

    // 1. Exact function selector (if it's an import thunk, fall through so direct IAT callers
    //    of the same import are also included as targets).
    match session.select(Selector::Name(spec)) {
        Ok(id) if session.program().function(id).thunk_import().is_none() => {
            let mut set = FxHashSet::default();
            set.insert(id);
            return Ok((set, None));
        }
        Err(SelectError::Ambiguous(ids))
            if ids.iter().all(|&id| session.program().function(id).thunk_import().is_none()) =>
        {
            return Ok((ids.into_iter().collect(), None));
        }
        _ => {}
    }

    // 2. Imported API name (handles direct `call [rip+iat]` on Windows drivers and PLT stubs on ELF).
    let image = session.image();
    let program = session.program();
    let blocks = session.block_index();
    let want = spec.strip_prefix("__imp_").unwrap_or(spec);
    let want_lower = want.to_ascii_lowercase();

    let mut matching_imports: FxHashSet<u32> = FxHashSet::default();
    let mut display_label: Option<String> = None;

    for (idx, imp) in image.imports().enumerate() {
        let imp_clean = imp.name.split('@').next().unwrap_or(imp.name);
        let full = if imp.library.is_empty() {
            imp_clean.to_string()
        } else {
            format!("{}!{imp_clean}", imp.library)
        };
        if imp_clean == want
            || imp.name == spec
            || full.eq_ignore_ascii_case(spec)
            || imp_clean.to_ascii_lowercase() == want_lower
        {
            matching_imports.insert(idx as u32);
            if display_label.is_none() {
                display_label = Some(full);
            }
        }
    }

    if matching_imports.is_empty() {
        return Err(format!("no function or import matches `{spec}`"));
    }

    let mut targets: FxHashSet<FuncId> = FxHashSet::default();
    // Functions with direct `call [rip+iat]` to the import:
    for (site, imp_idx) in program.import_sites() {
        if matching_imports.contains(&imp_idx)
            && let Some(owner) = blocks.owner(site.0)
        {
            if program.function(owner).thunk_import().is_some() {
                // If it's a thunk, reaching the thunk (or its callers) reaches the import.
                targets.insert(owner);
            } else {
                targets.insert(owner);
            }
        }
    }
    // Import thunks:
    for f in program.functions() {
        if let Some(imp_idx) = f.thunk_import()
            && matching_imports.contains(&imp_idx)
        {
            targets.insert(f.id());
        }
    }

    if targets.is_empty() {
        return Err(format!(
            "import `{}` has no direct call sites in discovered functions",
            display_label.unwrap_or_else(|| spec.to_string())
        ));
    }

    Ok((targets, display_label))
}

/// Parameters for [`call_path`].
pub struct CallPathOptions<'a> {
    pub from: FuncId,
    pub to: &'a str,
    pub max_depth: usize,
    pub max_paths: usize,
    pub decompile: bool,
    pub max_bytes: usize,
}

/// Finds shortest call path(s) from `opts.from` to `opts.to` (function, address, or import name),
/// optionally decompiling every function along the shortest chain.
pub fn call_path(
    session: &Session,
    opts: &CallPathOptions<'_>,
    mut render_func: impl FnMut(FuncId) -> String,
) -> Result<CallPathResult, String> {
    let from = opts.from;
    let to_spec = opts.to;
    let max_depth = opts.max_depth;
    let max_paths = opts.max_paths;
    let decompile = opts.decompile;
    let max_bytes = opts.max_bytes;
    let program = session.program();
    let names = session.names();
    let max_depth = max_depth.clamp(1, PATH_MAX_DEPTH);
    let max_paths = max_paths.clamp(1, PATH_MAX_PATHS);

    let (targets, import_label) = resolve_to_targets(session, to_spec)?;

    let from_addr = program.function(from).entry();
    let from_name = names.function(from).to_string();

    // BFS storing shortest distance and all shortest-path predecessors.
    let mut dist: FxHashMap<FuncId, usize> = FxHashMap::default();
    let mut parents: FxHashMap<FuncId, Vec<FuncId>> = FxHashMap::default();
    let mut queue: VecDeque<FuncId> = VecDeque::new();

    dist.insert(from, 0);
    queue.push_back(from);

    let mut found_dist: Option<usize> = None;
    let mut reached_targets: Vec<FuncId> = Vec::new();

    if targets.contains(&from) {
        found_dist = Some(0);
        reached_targets.push(from);
    }

    while let Some(u) = queue.pop_front() {
        let d = dist[&u];
        if let Some(best) = found_dist
            && d >= best
        {
            continue;
        }
        if d >= max_depth {
            continue;
        }
        let next_d = d + 1;
        let mut seen_edge: FxHashSet<FuncId> = FxHashSet::default();
        for e in program.callees(u) {
            let v = e.function();
            if !seen_edge.insert(v) {
                continue;
            }
            match dist.get(&v).copied() {
                None => {
                    dist.insert(v, next_d);
                    parents.entry(v).or_default().push(u);
                    if targets.contains(&v) {
                        if found_dist.is_none() {
                            found_dist = Some(next_d);
                        }
                        if Some(next_d) == found_dist {
                            reached_targets.push(v);
                        }
                    } else if found_dist.is_none() {
                        queue.push_back(v);
                    }
                }
                Some(prev_d) if prev_d == next_d => {
                    parents.entry(v).or_default().push(u);
                }
                _ => {}
            }
        }
    }

    reached_targets.sort_unstable();
    reached_targets.dedup();

    // Reconstruct up to `max_paths` distinct shortest paths.
    let mut raw_paths: Vec<Vec<FuncId>> = Vec::new();
    fn backtrack(
        cur: FuncId,
        from: FuncId,
        parents: &FxHashMap<FuncId, Vec<FuncId>>,
        buf: &mut Vec<FuncId>,
        out: &mut Vec<Vec<FuncId>>,
        max_paths: usize,
    ) {
        if out.len() >= max_paths {
            return;
        }
        if cur == from {
            let mut p = buf.clone();
            p.reverse();
            out.push(p);
            return;
        }
        if let Some(ps) = parents.get(&cur) {
            for &p in ps {
                if out.len() >= max_paths {
                    break;
                }
                buf.push(p);
                backtrack(p, from, parents, buf, out, max_paths);
                buf.pop();
            }
        }
    }

    for &t in &reached_targets {
        if raw_paths.len() >= max_paths {
            break;
        }
        let mut buf = vec![t];
        backtrack(t, from, &parents, &mut buf, &mut raw_paths, max_paths);
    }

    let paths: Vec<Vec<CallPathHop>> = raw_paths
        .iter()
        .map(|chain| {
            let mut hops: Vec<CallPathHop> = chain
                .iter()
                .map(|&fid| CallPathHop {
                    func: Some(fid),
                    address: Some(program.function(fid).entry()),
                    name: names.function(fid).to_string(),
                    is_import: program.function(fid).thunk_import().is_some(),
                })
                .collect();
            // If `to` resolved to an import called directly via IAT (not a thunk), append the import hop!
            if let Some(label) = &import_label
                && chain.last().is_some_and(|&last| program.function(last).thunk_import().is_none())
            {
                hops.push(CallPathHop { func: None, address: None, name: label.clone(), is_import: true });
            }
            hops
        })
        .collect();

    let shortest_hops = paths.first().map(|p| p.len().saturating_sub(1));

    let (text, text_bytes, truncated) = if decompile && let Some(first) = raw_paths.first() {
        let mut full = String::new();
        for (hop, &fid) in first.iter().enumerate() {
            let addr = program.function(fid).entry();
            let name = names.function(fid);
            let code = render_func(fid);
            let _ = writeln!(
                full,
                "/* ===== [hop {hop}/{}] {name} @ {addr} ===== */\n{code}",
                first.len().saturating_sub(1)
            );
        }
        let len = full.len();
        let (cut, trunc) = truncate_utf8_lines(&full, max_bytes);
        (Some(cut), len, trunc)
    } else {
        (None, 0, false)
    };

    Ok(CallPathResult {
        from_addr,
        from_name,
        to_query: to_spec.to_string(),
        found: !paths.is_empty(),
        shortest_hops,
        paths,
        text,
        text_bytes,
        truncated,
    })
}

pub fn write_call_path_json(j: &mut JsonWriter, r: &CallPathResult) {
    j.object_field("from");
    j.str_field("address", &r.from_addr.to_string());
    j.str_field("name", &r.from_name);
    j.end_object();
    j.str_field("to", &r.to_query);
    j.bool_field("found", r.found);
    match r.shortest_hops {
        Some(h) => j.u64_field("shortest_hops", h as u64),
        None => j.null_field("shortest_hops"),
    }
    j.array_field("paths");
    for path in &r.paths {
        j.begin_array();
        for hop in path {
            j.begin_object();
            match hop.address {
                Some(a) => j.str_field("address", &a.to_string()),
                None => j.null_field("address"),
            }
            j.str_field("name", &hop.name);
            j.bool_field("is_import", hop.is_import);
            j.end_object();
        }
        j.end_array();
    }
    j.end_array();
    if let Some(t) = &r.text {
        j.str_field("text", t);
        j.u64_field("text_bytes", r.text_bytes as u64);
        j.bool_field("truncated", r.truncated);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_hot_trees_and_call_path_on_compiled_elf() {
        if !fd_testkit::cc::cc_available() {
            return;
        }
        let src = r#"
#include <stdint.h>
#include <stdio.h>

__attribute__((noinline))
uint32_t hw_leaf_write(volatile uint8_t *bar, uint32_t v) {
    uint32_t cur = *(volatile uint32_t *)(bar + 0x10200c);
    *(volatile uint32_t *)(bar + 0x102010) = cur ^ v;
    *(volatile uint32_t *)(bar + 0x102014) = v + 1;
    puts("hw_leaf_write_done");
    return cur;
}

__attribute__((noinline))
uint32_t hw_mid_stage(volatile uint8_t *bar, uint32_t cmd) {
    if (cmd == 0xc020462a) {
        return hw_leaf_write(bar, 0x10de);
    }
    if (cmd == 0xc020462b) {
        return hw_leaf_write(bar, 0x20c2);
    }
    puts("hw_mid_stage_fallback");
    return *(volatile uint32_t *)(bar + 0x104000);
}

__attribute__((noinline))
uint32_t hw_entry_dispatch(volatile uint8_t *bar, uint32_t cmd) {
    puts("hw_entry_dispatch");
    return hw_mid_stage(bar, cmd) + 7;
}

int main(int argc, char **argv) {
    volatile uint8_t *bar = (volatile uint8_t *)argv;
    return (int)hw_entry_dispatch(bar, (uint32_t)argc + 0xc0204629);
}
"#;
        let path = fd_testkit::cc::compile_c(src, &["-O2"]).expect("compile tree fixture");
        let session = crate::open(&path, &crate::Options::default()).expect("open session");

        let entry_id = resolve_func_target(&session, "hw_entry_dispatch").expect("hw_entry_dispatch");
        let mut worker = session.new_worker();
        let opts = DecompileTreeOptions {
            root: entry_id,
            depth: 3,
            direction: TreeDirection::Callees,
            max_functions: 10,
            max_bytes: 60_000,
            skip_library: true,
            rank_by: RankBy::Activity,
        };
        let tree = decompile_tree(&session, &opts, |fid| {
            session.decompile_one(fid, &mut worker, &crate::FuncOptions::default()).text.to_string()
        });
        assert!(tree.reachable_total >= 3, "expected >=3 reachable nodes: {:?}", tree.nodes);
        assert!(tree.tree_ascii.contains("hw_entry_dispatch"));
        assert!(tree.tree_ascii.contains("hw_mid_stage"));
        assert!(tree.tree_ascii.contains("hw_leaf_write"));
        assert!(tree.text.contains("hw_leaf_write"), "bundled C should contain hw_leaf_write");
        assert!(tree.text.contains("hw_mid_stage"), "bundled C should contain hw_mid_stage");

        // hot_trees should surface hw_entry_dispatch / main / hw_mid_stage cleanly
        let hot = hot_trees(&session, 3, 10, HotRoleFilter::All, true);
        assert!(!hot.trees.is_empty());
        assert!(
            hot.trees.iter().any(|t| t.name == "hw_entry_dispatch" || t.name == "main"),
            "expected hot entry tree: {:?}",
            hot.trees
        );

        // call_path from main -> hw_leaf_write with decompile=true
        let main_id = resolve_func_target(&session, "main").expect("main");
        let cp = call_path(
            &session,
            &CallPathOptions {
                from: main_id,
                to: "hw_leaf_write",
                max_depth: 8,
                max_paths: 3,
                decompile: true,
                max_bytes: 60_000,
            },
            |fid| session.decompile_one(fid, &mut worker, &crate::FuncOptions::default()).text.to_string(),
        )
        .expect("call_path");
        assert!(cp.found, "expected path main -> hw_leaf_write");
        assert_eq!(cp.shortest_hops, Some(3), "main -> hw_entry_dispatch -> hw_mid_stage -> hw_leaf_write");
        let bundled = cp.text.as_deref().unwrap_or("");
        assert!(bundled.contains("hw_entry_dispatch") && bundled.contains("hw_leaf_write"));
    }
}
