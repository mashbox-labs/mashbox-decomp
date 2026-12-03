//! Call-graph closure collection and topological ordering for extraction.

use std::collections::VecDeque;

use fd_discover::{FuncId, Source, Thunk};
use fd_pipeline::{NameSource, Session};
use rustc_hash::{FxHashMap, FxHashSet};

/// One external (non-extracted) dependency referenced by the extracted subgraph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExternalDep {
    /// Human-readable display name (e.g. `printf`, `sub_401200`).
    pub display_name: String,
    /// Valid C identifier used in emitted calls and extern declarations.
    pub c_ident: String,
    /// Image import table index when this dependency is an import.
    pub import_index: Option<u32>,
    /// Reason this callee was kept external (`"import"`, `"library"`, `"depth-limit"`, `"function-limit"`).
    pub kind: &'static str,
}

/// Per-function call observations captured during closure collection.
#[derive(Clone, Debug, Default)]
pub(crate) struct FuncCallNotes {
    /// External imports called directly or via import thunks.
    pub external_imports: Vec<String>,
    /// Local or library functions called that were NOT included in the extracted set.
    pub unextracted_callees: Vec<(String, &'static str)>,
    /// Count of indirect call sites (excluding import slot calls).
    pub indirect_calls: u32,
}

/// Collected extraction subgraph in topological/address order (callees before callers).
#[derive(Clone, Debug)]
pub(crate) struct Closure {
    /// Functions to extract, sorted in deterministic topological order (callees first,
    /// ties broken by ascending entry VA).
    pub ordered: Vec<FuncId>,
    /// External dependencies (imports, library thunks, depth/limit-cut callees), deduplicated
    /// and sorted by C identifier.
    pub external_deps: Vec<ExternalDep>,
    /// Per-extracted-function call facts for honest verification verdicts.
    pub call_notes: FxHashMap<FuncId, FuncCallNotes>,
}

/// Collects `root` and its transitive local callees up to `max_depth` and `max_functions`.
pub(crate) fn collect_closure(
    session: &Session,
    root: FuncId,
    max_depth: usize,
    max_functions: usize,
) -> Result<Closure, String> {
    let program = session.program();
    if root.index() >= program.num_functions() {
        return Err(format!(
            "function id {} out of range (program has {} functions)",
            root.index(),
            program.num_functions()
        ));
    }
    let root_func = program.function(root);
    let names = session.names();
    if root_func.thunk_import().is_some() {
        return Err(format!(
            "cannot extract import thunk `{}` at {}",
            names.function(root),
            root_func.entry()
        ));
    }

    let limit = max_functions.max(1);
    let mut visited: FxHashSet<FuncId> = FxHashSet::default();
    let mut bfs_order: Vec<FuncId> = Vec::new();
    let mut queue: VecDeque<(FuncId, usize)> = VecDeque::new();

    visited.insert(root);
    bfs_order.push(root);
    queue.push_back((root, 0));

    // Phase 1: BFS up to max_depth and max_functions, collecting only local functions.
    while let Some((fid, depth)) = queue.pop_front() {
        if depth >= max_depth || bfs_order.len() >= limit {
            continue;
        }
        // Sort direct callees by ascending entry VA for deterministic selection when capped.
        let mut callees: Vec<FuncId> = program
            .callees(fid)
            .iter()
            .map(|e| e.function())
            .collect();
        callees.sort_unstable_by_key(|&c| program.function(c).entry().0);
        callees.dedup();

        for cid in callees {
            if visited.contains(&cid) {
                continue;
            }
            if is_external_callee(session, cid, root) {
                continue;
            }
            if bfs_order.len() >= limit {
                break;
            }
            visited.insert(cid);
            bfs_order.push(cid);
            queue.push_back((cid, depth + 1));
        }
    }

    // Phase 2: Record external deps & per-function call notes across the final extracted set.
    let mut ext_by_ident: FxHashMap<String, ExternalDep> = FxHashMap::default();
    let mut call_notes: FxHashMap<FuncId, FuncCallNotes> = FxHashMap::default();

    for &fid in &bfs_order {
        let func = program.function(fid);
        let mut notes = FuncCallNotes::default();

        // Direct call sites (imports, indirect calls).
        for (site, target) in func.call_sites() {
            if let Some(import_idx) = program.import_at(site) {
                let dep = make_import_dep(session, import_idx);
                if !notes.external_imports.contains(&dep.display_name) {
                    notes.external_imports.push(dep.display_name.clone());
                }
                ext_by_ident.entry(dep.c_ident.clone()).or_insert(dep);
            } else if target.is_none() {
                notes.indirect_calls += 1;
            }
        }

        // Direct & tail call edges in the call graph.
        let mut edges: Vec<FuncId> = program.callees(fid).iter().map(|e| e.function()).collect();
        edges.sort_unstable_by_key(|&c| program.function(c).entry().0);
        edges.dedup();

        for cid in edges {
            if visited.contains(&cid) {
                continue;
            }
            let callee = program.function(cid);
            if let Some(import_idx) = callee.thunk_import() {
                let dep = make_import_dep(session, import_idx);
                if !notes.external_imports.contains(&dep.display_name) {
                    notes.external_imports.push(dep.display_name.clone());
                }
                ext_by_ident.entry(dep.c_ident.clone()).or_insert(dep);
                continue;
            }

            let kind = if callee.source() == Source::ImportStub {
                "import"
            } else if is_library_or_dispatch(session, cid) {
                "library"
            } else if bfs_order.len() >= limit {
                "function-limit"
            } else {
                "depth-limit"
            };

            let display_name = names.function(cid).to_string();
            let c_ident = func_c_ident(session, cid);
            if kind == "import" {
                if !notes.external_imports.contains(&display_name) {
                    notes.external_imports.push(display_name.clone());
                }
            } else if !notes.unextracted_callees.iter().any(|(n, _)| n == &display_name) {
                notes.unextracted_callees.push((display_name.clone(), kind));
            }

            ext_by_ident.entry(c_ident.clone()).or_insert(ExternalDep {
                display_name,
                c_ident,
                import_index: None,
                kind,
            });
        }

        call_notes.insert(fid, notes);
    }

    // Phase 3: Topological sort (callees before callers), breaking cycles and ties by ascending VA.
    let ordered = topo_sort_by_va(session, &bfs_order, &visited);

    let mut external_deps: Vec<ExternalDep> = ext_by_ident.into_values().collect();
    external_deps.sort_by(|a, b| a.display_name.cmp(&b.display_name).then(a.c_ident.cmp(&b.c_ident)));

    Ok(Closure {
        ordered,
        external_deps,
        call_notes,
    })
}

/// Returns true if `cid` should NOT be pulled into the local extraction closure.
fn is_external_callee(session: &Session, cid: FuncId, root: FuncId) -> bool {
    if cid == root {
        return false;
    }
    let func = session.program().function(cid);
    if func.thunk_import().is_some() || func.source() == Source::ImportStub {
        return true;
    }
    is_library_or_dispatch(session, cid)
}

fn is_library_or_dispatch(session: &Session, cid: FuncId) -> bool {
    let func = session.program().function(cid);
    if func.thunk() == Some(Thunk::JumpRax) {
        return true;
    }
    let fn_name = session.names().function_name(cid);
    matches!(fn_name.source, Some(NameSource::Import | NameSource::Library))
}

fn make_import_dep(session: &Session, import_idx: u32) -> ExternalDep {
    let names = session.names();
    let display_name = match session.image().import_by_index(import_idx) {
        Some(imp) => {
            if imp.name.is_empty() {
                match imp.ordinal {
                    Some(ord) => format!("ordinal_{ord}"),
                    None => format!("import_{import_idx}"),
                }
            } else {
                imp.name.to_string()
            }
        }
        None => format!("import_{import_idx}"),
    };
    let c_ident = session
        .image()
        .import_by_index(import_idx)
        .and_then(|imp| names.forms(imp.name).map(|f| f.ident.to_string()))
        .unwrap_or_else(|| sanitize_c_ident(&display_name));
    ExternalDep {
        display_name,
        c_ident,
        import_index: Some(import_idx),
        kind: "import",
    }
}

/// Returns the C identifier used by fast-decomp's emitter for function `id`.
pub(crate) fn func_c_ident(session: &Session, id: FuncId) -> String {
    let names = session.names();
    match names.function_name(id).forms {
        Some(forms) => forms.ident.to_string(),
        None => names.function(id).to_string(),
    }
}

/// Sanitizes an arbitrary symbol string into a valid C identifier.
pub(crate) fn sanitize_c_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 1);
    for (i, ch) in raw.chars().enumerate() {
        let valid = if i == 0 {
            ch.is_ascii_alphabetic() || ch == '_'
        } else {
            ch.is_ascii_alphanumeric() || ch == '_'
        };
        if valid {
            out.push(ch);
        } else {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
                out.push(ch);
            } else {
                out.push('_');
            }
        }
    }
    if out.is_empty() {
        out.push_str("_ext_fn");
    }
    out
}

/// Post-order DFS topological sort (callees first, callers after), visiting nodes and edges
/// in ascending entry VA order so the result is deterministic and breaks cycles cleanly.
fn topo_sort_by_va(
    session: &Session,
    nodes: &[FuncId],
    in_set: &FxHashSet<FuncId>,
) -> Vec<FuncId> {
    let program = session.program();
    let mut by_va: Vec<FuncId> = nodes.to_vec();
    by_va.sort_unstable_by_key(|&id| program.function(id).entry().0);

    let mut state: FxHashMap<FuncId, u8> = FxHashMap::default(); // 0=unvisited, 1=visiting, 2=done
    let mut out = Vec::with_capacity(by_va.len());

    fn dfs(
        id: FuncId,
        session: &Session,
        in_set: &FxHashSet<FuncId>,
        state: &mut FxHashMap<FuncId, u8>,
        out: &mut Vec<FuncId>,
    ) {
        if state.get(&id).copied().unwrap_or(0) != 0 {
            return;
        }
        state.insert(id, 1);
        let program = session.program();
        let mut callees: Vec<FuncId> = program
            .callees(id)
            .iter()
            .map(|e| e.function())
            .filter(|c| in_set.contains(c) && *c != id)
            .collect();
        callees.sort_unstable_by_key(|&c| program.function(c).entry().0);
        callees.dedup();
        for c in callees {
            if state.get(&c).copied().unwrap_or(0) == 0 {
                dfs(c, session, in_set, state, out);
            }
        }
        state.insert(id, 2);
        out.push(id);
    }

    for &id in &by_va {
        dfs(id, session, in_set, &mut state, &mut out);
    }
    out
}
