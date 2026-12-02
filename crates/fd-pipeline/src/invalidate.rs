//! What a project change invalidates in a resident session (`docs/reference/SERVE.md`, PROJECT.md
//! section 13): which parts of the session to recompute, and which functions' texts may have
//! changed. The rules are conservative: a function they list may print the same text again
//! (`Resident::changes_since` prints it to know), a function they miss is a bug that the
//! session reports when it notices it (`Resident::missed`).
//!
//! Per function the session keeps hashes ("keys") of what the project contributes to its text:
//! its own records with the types they name, and what its anchors decided (the callees' anchors
//! it sees, the structure each view prints as, with that structure's layout, the project pass's
//! tags, the class fields its views print). A change of either key invalidates the text. Names
//! are diffed separately: a function or global whose name changed invalidates the texts that
//! mention it (callers, users of its address, virtual calls through its slots, the methods its
//! virtual calls reach, its funclets).

use std::collections::BTreeSet;

use fd_core::Va;
use fd_discover::FuncId;
use fd_project::ctype::{RecordId, TypeId, TypeStore};
use fd_project::{Project, Prop, Subject};

use crate::resident::text_hash;
use crate::session::Session;

/// A hash built from parts; nothing added hashes to 0 (so "no contribution" compares equal
/// with or without a project).
#[derive(Default)]
pub(crate) struct Key {
    h: u64,
    any: bool,
}

impl Key {
    pub(crate) fn add(&mut self, part: u64) {
        self.any = true;
        self.h = (self.h.rotate_left(7) ^ part).wrapping_mul(0x0100_0000_01b3);
    }

    pub(crate) fn text(&mut self, text: &str) {
        self.add(text_hash(text));
    }

    pub(crate) fn finish(&self) -> u64 {
        if self.any { self.h | 1 } else { 0 }
    }
}

/// Per record of `store`: a hash of everything a text can print of it (its name, size, every
/// leaf with its offset, width, path, kind and spelled type, an enum leaf's enumerators, the
/// name of the structure a pointer leaf points to, the members' comments). Record ids are
/// those of `store`: compare fingerprints by name across stores.
pub(crate) fn record_fingerprints(store: &TypeStore) -> Vec<u64> {
    use fd_project::ctype::layout::{LeafKind, flexible_tail, leaves};
    (0..store.records.len())
        .map(|r| {
            let id = RecordId(r as u32);
            let record = store.record(id);
            let mut key = Key::default();
            key.text(&format!(
                "{} {} {:?} {:?} {:?} {}",
                record.name,
                record.is_union,
                record.size,
                record.declared_size,
                flexible_tail(store, id).map(|t| (t.0, t.2, t.3.to_string())),
                record.members.len()
            ));
            for m in &record.members {
                if let Some(c) = &m.comment {
                    key.text(c);
                }
            }
            for leaf in leaves(store, id) {
                key.text(&format!("{} {} {} {}", leaf.offset, leaf.bits, leaf.path, store.spell(leaf.ty)));
                match leaf.kind {
                    LeafKind::Enum(e) => key.add(enum_fingerprint(store, e)),
                    other => key.text(&format!("{other:?}")),
                }
                if let Some(p) = store.pointee_record(leaf.ty) {
                    key.text(&store.record(p).name);
                }
            }
            key.finish()
        })
        .collect()
}

fn enum_fingerprint(store: &TypeStore, e: fd_project::ctype::EnumId) -> u64 {
    let e = store.enumeration(e);
    text_hash(&format!("{} {} {:?} {}", e.name, e.flags, e.values, store.spell(e.underlying)))
}

/// A hash of type `ty` as a text can show it: its spelling, an enum's enumerators, the
/// fingerprint of the structure it is or points to.
pub(crate) fn type_fingerprint(store: &TypeStore, records: &[u64], ty: TypeId) -> u64 {
    let mut key = Key::default();
    key.text(&store.spell(ty));
    if let Some(e) = store.as_enum(ty) {
        key.add(enum_fingerprint(store, e));
    }
    for r in [store.as_record(ty), store.pointee_record(ty)].into_iter().flatten() {
        key.add(records.get(r.0 as usize).copied().unwrap_or(0));
    }
    key.finish()
}

/// A hash of the whole store as texts can see it (records by name, enums, typedefs).
pub(crate) fn store_fingerprint(store: &TypeStore, records: &[u64]) -> u64 {
    let mut key = Key::default();
    let mut named: Vec<(&str, u64)> =
        store.records.iter().zip(records).map(|(r, &fp)| (r.name.as_str(), fp)).collect();
    named.sort_unstable();
    for (name, fp) in named {
        key.text(name);
        key.add(fp);
    }
    for (k, e) in store.enums.iter().enumerate() {
        key.text(&e.name);
        key.add(enum_fingerprint(store, fd_project::ctype::EnumId(k as u32)));
    }
    for (name, ty, _) in &store.typedefs {
        key.text(name);
        key.text(&store.spell(*ty));
    }
    key.finish()
}

/// The key of function `id`'s own records: its name, signature (with the types it names),
/// comment, parameters, frame names and line comments (0: none).
pub(crate) fn own_key(session: &Session, records: &[u64], id: FuncId) -> u64 {
    let Some(bound) = session.project() else { return 0 };
    let Some(user) = bound.func(id) else { return 0 };
    let store = bound.store();
    let mut key = Key::default();
    if let Some(name) = &user.name {
        key.text(name);
    }
    if let Some(comment) = &user.comment {
        key.text(comment);
    }
    if let Some(sig) = &user.sig {
        key.text(&crate::project::spell_sig(store, &sig.sig));
        key.text(&format!("{:?} {:?} {:?}", sig.result.map(|r| r.0), sig.hidden_result, sig.unplaced));
        for p in &sig.params {
            key.text(&format!("{:?} {:?} {} {:?}", p.loc, p.name, p.index, p.part));
            key.add(type_fingerprint(store, records, p.ty));
        }
        if let Some((_, ty)) = sig.result {
            key.add(type_fingerprint(store, records, ty));
        }
    }
    for (index, name, ty) in &user.params {
        key.text(&format!("{index} {name:?}"));
        if let Some(ty) = ty {
            key.add(type_fingerprint(store, records, *ty));
        }
    }
    for (offset, name) in &user.frames {
        key.text(&format!("{offset} {name}"));
    }
    for (va, text) in &user.lines {
        key.text(&format!("{va} {text}"));
    }
    key.finish()
}

/// Per function, a hash of its names as texts print them (0 never: every function has one).
pub(crate) fn name_keys(session: &Session) -> Vec<u64> {
    use rayon::prelude::*;
    let names = session.names();
    let n = session.program().num_functions();
    session.pool().install(|| {
        (0..n)
            .into_par_iter()
            .map(|f| {
                let id = FuncId::from_u32(f as u32);
                let name = names.function_name(id);
                let mut key = Key::default();
                key.text(&names.function(id).to_string());
                if let Some(forms) = name.forms {
                    key.text(forms.raw);
                    key.text(forms.full);
                    key.text(forms.short);
                    key.text(forms.ident);
                }
                key.text(name.source.map_or("-", crate::names::NameSource::name));
                key.finish()
            })
            .collect()
    })
}

/// The project's named globals with the identifier they print as, by address.
pub(crate) fn global_names(session: &Session) -> Vec<(u64, String)> {
    let Some(bound) = session.project() else { return Vec::new() };
    let names = session.names();
    let mut out: Vec<(u64, String)> = bound
        .globals()
        .filter(|(_, g)| g.name.is_some())
        .map(|(va, _)| (va, names.data_ident(Va(va)).unwrap_or("").to_string()))
        .collect();
    out.sort();
    out
}

/// What changed between two projects' records, by kind.
#[derive(Default, Debug)]
pub(crate) struct Diff {
    /// Addresses of the function-keyed subjects (`func`, `local`) and instructions (`line`)
    /// whose records changed.
    pub functions: BTreeSet<u64>,
    pub lines: BTreeSet<u64>,
    /// A function's or a global's name changed.
    pub names: bool,
    /// A record that anchors or types something changed (`sig`, a parameter's or a global's
    /// `type`, a field record).
    pub types: bool,
    /// Imported C register/constant definitions (`defs.jsonl`) changed.
    pub defs: bool,
}

/// The records that differ between `old` and `new` (the line that set them aside).
pub(crate) fn diff(old: Option<&Project>, new: Option<&Project>) -> Diff {
    let empty = std::collections::BTreeMap::new();
    let a = old.map_or(&empty, |p| &p.state);
    let b = new.map_or(&empty, |p| &p.state);
    let mut out = Diff::default();
    let same = |x: &fd_project::Assertion, y: &fd_project::Assertion| {
        (&x.value, &x.by, &x.note, &x.fp, x.size) == (&y.value, &y.by, &y.note, &y.fp, y.size)
    };
    let mut note = |subject: &Subject, prop: Prop| {
        match subject {
            Subject::Func(a) => {
                out.functions.insert(*a);
            }
            Subject::Param { func, .. } | Subject::Frame { func, .. } => {
                out.functions.insert(*func);
            }
            Subject::Line(a) => {
                out.lines.insert(*a);
            }
            Subject::Global(_) | Subject::Field { .. } => {}
        }
        if prop == Prop::Name && matches!(subject, Subject::Func(_) | Subject::Global(_)) {
            out.names = true;
        }
        if prop == Prop::Sig || prop == Prop::Type || matches!(subject, Subject::Field { .. }) {
            out.types = true;
        }
    };
    for (key, x) in a {
        if b.get(key).is_none_or(|y| !same(x, y)) {
            note(&key.0, key.1);
        }
    }
    for (key, _) in b.iter().filter(|(k, _)| !a.contains_key(k)) {
        note(&key.0, key.1);
    }
    let empty_defs = fd_project::DefTable::default();
    let old_defs = old.map_or(&empty_defs, |p| &p.defs);
    let new_defs = new.map_or(&empty_defs, |p| &p.defs);
    if old_defs != new_defs {
        out.defs = true;
    }
    out
}

/// The functions whose text mentions one of `functions` or `globals` by name (the function
/// itself included): its callers, the users of its address, the virtual calls through the
/// slots it holds and the other functions of those slots, the methods its own virtual calls
/// reach, its funclets and its parent; the users of a global (any address of a sized one).
pub(crate) fn name_mentions(session: &Session, functions: &[FuncId], globals: &[u64]) -> BTreeSet<FuncId> {
    let program = session.program();
    let mut out = BTreeSet::new();
    let index = session.data.get();
    let vcalls = session.vcalls.get();
    let classes = session.class_index();
    // The classes of a slot's hierarchy: the subtree of its root along the primary bases.
    let family = |c: fd_classes::ClassId| -> Vec<fd_classes::ClassId> {
        let mut root = c;
        for _ in 0..64 {
            match classes.bases(root).first() {
                Some(b) if b.offset == Some(0) => root = b.class,
                _ => break,
            }
        }
        classes.subtree(root)
    };
    for &f in functions {
        out.insert(f);
        let entry = program.function(f).entry();
        out.extend(program.callers(f).iter().map(|e| e.function()));
        if let Some(index) = index {
            out.extend(index.uses_at(entry.0).map(|x| FuncId::from_u32(x.function)));
        }
        out.extend(session.funclets_of(f).iter().map(|e| e.1));
        if let Some((parent, _)) = program.function(f).funclet() {
            out.insert(parent);
        }
        for role in classes.roles(entry.0) {
            let fd_classes::Role::Slot { class, table, slot } = role else { continue };
            let Some(offset) = classes.tables(class).get(table as usize).map(|t| t.offset) else { continue };
            for c in family(class) {
                if let Some(t) = classes.table(c, offset)
                    && let Some(s) = classes.slots(t).get(slot as usize)
                    && let Some(g) = program.function_at(Va(s.function))
                {
                    out.insert(g);
                }
                if let Some(vcalls) = vcalls {
                    out.extend(vcalls.at_slot(c.0, offset, slot).map(|s| FuncId::from_u32(s.function)));
                }
            }
        }
        if let Some(vcalls) = vcalls {
            for site in vcalls.of_function(f.index() as u32) {
                let Some(class) = site.class() else { continue };
                for (_, target) in classes.implementations(fd_classes::ClassId(class), site.offset, site.slot)
                {
                    out.extend(program.function_at(Va(target)));
                }
            }
        }
    }
    if let Some(index) = index {
        for &va in globals {
            let end = index.global(va).map_or(va + 1, |g| va + g.size.max(1));
            out.extend(index.uses_in(va, end).map(|x| FuncId::from_u32(x.function)));
        }
    }
    out
}
