//! The analysis's presentation facts as `fd_emit::Facts` (EMIT.md section 6): from the interface
//! stage (`fd_analysis::interface::Interface`, INTERFACE.md section 3) the parameters, the
//! result, every call's arguments and results and the `likely` marks; from the type stage
//! (`fd_analysis::types::Types`, TYPES.md) the types of the parameters, the result and the values
//! the text keeps in variables, and the structures their pointers reach (`p->f0x8_64`).
//!
//! A parameter narrower than its register gets `TypeHint::Int` of its width (fd-emit declares
//! it so when nothing reads more; signed when the type stage says so, else `Bits`), an argument
//! whose location was not found written becomes an `UnsetArg`, a removable prepared
//! stack-argument store a `CallFact::removable_stores` entry, and `Interface::variadic`
//! `Facts::variadic`.
//!
//! What does not map (the header comment's signature line shows it instead):
//! - `CallArgs::variadic_from`: no field;
//! - a 128-bit vector register used as a `double` keeps its vector type;
//! - void because no caller uses the value (`FuncResult::by_demand`) prints like a proven void,
//!   marked `likely`;
//! - the pointee of a pointer that reaches no structure (`uint32_t *`): `TypeHint::Ptr` names a
//!   structure or nothing (`void *`); a structure field's own type (a pointer, a float): fields
//!   print as the unsigned integer of their width, which is what the emitter reads them as.

use std::fmt::Write;

use fd_analysis::interface::{CalleeKind, Evidence, Interface, Loc, ResultKind, ValueClass};
use fd_analysis::types::{Kind, Records, Tag, Types, ValueType, field_name};
use fd_classes::{ClassId, ClassIndex};
use fd_emit::{
    CallFact, EnumFact, Facts, FieldFact, ParamFact, ParamLoc, ResultFact, StructFact, TypeHint, UnsetArg,
    ValueFact, VcallFact, VptrFact,
};

use crate::classtypes::ClassTypes;
use fd_ir::{Inst, RegId};

/// Per call: the call, its ranges in `args`, `results`, `unset`, `stores`, `narrow` and
/// `narrow_likely`, likely,
/// and what it is as a virtual call.
type CallRanges = (Inst, [(u32, u32); 6], [bool; 2], Option<VcallFact>, Option<u32>);

/// Per structure: its name's range in `names`, its fields' range in `fields`, its class, and
/// the spelling of a pointer to it when it is no structure (a project's `const char *`).
type StructEntry = ((u32, u32), (u32, u32), Option<ClassId>, Option<(u32, u32)>);

/// Per field: offset, width, name range in `names`, a float, the float member's name range.
type FieldEntry = (u32, u16, (u32, u32), bool, Option<(u32, u32)>);

/// What a project (`docs/reference/PROJECT.md`) adds to one function's facts.
#[derive(Clone, Copy)]
pub(crate) struct UserCtx<'a> {
    pub bound: &'a crate::project::Bound,
    /// The project's facts about this function.
    pub func: Option<&'a crate::project::UserFunc>,
    /// Per view of the type stage (`Types::views`): the project's structure it is.
    pub views: &'a [Option<fd_project::ctype::RecordId>],
    /// Whether an identifier is some name of the image (a parameter or local must not shadow
    /// one the text uses).
    pub taken: &'a dyn Fn(&str) -> bool,
}

/// What applying the project to one function found, for its header.
#[derive(Clone, Debug, Default)]
pub(crate) struct UserReport {
    /// Accesses of a project's structure printed through its members.
    pub fields: u32,
    /// Accesses printed raw: they overlap a member without being it, or lie beyond the size.
    pub raw: Vec<String>,
    /// Recovered fields in the gaps of a project's structure: (record, offset, bits, float).
    pub gaps: Vec<(fd_project::ctype::RecordId, u32, u16, bool)>,
    /// Names the text could not use as written, and other notes.
    pub notes: Vec<String>,
}

/// What the class model adds to the facts (CLASSES.md part 2).
#[derive(Clone, Copy)]
pub(crate) struct ClassCtx<'a> {
    pub index: &'a ClassIndex,
    pub types: &'a ClassTypes,
    /// The class the flow shows the function a method of (CLASSES.md section 14b).
    pub method: Option<ClassId>,
}

/// Reused buffers of the conversion (one per worker): no allocation in steady state.
#[derive(Default)]
pub(crate) struct FactBuffers {
    params: Vec<ParamFact<'static>>,
    /// Per parameter: the range in `names` of its name from the debug information (empty: none).
    param_names: Vec<(u32, u32)>,
    calls: Vec<CallRanges>,
    args: Vec<Inst>,
    results: Vec<RegId>,
    unset: Vec<UnsetArg>,
    stores: Vec<Inst>,
    narrow: Vec<(RegId, u16)>,
    narrow_likely: Vec<(RegId, u16)>,
    variadic: bool,
    /// The parameter list's status: its evidence, the argument registers the summary reads that
    /// it leaves out, and where they go (`Interface::params_extra_why`).
    params_status: (Evidence, fd_ir::RegSet, u8),
    result: Vec<RegId>,
    result_fact: Option<(bool, Option<TypeHint>, u16)>,
    values: Vec<ValueFact<'static>>,
    /// Per structure: its name's range in `names`, its fields' range in `fields`, its class.
    structs: Vec<StructEntry>,
    /// (call, virtual call) of the function's virtual calls, sorted.
    vcalls: Vec<(Inst, VcallFact)>,
    /// (call, its receiver: the object passed as the first argument), sorted.
    receivers: Vec<(Inst, Inst)>,
    /// Per field: offset, width, name range in `names`, a float, the float member's name.
    fields: Vec<FieldEntry>,
    /// A project's comments by address and names of frame objects (ranges in `names`).
    comments: Vec<(fd_core::Va, (u32, u32))>,
    frame_names: Vec<(i64, (u32, u32))>,
    /// The project's enums this function's values have: their ids, their constants (value,
    /// name range) per enum (range in `enum_values`, flags), the inputs and fields of their types.
    enum_ids: Vec<fd_project::ctype::EnumId>,
    enum_values: Vec<(u64, (u32, u32))>,
    enum_ranges: Vec<((u32, u32), bool)>,
    enum_inputs: Vec<(RegId, u32)>,
    enum_fields: Vec<(u32, u32, u16, u32)>,
    /// The structures that are classes, and the common bases of their pairs
    /// (`Facts::class_structs`, `Facts::class_joins`).
    class_structs: Vec<u32>,
    class_joins: Vec<(u32, u32, u32)>,
    /// What the project's facts did (for the header).
    pub(crate) user: UserReport,
    names: String,
    /// The allocations of the lists `facts` fills, kept across functions.
    spare: Lists<'static>,
}

/// The lists a `Facts` borrows that borrow the buffers themselves.
#[derive(Default)]
pub(crate) struct Lists<'a> {
    pub params: Vec<ParamFact<'a>>,
    pub calls: Vec<CallFact<'a>>,
    pub fields: Vec<FieldFact<'a>>,
    pub structs: Vec<StructFact<'a>>,
    pub vptrs: Vec<VptrFact<'a>>,
    pub comments: Vec<(fd_core::Va, &'a str)>,
    pub frame_names: Vec<(i64, &'a str)>,
    pub enum_values: Vec<(u64, &'a str)>,
    pub enums: Vec<EnumFact<'a>>,
}

fn type_hint(class: ValueClass, bits: u16) -> Option<TypeHint> {
    match class {
        ValueClass::Pointer => Some(TypeHint::Ptr { pointee: None }),
        ValueClass::Float if bits == 32 || bits == 64 => Some(TypeHint::Float),
        _ => None,
    }
}

/// The emitter's hint for a type of the type stage, on a value of `bits` bits.
fn value_hint(vt: &ValueType, bits: u32) -> Option<TypeHint> {
    match vt.kind {
        Kind::Ptr if bits == 64 => Some(TypeHint::Ptr { pointee: vt.pointee }),
        Kind::Float if matches!(bits, 32 | 64) => Some(TypeHint::Float),
        Kind::Int if vt.signed && matches!(bits, 8 | 16 | 32 | 64) => {
            Some(TypeHint::Int { bits: bits as u16, signed: true })
        }
        _ => None,
    }
}

impl std::fmt::Debug for FactBuffers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FactBuffers")
    }
}

/// A parameter as the text declares it.
#[derive(Clone, Debug)]
pub(crate) struct PrintedParam<'a> {
    pub loc: ParamLoc,
    pub name: Option<&'a str>,
    pub likely: bool,
}

impl FactBuffers {
    /// The parameters of the last function filled, as the text declares them.
    /// See `params_status`.
    pub(crate) fn params_status(&self) -> (Evidence, fd_ir::RegSet, u8) {
        self.params_status
    }

    pub(crate) fn printed_params(&self) -> impl Iterator<Item = PrintedParam<'_>> {
        self.params.iter().zip(&self.param_names).map(|(p, &name)| PrintedParam {
            loc: p.loc,
            name: p.name.or_else(|| (name.1 != 0).then(|| self.name(name))),
            likely: p.likely,
        })
    }

    /// The result of the last function filled: its registers (empty: `void`) and whether it is
    /// `likely`; `None` when the analysis said nothing.
    pub(crate) fn printed_result(&self) -> Option<(&[RegId], bool)> {
        self.result_fact.map(|(likely, _, _)| (&self.result[..], likely))
    }

    /// Converts `interface` and `types` (instruction ids of the analysed function `func`);
    /// `debug_name` gives the name the debug information has for the parameter in an argument
    /// register (a prototype's name wins). `copies` are the blocks copied after the analysis
    /// (`fd_opt::UnthreadScratch::copies`): what is known of an instruction holds for its copy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill<'d>(
        &mut self,
        func: &fd_ir::Function,
        abi: &fd_ir::AbiDesc,
        interface: &Interface,
        types: &Types,
        records: &Records,
        classes: Option<ClassCtx<'_>>,
        debug_name: impl Fn(RegId) -> Option<&'d str>,
        copies: fd_opt::Copies<'_>,
        user: Option<UserCtx<'_>>,
    ) {
        self.names.clear();
        self.user = UserReport::default();
        self.comments.clear();
        self.frame_names.clear();
        self.enum_ids.clear();
        self.enum_values.clear();
        self.enum_ranges.clear();
        self.enum_inputs.clear();
        self.enum_fields.clear();
        self.vcalls.clear();
        self.receivers.clear();
        for v in &types.vcalls {
            // A proven receiver: the function its table's slot holds (the IR calls exactly that
            // slot's value, read-only memory: premise P5).
            let (resolved, table) = classes
                .map(|cx| crate::classtypes::ClassModel { index: cx.index, types: cx.types }.resolve(v))
                .unwrap_or((None, None));
            let (resolved, table) = (resolved.map(fd_core::Va), table.map(|t| t.0));
            self.vcalls.push((v.call, VcallFact { slot: v.slot, resolved, table }));
            self.receivers.push((v.call, v.receiver));
        }
        self.receivers.sort_unstable_by_key(|v| v.0);
        self.vcalls.sort_unstable_by_key(|v| v.0);
        self.params.clear();
        self.param_names.clear();
        for (i, p) in interface.params.iter().enumerate() {
            let loc = match p.loc {
                Loc::Reg(reg) => ParamLoc::Reg(reg),
                Loc::Stack(off) => ParamLoc::Stack(off),
            };
            let bits = match p.loc {
                Loc::Reg(reg) => func.isa().reg(reg).map_or(64, |d| u32::from(d.bits)),
                Loc::Stack(_) => u32::from(p.bits),
            };
            let vt = types.params.get(i);
            let ty = match (p.class, p.loc) {
                // An integer narrower than the 64-bit register or stack word: its own width.
                (ValueClass::Int, _) if matches!(p.bits, 8 | 16 | 32) => match vt {
                    Some(vt) if vt.kind == Kind::Int && vt.signed => {
                        Some(TypeHint::Int { bits: p.bits, signed: true })
                    }
                    _ => Some(TypeHint::Bits(p.bits)),
                },
                _ => vt.and_then(|vt| value_hint(vt, bits)).or_else(|| type_hint(p.class, p.bits)),
            };
            let likely = p.evidence == Evidence::Likely;
            // The object a method works on (its class by its roles in the class model): `this`.
            // (A value only passed to a constructor, the return slot of a method returning a
            // class by value, has a class too but is no `this`.)
            let this = types.this_reg.is_some_and(|r| p.loc == Loc::Reg(r))
                && classes.is_some_and(|cx| {
                    cx.method.is_some() || cx.types.this_class(cx.index, func.va.0).is_some()
                })
                && matches!(ty, Some(TypeHint::Ptr { pointee: Some(view) })
                    if types.views.get(view as usize).is_some_and(|v| v.tag.class_id().is_some()));
            let name = if this { Some("this") } else { p.name };
            self.params.push(ParamFact { loc, ty, name, likely });
            let debug = match (p.name, p.loc) {
                (None, Loc::Reg(reg)) => debug_name(reg),
                _ => None,
            };
            let range = match debug {
                Some(name) => self.push_name(|out| out.push_str(name)),
                None => (0, 0),
            };
            self.param_names.push(range);
        }
        let shape = interface.result.shape;
        self.result.clear();
        self.result_fact = match (shape.kind, shape.reg) {
            // Two registers computed for the result: `__regs_t`, no narrow type.
            (ResultKind::Value, Some(reg)) if interface.result.also.is_some() => {
                self.result.push(reg);
                self.result.extend(interface.result.also);
                Some((shape.evidence == Evidence::Likely, None, 0))
            }
            (ResultKind::Value, Some(reg)) => {
                self.result.push(reg);
                let reg_bits = func.isa().reg(reg).map_or(64, |d| u32::from(d.bits));
                let ty = if reg_is_vector(func.isa(), reg) {
                    let class = if shape.bits == 32 || shape.bits == 64 {
                        ValueClass::Float
                    } else {
                        ValueClass::Int
                    };
                    type_hint(class, shape.bits)
                } else if matches!(shape.bits, 8 | 16 | 32) && u32::from(shape.bits) < reg_bits {
                    // An integer narrower than the register: its own width; without sign
                    // evidence, signed like C's `int`.
                    let signed = matches!(types.result.kind, Kind::Int | Kind::Unknown)
                        && types.result_sign.unwrap_or(true);
                    Some(if signed {
                        TypeHint::Int { bits: shape.bits, signed }
                    } else {
                        TypeHint::Bits(shape.bits)
                    })
                } else {
                    value_hint(&types.result, reg_bits)
                };
                // A float in a vector register: its own width.
                let bits = if reg_is_vector(func.isa(), reg) && matches!(shape.bits, 32 | 64) {
                    shape.bits
                } else {
                    0
                };
                Some((shape.evidence == Evidence::Likely, ty, bits))
            }
            (ResultKind::Void, _) => Some((shape.evidence == Evidence::Likely, None, 0)),
            _ => None,
        };
        self.variadic = interface.variadic;
        self.params_status = (interface.params_evidence, interface.params_extra, interface.params_extra_why);
        self.args.clear();
        self.results.clear();
        self.unset.clear();
        self.stores.clear();
        self.narrow.clear();
        self.narrow_likely.clear();
        self.calls.clear();
        let first_reg = abi.int_args.first().copied();
        for call in &interface.calls {
            let args = interface.shown_args(call);
            let starts = [
                self.args.len(),
                self.results.len(),
                self.unset.len(),
                self.stores.len(),
                self.narrow.len(),
                self.narrow_likely.len(),
            ];
            // A virtual call passes its receiver (the analysis found the object in the first
            // argument register): when the prepared-register guess left it out (it holds the
            // caller's own parameter, passed on), it is the first argument.
            if let Ok(i) = self.receivers.binary_search_by_key(&call.call, |r| r.0)
                && !args.iter().any(|a| matches!(a.loc, Loc::Reg(r) if Some(r) == first_reg))
            {
                self.args.push(self.receivers[i].1);
            }
            for arg in args {
                match arg.value {
                    Some(value) => self.args.push(value),
                    None => {
                        let loc = match arg.loc {
                            Loc::Reg(reg) => ParamLoc::Reg(reg),
                            Loc::Stack(off) => ParamLoc::Stack(off),
                        };
                        let position = (self.args.len() - starts[0]) as u32;
                        self.unset.push(UnsetArg { position, loc, noarg: arg.unread, slot: arg.slot });
                    }
                }
                if let (true, Some(store)) = (arg.store_removable, arg.store) {
                    self.stores.push(store);
                }
                if let (Loc::Reg(reg), 8 | 16 | 32 | 64) = (arg.loc, arg.bits) {
                    self.narrow.push((reg, arg.bits));
                } else if let (Loc::Reg(reg), true) = (arg.loc, arg.unread) {
                    // A position the callee does not read: none of its bits.
                    self.narrow.push((reg, 0));
                }
                if let (Loc::Reg(reg), 8 | 16) = (arg.loc, arg.likely_bits) {
                    self.narrow_likely.push((reg, arg.likely_bits));
                }
            }
            self.results.extend(call.results.iter().flatten());
            // (A presented call keeps the mark of the guessed list it replaces: the text is the
            // same whether the callee's summary was known when the function was analysed.)
            let likely = call.evidence == Evidence::Likely || call.callee == CalleeKind::Unknown;
            let ends = [
                self.args.len(),
                self.results.len(),
                self.unset.len(),
                self.stores.len(),
                self.narrow.len(),
                self.narrow_likely.len(),
            ];
            let ranges = core::array::from_fn(|k| (starts[k] as u32, (ends[k] - starts[k]) as u32));
            let vcall = self.vcalls.binary_search_by_key(&call.call, |v| v.0).ok().map(|i| self.vcalls[i].1);
            // A method or structor of a class: its first argument is its object.
            let this_cast = match (call.target, classes) {
                (Some(target), Some(cx)) => cx.types.this_class(cx.index, target.0).map(|c| c.0),
                _ => None,
            };
            self.calls.push((call.call, ranges, [likely, call.open], vcall, this_cast));
        }
        self.copy_calls(copies);
        self.calls.sort_unstable_by_key(|c| c.0);

        self.values.clear();
        for &(value, vt) in &types.values {
            let Some(ty) = value_hint(&vt, func.ty(value).bits()) else { continue };
            self.values.push(ValueFact {
                value,
                ty: Some(ty),
                name: None,
                likely: vt.evidence == Evidence::Likely,
            });
        }
        let originals = self.values.len();
        // (A block copied again later: the facts of its first copy go to the second one.)
        for map in copies.blocks() {
            for i in 0..self.values.len() {
                let fact = self.values[i];
                if let Some(&(_, copy)) = map.iter().find(|&&(old, _)| old == fact.value) {
                    self.values.push(ValueFact { value: copy, ..fact });
                }
            }
        }
        if self.values.len() > originals {
            self.values.sort_unstable_by_key(|fact| fact.value);
        }
        self.structs.clear();
        self.fields.clear();
        for view in &types.views {
            let library = view.tag.record().and_then(|r| records.get(r)).map(|r| r.name);
            let class = view.tag.class_id().map(ClassId).filter(|_| classes.is_some());
            let class_name = class.zip(classes).map(|(c, cx)| cx.types.tag(c));
            let record = user.and_then(|u| Some((u, u.views.get(self.structs.len())?.as_ref()?)));
            if let Some((u, &r)) = record
                && class.is_none()
            {
                self.user_struct(u, r, types, view);
                continue;
            }
            let name = self.push_name(|out| struct_name(out, view.tag, library.or(class_name)));
            let f0 = self.fields.len() as u32;
            for field in types.view_fields(view) {
                // The vtable pointer of a class layout is no integer field (the text reads and
                // writes it through `p->vt`); narrower accesses there print raw.
                if let (Some(c), Some(cx)) = (class, classes)
                    && cx.types.overlaps_vptr(c, field.offset, field.bits)
                {
                    continue;
                }
                // A class whose structure the project declares names its fields.
                let user =
                    class.zip(classes).and_then(|(c, cx)| cx.types.user_field(c, field.offset, field.bits));
                let name = self.push_name(|out| match (user, field.name) {
                    (Some((name, _)), _) => out.push_str(name),
                    (None, Some(name)) => out.push_str(name),
                    (None, None) => field_name(out, field.offset, field.bits),
                });
                let float_name = user.and_then(|u| u.1).map(|f| self.push_name(|out| out.push_str(f)));
                let float = float_name.is_some()
                    || field.kind == Kind::Float
                        && field.name.is_none()
                        && user.is_none()
                        && matches!(field.bits, 32 | 64);
                self.fields.push((field.offset, field.bits, name, float, float_name));
            }
            self.structs.push((name, (f0, self.fields.len() as u32 - f0), class, None));
        }
        self.join_classes(classes);
        if let Some(u) = user {
            self.apply_user(func, abi, interface, types, u);
        }
    }

    /// The common bases of the function's class structures, for the variables that hold
    /// objects of several of them (`Facts::pointee_join`). A base that is no structure of the
    /// function becomes one without fields: accesses through such a variable print by offset.
    fn join_classes(&mut self, classes: Option<ClassCtx<'_>>) {
        /// More class structures than this in one function get no joins (their variables
        /// holding several classes are `void *`).
        const MAX_CLASSES: usize = 32;
        self.class_structs.clear();
        self.class_joins.clear();
        let Some(cx) = classes else { return };
        let mut list: Vec<(u32, ClassId)> = Vec::new();
        for (i, entry) in self.structs.iter().enumerate() {
            if let Some(c) = entry.2 {
                list.push((i as u32, c));
            }
        }
        self.class_structs.extend(list.iter().map(|e| e.0));
        if list.len() < 2 || list.len() > MAX_CLASSES {
            return;
        }
        let mut a = 0;
        while a < list.len() {
            for b in 0..a {
                let (ea, ca) = list[a];
                let (eb, cb) = list[b];
                let Some(j) = crate::classflow::join(cx.types, ca, cb) else { continue };
                let entry = match list.iter().find(|e| e.1 == j) {
                    Some(e) => e.0,
                    None if list.len() < MAX_CLASSES => {
                        let name =
                            self.push_name(|out| struct_name(out, Tag::class(j.0), Some(cx.types.tag(j))));
                        let entry = self.structs.len() as u32;
                        self.structs.push((name, (self.fields.len() as u32, 0), Some(j), None));
                        self.class_structs.push(entry);
                        list.push((entry, j));
                        entry
                    }
                    None => continue,
                };
                self.class_joins.push((ea.min(eb), ea.max(eb), entry));
            }
            a += 1;
        }
        self.class_joins.sort_unstable();
    }

    /// A view that is a project's structure: its accesses named by the structure's members
    /// (the leaf of their offset and width), recovered names in its gaps, the rest raw.
    fn user_struct(
        &mut self,
        u: UserCtx<'_>,
        r: fd_project::ctype::RecordId,
        types: &Types,
        view: &fd_analysis::types::StructView,
    ) {
        use fd_project::ctype::layout::{LeafKind, extent, leaves};
        let store = u.bound.store();
        let name = self.push_name(|out| out.push_str(&fd_project::ctype::ident_of(&store.record(r).name)));
        let size = extent(store, r);
        // Only `@size(N)` makes an access beyond the members wrong.
        let sized = store.record(r).declared_size.is_some();
        let all = leaves(store, r);
        let f0 = self.fields.len() as u32;
        for field in types.view_fields(view) {
            let (offset, bits) = (u64::from(field.offset), field.bits);
            let end = offset + u64::from(bits / 8).max(1);
            let found = fd_project::ctype::layout::leaves_at(store, r, offset, bits);
            let exact: Vec<&fd_project::ctype::layout::Leaf> = found.iter().collect();
            let float_leaf = exact.iter().find(|l| l.kind == LeafKind::Float).copied();
            let int_leaf = exact.iter().find(|l| l.kind != LeafKind::Float).copied();
            if let Some(leaf) = int_leaf.or(float_leaf) {
                // A float member is declared as a union of `<name>_bits` and the float.
                let lane = float_leaf.filter(|f| !f.path.ends_with(']')).map(|f| {
                    let (parent, last) =
                        f.path.rsplit_once('.').map_or(("", f.path.as_str()), |(p, l)| (p, l));
                    let siblings: Vec<&str> = Vec::new();
                    let lane = fd_project::ctype::render::lane_name(last, &siblings);
                    if parent.is_empty() { lane } else { format!("{parent}.{lane}") }
                });
                let int_name = match (int_leaf, &lane) {
                    (Some(l), _) => l.path.clone(),
                    (None, Some(lane)) => lane.clone(),
                    (None, None) => leaf.path.clone(),
                };
                let name = self.push_name(|out| out.push_str(&int_name));
                let float_name = match (float_leaf, &lane) {
                    (Some(f), Some(_)) => Some(self.push_name(|out| out.push_str(&f.path))),
                    _ => None,
                };
                self.fields.push((field.offset, field.bits, name, float_name.is_some(), float_name));
                if let fd_project::ctype::layout::LeafKind::Enum(e) = leaf.kind {
                    let index = self.enum_index(store, e);
                    self.enum_fields.push((self.structs.len() as u32, field.offset, field.bits, index));
                }
                self.user.fields += 1;
                continue;
            }
            let tail = fd_project::ctype::layout::flexible_tail(store, r);
            let beyond = sized && end > size && tail.is_none();
            let in_tail = tail.is_some_and(|(start, ..)| offset >= start);
            if beyond || in_tail || !fd_project::ctype::render::in_gap(store, r, offset, bits) {
                let what = if beyond {
                    format!(
                        "{} bytes at {offset:#x} of struct {} (beyond its {size} bytes)",
                        bits / 8,
                        store.record(r).name
                    )
                } else {
                    let member = all
                        .iter()
                        .find(|l| l.offset < end && offset < l.offset + u64::from(l.bits / 8))
                        .map_or_else(|| "a member".to_string(), |l| format!("`{}`", l.path));
                    format!(
                        "{} bytes at {offset:#x} of struct {} (inside {member})",
                        bits / 8,
                        store.record(r).name
                    )
                };
                if !self.user.raw.contains(&what) {
                    self.user.raw.push(what);
                }
                continue;
            }
            let name = self.push_name(|out| field_name(out, field.offset, field.bits));
            let float = field.kind == Kind::Float && matches!(field.bits, 32 | 64);
            self.fields.push((field.offset, field.bits, name, float, None));
            self.user.gaps.push((r, field.offset, field.bits, float));
        }
        self.structs.push((name, (f0, self.fields.len() as u32 - f0), None, None));
    }

    /// A project's signature, parameter names and types, frame names and comments.
    fn apply_user(
        &mut self,
        func: &fd_ir::Function,
        abi: &fd_ir::AbiDesc,
        interface: &Interface,
        types: &Types,
        u: UserCtx<'_>,
    ) {
        let Some(user) = u.func else { return };
        let store = u.bound.store();
        // Names the text can print: identifiers that are not reserved and shadow nothing the
        // text may name.
        let usable =
            |name: &str| -> bool { crate::cnames::usable(name) && !(u.taken)(name) || name == "this" };
        if let Some(sig) = &user.sig {
            let mut params = Vec::with_capacity(sig.params.len());
            let mut names = Vec::with_capacity(sig.params.len());
            let mut seen: Vec<String> = Vec::new();
            for p in &sig.params {
                let loc = match p.loc {
                    ParamLoc::Reg(r) => Loc::Reg(r),
                    ParamLoc::Stack(o) => Loc::Stack(o),
                };
                let k = interface.params.iter().position(|q| q.loc == loc);
                let view = k.and_then(|k| types.params.get(k)).and_then(|vt| vt.pointee);
                let reg_bits = match p.loc {
                    ParamLoc::Reg(r) => func.isa().reg(r).map_or(64, |d| u32::from(d.bits)),
                    ParamLoc::Stack(_) => 64,
                };
                let ty = if p.part.is_some() { None } else { self.user_hint(store, p.ty, view, reg_bits) };
                params.push(ParamFact { loc: p.loc, ty, name: None, likely: false });
                if let (ParamLoc::Reg(r), Some(e), None) = (p.loc, store.as_enum(p.ty), p.part) {
                    let index = self.enum_index(store, e);
                    self.enum_inputs.push((r, index));
                }
                let range = match &p.name {
                    Some(name) if usable(name) && !seen.contains(name) => {
                        seen.push(name.clone());
                        self.push_name(|out| out.push_str(name))
                    }
                    Some(name) => {
                        self.user.notes.push(format!("the parameter name `{name}` is reserved, taken by another name of the image, or repeated: printed as a{}", params.len()));
                        (0, 0)
                    }
                    None => (0, 0),
                };
                names.push(range);
            }
            // Parameters the code proves it reads that the signature does not list.
            for q in &interface.params {
                let listed = sig.params.iter().any(|p| match (p.loc, q.loc) {
                    (ParamLoc::Reg(a), Loc::Reg(b)) => a == b,
                    (ParamLoc::Stack(a), Loc::Stack(b)) => a == b,
                    _ => false,
                });
                if !listed && q.used && q.evidence == Evidence::Proven {
                    let at = match q.loc {
                        Loc::Reg(r) => func.isa().reg_name(r).to_string(),
                        Loc::Stack(o) => format!("the stack at entry+{o:#x}"),
                    };
                    self.user.notes.push(format!(
                        "the signature leaves out a parameter the code reads ({at}): printed as an input"
                    ));
                }
            }
            self.params = params;
            self.param_names = names;
            self.variadic = sig.sig.variadic;
            self.result.clear();
            self.result_fact = match sig.result {
                Some((reg, ty)) => {
                    self.result.push(reg);
                    let reg_bits = func.isa().reg(reg).map_or(64, |d| u32::from(d.bits));
                    let view = types.result.pointee;
                    let hint = self.user_hint(store, ty, view, reg_bits);
                    let bits = match store.scalar(ty) {
                        Some(fd_project::ctype::Scalar::Float { bits }) if reg_is_vector(func.isa(), reg) => {
                            bits
                        }
                        _ => 0,
                    };
                    Some((false, hint, bits))
                }
                None => {
                    if interface.result.shape.kind == ResultKind::Value
                        && interface.result.shape.evidence == Evidence::Proven
                    {
                        self.user.notes.push(
                            "the signature returns void; the code returns a value: not printed".to_string(),
                        );
                    }
                    Some((false, None, 0))
                }
            };
        } else {
            for (index, name, ty) in &user.params {
                let k = *index as usize - 1;
                if k >= self.params.len() {
                    self.user.notes.push(format!(
                        "parameter {index} is named, but the function has {} parameters",
                        self.params.len()
                    ));
                    continue;
                }
                if let Some(name) = name {
                    if usable(name) {
                        let range = self.push_name(|out| out.push_str(name));
                        self.params[k].name = None;
                        self.param_names[k] = range;
                    } else {
                        self.user.notes.push(format!("the parameter name `{name}` is reserved or taken by another name of the image: printed as a{index}"));
                    }
                }
                if let Some(ty) = ty {
                    let reg_bits = match self.params[k].loc {
                        ParamLoc::Reg(r) => func.isa().reg(r).map_or(64, |d| u32::from(d.bits)),
                        ParamLoc::Stack(_) => 64,
                    };
                    let view = types.params.get(k).and_then(|vt| vt.pointee);
                    self.params[k].ty = self.user_hint(store, *ty, view, reg_bits);
                    self.params[k].likely = false;
                    if let (ParamLoc::Reg(r), Some(e)) = (self.params[k].loc, store.as_enum(*ty)) {
                        let index = self.enum_index(store, e);
                        self.enum_inputs.push((r, index));
                    }
                }
            }
        }
        for (offset, name) in &user.frames {
            if usable(name) {
                let range = self.push_name(|out| out.push_str(name));
                self.frame_names.push((*offset, range));
            } else {
                self.user.notes.push(format!(
                    "the name `{name}` of the stack object at {} is reserved or taken",
                    fd_project::record::signed_hex(*offset)
                ));
            }
        }
        for (va, text) in &user.lines {
            let range = self.push_name(|out| out.push_str(text));
            self.comments.push((*va, range));
        }
        self.enum_inputs.sort_unstable();
        self.enum_inputs.dedup_by_key(|e| e.0);
        let _ = abi;
    }

    /// The index of enum `e` among this function's (registered with its constants on first
    /// use: names of values in `0..=i32::MAX`, by value).
    fn enum_index(&mut self, store: &fd_project::ctype::TypeStore, e: fd_project::ctype::EnumId) -> u32 {
        if let Some(at) = self.enum_ids.iter().position(|&x| x == e) {
            return at as u32;
        }
        let en = store.enumeration(e);
        let start = self.enum_values.len() as u32;
        let mut values: Vec<(u64, &str)> = en
            .values
            .iter()
            .filter(|(_, v)| (0..=i128::from(i32::MAX)).contains(v))
            .map(|(name, v)| (*v as u64, name.as_str()))
            .collect();
        values.sort_by_key(|v| v.0);
        for (v, name) in values {
            let range = self.push_name(|out| out.push_str(name));
            self.enum_values.push((v, range));
        }
        self.enum_ranges.push(((start, self.enum_values.len() as u32 - start), en.flags));
        self.enum_ids.push(e);
        (self.enum_ids.len() - 1) as u32
    }

    /// The constants of the enums last filled, into `values` (which [`facts`](Self::facts)
    /// then borrows).
    pub(crate) fn fill_enum_values<'a>(&'a self, values: &mut Vec<(u64, &'a str)>) {
        values.clear();
        values.extend(self.enum_values.iter().map(|&(v, r)| (v, self.name(r))));
    }

    /// The emitter's hint for a project's type on a value of `bits` bits: `view` is the type
    /// stage's structure of the value (a pointer to a record keeps it: the anchor names it).
    fn user_hint(
        &mut self,
        store: &fd_project::ctype::TypeStore,
        ty: fd_project::ctype::TypeId,
        view: Option<u32>,
        bits: u32,
    ) -> Option<TypeHint> {
        use fd_project::ctype::Scalar;
        match store.scalar(ty)? {
            Scalar::Int { bits: b, signed } => Some(TypeHint::Int { bits: b.min(bits as u16), signed }),
            Scalar::Bool => Some(TypeHint::Int { bits: 8, signed: false }),
            Scalar::Enum(e) => {
                let u = store.enumeration(e).underlying;
                match store.scalar(u) {
                    Some(Scalar::Int { bits: b, signed }) => {
                        Some(TypeHint::Int { bits: b.min(bits as u16), signed })
                    }
                    _ => None,
                }
            }
            Scalar::Float { .. } => Some(TypeHint::Float),
            Scalar::Pointer => {
                if store.pointee_record(ty).is_some()
                    && let Some(v) = view
                {
                    return Some(TypeHint::Ptr { pointee: Some(v) });
                }
                // A pointer the text spells as the project writes it: `T *`, a typedef name, or
                // `fn_t` for a pointer to a function (the text declares `<type><name>`, so a
                // declarator that wraps the name cannot be spelled).
                let spelled = match store.get(ty) {
                    fd_project::ctype::Type::Named { name, .. } => format!("{name} "),
                    _ => {
                        let s = store.spell(ty);
                        if s.ends_with('*') {
                            s
                        } else if matches!(store.get(store.strip(ty)), fd_project::ctype::Type::Pointer { to, .. }
                            if matches!(store.get(store.strip(*to)), fd_project::ctype::Type::Function { .. }))
                        {
                            "fn_t ".to_string()
                        } else {
                            "void *".to_string()
                        }
                    }
                };
                let name = self.push_name(|out| out.push_str(&spelled));
                let index = self.structs.len() as u32;
                self.structs.push(((0, 0), (0, 0), None, Some(name)));
                Some(TypeHint::Ptr { pointee: Some(index) })
            }
        }
    }

    /// One more call fact per copied call, its values those of the copy.
    fn copy_calls(&mut self, copies: fd_opt::Copies<'_>) {
        // In the order of the copies: a block copied again later is a copy of a copy, whose
        // facts are those of the first copy.
        for map in copies.blocks() {
            let remap =
                |value: Inst| map.iter().find(|&&(old, _)| old == value).map_or(value, |&(_, new)| new);
            for c in 0..self.calls.len() {
                let (call, [args, results, unset, stores, narrow, narrow_likely], likely, vcall, this_cast) =
                    self.calls[c];
                let Some(&(_, copy)) = map.iter().find(|&&(old, _)| old == call) else { continue };
                let copied_range = |list: &mut Vec<Inst>, (from, n): (u32, u32)| {
                    let begin = list.len() as u32;
                    for i in from..from + n {
                        let value = remap(list[i as usize]);
                        list.push(value);
                    }
                    (begin, n)
                };
                let args = copied_range(&mut self.args, args);
                let stores = copied_range(&mut self.stores, stores);
                self.calls.push((
                    copy,
                    [args, results, unset, stores, narrow, narrow_likely],
                    likely,
                    vcall,
                    this_cast,
                ));
            }
        }
    }

    fn push_name(&mut self, write: impl FnOnce(&mut String)) -> (u32, u32) {
        let start = self.names.len();
        write(&mut self.names);
        (start as u32, (self.names.len() - start) as u32)
    }

    fn name(&self, range: (u32, u32)) -> &str {
        self.names.get(range.0 as usize..(range.0 + range.1) as usize).unwrap_or("")
    }

    /// The field facts of the structures last filled, into `fields` (which [`facts`](Self::facts)
    /// then borrows).
    pub(crate) fn fill_fields<'a>(&'a self, fields: &mut Vec<FieldFact<'a>>) {
        fields.clear();
        for &(offset, bits, name, float, float_name) in &self.fields {
            fields.push(FieldFact {
                offset,
                bits,
                name: Some(self.name(name)),
                float_name: float_name.map(|n| self.name(n)),
                float,
            });
        }
    }

    /// The vtable pointers of the class layouts last filled, into `vptrs` (which
    /// [`facts`](Self::facts) then borrows), in structure order.
    pub(crate) fn fill_vptrs<'a>(&self, classes: Option<&'a ClassTypes>, vptrs: &mut Vec<VptrFact<'a>>) {
        vptrs.clear();
        let Some(types) = classes else { return };
        for &(_, _, class, _) in &self.structs {
            if let Some(c) = class {
                types.vptr_facts(c, vptrs);
            }
        }
    }

    /// The facts last filled; `calls` and `structs` are filled with the lists they borrow,
    /// `fields` must come from [`fill_fields`](Self::fill_fields) and `vptrs` from
    /// [`fill_vptrs`](Self::fill_vptrs); `size` is the function's size in bytes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn facts<'a: 'c, 'c: 'b, 'b>(
        &'a self,
        params: &'b mut Vec<ParamFact<'a>>,
        calls: &'b mut Vec<CallFact<'a>>,
        fields: &'c [FieldFact<'a>],
        vptrs: &'c [VptrFact<'c>],
        classes: Option<&ClassTypes>,
        structs: &'b mut Vec<StructFact<'c>>,
        comments: &'b mut Vec<(fd_core::Va, &'a str)>,
        frame_names: &'b mut Vec<(i64, &'a str)>,
        enum_values: &'c [(u64, &'a str)],
        enums: &'b mut Vec<EnumFact<'c>>,
        size: u64,
    ) -> Facts<'b> {
        enums.clear();
        for &((start, len), flags) in &self.enum_ranges {
            let values = enum_values.get(start as usize..(start + len) as usize).unwrap_or(&[]);
            enums.push(EnumFact { values, flags });
        }
        comments.clear();
        comments.extend(self.comments.iter().map(|&(va, r)| (va, self.name(r))));
        frame_names.clear();
        frame_names.extend(self.frame_names.iter().map(|&(o, r)| (o, self.name(r))));
        params.clear();
        for (p, &name) in self.params.iter().zip(&self.param_names) {
            let debug = (name.1 != 0).then(|| self.name(name));
            params.push(ParamFact { name: p.name.or(debug), ..*p });
        }
        calls.clear();
        fn range<T>(list: &[T], (start, len): (u32, u32)) -> &[T] {
            list.get(start as usize..(start + len) as usize).unwrap_or(&[])
        }
        for &(
            call,
            [args, results, unset, stores, narrow, narrow_likely],
            [likely, open],
            vcall,
            this_cast,
        ) in &self.calls
        {
            calls.push(CallFact {
                call,
                args: range(&self.args, args),
                results: range(&self.results, results),
                likely,
                open,
                unset: range(&self.unset, unset),
                removable_stores: range(&self.stores, stores),
                narrow: range(&self.narrow, narrow),
                narrow_likely: range(&self.narrow_likely, narrow_likely),
                vcall,
                this_cast,
            });
        }
        structs.clear();
        let mut at = 0usize;
        for &(name, (f, n), class, pointer) in &self.structs {
            let fields = fields.get(f as usize..(f + n) as usize).unwrap_or(&[]);
            let count = match (class, classes) {
                (Some(c), Some(types)) => types.vptr_count(c),
                _ => 0,
            };
            let own = vptrs.get(at..at + count).unwrap_or(&[]);
            at += count;
            structs.push(StructFact {
                name: self.name(name),
                pointer: pointer.map(|p| self.name(p)),
                fields,
                vptrs: own,
            });
        }
        Facts {
            params: Some(params),
            result: self.result_fact.map(|(likely, ty, bits)| ResultFact {
                regs: &self.result,
                ty,
                bits,
                likely,
            }),
            calls,
            values: &self.values,
            structs,
            size: Some(size),
            variadic: self.variadic,
            comments,
            frame_names,
            enums,
            enum_inputs: &self.enum_inputs,
            enum_fields: &self.enum_fields,
            class_structs: &self.class_structs,
            class_joins: &self.class_joins,
            ..Facts::default()
        }
    }

    /// Empty lists on the kept allocations (give them back through [`return_lists`]).
    pub(crate) fn take_lists(&mut self) -> Lists<'static> {
        std::mem::take(&mut self.spare)
    }

    /// Keeps the allocations of the lists.
    pub(crate) fn return_lists(&mut self, lists: Lists<'static>) {
        self.spare = lists;
    }
}

/// Empties a list and detaches it from what it borrowed. The element types differ only in their
/// lifetimes, so collecting into the other one reuses the allocation.
macro_rules! detach {
    ($name:ident, $ty:ident) => {
        pub(crate) fn $name(mut list: Vec<$ty<'_>>) -> Vec<$ty<'static>> {
            list.clear();
            list.into_iter().map(|_| unreachable!("the list is empty")).collect()
        }
    };
}
detach!(detach_params, ParamFact);
detach!(detach_calls, CallFact);
detach!(detach_fields, FieldFact);
detach!(detach_structs, StructFact);
detach!(detach_vptrs, VptrFact);
detach!(detach_enums, EnumFact);

/// Empties a list of named entries and detaches it from the names it borrowed.
pub(crate) fn detach_named<K>(mut list: Vec<(K, &str)>) -> Vec<(K, &'static str)> {
    list.clear();
    list.into_iter().map(|_| unreachable!("the list is empty")).collect()
}

/// The C name of a structure: `s_<owner hex>_<index>`, or the library record's name.
pub(crate) fn struct_name(out: &mut String, tag: Tag, library: Option<&str>) {
    match library {
        Some(name) => {
            out.push_str(name.strip_prefix("struct ").or_else(|| name.strip_prefix("union ")).unwrap_or(name))
        }
        None if tag.class_id().is_some() => {
            let _ = write!(out, "class_{}", tag.class_id().unwrap_or(0));
        }
        None => {
            let _ = write!(out, "s_{:x}_{}", tag.owner().0, tag.index());
        }
    }
}

fn reg_is_vector(isa: &fd_ir::IsaDesc, reg: RegId) -> bool {
    isa.reg(reg).is_some_and(|d| d.class == fd_ir::RegClass::Vector)
}
