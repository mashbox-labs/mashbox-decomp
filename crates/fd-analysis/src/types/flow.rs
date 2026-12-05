//! The function's evidence for the whole-program class flow (CLASSES.md part 2, "The class
//! flow"): which values may hold a C++ object, where their class comes from (a parameter, a
//! callee's result, a field of another object, an object built here) and where it goes (an
//! argument, a field, the result). The pipeline solves the whole program's facts after the
//! bottom-up pass and gives the classes back to a second pass (`TypeContext::flow`).
//!
//! Presentation only, like the rest of the type stage: the facts are recorded from the type
//! stage's own classes of values and its memory accesses, and change nothing.

use fd_core::Va;
use fd_ir::{AbiDesc, Function, Inst, Op};

use super::infer::{FRAME, TypeScratch, call_def, decide, entry_reg, is_const};
use super::shapes::ClassSource;
use super::vcalls::constant_offset;
use super::{FlowFact, FlowKind, FlowLocal, Kind, TypeContext, Types};
use crate::interface::{CalleeKind, Interface, Loc, ParamShape, ResultKind};

/// Offsets at or above this are no fields (as for the structure views).
const MAX_OFFSET: i64 = 1 << 20;

#[derive(Default)]
pub(super) struct FlowScratch {
    /// (value class, class, why) of the class views, sorted.
    classed: Vec<(u32, u32, ClassSource)>,
    /// Per local: it has a source; it is needed.
    sourced: Vec<bool>,
    needed: Vec<bool>,
    /// (object, class) of the vtables stored into objects.
    vtables: Vec<(Inst, u32)>,
    /// (call, its index in `Interface::calls`), sorted.
    calls: Vec<(Inst, u32)>,
    /// Per value: a fact says where it comes from.
    covered: Vec<bool>,
    /// The frame offsets loaded, stored and passed.
    loads: Vec<i32>,
    stores: Vec<i32>,
    /// (offset, the callee writes there) of the frame addresses passed; the offsets of those
    /// written, and of all.
    passed: Vec<(i32, bool)>,
    written: Vec<i32>,
    any: Vec<i32>,
    /// Per value: its position in the locals (`u32::MAX`: none); every entry is `u32::MAX`
    /// between two functions.
    position: Vec<u32>,
    /// Per block: (its number of predecessors, the last one), for the walks back from frame
    /// loads; empty until the first walk of a function.
    preds: Vec<(u32, u32)>,
    /// (start, end) offsets of the frame stores of something other than an address point.
    other_stores: Vec<(i64, i64)>,
}

/// Fills `out.flow_locals` and `out.flow` (after the views and the virtual calls are built).
pub(super) fn record(
    func: &Function,
    abi: &AbiDesc,
    ctx: &TypeContext,
    interface: &Interface,
    s: &mut TypeScratch,
    out: &mut Types,
    shape: &mut super::TypeShape,
) {
    out.flow.clear();
    out.flow_locals.clear();
    let Some(classes) = ctx.classes else { return };
    let mut fs = core::mem::take(&mut s.flow);
    let facts = &mut out.flow;
    // The values whose origin a fact says (the others are where an object of unknown class
    // may come from).
    fs.covered.clear();
    fs.covered.resize(func.num_insts(), false);
    fs.preds.clear();
    frame_objects(func, abi, ctx, interface, s, facts, &mut fs);

    // Sources: the parameters, the results of direct calls, objects built by a constructor.
    let mut params = [Inst::NONE; super::FLOW_SLOTS];
    for (k, reg) in abi.int_args.iter().enumerate().take(6) {
        if ParamShape::slot_of(abi, *reg) == Some(k)
            && let Some(v) = entry_reg(s, reg.0)
            && let Some(local) = candidate(func, s, v)
        {
            facts.push(FlowFact { value: local, kind: FlowKind::Param(k as u8) });
            fs.covered[v.index()] = true;
            params[k] = local;
        }
    }
    // Frame slots and globals: 64-bit loads and stores at constant addresses.
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            let (addr, value, write) = match func.op(inst) {
                Op::Load => (func.args(inst)[0], inst, false),
                Op::Store => (func.args(inst)[0], func.args(inst)[1], true),
                _ => continue,
            };
            if func.ty(value).bits() != 64 || (write && func.const_u64(value) == Some(0)) {
                continue;
            }
            let cell = if let Some(address) = func.const_u64(addr) {
                if write { FlowKind::GlobalStore(Va(address)) } else { FlowKind::GlobalLoad(Va(address)) }
            } else {
                match constant_offset(func, addr) {
                    // The slots of the function's own frame (the frame cells, flow-insensitive);
                    // above the entry stack pointer are the caller's (the return address, the
                    // home area, stack arguments), which no cell holds.
                    Some((base, offset)) if is_frame(func, abi, base) => match i32::try_from(offset) {
                        Ok(o) if write && o < 0 => FlowKind::FrameStore(o),
                        Ok(_) if write => continue,
                        // A load the store reaching it explains holds what was stored; one that
                        // reaches the entry above the stack pointer is a stack argument.
                        Ok(o) => match reaching_store(func, abi, inst, o, &mut fs) {
                            Reach::Store(stored) => {
                                fs.covered[inst.index()] = true;
                                let Some(local) = candidate(func, s, inst) else { continue };
                                match candidate(func, s, stored) {
                                    Some(from) if from == local => {}
                                    Some(from) => {
                                        facts.push(FlowFact { value: local, kind: FlowKind::Copy(from) })
                                    }
                                    None if func.const_u64(stored) == Some(0) => {}
                                    None => facts.push(FlowFact {
                                        value: local,
                                        kind: FlowKind::Unknown(super::UNKNOWN_LOAD),
                                    }),
                                }
                                continue;
                            }
                            Reach::Entry if o >= 0 => match stack_slot(abi, o) {
                                Some(k) => {
                                    if let Some(local) = candidate(func, s, inst) {
                                        facts.push(FlowFact { value: local, kind: FlowKind::Param(k as u8) });
                                        fs.covered[inst.index()] = true;
                                        params[k] = local;
                                    }
                                    continue;
                                }
                                None => continue,
                            },
                            _ if o >= 0 => continue,
                            _ => FlowKind::FrameLoad(o),
                        },
                        Err(_) => continue,
                    },
                    _ => continue,
                }
            };
            match candidate(func, s, value) {
                Some(local) => {
                    facts.push(FlowFact { value: local, kind: cell });
                    fs.covered[inst.index()] = !write;
                }
                // Something else stored there (a constant, a number): the cell holds no class.
                // (A constant stored into a global may be a code pointer: the pipeline knows.)
                None if write => match (cell, func.const_u64(value)) {
                    (FlowKind::GlobalStore(global), Some(c)) => facts.push(FlowFact {
                        value: inst,
                        kind: FlowKind::GlobalStoreConst { global, constant: Va(c) },
                    }),
                    _ => facts.push(FlowFact { value: inst, kind: other(cell) }),
                },
                None => {}
            }
        }
    }
    // The slots whose pointee the function reads or writes 64 bits in (`TypeShape::points`).
    shape.points = 0;
    shape.writes = 0;
    let slots_of = |v: Inst| {
        params.iter().enumerate().filter(|p| *p.1 == v && !v.is_none()).fold(0u8, |m, p| m | 1 << p.0)
    };
    let returns_value = interface.result.shape.kind == ResultKind::Value;
    for call in &interface.calls {
        let Some(target) = call.target else {
            // A call through a code pointer a global holds.
            let pointer = func.args(call.call).first().copied().filter(|&t| func.op(t) == Op::Load);
            if let Some(global) = pointer.and_then(|t| func.const_u64(func.args(t)[0]))
                && let Some(v) = call.results[0].and_then(|reg| call_def(func, call.call, reg))
                && let Some(local) = candidate(func, s, v)
            {
                facts.push(FlowFact { value: local, kind: FlowKind::CodeResult(Va(global)) });
                fs.covered[v.index()] = true;
            }
            continue;
        };
        if call.callee == CalleeKind::Proto || (!call.tail && classes.allocates(target)) {
            // A library function's or an allocation function's result: no object of a class
            // of the image yet (fresh memory gets its class from the constructor called on it).
            if let Some(v) = call.results[0].and_then(|reg| call_def(func, call.call, reg)) {
                fs.covered[v.index()] = true;
                if let Some(local) = candidate(func, s, v) {
                    facts.push(FlowFact { value: local, kind: FlowKind::Fresh });
                }
            }
            continue;
        }
        if call.tail {
            if returns_value {
                facts.push(FlowFact { value: call.call, kind: FlowKind::Forward(target) });
            }
        } else if let Some(v) = call.results[0].and_then(|reg| call_def(func, call.call, reg))
            && let Some(local) = candidate(func, s, v)
        {
            facts.push(FlowFact { value: local, kind: FlowKind::Result(target) });
            fs.covered[v.index()] = true;
        }
        for arg in interface.call_args(call) {
            let Some(value) = arg.value else { continue };
            let Some(slot) = flow_slot(abi, arg.loc) else { continue };
            let slot = slot as u8;
            // A callee's parameter it proves an integer or a float holds no object.
            let (kind, points, writes) = callee_param(s, call, slot);
            if matches!(kind, Kind::Int | Kind::Float) {
                continue;
            }
            // A parameter (or an address into what it points to) passed on to a callee that
            // reads or writes through it.
            if points {
                let base = constant_offset(func, value).map_or(value, |(b, _)| b);
                if func.ty(base).bits() == 64 && !is_const(func, base) {
                    let root = Inst::from_u32(s.find(base));
                    shape.points |= slots_of(root);
                    if writes {
                        shape.writes |= slots_of(root);
                    }
                }
            }
            let through = Through { points, writes };
            arg_fact(func, abi, ctx, s, facts, call.call, target, slot, value, classes, through);
        }
    }
    // Virtual calls: the arguments of the slot's implementations, and their results.
    fs.calls.clear();
    if !out.vcalls.is_empty() {
        fs.calls.extend(interface.calls.iter().enumerate().map(|(i, c)| (c.call, i as u32)));
        fs.calls.sort_unstable();
    }
    for v in &out.vcalls {
        let Some(object) = candidate(func, s, v.object) else { continue };
        let Ok(offset) = i32::try_from(v.offset) else { continue };
        let Ok(at) = fs.calls.binary_search_by_key(&v.call, |c| c.0) else { continue };
        let Some(call) = interface.calls.get(fs.calls[at].1 as usize) else { continue };
        if let Some(r) = call.results[0].and_then(|reg| call_def(func, v.call, reg))
            && let Some(local) = candidate(func, s, r)
        {
            facts.push(FlowFact { value: local, kind: FlowKind::VResult { object, offset, slot: v.slot } });
            fs.covered[r.index()] = true;
        }
        for arg in interface.call_args(call) {
            let Some(value) = arg.value else { continue };
            let Some(k) = flow_slot(abi, arg.loc).filter(|&k| k >= 1) else { continue };
            let kind = FlowKind::VArg { object, offset, slot: v.slot, arg: k as u8 };
            match candidate(func, s, value) {
                Some(local) => facts.push(FlowFact { value: local, kind }),
                None if func.const_u64(value) == Some(0) => {}
                None => facts.push(FlowFact {
                    value: v.call,
                    kind: FlowKind::VArgOther { object, offset, slot: v.slot, arg: k as u8 },
                }),
            }
        }
    }
    // Fields: 64-bit loads and stores at constant offsets (the accesses are sorted by base class
    // now, their roots filled), and the vtables stored into objects (an object built here; per
    // object value, the most derived of the classes stored: a constructor stores its bases'
    // tables first).
    fs.vtables.clear();
    for i in 0..s.accesses.len() {
        let a = s.accesses[i];
        if a.stride != 0 || a.bits != 64 || !(0..MAX_OFFSET).contains(&a.offset) {
            continue;
        }
        let base = Inst::from_u32(a.root);
        if candidate(func, s, base).is_none() {
            continue;
        }
        if a.write
            && a.offset == 0
            && let Some(class) = func.const_u64(a.value).and_then(|c| classes.vtable_class(c))
        {
            fs.vtables.push((a.base, class));
            continue;
        }
        let offset = a.offset as u32;
        shape.points |= slots_of(base);
        if a.write {
            shape.writes |= slots_of(base);
        }
        match candidate(func, s, a.value) {
            Some(local) => {
                let kind =
                    if a.write { FlowKind::Store { base, offset } } else { FlowKind::Load { base, offset } };
                if !a.write {
                    fs.covered[a.value.index()] = true;
                }
                facts.push(FlowFact { value: local, kind });
            }
            None if a.write && func.const_u64(a.value) != Some(0) => {
                facts.push(FlowFact { value: a.value, kind: FlowKind::StoreOther { base, offset } });
            }
            None => {}
        }
    }
    fs.vtables.sort_unstable();
    let mut i = 0;
    while i < fs.vtables.len() {
        let object = fs.vtables[i].0;
        let mut best = Some(fs.vtables[i].1);
        let mut j = i + 1;
        while j < fs.vtables.len() && fs.vtables[j].0 == object {
            let c = fs.vtables[j].1;
            best = match best {
                Some(b) if classes.derives(c, b) => Some(c),
                Some(b) if classes.derives(b, c) => Some(b),
                _ => None,
            };
            j += 1;
        }
        if let (Some(class), Some(local)) = (best, candidate(func, s, object)) {
            facts.push(FlowFact { value: local, kind: FlowKind::Built(class) });
        }
        i = j;
    }
    for i in 0..s.returned.len() {
        match candidate(func, s, s.returned[i]) {
            Some(local) => facts.push(FlowFact { value: local, kind: FlowKind::Return }),
            None => facts.push(FlowFact { value: s.returned[i], kind: FlowKind::ReturnOther }),
        }
    }
    fs.classed.clear();
    fs.classed.extend_from_slice(&s.shapes.classed);
    fs.classed.sort_unstable_by_key(|c| c.0);
    // The results of `dynamic_cast`s have their class.
    for c in &s.casts {
        if let Some(v) = fs.covered.get_mut(c.0 as usize) {
            *v = true;
        }
    }
    // Where else an object may come from: a load from memory no cell names (an array element,
    // the caller's frame area), another call's result, a register's entry value.
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            let why = match func.op(inst) {
                Op::Load => match constant_offset(func, func.args(inst)[0]) {
                    Some((base, _)) if is_frame(func, abi, base) => super::UNKNOWN_CALLER_FRAME,
                    Some((base, _)) if matches!(func.op(base), Op::Add | Op::Sub | Op::Shl | Op::Mul) => {
                        super::UNKNOWN_ELEMENT
                    }
                    _ => super::UNKNOWN_LOAD,
                },
                Op::CallDef => match func.const_u64(func.args(func.args(inst)[0])[0]) {
                    None => super::UNKNOWN_INDIRECT,
                    Some(_) => super::UNKNOWN_CALL,
                },
                Op::EntryReg if func.inst(inst).reg() != abi.sp => super::UNKNOWN_ENTRY,
                _ => continue,
            };
            if !fs.covered[inst.index()]
                && let Some(local) = candidate(func, s, inst)
            {
                facts.push(FlowFact { value: local, kind: FlowKind::Unknown(why) });
            }
        }
    }
    facts.sort_unstable();
    facts.dedup();
    prune_frame(facts, &mut fs);

    // The locals: every value and base the facts name, and `this`.
    let this = s.this_value.map(|(v, _)| s.find(v));
    let locals = &mut out.flow_locals;
    for f in facts.iter() {
        if !f.kind.without_local() {
            locals.push(local(f.value));
        }
        if let Some(base) = f.kind.object() {
            locals.push(local(base));
        }
    }
    locals.extend(this.map(|t| local(Inst::from_u32(t))));
    locals.sort_unstable_by_key(|l| l.value);
    locals.dedup_by_key(|l| l.value);
    for l in locals.iter_mut() {
        let root = l.value.as_u32();
        if let Ok(at) = fs.classed.binary_search_by_key(&root, |c| c.0) {
            l.class = Some(fs.classed[at].1);
        }
        l.this = this == Some(root);
        l.printed = s.shapes.view_of(root).is_some();
        let start = s.accesses.partition_point(|a| a.root < root);
        for a in s.accesses[start..].iter().take_while(|a| a.root == root) {
            if a.stride == 0 && (0..MAX_OFFSET).contains(&a.offset) {
                l.extent = l.extent.max(a.offset as u32 + u32::from(a.bits / 8));
            }
        }
    }
    for v in &out.vcalls {
        let root = s.find(v.object);
        if let Ok(at) = locals.binary_search_by_key(&Inst::from_u32(root), |l| l.value) {
            locals[at].printed = true;
            locals[at].vcalls += 1;
            if v.offset == 0 {
                locals[at].slots = locals[at].slots.max(v.slot + 1);
            }
        }
    }
    // The locals are final until the end: their positions by value, read in every pass below.
    if fs.position.len() < func.num_insts() {
        fs.position.resize(func.num_insts(), u32::MAX);
    }
    for (i, l) in locals.iter().enumerate() {
        if let Some(p) = fs.position.get_mut(l.value.index()) {
            *p = i as u32;
        }
    }
    let at = |fs: &FlowScratch, v: Inst| match fs.position.get(v.index()) {
        Some(&p) if p != u32::MAX => Some(p as usize),
        _ => None,
    };
    for f in facts.iter() {
        if matches!(f.kind, FlowKind::Param(_) | FlowKind::Return)
            && let Some(i) = at(&fs, f.value)
        {
            locals[i].printed = true;
            locals[i].signature = true;
        }
    }

    // What can matter. A local with a source of its class (a parameter counts: what it points
    // to is a cell of its callers) is needed when it is printed, flows somewhere, or is the
    // object of a field; a local without one is needed only where it flows (what it holds is
    // not known: no class for what it reaches).
    fs.sourced.clear();
    fs.sourced.extend(locals.iter().map(|l| l.this || l.class.is_some()));
    for f in facts.iter() {
        if f.kind.is_source()
            && let Some(i) = at(&fs, f.value)
        {
            fs.sourced[i] = true;
        }
    }
    let sourced = |fs: &FlowScratch, v: Inst| at(fs, v).is_some_and(|i| fs.sourced[i]);
    // A field of an object without a source is no cell anyone can name: what is loaded there
    // comes from an unknown place.
    for f in facts.iter_mut() {
        match f.kind {
            FlowKind::Load { base, .. } if !sourced(&fs, base) => {
                f.kind = FlowKind::Unknown(super::UNKNOWN_FIELD)
            }
            FlowKind::Copy(from) if !sourced(&fs, from) => f.kind = FlowKind::Unknown(super::UNKNOWN_LOAD),
            _ => {}
        }
    }
    facts.retain(|f| f.kind.object().is_none_or(|base| sourced(&fs, base)));
    // A local without a source: what it holds is not known, and an argument or a result it
    // gives has no class (`…Other`, which name no local); its other sinks stay.
    for f in facts.iter_mut() {
        if at(&fs, f.value).is_some_and(|i| !fs.sourced[i]) {
            match f.kind {
                FlowKind::Arg { callee, slot } => f.kind = FlowKind::ArgOther { callee, slot },
                FlowKind::Return => f.kind = FlowKind::ReturnOther,
                _ => {}
            }
        }
    }
    fs.needed.clear();
    // (`this` keeps its class whatever flows: it matters only as an object or a source.)
    fs.needed.extend(locals.iter().enumerate().map(|(i, l)| fs.sourced[i] && l.printed && !l.this));
    for f in facts.iter() {
        if f.kind.is_sink()
            && let Some(i) = at(&fs, f.value)
        {
            fs.needed[i] = true;
        }
        if let Some(base) = f.kind.object()
            && let Some(i) = at(&fs, base)
        {
            fs.needed[i] = true;
        }
    }
    facts.retain(|f| f.kind.without_local() || at(&fs, f.value).is_some_and(|i| fs.needed[i]));
    facts.dedup();
    for l in locals.iter() {
        if let Some(p) = fs.position.get_mut(l.value.index()) {
            *p = u32::MAX;
        }
    }
    let mut i = 0;
    locals.retain(|_| {
        i += 1;
        fs.needed[i - 1]
    });
    s.flow = fs;
}

/// The kind the callee of `call` gives its parameter in `slot`, and whether it reads or writes
/// through it (`TypeShape::points`), by its published shape; `Unknown` and yes when there is
/// none (a callee in the function's own cycle).
fn callee_param(s: &TypeScratch, call: &crate::interface::CallArgs, slot: u8) -> (Kind, bool, bool) {
    match s.call_shapes.binary_search_by_key(&call.call, |c| c.0) {
        Ok(i) => {
            let shape = &s.call_shapes[i].1;
            let bit = 1 << slot.min(7);
            // (The shape's kinds past the integer registers are the vector registers'.)
            let kind = if slot < 6 { shape.kind(usize::from(slot)) } else { Kind::Unknown };
            (kind, shape.points & bit != 0, shape.writes & bit != 0)
        }
        Err(_) => (Kind::Unknown, true, true),
    }
}

/// What a callee does through a parameter: reads or writes there, writes there.
#[derive(Clone, Copy)]
struct Through {
    points: bool,
    writes: bool,
}

/// The fact for an argument `value` in `slot` of a direct call of `target`.
#[allow(clippy::too_many_arguments)]
fn arg_fact(
    func: &Function,
    abi: &AbiDesc,
    ctx: &TypeContext,
    s: &mut TypeScratch,
    facts: &mut Vec<FlowFact>,
    call: Inst,
    target: Va,
    slot: u8,
    value: Inst,
    classes: &dyn super::ClassFacts,
    through: Through,
) {
    let Through { points, writes } = through;
    if let Some(address) = func.const_u64(value) {
        if address == 0 {
            return;
        }
        // The address of a global (a cell), or another constant: no object of a class.
        let materialised = ctx.address.is_some_and(|is| is(func.inst_va(value), address));
        if points && materialised && func.ty(value).bits() == 64 {
            facts.push(FlowFact {
                value: call,
                kind: FlowKind::ArgGlobal { callee: target, slot, address: Va(address) },
            });
        }
        facts.push(FlowFact { value: call, kind: FlowKind::ArgOther { callee: target, slot } });
        return;
    }
    if let Some((base, offset)) = constant_offset(func, value)
        && offset != 0
    {
        // The address of a frame slot or of a field (`&local`, `&this->member`).
        if is_frame(func, abi, base) {
            // (Only the function's own frame, below the entry stack pointer: see `FRAME`.)
            if let (true, Ok(offset)) = (points, i32::try_from(offset))
                && offset < 0
            {
                facts.push(FlowFact {
                    value: call,
                    kind: FlowKind::ArgFrame { callee: target, slot, offset, writes },
                });
            }
            // An object of the frame is passed as one (its slots are frame cells all the same).
            match candidate(func, s, value) {
                Some(local) => {
                    facts.push(FlowFact { value: local, kind: FlowKind::Arg { callee: target, slot } })
                }
                None => {
                    facts.push(FlowFact { value: call, kind: FlowKind::ArgOther { callee: target, slot } })
                }
            }
            return;
        }
        if (1..MAX_OFFSET).contains(&offset)
            && let Some(local) = candidate(func, s, base)
        {
            if points {
                let kind = FlowKind::ArgField { callee: target, slot, offset: offset as u32 };
                facts.push(FlowFact { value: local, kind });
            }
            facts.push(FlowFact { value: call, kind: FlowKind::ArgOther { callee: target, slot } });
            return;
        }
    }
    if is_frame(func, abi, value) {
        facts.push(FlowFact { value: call, kind: FlowKind::ArgOther { callee: target, slot } });
        return;
    }
    match candidate(func, s, value) {
        Some(local) => {
            facts.push(FlowFact { value: local, kind: FlowKind::Arg { callee: target, slot } });
            if let Some(class) = (slot == 0).then(|| classes.constructs(target)).flatten() {
                facts.push(FlowFact { value: local, kind: FlowKind::Built(class) });
            }
        }
        None => facts.push(FlowFact { value: call, kind: FlowKind::ArgOther { callee: target, slot } }),
    }
}

/// The fact that something other than an object is stored in the cell.
fn other(cell: FlowKind) -> FlowKind {
    match cell {
        FlowKind::FrameStore(o) => FlowKind::FrameStoreOther(o),
        FlowKind::GlobalStore(a) => FlowKind::GlobalStoreOther(a),
        k => k,
    }
}

/// Bytes after a frame address passed to a callee that the callee's accesses through it are
/// taken to reach (a structure returned through a hidden slot, an object filled in).
const FRAME_SPAN: i32 = 256;

/// Drops the frame facts that can say nothing: a load from a slot nothing stores to (no store
/// of the function there, no callee given an address before it), an address passed whose
/// slots the function neither reads, writes nor passes again, a store to a slot nothing reads.
fn prune_frame(facts: &mut Vec<FlowFact>, fs: &mut FlowScratch) {
    fs.loads.clear();
    fs.stores.clear();
    fs.passed.clear();
    for f in facts.iter() {
        match f.kind {
            FlowKind::FrameLoad(o) => fs.loads.push(o),
            FlowKind::FrameStore(o) | FlowKind::FrameStoreOther(o) => fs.stores.push(o),
            FlowKind::ArgFrame { offset, writes, .. } => fs.passed.push((offset, writes)),
            _ => {}
        }
    }
    if fs.loads.is_empty() && fs.stores.is_empty() && fs.passed.is_empty() {
        return;
    }
    fs.loads.sort_unstable();
    fs.stores.sort_unstable();
    fs.passed.sort_unstable();
    let any_in = |list: &[i32], from: i32, to: i32| {
        let at = list.partition_point(|&o| o < from);
        list.get(at).is_some_and(|&o| o < to)
    };
    // The addresses passed to callees that write through them, and to any.
    fs.written.clear();
    fs.written.extend(fs.passed.iter().filter(|p| p.1).map(|p| p.0));
    fs.written.sort_unstable();
    fs.any.clear();
    fs.any.extend(fs.passed.iter().map(|p| p.0));
    fs.any.sort_unstable();
    // An address passed at or below `o` within the span.
    let covered =
        |passed: &[i32], o: i32| any_in(passed, o.saturating_sub(FRAME_SPAN - 1), o.saturating_add(1));
    facts.retain(|f| match f.kind {
        // What a slot holds comes from a store or a callee writing there.
        FlowKind::FrameLoad(o) => fs.stores.binary_search(&o).is_ok() || covered(&fs.written, o),
        // What is stored matters to a load or a callee reading it.
        FlowKind::FrameStore(o) | FlowKind::FrameStoreOther(o) => {
            fs.loads.binary_search(&o).is_ok() || covered(&fs.any, o)
        }
        // A callee writing there matters to a load or another callee; one reading, to a store
        // or a callee writing there before.
        FlowKind::ArgFrame { offset, writes, .. } => {
            let end = offset.saturating_add(FRAME_SPAN);
            let others =
                fs.any.partition_point(|&p| p <= offset) - fs.any.partition_point(|&p| p < offset) > 1;
            if writes {
                any_in(&fs.loads, offset, end) || others
            } else {
                any_in(&fs.stores, offset, end) || any_in(&fs.written, offset, end)
            }
        }
        _ => true,
    });
}

/// `v` is the entry stack pointer.
fn is_frame(func: &Function, abi: &AbiDesc, v: Inst) -> bool {
    func.op(v) == Op::EntryReg && func.inst(v).reg() == abi.sp
}

fn local(value: Inst) -> FlowLocal {
    FlowLocal {
        value,
        class: None,
        this: false,
        printed: false,
        signature: false,
        extent: 0,
        slots: 0,
        vcalls: 0,
    }
}

/// The class of `v` when it may hold an object: 64 bits, not a frame address (other than an
/// object of the frame, [`frame_objects`]), not decided an integer or a float (a value only
/// passed on has no kind yet).
fn candidate(func: &Function, s: &mut TypeScratch, v: Inst) -> Option<Inst> {
    if v.is_none() || v.index() >= s.parent.len() || is_const(func, v) || func.ty(v).bits() != 64 {
        return None;
    }
    let root = s.find(v);
    let flags = s.flags[root as usize];
    if flags & FRAME != 0 {
        return frame_object(func, s, v).map(|_| Inst::from_u32(root));
    }
    if matches!(decide(flags, 64).0.kind, Kind::Int | Kind::Float) {
        return None;
    }
    Some(Inst::from_u32(root))
}

/// The class of the frame object whose address `v` is (`entry sp + offset`, [`frame_objects`]).
fn frame_object(func: &Function, s: &TypeScratch, v: Inst) -> Option<u32> {
    let (base, offset) = constant_offset(func, v)?;
    if func.op(base) != Op::EntryReg {
        return None;
    }
    let at = s.frame_objects.binary_search_by_key(&offset, |o| o.0).ok()?;
    Some(s.frame_objects[at].1)
}

/// The objects of the function's own frame (`TypeScratch::frame_objects`): a constant address
/// point stored into the 8 bytes at `entry sp + offset` (below the entry stack pointer), or the
/// address passed as `this` to a constructor candidate; of several classes the most derived
/// (none when unrelated). Their addresses get the class (`Built`): an object on the stack
/// (`OS_Windows os;` in `main`, whose constructor stores `this` into the singleton) is an object
/// like any other.
fn frame_objects(
    func: &Function,
    abi: &AbiDesc,
    ctx: &TypeContext,
    interface: &Interface,
    s: &mut TypeScratch,
    facts: &mut Vec<FlowFact>,
    fs: &mut FlowScratch,
) {
    let Some(classes) = ctx.classes else { return };
    s.frame_objects.clear();
    fs.other_stores.clear();
    let frame_offset =
        |v: Inst| constant_offset(func, v).filter(|&(b, o)| is_frame(func, abi, b) && o < 0).map(|(_, o)| o);
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            if func.op(inst) != Op::Store {
                continue;
            }
            let (addr, value) = (func.args(inst)[0], func.args(inst)[1]);
            let Some(o) = frame_offset(addr) else { continue };
            let constant = func.const_u64(value).filter(|_| func.ty(value).bits() == 64);
            match constant.and_then(|c| classes.vtable_class(c)) {
                Some(class) => s.frame_objects.push((o, class)),
                // (An address of the image: the table of a class the model does not have, an
                // abstract base's whose constructor is inlined.)
                None if constant
                    .is_some_and(|c| ctx.address.is_some_and(|is| is(func.inst_va(value), c))) => {}
                // Other bytes stored there: the (start, end) of the store.
                None => fs.other_stores.push((o, o.saturating_add(i64::from(func.ty(value).bits() / 8)))),
            }
        }
    }
    for call in &interface.calls {
        let Some(class) = call.target.and_then(|t| classes.constructs(t)) else { continue };
        let this = interface
            .call_args(call)
            .iter()
            .find(|a| matches!(a.loc, Loc::Reg(r) if ParamShape::slot_of(abi, r) == Some(0)));
        if let Some(o) = this.and_then(|a| a.value).and_then(frame_offset) {
            s.frame_objects.push((o, class));
        }
    }
    if s.frame_objects.is_empty() {
        return;
    }
    s.frame_objects.sort_unstable();
    fs.other_stores.sort_unstable();
    // One class per offset: the most derived, none when two are unrelated, and none when
    // something other than an address point is stored over the vtable pointer (the compiler
    // reuses the slot for another variable on another path).
    let mut out = 0;
    let mut i = 0;
    while i < s.frame_objects.len() {
        let (o, mut best) = (s.frame_objects[i].0, Some(s.frame_objects[i].1));
        let overwritten = fs.other_stores.iter().take_while(|w| w.0 < o + 8).any(|w| w.1 > o);
        if overwritten {
            best = None;
        }
        let mut j = i + 1;
        while j < s.frame_objects.len() && s.frame_objects[j].0 == o {
            let c = s.frame_objects[j].1;
            best = match best {
                Some(b) if classes.derives(c, b) => Some(c),
                Some(b) if classes.derives(b, c) => Some(b),
                _ => None,
            };
            j += 1;
        }
        if let Some(class) = best {
            s.frame_objects[out] = (o, class);
            out += 1;
        }
        i = j;
    }
    s.frame_objects.truncate(out);
    // The values that are their addresses.
    for block in func.blocks() {
        for inst in func.block_insts(block) {
            if func.ty(inst).bits() == 64
                && matches!(func.op(inst), Op::Add | Op::Sub)
                && let Some(class) = frame_object(func, s, inst)
                && let Some(local) = candidate(func, s, inst)
            {
                facts.push(FlowFact { value: local, kind: FlowKind::Built(class) });
                fs.covered[inst.index()] = true;
            }
        }
    }
}

/// What a 64-bit frame load at `offset` from the entry stack pointer reads, by the store that
/// reaches it.
enum Reach {
    /// The value of the last store to the same 8 bytes on the one path back to it.
    Store(Inst),
    /// Nothing on the way back to the function's entry wrote them: the value they had at entry.
    Entry,
    /// Not known: a merge of paths, a store of other bytes over them, a callee given an address
    /// at or below them, an effect the walk does not see through, or the walk's bound.
    Unknown,
}

/// Instructions and blocks the walk back from a frame load visits at most.
const REACH_STEPS: usize = 512;
const REACH_BLOCKS: usize = 16;

/// The store reaching the frame load `load` of the 8 bytes at `offset`: back through its block
/// and then the chain of blocks with one predecessor. A store through a pointer not derived from
/// the stack pointer does not touch the frame (premise P6); a call that is given the address of a
/// frame byte within `FRAME_SPAN` below the slot (an object there it may fill; for a slot of the
/// caller's part, any address of that part below it), or an unknown effect, ends the walk.
fn reaching_store(func: &Function, abi: &AbiDesc, load: Inst, offset: i32, fs: &mut FlowScratch) -> Reach {
    let Some(mut block) = func.inst_block(load) else { return Reach::Unknown };
    // A frame address an object there may reach the slot from: within `FRAME_SPAN` below it
    // (an object of the function's own frame, below the entry stack pointer, does not reach
    // the caller's part above it).
    let slot = i64::from(offset);
    let lowest = if slot >= 0 { 0 } else { slot - i64::from(FRAME_SPAN) + 1 };
    let reaches = |v: Inst| {
        constant_offset(func, v)
            .is_some_and(|(b, at)| is_frame(func, abi, b) && (lowest..=slot).contains(&at))
    };
    let mut cursor = func.prev_inst(load);
    let mut steps = 0;
    for _ in 0..REACH_BLOCKS {
        while let Some(inst) = cursor {
            steps += 1;
            if steps > REACH_STEPS {
                return Reach::Unknown;
            }
            cursor = func.prev_inst(inst);
            match func.op(inst) {
                Op::Store => {
                    let (addr, value) = (func.args(inst)[0], func.args(inst)[1]);
                    // The slot's address stored somewhere (a stack argument of a call after
                    // it): it may be written through.
                    if reaches(value) {
                        return Reach::Unknown;
                    }
                    let Some((_, at)) = constant_offset(func, addr).filter(|(b, _)| is_frame(func, abi, *b))
                    else {
                        continue;
                    };
                    let bytes = i64::from(func.ty(value).bits() / 8);
                    let slot = i64::from(offset);
                    if at == slot && bytes == 8 {
                        return Reach::Store(value);
                    }
                    if at < slot + 8 && at + bytes > slot {
                        return Reach::Unknown;
                    }
                }
                Op::Call | Op::TailCall => {
                    // (The call's own stack pointer is no address it is given.)
                    let args = func.args(inst);
                    let regs = func.site_reads(func.inst(inst).site());
                    let head = args.len() - regs.len();
                    let passed =
                        args[head..].iter().zip(regs.iter()).any(|(&a, &reg)| reg != abi.sp && reaches(a));
                    if passed {
                        return Reach::Unknown;
                    }
                }
                Op::Unknown => return Reach::Unknown,
                Op::Intrinsic if !func.is_removable_when_unused(inst) => return Reach::Unknown,
                _ => {}
            }
        }
        if block == func.entry() {
            return Reach::Entry;
        }
        match single_pred(func, block, fs) {
            Some(pred) => {
                block = pred;
                cursor = func.terminator(pred);
                // (The terminator itself is a jump or a branch: no effect on memory, but a call
                // ending a block is visited like any instruction.)
            }
            None => return Reach::Unknown,
        }
    }
    Reach::Unknown
}

/// The one predecessor of `block`, if it has exactly one (the counts are computed once per
/// function, on first use).
fn single_pred(func: &Function, block: fd_ir::Block, fs: &mut FlowScratch) -> Option<fd_ir::Block> {
    if fs.preds.is_empty() {
        fs.preds.resize(func.num_blocks(), (0, u32::MAX));
        for b in func.blocks() {
            for edge in func.block_succs(b) {
                if let Some(p) = fs.preds.get_mut(func.edge_target(edge).index()) {
                    p.0 += 1;
                    p.1 = b.as_u32();
                }
            }
        }
    }
    match fs.preds.get(block.index()) {
        Some(&(1, pred)) => Some(fd_ir::Block::from_u32(pred)),
        _ => None,
    }
}

/// The flow's parameter slot of an argument at `loc`: an integer argument register's
/// `ParamShape` slot, or a stack argument's ([`stack_slot`]).
fn flow_slot(abi: &AbiDesc, loc: Loc) -> Option<usize> {
    match loc {
        Loc::Reg(reg) => ParamShape::slot_of(abi, reg).filter(|&k| k < 6),
        Loc::Stack(offset) => stack_slot(abi, i32::try_from(offset).ok()?),
    }
}

/// The flow's parameter slot of the stack argument at `offset` from the entry stack pointer
/// (the first [`super::FLOW_STACK_SLOTS`] stack arguments: slots 6 and 7).
fn stack_slot(abi: &AbiDesc, offset: i32) -> Option<usize> {
    let first = i64::from(abi.return_address_bytes) + i64::from(abi.shadow_space);
    let at = i64::from(offset) - first;
    (at >= 0 && at % 8 == 0 && at / 8 < super::FLOW_STACK_SLOTS as i64).then(|| 6 + (at / 8) as usize)
}
