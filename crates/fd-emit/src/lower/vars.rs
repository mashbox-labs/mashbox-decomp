//! Variables: one per coalescing class or lone value, their declared type class, and the layout
//! of the frame locations the text names.

use fd_ir::{Inst, Op, Ty};

use super::{Class, Lower};
use crate::ast::{Expr, FrameObject, Stmt, Var, VarClass, VarId, VarKind};
use crate::facts::{ParamLoc, TypeHint};

const SIGNED_USE: u8 = 1;
const UNSIGNED_USE: u8 = 2;
const FLOAT_USE: u8 = 4;

impl Lower<'_, '_> {
    /// Gives every variable-like value its variable, in position order (so that numbering is
    /// stable), one per coalescing class.
    pub(crate) fn assign_vars(&mut self) {
        let func = self.func;
        self.t.var.reset(func.num_insts(), VarId::NONE);
        self.t.class_var.clear();
        self.t.class_var.resize(self.t.cand_value.len(), VarId::NONE);
        let all_reachable = func.num_live_blocks() == self.cfg.rpo().len();
        let cfg = self.cfg;
        let unreachable = func.blocks().filter(|&block| !all_reachable && !cfg.is_reachable(block));
        for block in cfg.rpo().iter().copied().chain(unreachable) {
            for inst in func.block_insts(block) {
                let class = self.t.class[inst];
                if !class.is_variable() {
                    continue;
                }
                let var = match self.class_root(inst) {
                    Some(root) => {
                        let existing = self.t.class_var[root as usize];
                        if existing.is_some() {
                            existing
                        } else {
                            let var = self.new_var(func.ty(inst), VarKind::Local);
                            self.t.class_var[root as usize] = var;
                            var
                        }
                    }
                    None => self.new_var(func.ty(inst), VarKind::Local),
                };
                self.t.var[inst] = var;
                if class == Class::Input {
                    self.make_input(var, inst);
                }
                if !self.facts.values.is_empty()
                    && let Some(fact) = self.facts.value_index(inst)
                {
                    let facts = self.facts;
                    let var = &mut self.ast.vars[var];
                    if var.fact.is_none() {
                        var.fact = Some(fact);
                    }
                    // A variable holds every value coalesced into it: its structure is their
                    // join (objects of sibling classes left in one register are no objects
                    // of the first one's class).
                    let pointee = match facts.values.get(fact as usize).and_then(|f| f.ty) {
                        Some(TypeHint::Ptr { pointee: Some(p) }) if (p as usize) < facts.structs.len() => {
                            Some(p)
                        }
                        _ => None,
                    };
                    if let Some(p) = pointee {
                        var.pointee = Some(match var.pointee {
                            None => p,
                            Some(u32::MAX) => u32::MAX,
                            Some(old) => facts.pointee_join(old, p),
                        });
                    }
                }
            }
        }
        self.narrow_vars();
    }

    /// A variable of which every read reads only the low 8, 16 or 32 bits is declared that
    /// wide; its definitions and copies assign the low part (`v = 1` for `v = (v1 & ~0xff) | 1`
    /// read only as `(uint8_t)v`). Only variables whose values are all computed or copied by the
    /// text itself (no input, no call output) are narrowed.
    fn narrow_vars(&mut self) {
        let func = self.func;
        let t = &mut *self.t;
        t.narrow.reset(func.num_insts(), 0);
        t.var_need.clear();
        t.var_need.resize(self.ast.vars.len(), 0);
        let insts = || func.blocks().flat_map(|block| func.block_insts(block));
        let is_win32 = self.abi.return_address_bytes == 4;
        for inst in insts() {
            let Some(var) = t.var[inst].expand() else { continue };
            let win32_call_out = is_win32
                && t.class[inst] == Class::Out
                && func.op(inst) == Op::CallDef
                && func.inst(inst).reg().index() < 16;
            let narrowable = (matches!(t.class[inst], Class::Var | Class::Param) || win32_call_out)
                && func.inst(inst).lane().is_scalar()
                && func.ty(inst).bits() <= 128;
            let need = if win32_call_out {
                t.need[inst].clamp(1, 32)
            } else if narrowable {
                t.need[inst]
            } else {
                u32::MAX
            };
            let slot = &mut t.var_need[var.index()];
            *slot = (*slot).max(need);
        }
        for (var, need) in self.ast.vars.iter_mut().zip(t.var_need.iter_mut()) {
            let bits = match *need {
                1..=8 => 8,
                9..=16 => 16,
                17..=32 => 32,
                // A vector register's low lane: a `double`.
                33..=64 => 64,
                _ => 0,
            };
            if bits != 0 && bits < var.ty.bits() && var.kind == VarKind::Local {
                var.ty = Ty::bits_of(bits);
                *need = bits;
            } else {
                *need = 0;
            }
        }
        // An insertion's base and part are left out of its definition only when it is narrowed
        // to at most the part: otherwise a narrowed base or part would be read whole.
        loop {
            let mut changed = false;
            for &(operand, insert, code) in &t.need_inserts {
                let width = code & !super::PART;
                let Some(var) = t.var[operand].expand() else { continue };
                // An inlined insertion is narrowed with the parameter it is copied into.
                let user = t.var[insert].expand().or_else(|| {
                    let at = t.insert_params.binary_search_by_key(&insert, |p| p.0).ok()?;
                    t.var[t.insert_params[at].1].expand()
                });
                let user_bits = user.map_or(0, |v| t.var_need[v.index()]);
                if t.var_need[var.index()] != 0 && (user_bits == 0 || user_bits > width) {
                    t.var_need[var.index()] = 0;
                    self.ast.vars[var].ty = func.ty(operand);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for inst in insts() {
            if let Some(var) = t.var[inst].expand() {
                t.narrow[inst] = t.var_need[var.index()];
            }
        }
    }

    /// `v = e; return v;` becomes `return e;`: the assignment is the statement printed before the
    /// exit (nothing runs in between, and nothing after it reads `v`), `v` is a local the exit
    /// reads once, directly as one operand, and `e` calls nothing (a `return` reads registers
    /// only; a tail call's other operands may be loads, so `e` reads no memory there either).
    /// Typically the copy of a block argument into a returned parameter, in a copied exit.
    /// Returns the assignments to leave out.
    fn fuse_returns(&mut self, dead: &[crate::StmtId], fused: &mut Vec<crate::StmtId>) {
        let ast = &mut *self.ast;
        for id in ast.stmts.ids() {
            let Stmt::Assign { var, value } = ast.stmts[id].stmt else { continue };
            if dead.binary_search(&id).is_ok() {
                continue;
            }
            // The next statement printed: dead assignments in between print nothing.
            let mut next = ast.stmts[id].next;
            while next.is_some() && dead.binary_search(&next).is_ok() {
                next = ast.stmts[next].next;
            }
            let Some(Stmt::Exit(effect)) = next.expand().map(|next| ast.stmts[next].stmt) else { continue };
            let effect = ast.effects[effect];
            if !matches!(ast.vars[var].kind, VarKind::Local | VarKind::Temp)
                || !matches!(effect.kind, crate::EffectKind::Return | crate::EffectKind::TailCall)
                || effect.target.is_some() && reads_var(ast, effect.target, var)
                || !fusable(ast, value, effect.kind == crate::EffectKind::Return, 16)
            {
                continue;
            }
            // `v` once in all operands, inside pure operations (`zext(v)` for a narrow variable).
            let reads: u32 = ast.effect_args(&effect).iter().map(|arg| var_reads(ast, arg.value, var)).sum();
            let start = effect.args.start as usize;
            let slot =
                (0..effect.args.len as usize).find(|&i| var_reads(ast, ast.args[start + i].value, var) == 1);
            if let (1, Some(slot)) = (reads, slot)
                && let Some(new) = replace_var(ast, ast.args[start + slot].value, var, value)
            {
                ast.args[start + slot].value = new;
                fused.push(id);
            }
        }
    }

    /// Leaves out the assignments of local variables nothing reads (left behind by narrowed
    /// definitions, which read less than the IR does): a pure value whose evaluation can neither
    /// trap nor call. Reads are counted over every expression node, so this only errs on the
    /// side of keeping an assignment.
    pub(crate) fn prune_dead_assigns(&mut self) {
        let ast = &*self.ast;
        let votes = &mut self.t.var_votes;
        votes.clear();
        votes.resize(ast.vars.len(), 0);
        for node in ast.exprs.iter() {
            if let Expr::Var(var) = node.expr {
                votes[var.index()] = 1;
            }
        }
        // A register output of a call or unknown effect whose variable nothing reads (the base of
        // a partial register write that a narrowed variable no longer reads, a value only hidden
        // snapshot entries took): printed as no `/*out reg*/` argument, not assigned.
        {
            let ast = &mut *self.ast;
            for e in ast.effects.ids() {
                let effect = ast.effects[e];
                let start = effect.outs.start as usize;
                for index in 0..effect.outs.len as usize {
                    if effect.primary == Some(index as u32) {
                        continue;
                    }
                    let Some(out) = ast.outs.get_mut(start + index) else { continue };
                    if let Some(var) = out.var.expand()
                        && votes[var.index()] == 0
                        && ast.vars[var].kind == VarKind::Local
                    {
                        out.var = VarId::NONE;
                        self.stats.dead_outs += 1;
                    }
                }
            }
        }
        let ast = &*self.ast;
        let dead = |ast: &crate::Ast, stmt: crate::StmtId| match ast.stmt(stmt) {
            Stmt::Assign { var, value } => {
                votes[var.index()] == 0 && ast.vars[var].kind == VarKind::Local && quiet(ast, value, 16)
            }
            _ => false,
        };
        let mut removed = core::mem::take(&mut self.t.dead);
        removed.clear();
        for id in ast.stmts.ids() {
            if dead(ast, id) {
                removed.push(id);
            }
        }
        self.stats.dead_assigns += removed.len() as u32;
        let mut fused = core::mem::take(&mut self.t.fused);
        fused.clear();
        self.fuse_returns(&removed, &mut fused);
        removed.extend_from_slice(&fused);
        self.t.fused = fused;
        if removed.is_empty() {
            self.t.dead = removed;
            return;
        }
        removed.sort_unstable();
        removed.dedup();
        let is_removed = |id: crate::StmtId| removed.binary_search(&id).is_ok();
        // Relink every body: a body is named by its first statement, kept in its parent.
        let ast = &mut *self.ast;
        let skip = |ast: &crate::Ast, mut at: crate::StmtId| {
            while at.is_some() && is_removed(at) {
                at = ast.stmts[at].next;
            }
            at
        };
        ast.body = skip(ast, ast.body);
        ast.unreachable_body = skip(ast, ast.unreachable_body);
        for id in ast.stmts.ids() {
            let next = skip(ast, ast.stmts[id].next);
            ast.stmts[id].next = next;
            let stmt = match ast.stmts[id].stmt {
                Stmt::If { cond, then_body, else_body } => {
                    Stmt::If { cond, then_body: skip(ast, then_body), else_body: skip(ast, else_body) }
                }
                Stmt::Loop { body } => Stmt::Loop { body: skip(ast, body) },
                Stmt::While { cond, body } => Stmt::While { cond, body: skip(ast, body) },
                Stmt::DoWhile { body, cond } => Stmt::DoWhile { body: skip(ast, body), cond },
                Stmt::For { init, cond, step, body } => {
                    Stmt::For { init: skip(ast, init), cond, step: skip(ast, step), body: skip(ast, body) }
                }
                other => other,
            };
            ast.stmts[id].stmt = stmt;
        }
        for i in 0..ast.cases.len() {
            ast.cases[i].body = skip(ast, ast.cases[i].body);
        }
        self.t.dead = removed;
    }

    pub(crate) fn new_var(&mut self, ty: Ty, kind: VarKind) -> VarId {
        self.ast.vars.push(Var {
            ty,
            kind,
            class: VarClass::Unsigned,
            fact: None,
            pointee: None,
            param: None,
        })
    }

    fn make_input(&mut self, var: VarId, entry_reg: Inst) {
        let reg = self.func.inst(entry_reg).reg();
        let slot = &mut self.ast.vars[var];
        if !matches!(slot.kind, VarKind::Input(_)) {
            slot.kind = VarKind::Input(reg);
            slot.param = self.facts.params.and_then(|params| {
                params.iter().position(|param| param.loc == ParamLoc::Reg(reg)).map(|index| index as u32)
            });
            // A parameter narrower than its register, of which nothing reads more: declared
            // with its own width.
            let hint = slot.param.and_then(|index| self.facts.params?.get(index as usize)?.ty);
            let read = self.t.input_bits[reg.index()];
            let bits = match hint {
                Some(TypeHint::Int { bits, .. } | TypeHint::Bits(bits)) => u32::from(bits),
                // A `float` or `double` in a vector register: the low lane the text reads.
                Some(TypeHint::Float) if slot.ty.bits() == 128 => {
                    if read <= 32 {
                        32
                    } else {
                        64
                    }
                }
                _ => 0,
            };
            if matches!(bits, 8 | 16 | 32 | 64) && bits < slot.ty.bits() && read <= bits {
                slot.ty = Ty::bits_of(bits);
                self.t.narrow_bits[reg.index()] = bits;
            }
            self.ast.inputs.push(var);
        }
    }

    /// After the tree is built: type classes from the uses in the tree, then from facts; and the
    /// frame objects.
    pub(crate) fn finish_vars(&mut self) {
        self.vote_classes();
        self.apply_type_facts();
        self.untyped_pointers();
        self.code_parameters();
        self.layout_frame();
        self.stats.vars = self.ast.vars.len() as u32;
        self.stats.statements = self.ast.stmts.len() as u32;
    }

    /// A variable only ever read as a signed number is declared signed; one only ever read or
    /// produced as a float is declared `float`/`double`. Everything else is unsigned.
    fn vote_classes(&mut self) {
        let ast = &mut *self.ast;
        let votes = &mut self.t.var_votes;
        votes.clear();
        votes.resize(ast.vars.len(), 0);
        let var_of = |ast: &crate::Ast, id: crate::ExprId| match ast.expr(id) {
            Expr::Var(var) => Some(var),
            _ => None,
        };
        for id in ast.exprs.ids() {
            match ast.expr(id) {
                Expr::Op { op, sub, args, .. } if sub.lane().is_scalar() => {
                    for (index, &arg) in args.iter().enumerate() {
                        if arg.is_none() {
                            break;
                        }
                        let Some(var) = var_of(ast, arg) else { continue };
                        votes[var.index()] |= operand_vote(op, sub.kind(), index);
                    }
                }
                Expr::Load(addr) => {
                    if let Some(var) = var_of(ast, addr) {
                        votes[var.index()] |= UNSIGNED_USE;
                    }
                }
                _ => {}
            }
        }
        for var in self.t.signed_reads.drain(..) {
            if let Some(vote) = votes.get_mut(var.index()) {
                *vote |= SIGNED_USE;
            }
        }
        for id in ast.stmts.ids() {
            if let Stmt::Assign { var, value } = ast.stmt(id)
                && let Expr::Op { op, sub, .. } = ast.expr(value)
                && sub.lane().is_scalar()
                && produces_float(op)
            {
                votes[var.index()] |= FLOAT_USE;
            }
        }
        for (var, &vote) in ast.vars.iter_mut().zip(votes.iter()) {
            let bits = var.ty.bits();
            var.class = if vote == SIGNED_USE && matches!(bits, 8 | 16 | 32 | 64) {
                VarClass::Signed
            } else if vote == FLOAT_USE && matches!(bits, 32 | 64) {
                VarClass::Float
            } else {
                VarClass::Unsigned
            };
        }
    }

    fn apply_type_facts(&mut self) {
        let facts = self.facts;
        for var in self.ast.vars.iter_mut() {
            let hint = match (var.param, var.fact) {
                (Some(param), _) => facts.params.and_then(|params| params.get(param as usize)?.ty),
                (None, Some(fact)) => facts.values.get(fact as usize).and_then(|fact| fact.ty),
                (None, None) => None,
            };
            let Some(hint) = hint else { continue };
            let bits = var.ty.bits();
            match hint {
                TypeHint::Int { bits: hint_bits, signed } if u32::from(hint_bits) == bits => {
                    var.class = if signed && matches!(bits, 8 | 16 | 32 | 64) {
                        VarClass::Signed
                    } else {
                        VarClass::Unsigned
                    };
                }
                TypeHint::Bool if bits == 1 => var.class = VarClass::Unsigned,
                TypeHint::Float if matches!(bits, 32 | 64) => var.class = VarClass::Float,
                TypeHint::Ptr { pointee } if bits == u32::from(self.func.isa().ptr_bits) => {
                    let pointee = pointee.filter(|&index| (index as usize) < facts.structs.len());
                    let joined = var.pointee.filter(|_| var.param.is_none() && pointee.is_some());
                    var.class = VarClass::Pointer(joined.or(pointee).unwrap_or(u32::MAX));
                }
                _ => {}
            }
        }
    }

    /// A pointer variable without a structure (`void *`) is declared an integer instead when the
    /// text would convert it more often from and to an integer than it uses it as a pointer: it
    /// is assigned integers (a field, a call's result, arithmetic), read by integer operators
    /// (masks, shifts, ordered comparisons), copied into integer variables; a call argument
    /// counts for the pointer (a library prototype takes it as one). Loads and stores through
    /// it, byte arithmetic on it, comparisons for equality and stored values print alike either
    /// way. Presentation only: every conversion stays explicit.
    fn untyped_pointers(&mut self) {
        /// The weight of a use by a library function, whose prototype decides the type.
        const VETO: i32 = 1 << 16;
        let ast = &*self.ast;
        let (facts, names, func) = (self.facts, self.names, self.func);
        let untyped = |class: VarClass| match class {
            VarClass::Pointer(crate::ast::CODE) => false,
            VarClass::Pointer(pointee) => facts
                .structs
                .get(pointee as usize)
                .is_none_or(|record| record.pointer.is_none() && !crate::print::is_identifier(record.name)),
            _ => false,
        };
        if !ast.vars.iter().any(|var| untyped(var.class)) {
            return;
        }
        let votes = &mut self.t.pointer_votes;
        votes.clear();
        votes.resize(ast.vars.len(), 0);
        let var_of = |id: crate::ExprId| match ast.expr(id) {
            Expr::Var(var) => Some(var),
            _ => None,
        };
        let import = |effect: &crate::ast::Effect| {
            names.import_at(effect.va).is_some()
                || effect.direct.is_some_and(|va| names.import_name(va).is_some())
        };
        // A value that prints as a pointer (`p`, `&local_10`, a named address, `p + 8`).
        let pointer_like = |id: crate::ExprId| match ast.expr(id) {
            Expr::Var(var) => matches!(ast.vars[var].class, VarClass::Pointer(_)),
            Expr::FrameAddr(_) => true,
            Expr::Const(imm) => crate::print::names_address(names, func, imm, ast.ty(id).bits()),
            Expr::Op { op: Op::Add | Op::Sub, args, .. } => {
                matches!(ast.expr(args[0]), Expr::Var(var) if matches!(ast.vars[var].class, VarClass::Pointer(_)))
            }
            _ => false,
        };
        for id in ast.exprs.ids() {
            let Expr::Op { op, sub, args, .. } = ast.expr(id) else { continue };
            if !sub.lane().is_scalar() {
                continue;
            }
            for (index, &arg) in args.iter().take(crate::ast::op_arity(op)).enumerate() {
                let Some(var) = var_of(arg) else { continue };
                let integer = match op {
                    // Byte arithmetic on the pointer, or on the integer.
                    Op::Add | Op::Sub if index == 0 || op == Op::Add => false,
                    Op::ICmp => {
                        let other = args[1 - index.min(1)];
                        let equality = matches!(
                            fd_ir::IntCC::from_raw(sub.kind()),
                            Some(fd_ir::IntCC::Eq | fd_ir::IntCC::Ne)
                        );
                        !(equality && (pointer_like(other) || matches!(ast.expr(other), Expr::Const(0))))
                    }
                    _ => true,
                };
                if integer {
                    votes[var.index()] += 1;
                }
            }
        }
        for id in ast.stmts.ids() {
            let Stmt::Assign { var, value } = ast.stmt(id) else { continue };
            // A definition from an integer, or from a pointer.
            let neutral = matches!(ast.expr(value), Expr::Load(_) | Expr::Const(0));
            if let Expr::Call(effect) = ast.expr(value)
                && import(&ast.effects[effect])
            {
                votes[var.index()] -= VETO;
            } else if !neutral {
                votes[var.index()] += if pointer_like(value) { -1 } else { 1 };
            }
            // A copy into another variable.
            if let Some(source) = var_of(value) {
                let into_pointer = matches!(ast.vars[var].class, VarClass::Pointer(_));
                votes[source.index()] += if into_pointer { -1 } else { 1 };
            }
        }
        // Calls, printed as statements or inside expressions. A library function's prototype is
        // in scope where the text is compiled: what it takes or returns as a pointer stays one
        // (`v1 = memset(v1, ..)`, `strchr(v2, 'S') != 0`).
        for effect in ast.effects.iter() {
            let import = import(effect);
            let weight = if import { VETO } else { 1 };
            let args = ast.effect_args(effect);
            for &index in ast.effect_shown(effect) {
                if let Some(var) = args.get(index as usize).and_then(|arg| var_of(arg.value)) {
                    votes[var.index()] -= weight;
                }
            }
            let primary = effect.primary.and_then(|index| ast.effect_outs(effect).get(index as usize));
            if let Some(out) = primary
                && out.var.is_some()
            {
                votes[out.var.index()] += if import { -VETO } else { 1 };
            }
        }
        // A parameter keeps the type its signature gives it.
        for (var, &vote) in self.ast.vars.iter_mut().zip(votes.iter()) {
            if vote > 0 && untyped(var.class) && var.param.is_none() && !matches!(var.kind, VarKind::Input(_))
            {
                var.class = VarClass::Unsigned;
            }
        }
    }

    /// A parameter the text only calls (`xJump(..)`, a callback) and tests against null is code:
    /// declared `fn_t` and called by its name, not converted at each call (`((fn_t)a4)(..)`).
    /// Its type fact said an integer or a pointer without a structure; the value is the same.
    fn code_parameters(&mut self) {
        let ast = &*self.ast;
        let ptr_bits = u32::from(self.func.isa().ptr_bits);
        let structs = self.facts.structs;
        let candidate = move |var: &crate::ast::Var| {
            var.param.is_some()
                && var.ty.bits() == ptr_bits
                && match var.class {
                    VarClass::Unsigned => true,
                    VarClass::Pointer(pointee) => {
                        pointee != crate::ast::CODE && structs.get(pointee as usize).is_none()
                    }
                    _ => false,
                }
        };
        let called_variable =
            ast.effects.iter().any(|e| e.target.is_some() && matches!(ast.expr(e.target), Expr::Var(_)));
        if !called_variable || !ast.inputs.iter().any(|&var| candidate(&ast.vars[var])) {
            return;
        }
        // Per variable: its uses, and how many of them are call targets or null tests.
        // The variable nodes read as a call target or tested against null (`if (xJump == 0)`, a
        // function pointer as well); a node may be shared by a test and its negation.
        let code_reads = &mut self.t.code_reads;
        code_reads.clear();
        for effect in ast.effects.iter() {
            if effect.target.is_some() && matches!(ast.expr(effect.target), Expr::Var(_)) {
                code_reads.push(effect.target);
            }
        }
        for id in ast.exprs.ids() {
            let Expr::Op { op: Op::ICmp, sub, args, .. } = ast.expr(id) else { continue };
            let equality =
                matches!(fd_ir::IntCC::from_raw(sub.kind()), Some(fd_ir::IntCC::Eq | fd_ir::IntCC::Ne));
            if equality && matches!((ast.expr(args[0]), ast.expr(args[1])), (Expr::Var(_), Expr::Const(0))) {
                code_reads.push(args[0]);
            }
        }
        code_reads.sort_unstable();
        code_reads.dedup();
        let counts = &mut self.t.code_uses;
        counts.clear();
        counts.resize(ast.vars.len(), (0, 0));
        for id in ast.exprs.ids() {
            if let Expr::Var(var) = ast.expr(id) {
                counts[var.index()].0 += 1;
                if self.t.code_reads.binary_search(&id).is_ok() {
                    counts[var.index()].1 += 1;
                }
            }
        }
        // A variable that is also assigned (a parameter coalesced with a loop's value) holds more
        // than the parameter.
        for id in self.ast.stmts.ids() {
            if let Stmt::Assign { var, .. } = self.ast.stmt(id) {
                self.t.code_uses[var.index()].0 += 1;
            }
        }
        for effect in self.ast.effects.iter() {
            for out in self.ast.effect_outs(effect) {
                if out.var.is_some() {
                    self.t.code_uses[out.var.index()].0 += 1;
                }
            }
        }
        for index in 0..self.ast.inputs.len() {
            let var = self.ast.inputs[index];
            let (uses, calls) = self.t.code_uses[var.index()];
            let called =
                self.ast.effects.iter().any(|e| {
                    e.target.is_some() && matches!(self.ast.expr(e.target), Expr::Var(v) if v == var)
                });
            if called && uses == calls && candidate(&self.ast.vars[var]) {
                self.ast.vars[var].class = VarClass::Pointer(crate::ast::CODE);
            }
        }
    }

    /// Turns the recorded frame uses into disjoint objects: overlapping accesses form one
    /// object; an address that is only taken starts an object that reaches to the next one.
    fn layout_frame(&mut self) {
        // Every access the tree prints through a frame address, whatever built it: a load whose
        // address was a merge of two frame addresses when it was lowered prints, in a copy of
        // its block, through the one address that copy receives (`return *(uint64_u
        // *)&local_40;`), and that access is part of the object as much as the direct ones.
        if !self.t.frame_uses.is_empty() {
            for node in self.ast.exprs.iter() {
                if let Expr::Load(addr) = node.expr
                    && let Expr::FrameAddr(offset) = self.ast.expr(addr)
                    && let Some(size) = node.ty.bytes()
                {
                    self.t.frame_uses.push(super::FrameUse { offset, size });
                }
            }
            for node in self.ast.stmts.iter() {
                if let Stmt::Store { addr, value } = node.stmt
                    && let Expr::FrameAddr(offset) = self.ast.expr(addr)
                    && let Some(size) = self.ast.ty(value).bytes()
                {
                    self.t.frame_uses.push(super::FrameUse { offset, size });
                }
            }
        }
        let uses = &mut self.t.frame_uses;
        // Accesses and addresses inside a stack parameter print through its name (`a8`,
        // `(uint8_t *)&a8 + 1`): the parameter is its own object, of its declared width.
        let slots = &self.t.param_slots;
        uses.retain(|item| {
            let index = slots.partition_point(|slot| slot.offset <= item.offset);
            !index.checked_sub(1).is_some_and(|i| item.offset < slots[i].offset + i64::from(slots[i].size))
        });
        uses.sort_unstable();
        uses.dedup();
        let frame = &mut self.ast.frame;
        // Accesses first: merge the ones that overlap.
        for item in uses.iter().filter(|item| item.size != 0) {
            let end = item.offset.saturating_add(i64::from(item.size));
            match frame.last_mut() {
                Some(last) if item.offset < last.offset + i64::from(last.size) => {
                    let last_end = last.offset + i64::from(last.size);
                    // A second access that differs from the first makes the object a byte array.
                    last.scalar = false;
                    if end > last_end {
                        last.size = (end - last.offset).min(i64::from(u32::MAX)) as u32;
                    }
                }
                // Only the sizes of C integer types are scalars.
                _ => {
                    let scalar = matches!(item.size, 1 | 2 | 4 | 8 | 16);
                    frame.push(FrameObject { offset: item.offset, size: item.size, scalar, param: None })
                }
            }
        }
        // Addresses that fall into no accessed object get an object of their own.
        let accessed = frame.len();
        for item in uses.iter().filter(|item| item.size == 0) {
            let index = frame[..accessed].partition_point(|object| object.offset <= item.offset);
            let inside = index
                .checked_sub(1)
                .is_some_and(|i| item.offset < frame[i].offset + i64::from(frame[i].size));
            if inside {
                // An address into the middle of an object: it is not one scalar.
                if frame[index - 1].offset != item.offset {
                    frame[index - 1].scalar = false;
                }
                continue;
            }
            frame.push(FrameObject { offset: item.offset, size: 0, scalar: false, param: None });
        }
        for slot in &self.t.param_slots {
            frame.push(FrameObject {
                offset: slot.offset,
                size: slot.size,
                scalar: true,
                param: Some(slot.param),
            });
        }
        frame.sort_unstable_by_key(|object| (object.offset, object.param.is_none()));
        frame.dedup_by_key(|object| object.offset);
        // Size the address-only objects: up to the next object, and not across the stack pointer
        // at entry or into a range only the function's own accesses reach (P8(b)).
        let word = if self.abi.return_address_bytes == 4 {
            4
        } else {
            i64::from(self.func.isa().ptr_bits / 8).max(1)
        };
        let private = self.facts.private_frame;
        for index in 0..frame.len() {
            if frame[index].size != 0 {
                continue;
            }
            let offset = frame[index].offset;
            let mut end = match frame.get(index + 1) {
                Some(next) => next.offset,
                None if offset < 0 => 0,
                None => offset + word,
            };
            if offset < 0 && end > 0 {
                end = 0;
            }
            if let Some(&(start, _)) = private.get(private.partition_point(|&(start, _)| start <= offset)) {
                end = end.min(start);
            }
            frame[index].size = (end - offset).clamp(1, 1 << 20) as u32;
        }
    }
}

/// Whether evaluating `expr` has no effect: no call, nothing that can trap (bounded depth; deeper
/// is not quiet).
fn quiet(ast: &crate::Ast, expr: crate::ExprId, depth: u32) -> bool {
    if depth == 0 {
        return false;
    }
    match ast.expr(expr) {
        Expr::Const(_) | Expr::ConstWide(_) | Expr::Var(_) | Expr::FrameAddr(_) | Expr::Undef(_) => true,
        Expr::Op { op, args, .. } => {
            !op.may_trap()
                && args
                    .iter()
                    .take(crate::ast::op_arity(op))
                    .all(|&arg| arg.is_none() || quiet(ast, arg, depth - 1))
        }
        Expr::Load(addr) => quiet(ast, addr, depth - 1),
        Expr::Not(a) => quiet(ast, a, depth - 1),
        Expr::And(a, b) | Expr::Or(a, b) => quiet(ast, a, depth - 1) && quiet(ast, b, depth - 1),
        Expr::Call(_) | Expr::Intrinsic { .. } | Expr::Seq { .. } => false,
    }
}

/// How operand `index` of `op` reads its bits.
fn operand_vote(op: Op, kind: u8, index: usize) -> u8 {
    use fd_ir::IntCC;
    match op {
        Op::ICmp => match IntCC::from_raw(kind) {
            Some(IntCC::Slt | IntCC::Sle | IntCC::Sgt | IntCC::Sge) => SIGNED_USE,
            Some(IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge) => UNSIGNED_USE,
            _ => 0,
        },
        Op::SDiv | Op::SRem | Op::MulHiS | Op::SMin | Op::SMax | Op::AddSatS | Op::SubSatS => SIGNED_USE,
        Op::UDiv | Op::URem | Op::MulHiU | Op::UMin | Op::UMax | Op::AddSatU | Op::SubSatU => UNSIGNED_USE,
        Op::AShr if index == 0 => SIGNED_USE,
        Op::LShr | Op::Rol | Op::Ror if index == 0 => UNSIGNED_USE,
        Op::SExt | Op::TruncSatS | Op::TruncSatSU | Op::SIToF => SIGNED_USE,
        Op::ZExt | Op::TruncSatU | Op::UIToF | Op::Extract | Op::Concat => UNSIGNED_USE,
        Op::FAdd
        | Op::FSub
        | Op::FMul
        | Op::FDiv
        | Op::FMin
        | Op::FMax
        | Op::FSqrt
        | Op::FNeg
        | Op::FAbs
        | Op::FRound
        | Op::FMulAdd
        | Op::FCmp
        | Op::FConvert
        | Op::FToSI
        | Op::FToUI => FLOAT_USE,
        _ => 0,
    }
}

fn produces_float(op: Op) -> bool {
    matches!(
        op,
        Op::FAdd
            | Op::FSub
            | Op::FMul
            | Op::FDiv
            | Op::FMin
            | Op::FMax
            | Op::FSqrt
            | Op::FNeg
            | Op::FAbs
            | Op::FRound
            | Op::FMulAdd
            | Op::FConvert
            | Op::SIToF
            | Op::UIToF
    )
}

/// How often `expr` reads `var` (a read inside an operand block's assignments or a call counts
/// as two: such an expression is not rebuilt).
fn var_reads(ast: &crate::Ast, expr: crate::ExprId, var: VarId) -> u32 {
    if expr.is_none() {
        return 0;
    }
    match ast.expr(expr) {
        Expr::Var(v) => u32::from(v == var),
        Expr::Op { op, args, .. } => {
            args[..crate::ast::op_arity(op).min(3)].iter().map(|&a| var_reads(ast, a, var)).sum()
        }
        Expr::Load(a) | Expr::Not(a) => var_reads(ast, a, var),
        Expr::And(a, b) | Expr::Or(a, b) => var_reads(ast, a, var) + var_reads(ast, b, var),
        _ => 2 * u32::from(reads_var(ast, expr, var)),
    }
}

/// `expr` with its one read of `var` replaced by `value` (of the same type), the nodes on the way
/// rebuilt; `None` when the read is not reached through operations, loads and logical operators.
fn replace_var(
    ast: &mut crate::Ast,
    expr: crate::ExprId,
    var: VarId,
    value: crate::ExprId,
) -> Option<crate::ExprId> {
    let ty = ast.ty(expr);
    match ast.expr(expr) {
        Expr::Var(v) if v == var => (ast.ty(value) == ty).then_some(value),
        Expr::Op { op, sub, aux, mut args } => {
            let index = (0..crate::ast::op_arity(op).min(3)).find(|&i| var_reads(ast, args[i], var) > 0)?;
            args[index] = replace_var(ast, args[index], var, value)?;
            Some(ast.push_expr(ty, Expr::Op { op, sub, aux, args }))
        }
        Expr::Load(a) => {
            let a = replace_var(ast, a, var, value)?;
            Some(ast.push_expr(ty, Expr::Load(a)))
        }
        Expr::Not(a) => {
            let a = replace_var(ast, a, var, value)?;
            Some(ast.push_expr(ty, Expr::Not(a)))
        }
        _ => None,
    }
}

/// Whether `expr` reads `var`.
fn reads_var(ast: &crate::Ast, expr: crate::ExprId, var: VarId) -> bool {
    let inner = |e: crate::ExprId| e.is_some() && reads_var(ast, e, var);
    match ast.expr(expr) {
        Expr::Var(v) => v == var,
        Expr::Const(_) | Expr::ConstWide(_) | Expr::FrameAddr(_) | Expr::Undef(_) => false,
        Expr::Op { op, args, .. } => args[..crate::ast::op_arity(op).min(3)].iter().any(|&a| inner(a)),
        Expr::Load(a) | Expr::Not(a) => inner(a),
        Expr::And(a, b) | Expr::Or(a, b) => inner(a) || inner(b),
        Expr::Intrinsic { args, .. } => ast.expr_list(args).iter().any(|&a| inner(a)),
        Expr::Seq { assigns, value } => {
            ast.seq(assigns).iter().any(|&(assigned, e)| assigned == var || inner(e)) || inner(value)
        }
        Expr::Call(effect) => {
            let effect = &ast.effects[effect];
            inner(effect.target) || ast.effect_args(effect).iter().any(|arg| inner(arg.value))
        }
    }
}

/// Whether `expr` may move into an exit's operands: it calls nothing and, unless `loads_ok`,
/// reads no memory (within `depth` levels; deeper is refused).
fn fusable(ast: &crate::Ast, expr: crate::ExprId, loads_ok: bool, depth: u32) -> bool {
    if depth == 0 {
        return false;
    }
    let inner = |e: crate::ExprId| e.is_none() || fusable(ast, e, loads_ok, depth - 1);
    match ast.expr(expr) {
        Expr::Const(_) | Expr::ConstWide(_) | Expr::Var(_) | Expr::FrameAddr(_) | Expr::Undef(_) => true,
        Expr::Op { op, args, .. } => args[..crate::ast::op_arity(op).min(3)].iter().all(|&a| inner(a)),
        Expr::Load(addr) => loads_ok && inner(addr),
        Expr::Not(a) => inner(a),
        Expr::And(a, b) | Expr::Or(a, b) => inner(a) && inner(b),
        Expr::Intrinsic { args, .. } => ast.expr_list(args).iter().all(|&a| inner(a)),
        Expr::Call(_) | Expr::Seq { .. } => false,
    }
}
