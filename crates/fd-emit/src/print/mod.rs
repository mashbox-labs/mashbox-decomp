//! Printing: [`Ast`] -> C-like text. Formatting only: nothing here decides what the function
//! does. `docs/internals/EMIT.md` describes the dialect.

mod expr;
mod text;

use fd_core::Va;
use fd_ir::{Block, Op, RegId, RegSet, SYNTHETIC};

use self::expr::{Ctx, Repr, Want};
use self::text::{float_type, signed_type, unsigned_type};
use crate::ast::{
    Ast, Effect, EffectKind, Expr, ExprId, FrameObject, NO_REG, Stmt, StmtId, Var, VarClass, VarId, VarKind,
};
use crate::facts::{ParamLoc, TypeHint};
use crate::{EmitInput, Facts};

const INDENT: &str = "    ";
const NAMED: u32 = u32::MAX;
/// Declarations of one type are wrapped at this column.
const DECL_WIDTH: usize = 100;

/// Per-thread buffers of the printer.
#[derive(Default)]
pub struct PrintScratch {
    body: String,
    tables: Tables,
}

impl PrintScratch {
    /// Per entry of `Facts::comments` of the last function printed: whether a statement
    /// carried its address (the others were not printed).
    pub fn comments_printed(&self) -> &[bool] {
        &self.tables.comments_printed
    }
}

#[derive(Default)]
pub(crate) struct Tables {
    reprs: Vec<Repr>,
    /// Per expression: a pointer is among its 64-bit sums (`Printer::pointer_sum` can hold).
    has_pointer: Vec<bool>,
    /// Per variable: 0 until it is first printed, then its `v` number, or `NAMED`.
    number: Vec<u32>,
    /// Suffix that makes a fact name unique, per variable (0: none).
    suffix: Vec<u32>,
    /// Locals in the order they first appear in the text.
    locals: Vec<VarId>,
    /// Per entry of `Facts::comments`: printed already.
    comments_printed: Vec<bool>,
    named: Vec<VarId>,
    /// (address, block) of every label that is jumped to, sorted: labels are named by address,
    /// and by block index when two share one.
    labels: Vec<(u64, u32)>,
    /// Per register: 0 not decided, 1 its name is usable, 2 it needs a suffix (ISA-wide,
    /// kept across functions).
    reg_reserved: Vec<u8>,
    /// Virtual calls printed: through the class, generically, resolved.
    pub(crate) vcalls: [u32; 3],
    /// Byte arithmetic printed on a pointer without a cast; of those, on a pointer whose
    /// declared pointee is not a byte (`Printer::pointer_base`).
    pub(crate) pointer_sums: [u32; 2],
}

impl PrintScratch {
    /// Virtual calls of the last function printed: through the receiver's class, generically
    /// (`VCALL`), resolved to their one target.
    pub fn vcalls(&self) -> [u32; 3] {
        self.tables.vcalls
    }

    /// Byte arithmetic printed on pointers without a cast in the last function, and how many of
    /// those pointers are not declared as pointers to bytes (always 0).
    pub fn pointer_sums(&self) -> [u32; 2] {
        self.tables.pointer_sums
    }
}

/// What the function's `return` statements carry.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Returns {
    Nothing,
    Reg(RegId),
    Several,
}

pub(crate) struct Printer<'a> {
    input: &'a EmitInput<'a>,
    facts: Facts<'a>,
    ast: &'a Ast,
    out: &'a mut String,
    s: &'a mut Tables,
    indent: usize,
    /// The literal being printed is an operand of `&`, `|` or `^`.
    bitwise: bool,
    next_number: u32,
    returns: Returns,
}

/// Whether `name` is a C identifier.
pub(crate) fn is_identifier(name: &str) -> bool {
    text::is_identifier(name)
}

pub(crate) use self::expr::names_address;

pub(crate) fn print(input: &EmitInput<'_>, ast: &Ast, out: &mut String, scratch: &mut PrintScratch) {
    scratch.body.clear();
    let tables = &mut scratch.tables;
    tables.number.clear();
    tables.number.resize(ast.vars.len(), 0);
    tables.suffix.clear();
    tables.suffix.resize(ast.vars.len(), 0);
    tables.locals.clear();
    tables.named.clear();
    tables.comments_printed.clear();
    tables.comments_printed.resize(if input.options.raw { 0 } else { input.facts.comments.len() }, false);
    tables.vcalls = [0; 3];
    tables.pointer_sums = [0; 2];
    let facts = if input.options.raw {
        Facts { notes: input.facts.notes, size: input.facts.size, ..Facts::default() }
    } else {
        *input.facts
    };
    let mut printer = Printer {
        input,
        facts,
        ast,
        out: &mut scratch.body,
        s: tables,
        indent: 1,
        bitwise: false,
        next_number: 1,
        returns: Returns::Nothing,
    };
    printer.compute_reprs();
    printer.collect_labels();
    printer.returns = printer.return_shape();
    // Parameters take their names before the body numbers the locals.
    printer.stmts(ast.body);
    if ast.unreachable_body.is_some() {
        printer.out.push_str("\n    // not reached from the entry:\n");
        printer.stmts(ast.unreachable_body);
    }
    // The head is written last, when the locals are known.
    printer.out = out;
    printer.head();
    out.push_str(&scratch.body);
    out.push_str("}\n");
}

pub(crate) fn write_reg_comment(out: &mut String, prefix: &str, name: &str) {
    out.push_str("/*");
    out.push_str(prefix);
    out.push_str(name);
    out.push_str("*/ ");
}

/// The name a fact gives the variable.
fn fact_name<'a>(facts: &Facts<'a>, var: &Var) -> Option<&'a str> {
    let name = match (var.param, var.fact) {
        (Some(param), _) => facts.params.and_then(|params| params.get(param as usize)?.name),
        (None, Some(fact)) => facts.values.get(fact as usize).and_then(|fact| fact.name),
        (None, None) => None,
    };
    name.filter(|name| text::is_identifier(name))
}

impl Printer<'_> {
    // ---- names ----

    pub(crate) fn var_name(&mut self, id: VarId) {
        // The common case first: a local already numbered.
        let number = self.s.number[id.index()];
        if number != 0 && number != NAMED {
            self.out.push('v');
            return text::dec(self.out, u64::from(number));
        }
        let var = self.ast.vars[id];
        let first_use = number == 0;
        if first_use && !matches!(var.kind, VarKind::Input(_)) {
            self.s.locals.push(id);
        }
        let facts = self.facts;
        if let Some(name) = fact_name(&facts, &var) {
            if first_use {
                self.s.number[id.index()] = NAMED;
                // Two variables with one name: the later gets a numeric suffix.
                let clashes = self
                    .s
                    .named
                    .iter()
                    .filter(|&&other| fact_name(&facts, &self.ast.vars[other]) == Some(name))
                    .count();
                self.s.suffix[id.index()] = if clashes == 0 { 0 } else { clashes as u32 + 1 };
                self.s.named.push(id);
            }
            self.out.push_str(name);
            // A generated name, a keyword, or a register (the name of an input).
            let register = self.input.func.isa().regs.iter().any(|reg| reg.name == name);
            if text::is_reserved_name(name) || register {
                self.out.push('_');
            }
            let suffix = self.s.suffix[id.index()];
            if suffix != 0 {
                self.out.push('_');
                text::dec(self.out, u64::from(suffix));
            }
            return;
        }
        match var.kind {
            VarKind::Input(reg) => match var.param {
                Some(param) => {
                    self.s.number[id.index()] = NAMED;
                    self.out.push('a');
                    text::dec(self.out, u64::from(param) + 1);
                }
                None => {
                    self.s.number[id.index()] = NAMED;
                    let name = self.input.func.isa().reg_name(reg);
                    self.out.push_str(name);
                    // A register named like a generated name (`v1`) must not meet it. Decided
                    // once per register: inputs are printed at every snapshot.
                    let index = reg.index();
                    if self.s.reg_reserved.len() <= index {
                        self.s.reg_reserved.resize(index + 1, 0);
                    }
                    if self.s.reg_reserved[index] == 0 {
                        self.s.reg_reserved[index] = 1 + u8::from(text::is_reserved_name(name));
                    }
                    if self.s.reg_reserved[index] == 2 {
                        self.out.push('_');
                    }
                }
            },
            VarKind::Local | VarKind::Temp => {
                if first_use {
                    self.s.number[id.index()] = self.next_number;
                    self.next_number += 1;
                }
                self.out.push('v');
                text::dec(self.out, u64::from(self.s.number[id.index()]));
            }
        }
    }

    /// The name of a frame object: a parameter name, `local_<hex>` below the stack pointer at
    /// entry, `stack_arg_<n>` / `shadow_<n>` above the return address.
    pub(crate) fn frame_name(&mut self, object: &FrameObject) {
        if let Some(param) = object.param {
            let named = self.facts.params.and_then(|params| params.get(param as usize)?.name);
            match named.filter(|name| text::is_identifier(name)) {
                Some(name) => {
                    self.out.push_str(name);
                    if text::is_reserved_name(name) {
                        self.out.push('_');
                    }
                }
                None => {
                    self.out.push('a');
                    text::dec(self.out, u64::from(param) + 1);
                }
            }
            return;
        }
        if let Ok(at) = self.facts.frame_names.binary_search_by_key(&object.offset, |n| n.0)
            && text::is_identifier(self.facts.frame_names[at].1)
        {
            let name = self.facts.frame_names[at].1;
            self.out.push_str(name);
            if text::is_reserved_name(name) {
                self.out.push('_');
            }
            return;
        }
        let abi = self.input.abi;
        let word = if abi.return_address_bytes == 4 {
            4
        } else {
            i64::from(self.input.func.isa().ptr_bits / 8).max(1)
        };
        let offset = object.offset;
        let ret = i64::from(abi.return_address_bytes);
        let shadow = i64::from(abi.shadow_space);
        let slot = |out: &mut String, name: &str, base: i64| {
            out.push_str(name);
            text::dec(out, ((offset - base) / word) as u64);
            if (offset - base) % word != 0 {
                out.push('_');
                text::dec(out, ((offset - base) % word) as u64);
            }
        };
        if offset < 0 {
            self.out.push_str("local_");
            text::hex_digits(self.out, offset.unsigned_abs());
        } else if offset < ret {
            self.out.push_str("ret_addr");
            if offset != 0 {
                self.out.push('_');
                text::dec(self.out, offset as u64);
            }
        } else if offset < ret + shadow {
            slot(self.out, "shadow_", ret);
        } else {
            slot(self.out, "stack_arg_", ret + shadow);
        }
    }

    /// Finds the labels that are jumped to and how to name them.
    fn collect_labels(&mut self) {
        let ast = self.ast;
        let func = self.input.func;
        self.s.labels.clear();
        for node in ast.stmts.iter() {
            if let Stmt::Label(block) = node.stmt
                && ast.label_is_used(block)
            {
                let va = func.first_inst(block).map_or(SYNTHETIC, |inst| func.inst_va(inst));
                self.s.labels.push((va.0, block.as_u32()));
            }
        }
        self.s.labels.sort_unstable();
        self.s.labels.dedup();
    }

    fn label_name(&mut self, block: Block) {
        let func = self.input.func;
        let va = func.first_inst(block).map_or(SYNTHETIC, |inst| func.inst_va(inst));
        let labels = &self.s.labels;
        let start = labels.partition_point(|&(other, _)| other < va.0);
        let shared = labels.get(start + 1).is_some_and(|&(other, _)| other == va.0);
        // A label only `break`s out of several constructs (or `continue`s C cannot write) jump
        // to says so; it stands right after the construct (STRUCTURE.md section 2).
        self.out.push_str(match self.ast.label_kind(block) {
            crate::ast::LABEL_BREAK => "break_",
            crate::ast::LABEL_CONTINUE => "continue_",
            _ => "L_",
        });
        if va == SYNTHETIC {
            self.out.push('b');
            text::dec(self.out, u64::from(block.as_u32()));
        } else {
            text::hex_digits(self.out, va.0);
            if shared {
                self.out.push_str("_b");
                text::dec(self.out, u64::from(block.as_u32()));
            }
        }
    }

    // ---- the head: comment, signature, declarations ----

    fn return_shape(&self) -> Returns {
        let ast = self.ast;
        if let Some(result) = self.facts.result {
            return match result.regs {
                [] => Returns::Nothing,
                [reg] => Returns::Reg(*reg),
                _ => Returns::Several,
            };
        }
        let mut shown = RegSet::EMPTY;
        let mut tail_call = false;
        for effect in ast.effects.iter() {
            match effect.kind {
                EffectKind::Return => {
                    let args = ast.effect_args(effect);
                    for &index in ast.effect_shown(effect) {
                        if let Some(arg) = args.get(index as usize).filter(|arg| arg.reg != NO_REG)
                            && arg.reg.index() < RegSet::CAPACITY
                        {
                            shown.insert(arg.reg);
                        }
                    }
                }
                EffectKind::TailCall => tail_call = true,
                _ => {}
            }
        }
        let abi = self.input.abi;
        let first_result = abi.int_results.first().copied();
        let is_result = |reg| abi.int_results.first() == Some(&reg) || abi.vec_results.first() == Some(&reg);
        match (shown.len(), shown.iter().next()) {
            // One register, and the one a result would be in: a plain return value. Any other
            // register (a callee-saved one not restored) is not a result: `__regs_t` names it.
            (1, Some(reg)) if is_result(reg) => Returns::Reg(reg),
            // A tail call hands on whatever its callee returns.
            (0, _) => match first_result.filter(|_| tail_call) {
                Some(reg) => Returns::Reg(reg),
                None => Returns::Nothing,
            },
            _ => Returns::Several,
        }
    }

    /// One comment line naming what the signature and the declarations take from heuristics
    /// (`likely` facts): the result, parameters, how many variables' types. In the body only a
    /// call whose argument list is a guess carries a mark.
    fn likely_line(&mut self) {
        let ast = self.ast;
        let result = self.facts.result.is_some_and(|result| result.likely);
        let params = self.facts.params.unwrap_or(&[]);
        // A pointer type the text declared as an integer instead (`untyped_pointers`) is no
        // likely type of the text.
        let likely_var = |var: &Var| {
            var.fact.and_then(|fact| self.facts.values.get(fact as usize)).is_some_and(|fact| {
                fact.likely
                    && !(matches!(fact.ty, Some(TypeHint::Ptr { .. })) && var.class == VarClass::Unsigned)
            }) && var.param.is_none()
        };
        let vars = ast.vars.iter().filter(|var| likely_var(var)).count();
        if !result && !params.iter().any(|p| p.likely) && vars == 0 {
            return;
        }
        self.out.push_str("// likely:");
        let mut sep = " ";
        if result {
            let void = self.facts.result.is_some_and(|result| result.regs.is_empty());
            self.out.push_str(if void { " that there is no result" } else { " the result" });
            sep = "; ";
        }
        let mut first = true;
        for (index, param) in params.iter().enumerate().filter(|(_, p)| p.likely) {
            self.out.push_str(if first { sep } else { ", " });
            if first {
                self.out.push_str("parameter ");
                sep = "; ";
            }
            first = false;
            match param.name.filter(|name| text::is_identifier(name)) {
                Some(name) => self.out.push_str(name),
                None => {
                    self.out.push('a');
                    text::dec(self.out, index as u64 + 1);
                }
            }
        }
        if vars != 0 {
            // (Variables are numbered by their first use in the text, after this line.)
            self.out.push_str(sep);
            self.out.push_str("the types of ");
            text::dec(self.out, vars as u64);
            self.out.push_str(if vars == 1 { " variable" } else { " variables" });
        }
        self.out.push_str(" (heuristic)\n");
    }

    fn hint_type(&mut self, hint: Option<TypeHint>, bits: u32) {
        let ptr_bits = if self.input.abi.return_address_bytes == 4 {
            32
        } else {
            u32::from(self.input.func.isa().ptr_bits)
        };
        match hint {
            Some(TypeHint::Int { bits: hint_bits, signed: true }) if u32::from(hint_bits) == bits => {
                self.out.push_str(signed_type(bits));
            }
            Some(TypeHint::Float) if matches!(bits, 32 | 64) => self.out.push_str(float_type(bits)),
            Some(TypeHint::Ptr { pointee })
                if bits == ptr_bits || bits == u32::from(self.input.func.isa().ptr_bits) =>
            {
                self.pointer_type(pointee.unwrap_or(u32::MAX));
            }
            _ => self.out.push_str(unsigned_type(bits)),
        }
    }

    fn pointer_type(&mut self, pointee: u32) {
        if let Some(spelled) = self.facts.structs.get(pointee as usize).and_then(|record| record.pointer) {
            return self.out.push_str(spelled);
        }
        match self.facts.structs.get(pointee as usize).filter(|record| text::is_identifier(record.name)) {
            Some(record) => {
                self.out.push_str("struct ");
                self.out.push_str(record.name);
                self.out.push_str(" *");
            }
            None => self.out.push_str("void *"),
        }
    }

    /// The declared type of a variable, with a trailing space unless it ends in `*`.
    /// [`var_type`](Self::var_type), for the checks of the expression printer.
    pub(crate) fn var_type_of(&mut self, var: &Var) {
        self.var_type(var);
    }

    fn var_type(&mut self, var: &Var) {
        let mut bits = var.ty.bits();
        if self.input.abi.return_address_bytes == 4
            && bits == 64
            && matches!(var.kind, VarKind::Input(reg) if reg.index() < 8)
            && matches!(var.class, VarClass::Unsigned | VarClass::Signed)
        {
            bits = 32;
        }
        match var.class {
            VarClass::Unsigned => self.out.push_str(unsigned_type(bits)),
            VarClass::Signed => self.out.push_str(signed_type(bits)),
            VarClass::Float => self.out.push_str(float_type(bits)),
            VarClass::Pointer(crate::ast::CODE) => self.out.push_str("fn_t"),
            VarClass::Pointer(pointee) => return self.pointer_type(pointee),
        }
        self.out.push(' ');
    }

    fn head(&mut self) {
        let func = self.input.func;
        let abi = self.input.abi;
        let isa = func.isa();
        let ast = self.ast;
        // Comment.
        self.out.push_str("// ");
        text::hex(self.out, func.va.0);
        self.out.push(' ');
        self.function_name();
        if let Some(size) = self.facts.size {
            self.out.push_str(" (");
            text::dec(self.out, size);
            self.out.push_str(" bytes)");
        }
        self.out.push('\n');
        for note in self.facts.notes {
            self.out.push_str("// ");
            for part in note.split(['\n', '\r']) {
                self.out.push_str(part);
            }
            self.out.push('\n');
        }
        self.likely_line();
        // Signature.
        match self.returns {
            Returns::Nothing => self.out.push_str("void"),
            Returns::Several => self.out.push_str("__regs_t"),
            Returns::Reg(reg) => {
                use crate::lower::NarrowKind;
                match crate::lower::narrow_result(func, &self.facts) {
                    Some((_, bits, NarrowKind::Signed)) => self.out.push_str(signed_type(bits)),
                    Some((_, bits, NarrowKind::Unsigned)) => self.out.push_str(unsigned_type(bits)),
                    Some((_, bits, NarrowKind::Float)) => self.out.push_str(float_type(bits)),
                    None => {
                        let bits = isa.reg_ty(reg).map_or(64, |ty| ty.bits());
                        let hint = self.facts.result.and_then(|result| result.ty);
                        self.hint_type(hint, bits);
                    }
                }
            }
        }
        if !self.out.ends_with('*') {
            self.out.push(' ');
        }
        self.function_name();
        self.out.push('(');
        let mut any = false;
        let mut in_signature = RegSet::EMPTY;
        match self.facts.params {
            Some(params) => {
                for (index, param) in params.iter().enumerate() {
                    if core::mem::replace(&mut any, true) {
                        self.out.push_str(", ");
                    }
                    let input =
                        ast.inputs.iter().copied().find(|&var| ast.vars[var].param == Some(index as u32));
                    let object = ast.frame.iter().find(|object| object.param == Some(index as u32)).copied();
                    match (input, object, param.loc) {
                        (Some(var), _, _) => {
                            self.var_type(&ast.vars[var]);
                            self.var_name(var);
                        }
                        (None, Some(object), _) => {
                            self.hint_type(param.ty, object.size * 8);
                            if !self.out.ends_with('*') {
                                self.out.push(' ');
                            }
                            self.frame_name(&object);
                        }
                        // A parameter the body never reads.
                        (None, None, loc) => {
                            let bits = match loc {
                                ParamLoc::Reg(reg) => isa.reg_ty(reg).map_or(64, |ty| ty.bits()),
                                ParamLoc::Stack(_) => {
                                    if self.input.abi.return_address_bytes == 4 {
                                        32
                                    } else {
                                        u32::from(isa.ptr_bits)
                                    }
                                }
                            };
                            self.hint_type(param.ty, bits);
                            if !self.out.ends_with('*') {
                                self.out.push(' ');
                            }
                            match param.name.filter(|name| text::is_identifier(name)) {
                                Some(name) => self.out.push_str(name),
                                None => {
                                    self.out.push('a');
                                    text::dec(self.out, index as u64 + 1);
                                }
                            }
                        }
                    }
                }
            }
            None => {
                // Raw: the ABI's argument registers that are read, in argument order.
                for &reg in abi.int_args.iter().chain(abi.vec_args) {
                    // An input the text never names (it only reaches an exit unchanged) is no
                    // parameter.
                    let found = ast.inputs.iter().copied().find(|&var| {
                        ast.vars[var].kind == VarKind::Input(reg) && self.s.number[var.index()] != 0
                    });
                    let Some(var) = found else { continue };
                    if core::mem::replace(&mut any, true) {
                        self.out.push_str(", ");
                    }
                    self.var_type(&ast.vars[var]);
                    self.var_name(var);
                    if reg.index() < RegSet::CAPACITY {
                        in_signature.insert(reg);
                    }
                }
            }
        }
        // Further arguments after the fixed ones. With none fixed, C (before C23) has no
        // prototype for it: the unprototyped `f()` says the same.
        match (self.facts.variadic && self.facts.params.is_some(), any) {
            (true, true) => self.out.push_str(", ..."),
            (true, false) => self.out.push_str("/* ... */"),
            (false, false) => self.out.push_str("void"),
            (false, true) => {}
        }
        self.out.push_str(")\n{\n");

        // Registers read at entry that are no parameter.
        let mut declared = false;
        for &var in &ast.inputs {
            let data = ast.vars[var];
            let VarKind::Input(reg) = data.kind else { continue };
            if data.param.is_some() || in_signature.contains(reg) || self.s.number[var.index()] == 0 {
                continue;
            }
            self.out.push_str(INDENT);
            self.var_type(&data);
            self.var_name(var);
            self.out.push_str("; // = ");
            if self.input.abi.return_address_bytes == 4
                && let Some(r32) = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"].get(reg.index())
            {
                self.out.push_str(r32);
            } else {
                self.out.push_str(isa.reg_name(reg));
            }
            self.out.push_str(" at entry\n");
            declared = true;
        }
        declared |= self.declare_locals();
        for object in &ast.frame {
            if object.param.is_some() {
                continue;
            }
            self.out.push_str(INDENT);
            if object.scalar {
                self.out.push_str(unsigned_type(object.size * 8));
                self.out.push(' ');
                self.frame_name(object);
            } else {
                self.out.push_str("uint8_t ");
                self.frame_name(object);
                self.out.push('[');
                text::dec(self.out, u64::from(object.size));
                self.out.push(']');
            }
            self.out.push(';');
            // Above the stack pointer at entry: the caller's memory, not a local.
            if object.offset >= 0 {
                self.out.push_str(" // in the caller's frame: entry sp + ");
                text::dec(self.out, object.offset as u64);
            }
            self.out.push('\n');
            declared = true;
        }
        if declared {
            self.out.push('\n');
        }
    }

    /// Declares the locals, grouped by type in order of first appearance.
    fn declare_locals(&mut self) -> bool {
        let ast = self.ast;
        let locals = core::mem::take(&mut self.s.locals);
        let key = |var: &Var| (var.class, text::container(var.ty.bits()), var.ty.bits() == 1);
        let mut done = 0;
        // `number` doubles as the "declared" mark from here on.
        while done < locals.len() {
            let first = locals[done];
            done += 1;
            if self.s.number[first.index()] == 0 {
                continue;
            }
            let group = key(&ast.vars[first]);
            self.out.push_str(INDENT);
            let mut line_start = self.out.len() - INDENT.len();
            self.var_type(&ast.vars[first]);
            let pointer = matches!(ast.vars[first].class, VarClass::Pointer(_));
            let mut any = false;
            for &var in &locals[done - 1..] {
                if self.s.number[var.index()] == 0 || key(&ast.vars[var]) != group {
                    continue;
                }
                if core::mem::replace(&mut any, true) {
                    self.out.push(',');
                    if self.out.len() - line_start > DECL_WIDTH {
                        self.out.push('\n');
                        line_start = self.out.len();
                        self.out.push_str(INDENT);
                        self.out.push_str(INDENT);
                    } else {
                        self.out.push(' ');
                    }
                    if pointer {
                        self.out.push('*');
                    }
                }
                self.var_name(var);
                self.s.number[var.index()] = 0;
            }
            self.out.push_str(";\n");
        }
        let any = !locals.is_empty();
        self.s.locals = locals;
        any
    }

    fn function_name(&mut self) {
        let va = self.input.func.va;
        match self.input.names.function_name(va).filter(|name| text::is_identifier(name)) {
            Some(name) => self.out.push_str(name),
            None => {
                self.out.push_str("sub_");
                text::hex_digits(self.out, va.0);
            }
        }
    }

    // ---- statements ----

    fn begin(&mut self) {
        for _ in 0..self.indent {
            self.out.push_str(INDENT);
        }
    }

    fn end(&mut self, va: Va) {
        if self.input.options.addr_comments && va != SYNTHETIC {
            self.out.push_str(" // ");
            text::hex(self.out, va.0);
        }
        self.out.push('\n');
    }

    /// Appends ` /* NAME */` after a non-trivial integer constant when the resolver names it.
    pub(crate) fn append_const_comment(&mut self, value: u64) {
        if self.input.options.raw {
            return;
        }
        if let Some(name) = self.input.names.constant_comment(value)
            && !name.is_empty()
            && !name.contains("*/")
        {
            self.out.push_str(" /* ");
            self.out.push_str(name);
            self.out.push_str(" */");
        }
    }

    /// The representation an assignment to `var` needs of its right-hand side.
    pub(crate) fn assign_want(&self, var: VarId) -> Want {
        let var = &self.ast.vars[var];
        match var.class {
            VarClass::Float => Want::F,
            _ if text::is_standard(var.ty.bits()) => Want::Int,
            // A bit, or a width held in a wider container: the stored value is exact.
            _ => Want::Z,
        }
    }

    fn assign(&mut self, var: VarId, value: crate::ExprId) {
        self.var_name(var);
        self.out.push_str(" = ");
        // A pointer variable takes a pointer.
        if let VarClass::Pointer(pointee) = self.ast.vars[var].class {
            return self.as_pointer(pointee, value);
        }
        let want = self.assign_want(var);
        self.expr(value, want, Ctx::NONE);
    }

    /// `value` as a pointer of class `Pointer(pointee)`: as it is when it is a variable of that
    /// class, else converted (`(struct s *)v1`, `(void *)(a1 + 8)`).
    /// Printed at the top of an expression (an assignment's or a `return`'s value).
    fn as_pointer(&mut self, pointee: u32, value: crate::ExprId) {
        let ast = self.ast;
        if let crate::ast::Expr::Var(v) = ast.expr(value)
            && ast.vars[v].class == VarClass::Pointer(pointee)
        {
            return self.natural(value, Ctx::NONE);
        }
        if matches!(ast.expr(value), crate::ast::Expr::Const(0)) {
            return self.out.push_str("NULL");
        }
        // A choice between two pointers: each arm as the pointer.
        if let crate::ast::Expr::Op { op: Op::Select, sub, args, .. } = ast.expr(value)
            && sub.lane().is_scalar()
            && [args[1], args[2]].iter().all(|&arm| {
                self.s.reprs.get(arm.index()) == Some(&Repr::P)
                    || matches!(ast.expr(arm), crate::ast::Expr::Const(0))
            })
        {
            self.condition(args[0], expr::Ctx::of(expr::P_COND + 1, false));
            self.out.push_str(" ? ");
            self.as_pointer(pointee, args[1]);
            self.out.push_str(" : ");
            self.as_pointer(pointee, args[2]);
            return;
        }
        // Byte arithmetic on a pointer, `p + 8` or `(void *)p + 8`: a `void *`, which C converts
        // to the variable's type.
        if self.is_pointer_offset(value) {
            return self.pointer_arith(value, true, Ctx::NONE);
        }
        // A pointer read from memory: through a pointer type of alignment 1, `void *` too.
        if let crate::ast::Expr::Load(addr) = ast.expr(value)
            && ast.ty(value).bits() == 64
            && !self.place(addr, 64, false)
            && self.vptr_at(addr).is_none()
        {
            self.out.push_str("*(ptr_u *)");
            return self.pointer(addr);
        }
        self.out.push('(');
        self.pointer_type(pointee);
        self.out.push(')');
        if self.s.reprs.get(value.index()) == Some(&Repr::P) {
            self.natural(value, Ctx::UNARY);
        } else {
            self.expr(value, Want::Z, Ctx::UNARY);
        }
    }

    fn block(&mut self, first: StmtId) {
        self.indent += 1;
        self.stmts(first);
        self.indent -= 1;
    }

    fn stmts(&mut self, first: StmtId) {
        let ast = self.ast;
        let mut after_noreturn = false;
        let mut at = first;
        while let Some(id) = at.expand() {
            let node = ast.stmts[id];
            at = node.next;
            // The point after a call that does not return prints as a remark on the call.
            let skip = after_noreturn && node.stmt == Stmt::Unreachable;
            after_noreturn = matches!(node.stmt, Stmt::Effect(effect) if ast.effects[effect].noreturn);
            if !skip {
                self.stmt(id, at.is_none());
            }
        }
    }

    fn if_chain(&mut self, id: StmtId) {
        let ast = self.ast;
        let node = ast.stmts[id];
        let Stmt::If { cond, then_body, else_body } = node.stmt else { return };
        self.out.push_str("if (");
        self.condition(cond, Ctx::NONE);
        // A jump alone, without `else`, takes the line of its test: `if (c) goto L;`.
        let jump = then_body.expand().filter(|&jump| {
            else_body.is_none()
                && ast.stmts[jump].next.is_none()
                && matches!(ast.stmt(jump), Stmt::Goto(_) | Stmt::Break | Stmt::Continue)
                && (self.facts.comments.is_empty() || ast.stmts[jump].va == node.va)
        });
        if let Some(jump) = jump {
            self.out.push_str(") ");
            match ast.stmt(jump) {
                Stmt::Goto(block) => {
                    self.out.push_str("goto ");
                    self.label_name(block);
                    self.out.push(';');
                }
                Stmt::Break => self.out.push_str("break;"),
                _ => self.out.push_str("continue;"),
            }
            return self.end(node.va);
        }
        self.out.push_str(") {");
        self.end(node.va);
        self.block(then_body);
        self.begin();
        self.out.push('}');
        let Some(first_else) = else_body.expand() else {
            return self.out.push('\n');
        };
        self.out.push_str(" else ");
        // `else if`: an else arm that is exactly one `if`.
        if matches!(ast.stmt(first_else), Stmt::If { .. }) && ast.stmts[first_else].next.is_none() {
            return self.if_chain(first_else);
        }
        self.out.push_str("{\n");
        self.block(else_body);
        self.begin();
        self.out.push_str("}\n");
    }

    fn comma_list(&mut self, first: StmtId) {
        let ast = self.ast;
        let mut any = false;
        for id in ast.body(first) {
            if let Stmt::Assign { var, value } = ast.stmt(id) {
                if core::mem::replace(&mut any, true) {
                    self.out.push_str(", ");
                }
                self.var_name(var);
                self.out.push_str(" = ");
                let want = self.assign_want(var);
                self.expr(value, want, Ctx::NONE);
            }
        }
    }

    /// The comments for the address of the statement about to print (each once).
    fn comments(&mut self, va: Va) {
        let comments = self.facts.comments;
        let start = comments.partition_point(|c| c.0 < va);
        for k in start..comments.len() {
            if comments[k].0 != va || self.s.comments_printed.get(k).copied().unwrap_or(true) {
                continue;
            }
            self.s.comments_printed[k] = true;
            for line in comments[k].1.lines() {
                self.begin();
                self.out.push_str("// ");
                self.out.push_str(line.trim_end());
                self.out.push('\n');
            }
        }
    }

    fn stmt(&mut self, id: StmtId, last: bool) {
        let ast = self.ast;
        let node = ast.stmts[id];
        if !self.facts.comments.is_empty() && node.va != SYNTHETIC && !matches!(node.stmt, Stmt::Label(_)) {
            self.comments(node.va);
        }
        if let Stmt::Label(block) = node.stmt {
            if !ast.label_is_used(block) {
                return;
            }
            for _ in 1..self.indent {
                self.out.push_str(INDENT);
            }
            self.label_name(block);
            // A label needs a statement after it.
            self.out.push_str(if last { ":;\n" } else { ":\n" });
            return;
        }
        self.begin();
        match node.stmt {
            Stmt::Assign { var, value } => {
                self.assign(var, value);
                self.out.push(';');
            }
            Stmt::Store { addr, value } => self.store(addr, value, node.va),
            Stmt::Effect(effect) => self.effect_stmt(&ast.effects[effect]),
            Stmt::Exit(effect) => self.exit(&ast.effects[effect]),
            Stmt::Intrinsic { id: intrinsic, args, outs } => {
                let desc = self.input.func.isa().intrinsics.get(intrinsic as usize);
                let outs = ast.out_list(outs);
                let results = desc.map_or(0, |desc| desc.results.len());
                let single = results == 1;
                if let (true, Some(out)) = (single, outs.first()) {
                    self.var_name(out.var);
                    self.out.push_str(" = ");
                }
                self.out.push_str(desc.map_or("intrinsic", |desc| desc.name));
                self.out.push('(');
                let mut any = false;
                for &arg in ast.expr_list(args) {
                    if core::mem::replace(&mut any, true) {
                        self.out.push_str(", ");
                    }
                    self.expr(arg, Want::Z, Ctx::NONE);
                }
                if !single {
                    for index in 0..results {
                        if core::mem::replace(&mut any, true) {
                            self.out.push_str(", ");
                        }
                        match outs.iter().find(|out| out.reg.index() == index) {
                            Some(out) => {
                                self.out.push('&');
                                self.var_name(out.var);
                            }
                            None => self.out.push_str("(void *)0"),
                        }
                    }
                }
                self.out.push_str(");");
            }
            Stmt::Eval(value) => {
                self.out.push_str("(void)(");
                self.expr(value, Want::Arg, Ctx::NONE);
                self.out.push_str(");");
            }
            Stmt::TrapIf { cond, kind } => {
                self.out.push_str("if (");
                self.condition(cond, Ctx::NONE);
                self.out.push_str(") __trap(\"");
                self.out.push_str(kind.name());
                self.out.push_str("\");");
            }
            Stmt::If { .. } => return self.if_chain(id),
            Stmt::Loop { body } => {
                self.out.push_str("for (;;) {");
                self.end(node.va);
                self.block(body);
                self.begin();
                self.out.push_str("}\n");
                return;
            }
            Stmt::While { cond, body } => {
                self.out.push_str("while (");
                self.condition(cond, Ctx::NONE);
                self.out.push_str(") {");
                self.end(node.va);
                self.block(body);
                self.begin();
                self.out.push_str("}\n");
                return;
            }
            Stmt::DoWhile { body, cond } => {
                self.out.push_str("do {\n");
                self.block(body);
                self.begin();
                self.out.push_str("} while (");
                self.condition(cond, Ctx::NONE);
                self.out.push_str(");");
            }
            Stmt::For { init, cond, step, body } => {
                self.out.push_str("for (");
                self.comma_list(init);
                self.out.push_str("; ");
                self.condition(cond, Ctx::NONE);
                self.out.push_str("; ");
                self.comma_list(step);
                self.out.push_str(") {");
                self.end(node.va);
                self.block(body);
                self.begin();
                self.out.push_str("}\n");
                return;
            }
            Stmt::Switch { value, cases } => {
                let signed = self.s.reprs.get(value.index()) == Some(&Repr::S);
                let bits = ast.ty(value).bits();
                let enumeration =
                    self.enum_of(value).and_then(|e| self.input.facts.enums.get(e as usize).copied());
                self.out.push_str("switch (");
                self.expr(value, if signed { Want::S } else { Want::Z }, Ctx::NONE);
                self.out.push_str(") {");
                self.end(node.va);
                for case in ast.case_list(cases) {
                    self.begin();
                    let mut any = false;
                    for &case_value in ast.case_value_list(case.values) {
                        if core::mem::replace(&mut any, true) {
                            self.out.push(' ');
                        }
                        self.out.push_str("case ");
                        let named = enumeration.is_some_and(|e| e.spell(case_value, self.out));
                        if named {
                            // The case's constant by name.
                        } else if signed && bits <= 64 {
                            let shift = 64 - bits.max(1);
                            let v = ((case_value << shift) as i64) >> shift;
                            text::signed(self.out, v);
                            if v >= 0 {
                                self.append_const_comment(case_value);
                            }
                        } else {
                            text::unsigned(self.out, case_value, false);
                            self.append_const_comment(case_value);
                        }
                        self.out.push(':');
                    }
                    if case.default {
                        self.out.push_str(if any { " default:" } else { "default:" });
                    }
                    self.out.push('\n');
                    self.block(case.body);
                }
                self.begin();
                self.out.push_str("}\n");
                return;
            }
            Stmt::Break => self.out.push_str("break;"),
            Stmt::Continue => self.out.push_str("continue;"),
            Stmt::Goto(block) => {
                self.out.push_str("goto ");
                self.label_name(block);
                self.out.push(';');
            }
            Stmt::Trap(kind) => {
                self.out.push_str("__trap(\"");
                self.out.push_str(kind.name());
                self.out.push_str("\");");
            }
            Stmt::Unreachable => self.out.push_str("__unreachable();"),
            Stmt::Label(_) => {}
        }
        self.end(node.va);
    }

    fn store(&mut self, addr: crate::ExprId, value: crate::ExprId, va: Va) {
        let bits = self.ast.ty(value).bits();
        let float = self.s.reprs.get(value.index()) == Some(&Repr::F) && matches!(bits, 32 | 64);
        if self.split_store(addr, value, va) {
            return;
        }
        if !matches!(bits, 8 | 16 | 32 | 64 | 128 | 256 | 512) {
            // No C type has this size: the helper writes exactly `bits / 8` bytes.
            self.out.push_str("store_w(");
            self.expr(addr, Want::Arg, Ctx::NONE);
            self.out.push_str(", ");
            self.expr(value, Want::Z, Ctx::NONE);
            self.out.push_str(", ");
            text::dec(self.out, u64::from(bits / 8));
            return self.out.push_str(");");
        }
        if bits == 64
            && !float
            && let Some((var, fact)) = self.vptr_at(addr)
        {
            // A vtable pointer installed (a constructor or destructor): the same 8 bytes,
            // through the class layout's pointer member.
            let member = fact.member;
            self.var_name(var);
            self.out.push_str("->");
            self.out.push_str(member);
            self.out.push_str(" = (void *)");
            self.pointer(value);
        } else if float && self.float_place(addr, bits, true) {
            self.out.push_str(" = ");
            self.expr(value, Want::F, Ctx::NONE);
        } else if self.place(addr, bits, true) {
            self.out.push_str(" = ");
            // A constant stored into a field of an enum's type: by name.
            let named = match self.ast.expr(value) {
                crate::ast::Expr::Const(imm) => self
                    .enum_at(addr, bits)
                    .and_then(|e| self.input.facts.enums.get(e as usize).copied())
                    .is_some_and(|e| e.spell(imm, self.out)),
                _ => false,
            };
            if !named {
                self.expr(value, Want::Int, Ctx::NONE);
            }
        } else if float {
            self.load(addr, bits, Want::F, Ctx::NONE);
            self.out.push_str(" = ");
            self.expr(value, Want::F, Ctx::NONE);
        } else if bits == u32::from(self.input.func.isa().ptr_bits)
            && (self.s.reprs.get(value.index()) == Some(&Repr::P) || self.is_pointer_offset(value))
        {
            // A pointer stored: through a pointer type of alignment 1, as it is.
            self.out.push_str("*(ptr_u *)");
            self.pointer(addr);
            self.out.push_str(" = ");
            self.pointer_value(value);
        } else {
            self.load(addr, bits, Want::Z, Ctx::NONE);
            self.out.push_str(" = ");
            self.expr(value, Want::Int, Ctx::NONE);
        }
        self.out.push(';');
    }

    /// A store of a value whose two halves the text has separately (a `concat` of two halves; of
    /// 128 bits, a zero extension of the low half or a constant that is not zero) prints as two
    /// stores, the low half at the address and the high half after it (`*(uint64_u *)(v1 + 224) = 1624;
    /// *(uint64_u *)(v1 + 232) = 0;`, or two fields): the same bytes, written in one statement
    /// position. The address is computed from variables and constants only, so the first store
    /// cannot change it. A location the text names whole (a frame scalar, a field of that width)
    /// keeps one store.
    fn split_store(&mut self, addr: ExprId, value: ExprId, va: Va) -> bool {
        let ast = self.ast;
        let bits = ast.ty(value).bits();
        if !matches!(bits, 64 | 128) || self.place(addr, bits, false) || !self.repeatable(addr, 4) {
            return false;
        }
        let half = bits / 2;
        let scalar_with = |args: [ExprId; 3], index: usize| ast.ty(args[index]).bits() == half;
        let (low, high) = match ast.expr(value) {
            Expr::Op { op: Op::Concat, sub, args, .. } if sub.lane().is_scalar() && scalar_with(args, 1) => {
                (Half::Expr(args[1]), Half::Expr(args[0]))
            }
            // A 64-bit value zero-extended from 32 bits is one number (`*(uint64_u *)p = v1;`).
            Expr::Op { op: Op::ZExt, sub, args, .. }
                if bits == 128 && sub.lane().is_scalar() && scalar_with(args, 0) =>
            {
                (Half::Expr(args[0]), Half::Const(0))
            }
            // A 64-bit constant is one number (or an address).
            Expr::Const(imm) if imm != 0 && bits == 128 => (Half::Const(imm), Half::Const(0)),
            Expr::ConstWide(start) if bits == 128 => {
                let limbs = ast.wide.get(start as usize..).unwrap_or(&[]);
                let limb = |index: usize| limbs.get(index).copied().unwrap_or(0);
                if limb(0) == 0 && limb(1) == 0 {
                    return false;
                }
                (Half::Const(limb(0)), Half::Const(limb(1)))
            }
            _ => return false,
        };
        self.half_store(addr, 0, half, low);
        self.out.push(';');
        self.end(va);
        self.begin();
        self.half_store(addr, u64::from(half / 8), half, high);
        self.out.push(';');
        true
    }

    /// Whether evaluating `addr` twice gives the same value with no effect: variables, frame
    /// addresses and constants combined by operations that cannot trap (no load, no call).
    fn repeatable(&self, addr: ExprId, depth: u32) -> bool {
        match self.ast.expr(addr) {
            Expr::Var(_) | Expr::FrameAddr(_) | Expr::Const(_) => true,
            Expr::Op { op, sub, args, .. } if depth > 0 && sub.lane().is_scalar() && !op.may_trap() => args
                .iter()
                .take(crate::ast::op_arity(op))
                .all(|&arg| arg.is_none() || self.repeatable(arg, depth - 1)),
            _ => false,
        }
    }

    /// One half of a split store: `half` bits at `offset` bytes after `addr`, named when a
    /// field or a frame scalar is exactly there.
    fn half_store(&mut self, addr: ExprId, offset: u64, half: u32, value: Half) {
        let pointer = match value {
            Half::Expr(e) => self.s.reprs.get(e.index()) == Some(&Repr::P),
            Half::Const(imm) => half == 64 && expr::is_symbol(self.input, imm, 64),
        };
        let float = matches!(value, Half::Expr(e) if self.s.reprs.get(e.index()) == Some(&Repr::F));
        // A field or frame scalar the text names has an integer type: the half converts to it
        // like any stored value (a pointer cast, a float's bits).
        let named = self.place_at(addr, offset, half);
        if !named {
            self.out.push_str("*(");
            self.out.push_str(match (half, pointer, float) {
                (64, true, _) => "ptr_u",
                (64, _, true) => "double_u",
                (32, _, true) => "float_u",
                (64, ..) => "uint64_u",
                _ => "uint32_u",
            });
            self.out.push_str(" *)");
            self.address_plus(addr, offset);
        }
        self.out.push_str(" = ");
        match value {
            Half::Expr(e) if named => self.expr(e, Want::Int, Ctx::NONE),
            Half::Expr(e) if pointer => self.pointer_value(e),
            Half::Expr(e) => self.expr(e, if float { Want::F } else { Want::Int }, Ctx::NONE),
            Half::Const(imm) if pointer => {
                self.out.push_str(if named { "(uint64_t)" } else { "(void *)" });
                self.natural_constant(imm);
            }
            Half::Const(imm) => text::unsigned(self.out, imm, false),
        }
    }

    /// A pointer value stored through `ptr_u`: as it is, a sum as byte arithmetic on a `void *`,
    /// and the address of a global through `(void *)` (it may be `const`, which an assignment
    /// to a `void *` would drop silently).
    fn pointer_value(&mut self, value: ExprId) {
        let ast = self.ast;
        if self.is_pointer_offset(value) {
            return self.pointer_arith(value, true, Ctx::NONE);
        }
        if let Expr::Const(imm) = ast.expr(value)
            && self.input.names.string_literal(Va(imm)).is_none()
        {
            self.out.push_str("(void *)");
            return self.natural(value, Ctx::UNARY);
        }
        self.natural(value, Ctx::NONE);
    }

    /// Prints the name of the location of `bits` bits at `offset` bytes after `addr` when it
    /// has one (a field of the pointer variable `addr` or `addr + c` points to, a frame scalar).
    fn place_at(&mut self, addr: ExprId, offset: u64, bits: u32) -> bool {
        let ast = self.ast;
        match ast.expr(addr) {
            Expr::FrameAddr(at) => {
                let at = at.wrapping_add(offset as i64);
                match ast.frame_object(at) {
                    Some(object) if object.scalar && object.offset == at && object.size * 8 == bits => {
                        let object = *object;
                        self.frame_name(&object);
                        true
                    }
                    _ => false,
                }
            }
            Expr::Var(var) => self.field_at_offset(var, offset, bits),
            Expr::Op { op: Op::Add, args, .. } => match (ast.expr(args[0]), ast.expr(args[1])) {
                (Expr::Var(var), Expr::Const(c)) => self.field_at_offset(var, c.wrapping_add(offset), bits),
                _ => false,
            },
            _ => false,
        }
    }

    /// `addr + offset` as a pointer, for a memory access.
    fn address_plus(&mut self, addr: ExprId, offset: u64) {
        if offset == 0 {
            return self.pointer(addr);
        }
        if let Expr::FrameAddr(at) = self.ast.expr(addr) {
            return self.frame_pointer(at.wrapping_add(offset as i64));
        }
        self.out.push('(');
        self.pointer_arith_plus(addr, offset);
        self.out.push(')');
    }

    /// A call or an unknown effect as a statement.
    fn effect_stmt(&mut self, effect: &Effect) {
        let ast = self.ast;
        if effect.kind == EffectKind::Unknown {
            self.out.push_str("__unknown(\"");
            self.out.push_str(effect.reason.name());
            if let Some(mnemonic) = self.input.names.mnemonic(effect.va) {
                self.out.push(' ');
                for byte in
                    mnemonic.bytes().filter(|byte| byte.is_ascii_graphic() && !matches!(byte, b'"' | b'\\'))
                {
                    self.out.push(byte as char);
                }
            }
            if effect.mem != fd_ir::MemEffect::None {
                self.out.push_str(" mem=");
                self.out.push_str(effect.mem.name());
            }
            self.out.push('"');
            if !ast.effect_shown(effect).is_empty() || !ast.effect_outs(effect).is_empty() {
                self.out.push_str(", ");
            }
            self.effect_args(effect, true);
            self.out.push_str(");");
            return;
        }
        if let Some(out) = effect.primary.and_then(|index| ast.effect_outs(effect).get(index as usize))
            && out.var.is_some()
        {
            self.var_name(out.var);
            self.out.push_str(" = ");
            match ast.vars[out.var].class {
                VarClass::Pointer(pointee) => {
                    self.out.push('(');
                    self.pointer_type(pointee);
                    self.out.push(')');
                }
                // The import's own prototype may return a pointer.
                _ if self.untyped_import_call(effect) => {
                    self.out.push('(');
                    self.out.push_str(text::unsigned_type(ast.vars[out.var].ty.bits()));
                    self.out.push(')');
                }
                _ => {}
            }
        }
        self.call(effect);
        self.out.push(';');
        if effect.noreturn {
            self.out.push_str(" /* does not return */");
        }
    }

    /// A call of an import without a fact: its C type is the library's prototype, which the
    /// text does not know (a pointer for `calloc`), so its value converts like a pointer.
    pub(crate) fn untyped_import_call(&self, effect: &Effect) -> bool {
        expr::untyped_import_call(self.input, effect)
    }

    /// The value of a `return` of a result of `bits` bits narrower than its register: the low
    /// part the lowering built, its extension and truncation left to the conversion to the
    /// declared type. Only those that keep the low `bits` bits: a truncation below `bits` (the
    /// IR's own, `(uint8_t)x` returned as a `uint16_t`) changes them, and prints; a zero
    /// extension of a narrower value is C's conversion of its exact unsigned value.
    fn narrow_return(&mut self, value: ExprId, bits: u32, want: Want) {
        let ast = self.ast;
        let mut inner = value;
        if let Expr::Op { op: Op::ZExt, args, .. } = ast.expr(inner)
            && ast.ty(args[0]).bits() < bits
            && want == Want::Low
        {
            return self.expr(args[0], Want::Z, Ctx::NONE);
        }
        if let Expr::Op { op: Op::ZExt, args, .. } = ast.expr(inner)
            && ast.ty(args[0]).bits() >= bits
        {
            inner = args[0];
            if let Expr::Op { op: Op::Trunc, args, .. } = ast.expr(inner)
                && ast.ty(args[0]).bits() <= 64
                && ast.ty(inner).bits() >= bits
            {
                inner = args[0];
            }
        }
        self.expr(inner, want, Ctx::NONE);
    }

    /// `return`, a tail call or an unresolved indirect jump.
    fn exit(&mut self, effect: &Effect) {
        let ast = self.ast;
        let isa = self.input.func.isa();
        let args = ast.effect_args(effect);
        match effect.kind {
            EffectKind::Return => match self.returns {
                Returns::Nothing => self.out.push_str("return;"),
                Returns::Reg(reg) => {
                    // The register's value, shown or not: the function returns one.
                    match args.iter().find(|arg| arg.reg == reg) {
                        Some(arg) => {
                            self.out.push_str("return ");
                            if self.facts.result.is_none() {
                                write_reg_comment(self.out, "", isa.reg_name(reg));
                            }
                            // A function declared to return a pointer returns one.
                            match self.facts.result.and_then(|result| result.ty) {
                                Some(TypeHint::Ptr { pointee })
                                    if self.ast.ty(arg.value).bits() == u32::from(isa.ptr_bits) =>
                                {
                                    let pointee = pointee
                                        .filter(|&index| (index as usize) < self.facts.structs.len())
                                        .unwrap_or(u32::MAX);
                                    self.as_pointer(pointee, arg.value);
                                }
                                // Narrower than the register: the low part, which C converts
                                // to the declared type.
                                _ if let Some((_, bits, kind)) =
                                    crate::lower::narrow_result(self.input.func, &self.facts) =>
                                {
                                    let want = if kind == crate::lower::NarrowKind::Float {
                                        Want::F
                                    } else {
                                        Want::Low
                                    };
                                    self.narrow_return(arg.value, bits, want)
                                }
                                _ => self.expr(arg.value, Want::Int, Ctx::NONE),
                            }
                            self.out.push(';');
                        }
                        // Left out because it holds what a call left there (the only entry of
                        // a result register the text leaves out): say so.
                        None => {
                            self.out.push_str("return __clobbered_");
                            self.out.push_str(isa.reg_name(reg));
                            self.out.push(';');
                        }
                    }
                }
                Returns::Several => {
                    self.out.push_str("return __regs(");
                    let mut any = false;
                    for &index in ast.effect_shown(effect) {
                        let Some(arg) = args.get(index as usize) else { continue };
                        if core::mem::replace(&mut any, true) {
                            self.out.push_str(", ");
                        }
                        write_reg_comment(self.out, "", isa.reg_name(arg.reg));
                        self.expr(arg.value, Want::Int, Ctx::NONE);
                    }
                    self.out.push_str(");");
                }
            },
            EffectKind::TailCall => {
                // An import's prototype comes from outside the binary and may be `void`: the
                // macro returns its value either way. Other callees without a fact are
                // declared from what the binary shows.
                let import = self.untyped_import_call(effect);
                if self.returns == Returns::Nothing || effect.void_result {
                    self.call(effect);
                    self.out.push_str("; return;");
                } else if self.returns == Returns::Several {
                    self.out.push_str("return __tailcall(");
                    self.call(effect);
                    self.out.push_str(");");
                } else if let (true, Returns::Reg(reg)) = (import, self.returns) {
                    self.out.push_str("return __tailcall_value(");
                    let bits = isa.reg_ty(reg).map_or(64, |ty| ty.bits());
                    self.out.push_str(text::unsigned_type(bits));
                    self.out.push_str(", ");
                    self.call(effect);
                    self.out.push_str(");");
                } else {
                    self.out.push_str("return ");
                    self.call(effect);
                    self.out.push(';');
                }
            }
            _ => {
                self.out.push_str("__indirect_jump(");
                self.expr(effect.target, Want::Int, Ctx::NONE);
                if !ast.effect_shown(effect).is_empty() {
                    self.out.push_str(", ");
                }
                self.effect_args(effect, false);
                self.out.push_str(");");
            }
        }
    }
}

/// One half of a split store (`Printer::split_store`).
#[derive(Clone, Copy)]
enum Half {
    Expr(ExprId),
    Const(u64),
}
