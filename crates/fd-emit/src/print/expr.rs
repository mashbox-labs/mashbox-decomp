//! Expressions as C text.
//!
//! The dialect (see `docs/internals/EMIT.md`): C as gcc and clang compile it with `-fwrapv
//! -fno-strict-aliasing` for a target with 32-bit `int`. An expression node of `w` bits is printed
//! in one of a few *representations*, and the printer converts where an operator needs another:
//!
//! - `Z`: the C value is the node's value zero-extended; for `w >= 32` the C type is exactly the
//!   unsigned type of `w` bits;
//! - `S`: the C value is the node's value sign-extended, in a signed type (exactly `w` bits for
//!   `w >= 32`);
//! - `D`: only the low `w` bits are right (narrow arithmetic after integer promotion, or
//!   arithmetic in the container of a width C has no type for);
//! - `F`: a `float` or `double`; `P`: a pointer; `Lit`: an integer literal, printed as asked.

use fd_core::Va;
use fd_ir::{FloatCC, IntCC, MinMaxKind, Op, RoundMode, Ty, UndefReason};

use super::text::{self, container, float_type, is_standard, signed_type, unsigned_type};
use super::{Printer, write_reg_comment};
use crate::ast::{Effect, Expr, ExprId, NO_REG, VarClass, op_arity};
use crate::facts::AddressKind;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Repr {
    Z,
    S,
    D,
    F,
    P,
    Lit,
}

/// What a context needs from an operand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Want {
    /// The exact value, unsigned.
    Z,
    /// The exact value, signed.
    S,
    /// The low bits (an operand of wrapping arithmetic, or a value C truncates on assignment).
    Low,
    /// Any integer whose conversion to the node's width gives the value; pointers pass.
    Int,
    /// A call argument: any exact representation, as it is.
    Arg,
    F,
}

// Precedence levels of C, loosest first.
pub(crate) const P_NONE: u8 = 0;
pub(crate) const P_COND: u8 = 3;
const P_LOR: u8 = 4;
const P_LAND: u8 = 5;
const P_BOR: u8 = 6;
const P_BXOR: u8 = 7;
const P_BAND: u8 = 8;
const P_EQ: u8 = 9;
const P_REL: u8 = 10;
const P_SHIFT: u8 = 11;
const P_ADD: u8 = 12;
const P_MUL: u8 = 13;
pub(crate) const P_UNARY: u8 = 14;

/// Where an expression is printed: the precedence of the operator around it, on which side, and
/// (for chains like `a + b + c`) which associative operator that is.
#[derive(Clone, Copy)]
pub(crate) struct Ctx {
    prec: u8,
    right: bool,
    chain: Op,
}

impl Ctx {
    pub(crate) const NONE: Ctx = Ctx { prec: P_NONE, right: false, chain: Op::Nop };
    pub(crate) const UNARY: Ctx = Ctx { prec: P_UNARY, right: false, chain: Op::Nop };

    pub(crate) const fn of(prec: u8, right: bool) -> Ctx {
        Ctx { prec, right, chain: Op::Nop }
    }
}

/// Whether a binary expression of precedence `prec` (operator `op`) needs parentheses in `ctx`.
/// Stricter than C: mixes that compilers warn about or readers trip over are parenthesised.
fn needs_parens(ctx: Ctx, prec: u8, op: Op) -> bool {
    if ctx.prec == P_NONE {
        return false;
    }
    if prec < ctx.prec {
        return true;
    }
    // `a < b == c` is legal C and never what a reader expects.
    if matches!(ctx.prec, P_EQ | P_REL) && matches!(prec, P_EQ | P_REL) {
        return true;
    }
    if prec == ctx.prec {
        // A right operand at the same level keeps its parentheses even for the same operator:
        // `a * (b / c * d)` is not `a * b / c * d`, and an operand that prints narrower than
        // the operator's type (a conversion C makes, section 2 of EMIT.md) would meet the wrong
        // neighbour (`x32 | (y | z64)` is not `x32 | y | z64`). Only `&&` and `||` regroup
        // freely.
        return ctx.right && !(ctx.chain == op && matches!(prec, P_LAND | P_LOR));
    }
    match ctx.prec {
        P_BOR | P_BXOR | P_BAND | P_SHIFT => true,
        P_LOR => prec == P_LAND,
        P_EQ | P_REL => prec <= P_REL,
        P_ADD | P_MUL => prec == P_SHIFT,
        _ => false,
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

/// `value` (a constant of `bits` <= 64 bits) read as signed.
fn sext64(value: u64, bits: u32) -> i64 {
    if bits == 0 || bits >= 64 {
        return value as i64;
    }
    ((value << (64 - bits)) as i64) >> (64 - bits)
}

impl Printer<'_> {
    /// Computes the natural representation of every expression node, children first (nodes are
    /// created bottom-up, so id order is enough).
    pub(crate) fn compute_reprs(&mut self) {
        let ast = self.ast;
        let input = self.input;
        let reprs = &mut self.s.reprs;
        reprs.clear();
        reprs.reserve(ast.exprs.len());
        for node in ast.exprs.iter() {
            let bits = node.ty.bits();
            let get = |id: ExprId| get_or(reprs, id);
            let repr = match node.expr {
                // A constant the resolver names is an address: a pointer like any other.
                Expr::Const(imm) if is_symbol(input, imm, bits) => Repr::P,
                Expr::Const(_) => Repr::Lit,
                Expr::Var(var) => match ast.vars[var].class {
                    VarClass::Signed => Repr::S,
                    VarClass::Float => Repr::F,
                    VarClass::Pointer(_) => Repr::P,
                    VarClass::Unsigned => Repr::Z,
                },
                Expr::FrameAddr(_) => Repr::P,
                Expr::Call(effect) if untyped_import_call(input, &ast.effects[effect]) => Repr::P,
                // `p + c` where `p`'s structure has a field at `c`: `&p->field`.
                Expr::Op { op: Op::Add, args, .. } if field_at(ast, input, args).is_some() => Repr::P,
                Expr::Seq { value, .. } => get(value),
                // A shift whose count may reach the width is a helper call.
                Expr::Op { op: Op::Shl | Op::LShr | Op::AShr, sub, args, .. }
                    if sub.lane().is_scalar() && !count_in_range(ast, args[1], bits) =>
                {
                    Repr::Z
                }
                Expr::Op { op, sub, args, .. } if sub.lane().is_scalar() && bits <= 128 => {
                    op_repr(op, bits, get_or(reprs, args[0]), get_or(reprs, args[1]), get_or(reprs, args[2]))
                }
                _ => Repr::Z,
            };
            reprs.push(repr);
        }
        // A constant the code reads or writes through is an address by its use: named when the
        // resolver knows what is there.
        let accessed = |reprs: &mut Vec<Repr>, addr: ExprId| {
            if let Expr::Const(imm) = ast.expr(addr)
                && reprs.get(addr.index()) == Some(&Repr::Lit)
                && ast.ty(addr).bits() == u32::from(input.func.isa().ptr_bits)
                && input.names.accessed_address(Va(imm)) != AddressKind::Unknown
            {
                reprs[addr.index()] = Repr::P;
            }
        };
        for node in ast.exprs.iter() {
            if let Expr::Load(addr) = node.expr {
                accessed(reprs, addr);
            }
        }
        for node in ast.stmts.iter() {
            if let crate::ast::Stmt::Store { addr, .. } = node.stmt {
                accessed(reprs, addr);
            }
        }
        // Where a pointer sum may be: children first, as above.
        let has_pointer = &mut self.s.has_pointer;
        has_pointer.clear();
        has_pointer.reserve(ast.exprs.len());
        for (index, node) in ast.exprs.iter().enumerate() {
            let here = reprs.get(index) == Some(&Repr::P)
                || match node.expr {
                    Expr::Op { op: Op::Add | Op::Sub, sub, args, .. } if sub.lane().is_scalar() => args[..2]
                        .iter()
                        .any(|&arg| arg.is_some() && has_pointer.get(arg.index()) == Some(&true)),
                    _ => false,
                };
            has_pointer.push(here);
        }
    }

    #[inline]
    fn repr(&self, id: ExprId) -> Repr {
        self.s.reprs.get(id.index()).copied().unwrap_or(Repr::Z)
    }

    fn open(&mut self, parens: bool) {
        if parens {
            self.out.push('(');
        }
    }

    fn close(&mut self, parens: bool) {
        if parens {
            self.out.push(')');
        }
    }

    /// Prints `id` so that it has the representation `want`.
    pub(crate) fn expr(&mut self, id: ExprId, want: Want, ctx: Ctx) {
        let node = self.ast.exprs[id];
        let bits = node.ty.bits();
        // Nodes that print in the wanted representation directly.
        match node.expr {
            Expr::Const(imm) if want == Want::F || self.repr(id) != Repr::P => {
                return self.constant(imm, node.ty, want, ctx);
            }
            // A width change C's own conversion makes: the operand as it is.
            Expr::Op { op: op @ (Op::ZExt | Op::SExt | Op::Trunc), sub, args, .. }
                if sub.lane().is_scalar() && self.converts_implicitly(op, bits, args[0], want) =>
            {
                let inner = match op {
                    Op::ZExt => Want::Z,
                    Op::SExt => Want::S,
                    _ => Want::Low,
                };
                return self.expr(args[0], inner, ctx);
            }
            Expr::Op { op: op @ (Op::SExt | Op::Trunc), sub, args, .. }
                if sub.lane().is_scalar() && is_standard(bits) && self.ast.ty(args[0]).bits() <= 128 =>
            {
                return self.int_cast(op, bits, args[0], want, ctx);
            }
            // A float read through a structure's float field.
            Expr::Load(addr)
                if want == Want::F && matches!(bits, 32 | 64) && self.float_place(addr, bits, false) =>
            {
                self.float_place(addr, bits, true);
                return;
            }
            // A load is typed by its use, unless the location has a name.
            Expr::Load(addr)
                if (want == Want::S || (want == Want::F && matches!(bits, 32 | 64)))
                    && matches!(bits, 8 | 16 | 32 | 64)
                    && !self.place(addr, bits, false) =>
            {
                return self.load(addr, bits, want, ctx);
            }
            _ => {}
        }
        let repr = self.repr(id);
        let standard = is_standard(bits);
        // (prefix cast, function wrapper, representation of the wrapped expression)
        let unsigned_cast = || unsigned_type(bits);
        enum Conv {
            None,
            Cast(&'static str),
            Mask,
            Sext,
            Func(&'static str, Option<Want>),
        }
        let float_bits = if bits == 32 { "as_u32" } else { "as_u64" };
        let conv = match (want, repr) {
            (Want::F, Repr::F) => Conv::None,
            (Want::F, Repr::Z) => Conv::Func(if bits == 32 { "as_f32" } else { "as_f64" }, None),
            (Want::F, _) => Conv::Func(if bits == 32 { "as_f32" } else { "as_f64" }, Some(Want::Z)),
            (Want::Z, Repr::Z | Repr::Lit) | (Want::S, Repr::S | Repr::Lit) => Conv::None,
            (Want::Z, Repr::S | Repr::D) | (Want::Arg, Repr::D) | (Want::Int, Repr::D | Repr::S)
                if !standard =>
            {
                Conv::Mask
            }
            (Want::Z, Repr::S | Repr::D) | (Want::Arg, Repr::D) => Conv::Cast(unsigned_cast()),
            (Want::Z | Want::Low | Want::Int, Repr::P) => Conv::Cast("uint64_t"),
            (Want::S, Repr::Z | Repr::D) if !standard => Conv::Sext,
            (Want::S, Repr::Z | Repr::D) => Conv::Cast(signed_type(bits)),
            (Want::S, Repr::P) => Conv::Cast("int64_t"),
            (Want::S, Repr::F) => Conv::Func(float_bits, None),
            (_, Repr::F) if want != Want::Arg => Conv::Func(float_bits, None),
            _ => Conv::None,
        };
        match conv {
            Conv::None => self.natural(id, ctx),
            Conv::Cast(ty) => {
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push('(');
                self.out.push_str(ty);
                self.out.push(')');
                self.natural(id, Ctx::UNARY);
                self.close(parens);
            }
            Conv::Mask => {
                let parens = needs_parens(ctx, P_BAND, Op::Nop);
                self.open(parens);
                self.natural(id, Ctx::of(P_BAND, false));
                self.out.push_str(" & ");
                self.wide_literal(
                    mask(bits.min(64)),
                    if bits > 64 { mask(bits - 64) } else { 0 },
                    bits,
                    true,
                );
                self.close(parens);
            }
            // A bit read as signed is 0 or -1.
            Conv::Sext if bits == 1 => {
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push_str("-(int32_t)");
                if repr == Repr::D {
                    self.out.push('(');
                    self.natural(id, Ctx::of(P_BAND, false));
                    self.out.push_str(" & 1)");
                } else {
                    self.natural(id, Ctx::UNARY);
                }
                self.close(parens);
            }
            Conv::Sext => {
                self.out.push_str("sext(");
                self.natural(id, Ctx::NONE);
                self.out.push_str(", ");
                text::dec(self.out, u64::from(bits));
                self.out.push(')');
            }
            Conv::Func(name, inner) => {
                // `(int32_t)as_u32(f)` for a signed reading of float bits.
                let signed = want == Want::S && repr == Repr::F;
                let parens = signed && ctx.prec > P_UNARY;
                self.open(parens);
                if signed {
                    self.out.push('(');
                    self.out.push_str(signed_type(bits));
                    self.out.push(')');
                }
                self.out.push_str(name);
                self.out.push('(');
                match inner {
                    Some(want) => self.expr(id, want, Ctx::NONE),
                    None => self.natural(id, Ctx::NONE),
                }
                self.out.push(')');
                self.close(parens);
            }
        }
    }

    /// Whether a zero or sign extension or a truncation to `bits` bits of `operand`, wanted as
    /// `want`, is a conversion C makes by itself, so that the operand prints without the cast:
    /// an assignment, a store or a `return` (`Want::Int`) converts its value to the destination's
    /// type, which has the node's width. An extension that is an operand of narrow wrapping
    /// arithmetic (`Want::Low`, below 32 bits) is promoted to at least `int` either way, and its
    /// operand printed exact keeps the representation the operator's own was computed from (a
    /// truncation would not: its operand's other bits would make a clean operand dirty). The
    /// operand then prints as what the extension reads (exact unsigned for a zero extension,
    /// exact signed for a sign extension: either converts to the extended value) or as its low
    /// bits (a truncation).
    fn converts_implicitly(&self, op: Op, bits: u32, operand: ExprId, want: Want) -> bool {
        let from = self.ast.ty(operand).bits();
        let context = match want {
            Want::Int => true,
            Want::Low => bits < 32 && op != Op::Trunc,
            _ => false,
        };
        let operand_ok = match self.repr(operand) {
            Repr::F | Repr::P => false,
            // A narrower operand of a truncation is no truncation; and a call's value, or
            // arithmetic on one, may be a pointer in C (a library function's prototype), which
            // only the cast converts to an integer.
            _ => op != Op::Trunc || (from > bits && !self.holds_call(operand)),
        };
        context && is_standard(bits) && from <= 128 && operand_ok
    }

    /// Whether `id` is a call, or an addition or subtraction with a call as an operand.
    fn holds_call(&self, id: ExprId) -> bool {
        match self.ast.expr(id) {
            Expr::Call(_) => true,
            Expr::Op { op: Op::Add | Op::Sub, args, .. } => {
                args[..2].iter().any(|&arg| arg.is_some() && matches!(self.ast.expr(arg), Expr::Call(_)))
            }
            _ => false,
        }
    }

    /// The pointer and the offset of `id` when it is an address computed from a pointer, 64
    /// bits: `p + x`, `x + p` or `p - x` of a pointer `p` (or such a sum) and an integer `x`,
    /// unless `x` is a constant outside a field-like range (-64 KiB to 1 MiB: a far constant is no
    /// offset into the object). Where a pointer is wanted it prints as byte arithmetic on the
    /// pointer, `p + x` (GNU C: arithmetic on a `void *` counts bytes) or `(void *)p + x`.
    pub(crate) fn pointer_sum(&self, id: ExprId) -> Option<(ExprId, ExprId)> {
        if self.s.has_pointer.get(id.index()) != Some(&true) {
            return None;
        }
        let node = self.ast.exprs[id];
        let Expr::Op { op: op @ (Op::Add | Op::Sub), sub, args, .. } = node.expr else { return None };
        if !sub.lane().is_scalar() || node.ty.bits() != 64 {
            return None;
        }
        let base = |x: ExprId| self.repr(x) == Repr::P || self.pointer_sum(x).is_some();
        let offset = |x: ExprId| match self.ast.expr(x) {
            Expr::Const(c) => (-0x10000..0x10_0000).contains(&(c as i64)),
            _ => true,
        };
        if base(args[0]) && offset(args[1]) {
            Some((args[0], args[1]))
        } else if op == Op::Add && base(args[1]) && offset(args[0]) {
            Some((args[1], args[0]))
        } else {
            None
        }
    }

    /// Whether `id` is a [`pointer_sum`](Self::pointer_sum).
    pub(crate) fn is_pointer_offset(&self, id: ExprId) -> bool {
        self.pointer_sum(id).is_some()
    }

    /// Whether the pointer `id` prints as a pointer whose arithmetic counts bytes: a `void *`
    /// variable; and, unless a `void *` is needed (`void_only`), a frame array (`uint8_t[]`) or a
    /// string literal.
    fn byte_pointer(&self, id: ExprId, void_only: bool) -> bool {
        match self.ast.expr(id) {
            Expr::Var(var) => match self.ast.vars[var].class {
                VarClass::Pointer(pointee) => self
                    .input
                    .facts
                    .structs
                    .get(pointee as usize)
                    .is_none_or(|record| record.pointer.is_none() && !text::is_identifier(record.name)),
                _ => false,
            },
            Expr::FrameAddr(offset) => {
                !void_only && self.ast.frame_object(offset).is_some_and(|object| !object.scalar)
            }
            Expr::Const(imm) => {
                !void_only
                    && (self.input.names.string_literal(Va(imm)).is_some() || self.byte_array_global(imm))
            }
            _ => false,
        }
    }

    /// Whether the constant `imm` names an unnamed global declared as an array of bytes.
    fn byte_array_global(&self, imm: u64) -> bool {
        let names = self.input.names;
        let va = Va(imm);
        names.string_literal(va).is_none()
            && names.wide_literal(va).is_none()
            && names.function_name(va).is_none()
            && names.import_name(va).is_none()
            && names.data_name(va).is_none()
            && names.address_kind(va) == AddressKind::Data
            && names.byte_array(va)
    }

    /// A [`pointer_sum`](Self::pointer_sum) as byte arithmetic on its pointer: `p + x` when `p`
    /// counts bytes, else `(void *)p + x`. With `void_only` the expression is a `void *`, which C
    /// converts to any pointer type.
    pub(crate) fn pointer_arith(&mut self, id: ExprId, void_only: bool, ctx: Ctx) {
        let Some((base, offset)) = self.pointer_sum(id) else { return self.expr(id, Want::Z, ctx) };
        let subtract = matches!(self.ast.expr(id), Expr::Op { op: Op::Sub, .. });
        let parens = needs_parens(ctx, P_ADD, Op::Nop);
        self.open(parens);
        self.pointer_base(base, void_only);
        // `p + 0xff..f8` is `p - 8`.
        let mut symbol = if subtract { " - " } else { " + " };
        if let Expr::Const(imm) = self.ast.expr(offset)
            && (-0x10000..0).contains(&(imm as i64))
        {
            symbol = if subtract { " + " } else { " - " };
            self.out.push_str(symbol);
            text::unsigned(self.out, (imm as i64).unsigned_abs(), false);
        } else {
            self.out.push_str(symbol);
            // C adds the offset's value: an extension needs no cast, a truncation does.
            let want = match self.ast.expr(offset) {
                Expr::Op { op: Op::Trunc | Op::Extract, .. } => Want::Z,
                _ => Want::Int,
            };
            self.expr(offset, want, Ctx::of(P_ADD, true));
        }
        self.close(parens);
    }

    /// The pointer of a [`pointer_sum`](Self::pointer_sum), as a pointer whose arithmetic counts
    /// bytes, on the left of a `+`.
    fn pointer_base(&mut self, base: ExprId, void_only: bool) {
        if self.pointer_sum(base).is_some() {
            self.pointer_arith(base, void_only, Ctx::of(P_ADD, false));
        } else if self.byte_pointer(base, void_only) {
            // The invariant C's scaling needs: what the text declares here points to bytes.
            self.s.pointer_sums[0] += 1;
            if !self.declared_byte_pointer(base) {
                self.s.pointer_sums[1] += 1;
            }
            self.natural(base, Ctx::of(P_ADD, false));
        } else {
            self.out.push_str("(void *)");
            if self.repr(base) == Repr::P {
                self.natural(base, Ctx::UNARY);
            } else {
                self.expr(base, Want::Z, Ctx::UNARY);
            }
        }
    }

    /// Whether the pointer `base` is declared, in the text, as a pointer to bytes: a variable
    /// whose printed type is `void *`, `char *` or `uint8_t *`; a frame object declared as an
    /// array of `uint8_t`; a string literal; a global the resolver says is declared as an array
    /// of bytes. Found from the declarations themselves (the type is printed and read back), so
    /// that a disagreement with [`byte_pointer`](Self::byte_pointer) shows.
    fn declared_byte_pointer(&mut self, base: ExprId) -> bool {
        match self.ast.expr(base) {
            Expr::Var(var) => {
                let start = self.out.len();
                let declared = self.ast.vars[var];
                self.var_type_of(&declared);
                let byte = matches!(
                    self.out[start..].trim_end(),
                    "void *" | "char *" | "uint8_t *" | "const char *" | "const void *"
                );
                self.out.truncate(start);
                byte
            }
            Expr::FrameAddr(offset) => {
                self.ast.frame_object(offset).is_some_and(|object| !object.scalar && object.param.is_none())
            }
            Expr::Const(imm) => {
                let names = self.input.names;
                names.string_literal(Va(imm)).is_some() || names.byte_array(Va(imm))
            }
            _ => false,
        }
    }

    /// `addr + extra` (`extra` > 0) as a byte pointer: `p + 232` for `p + 224`, `(void *)v3 + 8`.
    pub(crate) fn pointer_arith_plus(&mut self, addr: ExprId, extra: u64) {
        let ast = self.ast;
        if let Expr::Op { op: Op::Add, args, .. } = ast.expr(addr)
            && let Expr::Const(c) = ast.expr(args[1])
            && self.pointer_sum(addr) == Some((args[0], args[1]))
        {
            self.pointer_base(args[0], false);
            let total = (c as i64).wrapping_add(extra as i64);
            self.out.push_str(if total < 0 { " - " } else { " + " });
            return text::unsigned(self.out, total.unsigned_abs(), false);
        }
        self.pointer_base(addr, false);
        self.out.push_str(" + ");
        text::unsigned(self.out, extra, false);
    }

    /// The address of the frame location at `offset`, as a pointer operand.
    pub(crate) fn frame_pointer(&mut self, offset: i64) {
        self.frame_address(offset, Ctx::UNARY);
    }

    /// A constant that names an address (see [`is_symbol`]): its name.
    pub(crate) fn natural_constant(&mut self, imm: u64) {
        self.symbol(imm);
    }

    /// `var->field` for a field of `bits` bits at `offset` of the structure `var` points to.
    pub(crate) fn field_at_offset(&mut self, var: crate::VarId, offset: u64, bits: u32) -> bool {
        self.field(var, offset, bits, true)
    }

    /// `(void *)p + n` for an [`is_pointer_offset`](Self::is_pointer_offset) expression.
    pub(crate) fn pointer_offset(&mut self, id: ExprId, ctx: Ctx) {
        self.pointer_arith(id, false, ctx);
    }

    /// After a unary `-` written just before `at`: an operand that starts with `-` too must not
    /// make `--`.
    fn separate_minus(&mut self, at: usize) {
        if self.out[at..].starts_with('-') {
            self.out.insert(at, ' ');
        }
    }

    /// A 1-bit expression as a C condition.
    pub(crate) fn condition(&mut self, id: ExprId, ctx: Ctx) {
        self.expr(id, Want::Z, ctx);
    }

    /// An integer literal of up to 128 bits: `u128(hi, lo)` when it needs more than 64.
    fn wide_literal(&mut self, low: u64, high: u64, bits: u32, bitwise: bool) {
        if bits > 64 && high != 0 {
            self.out.push_str("u128(");
            text::hex(self.out, high);
            self.out.push_str(", ");
            text::hex(self.out, low);
            self.out.push(')');
        } else {
            text::unsigned(self.out, low, bitwise);
        }
    }

    /// A constant of at most 64 bits, as a name when the resolver knows the address, else as a
    /// literal in the wanted representation.
    fn constant(&mut self, imm: u64, ty: Ty, want: Want, ctx: Ctx) {
        let bits = ty.bits();
        match want {
            Want::F => self.float_literal(imm, bits),
            // Above 64 bits the immediate is the low limb of a non-negative value.
            Want::S if bits > 64 => {
                text::unsigned(self.out, imm, self.bitwise);
                self.append_const_comment(imm);
            }
            Want::S => {
                let value = sext64(imm, bits);
                let parens = value < 0 && ctx.prec >= P_UNARY;
                self.open(parens);
                text::signed(self.out, value);
                self.close(parens);
                if value >= 0 {
                    self.append_const_comment(value as u64);
                }
            }
            _ => {
                text::unsigned(self.out, imm, self.bitwise);
                self.append_const_comment(imm);
            }
        }
    }

    /// The name of the address `imm` (a constant whose representation is `P`): a string
    /// literal, a function, an import, `&data`, `sub_<hex>` or `&g_<hex>`. Converting it to an
    /// integer is the caller's cast, as for every pointer.
    fn symbol(&mut self, imm: u64) {
        let names = self.input.names;
        let va = Va(imm);
        if let Some(bytes) = names.string_literal(va) {
            return text::c_string(self.out, bytes);
        }
        if let Some(bytes) = names.wide_literal(va) {
            return text::c_wide_string(self.out, bytes);
        }
        if let Some(name) = names.function_name(va).or_else(|| names.import_name(va)) {
            return self.out.push_str(name);
        }
        if let Some(name) = names.data_name(va) {
            self.out.push('&');
            return self.out.push_str(name);
        }
        match names.address_kind(va) {
            AddressKind::Code => self.out.push_str("sub_"),
            // An array's name is its address.
            _ if names.byte_array(va) => self.out.push_str("g_"),
            _ => self.out.push_str("&g_"),
        }
        text::hex_digits(self.out, imm);
    }

    /// The bits and width of the float a constant passed in a vector register holds: a 32- or
    /// 64-bit constant (the low part the callee reads), zero-extended or not; of a whole
    /// register, a `float` when only the low 32 bits can be set (`movss`), else a `double` when
    /// only the low 64 can (`movsd`). Other constants (lanes) stay integers.
    fn float_argument(&self, value: ExprId) -> Option<(u64, u32)> {
        let ast = self.ast;
        let mut value = value;
        if let Expr::Op { op: Op::ZExt, sub, args, .. } = ast.expr(value)
            && sub.lane().is_scalar()
        {
            value = args[0];
        }
        let Expr::Const(imm) = ast.expr(value) else { return None };
        match ast.ty(value).bits() {
            bits @ (32 | 64) => Some((imm, bits)),
            128 if imm >> 32 == 0 && imm != 0 => Some((imm, 32)),
            128 => Some((imm, 64)),
            _ => None,
        }
    }

    /// The float whose bits are `imm`, as a literal when it has an exact short one.
    fn float_literal(&mut self, imm: u64, bits: u32) {
        use core::fmt::Write;
        // Rust's shortest form reads back as the same bits (C rounds a decimal literal
        // correctly); `-0.0` is the negation of `0.0`, which C keeps signed.
        if bits == 32 {
            let value = f32::from_bits(imm as u32);
            if value.is_finite() {
                write!(self.out, "{value:?}f").ok();
                return;
            }
            self.out.push_str("as_f32(");
        } else {
            let value = f64::from_bits(imm);
            if value.is_finite() {
                write!(self.out, "{value:?}").ok();
                return;
            }
            self.out.push_str("as_f64(");
        }
        text::hex(self.out, imm);
        self.out.push(')');
    }

    /// `sext` and `trunc` to a standard width: a cast straight to the wanted signedness.
    fn int_cast(&mut self, op: Op, bits: u32, operand: ExprId, want: Want, ctx: Ctx) {
        if want == Want::F {
            let name = if bits == 32 { "as_f32(" } else { "as_f64(" };
            self.out.push_str(name);
            self.int_cast(op, bits, operand, Want::Z, Ctx::NONE);
            self.out.push(')');
            return;
        }
        // A sign extension is unsigned only when asked to be; a truncation signed only then.
        let signed = if op == Op::SExt { want != Want::Z } else { want == Want::S };
        let parens = ctx.prec > P_UNARY;
        self.open(parens);
        self.out.push('(');
        self.out.push_str(if signed { signed_type(bits) } else { unsigned_type(bits) });
        self.out.push(')');
        let inner = if op == Op::SExt { Want::S } else { Want::Low };
        self.expr(operand, inner, Ctx::UNARY);
        self.close(parens);
    }

    /// The node in its natural representation.
    pub(crate) fn natural(&mut self, id: ExprId, ctx: Ctx) {
        let ast = self.ast;
        let node = ast.exprs[id];
        let bits = node.ty.bits();
        match node.expr {
            Expr::Const(imm) if self.repr(id) == Repr::P => self.symbol(imm),
            Expr::Const(imm) => self.constant(imm, node.ty, Want::Z, ctx),
            Expr::ConstWide(start) => {
                let limbs = ast.wide.get(start as usize..).unwrap_or(&[]);
                let limb = |index: usize| limbs.get(index).copied().unwrap_or(0);
                if bits <= 128 {
                    self.out.push_str("u128(");
                    text::hex(self.out, limb(1));
                    self.out.push_str(", ");
                    text::hex(self.out, limb(0));
                    self.out.push(')');
                } else {
                    // Limbs most significant first, like a number.
                    self.out.push_str(if bits <= 256 { "v256(" } else { "v512(" });
                    let count = if bits <= 256 { 4 } else { 8 };
                    for index in (0..count).rev() {
                        text::hex(self.out, limb(index));
                        if index != 0 {
                            self.out.push_str(", ");
                        }
                    }
                    self.out.push(')');
                }
            }
            Expr::Var(var) => self.var_name(var),
            Expr::Op { op: Op::Add, args, .. }
                if self.repr(id) == Repr::P && field_at(ast, self.input, args).is_some() =>
            {
                let Some((var, offset, bits)) = field_at(ast, self.input, args) else { return };
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push('&');
                self.field(var, offset, bits, true);
                self.close(parens);
            }
            Expr::FrameAddr(offset) => self.frame_address(offset, ctx),
            Expr::Load(addr) if bits == 64 && self.vtable_read(addr, ctx) => {}
            Expr::Load(addr) => self.load(addr, bits, Want::Z, ctx),
            Expr::Undef(site) => {
                // An argument the analysis did not find written.
                if let Some((loc, noarg)) = ast.undefs.get(site as usize).and_then(|undef| undef.unset) {
                    match loc {
                        // A position the callee does not read: no argument is there.
                        _ if noarg => return self.out.push_str("__noarg"),
                        crate::ParamLoc::Reg(_) => return self.out.push_str("__noarg"),
                        crate::ParamLoc::Stack(offset) => {
                            self.out.push_str("__unset(");
                            self.out.push_str(if offset < 0 { "stack_m" } else { "stack_" });
                            text::hex_digits(self.out, offset.unsigned_abs());
                        }
                    }
                    return self.out.push(')');
                }
                if let Some(undef) =
                    ast.undefs.get(site as usize).filter(|u| u.reason == UndefReason::Clobber)
                {
                    // Whatever a call or unknown effect left in the register.
                    self.out.push_str("__clobbered_");
                    self.out.push_str(self.input.func.isa().reg_name(undef.reg));
                    return;
                }
                self.out.push_str("__undef");
                text::dec(self.out, u64::from(container(bits)));
                self.out.push_str("()");
            }
            Expr::Intrinsic { id: intrinsic, args } => {
                let name =
                    self.input.func.isa().intrinsics.get(intrinsic as usize).map_or("intrinsic", |d| d.name);
                self.out.push_str(name);
                self.out.push('(');
                for (index, &arg) in ast.expr_list(args).iter().enumerate() {
                    if index != 0 {
                        self.out.push_str(", ");
                    }
                    self.expr(arg, Want::Z, Ctx::NONE);
                }
                self.out.push(')');
            }
            Expr::Call(effect) => self.call(&ast.effects[effect]),
            Expr::Not(inner) => {
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push('!');
                self.condition(inner, Ctx::UNARY);
                self.close(parens);
            }
            Expr::And(a, b) | Expr::Or(a, b) => {
                let (prec, symbol, chain) = match node.expr {
                    Expr::And(..) => (P_LAND, " && ", Op::And),
                    _ => (P_LOR, " || ", Op::Or),
                };
                let parens = needs_parens(ctx, prec, chain);
                self.open(parens);
                self.condition(a, Ctx { prec, right: false, chain });
                self.out.push_str(symbol);
                self.condition(b, Ctx { prec, right: true, chain });
                self.close(parens);
            }
            Expr::Seq { assigns, value } => {
                self.out.push('(');
                for &(var, assigned) in ast.seq(assigns) {
                    self.var_name(var);
                    self.out.push_str(" = ");
                    let want = self.assign_want(var);
                    self.expr(assigned, want, Ctx::of(P_COND, false));
                    self.out.push_str(", ");
                }
                self.expr(value, Want::Z, Ctx::of(P_COND, false));
                self.out.push(')');
            }
            Expr::Op { op, sub, aux, args } => {
                if !sub.lane().is_scalar() || op == Op::Shuffle {
                    self.lane_op(id);
                } else if bits > 128 || args.iter().take(op_arity(op)).any(|&arg| ast.ty(arg).bits() > 128) {
                    self.wide_op(id);
                } else {
                    self.scalar_op(id, op, sub.kind(), aux, args, ctx);
                }
            }
        }
    }

    /// The representation the two operands of a wrapping operator are printed in, given the
    /// natural representation of the result.
    fn arith_want(&self, id: ExprId, bits: u32) -> Want {
        if bits < 32 || !is_standard(bits) {
            Want::Low
        } else if self.repr(id) == Repr::S {
            Want::S
        } else {
            Want::Z
        }
    }

    /// Prints a literal operand that has to carry the C type of the operation (the left side of
    /// a shift, an operand of a unary operator, both operands of a binary one).
    fn typed(&mut self, id: ExprId, want: Want, ctx: Ctx) {
        let bits = self.ast.ty(id).bits();
        if self.repr(id) != Repr::Lit || bits < 32 {
            return self.expr(id, want, ctx);
        }
        let parens = ctx.prec > P_UNARY;
        self.open(parens);
        self.out.push('(');
        self.out.push_str(if want == Want::S { signed_type(bits) } else { unsigned_type(bits) });
        self.out.push(')');
        self.expr(id, want, Ctx::UNARY);
        self.close(parens);
    }

    #[allow(clippy::too_many_arguments)]
    fn binary(&mut self, symbol: &str, prec: u8, chain: Op, a: ExprId, b: ExprId, want: Want, ctx: Ctx) {
        let parens = needs_parens(ctx, prec, chain);
        self.open(parens);
        // Masks read best in hexadecimal.
        let bitwise = matches!(prec, P_BAND | P_BOR | P_BXOR);
        self.bitwise = bitwise && self.repr(a) == Repr::Lit;
        let compare = matches!(prec, P_EQ | P_REL);
        let left = self.converted_operand(a, b, want, compare);
        let right = if left.is_none() { self.converted_operand(b, a, want, compare) } else { None };
        if let Some((inner, inner_want)) = left {
            self.expr(inner, inner_want, Ctx { prec, right: false, chain });
        } else if self.repr(a) == Repr::Lit && self.repr(b) == Repr::Lit {
            self.typed(a, want, Ctx { prec, right: false, chain });
        } else {
            self.expr(a, want, Ctx { prec, right: false, chain });
        }
        self.out.push_str(symbol);
        self.bitwise = bitwise && self.repr(b) == Repr::Lit;
        match right {
            Some((inner, inner_want)) => self.expr(inner, inner_want, Ctx { prec, right: true, chain }),
            None => self.expr(b, want, Ctx { prec, right: true, chain }),
        }
        self.bitwise = false;
        self.close(parens);
    }

    /// The operand to print instead of `x`, an operand of a binary operator of 32 or 64 bits
    /// printed as `want` (exact unsigned or signed) next to `other`, when `x` is an extension C's
    /// usual arithmetic conversions make: the other operand is no literal, so it prints with
    /// the operator's own type (`want` at the full width: `uint32_t`, `int64_t`, ...), and C
    /// converts the narrower operand to that type by its value, which is the zero extension of
    /// an exact unsigned operand and the sign extension of an exact signed one. The operator's
    /// type stays the other operand's, which is `want`. A comparison (`compare`) has no type of
    /// its own: next to a literal too, both sides convert by their values, which are the
    /// extended operand's and the literal's (printed in the comparison's signedness), when the
    /// extension's value as a number is the operand's (a zero extension, or a sign extension in
    /// a signed comparison).
    fn converted_operand(
        &self,
        x: ExprId,
        other: ExprId,
        want: Want,
        compare: bool,
    ) -> Option<(ExprId, Want)> {
        let ast = self.ast;
        let bits = ast.ty(x).bits();
        let other_ok = match self.repr(other) {
            Repr::F => false,
            Repr::Lit => compare,
            _ => true,
        };
        if !matches!(want, Want::Z | Want::S)
            || !matches!(bits, 32 | 64)
            || ast.ty(other).bits() != bits
            || !other_ok
        {
            return None;
        }
        // A signed operand next to an unsigned one of the same width: C converts it to the
        // unsigned type, modulo, which is the value's bits.
        // Not in a comparison, where gcc's `-Wsign-compare` would object to the mix.
        let signed = !compare
            && want == Want::Z
            && self.repr(x) == Repr::S
            && matches!(self.repr(other), Repr::Z | Repr::P);
        let Expr::Op { op: op @ (Op::ZExt | Op::SExt), sub, args, .. } = ast.expr(x) else {
            return signed.then_some((x, Want::S));
        };
        if !sub.lane().is_scalar() || matches!(self.repr(args[0]), Repr::F | Repr::P) {
            return signed.then_some((x, Want::S));
        }
        // Next to a literal nothing converts the narrower operand to the comparison's type: its
        // value must be the extension's as a number, so a sign extension only in a signed
        // comparison; and a zero extension in a signed comparison only from below 32 bits (a
        // `uint32_t` beside a negative `int` literal would turn the literal unsigned).
        let from = ast.ty(args[0]).bits();
        if self.repr(other) == Repr::Lit
            && ((op == Op::SExt && want != Want::S) || (op == Op::ZExt && want == Want::S && from >= 32))
        {
            return None;
        }
        // In a comparison the two sides keep one signedness (gcc's `-Wsign-compare` objects to
        // a signed narrower operand beside an unsigned one, though C converts it modulo): a
        // sign extension in a signed comparison, a zero extension in an unsigned one or, from
        // below 32 bits (promoted to `int`), in a signed one.
        if compare
            && ((op == Op::SExt && want != Want::S) || (op == Op::ZExt && want == Want::S && from >= 32))
        {
            return None;
        }
        Some((args[0], if op == Op::ZExt { Want::Z } else { Want::S }))
    }

    /// A helper call `name<bits>(args)`; the operands are exact and unsigned.
    fn helper(&mut self, name: &str, bits: u32, args: &[ExprId]) {
        self.out.push_str(name);
        let standard = is_standard(bits);
        if standard {
            text::dec(self.out, u64::from(bits));
        } else {
            self.out.push_str("_w");
        }
        self.out.push('(');
        for (index, &arg) in args.iter().enumerate() {
            if index != 0 {
                self.out.push_str(", ");
            }
            self.expr(arg, Want::Z, Ctx::NONE);
        }
        if !standard {
            self.out.push_str(", ");
            text::dec(self.out, u64::from(bits));
        }
        self.out.push(')');
    }

    fn scalar_op(&mut self, id: ExprId, op: Op, kind: u8, aux: u32, args: [ExprId; 3], ctx: Ctx) {
        let ast = self.ast;
        let bits = ast.ty(id).bits();
        let [a, b, c] = args;
        let operand_bits = if a.is_some() { ast.ty(a).bits() } else { bits };
        match op {
            Op::Add | Op::Sub => {
                let want = self.arith_want(id, bits);
                // `x + 0xfff..f8` is `x - 8`.
                let mut symbol = if op == Op::Add { " + " } else { " - " };
                if let Expr::Const(imm) = ast.expr(b) {
                    let value = sext64(imm, bits);
                    // Above 64 bits an immediate is never negative.
                    if (-0x10000..0).contains(&value) && (8..=64).contains(&bits) && self.repr(a) != Repr::Lit
                    {
                        symbol = if op == Op::Add { " - " } else { " + " };
                        let parens = needs_parens(ctx, P_ADD, Op::Nop);
                        self.open(parens);
                        self.expr(a, want, Ctx::of(P_ADD, false));
                        self.out.push_str(symbol);
                        text::unsigned(self.out, value.unsigned_abs(), false);
                        self.close(parens);
                        return;
                    }
                }
                let chain = if op == Op::Add { Op::Add } else { Op::Nop };
                self.binary(symbol, P_ADD, chain, a, b, want, ctx);
            }
            Op::Mul => {
                let want = self.arith_want(id, bits);
                self.binary(" * ", P_MUL, Op::Mul, a, b, want, ctx);
            }
            Op::And | Op::Or | Op::Xor => {
                let (symbol, prec) = match op {
                    Op::And => (" & ", P_BAND),
                    Op::Or => (" | ", P_BOR),
                    _ => (" ^ ", P_BXOR),
                };
                let want = if bits == 1 { Want::Z } else { self.arith_want(id, bits) };
                self.binary(symbol, prec, op, a, b, want, ctx);
            }
            Op::Shl | Op::LShr | Op::AShr => {
                if !count_in_range(ast, b, bits) {
                    let name = match op {
                        Op::Shl => "shl",
                        Op::LShr => "lshr",
                        _ => "ashr",
                    };
                    return self.helper(name, bits, &[a, b]);
                }
                let want = match op {
                    Op::Shl => self.arith_want(id, bits),
                    Op::LShr => Want::Z,
                    _ => Want::S,
                };
                let parens = needs_parens(ctx, P_SHIFT, Op::Nop);
                self.open(parens);
                self.typed(a, want, Ctx::of(P_SHIFT, false));
                self.out.push_str(if op == Op::Shl { " << " } else { " >> " });
                self.expr(b, Want::Z, Ctx::of(P_SHIFT, true));
                self.close(parens);
            }
            Op::UDiv | Op::URem | Op::SDiv | Op::SRem => {
                let want = if matches!(op, Op::UDiv | Op::URem) { Want::Z } else { Want::S };
                let symbol = if matches!(op, Op::UDiv | Op::SDiv) { " / " } else { " % " };
                self.binary(symbol, P_MUL, Op::Nop, a, b, want, ctx);
            }
            Op::Not if bits == 1 => {
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push('!');
                self.condition(a, Ctx::UNARY);
                self.close(parens);
            }
            Op::Not | Op::Neg => {
                let want = self.arith_want(id, bits);
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push(if op == Op::Not { '~' } else { '-' });
                let at = self.out.len();
                self.typed(a, want, Ctx::UNARY);
                self.separate_minus(at);
                self.close(parens);
            }
            Op::ICmp => self.icmp(IntCC::from_raw(kind).unwrap_or(IntCC::Eq), a, b, ctx),
            Op::ZExt => {
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push('(');
                self.out.push_str(unsigned_type(bits));
                self.out.push(')');
                self.expr(a, Want::Z, Ctx::UNARY);
                self.close(parens);
            }
            // To a width without a C type: cast to the container (`D`: the caller masks).
            Op::SExt => {
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push('(');
                self.out.push_str(unsigned_type(bits));
                self.out.push(')');
                self.expr(a, Want::S, Ctx::UNARY);
                self.close(parens);
            }
            Op::Trunc => {
                // Not a standard width: mask in the container.
                let parens = needs_parens(ctx, P_BAND, Op::Nop);
                self.open(parens);
                self.expr(a, Want::Z, Ctx::of(P_BAND, false));
                self.out.push_str(" & ");
                self.wide_literal(
                    mask(bits.min(64)),
                    if bits > 64 { mask(bits - 64) } else { 0 },
                    bits,
                    true,
                );
                self.close(parens);
            }
            Op::Extract => {
                if aux == 0 && is_standard(bits) {
                    return self.int_cast(Op::Trunc, bits, a, Want::Z, ctx);
                }
                if is_standard(bits) {
                    let parens = ctx.prec > P_UNARY;
                    self.open(parens);
                    self.out.push('(');
                    self.out.push_str(unsigned_type(bits));
                    self.out.push_str(")(");
                    self.typed(a, Want::Z, Ctx::of(P_SHIFT, false));
                    self.out.push_str(" >> ");
                    text::dec(self.out, u64::from(aux));
                    self.out.push(')');
                    self.close(parens);
                } else {
                    let parens = needs_parens(ctx, P_BAND, Op::Nop);
                    self.open(parens);
                    if aux == 0 {
                        self.expr(a, Want::Z, Ctx::of(P_BAND, false));
                    } else {
                        self.out.push('(');
                        self.typed(a, Want::Z, Ctx::of(P_SHIFT, false));
                        self.out.push_str(" >> ");
                        text::dec(self.out, u64::from(aux));
                        self.out.push(')');
                    }
                    self.out.push_str(" & ");
                    self.wide_literal(
                        mask(bits.min(64)),
                        if bits > 64 { mask(bits - 64) } else { 0 },
                        bits,
                        true,
                    );
                    self.close(parens);
                }
            }
            Op::Insert if bits <= 64 => {
                let part_bits = ast.ty(b).bits();
                let cleared = !(mask(part_bits).checked_shl(aux).unwrap_or(0)) & mask(bits);
                let parens = needs_parens(ctx, P_BOR, Op::Nop);
                self.open(parens);
                self.out.push('(');
                self.typed(a, Want::Z, Ctx::of(P_BAND, false));
                self.out.push_str(" & ");
                text::hex(self.out, cleared);
                self.out.push_str(") | ");
                if aux == 0 {
                    self.expr(b, Want::Z, Ctx::of(P_BOR, true));
                } else {
                    self.out.push_str("((");
                    self.out.push_str(unsigned_type(bits));
                    self.out.push(')');
                    self.expr(b, Want::Z, Ctx::UNARY);
                    self.out.push_str(" << ");
                    text::dec(self.out, u64::from(aux));
                    self.out.push(')');
                }
                self.close(parens);
            }
            Op::Insert => {
                self.out.push_str("insert128(");
                self.expr(a, Want::Z, Ctx::NONE);
                self.out.push_str(", ");
                self.expr(b, Want::Z, Ctx::NONE);
                self.out.push_str(", ");
                text::dec(self.out, u64::from(aux));
                self.out.push_str(", ");
                text::dec(self.out, u64::from(ast.ty(b).bits()));
                self.out.push(')');
            }
            Op::Concat => {
                let low_bits = ast.ty(b).bits();
                let parens = needs_parens(ctx, P_BOR, Op::Nop);
                self.open(parens);
                self.out.push_str("((");
                self.out.push_str(unsigned_type(bits));
                self.out.push(')');
                self.expr(a, Want::Z, Ctx::UNARY);
                self.out.push_str(" << ");
                text::dec(self.out, u64::from(low_bits));
                self.out.push_str(") | ");
                self.expr(b, Want::Z, Ctx::of(P_BOR, true));
                self.close(parens);
            }
            Op::Select => {
                let want = match self.repr(id) {
                    Repr::F => Want::F,
                    Repr::S => Want::S,
                    _ => Want::Z,
                };
                let parens = ctx.prec >= P_COND;
                self.open(parens);
                self.condition(a, Ctx::of(P_LOR, false));
                self.out.push_str(" ? ");
                if self.repr(b) == Repr::Lit && self.repr(c) == Repr::Lit {
                    self.typed(b, want, Ctx::of(P_LOR, false));
                } else {
                    self.expr(b, want, Ctx::of(P_LOR, false));
                }
                self.out.push_str(" : ");
                self.expr(c, want, Ctx::of(P_LOR, true));
                self.close(parens);
            }
            Op::Rol | Op::Ror => self.helper(op.name(), bits, &[a, b]),
            Op::MulHiU => self.helper("mulhi_u", bits, &[a, b]),
            Op::MulHiS => self.helper("mulhi_s", bits, &[a, b]),
            Op::UMin | Op::UMax | Op::SMin | Op::SMax => self.helper(op.name(), bits, &[a, b]),
            Op::AddSatU => self.helper("addsat_u", bits, &[a, b]),
            Op::AddSatS => self.helper("addsat_s", bits, &[a, b]),
            Op::SubSatU => self.helper("subsat_u", bits, &[a, b]),
            Op::SubSatS => self.helper("subsat_s", bits, &[a, b]),
            Op::Clz | Op::Ctz | Op::Popcnt | Op::Bswap => self.helper(op.name(), bits, &[a]),
            Op::Parity => self.helper("parity", 8, &[a]),
            Op::TruncSatU => self.helper("truncsat_u", bits, &[a]),
            Op::TruncSatS | Op::TruncSatSU => {
                // The operand is read as a signed number.
                self.out.push_str(if op == Op::TruncSatS { "truncsat_s" } else { "truncsat_su" });
                let standard = is_standard(bits);
                if standard {
                    text::dec(self.out, u64::from(bits));
                } else {
                    self.out.push_str("_w");
                }
                self.out.push('(');
                self.expr(a, Want::S, Ctx::NONE);
                if !standard {
                    self.out.push_str(", ");
                    text::dec(self.out, u64::from(bits));
                }
                self.out.push(')');
            }
            Op::AddCarry | Op::AddOverflow | Op::SubBorrow | Op::SubOverflow => {
                let no_carry = matches!(ast.expr(c), Expr::Const(0));
                let name = match (op, no_carry) {
                    (Op::AddCarry, true) => "add_carry_u",
                    (Op::AddCarry, false) => "adc_carry_u",
                    (Op::AddOverflow, true) => "add_overflow_s",
                    (Op::AddOverflow, false) => "adc_overflow_s",
                    (Op::SubBorrow, true) => "sub_borrow_u",
                    (Op::SubBorrow, false) => "sbb_borrow_u",
                    (Op::SubOverflow, true) => "sub_overflow_s",
                    (_, _) => "sbb_overflow_s",
                };
                if no_carry {
                    self.helper(name, operand_bits, &[a, b]);
                } else {
                    self.helper(name, operand_bits, &[a, b, c]);
                }
            }
            _ => self.float_op(id, op, kind, args, ctx),
        }
    }

    fn icmp(&mut self, cc: IntCC, a: ExprId, b: ExprId, ctx: Ctx) {
        let ast = self.ast;
        let bits = ast.ty(a).bits();
        // Tests of a flag against a constant are the flag or its negation.
        if bits == 1
            && matches!(cc, IntCC::Eq | IntCC::Ne)
            && let Expr::Const(bit) = ast.expr(b)
        {
            if (bit == 1) == (cc == IntCC::Eq) {
                return self.condition(a, ctx);
            }
            let parens = ctx.prec > P_UNARY;
            self.open(parens);
            self.out.push('!');
            self.condition(a, Ctx::UNARY);
            return self.close(parens);
        }
        let (symbol, prec) = match cc {
            IntCC::Eq => (" == ", P_EQ),
            IntCC::Ne => (" != ", P_EQ),
            IntCC::Ult | IntCC::Slt => (" < ", P_REL),
            IntCC::Ule | IntCC::Sle => (" <= ", P_REL),
            IntCC::Ugt | IntCC::Sgt => (" > ", P_REL),
            IntCC::Uge | IntCC::Sge => (" >= ", P_REL),
        };
        let both_signed =
            |x: Repr, y: Repr| matches!((x, y), (Repr::S, Repr::S | Repr::Lit) | (Repr::Lit, Repr::S));
        let want = match cc {
            IntCC::Slt | IntCC::Sle | IntCC::Sgt | IntCC::Sge => Want::S,
            IntCC::Eq | IntCC::Ne if both_signed(self.repr(a), self.repr(b)) => Want::S,
            _ => Want::Z,
        };
        // Pointers compare as they are with a null constant.
        if matches!(cc, IntCC::Eq | IntCC::Ne)
            && self.repr(a) == Repr::P
            && matches!(ast.expr(b), Expr::Const(0))
        {
            let parens = needs_parens(ctx, prec, Op::Nop);
            self.open(parens);
            self.natural(a, Ctx::of(prec, false));
            self.out.push_str(symbol);
            self.out.push_str("NULL");
            return self.close(parens);
        }
        // Two pointers compare as pointers: the addresses are the integers. Pointers to different
        // types need a common one.
        if matches!(cc, IntCC::Eq | IntCC::Ne) && self.repr(a) == Repr::P && self.repr(b) == Repr::P {
            let class = |id: ExprId| match ast.expr(id) {
                Expr::Var(var) => match ast.vars[var].class {
                    VarClass::Pointer(pointee) => Some(pointee),
                    _ => None,
                },
                _ => None,
            };
            let same = match (class(a), class(b)) {
                (Some(x), Some(y)) => x == y || x == u32::MAX || y == u32::MAX,
                _ => false,
            };
            let parens = needs_parens(ctx, prec, Op::Nop);
            self.open(parens);
            if !same {
                self.out.push_str("(void *)");
            }
            self.natural(a, Ctx::of(if same { prec } else { P_UNARY }, false));
            self.out.push_str(symbol);
            self.natural(b, Ctx::of(prec, true));
            return self.close(parens);
        }
        // A value of an enum's type and a constant: the constant by name.
        if matches!(cc, IntCC::Eq | IntCC::Ne)
            && let Expr::Const(imm) = ast.expr(b)
            && let Some(en) = self.enum_of(a)
            && let Some(fact) = self.input.facts.enums.get(en as usize)
        {
            let mut name = String::new();
            if fact.spell(imm, &mut name) {
                let parens = needs_parens(ctx, prec, Op::Nop);
                self.open(parens);
                self.expr(a, want, Ctx::of(prec, false));
                self.out.push_str(symbol);
                self.out.push_str(&name);
                return self.close(parens);
            }
        }
        // An unsigned comparison for equality with a small negative number: the number as it is
        // written (C converts it to the unsigned type of 32 or 64 bits the comparison is in).
        if matches!(cc, IntCC::Eq | IntCC::Ne)
            && want == Want::Z
            && matches!(bits, 32 | 64)
            && self.repr(a) == Repr::Z
            && let Expr::Const(imm) = ast.expr(b)
            && (-0x10000..0).contains(&sext64(imm, bits))
        {
            let parens = needs_parens(ctx, prec, Op::Nop);
            self.open(parens);
            self.expr(a, Want::Z, Ctx::of(prec, false));
            self.out.push_str(symbol);
            text::signed(self.out, sext64(imm, bits));
            return self.close(parens);
        }
        self.binary(symbol, prec, Op::Nop, a, b, want, ctx);
    }

    /// The enum (index in `Facts::enums`) whose type `e` has: an input of that type, a field
    /// of that type, through extensions and truncations.
    pub(crate) fn enum_of(&self, mut e: ExprId) -> Option<u32> {
        let ast = self.ast;
        let facts = self.input.facts;
        if facts.enums.is_empty() {
            return None;
        }
        for _ in 0..4 {
            match ast.expr(e) {
                Expr::Op { op: Op::Trunc | Op::ZExt | Op::SExt, args, .. } => e = args[0],
                Expr::Var(var) => {
                    let crate::ast::VarKind::Input(reg) = ast.vars[var].kind else { return None };
                    let at = facts.enum_inputs.binary_search_by_key(&reg, |x| x.0).ok()?;
                    return Some(facts.enum_inputs[at].1);
                }
                Expr::Load(addr) => return self.enum_at(addr, ast.ty(e).bits()),
                _ => return None,
            }
        }
        None
    }

    /// The enum whose type the field of `bits` bits at `addr` has.
    pub(crate) fn enum_at(&self, addr: ExprId, bits: u32) -> Option<u32> {
        let ast = self.ast;
        let (var, offset) = match ast.expr(addr) {
            Expr::Var(var) => (var, 0),
            Expr::Op { op: Op::Add, args, .. } => match (ast.expr(args[0]), ast.expr(args[1])) {
                (Expr::Var(var), Expr::Const(offset)) => (var, offset),
                _ => return None,
            },
            _ => return None,
        };
        let VarClass::Pointer(index) = ast.vars[var].class else { return None };
        self.input
            .facts
            .enum_fields
            .iter()
            .find(|f| f.0 == index && u64::from(f.1) == offset && u32::from(f.2) == bits)
            .map(|f| f.3)
    }

    fn float_op(&mut self, id: ExprId, op: Op, kind: u8, args: [ExprId; 3], ctx: Ctx) {
        let ast = self.ast;
        let bits = ast.ty(id).bits();
        let [a, b, c] = args;
        let source_bits = if a.is_some() { ast.ty(a).bits() } else { bits };
        // Prelude helpers, not `math.h`: the output declares no library function.
        let prefix = if bits == 32 { "f32_" } else { "f64_" };
        let call = |printer: &mut Self, name: &str, tail: &str, operands: &[ExprId]| {
            printer.out.push_str(prefix);
            printer.out.push_str(name);
            printer.out.push_str(tail);
            printer.out.push('(');
            for (index, &operand) in operands.iter().enumerate() {
                if index != 0 {
                    printer.out.push_str(", ");
                }
                printer.expr(operand, Want::F, Ctx::NONE);
            }
            printer.out.push(')');
        };
        match op {
            Op::FAdd | Op::FSub | Op::FMul | Op::FDiv => {
                let (symbol, prec) = match op {
                    Op::FAdd => (" + ", P_ADD),
                    Op::FSub => (" - ", P_ADD),
                    Op::FMul => (" * ", P_MUL),
                    _ => (" / ", P_MUL),
                };
                // Float operations do not associate: no chain.
                self.binary(symbol, prec, Op::Nop, a, b, Want::F, ctx);
            }
            Op::FNeg => {
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push('-');
                let at = self.out.len();
                self.expr(a, Want::F, Ctx::UNARY);
                self.separate_minus(at);
                self.close(parens);
            }
            Op::FAbs => call(self, "abs", "", &[a]),
            Op::FSqrt => call(self, "sqrt", "", &[a]),
            Op::FMulAdd => call(self, "fma", "", &[a, b, c]),
            Op::FRound => {
                let mode = match RoundMode::from_raw(kind).unwrap_or(RoundMode::NearestEven) {
                    RoundMode::NearestEven => "nearest",
                    RoundMode::TowardZero => "trunc",
                    RoundMode::Down => "floor",
                    RoundMode::Up => "ceil",
                    RoundMode::NearestAway => "away",
                };
                call(self, "round_", mode, &[a]);
            }
            Op::FMin | Op::FMax => {
                let kind = match MinMaxKind::from_raw(kind).unwrap_or(MinMaxKind::X86) {
                    MinMaxKind::X86 => "_x86",
                    MinMaxKind::Ieee => "_ieee",
                    MinMaxKind::Num => "_num",
                };
                call(self, if op == Op::FMin { "min" } else { "max" }, kind, &[a, b]);
            }
            Op::FCmp => self.fcmp(FloatCC::from_raw(kind).unwrap_or(FloatCC::Oeq), a, b, ctx),
            Op::FConvert => {
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push('(');
                self.out.push_str(float_type(bits));
                self.out.push(')');
                self.expr(a, Want::F, Ctx::UNARY);
                self.close(parens);
            }
            Op::SIToF | Op::UIToF => {
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push('(');
                self.out.push_str(float_type(bits));
                self.out.push(')');
                self.expr(a, if op == Op::SIToF { Want::S } else { Want::Z }, Ctx::UNARY);
                self.close(parens);
            }
            Op::FToSI | Op::FToUI => {
                let mode = fd_ir::FToIMode::from_raw(kind)
                    .unwrap_or(fd_ir::FToIMode::new(RoundMode::TowardZero, false));
                self.out.push_str(if source_bits == 32 { "f32_to_" } else { "f64_to_" });
                self.out.push(if op == Op::FToSI { 'i' } else { 'u' });
                text::dec(self.out, u64::from(bits));
                self.out.push_str(match mode.round {
                    RoundMode::NearestEven => "_nearest",
                    RoundMode::TowardZero => "_trunc",
                    RoundMode::Down => "_floor",
                    RoundMode::Up => "_ceil",
                    RoundMode::NearestAway => "_away",
                });
                if mode.saturate {
                    self.out.push_str("_sat");
                }
                self.out.push('(');
                self.expr(a, Want::F, Ctx::NONE);
                self.out.push(')');
            }
            // An op the printer has no form for: named after the IR, so that nothing is hidden.
            _ => self.wide_op(id),
        }
    }

    fn fcmp(&mut self, cc: FloatCC, a: ExprId, b: ExprId, ctx: Ctx) {
        // The ordered predicates are C's operators; an unordered one is the negation of the
        // ordered predicate it complements.
        let (symbol, prec) = match cc {
            FloatCC::Oeq => (" == ", P_EQ),
            FloatCC::Une => (" != ", P_EQ),
            FloatCC::Olt => (" < ", P_REL),
            FloatCC::Ole => (" <= ", P_REL),
            FloatCC::Ogt => (" > ", P_REL),
            FloatCC::Oge => (" >= ", P_REL),
            FloatCC::One | FloatCC::Ord | FloatCC::Uno | FloatCC::Ueq => {
                let (negate, name) = match cc {
                    FloatCC::One => (false, "lessgreater("),
                    FloatCC::Ueq => (true, "lessgreater("),
                    FloatCC::Uno => (false, "unordered("),
                    _ => (true, "unordered("),
                };
                let parens = negate && ctx.prec > P_UNARY;
                self.open(parens);
                if negate {
                    self.out.push('!');
                }
                self.out.push_str(if self.ast.ty(a).bits() == 32 { "f32_" } else { "f64_" });
                self.out.push_str(name);
                self.expr(a, Want::F, Ctx::NONE);
                self.out.push_str(", ");
                self.expr(b, Want::F, Ctx::NONE);
                self.out.push(')');
                return self.close(parens);
            }
            FloatCC::Ult | FloatCC::Ule | FloatCC::Ugt | FloatCC::Uge => {
                let parens = ctx.prec > P_UNARY;
                self.open(parens);
                self.out.push_str("!(");
                self.fcmp(cc.inverse(), a, b, Ctx::NONE);
                self.out.push(')');
                return self.close(parens);
            }
        };
        self.binary(symbol, prec, Op::Nop, a, b, Want::F, ctx);
    }

    /// A lane-wise operation or a shuffle: `v_<op><lane bits>x<lanes>(operands)`.
    fn lane_op(&mut self, id: ExprId) {
        let ast = self.ast;
        let node = ast.exprs[id];
        let Expr::Op { op, sub, args, .. } = node.expr else { return };
        let lane = sub.lane().bits().max(1);
        self.out.push_str("v_");
        self.op_name(op, sub.kind());
        // A shift by one count per lane (`VPSLLVD`) differs from a shift of every lane by one
        // count (`PSLLD`).
        if matches!(op, Op::Shl | Op::LShr | Op::AShr | Op::Rol | Op::Ror) && ast.ty(args[1]) == node.ty {
            self.out.push('v');
        }
        if self.out.ends_with(|c: char| c.is_ascii_digit()) {
            self.out.push('_');
        }
        // A conversion names the lane width of its operand too.
        let operand_bits = if args[0].is_some() { ast.ty(args[0]).bits() } else { node.ty.bits() };
        let lanes = node.ty.bits() / lane;
        if operand_bits != node.ty.bits() && op_arity(op) == 1 && lanes != 0 {
            text::dec(self.out, u64::from(operand_bits / lanes));
            self.out.push_str("to");
        }
        text::dec(self.out, u64::from(lane));
        self.out.push('x');
        text::dec(self.out, u64::from(lanes));
        self.out.push('(');
        let count = if op == Op::Shuffle { 2 } else { op_arity(op) };
        for (index, &arg) in args.iter().take(count).enumerate() {
            if index != 0 {
                self.out.push_str(", ");
            }
            self.expr(arg, Want::Z, Ctx::NONE);
        }
        for &entry in ast.shuffle_table(id) {
            self.out.push_str(", ");
            if entry == 0xff {
                self.out.push_str("-1");
            } else {
                text::dec(self.out, u64::from(entry));
            }
        }
        self.out.push(')');
    }

    /// The IR mnemonic of an op with its sub-kind, as part of a helper name.
    fn op_name(&mut self, op: Op, kind: u8) {
        match op {
            Op::ICmp => self.out.push_str(IntCC::from_raw(kind).map_or("icmp", |cc| cc.name())),
            Op::FCmp => {
                self.out.push_str("fcmp_");
                self.out.push_str(FloatCC::from_raw(kind).map_or("oeq", |cc| cc.name()));
            }
            Op::FMin | Op::FMax => {
                self.out.push_str(op.name());
                self.out.push('_');
                self.out.push_str(MinMaxKind::from_raw(kind).map_or("x86", |k| k.name()));
            }
            Op::FRound => {
                self.out.push_str("fround_");
                self.out.push_str(RoundMode::from_raw(kind).map_or("rne", |m| m.name()));
            }
            Op::FToSI | Op::FToUI => {
                self.out.push_str(op.name());
                self.out.push('_');
                let name = fd_ir::FToIMode::from_raw(kind).map_or("rtz", |m| m.name());
                for part in name.split('.') {
                    self.out.push_str(part);
                }
            }
            _ => self.out.push_str(op.name()),
        }
    }

    /// A scalar operation on values wider than 128 bits (or one without a C form):
    /// `<op><result bits>[_<operand bits>](operands[, offset])`.
    fn wide_op(&mut self, id: ExprId) {
        let ast = self.ast;
        let node = ast.exprs[id];
        let Expr::Op { op, sub, aux, args } = node.expr else { return };
        self.op_name(op, sub.kind());
        text::dec(self.out, u64::from(node.ty.bits()));
        let operand_bits = if args[0].is_some() { ast.ty(args[0]).bits() } else { node.ty.bits() };
        if operand_bits != node.ty.bits() {
            self.out.push('_');
            text::dec(self.out, u64::from(operand_bits));
        }
        self.out.push('(');
        for (index, &arg) in args.iter().take(op_arity(op)).enumerate() {
            if index != 0 {
                self.out.push_str(", ");
            }
            self.expr(arg, Want::Z, Ctx::NONE);
        }
        if matches!(op, Op::Extract | Op::Insert) {
            self.out.push_str(", ");
            text::dec(self.out, u64::from(aux));
        }
        self.out.push(')');
    }

    // ---- memory ----

    /// `*(T *)(addr)`, or the name of the frame location or record field at `addr`. `want`
    /// picks the pointee type among unsigned, signed and float.
    pub(crate) fn load(&mut self, addr: ExprId, bits: u32, want: Want, ctx: Ctx) {
        let plain = !matches!(want, Want::F | Want::S);
        if plain && self.place(addr, bits, true) {
            return;
        }
        // No C type has this size: the helper reads exactly `bits / 8` bytes.
        if !matches!(bits, 8 | 16 | 32 | 64 | 128 | 256 | 512) {
            self.out.push_str("load_w(");
            self.expr(addr, Want::Arg, Ctx::NONE);
            self.out.push_str(", ");
            text::dec(self.out, u64::from(bits / 8));
            return self.out.push(')');
        }
        let parens = ctx.prec > P_UNARY;
        self.open(parens);
        self.out.push_str("*(");
        self.out.push_str(memory_type(bits, want));
        self.out.push_str(" *)");
        self.pointer(addr);
        self.close(parens);
    }

    /// Prints the location at `addr` by name when it has one for an access of `bits` bits: a
    /// scalar frame object, or a field of the record a pointer variable points to.
    /// With `emit` unset, only tells whether there is such a name.
    pub(crate) fn place(&mut self, addr: ExprId, bits: u32, emit: bool) -> bool {
        let ast = self.ast;
        match ast.expr(addr) {
            Expr::FrameAddr(offset) => match ast.frame_object(offset) {
                Some(object) if object.scalar && object.offset == offset && object.size * 8 == bits => {
                    let object = *object;
                    if emit {
                        self.frame_name(&object);
                    }
                    true
                }
                _ => false,
            },
            Expr::Var(var) => self.field(var, 0, bits, emit),
            Expr::Op { op: Op::Add, args, .. } => match (ast.expr(args[0]), ast.expr(args[1])) {
                (Expr::Var(var), Expr::Const(offset)) => self.field(var, offset, bits, emit),
                _ => false,
            },
            _ => false,
        }
    }

    /// `var->field` when `var` points to a record with a field of `bits` bits at `offset`.
    /// The float member of the field at `addr` (see [`crate::FieldFact::float`]), as [`place`]
    /// for the integer one.
    pub(crate) fn float_place(&mut self, addr: ExprId, bits: u32, emit: bool) -> bool {
        let ast = self.ast;
        let (var, offset) = match ast.expr(addr) {
            Expr::Var(var) => (var, 0),
            Expr::Op { op: Op::Add, args, .. } => match (ast.expr(args[0]), ast.expr(args[1])) {
                (Expr::Var(var), Expr::Const(offset)) => (var, offset),
                _ => return false,
            },
            _ => return false,
        };
        let VarClass::Pointer(index) = ast.vars[var].class else { return false };
        let Some(record) = self.input.facts.structs.get(index as usize) else { return false };
        let float = record
            .fields
            .iter()
            .any(|f| u64::from(f.offset) == offset && u32::from(f.bits) == bits && f.float);
        if float && emit {
            self.var_name(var);
            let named = record
                .fields
                .iter()
                .find(|f| u64::from(f.offset) == offset && u32::from(f.bits) == bits && f.float)
                .and_then(|f| f.float_name)
                .filter(|name| text::is_member_path(name));
            match named {
                Some(name) => {
                    self.out.push_str("->");
                    self.out.push_str(name);
                }
                None => {
                    self.out.push_str("->f0x");
                    text::hex_digits(self.out, offset);
                    self.out.push_str("_f");
                    text::dec(self.out, u64::from(bits));
                }
            }
        }
        float
    }

    fn field(&mut self, var: crate::VarId, offset: u64, bits: u32, emit: bool) -> bool {
        let VarClass::Pointer(index) = self.ast.vars[var].class else { return false };
        let Some(record) = self.input.facts.structs.get(index as usize) else { return false };
        let found = record.fields.iter().find(|f| u64::from(f.offset) == offset && u32::from(f.bits) == bits);
        let Some(field) = found else { return false };
        if !emit {
            return true;
        }
        self.var_name(var);
        self.out.push_str("->");
        match field.name.filter(|name| text::is_member_path(name)) {
            Some(name) => self.out.push_str(name),
            None => {
                self.out.push_str("f0x");
                text::hex_digits(self.out, offset);
                self.out.push('_');
                text::dec(self.out, u64::from(bits));
            }
        }
        true
    }

    /// An address as the operand of a pointer cast: a pointer as it is, a number in parentheses
    /// unless it is a single token.
    pub(crate) fn pointer(&mut self, addr: ExprId) {
        let node = self.ast.exprs[addr];
        match (node.expr, self.repr(addr)) {
            (_, Repr::P) => self.natural(addr, Ctx::UNARY),
            _ if self.is_pointer_offset(addr) => self.pointer_arith(addr, false, Ctx::UNARY),
            // A signed 64-bit number converts to the same address.
            (_, Repr::S) if node.ty.bits() == u32::from(self.input.func.isa().ptr_bits) => {
                self.natural(addr, Ctx::UNARY)
            }
            // A named address is a pointer already; a number converts.
            (Expr::Const(imm), _) => self.constant(imm, node.ty, Want::Arg, Ctx::UNARY),
            _ => self.expr(addr, Want::Z, Ctx::UNARY),
        }
    }

    /// The address of a frame location: `&local_18`, `local_48` (an array) or `&local_48[4]`.
    fn frame_address(&mut self, offset: i64, ctx: Ctx) {
        let Some(object) = self.ast.frame_object(offset).copied() else {
            // Not reachable: every frame address the text holds has an object.
            self.out.push_str("__frame(");
            text::signed(self.out, offset);
            return self.out.push(')');
        };
        let inner = offset - object.offset;
        if object.scalar && inner != 0 {
            // Inside a stack parameter (the only scalar object accessed in parts): bytes of its
            // variable.
            let parens = ctx.prec > P_ADD;
            self.open(parens);
            self.out.push_str("(uint8_t *)&");
            self.frame_name(&object);
            self.out.push_str(" + ");
            text::dec(self.out, inner as u64);
            self.close(parens);
        } else if object.scalar {
            let parens = ctx.prec > P_UNARY;
            self.open(parens);
            self.out.push('&');
            self.frame_name(&object);
            self.close(parens);
        } else if inner == 0 {
            self.frame_name(&object);
        } else {
            let parens = ctx.prec > P_UNARY;
            self.open(parens);
            self.out.push('&');
            self.frame_name(&object);
            self.out.push('[');
            text::dec(self.out, inner as u64);
            self.out.push(']');
            self.close(parens);
        }
    }

    // ---- calls ----

    /// `name(args)` of a call or tail call, without the assignment of its result.
    pub(crate) fn call(&mut self, effect: &Effect) {
        let resolved = self.callee(effect);
        self.out.push('(');
        self.effect_args(effect, true);
        self.out.push(')');
        if resolved {
            self.out.push_str(" /* virtual call, resolved: the receiver's vtable is stored above */");
        }
        // The argument list is a heuristic of the analysis.
        if effect.likely {
            self.out.push_str(" /* likely */");
        }
    }

    /// Prints the callee; returns whether it is a virtual call printed as its one target.
    fn callee(&mut self, effect: &Effect) -> bool {
        if let Some(vcall) = effect.vcall
            && let Some(resolved) = self.virtual_callee(effect, vcall)
        {
            return resolved;
        }
        self.plain_callee(effect);
        false
    }

    fn plain_callee(&mut self, effect: &Effect) {
        let names = self.input.names;
        if let Some(va) = effect.direct {
            // Through a thunk that only jumps: its target.
            let va = names.forwards_to(va).unwrap_or(va);
            match names.function_name(va).or_else(|| names.import_name(va)) {
                Some(name) => self.out.push_str(name),
                None => {
                    self.out.push_str("sub_");
                    text::hex_digits(self.out, va.0);
                }
            }
            return;
        }
        if let Some(name) = names.import_at(effect.va) {
            return self.out.push_str(name);
        }
        let ast = self.ast;
        match ast.expr(effect.target) {
            Expr::Const(imm) => {
                match names.function_name(Va(imm)).or_else(|| names.import_name(Va(imm))) {
                    Some(name) => self.out.push_str(name),
                    None => {
                        self.out.push_str("sub_");
                        text::hex_digits(self.out, imm);
                    }
                }
                return;
            }
            // A call through an import slot is a call of the import.
            Expr::Load(slot) => {
                if let Expr::Const(imm) = ast.expr(slot)
                    && let Some(name) = names.import_name(Va(imm))
                {
                    return self.out.push_str(name);
                }
            }
            _ => {}
        }
        // A variable of code is called as it is.
        if let Expr::Var(var) = self.ast.expr(effect.target)
            && self.ast.vars[var].class == VarClass::Pointer(crate::ast::CODE)
        {
            return self.var_name(var);
        }
        self.out.push_str("((fn_t)");
        self.pointer(effect.target);
        self.out.push(')');
    }

    /// The shown operands of an effect, then (when `with_outs`) its outputs other than the
    /// primary one as `/*out reg*/ &var`.
    pub(crate) fn effect_args(&mut self, effect: &Effect, with_outs: bool) {
        let ast = self.ast;
        let isa = self.input.func.isa();
        let args = ast.effect_args(effect);
        let mut first = true;
        for &index in ast.effect_shown(effect) {
            let Some(arg) = args.get(index as usize) else { continue };
            let leading = first;
            if !core::mem::take(&mut first) {
                self.out.push_str(", ");
            }
            if !effect.from_fact && arg.reg != NO_REG {
                write_reg_comment(self.out, "", isa.reg_name(arg.reg));
            }
            // A method's object: of its class's type (the cast changes no bits).
            if leading
                && effect.from_fact
                && let Some(name) = effect.this_cast.and_then(|c| self.input.names.class_type(c))
                && text::is_identifier(name)
                && self.ast.ty(arg.value).bits() == 64
            {
                let typed = match ast.expr(arg.value) {
                    Expr::Var(var) => match ast.vars[var].class {
                        VarClass::Pointer(si) => {
                            self.input.facts.structs.get(si as usize).is_some_and(|s| s.name == name)
                        }
                        _ => false,
                    },
                    _ => false,
                };
                if !typed {
                    self.out.push_str("(struct ");
                    self.out.push_str(name);
                    self.out.push_str(" *)");
                    self.expr(arg.value, Want::Arg, Ctx::UNARY);
                    continue;
                }
            }
            // A constant in a vector argument register is a floating-point argument: the
            // literal with its bits.
            if arg.reg != NO_REG
                && self.input.abi.vec_args.contains(&arg.reg)
                && let Some((imm, bits)) = self.float_argument(arg.value)
            {
                self.float_literal(imm, bits);
                continue;
            }
            // A zero extension needs no cast: the operand's exact value is the same (a `double`
            // in the low lane of a vector register is passed as a `double`).
            match ast.expr(arg.value) {
                Expr::Op { op: Op::ZExt, sub, args, .. }
                    if sub.lane().is_scalar() && ast.ty(args[0]).bits() <= 64 =>
                {
                    let float = self.repr(args[0]) == Repr::F && ast.ty(arg.value).bits() == 128;
                    self.expr(args[0], if float { Want::Arg } else { Want::Z }, Ctx::NONE)
                }
                _ if self.is_pointer_offset(arg.value) => self.pointer_offset(arg.value, Ctx::NONE),
                _ => self.expr(arg.value, Want::Arg, Ctx::NONE),
            }
        }
        if !with_outs {
            return;
        }
        for (index, out) in ast.effect_outs(effect).iter().enumerate() {
            if effect.primary == Some(index as u32) || out.var.is_none() {
                continue;
            }
            if !core::mem::take(&mut first) {
                self.out.push_str(", ");
            }
            write_reg_comment(self.out, "out ", isa.reg_name(out.reg));
            self.out.push('&');
            self.var_name(out.var);
        }
    }
}

impl<'a> Printer<'a> {
    // ---- virtual calls (CLASSES.md part 2) ----

    /// The vtable pointer at `addr` (`p` or `p + offset`) of a pointer variable whose class
    /// layout declares one there.
    pub(crate) fn vptr_at(&self, addr: ExprId) -> Option<(crate::VarId, crate::VptrFact<'a>)> {
        let ast = self.ast;
        let (var, offset) = match ast.expr(addr) {
            Expr::Var(var) => (var, 0),
            Expr::Op { op: Op::Add, sub, args, .. } if sub.lane().is_scalar() => {
                match (ast.expr(args[0]), ast.expr(args[1])) {
                    (Expr::Var(var), Expr::Const(offset)) => (var, offset),
                    _ => return None,
                }
            }
            _ => return None,
        };
        let VarClass::Pointer(index) = ast.vars[var].class else { return None };
        let record = self.input.facts.structs.get(index as usize)?;
        let vptr = *record.vptrs.iter().find(|p| u64::from(p.offset) == offset)?;
        Some((var, vptr))
    }

    /// `slot_addr` is `vptr + 8 * k` (or `vptr`) of a vtable pointer loaded from a class layout,
    /// slot `k` of its table: (variable, vtable pointer, k).
    fn class_slot_at(&self, slot_addr: ExprId) -> Option<(crate::VarId, crate::VptrFact<'a>, u32)> {
        let (vptr, byte) = self.slot_parts(slot_addr)?;
        let Expr::Load(addr) = self.ast.expr(vptr) else { return None };
        let (var, fact) = self.vptr_at(addr)?;
        let slot = u32::try_from(byte / 8).ok().filter(|&k| k < fact.slots)?;
        Some((var, fact, slot))
    }

    /// `vptr + byte` (or `vptr`, byte 0) of a 64-bit value, `byte` a multiple of 8.
    fn slot_parts(&self, slot_addr: ExprId) -> Option<(ExprId, u64)> {
        let ast = self.ast;
        let (vptr, byte) = match ast.expr(slot_addr) {
            Expr::Op { op: Op::Add, sub, args, .. } if sub.lane().is_scalar() => match ast.expr(args[1]) {
                Expr::Const(c) => (args[0], c),
                _ => return None,
            },
            _ => (slot_addr, 0),
        };
        (ast.ty(vptr).bits() == 64 && byte % 8 == 0 && byte < 8 << 14).then_some((vptr, byte))
    }

    /// `p->vt->vf35` (`p->B_base.vt->vf35` for a secondary table).
    fn slot_member(&mut self, var: crate::VarId, fact: crate::VptrFact<'a>, slot: u32) {
        let (member, table) = (fact.member, fact.table);
        self.var_name(var);
        self.out.push_str("->");
        self.out.push_str(member);
        self.out.push_str("->");
        match self.input.names.vtable_slot(table, slot).filter(|name| text::is_identifier(name)) {
            Some(name) => self.out.push_str(name),
            None => {
                self.out.push_str("vf");
                text::dec(self.out, u64::from(slot));
            }
        }
    }

    /// A 64-bit load of a class layout's vtable pointer (`(uint64_t)p->vt`) or of a slot of the
    /// table it points to (`(uint64_t)p->vt->vf35`): the same bytes, read through the declared
    /// pointer types.
    fn vtable_read(&mut self, addr: ExprId, ctx: Ctx) -> bool {
        let parens = ctx.prec > P_UNARY;
        if let Some((var, fact, slot)) = self.class_slot_at(addr) {
            self.open(parens);
            self.out.push_str("(uint64_t)");
            self.slot_member(var, fact, slot);
            self.close(parens);
            return true;
        }
        let Some((var, fact)) = self.vptr_at(addr) else { return false };
        let member = fact.member;
        self.open(parens);
        self.out.push_str("(uint64_t)");
        self.var_name(var);
        self.out.push_str("->");
        self.out.push_str(member);
        self.close(parens);
        true
    }

    /// The callee of a virtual call: its one target when resolved (returns `Some(true)`),
    /// `p->vt->vf35` through the receiver's class, else `VCALL(p, 35)` (the vtable pointer
    /// loaded in the call) or `VTCALL(vt, 35)` (a vtable pointer in a variable). `None` when the
    /// target does not have the shape (it prints as any indirect call).
    fn virtual_callee(&mut self, effect: &Effect, vcall: crate::VcallFact) -> Option<bool> {
        let ast = self.ast;
        let names = self.input.names;
        if let Some(va) = vcall.resolved {
            match names.function_name(va) {
                Some(name) => self.out.push_str(name),
                None => {
                    self.out.push_str("sub_");
                    text::hex_digits(self.out, va.0);
                }
            }
            self.s.vcalls[2] += 1;
            return Some(true);
        }
        let Expr::Load(slot_addr) = ast.expr(effect.target) else { return None };
        if ast.ty(effect.target).bits() != 64 {
            return None;
        }
        if let Some((var, fact, slot)) = self.class_slot_at(slot_addr)
            && slot == vcall.slot
        {
            self.slot_member(var, fact, slot);
            self.s.vcalls[0] += 1;
            return Some(false);
        }
        let (vptr, byte) = self.slot_parts(slot_addr)?;
        if byte / 8 != u64::from(vcall.slot) {
            return None;
        }
        match ast.expr(vptr) {
            Expr::Load(object) => {
                self.out.push_str("VCALL(");
                self.expr(object, Want::Arg, Ctx::NONE);
            }
            Expr::Var(var) => {
                // A vtable pointer in a variable: through the receiver's vtable type when known.
                if let Some(table) = vcall.table
                    && let Some(name) = names.vtable_type(table).filter(|n| text::is_identifier(n))
                {
                    self.out.push_str("((struct ");
                    self.out.push_str(name);
                    self.out.push_str(" *)");
                    self.var_name(var);
                    self.out.push_str(")->");
                    match names.vtable_slot(table, vcall.slot).filter(|n| text::is_identifier(n)) {
                        Some(slot) => self.out.push_str(slot),
                        None => {
                            self.out.push_str("vf");
                            text::dec(self.out, u64::from(vcall.slot));
                        }
                    }
                    self.s.vcalls[0] += 1;
                    return Some(false);
                }
                self.out.push_str("VTCALL(");
                self.expr(vptr, Want::Arg, Ctx::NONE);
            }
            _ => return None,
        }
        self.out.push_str(", ");
        text::dec(self.out, u64::from(vcall.slot));
        self.out.push(')');
        self.s.vcalls[1] += 1;
        Some(false)
    }
}

/// Whether a shift count is known to be below `bits`, so that C's operator is defined.
fn count_in_range(ast: &crate::Ast, count: ExprId, bits: u32) -> bool {
    match ast.expr(count) {
        Expr::Const(value) => value < u64::from(bits),
        Expr::Op { op: Op::And, args, .. } => {
            matches!(ast.expr(args[1]), Expr::Const(mask) if mask < u64::from(bits))
                || matches!(ast.expr(args[0]), Expr::Const(mask) if mask < u64::from(bits))
        }
        _ => false,
    }
}

/// The field `args` (of an `add`) is the address of: a pointer variable whose structure has a
/// field at the constant offset (the first one there), as (variable, offset, width).
fn field_at(
    ast: &crate::Ast,
    input: &crate::EmitInput<'_>,
    args: [ExprId; 3],
) -> Option<(crate::VarId, u64, u32)> {
    let (Expr::Var(var), Expr::Const(offset)) = (ast.expr(args[0]), ast.expr(args[1])) else { return None };
    let VarClass::Pointer(index) = ast.vars[var].class else { return None };
    let record = input.facts.structs.get(index as usize)?;
    let field = record.fields.iter().find(|f| u64::from(f.offset) == offset)?;
    Some((var, offset, u32::from(field.bits)))
}

fn get_or(reprs: &[Repr], id: ExprId) -> Repr {
    if id.is_none() { Repr::Z } else { reprs.get(id.index()).copied().unwrap_or(Repr::Z) }
}

/// The natural representation of a scalar operation of at most 128 bits.
fn op_repr(op: Op, bits: u32, a: Repr, b: Repr, c: Repr) -> Repr {
    let narrow = bits < 32 || !is_standard(bits);
    let signed = |x: Repr, y: Repr| matches!((x, y), (Repr::S, Repr::S | Repr::Lit) | (Repr::Lit, Repr::S));
    let clean = |x: Repr| matches!(x, Repr::Z | Repr::Lit);
    match op {
        Op::Add | Op::Sub | Op::Mul => {
            if narrow {
                Repr::D
            } else if signed(a, b) {
                Repr::S
            } else {
                Repr::Z
            }
        }
        Op::Shl | Op::Neg | Op::Not => {
            if bits == 1 && op == Op::Not {
                Repr::Z
            } else if narrow {
                Repr::D
            } else if a == Repr::S {
                Repr::S
            } else {
                Repr::Z
            }
        }
        Op::And | Op::Or | Op::Xor if bits == 1 => Repr::Z,
        // Literal operands of the bitwise operators print unsigned, so only two signed
        // operands give a signed result. Below 32 bits a clean operand keeps `&` clean, and two
        // keep `|` and `^` clean.
        Op::And | Op::Or | Op::Xor => {
            let both_signed = a == Repr::S && b == Repr::S;
            if !narrow {
                if both_signed { Repr::S } else { Repr::Z }
            } else if both_signed {
                Repr::S
            } else if (op == Op::And && (clean(a) || clean(b))) || (clean(a) && clean(b)) {
                Repr::Z
            } else {
                Repr::D
            }
        }
        Op::SDiv | Op::SRem | Op::AShr => Repr::S,
        Op::SExt => {
            if is_standard(bits) {
                Repr::S
            } else {
                Repr::D
            }
        }
        Op::Select => match (b, c) {
            (Repr::F, Repr::F) => Repr::F,
            (x, y) if signed(x, y) => Repr::S,
            _ => Repr::Z,
        },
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
        | Op::UIToF => Repr::F,
        _ => Repr::Z,
    }
}

/// Whether a constant of `bits` bits is an address the resolver names.
pub(crate) fn is_symbol(input: &crate::EmitInput<'_>, imm: u64, bits: u32) -> bool {
    names_address(input.names, input.func, imm, bits)
}

/// [`is_symbol`] from the resolver and the function.
pub(crate) fn names_address(names: &dyn crate::Names, func: &fd_ir::Function, imm: u64, bits: u32) -> bool {
    let va = Va(imm);
    bits == u32::from(func.isa().ptr_bits)
        && imm >= 0x100
        && (names.string_literal(va).is_some()
            || names.wide_literal(va).is_some()
            || names.function_name(va).is_some()
            || names.import_name(va).is_some()
            || names.data_name(va).is_some()
            || names.address_kind(va) != AddressKind::Unknown)
}

/// A call of an import without a fact (see `Printer::untyped_import_call`).
pub(crate) fn untyped_import_call(input: &crate::EmitInput<'_>, effect: &Effect) -> bool {
    untyped_import(input.names, effect)
}

/// [`untyped_import_call`] from the resolver.
pub(crate) fn untyped_import(names: &dyn crate::Names, effect: &Effect) -> bool {
    !effect.from_fact
        && (names.import_at(effect.va).is_some()
            || effect.direct.is_some_and(|va| names.import_name(va).is_some()))
}

/// The pointee type of a memory access of `bits` bits read as `want`: the prelude's types of
/// alignment 1 (`uint32_u`), since machine code may access any address.
fn memory_type(bits: u32, want: Want) -> &'static str {
    match (want, bits) {
        (Want::F, 32) => "float_u",
        (Want::F, 64) => "double_u",
        (Want::S, 8) => "int8_t",
        (Want::S, 16) => "int16_u",
        (Want::S, 32) => "int32_u",
        (Want::S, 64) => "int64_u",
        (_, 8) => "uint8_t",
        (_, 16) => "uint16_u",
        (_, 32) => "uint32_u",
        (_, 64) => "uint64_u",
        (_, 128) => "uint128_u",
        (_, 256) => "v256_t",
        _ => "v512_t",
    }
}
