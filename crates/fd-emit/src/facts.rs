//! What the emitter is told about a function beyond its IR: analysis facts and names.
//!
//! Everything here is optional. With `Facts::default()` and [`NoNames`] the emitter prints the
//! *raw presentation*: registers as inputs, register snapshots at calls and returns, numbers for
//! addresses. `docs/internals/EMIT.md` documents every field.

use fd_core::Va;
use fd_ir::{Inst, RegId};

/// A type the analysis proposes for a value, a parameter or a result. The IR gives the width;
/// a hint whose width disagrees with the value it is attached to is ignored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TypeHint {
    Int {
        bits: u16,
        signed: bool,
    },
    /// An integer of this width whose signedness is not known: declared signed or unsigned by
    /// its uses, as a variable without a fact.
    Bits(u16),
    Bool,
    /// `float` for 32 bits, `double` for 64.
    Float,
    /// A pointer. `pointee` indexes [`Facts::structs`]; `None` is `void *`.
    Ptr {
        pointee: Option<u32>,
    },
}

/// A record layout for `p->field` printing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StructFact<'a> {
    pub name: &'a str,
    /// The full spelling of a pointer to it when it is no structure the text can name with
    /// `struct name *` (`const char *`, `int32_t **`: a project's type, `docs/reference/PROJECT.md`). Such
    /// an entry has no fields; the pointer prints with this type and nothing else changes.
    pub pointer: Option<&'a str>,
    /// Sorted by offset.
    pub fields: &'a [FieldFact<'a>],
    /// The vtable pointers of a C++ class layout (CLASSES.md part 2), by offset.
    pub vptrs: &'a [VptrFact<'a>],
}

/// A vtable pointer of a class layout: at `offset`, the member `member` (`vt`, or
/// `ContentCallback_base.vt` in a secondary base) is declared as a pointer to a structure whose
/// member `k` is slot `k` at byte `8 * k` (`Names::vtable_slot(table, k)` names it). A load of
/// slot `k` through it prints `p->vt->vf35`, a call of it `p->vt->vf35(p, ..)`, a store of the
/// pointer `p->vt = (void *)&vtable_Label;`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VptrFact<'a> {
    pub offset: u32,
    pub member: &'a str,
    /// The vtable type (an id the names resolver understands).
    pub table: u32,
    /// Its number of slots.
    pub slots: u32,
}

/// A call through a vtable slot (CLASSES.md part 2), as the analysis recognised it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VcallFact {
    /// The slot number (the target is `load(load(object + offset) + 8 * slot)`).
    pub slot: u32,
    /// The receiver's dynamic type is proven at the call (its vtable pointer was stored just
    /// before): the one function the slot holds. The call prints as a call of it, marked.
    pub resolved: Option<Va>,
    /// The vtable type of the receiver's class (an id for `Names::vtable_type`), when known:
    /// a vtable pointer held in a variable prints `((struct Derived_vtbl *)v3)->vf2(..)`.
    pub table: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FieldFact<'a> {
    pub offset: u32,
    pub bits: u16,
    /// `None` prints `f0x<offset>_<bits>`. A member path of a project's structure is allowed
    /// (`pos.x`, `items[2].count`): the declaration must have that member at that offset.
    pub name: Option<&'a str>,
    /// The name of the float member (with `float`): `None` prints `f0x<offset>_f<bits>`.
    pub float_name: Option<&'a str>,
    /// The function reads and writes the field (32 or 64 bits, unnamed) as a `float`/`double`:
    /// its declaration has a floating-point member over the same bytes, `f0x<offset>_f<bits>`,
    /// which the text uses where it wants a float.
    pub float: bool,
}

/// Where a parameter arrives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParamLoc {
    /// In a register: the function's `EntryReg` of it.
    Reg(RegId),
    /// On the stack, at this byte offset from the stack pointer at entry.
    Stack(i64),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ParamFact<'a> {
    pub loc: ParamLoc,
    /// The parameter's type. An `Int` narrower than its register (a 32-bit `int` in `rdi`) is
    /// declared with that width when the function reads only those bits of the register;
    /// otherwise the register's width is kept.
    pub ty: Option<TypeHint>,
    /// `None` prints `a<position>`.
    pub name: Option<&'a str>,
    /// The parameter is a heuristic: it prints with a `/* likely */` mark.
    pub likely: bool,
}

/// The function's result: which registers of the `Return` snapshot carry it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ResultFact<'a> {
    /// Empty: the function returns nothing (`void`).
    pub regs: &'a [RegId],
    /// An `Int`/`Bits` narrower than the register (8, 16 or 32 bits), or a `Float` with `bits`
    /// 32 or 64 in a vector register, declares the result with that width: the returns give
    /// the low part of the register, which is all a caller of that type reads.
    pub ty: Option<TypeHint>,
    /// The result's width when it is narrower than its register and `ty` does not say it (a
    /// `float` or `double` in a vector register); 0 otherwise.
    pub bits: u16,
    pub likely: bool,
}

/// The arguments and results of one call.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CallFact<'a> {
    /// The `Call` or `TailCall` instruction.
    pub call: Inst,
    /// The argument values, in order. They may be operands of the snapshot or any other value
    /// that dominates the call (a stack argument).
    pub args: &'a [Inst],
    /// The registers that carry results, the primary one first. A `CallDef` of another register
    /// that is used still prints, as an explicit output.
    pub results: &'a [RegId],
    pub likely: bool,
    /// The callee's parameter list is incomplete ("at least these"): it may read argument
    /// registers the list leaves out, which the text does not print. Not marked in the text;
    /// the likely-facts check treats the list as a decision (`check::check_likely`).
    pub open: bool,
    /// Arguments without a value: a register position the callee does not read (printed
    /// `__noarg`), or a stack argument whose store was not found (`__unset(stack_10)`); each is
    /// inserted into the printed list at its position.
    pub unset: &'a [UnsetArg],
    /// Prepared stack-argument stores whose values `args` passes and that nothing else reads:
    /// the text leaves them out (the argument list says it).
    pub removable_stores: &'a [Inst],
    /// Argument registers of which the callee reads only the low bits: (register, bits), bits
    /// 8, 16 or 32. Such an argument prints as the low part of its value when that is simpler
    /// (`f(1)` for a `mov dl, 1` whose upper bits are what an earlier call left in `rdx`). That
    /// the callee reads no more is the analysis' claim (a sound summary width). Bits 0: a
    /// position of the callee's list it does not read, lifted only for the text (its value, or
    /// `__noarg`, is shown; the likely-facts check counts it as no argument).
    pub narrow: &'a [(RegId, u16)],
    /// The same for registers of which the callee likely reads no more (its presented
    /// parameter's width, or the low part a likely list's call site wrote): printed alike, a
    /// decision the likely-facts check takes back (`is_decision`).
    pub narrow_likely: &'a [(RegId, u16)],
    /// The call is a virtual call: printed through the receiver's class (`p->vt->vf35(..)`),
    /// generically (`VCALL(p, 35)(..)`), or, resolved, as a call of the method.
    pub vcall: Option<VcallFact>,
    /// The callee is a method or structor whose first parameter is a pointer to this class
    /// (`Names::class_type`): a first argument of another type prints with a cast to it
    /// (`Base__Base((struct Base *)v1)`, an upcast at offset 0: the same address).
    pub this_cast: Option<u32>,
}

impl CallFact<'_> {
    /// Whether the call's text holds a likely decision: its list (`likely`, `open`) or a likely
    /// width (`narrow_likely`). The likely-facts checks take these back.
    pub fn is_decision(&self) -> bool {
        self.likely || self.open || !self.narrow_likely.is_empty()
    }
}

/// An argument whose value the analysis did not find.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UnsetArg {
    /// Its position in the printed argument list (counting the `args` before it).
    pub position: u32,
    pub loc: ParamLoc,
    /// A stack position the callee does not read (printed `__noarg`, as every register
    /// position here); otherwise a stack argument prints `__unset(stack_..)`.
    pub noarg: bool,
    /// A stack argument that is the content of a frame slot at the call (entry offset, bytes):
    /// printed as that slot's variable (a local, or the function's own stack parameter) rather
    /// than `__unset(..)`.
    pub slot: Option<(i64, u32)>,
}

/// A type and a name for the variable that holds a value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ValueFact<'a> {
    pub value: Inst,
    pub ty: Option<TypeHint>,
    pub name: Option<&'a str>,
    pub likely: bool,
}

/// Analysis results for one function. All slices may be empty and both options `None`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Facts<'a> {
    /// The parameter list in order. `None`: every register read at entry is an input named after
    /// the register.
    pub params: Option<&'a [ParamFact<'a>]>,
    /// `None`: every `Return` prints the candidate result registers of its snapshot.
    pub result: Option<ResultFact<'a>>,
    /// Sorted by `call`.
    pub calls: &'a [CallFact<'a>],
    /// Sorted by `value`.
    pub values: &'a [ValueFact<'a>],
    pub structs: &'a [StructFact<'a>],
    /// Lines for the header comment: diagnostics, premise notes.
    pub notes: &'a [&'a str],
    /// The function takes further arguments after `params` (`...`).
    pub variadic: bool,
    /// The function's size in bytes, for the header comment.
    pub size: Option<u64>,
    /// Comments to print above the first statement that carries each address, sorted by
    /// address (a project's `line` records). A comment may hold several lines.
    pub comments: &'a [(Va, &'a str)],
    /// Names of frame objects by their offset from the stack pointer at entry, sorted (a
    /// project's names for `local_18`).
    pub frame_names: &'a [(i64, &'a str)],
    /// Enums whose constants print by name where a value has their type (a project's enum).
    pub enums: &'a [EnumFact<'a>],
    /// Inputs (the register at entry) of an enum's type: (register, index in `enums`), sorted.
    pub enum_inputs: &'a [(RegId, u32)],
    /// Fields of an enum's type: (index in `structs`, offset, bits, index in `enums`), sorted.
    pub enum_fields: &'a [(u32, u32, u16, u32)],
    /// Frame ranges (offset from the stack pointer at entry, bytes), sorted, that only the
    /// function's own loads and stores reach (premise P8(b): the slots of saved registers and of
    /// the stack protector). A frame object whose address escapes ends before them.
    pub private_frame: &'a [(i64, u32)],
    /// The entries of `structs` that are C++ classes, sorted.
    pub class_structs: &'a [u32],
    /// The common base of two class entries of `structs`: (a, b, the base's entry) with
    /// `a < b`, sorted. A pair that is not listed, or whose entry is `u32::MAX`, has none.
    pub class_joins: &'a [(u32, u32, u32)],
}

/// An enum: its constants by value. A comparison for equality of a value of its type with a
/// constant, and a switch's case labels on one, print the constant's name (`mode == MODE_RUN`),
/// or for a `flags` enum the names whose values combine into it (`(A | C)`). Only names whose
/// value is in `0..=i32::MAX` are used: in C they are `int` constants, which convert to the
/// compared type with the same value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EnumFact<'a> {
    /// Sorted by value; the first name of a value is used.
    pub values: &'a [(u64, &'a str)],
    pub flags: bool,
}

impl EnumFact<'_> {
    /// The name of `value`, or for a flags enum the names that make it, separated by ` | `.
    pub fn spell(&self, value: u64, out: &mut String) -> bool {
        if value > i32::MAX as u64 {
            return false;
        }
        if let Ok(at) = self.values.binary_search_by_key(&value, |v| v.0) {
            let first = self.values.partition_point(|v| v.0 < self.values[at].0);
            out.push_str(self.values[first].1);
            return true;
        }
        if !self.flags || value == 0 {
            return false;
        }
        // The largest flags first, each once, covering exactly the value.
        let mut rest = value;
        let mut parts: Vec<&str> = Vec::new();
        for &(v, name) in self.values.iter().rev() {
            if v != 0 && v <= i32::MAX as u64 && rest & v == v {
                rest &= !v;
                parts.push(name);
            }
        }
        if rest != 0 || parts.len() < 2 {
            return false;
        }
        parts.reverse();
        out.push('(');
        out.push_str(&parts.join(" | "));
        out.push(')');
        true
    }
}

impl<'a> Facts<'a> {
    /// The structure a variable points to whose values point to `a` and to `b` (CLASSES.md
    /// section 14a, "One variable, several classes"): for two classes their common base, for
    /// a class and anything else none (`u32::MAX`: the variable is a `void *`); two
    /// structures that are no classes keep the first (their names say nothing about what
    /// the objects are).
    pub fn pointee_join(&self, a: u32, b: u32) -> u32 {
        if a == b {
            return a;
        }
        let class = |s: u32| self.class_structs.binary_search(&s).is_ok();
        match (class(a), class(b)) {
            (false, false) => a,
            (true, true) => {
                let key = (a.min(b), a.max(b));
                match self.class_joins.binary_search_by_key(&key, |j| (j.0, j.1)) {
                    Ok(at) => self.class_joins[at].2,
                    Err(_) => u32::MAX,
                }
            }
            _ => u32::MAX,
        }
    }

    pub fn call(&self, call: Inst) -> Option<&CallFact<'a>> {
        let index = self.calls.binary_search_by_key(&call, |fact| fact.call).ok()?;
        self.calls.get(index)
    }

    pub fn value_index(&self, value: Inst) -> Option<u32> {
        self.values.binary_search_by_key(&value, |fact| fact.value).ok().map(|index| index as u32)
    }
}

/// What kind of thing lives at an address that has no name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AddressKind {
    /// Not known to be an address: a constant with this value prints as a number.
    Unknown,
    /// Code: prints `sub_<hex>`.
    Code,
    /// Data: prints `&g_<hex>`.
    Data,
}

/// Resolves addresses to names. Every method has a default, so a resolver implements what it
/// knows. Returned names are printed as they are: they must be C identifiers.
pub trait Names {
    /// The name of the function that starts at `va`.
    fn function_name(&self, _va: Va) -> Option<&str> {
        None
    }

    /// The function that the function at `va` only jumps to (a thunk that is a plain `jmp`): a
    /// call of `va` prints as a call of that function.
    fn forwards_to(&self, _va: Va) -> Option<Va> {
        None
    }

    /// The name of the import whose slot (IAT entry, GOT entry) or stub is at `va`. A call
    /// through the slot prints as a call of the name.
    fn import_name(&self, _va: Va) -> Option<&str> {
        None
    }

    /// The name of the import the call or jump instruction at `site` goes to (a call through an
    /// import slot, a call of an import stub). Asked for calls without a static target.
    fn import_at(&self, _site: Va) -> Option<&str> {
        None
    }

    /// The name of the data object at `va`.
    fn data_name(&self, _va: Va) -> Option<&str> {
        None
    }

    /// The bytes of the string that starts at `va` (without terminator), when the address is
    /// known to hold one. A constant with this value prints as a C string literal.
    fn string_literal(&self, _va: Va) -> Option<&[u8]> {
        None
    }

    /// The UTF-16LE code units (as bytes, without the terminator) of the wide string that starts
    /// at `va`, when the address is known to hold one. A constant with this value prints as a
    /// `u"..."` literal.
    fn wide_literal(&self, _va: Va) -> Option<&[u8]> {
        None
    }

    /// What an unnamed address is.
    fn address_kind(&self, _va: Va) -> AddressKind {
        AddressKind::Unknown
    }

    /// What the constant address `va` is when the code reads or writes memory there (the
    /// constant is then an address by its use, unlike a constant that only might be one). A
    /// resolver answers `Data` for an address in the image's data (`*(double_u *)&g_20a0`); the
    /// default is [`address_kind`](Self::address_kind).
    fn accessed_address(&self, va: Va) -> AddressKind {
        self.address_kind(va)
    }

    /// Whether the unnamed data address `va` (`g_<hex>`) is declared as an array of bytes, so
    /// that its name is the address and arithmetic on it counts bytes: `g_f03a0 + v1` rather
    /// than `(void *)&g_f03a0 + v1`.
    fn byte_array(&self, _va: Va) -> bool {
        false
    }

    /// The mnemonic of the machine instruction at `va`, for the marker of an unknown effect.
    fn mnemonic(&self, _va: Va) -> Option<&str> {
        None
    }

    /// The member name of slot `slot` of the vtable type `table` (see [`VptrFact`]); `None`
    /// prints `vf<slot>`.
    fn vtable_slot(&self, _table: u32, _slot: u32) -> Option<&str> {
        None
    }

    /// The structure tag of the vtable type `table` (`Derived_vtbl`).
    fn vtable_type(&self, _table: u32) -> Option<&str> {
        None
    }

    /// The structure tag of class `class` (see [`CallFact::this_cast`]).
    fn class_type(&self, _class: u32) -> Option<&str> {
        None
    }

    /// Optional inline comment for a non-trivial integer constant (e.g. a register or IOCTL
    /// macro name `"NV_PMC_BOOT_0"` from a project's imported C headers). Printed as
    /// ` /* <comment> */` right after the literal; must not contain `*/`.
    fn constant_comment(&self, _value: u64) -> Option<&str> {
        None
    }
}

/// The resolver that knows nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoNames;

impl Names for NoNames {}
