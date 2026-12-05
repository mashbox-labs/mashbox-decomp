//! What a call site is known to call: the facts the lifter gets through `fd_x86::CallResolver`
//! and the interface stage through `fd_analysis::interface::CalleeFacts`, from one source so that
//! the two agree (INTERFACE.md section 4).
//!
//! - an import (a call through its slot, of its stub or thunk) with a prototype bound by the
//!   import's identity: the ABI locations of its parameters, its result register, `noreturn`;
//! - a few runtime helpers with their own conventions, by import name (an assumption, marked);
//! - a function of the image whose summary is published, called from outside its call-graph
//!   component or tail-called from outside its unit: its summary;
//! - a tail-call target without a summary for the caller (a member of its own tail cycle, a
//!   function whose processing failed, an address that is no function entry): the sound sets
//!   of a fixpoint round or of [`opaque_summary`], lifted with a read list to match;
//! - anything else: nothing (the ABI's defaults).

use fd_analysis::interface::{
    Callee, CalleeFacts, Evidence, Loc, ParamShape, Proto, ProtoParam, Summary, ValueClass, VarRule,
    bottom_summary, opaque_summary,
};
use fd_analysis::types::{CType, Kind, ProtoTypes, Record, RecordField, Records, TypeFacts};
use std::cell::RefCell;

use fd_core::{BlockEnd, FuncGraph, Va};
use fd_discover::{FuncId, Program};
use fd_image::{Arch, Format, Image};
use fd_ir::{AbiDesc, IsaDesc, RegId, RegSet};
use fd_libdata::{ArgRuleKind, Library, Prototype, Scalar, Type, TypeId, TypeTable};
use fd_x86::regs::{R8, R9, R10, R11, RAX, RCX, RDI, RDX, STATUS_FLAG_SET};
use fd_x86::{CallResolver, CallSpec};
use rustc_hash::FxHashMap;

use crate::fixpoint::Assume;
use crate::schedule::Pass;
use crate::session::{call_sets_for, isa_for};
use crate::worker::Callees;

/// One import's call facts.
#[derive(Clone, Copy, Debug)]
struct ImportSpec {
    name: &'static str,
    /// `ImportSpecs::params[params.0 .. params.0 + params.1]`.
    params: (u32, u32),
    /// `ImportSpecs::reads[...]`: the call's read list (without the stack pointer).
    reads: (u32, u32),
    read_set: RegSet,
    writes: RegSet,
    clobbers: RegSet,
    noreturn: bool,
    variadic: bool,
    rule: Option<VarRule>,
    result: Option<(RegId, u16, ValueClass)>,
    /// Proven when bound by identity (a library or symbol version says which library it is);
    /// name evidence otherwise.
    evidence: Evidence,
    /// The lifter uses these sets: an identity-bound prototype, or a runtime helper (an assumption
    /// by name, recorded as such). A name-only prototype serves the presentation only.
    lift: bool,
    /// `ImportSpecs::ctypes[..]`: the C types of the parameters, as the type stage reads them.
    ctypes: (u32, u32),
    ret_ctype: Option<CType>,
    /// Bytes popped by a Win32 `stdcall` callee on return (`0` for cdecl/SysV/Win64/variadic).
    stack_pop: u16,
}

/// The call facts of every import of the image, built once per session.
#[derive(Default)]
pub struct ImportSpecs {
    specs: Vec<Option<ImportSpec>>,
    own: Vec<ImportSpec>,
    /// The functions library recognition named whose prototype `own` holds: (function, index
    /// into `own`), sorted. A call of one gets the prototype's C types, as an import's does.
    recognised: Vec<(FuncId, u32)>,
    /// Functions of the image recognised as runtime helpers, sorted by function.
    helpers: Vec<(FuncId, ImportSpec)>,
    /// Per-function Win32 `ret imm16` stack pop bytes (`func_stack_pops[id.index()]`), populated
    /// once on `Arch::X86` images.
    func_stack_pops: Vec<u16>,
    params: Vec<ProtoParam>,
    reads: Vec<RegId>,
    ctypes: Vec<CType>,
    /// The library records the prototypes' pointers reach, copied (`TYPES.md`).
    records: Records,
}

/// Runtime helpers with their own register conventions, by import name: (name, reads, clobbers
/// besides the status flags, noreturn). Everything else is preserved and nothing is written.
const HELPERS: &[(&str, &[RegId], &[RegId], bool)] = &[
    // Stack probes: the size in `rax`; MSVC's uses `r10` and `r11`, mingw's saves what it uses.
    ("__chkstk", &[RAX], &[R10, R11], false),
    ("___chkstk_ms", &[RAX], &[R10, R11], false),
    ("__chkstk_ms", &[RAX], &[R10, R11], false),
    ("_alloca_probe", &[RAX], &[R10, R11], false),
    ("__alloca_probe", &[RAX], &[R10, R11], false),
    // MSVC's cookie check: the cookie in `rcx`, which it rotates; it fails into a noreturn report.
    ("__security_check_cookie", &[RCX], &[RCX], false),
    ("__stack_chk_fail", &[], &[], true),
    // Linux kernel ftrace/mcount prologue hooks: preserve every argument and return register.
    ("__fentry__", &[], &[], false),
    ("mcount", &[], &[], false),
    ("_mcount", &[], &[], false),
    // Kernel panic / bugcheck helpers.
    ("panic", &[RDI], &[], true),
    ("fortify_panic", &[RDI], &[], true),
    ("__fortify_panic", &[RDI], &[], true),
    ("KeBugCheck", &[RCX], &[], true),
    ("KeBugCheckEx", &[RCX, RDX, R8, R9], &[], true),
];

impl ImportSpecs {
    pub fn build(image: &Image, library: Option<&'static Library>, abi: &AbiDesc) -> ImportSpecs {
        let mut out = ImportSpecs::default();
        let arch = image.arch();
        let (dflt_writes, dflt_clobbers) = call_sets_for(arch, abi);
        for import in image.imports() {
            let name = import.name.strip_prefix("__imp_").unwrap_or(import.name);
            let helper_name =
                if image.format() == Format::MachO { name.strip_prefix('_').unwrap_or(name) } else { name };
            let helper = if arch == Arch::X86_64 {
                HELPERS.iter().find(|h| h.0 == helper_name)
            } else if helper_name == "__stack_chk_fail" {
                HELPERS.iter().find(|h| h.0 == "__stack_chk_fail")
            } else {
                None
            };
            let spec = if let Some(helper) = helper {
                Some(out.helper_spec(helper, arch, abi))
            } else {
                let lib = (!import.library.is_empty()).then_some(import.library);
                let versioned;
                let lookup_name = if import.version.is_empty() {
                    import.name
                } else {
                    versioned = format!("{}@{}", import.name, import.version);
                    versioned.as_str()
                };
                let identity = lib.is_some() || !import.version.is_empty();
                library.and_then(|library| {
                    let proto = library.lookup(lookup_name, lib)?;
                    out.place(library, proto, abi, lib, identity, (dflt_writes, dflt_clobbers))
                })
            };
            out.specs.push(spec);
        }
        out
    }

    /// The call spec of a runtime helper of [`HELPERS`].
    fn helper_spec(
        &mut self,
        helper: &(&'static str, &[RegId], &[RegId], bool),
        arch: Arch,
        abi: &AbiDesc,
    ) -> ImportSpec {
        let &(name, reads, clobbers, noreturn) = helper;
        let start = self.reads.len() as u32;
        self.reads.extend_from_slice(reads);
        // The argument registers it reads are its parameters (the cookie in `rcx`): a call shows
        // the value passed there.
        let params_start = self.params.len() as u32;
        for &reg in reads.iter().filter(|r| abi.int_args.contains(r)) {
            self.params.push(ProtoParam { loc: Loc::Reg(reg), bits: 64, class: ValueClass::Int, name: "" });
        }
        let params = (params_start, self.params.len() as u32 - params_start);
        let flags = match arch {
            Arch::X86 | Arch::X86_64 => STATUS_FLAG_SET,
            Arch::Aarch64 => fd_arm64::regs::STATUS_FLAG_SET,
        };
        let mut clobbers = RegSet::from_regs(clobbers).union(flags);
        if noreturn {
            clobbers = abi.call_clobbers;
        }
        ImportSpec {
            name,
            params,
            reads: (start, reads.len() as u32),
            read_set: RegSet::from_regs(reads),
            writes: RegSet::EMPTY,
            clobbers,
            noreturn,
            variadic: false,
            rule: None,
            result: None,
            // A name (or the code's first instruction) says which helper it is; nothing checks
            // the rest of the code behind it.
            evidence: Evidence::Likely,
            lift: true,
            ctypes: (self.ctypes.len() as u32, 0),
            ret_ctype: None,
            stack_pop: 0,
        }
    }

    /// Scans returning blocks of every discovered `Arch::X86` function for `ret imm16` so
    /// callers of local Win32 `stdcall`/`thiscall`/`fastcall` functions keep an exact stack
    /// pointer across calls and loops.
    pub fn compute_func_stack_pops(&mut self, image: &Image, program: &Program) {
        self.func_stack_pops.clear();
        if image.arch() != Arch::X86 {
            return;
        }
        self.func_stack_pops.resize(program.num_functions(), 0);
        let mut builder = fd_core::FuncGraphBuilder::new();
        let mut graph = FuncGraph::new();
        let mut ins = iced_x86::Instruction::default();
        for f in program.functions() {
            if f.thunk_import().is_some() {
                continue;
            }
            if f.graph(&mut builder, &mut graph).is_err() {
                continue;
            }
            let mut pop: Option<u16> = None;
            let mut consistent = true;
            for block in graph.blocks().iter() {
                if block.end_kind != BlockEnd::Return {
                    continue;
                }
                let len = block.end.0.saturating_sub(block.start.0);
                let fd_image::Bytes::Mapped(bytes) = image.bytes_at(block.start.0, len) else {
                    consistent = false;
                    break;
                };
                // Decode the block to read its final `ret` / `ret imm16` instruction.
                let mut decoder =
                    iced_x86::Decoder::with_ip(32, bytes, block.start.0, iced_x86::DecoderOptions::NONE);
                let mut found = false;
                while decoder.can_decode() {
                    decoder.decode_out(&mut ins);
                    found = true;
                }
                if !found {
                    consistent = false;
                    break;
                }
                let this_pop = match ins.code() {
                    iced_x86::Code::Retnd_imm16 => ins.immediate16(),
                    iced_x86::Code::Retnd => 0,
                    _ => {
                        consistent = false;
                        break;
                    }
                };
                if this_pop > 0 {
                    match pop {
                        None => pop = Some(this_pop),
                        Some(prev) if prev == this_pop => {}
                        Some(_) => {
                            consistent = false;
                            break;
                        }
                    }
                }
            }
            if consistent && let Some(bytes) = pop.filter(|&b| b > 0 && b % 4 == 0) {
                self.func_stack_pops[f.id().index()] = bytes;
            }
        }
    }

    fn func_stack_pop(&self, id: FuncId) -> u16 {
        self.func_stack_pops.get(id.index()).copied().unwrap_or(0)
    }

    /// Functions of the image recognised as runtime helpers without a name: a statically linked
    /// `__security_check_cookie` (`AnalysisFacts`). A call of one gets the helper's effect
    /// instead of the function's summary: when it returns, the check passed, and its passing path
    /// touches nothing but `rcx` and the flags (the failing one ends in `__report_gsfailure`,
    /// whose `TerminateProcess` of the current process the summary cannot know does not return).
    pub fn recognise_helpers(&mut self, program: &Program, cookie_checks: &[Va], abi: &AbiDesc) {
        let Some(helper) = HELPERS.iter().find(|h| h.0 == "__security_check_cookie") else { return };
        for &va in cookie_checks {
            if let Some(id) = program.function_at(va)
                && program.function(id).thunk_import().is_none()
            {
                let spec = self.helper_spec(helper, Arch::X86_64, abi);
                self.helpers.push((id, spec));
            }
        }
        self.helpers.sort_unstable_by_key(|h| h.0);
    }

    fn helper_of(&self, id: FuncId) -> Option<&ImportSpec> {
        let at = self.helpers.binary_search_by_key(&id, |h| h.0).ok()?;
        Some(&self.helpers[at].1)
    }

    /// Places a prototype on the ABI; `None` when a parameter or the result cannot be classified
    /// simply (records by value, `long double`, an unknown type): the call keeps the defaults.
    fn place(
        &mut self,
        library: &'static Library,
        proto: &'static Prototype,
        abi: &AbiDesc,
        dll: Option<&str>,
        identity: bool,
        dflt: (RegSet, RegSet),
    ) -> Option<ImportSpec> {
        if proto.convention != fd_libdata::CallConv::Default {
            return None;
        }
        let types = library.types(proto);
        let params_start = self.params.len();
        let reads_start = self.reads.len();
        let ctypes_start = self.ctypes.len();
        let rollback = |this: &mut ImportSpecs| {
            this.params.truncate(params_start);
            this.reads.truncate(reads_start);
            this.ctypes.truncate(ctypes_start);
        };
        let rab = i64::from(abi.return_address_bytes);
        let stride: i64 = if rab == 4 { 4 } else { 8 };
        let first_stack = rab + i64::from(abi.shadow_space);
        let (mut ints, mut vecs, mut stack_off) = (0usize, 0usize, first_stack);
        for param in library.params(proto) {
            let Some((class, bits)) = classify(types, library, param.ty, abi) else {
                rollback(self);
                return None;
            };
            let reg = if abi.args_share_positions {
                let pos = ints.max(vecs);
                ints = pos + 1;
                vecs = pos + 1;
                if class == ValueClass::Float { abi.vec_args.get(pos) } else { abi.int_args.get(pos) }
            } else if class == ValueClass::Float {
                vecs += 1;
                abi.vec_args.get(vecs - 1)
            } else {
                ints += 1;
                abi.int_args.get(ints - 1)
            };
            let loc = match reg {
                Some(&reg) => {
                    self.reads.push(reg);
                    Loc::Reg(reg)
                }
                None => {
                    let loc = Loc::Stack(stack_off);
                    let raw_bytes = i64::from(bits.div_ceil(8)).max(stride);
                    let aligned = (raw_bytes + stride - 1) / stride * stride;
                    stack_off += aligned;
                    loc
                }
            };
            self.params.push(ProtoParam { loc, bits, class, name: param.name });
            let ctype = self.ctype(library, types, param.ty);
            self.ctypes.push(ctype);
        }
        let stack_pop = if rab == 4 && !proto.variadic && is_win32_stdcall_dll(dll) {
            u16::try_from(stack_off - first_stack).unwrap_or(0)
        } else {
            0
        };
        if proto.variadic {
            // Every further candidate register may carry an argument; System V passes the number
            // of vector registers used in `al`.
            let int_from = ints.min(abi.int_args.len());
            let vec_from = vecs.min(abi.vec_args.len());
            self.reads.extend_from_slice(&abi.int_args[int_from..]);
            self.reads.extend_from_slice(&abi.vec_args[vec_from..]);
            if !abi.args_share_positions {
                self.reads.push(RAX);
            }
        }
        let result = match types.get(proto.ret) {
            Type::Void => None,
            _ => match classify(types, library, proto.ret, abi) {
                Some((ValueClass::Float, bits)) => Some((*abi.vec_results.first()?, bits, ValueClass::Float)),
                Some((class, bits)) => Some((*abi.int_results.first()?, bits, class)),
                None => {
                    rollback(self);
                    return None;
                }
            },
        };
        let rule = proto.arg_rule.map(|rule| match rule.kind {
            ArgRuleKind::PrintfFormat => VarRule::Printf(rule.param),
            ArgRuleKind::ScanfFormat => VarRule::Scanf(rule.param),
            // `O_CREAT | O_TMPFILE` on Linux; `_O_CREAT` for the Windows CRT.
            ArgRuleKind::OpenFlags => VarRule::OpenFlags(
                rule.param,
                if abi.args_share_positions { 0x100 } else { 0x40 | 0x41_0000 },
            ),
        });
        let ret_ctype = result.map(|_| self.ctype(library, types, proto.ret));
        let reads = &self.reads[reads_start..];
        let read_set = RegSet::from_regs(reads);
        let (writes, clobbers) = if identity {
            let writes = result.map_or(RegSet::EMPTY, |(reg, _, _)| RegSet::from_regs(&[reg]));
            (writes, abi.call_clobbers.difference(writes))
        } else {
            dflt
        };
        Some(ImportSpec {
            name: proto.name,
            params: (params_start as u32, (self.params.len() - params_start) as u32),
            reads: (reads_start as u32, (self.reads.len() - reads_start) as u32),
            read_set,
            writes,
            clobbers,
            noreturn: proto.noreturn,
            variadic: proto.variadic,
            rule,
            result,
            evidence: if identity { Evidence::Proven } else { Evidence::Likely },
            lift: identity,
            ctypes: (ctypes_start as u32, (self.ctypes.len() - ctypes_start) as u32),
            ret_ctype,
            stack_pop,
        })
    }

    /// A C type as the type stage reads it: its kind, signedness, and the library record a
    /// pointer reaches (copied into `records` on first use).
    fn ctype(&mut self, library: &'static Library, types: &TypeTable, ty: TypeId) -> CType {
        match types.scalar(ty) {
            Some(Scalar::Int { signed, .. }) => CType { kind: Kind::Int, signed, record: None },
            Some(Scalar::Float { .. }) => CType { kind: Kind::Float, signed: false, record: None },
            Some(Scalar::Pointer) => {
                let to = match types.get(types.strip_typedefs(ty)) {
                    Type::Pointer { to, .. } => Some(to),
                    _ => None,
                };
                let record =
                    to.and_then(|to| library.record_of(types, to)).and_then(|r| self.record(library, r));
                CType { kind: Kind::Ptr, signed: false, record }
            }
            None => CType::default(),
        }
    }

    /// The index of `record` in `records`, copying it there first.
    fn record(&mut self, library: &'static Library, record: &fd_libdata::Record) -> Option<u32> {
        if let Some(i) = self.records.records.iter().position(|r| r.name == record.name) {
            return Some(i as u32);
        }
        let size = record.size?;
        let start = self.records.fields.len() as u32;
        let field_types = library.record_types();
        for field in library.fields(record) {
            let bits = match field_types.scalar(field.ty) {
                Some(Scalar::Int { bits, .. } | Scalar::Float { bits }) => bits as u16,
                Some(Scalar::Pointer) => 64,
                None => 0,
            };
            self.records.fields.push(RecordField { name: field.name, offset: field.offset, bits });
        }
        let len = self.records.fields.len() as u32 - start;
        self.records.records.push(Record { name: record.name, size, fields: (start, len) });
        Some(self.records.records.len() as u32 - 1)
    }

    /// The library records the prototypes use.
    pub(crate) fn records(&self) -> &Records {
        &self.records
    }

    fn proto_types(&self, spec: &ImportSpec) -> ProtoTypes<'_> {
        let (start, len) = (spec.ctypes.0 as usize, spec.ctypes.1 as usize);
        ProtoTypes { params: self.ctypes.get(start..start + len).unwrap_or(&[]), result: spec.ret_ctype }
    }

    /// The C types of the function's own prototype (see [`own_prototypes`](Self::own_prototypes)).
    pub(crate) fn own_types(&self, index: u32) -> Option<ProtoTypes<'_>> {
        self.own.get(index as usize).map(|spec| self.proto_types(spec))
    }

    fn proto(&self, spec: &ImportSpec) -> Proto<'_> {
        let (start, len) = (spec.params.0 as usize, spec.params.1 as usize);
        Proto {
            name: spec.name,
            params: self.params.get(start..start + len).unwrap_or(&[]),
            variadic: spec.variadic,
            rule: spec.rule,
            result: spec.result,
            noreturn: spec.noreturn,
            lifted: spec.lift,
            reads: spec.read_set,
            writes: spec.writes,
            clobbers: spec.clobbers,
        }
    }

    fn reads(&self, spec: &ImportSpec) -> &[RegId] {
        let (start, len) = (spec.reads.0 as usize, spec.reads.1 as usize);
        self.reads.get(start..start + len).unwrap_or(&[])
    }

    fn get(&self, import: u32) -> Option<&ImportSpec> {
        self.specs.get(import as usize)?.as_ref()
    }

    /// The prototypes of the image's own functions whose symbol name a library declares (name
    /// evidence only: statically linked C runtime functions), sorted by function: the function's
    /// own prototype. Those of the functions library recognition names are kept apart
    /// (`recognised`): they never become the function's own prototype, whose parameters would
    /// then be name evidence where its code proves them (a function that only hands its argument
    /// on to a recognised `free` lost that parameter, and its 1,368 calls on GZDoom their
    /// argument); they give their C types to the calls of the function when its code reads
    /// exactly their parameters ([`Self::recognised_agrees`], docs/internals/LIBID.md section 1).
    pub fn own_prototypes(
        &mut self,
        program: &Program,
        image: &Image,
        library: Option<&'static Library>,
        abi: &AbiDesc,
        libsig: Option<&crate::libsig::Recognition>,
    ) -> Vec<(FuncId, u32)> {
        let Some(library) = library else { return Vec::new() };
        let mut out = Vec::new();
        let dflt = call_sets_for(image.arch(), abi);
        let mut exports: Vec<u64> = image.exports().filter_map(|e| e.va).collect();
        exports.sort_unstable();
        for f in program.functions() {
            if f.thunk_import().is_some() {
                continue;
            }
            let proto = match f.name() {
                Some(name) => {
                    let Some(proto) = library.lookup_c_name(name) else { continue };
                    // A file-local symbol is the program's own function whatever its name.
                    let global = exports.binary_search(&f.entry().0).is_ok()
                        || image
                            .symbols_at(f.entry().0)
                            .any(|s| s.name == name && s.binding != fd_image::Binding::Local);
                    if !global {
                        continue;
                    }
                    proto
                }
                None => {
                    let Some(proto) =
                        libsig.and_then(|r| r.name(f.id())).and_then(|n| library.lookup_c_name(n.name))
                    else {
                        continue;
                    };
                    proto
                }
            };
            if let Some(mut spec) = self.place(library, proto, abi, None, false, dflt) {
                if f.name().is_none() {
                    spec.noreturn = false;
                    self.recognised.push((f.id(), self.own.len() as u32));
                } else {
                    out.push((f.id(), self.own.len() as u32));
                }
                self.own.push(spec);
            }
        }
        out
    }

    /// The prototype of a function library recognition names, if `fd-libdata` declares its name.
    pub(crate) fn recognised(&self, id: FuncId) -> Option<Proto<'_>> {
        let at = self.recognised.binary_search_by_key(&id, |r| r.0).ok()?;
        self.own(self.recognised[at].1)
    }

    /// Whether a recognised function's prototype agrees with what its code proves (`summary`):
    /// not variadic (a variadic prototype says nothing of a call's further arguments), no
    /// stack parameter, and its parameter registers are those the code's parameter list has,
    /// possibly with the ones it hands on unread ("at least these"). Only then do its C types
    /// go to the calls.
    pub(crate) fn recognised_agrees(
        &self,
        id: FuncId,
        summary: &Summary,
        isa: &IsaDesc,
        abi: &AbiDesc,
    ) -> Result<(), String> {
        let proto = self.recognised(id).ok_or_else(String::new)?;
        if proto.variadic {
            return Err("variadic".to_string());
        }
        let mut declared = 0u16;
        for p in proto.params {
            match p.loc {
                Loc::Reg(reg) => match ParamShape::slot_of(abi, reg).filter(|&k| k < 16) {
                    Some(k) => declared |= 1 << k,
                    None => return Err("a parameter outside the argument registers".to_string()),
                },
                Loc::Stack(_) => return Err("a stack parameter".to_string()),
            }
        }
        let shape = &summary.params;
        if shape.stack_slots > 0 || shape.variadic {
            return Err("its code takes stack or variadic arguments".to_string());
        }
        let regs = |mask: u16| -> String {
            (0..16)
                .filter(|k| mask & (1 << k) != 0)
                .filter_map(|k| ParamShape::slot_reg(abi, k))
                .map(|r| isa.reg_name(r).to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let missing = shape.present & !declared;
        if missing != 0 {
            return Err(format!(
                "its code reads {} as parameters, which the prototype does not declare",
                regs(missing)
            ));
        }
        let unread = declared & !(shape.present | shape.extra);
        if unread != 0 {
            return Err(format!("the prototype declares {}, which its code does not read", regs(unread)));
        }
        Ok(())
    }

    /// The function's own prototype (see [`own_prototypes`](Self::own_prototypes)).
    pub(crate) fn own(&self, index: u32) -> Option<Proto<'_>> {
        self.own.get(index as usize).map(|spec| self.proto(spec))
    }
}

/// Whether a PE32 import DLL uses the Win32 `__stdcall` convention for its non-variadic exports
/// (all Windows system/Win32 DLLs do; CRT DLLs use `__cdecl`).
fn is_win32_stdcall_dll(dll: Option<&str>) -> bool {
    let Some(dll) = dll else { return false };
    let lower = dll.to_ascii_lowercase();
    let stem = lower.strip_suffix(".dll").unwrap_or(&lower);
    !(stem == "msvcrt"
        || stem == "ucrtbase"
        || stem.starts_with("msvcr")
        || stem.starts_with("msvcp")
        || stem.starts_with("vcruntime")
        || stem.starts_with("api-ms-win-crt-"))
}

/// The register class and width of a C type passed in one register; `None` for what does not
/// fit simply (records and arrays by value, `long double`, anything wider).
fn classify(types: &TypeTable, _library: &Library, ty: TypeId, abi: &AbiDesc) -> Option<(ValueClass, u16)> {
    let is_32 = abi.return_address_bytes == 4;
    if is_32 {
        let mut cur = ty;
        while let Type::Typedef { name, to } = types.get(cur) {
            let s = types.name(name);
            if matches!(
                s,
                "SIZE_T"
                    | "SSIZE_T"
                    | "ULONG_PTR"
                    | "LONG_PTR"
                    | "UINT_PTR"
                    | "INT_PTR"
                    | "DWORD_PTR"
                    | "WPARAM"
                    | "LPARAM"
                    | "LRESULT"
                    | "uintptr_t"
                    | "intptr_t"
                    | "ptrdiff_t"
                    | "size_t"
                    | "ssize_t"
                    | "HANDLE"
                    | "HMODULE"
                    | "HKEY"
                    | "SC_HANDLE"
                    | "HWND"
            ) {
                return Some((ValueClass::Int, 32));
            }
            cur = to;
        }
        if matches!(types.get(cur), Type::Int(fd_libdata::IntKind::SizeT | fd_libdata::IntKind::SSizeT)) {
            return Some((ValueClass::Int, 32));
        }
    }
    match types.scalar(ty)? {
        Scalar::Int { bits, .. } if bits <= 64 => Some((ValueClass::Int, bits as u16)),
        Scalar::Float { bits } if bits == 32 || bits == 64 => Some((ValueClass::Float, bits as u16)),
        Scalar::Pointer => Some((ValueClass::Pointer, if is_32 { 32 } else { 64 })),
        _ => None,
    }
}

/// Per-worker state of the resolver: the read lists of the direct callees of the function being
/// lifted.
#[derive(Default)]
pub(crate) struct ResolverBuffers {
    /// (callee, start and length in `pool`), sorted by callee: the callees whose published
    /// summary the function's calls and tail calls use.
    direct: Vec<(FuncId, u32, u32)>,
    /// Tail-call targets without a summary for this function (INTERFACE.md section 2): (target,
    /// the sound sets the analysis assumes, start and length of the lifter's read list in
    /// `pool`), sorted by target.
    opaque: Vec<(Va, Summary, u32, u32)>,
    pool: Vec<RegId>,
    /// What each (site, target, tail) calls: the lifter and the analysis ask about every site about a
    /// dozen times, and the answer takes two searches of program-wide tables. Valid for
    /// the function `prepare` ran for (its callees' summaries do not change while it is
    /// processed: they are complete, or an assumption fixed for the pass).
    memo: RefCell<FxHashMap<(u64, u64, bool), Memo>>,
}

/// A [`Target`] without its references.
#[derive(Clone, Copy)]
enum Memo {
    Import(u32),
    Helper(FuncId),
    Function(FuncId),
    /// `ResolverBuffers::opaque[.0]`.
    Opaque(u32),
    Unknown,
}

/// The facts of one function's call sites.
pub(crate) struct Resolver<'a> {
    program: &'a Program,
    arch: Arch,
    abi: &'static AbiDesc,
    imports: &'a ImportSpecs,
    callees: Option<Callees<'a>>,
    /// The function's own call-graph component: a call into it keeps the ABI's defaults.
    component: Option<u32>,
    buffers: &'a ResolverBuffers,
}

/// What a site calls, before it is turned into one of the two answers.
enum Target<'a> {
    Import(&'a ImportSpec),
    Function(FuncId, &'a Summary),
    Opaque(&'a Summary, &'a [RegId]),
    Unknown,
}

impl ResolverBuffers {
    /// Prepares the read lists of the direct callees of `graph` (function `id`): the callees
    /// with a published summary, outside its component for a call, outside its unit for a tail
    /// call; and the tail-call targets without one: members of its own tail cycle (the
    /// assumption of the pass), functions whose summary is not known, addresses that are no
    /// function entry ([`opaque_summary`]).
    pub(crate) fn prepare(
        &mut self,
        graph: &FuncGraph,
        id: FuncId,
        program: &Program,
        isa: &IsaDesc,
        abi: &AbiDesc,
        callees: Option<Callees<'_>>,
    ) {
        self.direct.clear();
        self.opaque.clear();
        self.pool.clear();
        self.memo.get_mut().clear();
        let Some(callees) = callees else { return };
        let schedule = callees.schedule;
        let component = schedule.component_of(id);
        let unit = schedule.unit_of(id);
        let opaque = opaque_summary(isa, abi);
        let assume = callees.rounds.map_or(Assume::Opaque, |r| r.assume(schedule, id, callees.pass));
        let published = |g: FuncId| callees.summaries[g.index()].get().filter(|s| s.known);
        let add_direct = |g: FuncId, this: &mut ResolverBuffers| {
            if this.direct.iter().any(|d| d.0 == g) {
                return true;
            }
            let Some(summary) = published(g) else { return false };
            let start = this.pool.len() as u32;
            // The positions of the callee's list it does not read (an unused parameter below a
            // read one) are lifted too: what the caller sets there is shown (INTERFACE.md,
            // "Unread positions"), and nothing sound reads it.
            ordered_reads(abi, summary.reads.union(summary.params.registers(abi)), &mut this.pool);
            this.direct.push((g, start, this.pool.len() as u32 - start));
            true
        };
        let add_opaque = |target: Va, summary: Summary, lift: RegSet, this: &mut ResolverBuffers| {
            if this.opaque.iter().any(|o| o.0 == target) {
                return;
            }
            let start = this.pool.len() as u32;
            ordered_reads(abi, lift, &mut this.pool);
            this.opaque.push((target, summary, start, this.pool.len() as u32 - start));
        };
        for call in graph.all_calls() {
            let Some(target) = call.target else { continue };
            let Some(g) = program.function_at(target) else { continue };
            if schedule.component_of(g) != component && program.function(g).thunk_import().is_none() {
                add_direct(g, self);
            }
        }
        for block in graph.blocks().iter() {
            let target = match block.end_kind {
                BlockEnd::TailCall { target: Some(target) }
                | BlockEnd::CondTailCall { target }
                | BlockEnd::FallOut { target }
                | BlockEnd::CondFallOut { target } => target,
                _ => continue,
            };
            let Some(g) = program.function_at(target) else {
                add_opaque(target, opaque, opaque.reads, self);
                continue;
            };
            if program.function(g).thunk_import().is_some() {
                continue;
            }
            if schedule.unit_of(g) == unit {
                // A member of the function's own tail cycle: the pass's assumption. A round
                // lifts the tail call with every register, so that its IR is the same in every
                // round; the final pass with what the assumption reads.
                let rounds = callees.rounds;
                let assumed = match assume {
                    Assume::Bottom => Some(bottom_summary(program.function(g).is_noreturn())),
                    Assume::Round(parity) => rounds.and_then(|r| r.get(g, parity)).filter(|s| s.known),
                    Assume::Opaque => None,
                };
                let summary = assumed.unwrap_or(opaque);
                let lift = if matches!(callees.pass, Pass::Round(_)) { opaque.reads } else { summary.reads };
                add_opaque(target, summary, lift, self);
            } else if !add_direct(g, self) {
                add_opaque(target, opaque, opaque.reads, self);
            }
        }
        self.direct.sort_unstable_by_key(|d| d.0);
        self.opaque.sort_unstable_by_key(|o| o.0);
    }
}

/// `reads` as a snapshot list: integer argument registers in order, vector argument registers in
/// order, then the rest by increasing id.
fn ordered_reads(abi: &AbiDesc, reads: RegSet, out: &mut Vec<RegId>) {
    let mut rest = reads;
    for &reg in abi.int_args.iter().chain(abi.vec_args) {
        if rest.remove(reg) {
            out.push(reg);
        }
    }
    out.extend(rest.iter());
}

impl<'a> Resolver<'a> {
    pub(crate) fn new(
        program: &'a Program,
        arch: Arch,
        abi: &'static AbiDesc,
        imports: &'a ImportSpecs,
        callees: Option<Callees<'a>>,
        component: Option<u32>,
        buffers: &'a ResolverBuffers,
    ) -> Self {
        Resolver { program, arch, abi, imports, callees, component, buffers }
    }

    fn target(&self, site: Va, target: Option<Va>, tail: bool) -> Target<'a> {
        // `u64::MAX` is no code address: it stands for "no static target".
        let key = (site.0, target.map_or(u64::MAX, |t| t.0), tail);
        let memo = self.buffers.memo.borrow().get(&key).copied();
        let memo = memo.unwrap_or_else(|| {
            let memo = self.classify(site, target, tail);
            self.buffers.memo.borrow_mut().insert(key, memo);
            memo
        });
        match memo {
            Memo::Import(import) => self.imports.get(import).map_or(Target::Unknown, Target::Import),
            Memo::Helper(id) => self.imports.helper_of(id).map_or(Target::Unknown, Target::Import),
            Memo::Function(id) => {
                match self.callees.and_then(|c| match c.overrides.binary_search_by_key(&id, |o| o.0) {
                    Ok(at) => Some(&c.overrides[at].1),
                    Err(_) => c.summaries[id.index()].get(),
                }) {
                    Some(summary) => Target::Function(id, summary),
                    None => Target::Unknown,
                }
            }
            Memo::Opaque(at) => match self.buffers.opaque.get(at as usize) {
                Some((_, summary, start, len)) => {
                    let reads = self.buffers.pool.get(*start as usize..(start + len) as usize).unwrap_or(&[]);
                    Target::Opaque(summary, reads)
                }
                None => Target::Unknown,
            },
            Memo::Unknown => Target::Unknown,
        }
    }

    fn classify(&self, site: Va, target: Option<Va>, tail: bool) -> Memo {
        if let Some(import) = self.program.import_at(site) {
            return Memo::Import(import);
        }
        let Some(target) = target else { return Memo::Unknown };
        let id = self.program.function_at(target);
        if let Some(id) = id {
            if let Some(import) = self.program.function(id).thunk_import() {
                return Memo::Import(import);
            }
            if self.imports.helper_of(id).is_some() {
                return Memo::Helper(id);
            }
        }
        // Only what `prepare` set up for the lifter.
        if self.callees.is_none() {
            return Memo::Unknown;
        }
        if tail && let Ok(at) = self.buffers.opaque.binary_search_by_key(&target, |o| o.0) {
            return Memo::Opaque(at as u32);
        }
        let Some(id) = id else { return Memo::Unknown };
        let in_component = self.callees.is_some_and(|c| c.schedule.component_of(id) == self.component);
        if (tail || !in_component) && self.buffers.direct.binary_search_by_key(&id, |d| d.0).is_ok() {
            return Memo::Function(id);
        }
        Memo::Unknown
    }
}

impl CallResolver for Resolver<'_> {
    fn resolve(&self, site: Va, target: Option<Va>, tail: bool) -> Option<CallSpec<'_>> {
        match self.target(site, target, tail) {
            Target::Import(spec) if spec.lift => Some(CallSpec {
                reads: self.imports.reads(spec),
                writes: spec.writes,
                clobbers: spec.clobbers,
                noreturn: spec.noreturn,
            }),
            Target::Function(id, summary) => {
                let at = self.buffers.direct.binary_search_by_key(&id, |d| d.0).ok()?;
                let (_, start, len) = self.buffers.direct[at];
                let reads = self.buffers.pool.get(start as usize..(start + len) as usize)?;
                Some(CallSpec {
                    reads,
                    writes: summary.writes,
                    clobbers: summary.clobbers,
                    noreturn: summary.noreturn,
                })
            }
            Target::Opaque(summary, reads) => Some(CallSpec {
                reads,
                writes: summary.writes,
                clobbers: summary.clobbers,
                noreturn: summary.noreturn,
            }),
            _ => None,
        }
    }
    fn stack_pop(&self, site: Va, target: Option<Va>) -> u16 {
        if self.arch != Arch::X86 {
            return 0;
        }
        if let Some(import) = self.program.import_at(site) {
            return self.imports.get(import).map_or(0, |s| s.stack_pop);
        }
        let Some(target) = target else { return 0 };
        let Some(id) = self.program.function_at(target) else { return 0 };
        if let Some(import) = self.program.function(id).thunk_import() {
            return self.imports.get(import).map_or(0, |s| s.stack_pop);
        }
        self.imports.func_stack_pop(id)
    }
}

impl fd_arm64::CallResolver for Resolver<'_> {
    fn resolve(&self, site: Va, target: Option<Va>, tail: bool) -> Option<fd_arm64::CallSpec<'_>> {
        let spec = <Self as CallResolver>::resolve(self, site, target, tail)?;
        Some(fd_arm64::CallSpec {
            reads: spec.reads,
            writes: spec.writes,
            clobbers: spec.clobbers,
            noreturn: spec.noreturn,
        })
    }
}

impl TypeFacts for Resolver<'_> {
    fn call_types(&self, site: Va, target: Option<Va>) -> Option<ProtoTypes<'_>> {
        match self.target(site, target, false) {
            Target::Import(spec) => Some(self.imports.proto_types(spec)),
            // A statically linked library function recognised by its code: its prototype's types
            // (likely, as everything the type stage gives), when they agree with its code.
            Target::Function(id, summary) => {
                let at = self.imports.recognised.binary_search_by_key(&id, |r| r.0).ok()?;
                self.imports.recognised_agrees(id, summary, isa_for(self.arch), self.abi).ok()?;
                self.imports.own_types(self.imports.recognised[at].1)
            }
            _ => None,
        }
    }
}

impl CalleeFacts for Resolver<'_> {
    fn callee(&self, site: Va, target: Option<Va>, tail: bool) -> Callee<'_> {
        match self.target(site, target, tail) {
            Target::Import(spec) => {
                let mut proto = self.imports.proto(spec);
                if !spec.lift {
                    // The call was lifted with the defaults.
                    let (writes, clobbers) = call_sets_for(self.arch, self.abi);
                    proto.writes = writes;
                    proto.clobbers = clobbers;
                    proto.reads =
                        RegSet::from_regs(self.abi.int_args).union(RegSet::from_regs(self.abi.vec_args));
                }
                Callee::Proto(proto, spec.evidence)
            }
            Target::Function(_, summary) => Callee::Summary(summary, Evidence::Proven),
            Target::Opaque(summary, _) => Callee::Opaque(summary),
            Target::Unknown => Callee::Unknown,
        }
    }

    fn presented(&self, site: Va, target: Va) -> Option<&Summary> {
        let callees = self.callees.filter(|c| c.presented)?;
        if !matches!(self.target(site, Some(target), false), Target::Unknown)
            || self.program.import_at(site).is_some()
        {
            return None;
        }
        let id = self.program.function_at(target)?;
        let function = self.program.function(id);
        if callees.schedule.component_of(id) != self.component
            || function.thunk_import().is_some()
            || self.imports.helper_of(id).is_some()
        {
            return None;
        }
        match callees.overrides.binary_search_by_key(&id, |o| o.0) {
            Ok(at) => Some(&callees.overrides[at].1),
            Err(_) => callees.summaries[id.index()].get(),
        }
        .filter(|s| s.known)
    }
}
