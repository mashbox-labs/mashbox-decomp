//! A project (`fd-project`, `docs/reference/PROJECT.md`) bound to the session's binary: each record
//! resolved to the function, instruction, global or parameter it names; signatures placed on the
//! ABI's argument locations; the fingerprints of the functions records depend on. What cannot be
//! bound is a located finding (`project check` lists them; the text never applies them).
//!
//! Everything here is presentation: names, types and comments reach the name table, the
//! emitter's facts and the headers, never the IR, a `Summary` or discovery.

use std::collections::BTreeMap;
use std::sync::Arc;

use fd_core::Va;
use fd_discover::{FuncId, Program};
use fd_emit::ParamLoc;
use fd_image::Image;
use fd_ir::{AbiDesc, RegId};
use fd_project::ctype::{EnumId, RecordId, Scalar, Signature, Type, TypeId, TypeStore};
use fd_project::{Level, Problem, Project, Prop, Subject, Typed};

/// One argument location a signature's parameter takes (a structure passed by value in two
/// registers takes two).
#[derive(Clone, Debug)]
pub struct PlacedParam {
    pub loc: ParamLoc,
    /// Its name: the parameter's, `<name>_1` for the second register of a structure.
    pub name: Option<String>,
    pub ty: TypeId,
    /// Index of the parameter in the signature.
    pub index: usize,
    /// The part of a structure passed by value (0 or 1), `None` for a scalar.
    pub part: Option<u8>,
}

/// A `sig` placed on the ABI.
#[derive(Clone, Debug)]
pub struct PlacedSig {
    pub sig: Signature,
    pub params: Vec<PlacedParam>,
    /// The result register and type; `None` for `void`.
    pub result: Option<(RegId, TypeId)>,
    /// The result is a structure returned through a hidden pointer (passed first).
    pub hidden_result: bool,
    /// Parameters the ABI placement could not express (a structure passed in memory larger
    /// than the stack slots described, `long double`): named here, not printed.
    pub unplaced: Vec<String>,
}

/// What the project says about one function.
#[derive(Clone, Debug, Default)]
pub struct UserFunc {
    /// The name as written (`Player::take_damage`).
    pub name: Option<String>,
    pub sig: Option<PlacedSig>,
    pub comment: Option<String>,
    /// `local` parameter records: (1-based position, name, type).
    pub params: Vec<(u32, Option<String>, Option<TypeId>)>,
    /// `local` frame records: (offset from the entry stack pointer, name), sorted.
    pub frames: Vec<(i64, String)>,
    /// `line` records inside the function: (instruction address, comment), sorted.
    pub lines: Vec<(Va, String)>,
}

/// What the project says about one global.
#[derive(Clone, Debug, Default)]
pub struct UserGlobal {
    pub name: Option<String>,
    pub ty: Option<TypeId>,
    pub comment: Option<String>,
}

/// A project bound to a session's binary.
#[derive(Debug)]
pub struct Bound {
    pub project: Arc<Project>,
    /// The binary is not the one the project describes (`--force`): every record is applied by
    /// address, unverified.
    pub unverified: bool,
    /// By function, sorted.
    funcs: Vec<(FuncId, UserFunc)>,
    /// By address, sorted.
    globals: Vec<(u64, UserGlobal)>,
    /// What does not bind, by file and line.
    pub problems: Vec<Problem>,
    /// Records with a structure each `struct` anchor names: (record, anchored somewhere).
    pub record_count: usize,
    /// The tags a `sig` anchors: `Tag::new(entry, slot)` of a parameter in integer argument slot
    /// `slot` (or of the result) whose type is a pointer to a project's structure, sorted.
    pub(crate) sig_tags: Vec<(fd_analysis::types::Tag, RecordId)>,
    /// Globals the project types as a pointer to a structure: (address, structure), sorted.
    pub(crate) global_pointers: Vec<(u64, RecordId)>,
}

/// The project the options name, read and checked against the image: (project, whether it
/// describes another binary). A different binary is an error unless `project_force`.
pub(crate) fn open(
    image: &Image,
    options: &crate::Options,
) -> Result<Option<(Arc<Project>, bool)>, crate::Error> {
    let project = match (&options.project, &options.project_dir) {
        (Some(p), _) => p.clone(),
        (None, Some(dir)) => {
            let abi = abi_of(image);
            Arc::new(Project::load(dir, abi).map_err(|e| crate::Error::Project(e.to_string()))?)
        }
        (None, None) => return Ok(None),
    };
    let data = image.data();
    let same =
        data.len() as u64 == project.meta.size && fd_project::quick_hash(data) == project.meta.quick_hash;
    if !same && !options.project_force {
        return Err(crate::Error::Project(format!(
            "the project in {} describes another binary ({}, {} bytes, SHA-256 {}): this one is {} bytes; pass --force to apply it anyway (by address, unverified), or --no-project",
            project.dir.display(),
            project.meta.binary,
            project.meta.size,
            project.meta.sha256,
            data.len()
        )));
    }
    Ok(Some((project, !same)))
}

/// The C ABI of an image's code.
pub fn abi_of(image: &Image) -> fd_project::ctype::Abi {
    match image.abi() {
        fd_image::Abi::Win64 => fd_project::ctype::Abi::Win64,
        _ => fd_project::ctype::Abi::SysV,
    }
}

fn problem(line: u32, level: Level, code: &'static str, message: String) -> Problem {
    Problem { level, file: fd_project::ANNOTATIONS_FILE, line, column: 0, code, message }
}

impl Bound {
    /// Binds `project` to the program.
    pub fn bind(
        project: Arc<Project>,
        image: &Image,
        program: &Program,
        abi: &AbiDesc,
        unverified: bool,
    ) -> Bound {
        let mut funcs: BTreeMap<FuncId, UserFunc> = BTreeMap::new();
        let mut globals: BTreeMap<u64, UserGlobal> = BTreeMap::new();
        let mut problems = Vec::new();
        let store = &project.types;
        let entries: Vec<u64> = program.functions().map(|f| f.entry().0).collect();
        let function_containing = |va: u64| -> Option<FuncId> {
            program.function_at(Va(va)).or_else(|| {
                // The function whose blocks hold `va`: among the nearest entries below it (a
                // function's parts may lie past other functions: `.cold`).
                let below = entries.partition_point(|&e| e <= va);
                (below.saturating_sub(64)..below)
                    .rev()
                    .map(|i| FuncId::from_u32(i as u32))
                    .find(|&id| program.function(id).block_ranges().any(|(s, e)| s.0 <= va && va < e.0))
            })
        };
        let entry_of = |id: FuncId| program.function(id).entry().0;
        // The function a function-keyed record names, or a finding.
        let resolve = |address: u64, line: u32, problems: &mut Vec<Problem>| -> Option<FuncId> {
            if let Some(id) = program.function_at(Va(address)) {
                return Some(id);
            }
            let hint = match function_containing(address) {
                Some(id) => format!(": it is inside the function at {:#x}", entry_of(id)),
                None => ": no function contains it (`fast-decomp functions BIN` lists them)".to_string(),
            };
            problems.push(problem(
                line,
                Level::Error,
                "not-a-function",
                format!("{address:#x} is not a function's entry{hint}"),
            ));
            None
        };
        for ((subject, prop), a) in &project.state {
            let line = a.line;
            match subject {
                Subject::Func(address) => {
                    let Some(id) = resolve(*address, line, &mut problems) else { continue };
                    if program.function(id).thunk_import().is_some() && *prop == Prop::Name {
                        problems.push(problem(
                            line,
                            Level::Error,
                            "import-thunk",
                            format!("{address:#x} is an import thunk: it is named by its import"),
                        ));
                        continue;
                    }
                    let f = funcs.entry(id).or_default();
                    match prop {
                        Prop::Name => f.name = Some(a.value.clone()),
                        Prop::Comment => f.comment = Some(a.value.clone()),
                        Prop::Sig => {
                            if let Some(Typed::Sig(sig)) = project.typed.get(&(subject.clone(), Prop::Sig)) {
                                let placed = place(store, abi, sig);
                                for p in &placed.unplaced {
                                    problems.push(problem(line, Level::Warning, "sig-unplaced", format!("parameter `{p}` of the signature has no argument location the text can print (a structure passed in memory, a long double): left out")));
                                }
                                f.sig = Some(placed);
                            }
                        }
                        Prop::Type => {}
                    }
                }
                Subject::Line(address) => {
                    let Some(id) = function_containing(*address) else {
                        problems.push(problem(
                            line,
                            Level::Error,
                            "not-code",
                            format!("{address:#x} is in no function"),
                        ));
                        continue;
                    };
                    if !instruction_start(image, program, id, *address) {
                        problems.push(problem(line, Level::Error, "not-an-instruction", format!("{address:#x} is not the start of an instruction of the function at {:#x} (`fast-decomp disasm BIN --address {address:#x}`)", entry_of(id))));
                        continue;
                    }
                    funcs.entry(id).or_default().lines.push((Va(*address), a.value.clone()));
                }
                Subject::Global(address) => {
                    let Some(mapping) = image.mapping_at(*address) else {
                        problems.push(problem(
                            line,
                            Level::Error,
                            "unmapped",
                            format!("{address:#x} is not mapped by the image: no global there"),
                        ));
                        continue;
                    };
                    if mapping.perm.executable() && program.function_at(Va(*address)).is_some() {
                        problems.push(problem(
                            line,
                            Level::Error,
                            "not-data",
                            format!("{address:#x} is a function's entry: use a `func` record"),
                        ));
                        continue;
                    }
                    let g = globals.entry(*address).or_default();
                    match prop {
                        Prop::Name => g.name = Some(a.value.clone()),
                        Prop::Comment => g.comment = Some(a.value.clone()),
                        Prop::Type => {
                            if let Some(Typed::Type(t)) = project.typed.get(&(subject.clone(), Prop::Type)) {
                                g.ty = Some(*t);
                            }
                        }
                        Prop::Sig => {}
                    }
                }
                Subject::Param { func, index } => {
                    let Some(id) = resolve(*func, line, &mut problems) else { continue };
                    let f = funcs.entry(id).or_default();
                    let at = match f.params.iter().position(|p| p.0 == *index) {
                        Some(at) => at,
                        None => {
                            f.params.push((*index, None, None));
                            f.params.len() - 1
                        }
                    };
                    match prop {
                        Prop::Name => f.params[at].1 = Some(a.value.clone()),
                        Prop::Type => {
                            if let Some(Typed::Type(t)) = project.typed.get(&(subject.clone(), Prop::Type)) {
                                f.params[at].2 = Some(*t);
                            }
                        }
                        _ => {}
                    }
                }
                Subject::Frame { func, offset } => {
                    let Some(id) = resolve(*func, line, &mut problems) else { continue };
                    funcs.entry(id).or_default().frames.push((*offset, a.value.clone()));
                }
                Subject::Field { .. } => {}
            }
        }
        // Parameter records and signatures: a signature names its parameters itself.
        for (id, f) in &mut funcs {
            f.params.sort_by_key(|p| p.0);
            f.frames.sort_by_key(|p| p.0);
            f.lines.sort_by_key(|p| p.0);
            if let Some(sig) = &f.sig {
                for (index, _, _) in &f.params {
                    let entry = entry_of(*id);
                    let line = project
                        .get(&Subject::Param { func: entry, index: *index }, Prop::Name)
                        .or_else(|| project.get(&Subject::Param { func: entry, index: *index }, Prop::Type))
                        .map_or(0, |a| a.line);
                    let shadow = if (*index as usize) <= sig.params.len() {
                        format!(
                            "parameter {index} of {entry:#x} is named and typed by the function's `sig`: this record is shadowed"
                        )
                    } else {
                        format!(
                            "the function's `sig` has {} parameters: parameter {index} does not exist",
                            sig.params.len()
                        )
                    };
                    problems.push(problem(line, Level::Warning, "shadowed", shadow));
                }
            }
        }
        // Fingerprints of the records the tool wrote.
        let mut checked: BTreeMap<FuncId, (String, u64)> = BTreeMap::new();
        for ((subject, _), a) in &project.state {
            let Some(fp) = &a.fp else { continue };
            let address = match subject {
                Subject::Line(address) => *address,
                s => match s.function() {
                    Some(f) => f,
                    None => continue,
                },
            };
            let Some(id) = function_containing(address) else { continue };
            let (now, size) = checked.entry(id).or_insert_with(|| fingerprint(image, program, id)).clone();
            if *fp != now || a.size.is_some_and(|s| s != size) {
                problems.push(problem(
                    a.line,
                    Level::Warning,
                    "fingerprint",
                    format!(
                        "the function at {:#x} is not the one the record was written for (fingerprint {now} and {size} bytes now, {fp} and {} bytes then)",
                        entry_of(id),
                        a.size.map_or("?".to_string(), |s| s.to_string())
                    ),
                ));
            }
        }
        problems.sort_by(|a, b| (a.line, &a.message).cmp(&(b.line, &b.message)));
        let mut sig_tags = Vec::new();
        for (id, f) in &funcs {
            let Some(sig) = &f.sig else { continue };
            let entry = Va(entry_of(*id));
            for p in sig.params.iter().filter(|p| p.part.is_none()) {
                let (ParamLoc::Reg(r), Some(record)) = (p.loc, store.pointee_record(p.ty)) else { continue };
                if let Some(slot) = abi.int_args.iter().position(|&a| a == r)
                    && let Some(tag) = fd_analysis::types::Tag::new(entry, slot as u16)
                {
                    sig_tags.push((tag, record));
                }
            }
            if let Some(record) = sig.result.and_then(|(_, ty)| store.pointee_record(ty))
                && let Some(tag) = fd_analysis::types::Tag::new(entry, fd_analysis::types::Tag::RESULT_INDEX)
            {
                sig_tags.push((tag, record));
            }
        }
        sig_tags.sort_unstable();
        sig_tags.dedup_by_key(|e| e.0);
        let mut global_pointers: Vec<(u64, RecordId)> =
            globals.iter().filter_map(|(va, g)| Some((*va, store.pointee_record(g.ty?)?))).collect();
        global_pointers.sort_unstable();
        Bound {
            sig_tags,
            global_pointers,
            record_count: project.types.records.len(),
            project,
            unverified,
            funcs: funcs.into_iter().collect(),
            globals: globals.into_iter().collect(),
            problems,
        }
    }

    pub fn store(&self) -> &TypeStore {
        &self.project.types
    }

    pub fn func(&self, id: FuncId) -> Option<&UserFunc> {
        let at = self.funcs.binary_search_by_key(&id, |f| f.0).ok()?;
        Some(&self.funcs[at].1)
    }

    pub fn funcs(&self) -> impl Iterator<Item = (FuncId, &UserFunc)> {
        self.funcs.iter().map(|(id, f)| (*id, f))
    }

    pub fn global(&self, va: u64) -> Option<&UserGlobal> {
        let at = self.globals.binary_search_by_key(&va, |g| g.0).ok()?;
        Some(&self.globals[at].1)
    }

    pub fn globals(&self) -> impl Iterator<Item = (u64, &UserGlobal)> {
        self.globals.iter().map(|(va, g)| (*va, g))
    }

    /// The type of parameter `index` (1-based) the project gives: the signature's, else a
    /// parameter record's.
    pub fn param_type(&self, id: FuncId, index: u32) -> Option<TypeId> {
        let f = self.func(id)?;
        match &f.sig {
            Some(sig) => sig.sig.params.get(index as usize - 1).map(|p| p.1),
            None => f.params.iter().find(|p| p.0 == index).and_then(|p| p.2),
        }
    }

    /// The enum a scalar type is (through typedefs).
    pub fn enum_of(&self, ty: TypeId) -> Option<EnumId> {
        self.store().as_enum(ty)
    }
}

/// Whether `va` is where an instruction of function `id` starts (decoded from its block's
/// start).
fn instruction_start(image: &Image, program: &Program, id: FuncId, va: u64) -> bool {
    use iced_x86::{Decoder, DecoderOptions};
    let f = program.function(id);
    let Some((start, end)) = f.block_ranges().find(|(s, e)| s.0 <= va && va < e.0) else { return false };
    if image.arch() == fd_image::Arch::Aarch64 {
        return (va - start.0).is_multiple_of(4);
    }
    let Some(bytes) = image.bytes_from(start.0) else { return false };
    let len = ((end.0 - start.0) as usize).min(bytes.len());
    let mut decoder = Decoder::with_ip(image.arch().bitness(), &bytes[..len], start.0, DecoderOptions::NONE);
    while decoder.can_decode() {
        let ip = decoder.ip();
        if ip == va {
            return true;
        }
        if ip > va {
            return false;
        }
        let i = decoder.decode();
        if i.is_invalid() {
            return false;
        }
    }
    false
}

/// The fingerprint of function `id` and its size in bytes: a 64-bit FNV-1a hash of its
/// instructions in address order, each as its opcode and operand form (iced's `Code`), its
/// registers, and its memory operands' base, index and scale, with every address-like value
/// masked: branch targets, RIP-relative and absolute displacements, displacements and
/// immediates of 0x10000 or more. Two links of the same object code at different addresses
/// give the same fingerprint (tested); what a migration of the project to another build of the
/// binary needs to find a function again.
pub fn fingerprint(image: &Image, program: &Program, id: FuncId) -> (String, u64) {
    use iced_x86::{Decoder, DecoderOptions, OpKind, Register};
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    let f = program.function(id);
    let address_like = |v: u64| v >= 0x10000 && v.wrapping_neg() >= 0x10000;
    for (start, end) in f.block_ranges() {
        let Some(bytes) = image.bytes_from(start.0) else { continue };
        let len = ((end.0 - start.0) as usize).min(bytes.len());
        if image.arch() == fd_image::Arch::Aarch64 {
            let mut off = 0usize;
            while off + 4 <= len {
                let raw = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                let op = fd_arm64::decode(raw, start.0 + off as u64).op;
                // Mask PC-relative displacements (B/BL/B.cond/CBZ/TBZ/ADR/ADRP/LDR literal).
                let masked = match op {
                    fd_arm64::Op::B { .. } | fd_arm64::Op::Bl { .. } => raw & 0xfc00_0000,
                    fd_arm64::Op::Adr { .. } | fd_arm64::Op::Adrp { .. } => raw & 0x9f00_001f,
                    fd_arm64::Op::BCond { .. }
                    | fd_arm64::Op::Cbz { .. }
                    | fd_arm64::Op::LdrLit { .. }
                    | fd_arm64::Op::LdrLitFp { .. } => raw & 0xff00_001f,
                    fd_arm64::Op::Tbz { .. } => raw & 0xfff8_001f,
                    _ => raw,
                };
                mix(u64::from(masked));
                off += 4;
            }
            continue;
        }
        let mut decoder = Decoder::with_ip(image.arch().bitness(), &bytes[..len], start.0, DecoderOptions::NONE);
        while decoder.can_decode() {
            let i = decoder.decode();
            mix(i.code() as u64);
            for k in 0..i.op_count() {
                let kind = i.op_kind(k);
                mix(kind as u64);
                match kind {
                    OpKind::Register => mix(i.op_register(k) as u64),
                    OpKind::Memory => {
                        mix(i.memory_base() as u64);
                        mix(i.memory_index() as u64);
                        mix(u64::from(i.memory_index_scale()));
                        let disp = i.memory_displacement64();
                        let absolute = i.memory_base() == Register::None || i.is_ip_rel_memory_operand();
                        if !absolute && !address_like(disp) {
                            mix(disp);
                        }
                    }
                    OpKind::Immediate8
                    | OpKind::Immediate16
                    | OpKind::Immediate32
                    | OpKind::Immediate64
                    | OpKind::Immediate8to16
                    | OpKind::Immediate8to32
                    | OpKind::Immediate8to64
                    | OpKind::Immediate32to64 => {
                        let v = i.immediate(k);
                        if !address_like(v) {
                            mix(v);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    (format!("{h:016x}"), f.code_size())
}

/// Places a signature's parameters and result on the ABI: System V by class (integer
/// registers, vector registers, then 8-byte stack slots from entry + 8), Windows x64 by
/// position (`rcx`/`xmm0` first, then the stack after the shadow space). A structure passed by
/// value: System V in one or two registers by the class of its eightbytes when it is at most 16
/// bytes (else in memory), Windows x64 in a register when it is 1, 2, 4 or 8 bytes (else by
/// pointer to a copy). A structure result larger than registers hold comes back through a
/// hidden pointer passed first.
pub fn place(store: &TypeStore, abi: &AbiDesc, sig: &Signature) -> PlacedSig {
    let win = abi.args_share_positions;
    let mut placed = PlacedSig {
        sig: sig.clone(),
        params: Vec::new(),
        result: None,
        hidden_result: false,
        unplaced: Vec::new(),
    };
    let mut int = 0usize;
    let mut vec = 0usize;
    let mut position = 0usize;
    let mut stack: i64 = if win { i64::from(abi.shadow_space) + 8 } else { 8 };
    // The result.
    let ret = store.strip(sig.ret);
    match classify(store, ret) {
        Class::Void => {}
        Class::Int => placed.result = abi.int_results.first().map(|&r| (r, sig.ret)),
        Class::Float => placed.result = abi.vec_results.first().map(|&r| (r, sig.ret)),
        Class::Record(size, parts) => {
            let in_regs = if win { matches!(size, 1 | 2 | 4 | 8) } else { size <= 16 && !parts.is_empty() };
            if in_regs {
                let first = parts.first().copied().unwrap_or(false);
                placed.result = if first { abi.vec_results.first() } else { abi.int_results.first() }
                    .map(|&r| (r, sig.ret));
            } else {
                placed.hidden_result = true;
                int += 1;
                position += 1;
                placed.result = abi.int_results.first().map(|&r| (r, sig.ret));
            }
        }
        Class::Memory => {}
    }
    for (index, (name, ty)) in sig.params.iter().enumerate() {
        let name = name.clone();
        let class = classify(store, *ty);
        let mut push = |loc: ParamLoc, part: Option<u8>| {
            let name = match (part, &name) {
                (Some(k), Some(n)) if k > 0 => Some(format!("{n}_{k}")),
                _ => name.clone(),
            };
            placed.params.push(PlacedParam { loc, name, ty: *ty, index, part });
        };
        if win {
            let reg = |float: bool| {
                let regs = if float { abi.vec_args } else { abi.int_args };
                regs.get(position).copied()
            };
            let float = matches!(class, Class::Float);
            match class {
                Class::Void => {}
                Class::Int | Class::Float | Class::Record(..) => {
                    // A structure that is not 1, 2, 4 or 8 bytes goes by pointer: the register
                    // holds its address (the text prints the pointer).
                    match reg(float) {
                        Some(r) => push(ParamLoc::Reg(r), None),
                        None => {
                            push(ParamLoc::Stack(stack), None);
                            stack += 8;
                        }
                    }
                    position += 1;
                }
                Class::Memory => {
                    placed.unplaced.push(name.unwrap_or_else(|| format!("#{}", index + 1)));
                    position += 1;
                }
            }
            continue;
        }
        match class {
            Class::Void => {}
            Class::Int => {
                match abi.int_args.get(int) {
                    Some(&r) => push(ParamLoc::Reg(r), None),
                    None => {
                        push(ParamLoc::Stack(stack), None);
                        stack += 8;
                    }
                }
                int += 1;
            }
            Class::Float => {
                match abi.vec_args.get(vec) {
                    Some(&r) => push(ParamLoc::Reg(r), None),
                    None => {
                        push(ParamLoc::Stack(stack), None);
                        stack += 8;
                    }
                }
                vec += 1;
            }
            Class::Record(size, parts) if size <= 16 && !parts.is_empty() => {
                let ints = parts.iter().filter(|&&f| !f).count();
                let floats = parts.len() - ints;
                if int + ints <= abi.int_args.len() && vec + floats <= abi.vec_args.len() {
                    for (k, &float) in parts.iter().enumerate() {
                        let r = if float {
                            vec += 1;
                            abi.vec_args[vec - 1]
                        } else {
                            int += 1;
                            abi.int_args[int - 1]
                        };
                        push(ParamLoc::Reg(r), Some(k as u8));
                    }
                } else {
                    for k in 0..parts.len() {
                        push(ParamLoc::Stack(stack), Some(k as u8));
                        stack += 8;
                    }
                }
            }
            Class::Record(size, _) => {
                // In memory: one 8-byte slot per part, named `<name>_<k>`.
                let slots = size.div_ceil(8).min(8);
                for k in 0..slots {
                    push(ParamLoc::Stack(stack), Some(k as u8));
                    stack += 8;
                }
                if size.div_ceil(8) > 8 {
                    placed
                        .unplaced
                        .push(format!("{} (beyond its first 64 bytes)", name.clone().unwrap_or_default()));
                    stack += 8 * (size.div_ceil(8) as i64 - 8);
                }
            }
            Class::Memory => {
                placed.unplaced.push(name.unwrap_or_else(|| format!("#{}", index + 1)));
                stack += 16;
            }
        }
    }
    placed
}

enum Class {
    Void,
    Int,
    Float,
    /// A record: its size and, for System V, its eightbytes' classes (true: SSE).
    Record(u64, Vec<bool>),
    /// No register class (`long double`, an array or function by value).
    Memory,
}

fn classify(store: &TypeStore, ty: TypeId) -> Class {
    let ty = store.strip(ty);
    match store.get(ty) {
        Type::Void => Class::Void,
        Type::Float { bits: 32 | 64 } => Class::Float,
        Type::Float { .. } => Class::Memory,
        Type::Record(r) => {
            let size = fd_project::ctype::layout::extent(store, *r);
            let mut parts = vec![true; size.div_ceil(8) as usize];
            if size > 16 {
                return Class::Record(size, Vec::new());
            }
            // An eightbyte is SSE when every leaf in it is a float.
            for leaf in fd_project::ctype::layout::leaves(store, *r) {
                if leaf.kind != fd_project::ctype::layout::LeafKind::Float
                    && let Some(p) = parts.get_mut((leaf.offset / 8) as usize)
                {
                    *p = false;
                }
            }
            if parts.is_empty() {
                return Class::Void;
            }
            Class::Record(size, parts)
        }
        _ => match store.scalar(ty) {
            Some(Scalar::Float { .. }) => Class::Float,
            Some(_) => Class::Int,
            None => Class::Memory,
        },
    }
}

/// What the anchors of one function read of its type stage's facts (`Types`, `Interface`, the
/// IR), kept compact: the worker builds it for every function it anchors, and a resident session
/// keeps it per function to anchor again after the project changed (`docs/reference/SERVE.md`) without
/// processing the function again. One code path for both: [`anchor_views`] reads only this.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AnchorRecord {
    /// Per view of `Types::views`, in order: its tag and its fields' range in `fields`.
    pub views: Box<[(fd_analysis::types::Tag, u32, u32)]>,
    /// The fields of the views: (offset, bits, the view their pointer reaches or `NO_VIEW`).
    pub fields: Box<[(u32, u16, u32)]>,
    /// Per parameter of the interface, in order: its location and the view it points to.
    pub params: Box<[(fd_analysis::interface::Loc, u32)]>,
    /// The view the result points to, or `NO_VIEW`.
    pub result: u32,
    /// 64-bit loads of a constant address that point to a view: (address, view), in value order.
    pub loads: Box<[(u64, u32)]>,
    pub merges: Box<[(fd_analysis::types::Tag, fd_analysis::types::Tag)]>,
}

/// No view (`AnchorRecord`).
pub(crate) const NO_VIEW: u32 = u32::MAX;

impl AnchorRecord {
    /// The record of the function the type stage just analysed.
    pub(crate) fn of(
        func: &fd_ir::Function,
        interface: &fd_analysis::interface::Interface,
        types: &fd_analysis::types::Types,
    ) -> AnchorRecord {
        let pointee = |p: Option<u32>| p.unwrap_or(NO_VIEW);
        let mut fields = Vec::new();
        let views = types
            .views
            .iter()
            .map(|view| {
                let start = fields.len() as u32;
                fields.extend(types.view_fields(view).iter().map(|f| (f.offset, f.bits, pointee(f.pointee))));
                (view.tag, start, fields.len() as u32 - start)
            })
            .collect();
        let params = interface
            .params
            .iter()
            .enumerate()
            .map(|(k, p)| (p.loc, pointee(types.params.get(k).and_then(|vt| vt.pointee))))
            .collect();
        let loads = types
            .values
            .iter()
            .filter_map(|&(value, vt)| {
                let view = vt.pointee?;
                if func.op(value) != fd_ir::Op::Load || func.ty(value).bits() != 64 {
                    return None;
                }
                let &addr = func.args(value).first()?;
                Some((func.const_u64(addr)?, view))
            })
            .collect();
        AnchorRecord {
            views,
            fields: fields.into_boxed_slice(),
            params,
            result: pointee(types.result.pointee),
            loads,
            merges: types.merges.clone().into_boxed_slice(),
        }
    }

    fn view_fields(&self, v: usize) -> &[(u32, u16, u32)] {
        let Some(&(_, start, len)) = self.views.get(v) else { return &[] };
        self.fields.get(start as usize..(start + len) as usize).unwrap_or(&[])
    }

    /// Bytes this record holds (for the session's memory figures).
    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.views.len() * 16
            + self.fields.len() * 12
            + self.params.len() * 24
            + self.loads.len() * 16
            + self.merges.len() * 16
    }
}

/// What the anchors of the project are told about the program around one function.
pub(crate) struct AnchorInput<'a> {
    pub id: FuncId,
    pub record: &'a AnchorRecord,
    /// Tags the whole-program merge makes a project's structure (the project's pass).
    pub extra: &'a [(fd_analysis::types::Tag, RecordId)],
    /// Tags the function's callees anchored (published before it ran), sorted.
    pub callees: &'a [(fd_analysis::types::Tag, RecordId)],
    /// The classes the project's structures are named like, sorted.
    pub classes: &'a [(u32, RecordId)],
}

/// Which of a function's structure views (`Types::views`) are a project's structures: the
/// anchors (`docs/reference/PROJECT.md`, "Anchors"). A view is structure `R` when
/// - the project types the value it belongs to `R *`: a parameter or the result of the
///   function's `sig`, a parameter record, a 64-bit load of a global whose type is `R *`;
/// - its tag is anchored by a callee (the callee's parameter or result, adopted), by a `sig`
///   (`Tag::new(entry, slot)` of any function), by the whole-program merge (`extra`), or is a
///   class of the class model whose name `R` has;
/// - its tag is merged with an anchored tag (a value passed to an anchored parameter) and its
///   fields fit `R` (each one a member, inside an integer member, or in a gap);
/// - a member of an anchored structure that is an `R *` holds it (the pointer fields, to a
///   fixpoint).
///
/// Two anchors that disagree on one view anchor neither (a finding in `conflicts`). `published`
/// gets the tags anchored here (for the function's callers).
pub(crate) fn anchor_views(
    bound: &Bound,
    input: &AnchorInput<'_>,
    out: &mut Vec<Option<RecordId>>,
    conflicts: &mut Vec<String>,
    published: &mut Vec<(fd_analysis::types::Tag, RecordId)>,
) {
    use fd_analysis::interface::Loc;
    use fd_analysis::types::Tag;
    let record = input.record;
    out.clear();
    conflicts.clear();
    published.clear();
    out.resize(record.views.len(), None);
    if record.views.is_empty() {
        return;
    }
    let store = bound.store();
    let mut refused = vec![false; record.views.len()];
    let set = |out: &mut Vec<Option<RecordId>>,
               refused: &mut Vec<bool>,
               view: u32,
               r: RecordId,
               conflicts: &mut Vec<String>|
     -> bool {
        let v = view as usize;
        if v >= out.len() || refused[v] {
            return false;
        }
        match out[v] {
            None => {
                out[v] = Some(r);
                true
            }
            Some(old) if old == r => false,
            Some(old) => {
                let message = format!(
                    "two anchors put struct {} and struct {} on one structure: neither is printed there",
                    store.record(old).name,
                    store.record(r).name
                );
                if !conflicts.contains(&message) {
                    conflicts.push(message);
                }
                out[v] = None;
                refused[v] = true;
                false
            }
        }
    };
    let tag_anchor = |tag: Tag| -> Option<RecordId> {
        if let Some(c) = tag.class_id() {
            let at = input.classes.binary_search_by_key(&c, |e| e.0).ok()?;
            return Some(input.classes[at].1);
        }
        let find =
            |list: &[(Tag, RecordId)]| list.binary_search_by_key(&tag, |e| e.0).ok().map(|i| list[i].1);
        find(input.extra).or_else(|| find(input.callees)).or_else(|| find(&bound.sig_tags))
    };
    for (v, view) in record.views.iter().enumerate() {
        if let Some(r) = tag_anchor(view.0) {
            set(out, &mut refused, v as u32, r, conflicts);
        }
    }
    if let Some(f) = bound.func(input.id) {
        let typed_params: Vec<(Loc, TypeId)> = match &f.sig {
            Some(sig) => sig
                .params
                .iter()
                .filter(|p| p.part.is_none())
                .map(|p| {
                    let loc = match p.loc {
                        ParamLoc::Reg(r) => Loc::Reg(r),
                        ParamLoc::Stack(o) => Loc::Stack(o),
                    };
                    (loc, p.ty)
                })
                .collect(),
            None => f
                .params
                .iter()
                .filter_map(|(index, _, ty)| {
                    Some((record.params.get((*index as usize).checked_sub(1)?)?.0, (*ty)?))
                })
                .collect(),
        };
        for (loc, ty) in typed_params {
            let Some(r) = store.pointee_record(ty) else { continue };
            let Some(k) = record.params.iter().position(|q| q.0 == loc) else { continue };
            if let Some(&(_, view)) = record.params.get(k)
                && view != NO_VIEW
            {
                set(out, &mut refused, view, r, conflicts);
            }
        }
        if let Some(r) = f.sig.as_ref().and_then(|s| s.result).and_then(|(_, ty)| store.pointee_record(ty))
            && record.result != NO_VIEW
        {
            set(out, &mut refused, record.result, r, conflicts);
        }
    }
    // Values loaded from a global the project types as a pointer to a structure.
    if !bound.global_pointers.is_empty() {
        for &(address, view) in record.loads.iter() {
            if let Ok(at) = bound.global_pointers.binary_search_by_key(&address, |g| g.0) {
                set(out, &mut refused, view, bound.global_pointers[at].1, conflicts);
            }
        }
    }
    // Merged with an anchored tag (a value passed to an anchored parameter), when it fits.
    for &(own, other) in record.merges.iter() {
        let Some(r) = tag_anchor(other) else { continue };
        for (v, view) in record.views.iter().enumerate() {
            if view.0 == own && out[v].is_none() && fits(store, r, record.view_fields(v)) {
                set(out, &mut refused, v as u32, r, conflicts);
            }
        }
    }
    // The members of anchored structures that point to structures, to a fixpoint.
    for _ in 0..8 {
        let mut changed = false;
        for v in 0..record.views.len() {
            let Some(r) = out[v] else { continue };
            for &(offset, bits, pointee) in record.view_fields(v) {
                if pointee == NO_VIEW {
                    continue;
                }
                let leaf = fd_project::ctype::layout::leaves(store, r)
                    .iter()
                    .find(|l| l.offset == u64::from(offset) && l.bits == bits);
                if let Some(t) = leaf.and_then(|l| store.pointee_record(l.ty)) {
                    changed |= set(out, &mut refused, pointee, t, conflicts);
                }
            }
        }
        if !changed {
            break;
        }
    }
    for (v, view) in record.views.iter().enumerate() {
        if let Some(r) = out[v]
            && view.0.class_id().is_none()
        {
            published.push((view.0, r));
        }
    }
    for &(own, other) in record.merges.iter() {
        if let Some(at) = record.views.iter().position(|v| v.0 == own)
            && let Some(r) = out[at]
            && other.class_id().is_none()
        {
            published.push((other, r));
        }
    }
    published.sort_unstable();
    published.dedup_by_key(|e| e.0);
}

/// Whether accesses `fields` fit structure `r`: each one a member (a leaf of its offset and
/// width), inside an integer member, or in a gap; none beyond `@size`.
fn fits(store: &TypeStore, r: RecordId, fields: &[(u32, u16, u32)]) -> bool {
    use fd_project::ctype::layout::{LeafKind, leaves};
    let all = leaves(store, r);
    let declared = store.record(r).declared_size;
    let flexible = fd_project::ctype::layout::flexible_tail(store, r).is_some();
    fields.iter().all(|&(offset, bits, _)| {
        let (start, end) = (u64::from(offset), u64::from(offset) + u64::from(bits / 8).max(1));
        if !fd_project::ctype::layout::leaves_at(store, r, start, bits).is_empty() {
            return true;
        }
        if declared.is_some_and(|d| end > d) && !flexible {
            return false;
        }
        let overlapping: Vec<_> =
            all.iter().filter(|l| l.offset < end && start < l.offset + u64::from(l.bits / 8)).collect();
        if overlapping.is_empty() {
            return fd_project::ctype::render::in_gap(store, r, start, bits);
        }
        overlapping.iter().all(|l| {
            matches!(l.kind, LeafKind::Int { .. } | LeafKind::Enum(_) | LeafKind::Bool)
                && l.offset <= start
                && end <= l.offset + u64::from(l.bits / 8)
        })
    })
}

/// The project's lines of a function's header title: its comment and signature.
pub(crate) fn title_lines(out: &mut String, session: &crate::Session, user: &UserFunc) {
    use std::fmt::Write as _;
    if let Some(sig) = &user.sig {
        let store = session.project().map(|b| b.store());
        if let Some(store) = store {
            out.push_str(" * signature (project): ");
            crate::text::comment(out, spell_sig(store, &sig.sig));
            out.push('\n');
        }
    }
    if let Some(c) = &user.comment {
        for (k, line) in c.lines().enumerate() {
            out.push_str(if k == 0 { " * comment (project): " } else { " *   " });
            crate::text::comment(out, line);
            out.push('\n');
        }
    }
    let _ = write!(out, "");
}

/// A signature as C (`int32_t take_damage(struct Player *this, int32_t amount)`).
pub fn spell_sig(store: &TypeStore, sig: &Signature) -> String {
    let mut params: Vec<String> =
        sig.params.iter().map(|(name, ty)| store.declare(*ty, name.as_deref().unwrap_or(""))).collect();
    if sig.variadic {
        params.push("...".to_string());
    }
    if params.is_empty() {
        params.push("void".to_string());
    }
    store.declare(sig.ret, &format!("{}({})", sig.name, params.join(", ")))
}

/// The project's lines a function's header gets once its text is printed: what was asserted
/// and what could not be applied as written.
pub(crate) fn report_lines(
    out: &mut String,
    user: Option<&UserFunc>,
    report: &crate::facts::UserReport,
    conflicts: &[String],
    unprinted: impl Iterator<Item = (Va, String)>,
) {
    use std::fmt::Write as _;
    let mut asserted: Vec<String> = Vec::new();
    if let Some(u) = user {
        if u.name.is_some() {
            asserted.push("name".to_string());
        }
        if u.sig.is_some() {
            asserted.push("signature".to_string());
        }
        let named = u.params.iter().filter(|p| p.1.is_some()).count();
        if named > 0 && u.sig.is_none() {
            asserted.push(format!("{named} parameter name{}", if named == 1 { "" } else { "s" }));
        }
        if !u.frames.is_empty() {
            asserted.push(format!(
                "{} stack object name{}",
                u.frames.len(),
                if u.frames.len() == 1 { "" } else { "s" }
            ));
        }
        if !u.lines.is_empty() {
            asserted.push(format!(
                "{} line comment{}",
                u.lines.len(),
                if u.lines.len() == 1 { "" } else { "s" }
            ));
        }
    }
    if report.fields > 0 {
        asserted.push(format!(
            "{} access{} through a project's structure",
            report.fields,
            if report.fields == 1 { "" } else { "es" }
        ));
    }
    if !asserted.is_empty() {
        out.push_str(" * asserted (project): ");
        crate::text::comment(out, asserted.join(", "));
        out.push('\n');
    }
    let mut notes: Vec<String> = report.notes.clone();
    notes.extend(conflicts.iter().cloned());
    if !report.raw.is_empty() {
        let shown: Vec<&str> = report.raw.iter().take(8).map(String::as_str).collect();
        let more =
            if report.raw.len() > 8 { format!(", and {} more", report.raw.len() - 8) } else { String::new() };
        notes.push(format!("printed raw (no member of that place and width): {}{more}", shown.join("; ")));
    }
    for (va, text) in unprinted {
        let first = text.lines().next().unwrap_or("");
        notes.push(format!("comment at {va} (no statement carries this address): {first}"));
    }
    for note in notes {
        out.push_str(" * project: ");
        crate::text::comment(out, note);
        out.push('\n');
    }
    let _ = write!(out, "");
}

/// The project's structures that nothing anchors (`docs/reference/PROJECT.md`, "Anchors"): no `sig`
/// parameter or result, no parameter record, no global and no member of an anchored structure
/// is a pointer to it (or holds it), and no class of the class model has its name. Nothing
/// prints them; `project check` says so. Each with the line that declares it and a hint.
pub fn unanchored_records(session: &crate::Session) -> Vec<(String, (u32, String))> {
    let Some(bound) = session.project() else { return Vec::new() };
    let store = bound.store();
    let n = store.records.len();
    let mut anchored = vec![false; n];
    let mark = |ty: TypeId, anchored: &mut Vec<bool>| {
        // A pointer to a record, a record, or an array of them.
        let mut t = store.strip(ty);
        for _ in 0..16 {
            match store.get(t) {
                Type::Pointer { to, .. } | Type::Array { of: to, .. } => t = store.strip(*to),
                _ => break,
            }
        }
        if let Type::Record(r) = store.get(t) {
            anchored[r.0 as usize] = true;
        }
    };
    for (_, f) in bound.funcs() {
        if let Some(sig) = &f.sig {
            for (_, ty) in &sig.sig.params {
                mark(*ty, &mut anchored);
            }
            mark(sig.sig.ret, &mut anchored);
        }
        for (_, _, ty) in &f.params {
            if let Some(ty) = ty {
                mark(*ty, &mut anchored);
            }
        }
    }
    for (_, g) in bound.globals() {
        if let Some(ty) = g.ty {
            mark(ty, &mut anchored);
        }
    }
    for &(_, r) in session.user_classes() {
        anchored[r.0 as usize] = true;
    }
    // Members of anchored records (pointed to or held), to a fixpoint.
    loop {
        let mut changed = false;
        for r in 0..n {
            if !anchored[r] {
                continue;
            }
            for m in &store.records[r].members {
                let before = anchored.clone();
                mark(m.ty, &mut anchored);
                changed |= before != anchored;
            }
        }
        if !changed {
            break;
        }
    }
    let mut out = Vec::new();
    for (r, record) in store.records.iter().enumerate() {
        if anchored[r] || record.name.is_empty() || record.members.is_empty() {
            continue;
        }
        let line = match record.members.iter().find_map(|m| match m.origin {
            fd_project::ctype::Origin::Field(l) => Some(l),
            _ => None,
        }) {
            Some(l) if record.defined.is_none() => l,
            _ => record.defined.map_or(0, |d| d.line),
        };
        out.push((record.name.clone(), (line, String::new())));
    }
    out
}

/// What a function's last text printed of the project's structures (kept by a run for its
/// project's pass and for `types.h`).
#[derive(Clone, Debug, Default)]
pub(crate) struct UserOut {
    pub tags: Box<[(fd_analysis::types::Tag, RecordId)]>,
    pub gaps: Box<[(RecordId, u32, u16, bool)]>,
}

/// The project's types as `types.h` declares them for the text (`docs/reference/PROJECT.md`, "Validity"):
/// its enums and typedefs, then every structure, byte-exact, with the recovered fields the texts
/// declare in its gaps.
pub(crate) fn user_declarations(session: &crate::Session, outs: &[std::sync::Mutex<UserOut>]) -> String {
    use std::collections::{BTreeMap, HashSet};
    use std::fmt::Write as _;
    let Some(bound) = session.project() else { return String::new() };
    let store = bound.store();
    let mut gaps: BTreeMap<RecordId, Vec<fd_project::ctype::render::GapField>> = BTreeMap::new();
    for cell in outs {
        let out = cell.lock().unwrap_or_else(|e| e.into_inner());
        for &(r, offset, bits, float) in out.gaps.iter() {
            let list = gaps.entry(r).or_default();
            match list.iter_mut().find(|g| g.offset == u64::from(offset) && g.bits == bits) {
                Some(g) => g.float |= float,
                None => {
                    let mut name = String::new();
                    fd_analysis::types::field_name(&mut name, offset, bits);
                    list.push(fd_project::ctype::render::GapField {
                        offset: u64::from(offset),
                        bits,
                        name,
                        float,
                        comment: None,
                    });
                }
            }
        }
    }
    let mut text = String::new();
    let _ = writeln!(
        text,
        "/* The project's types ({}), as the text relies on them: packed, every member at its offset,\n * scalars declared as the unsigned integer of their width (their declared type in a comment),\n * floats as a union with their bits; the recovered fields the code accesses in their gaps.\n */\n",
        bound.project.dir.join(fd_project::TYPES_FILE).display()
    );
    // The names a project may use that C and the prelude do not declare.
    text.push_str(
        "#ifndef FD_PROJECT_NAMES\n#define FD_PROJECT_NAMES\ntypedef uint8_t BYTE;\ntypedef uint16_t WORD;\ntypedef uint32_t DWORD;\ntypedef uint64_t QWORD;\ntypedef uint64_t DWORD64;\ntypedef int32_t INT;\ntypedef uint32_t UINT;\ntypedef int32_t LONG;\ntypedef uint32_t ULONG;\ntypedef int64_t LONGLONG;\ntypedef uint64_t ULONGLONG;\ntypedef int32_t BOOL;\ntypedef uint8_t BOOLEAN;\ntypedef uint64_t SIZE_T;\ntypedef uint16_t WCHAR;\ntypedef int64_t ssize_t;\ntypedef uint16_t char16_t;\ntypedef uint32_t char32_t;\n#endif\n\n",
    );
    for (e, en) in store.enums.iter().enumerate() {
        if !en.name.is_empty() && !en.values.is_empty() {
            fd_project::ctype::render::render_enum(store, fd_project::ctype::EnumId(e as u32), &mut text);
        }
    }
    for (r, record) in store.records.iter().enumerate() {
        if !record.name.is_empty() {
            let _ = writeln!(text, "{};", fd_project::ctype::render::tag(store, RecordId(r as u32)));
        }
    }
    text.push('\n');
    // Typedefs, in the order they were declared (a typedef may use an earlier one).
    for (name, id, _) in &store.typedefs {
        if let fd_project::ctype::Type::Named { to, .. } = store.get(*id) {
            let _ = writeln!(text, "typedef {};", store.declare(*to, name));
        }
    }
    text.push('\n');
    let mut done = HashSet::new();
    for (r, record) in store.records.iter().enumerate() {
        let id = RecordId(r as u32);
        if record.name.is_empty() || record.members.is_empty() && !gaps.contains_key(&id) {
            continue;
        }
        let mut g = gaps.remove(&id).unwrap_or_default();
        g.sort_by_key(|g| (g.offset, g.bits));
        g.retain(|f| fd_project::ctype::render::in_gap(store, id, f.offset, f.bits));
        fd_project::ctype::render::render(store, id, &g, &mut text, &mut done);
    }
    text
}
