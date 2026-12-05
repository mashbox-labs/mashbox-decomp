//! What the per-function analysis is told about the image, gathered once per session: the
//! stack-protector canary sources and the check functions (`docs/internals/STACK.md` section 7).

use fd_analysis::Context;
use fd_analysis::stack::{CanaryFacts, CanarySource, EscapeRule, StackContext};
use fd_core::Va;
use fd_discover::Program;
use fd_image::{Abi, Arch, Format, Image};
use iced_x86::{Code, Decoder, DecoderOptions, Register};

/// Functions a failed stack-protector check calls (gcc, clang, mingw: `__stack_chk_fail`; MSVC:
/// `__security_check_cookie`, which ends in `__report_gsfailure`).
const CHECK_FUNCTIONS: [&str; 4] =
    ["__stack_chk_fail", "__stack_chk_fail_local", "__security_check_cookie", "__report_gsfailure"];

/// The image facts of [`fd_analysis::Context`], owned.
#[derive(Debug, Default)]
pub(crate) struct AnalysisFacts {
    sources: Vec<CanarySource>,
    /// Entries of check functions and of import stubs of them, sorted.
    checks: Vec<Va>,
    /// The functions among them recognised by their code as `__security_check_cookie`.
    cookie_checks: Vec<Va>,
}

impl AnalysisFacts {
    pub(crate) fn new(image: &Image, program: &Program) -> AnalysisFacts {
        let mut sources = Vec::new();
        let is_macho = image.format() == Format::MachO;
        fn strip_c(name: &str, macho: bool) -> &str {
            if macho { name.strip_prefix('_').unwrap_or(name) } else { name }
        }
        // System V x86-64: `fs:0x28`; Linux AArch64: `tpidr_el0 + 0x28`.
        if image.abi() == Abi::SysV {
            match image.arch() {
                Arch::X86 | Arch::X86_64 => {
                    sources.push(CanarySource::Tls { base: fd_x86::regs::FS_BASE, offset: 0x28 });
                }
                Arch::Aarch64 => {
                    sources.push(CanarySource::Tls { base: fd_arm64::regs::TPIDR_EL0, offset: 0x28 });
                }
            }
        }
        if let Some(cookie) = image.security_cookie() {
            sources.push(CanarySource::Global(cookie));
        }
        for symbol in image.symbols() {
            let source = match strip_c(symbol.name, is_macho) {
                "__security_cookie" | "__stack_chk_guard" => CanarySource::Global(symbol.va),
                ".refptr.__stack_chk_guard" => CanarySource::Indirect(symbol.va),
                _ => continue,
            };
            if !sources.contains(&source) {
                sources.push(source);
            }
        }
        // On Darwin (and some ELF PIC builds), `__stack_chk_guard` is an imported GOT slot.
        for import in image.imports() {
            if strip_c(import.name, is_macho) == "__stack_chk_guard" && import.slot != 0 {
                let source = CanarySource::Indirect(import.slot);
                if !sources.contains(&source) {
                    sources.push(source);
                }
            }
        }
        let mut checks: Vec<Va> = image
            .import_stubs()
            .filter(|(_, import)| CHECK_FUNCTIONS.contains(&strip_c(import.name, is_macho)))
            .map(|(stub, _)| Va(stub))
            .collect();
        for function in program.functions() {
            let thunk = function.thunk_import().and_then(|index| image.import_by_index(index));
            if function.name().is_some_and(|name| CHECK_FUNCTIONS.contains(&strip_c(name, is_macho)))
                || thunk.is_some_and(|import| CHECK_FUNCTIONS.contains(&strip_c(import.name, is_macho)))
            {
                checks.push(function.entry());
            }
        }
        let mut cookie_checks = Vec::new();
        // A statically linked `__security_check_cookie` has no name. MSVC's starts by comparing
        // its argument with the cookie: `cmp rcx, [__security_cookie]` (x64) or
        // `cmp ecx, [__security_cookie]` (x86).
        if image.arch().is_x86()
            && let Some(cookie) = image.security_cookie()
        {
            let bitness = image.arch().bitness();
            for function in program.functions() {
                let entry = function.entry();
                let Some(bytes) = image.bytes_from(entry.0) else { continue };
                let mut decoder = Decoder::with_ip(bitness, bytes, entry.0, DecoderOptions::NONE);
                let first = decoder.decode();
                let matched = if bitness == 64 {
                    first.code() == Code::Cmp_r64_rm64
                        && first.op0_register() == Register::RCX
                        && first.is_ip_rel_memory_operand()
                        && first.ip_rel_memory_address() == cookie
                } else {
                    first.code() == Code::Cmp_r32_rm32
                        && first.op0_register() == Register::ECX
                        && first.memory_base() == Register::None
                        && first.memory_index() == Register::None
                        && first.memory_displacement64() == cookie
                };
                if matched {
                    cookie_checks.push(entry);
                }
            }
        }
        checks.extend_from_slice(&cookie_checks);
        checks.sort_unstable();
        checks.dedup();
        AnalysisFacts { sources, checks, cookie_checks }
    }

    pub(crate) fn cookie_checks(&self) -> &[Va] {
        &self.cookie_checks
    }

    pub(crate) fn sources(&self) -> &[CanarySource] {
        &self.sources
    }

    /// Whether a static call target is a stack-protector check function.
    pub(crate) fn is_check(&self, va: Va) -> bool {
        self.checks.binary_search(&va).is_ok()
    }

    /// The analysis context, borrowing `is_check` (a closure over [`Self::is_check`]).
    pub(crate) fn context<'a>(&'a self, is_check: &'a dyn Fn(Va) -> bool) -> Context<'a> {
        Context {
            stack: StackContext {
                canary: CanaryFacts { sources: &self.sources, is_check: Some(is_check) },
                escape_rule: EscapeRule::WholeFrame,
            },
            interface: Default::default(),
            types: Default::default(),
        }
    }
}
