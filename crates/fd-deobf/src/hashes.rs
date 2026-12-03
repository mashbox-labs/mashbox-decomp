//! API hash resolver across 6 standard malware/shellcode hash algorithms and >= 200 real
//! Win32 / NT / POSIX / libc API names.
//!
//! Supported algorithms:
//! - `ror13` (standard Metasploit/shellcode ROR-13)
//! - `ror13_ci` (case-insensitive uppercase/lowercase ROR-13)
//! - `djb2` (Dan Bernstein `h * 33 + c`, init 5381)
//! - `fnv1a_32` (FNV-1a 32-bit, offset `0x811c9dc5`, prime `0x01000193`)
//! - `sdbm` (`c + (h << 6) + (h << 16) - h`)
//! - `crc32` (standard IEEE 802.3 polynomial `0xEDB88320`)

use std::sync::OnceLock;

use fd_image::{Bytes, Image, SectionKind};
use fd_ir::{Function, Op};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ResolvedHash;
use crate::eval_dag::inst_va_opt;

/// Minimum constant threshold to avoid false matches on small integers/offsets.
const MIN_HASH_CONST: u32 = 0x1_0000;

/// Real Win32, NT native, networking, crypto, registry, and POSIX/libc API names (>= 220 unique).
pub const API_NAMES: &[&str] = &[
    // kernel32 / kernelbase — modules, memory, process, thread, files, sync, anti-debug
    "LoadLibraryA",
    "LoadLibraryW",
    "LoadLibraryExA",
    "LoadLibraryExW",
    "GetProcAddress",
    "GetModuleHandleA",
    "GetModuleHandleW",
    "GetModuleFileNameA",
    "GetModuleFileNameW",
    "FreeLibrary",
    "VirtualAlloc",
    "VirtualAllocEx",
    "VirtualProtect",
    "VirtualProtectEx",
    "VirtualFree",
    "VirtualFreeEx",
    "VirtualQuery",
    "VirtualQueryEx",
    "HeapAlloc",
    "HeapCreate",
    "HeapFree",
    "HeapReAlloc",
    "GetProcessHeap",
    "GlobalAlloc",
    "GlobalFree",
    "LocalAlloc",
    "LocalFree",
    "CreateProcessA",
    "CreateProcessW",
    "OpenProcess",
    "TerminateProcess",
    "ExitProcess",
    "GetCurrentProcess",
    "GetCurrentProcessId",
    "ReadProcessMemory",
    "WriteProcessMemory",
    "CreateThread",
    "CreateRemoteThread",
    "CreateRemoteThreadEx",
    "OpenThread",
    "SuspendThread",
    "ResumeThread",
    "TerminateThread",
    "GetThreadContext",
    "SetThreadContext",
    "QueueUserAPC",
    "WaitForSingleObject",
    "WaitForMultipleObjects",
    "Sleep",
    "SleepEx",
    "GetTickCount",
    "GetTickCount64",
    "QueryPerformanceCounter",
    "CreateFileA",
    "CreateFileW",
    "ReadFile",
    "WriteFile",
    "CloseHandle",
    "DeleteFileA",
    "DeleteFileW",
    "CopyFileA",
    "CopyFileW",
    "MoveFileA",
    "MoveFileW",
    "GetFileSize",
    "GetFileSizeEx",
    "SetFilePointer",
    "CreateFileMappingA",
    "CreateFileMappingW",
    "MapViewOfFile",
    "UnmapViewOfFile",
    "FindFirstFileA",
    "FindFirstFileW",
    "FindNextFileA",
    "FindNextFileW",
    "FindClose",
    "GetTempPathA",
    "GetTempPathW",
    "GetSystemDirectoryA",
    "GetSystemDirectoryW",
    "GetWindowsDirectoryA",
    "GetWindowsDirectoryW",
    "GetCommandLineA",
    "GetCommandLineW",
    "GetEnvironmentVariableA",
    "GetEnvironmentVariableW",
    "ExpandEnvironmentStringsA",
    "ExpandEnvironmentStringsW",
    "CreatePipe",
    "CreateNamedPipeA",
    "CreateNamedPipeW",
    "CreateMutexA",
    "CreateMutexW",
    "OpenMutexA",
    "CreateEventA",
    "CreateEventW",
    "IsDebuggerPresent",
    "CheckRemoteDebuggerPresent",
    "OutputDebugStringA",
    "OutputDebugStringW",
    "GetLastError",
    "SetLastError",
    "WinExec",
    "GetVersionExA",
    "GetSystemInfo",
    "GetNativeSystemInfo",
    "GetComputerNameA",
    "GetComputerNameW",
    "CreateToolhelp32Snapshot",
    "Process32First",
    "Process32FirstW",
    "Process32Next",
    "Process32NextW",
    "Module32First",
    "Module32Next",
    "Thread32First",
    "Thread32Next",
    "FlushInstructionCache",
    "AddVectoredExceptionHandler",
    "SetUnhandledExceptionFilter",
    "RtlAddFunctionTable",
    // ntdll — NT native API
    "NtAllocateVirtualMemory",
    "NtProtectVirtualMemory",
    "NtFreeVirtualMemory",
    "NtWriteVirtualMemory",
    "NtReadVirtualMemory",
    "NtCreateThreadEx",
    "NtCreateSection",
    "NtMapViewOfSection",
    "NtUnmapViewOfSection",
    "NtOpenProcess",
    "NtOpenThread",
    "NtTerminateProcess",
    "NtResumeThread",
    "NtSuspendThread",
    "NtGetContextThread",
    "NtSetContextThread",
    "NtQueueApcThread",
    "NtQuerySystemInformation",
    "NtQueryInformationProcess",
    "NtSetInformationThread",
    "NtDelayExecution",
    "NtClose",
    "NtCreateFile",
    "NtReadFile",
    "NtWriteFile",
    "NtCreateProcessEx",
    "RtlCopyMemory",
    "RtlMoveMemory",
    "RtlZeroMemory",
    "RtlDecompressBuffer",
    "RtlInitUnicodeString",
    "LdrLoadDll",
    "LdrGetProcedureAddress",
    "ZwAllocateVirtualMemory",
    "ZwProtectVirtualMemory",
    "ZwWriteVirtualMemory",
    "ZwCreateThreadEx",
    "ZwUnmapViewOfSection",
    "ZwQuerySystemInformation",
    // ws2_32 / wininet / winhttp / urlmon — networking
    "WSAStartup",
    "WSACleanup",
    "WSASocketA",
    "WSASocketW",
    "WSAConnect",
    "socket",
    "connect",
    "bind",
    "listen",
    "accept",
    "send",
    "recv",
    "sendto",
    "recvfrom",
    "closesocket",
    "getaddrinfo",
    "gethostbyname",
    "inet_addr",
    "inet_ntoa",
    "htons",
    "htonl",
    "InternetOpenA",
    "InternetOpenW",
    "InternetOpenUrlA",
    "InternetOpenUrlW",
    "InternetConnectA",
    "InternetConnectW",
    "HttpOpenRequestA",
    "HttpOpenRequestW",
    "HttpSendRequestA",
    "HttpSendRequestW",
    "InternetReadFile",
    "InternetCloseHandle",
    "WinHttpOpen",
    "WinHttpConnect",
    "WinHttpOpenRequest",
    "WinHttpSendRequest",
    "WinHttpReceiveResponse",
    "WinHttpReadData",
    "WinHttpCloseHandle",
    "URLDownloadToFileA",
    "URLDownloadToFileW",
    // advapi32 / crypt32 / bcrypt / shell32 / user32
    "RegOpenKeyExA",
    "RegOpenKeyExW",
    "RegSetValueExA",
    "RegSetValueExW",
    "RegQueryValueExA",
    "RegQueryValueExW",
    "RegCreateKeyExA",
    "RegCreateKeyExW",
    "RegDeleteValueA",
    "RegCloseKey",
    "OpenProcessToken",
    "AdjustTokenPrivileges",
    "LookupPrivilegeValueA",
    "LookupPrivilegeValueW",
    "GetTokenInformation",
    "DuplicateTokenEx",
    "CreateProcessWithTokenW",
    "OpenSCManagerA",
    "OpenSCManagerW",
    "CreateServiceA",
    "CreateServiceW",
    "StartServiceA",
    "StartServiceW",
    "CryptAcquireContextA",
    "CryptAcquireContextW",
    "CryptCreateHash",
    "CryptHashData",
    "CryptDeriveKey",
    "CryptEncrypt",
    "CryptDecrypt",
    "CryptReleaseContext",
    "CryptDestroyKey",
    "CryptDestroyHash",
    "CryptStringToBinaryA",
    "CryptUnprotectData",
    "BCryptOpenAlgorithmProvider",
    "BCryptEncrypt",
    "BCryptDecrypt",
    "ShellExecuteA",
    "ShellExecuteW",
    "ShellExecuteExA",
    "ShellExecuteExW",
    "MessageBoxA",
    "MessageBoxW",
    "GetAsyncKeyState",
    "SetWindowsHookExA",
    "SetWindowsHookExW",
    "FindWindowA",
    "FindWindowW",
    "GetForegroundWindow",
    "GetWindowTextA",
    "GetUserNameA",
    "GetUserNameW",
    // POSIX / Linux / libc
    "dlopen",
    "dlsym",
    "dlclose",
    "mmap",
    "munmap",
    "mprotect",
    "fork",
    "vfork",
    "execve",
    "execvp",
    "execl",
    "system",
    "popen",
    "pclose",
    "ptrace",
    "prctl",
    "kill",
    "signal",
    "sigaction",
    "open",
    "openat",
    "read",
    "write",
    "close",
    "lseek",
    "stat",
    "fstat",
    "lstat",
    "unlink",
    "rename",
    "chmod",
    "chown",
    "mkdir",
    "rmdir",
    "opendir",
    "readdir",
    "closedir",
    "dup",
    "dup2",
    "pipe",
    "fcntl",
    "ioctl",
    "select",
    "poll",
    "epoll_create1",
    "epoll_ctl",
    "epoll_wait",
    "getpid",
    "getppid",
    "getuid",
    "geteuid",
    "setuid",
    "setgid",
    "getenv",
    "setenv",
    "malloc",
    "calloc",
    "realloc",
    "free",
    "memcpy",
    "memmove",
    "memset",
    "memcmp",
    "strlen",
    "strcmp",
    "strncmp",
    "strcpy",
    "strncpy",
    "strcat",
    "strstr",
    "strchr",
    "sprintf",
    "snprintf",
    "printf",
    "fprintf",
    "fopen",
    "fread",
    "fwrite",
    "fclose",
    "exit",
    "_exit",
    "abort",
    "pthread_create",
    "pthread_join",
    "usleep",
    "nanosleep",
    "syscall",
    "memfd_create",
];

/// Standard ROR-13 hash (ASCII bytes).
pub fn hash_ror13(name: &str) -> u32 {
    let mut h: u32 = 0;
    for b in name.bytes() {
        h = h.rotate_right(13).wrapping_add(u32::from(b));
    }
    h
}

/// Case-insensitive ROR-13 hash normalized to uppercase.
pub fn hash_ror13_upper(name: &str) -> u32 {
    let mut h: u32 = 0;
    for b in name.bytes() {
        h = h.rotate_right(13).wrapping_add(u32::from(b.to_ascii_uppercase()));
    }
    h
}

/// Case-insensitive ROR-13 hash normalized to lowercase.
pub fn hash_ror13_lower(name: &str) -> u32 {
    let mut h: u32 = 0;
    for b in name.bytes() {
        h = h.rotate_right(13).wrapping_add(u32::from(b.to_ascii_lowercase()));
    }
    h
}

/// DJB2 hash (`h = h * 33 + c`, starting from `5381`).
pub fn hash_djb2(name: &str) -> u32 {
    let mut h: u32 = 5381;
    for b in name.bytes() {
        h = h.wrapping_shl(5).wrapping_add(h).wrapping_add(u32::from(b));
    }
    h
}

/// FNV-1a 32-bit hash (offset `0x811c9dc5`, prime `0x01000193`).
pub fn hash_fnv1a_32(name: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in name.bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// SDBM hash (`h = c + (h << 6) + (h << 16) - h`).
pub fn hash_sdbm(name: &str) -> u32 {
    let mut h: u32 = 0;
    for b in name.bytes() {
        h = u32::from(b)
            .wrapping_add(h.wrapping_shl(6))
            .wrapping_add(h.wrapping_shl(16))
            .wrapping_sub(h);
    }
    h
}

/// Standard IEEE 802.3 CRC32 (polynomial `0xEDB88320`).
pub fn hash_crc32(name: &str) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for b in name.bytes() {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

type HashEntry = (&'static str /* algorithm */, &'static str /* api_name */);

fn hash_table() -> &'static FxHashMap<u32, HashEntry> {
    static TABLE: OnceLock<FxHashMap<u32, HashEntry>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut map: FxHashMap<u32, HashEntry> = FxHashMap::default();
        map.reserve(API_NAMES.len() * 7);
        for &name in API_NAMES {
            let entries: [(u32, &'static str); 7] = [
                (hash_ror13(name), "ror13"),
                (hash_ror13(name).rotate_right(13), "ror13"), // trailing-NUL Metasploit variant
                (hash_ror13_upper(name), "ror13_ci"),
                (hash_ror13_lower(name), "ror13_ci"),
                (hash_djb2(name), "djb2"),
                (hash_fnv1a_32(name), "fnv1a_32"),
                (hash_sdbm(name), "sdbm"),
            ];
            for (h, algo) in entries {
                if h >= MIN_HASH_CONST {
                    map.entry(h).or_insert((algo, name));
                }
            }
            let crc = hash_crc32(name);
            if crc >= MIN_HASH_CONST {
                map.entry(crc).or_insert(("crc32", name));
            }
        }
        map
    })
}

/// Looks up a 32-bit hash constant in the precomputed API hash table.
pub fn lookup_api_hash(hash: u32) -> Option<(&'static str, &'static str)> {
    if hash < MIN_HASH_CONST {
        return None;
    }
    hash_table().get(&hash).copied()
}

/// Scans `func` (and any directly referenced rodata u32 tables in `image`) for API hash constants.
pub fn resolve_hashes(func: &Function, image: Option<&Image>) -> Vec<ResolvedHash> {
    let mut out = Vec::new();
    let mut seen: FxHashSet<(u32, &'static str, &'static str)> = FxHashSet::default();
    let mut rodata_vas: Vec<(u64, Option<u64>)> = Vec::new();
    let mut seen_rodata: FxHashSet<u64> = FxHashSet::default();

    for block in func.blocks() {
        for inst in func.block_insts(block) {
            let data = func.inst(inst);
            if data.op != Op::Const {
                continue;
            }
            let bits = data.ty.bits();
            let imm = data.imm();
            let va = inst_va_opt(func, inst);

            // Track potential rodata/data addresses for u32 hash table scanning.
            if let Some(img) = image
                && bits == 64
                && imm >= 0x1000
                && is_readable_data(img, imm)
                && seen_rodata.insert(imm)
            {
                rodata_vas.push((imm, va));
            }

            let candidate_u32 = match bits {
                32 => Some(imm as u32),
                64 => {
                    if imm <= u64::from(u32::MAX) {
                        Some(imm as u32)
                    } else if (imm as i64) >= i64::from(i32::MIN) && (imm as i64) < 0 {
                        // Sign-extended 32-bit immediate in 64-bit x86-64 compare/arithmetic.
                        Some(imm as u32)
                    } else {
                        None
                    }
                }
                _ => None,
            };

            if let Some(h) = candidate_u32
                && let Some((algo, api)) = lookup_api_hash(h)
                && seen.insert((h, algo, api))
            {
                out.push(ResolvedHash {
                    inst_va: va,
                    hash_hex: format!("0x{h:08x}"),
                    algorithm: algo.to_string(),
                    api_name: api.to_string(),
                });
            }
        }
    }

    // Also inspect referenced rodata u32 tables (or directly loaded u32 constants).
    if let Some(img) = image {
        // Direct `Load(Const(va))` of 32-bit values.
        for block in func.blocks() {
            for inst in func.block_insts(block) {
                if func.op(inst) == Op::Load && func.ty(inst).bits() == 32 {
                    let addr = func.args(inst)[0];
                    if func.op(addr) == Op::Const {
                        let ptr = func.inst(addr).imm();
                        if is_readable_data(img, ptr)
                            && let Some(word) = img.read_u32(ptr)
                            && let Some((algo, api)) = lookup_api_hash(word)
                            && seen.insert((word, algo, api))
                        {
                            out.push(ResolvedHash {
                                inst_va: inst_va_opt(func, inst),
                                hash_hex: format!("0x{word:08x}"),
                                algorithm: algo.to_string(),
                                api_name: api.to_string(),
                            });
                        }
                    }
                }
            }
        }

        // Small u32 hash tables in rodata (require >= 2 hash matches to avoid random noise).
        for (table_va, ref_va) in rodata_vas {
            let bytes = match img.bytes_at(table_va, 64 * 4) {
                Bytes::Mapped(s) | Bytes::MappedThenZero(s) => s,
                _ => match img.bytes_from(table_va) {
                    Some(s) => &s[..s.len().min(64 * 4)],
                    None => continue,
                },
            };
            let mut hits: Vec<(u32, &'static str, &'static str)> = Vec::new();
            for chunk in bytes.chunks_exact(4) {
                let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if word == 0 {
                    break;
                }
                if let Some((algo, api)) = lookup_api_hash(word) {
                    hits.push((word, algo, api));
                }
            }
            if hits.len() >= 2 {
                for (h, algo, api) in hits {
                    if seen.insert((h, algo, api)) {
                        out.push(ResolvedHash {
                            inst_va: ref_va,
                            hash_hex: format!("0x{h:08x}"),
                            algorithm: algo.to_string(),
                            api_name: api.to_string(),
                        });
                    }
                }
            }
        }
    }

    out
}

fn is_readable_data(image: &Image, va: u64) -> bool {
    if let Some(sec) = image.section_at(va) {
        return matches!(sec.kind, SectionKind::ReadOnlyData | SectionKind::Data) && sec.perm.readable();
    }
    image
        .mapping_at(va)
        .is_some_and(|m| m.perm.readable() && !m.perm.executable())
}
