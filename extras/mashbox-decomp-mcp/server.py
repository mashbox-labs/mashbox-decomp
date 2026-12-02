#!/usr/bin/env python3
"""Ultra-lean 7-tool multi-binary stdio MCP facade for mashbox-decomp (Python 3 stdlib only).

Manages an LRU pool of resident `fast-decomp serve` / `mashbox-decomp serve` workers
(default up to 3 binaries simultaneously) so switching between drivers/libs or diffing
two binaries is instant. Supports MCP protocol revisions 2024-11-05 through 2026-07-28.
"""

from __future__ import annotations

import atexit
import ctypes
import difflib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

SERVER_NAME = "mashbox-decomp-mcp"
SERVER_VERSION = "0.2.0"
MODERN_PROTOCOL = "2026-07-28"
LEGACY_PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
ALL_PROTOCOLS = (MODERN_PROTOCOL, *LEGACY_PROTOCOLS)
VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"
SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"

HEX_ADDR_RE = re.compile(r"^0[xX][0-9a-fA-F]+$")
PR_SET_PDEATHSIG = 1
DEFAULT_MAX_WORKERS = 3

DRIVER_HINTS_RE = re.compile(
    r"(\.(ko|sys|kext|efi)$|(nvidia|nvrm|nvuvm|amdgpu|radeon|i915|xe|drm|cuda|ane|fpga|pci|gpu|driver))",
    re.IGNORECASE,
)

INSTRUCTIONS = (
    "mashbox-decomp: 7-tool multi-binary decompiler MCP (LRU pool of resident workers). "
    "Workflow: md_open(path) -> md_query('hot_trees'|'functions'|'strings'|'xrefs'|'call_path'|'defs') "
    "or md_hw('hw_scan'|'search_const') -> md_decompile(target, depth=0..3) -> "
    "md_annotate('project_init'|'import_defs'|'rename'|'sig'|'types'|'comment'|'changes_since') -> md_diff."
)

# Compact 7-tool schema kept well under ~1,100 tokens total.
TOOLS: list[dict[str, Any]] = [
    {
        "name": "md_open",
        "description": "Open/switch binary in LRU pool (3 resident); returns info & driver hint.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "ELF/PE/Mach-O/.ko/.sys path."},
                "project": {"type": "string", "description": "Optional .fdproj dir."},
                "jobs": {"type": "integer"},
            },
            "required": ["path"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "md_decompile",
        "description": "Decompile func (depth=0) with facts & reg defs, or hot call tree (depth>=1).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Name or 0x addr."},
                "path": {"type": "string"},
                "addresses": {"type": "boolean"},
                "max_bytes": {"type": "integer"},
                "offset": {"type": "integer"},
                "depth": {"type": "integer", "description": "0=single; >=1=decompile_tree."},
                "direction": {"type": "string", "enum": ["callees", "callers", "both"]},
                "max_functions": {"type": "integer"},
                "rank_by": {"type": "string", "enum": ["activity", "bfs"]},
            },
            "required": ["target"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "md_disasm",
        "description": "Disassemble function window by name or 0x addr.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string"},
                "path": {"type": "string"},
                "max_bytes": {"type": "integer"},
                "offset": {"type": "integer"},
            },
            "required": ["target"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "md_query",
        "description": "Query index, xrefs, call graph, defs, hot_trees & call_path ('A->B').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "info",
                        "functions",
                        "strings",
                        "xrefs",
                        "callers",
                        "callees",
                        "common_refs",
                        "globals",
                        "classes",
                        "vtables",
                        "class",
                        "defs",
                        "hot_trees",
                        "call_path",
                    ],
                },
                "query": {"type": "string", "description": "Filter, name/0x, str:/global:/class:, or A->B."},
                "limit": {"type": "integer"},
                "cursor": {"type": "string"},
                "depth": {"type": "integer"},
                "refs": {"type": "array", "items": {"type": "object"}},
                "to": {"type": "string"},
                "decompile": {"type": "boolean"},
                "path": {"type": "string"},
            },
            "required": ["action"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "md_hw",
        "description": "Hardware/driver RE: MMIO/PCI scan, constants, byte pattern, read_mem, GPU containers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["hw_scan", "search_const", "search_bytes", "read_mem", "inspect_container"],
                },
                "query": {"type": "string"},
                "value": {"type": ["string", "integer"]},
                "min_val": {"type": ["string", "integer"]},
                "max_val": {"type": ["string", "integer"]},
                "address": {"type": ["string", "integer"]},
                "length": {"type": "integer"},
                "fmt": {"type": "string", "enum": ["hex", "u8", "u16", "u32", "u64", "ptrs", "ascii", "utf16"]},
                "limit": {"type": "integer"},
                "path": {"type": "string"},
            },
            "required": ["action"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "md_annotate",
        "description": "Persist project: init, rename, sig, C types, C #define headers, comments, changes_since.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "project_init",
                        "rename",
                        "sig",
                        "types",
                        "import_defs",
                        "comment",
                        "changes_since",
                        "project_status",
                    ],
                },
                "target": {"type": "string"},
                "name": {"type": "string"},
                "sig": {"type": "string"},
                "decl": {"type": "string"},
                "comment": {"type": "string"},
                "header_path": {"type": "string"},
                "header_text": {"type": "string"},
                "prefix": {"type": "string"},
                "since_token": {"type": "integer"},
                "path": {"type": "string"},
            },
            "required": ["action"],
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "md_diff",
        "description": "Two-binary structural or per-function pseudocode diff via LRU pool.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path_a": {"type": "string"},
                "path_b": {"type": "string"},
                "function": {"type": "string"},
                "only_changed": {"type": "boolean"},
                "limit": {"type": "integer"},
            },
            "required": ["path_a", "path_b"],
        },
        "annotations": {"readOnlyHint": True},
    },
]


def _set_pdeathsig() -> None:
    """Ensure the Linux kernel kills child workers if this MCP process exits."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    except Exception:
        pass


def _find_binary() -> str:
    env_candidates = [
        os.environ.get("MASHBOX_DECOMP_BIN", "").strip(),
        os.environ.get("FAST_DECOMP_BIN", "").strip(),
    ]
    here = Path(__file__).resolve().parent
    candidates = [
        *env_candidates,
        str(here / "mashbox-decomp"),
        str(here / "fast-decomp"),
        str(here.parent.parent / "target" / "release" / "mashbox-decomp"),
        str(here.parent.parent / "target" / "release" / "fast-decomp"),
        str(Path.home() / ".local" / "bin" / "mashbox-decomp"),
        str(Path.home() / ".local" / "bin" / "fast-decomp"),
        shutil.which("mashbox-decomp") or "",
        shutil.which("fast-decomp") or "",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError(
        "mashbox-decomp/fast-decomp binary not found; set MASHBOX_DECOMP_BIN or FAST_DECOMP_BIN"
    )


def _is_hex_addr(s: str) -> bool:
    return bool(HEX_ADDR_RE.match(s.strip()))


def _target_selector(target: str) -> dict[str, Any]:
    t = target.strip()
    if not t:
        raise ValueError("target must be a non-empty function name or 0x address")
    return {"address": t} if _is_hex_addr(t) else {"function": t}


class WorkerOpError(RuntimeError):
    def __init__(self, code: str, message: str, candidates: list[Any] | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.candidates = candidates or []


class ServeWorker:
    """Single resident `fast-decomp serve` subprocess."""

    def __init__(self, binary_path: str, project_dir: str | None, jobs: int) -> None:
        self.binary_path = binary_path
        self.project_dir = project_dir
        self.jobs = jobs
        st = os.stat(binary_path)
        self.binary_sig = (st.st_mtime_ns, st.st_size)
        self.req_id = 0
        self.cached_info: dict[str, Any] | None = None
        self.supported_ops: set[str] | None = None
        self.last_token: int = 0

        fd_bin = _find_binary()
        cmd = [fd_bin, "serve", binary_path, "--jobs", str(jobs)]
        if project_dir:
            cmd.extend(["--project", project_dir])
        self.proc: subprocess.Popen[str] | None = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            preexec_fn=_set_pdeathsig,
        )
        try:
            self.cached_info = self.call("info")
        except Exception:
            self.close()
            raise

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def matches_disk(self) -> bool:
        try:
            st = os.stat(self.binary_path)
            return (st.st_mtime_ns, st.st_size) == self.binary_sig
        except OSError:
            return False

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        except Exception:
            pass
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream and not stream.closed:
                    stream.close()
            except Exception:
                pass

    def call(self, op: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.alive() or self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError(f"worker for {self.binary_path} is not running")
        self.req_id += 1
        req: dict[str, Any] = {"id": self.req_id, "op": op}
        if params:
            req.update(params)
        try:
            self.proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except BrokenPipeError as exc:
            tail = self._drain_stderr()
            self.close()
            raise RuntimeError(f"worker exited unexpectedly: {tail or exc}") from exc
        if not line:
            tail = self._drain_stderr()
            rc = self.proc.poll()
            self.close()
            raise RuntimeError(f"worker closed (exit={rc}): {tail or 'no output'}")
        resp = json.loads(line)
        if "token" in resp and isinstance(resp["token"], int):
            self.last_token = resp["token"]
        if not resp.get("ok"):
            err = resp.get("error") or {}
            msg = err.get("message") or json.dumps(err)
            code = err.get("code") or "error"
            cands = err.get("candidates") or []
            if cands:
                sample = ", ".join(
                    f"{c.get('name') or c.get('c_name') or '?'}@{c.get('address', '?')}"
                    if isinstance(c, dict)
                    else str(c)
                    for c in cands[:8]
                )
                msg = f"{msg} (candidates: {sample})"
            raise WorkerOpError(code, msg, cands)
        return resp["result"]

    def list_ops(self) -> list[str]:
        if self.supported_ops is None:
            try:
                h = self.call("help")
                self.supported_ops = {o["op"] for o in h.get("ops", []) if isinstance(o, dict) and "op" in o}
            except Exception:
                self.supported_ops = set()
        return sorted(self.supported_ops)

    def _drain_stderr(self) -> str:
        if self.proc is None or self.proc.stderr is None:
            return ""
        try:
            self.proc.wait(timeout=0.5)
        except Exception:
            pass
        try:
            return self.proc.stderr.read(4096).strip()
        except Exception:
            return ""


class WorkerPool:
    """LRU pool of up to `max_workers` resident `serve` processes."""

    def __init__(self, max_workers: int | None = None) -> None:
        env_max = os.environ.get("MASHBOX_DECOMP_MAX_WORKERS", "").strip()
        raw = max_workers if max_workers is not None else (int(env_max) if env_max.isdigit() else DEFAULT_MAX_WORKERS)
        self.max_workers = max(1, min(8, raw))
        self.default_jobs = max(1, min(64, int(os.environ.get("FAST_DECOMP_JOBS", "8"))))
        self._workers: OrderedDict[tuple[str, str | None], ServeWorker] = OrderedDict()
        self._active_key: tuple[str, str | None] | None = None

    def close_all(self) -> None:
        for worker in list(self._workers.values()):
            worker.close()
        self._workers.clear()
        self._active_key = None

    def open_paths(self) -> list[str]:
        return [k[0] for k in self._workers.keys()]

    def open(self, path: str, project: str | None = None, jobs: int | None = None) -> tuple[ServeWorker, bool]:
        resolved = os.path.realpath(os.path.expanduser(path.strip()))
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"binary not found: {path} (check the path and pass an existing file)")
        resolved_proj: str | None = None
        if project is not None and project.strip():
            resolved_proj = os.path.realpath(os.path.expanduser(project.strip()))
            if not os.path.isfile(os.path.join(resolved_proj, "project.toml")):
                raise ValueError(
                    f"project dir `{project}` has no project.toml yet; omit `project` to use "
                    f"default `{resolved}.fdproj` and call md_annotate(action='project_init')"
                )
        j = max(1, min(64, int(jobs if jobs is not None else self.default_jobs)))
        key = (resolved, resolved_proj)

        existing = self._workers.get(key)
        if existing is not None:
            if existing.alive() and existing.matches_disk() and (jobs is None or existing.jobs == j):
                self._workers.move_to_end(key)
                self._active_key = key
                return existing, True
            existing.close()
            del self._workers[key]

        while len(self._workers) >= self.max_workers:
            evicted_key, evicted = self._workers.popitem(last=False)
            evicted.close()
            if self._active_key == evicted_key:
                self._active_key = None

        worker = ServeWorker(resolved, resolved_proj, j)
        self._workers[key] = worker
        self._active_key = key
        return worker, False

    def get(self, path: str | None = None) -> ServeWorker:
        if path is not None and path.strip():
            worker, _ = self.open(path)
            return worker
        if self._active_key is not None and self._active_key in self._workers:
            w = self._workers[self._active_key]
            if w.alive():
                self._workers.move_to_end(self._active_key)
                return w
            w.close()
            del self._workers[self._active_key]
            self._active_key = None
        if self._workers:
            last_key = next(reversed(self._workers))
            w = self._workers[last_key]
            if w.alive():
                self._active_key = last_key
                return w
        raise RuntimeError(
            "no binary is open; call md_open(path='/path/to/binary') first or pass path='...'"
        )


def _driver_hint(path: str, info: dict[str, Any]) -> str | None:
    fmt = str(info.get("format", ""))
    if DRIVER_HINTS_RE.search(path) or "Relocatable" in fmt or "Driver" in fmt:
        return (
            "Driver/hardware binary: try md_hw(action='hw_scan'), md_query(action='hot_trees'), "
            "or md_annotate(action='import_defs', header_path='...') for inline register names."
        )
    if "MachO" in fmt or "AArch64" in fmt:
        return (
            "Mach-O/AArch64 binary: try md_query(action='hot_trees') then "
            "md_decompile(target=..., depth=3) for multi-layer call trees."
        )
    return None


def _format_decompile_response(res: dict[str, Any], target: str, token: int) -> str:
    parts: list[str] = []
    meta_bits: list[str] = []
    name = res.get("name") or target
    addr = res.get("address") or ""
    state = res.get("state") or ""
    if addr:
        meta_bits.append(f"{name} @ {addr} [{state}] token={token}")
    sig = res.get("signature")
    if isinstance(sig, dict):
        ret = sig.get("result")
        params = sig.get("params") or []
        p_str = ", ".join(
            f"{p.get('type') or '?'} {p.get('name') or p.get('location') or '?'}"
            for p in params
            if isinstance(p, dict)
        )
        meta_bits.append(f"sig: {ret} ({p_str})")
    callers = res.get("callers")
    callees = res.get("callees")
    if isinstance(callers, list) or isinstance(callees, list):
        c_in = [f"{c.get('name', '?')}@{c.get('address', '?')}" for c in (callers or [])[:6] if isinstance(c, dict)]
        c_out = [f"{c.get('name', '?')}@{c.get('address', '?')}" for c in (callees or [])[:8] if isinstance(c, dict)]
        if c_in:
            more = f" (+{len(callers) - 6})" if callers and len(callers) > 6 else ""
            meta_bits.append(f"callers({len(callers)}): {', '.join(c_in)}{more}")
        if c_out:
            more = f" (+{len(callees) - 8})" if callees and len(callees) > 8 else ""
            meta_bits.append(f"callees({len(callees)}): {', '.join(c_out)}{more}")
    strings = res.get("strings")
    if isinstance(strings, list) and strings:
        s_preview = ", ".join(json.dumps(s.get("text", "")[:48]) for s in strings[:5] if isinstance(s, dict))
        more = f" (+{len(strings) - 5})" if len(strings) > 5 else ""
        meta_bits.append(f"strings({len(strings)}): {s_preview}{more}")
    if meta_bits:
        parts.append("/* " + " | ".join(meta_bits) + " */")

    text = res.get("text", "")
    parts.append(text)
    if res.get("truncated"):
        nxt = res.get("next_offset")
        total = res.get("text_bytes")
        parts.append(
            f"\n/* [truncated at offset={nxt}/{total}; call md_decompile(target={json.dumps(target)}, offset={nxt})] */\n"
        )
    return "\n".join(parts)


def _unsupported_op_notice(worker: ServeWorker, op: str, extra_hint: str = "") -> str:
    payload: dict[str, Any] = {
        "available": False,
        "op": op,
        "message": f"Operation `{op}` is not compiled into this mashbox-decomp binary yet.",
        "supported_ops": worker.list_ops(),
    }
    if extra_hint:
        payload["hint"] = extra_hint
    return json.dumps(payload, indent=2)


def _resolve_func_address(worker: ServeWorker, target: str) -> str:
    t = target.strip()
    if _is_hex_addr(t):
        return t
    res = worker.call("decompile", {"function": t, "facts": False, "max_bytes": 256})
    addr = res.get("address")
    if not isinstance(addr, str) or not addr:
        raise ValueError(f"could not resolve address for function `{target}`")
    return addr


def _handle_open(pool: WorkerPool, args: dict[str, Any]) -> str:
    path = args.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("md_open requires non-empty string `path` (e.g. md_open(path='/path/to/bin'))")
    project = args.get("project")
    if project is not None and not isinstance(project, str):
        raise ValueError("`project` must be a string path to a .fdproj directory")
    jobs = args.get("jobs")
    worker, reused = pool.open(path, project=project, jobs=jobs)
    info = worker.call("info") if not reused or worker.cached_info is None else worker.cached_info
    worker.cached_info = info
    out: dict[str, Any] = {
        "reused": reused,
        "path": worker.binary_path,
        "pool": pool.open_paths(),
        "info": info,
    }
    hint = _driver_hint(worker.binary_path, info)
    if hint:
        out["driver_hint"] = hint
    return json.dumps(out, indent=2)


def _handle_decompile(pool: WorkerPool, args: dict[str, Any]) -> str:
    target = args.get("target")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("md_decompile requires non-empty `target` (function name or 0x address)")
    worker = pool.get(args.get("path"))
    depth = int(args.get("depth", 0))
    max_bytes = max(256, min(2_000_000, int(args.get("max_bytes", 40000))))

    if depth >= 1:
        params = _target_selector(target)
        params["depth"] = max(1, min(5, depth))
        params["direction"] = str(args.get("direction", "callees"))
        params["max_functions"] = max(1, min(40, int(args.get("max_functions", 12))))
        params["max_bytes"] = max_bytes
        rank_by = str(args.get("rank_by", "activity"))
        params["rank_by"] = rank_by if rank_by in ("activity", "bfs") else "activity"
        params["skip_library"] = True
        try:
            res = worker.call("decompile_tree", params)
            tree_ascii = res.get("tree") if isinstance(res.get("tree"), str) else ""
            body = res.get("text") if isinstance(res.get("text"), str) else ""
            if tree_ascii or body:
                header = (
                    f"/* decompile_tree root={res.get('root', {}).get('name', target)} "
                    f"depth={res.get('depth')} reachable={res.get('reachable_total')} "
                    f"decompiled={res.get('decompiled_count')} */\n"
                )
                out = header
                if tree_ascii:
                    out += tree_ascii.rstrip() + "\n\n"
                out += body
                if res.get("truncated"):
                    out += "\n/* [decompile_tree truncated; narrow depth/max_functions or call md_decompile on a child] */\n"
                return out
            return json.dumps(res, indent=2)
        except WorkerOpError as err:
            if err.code == "unknown-op":
                return _unsupported_op_notice(
                    worker,
                    "decompile_tree",
                    "Fallback: call md_decompile(target=..., depth=0) and md_query(action='callees', query=..., depth=2).",
                )
            raise

    params = _target_selector(target)
    params["facts"] = True
    params["addresses"] = bool(args.get("addresses", False))
    params["max_bytes"] = max_bytes
    if args.get("offset"):
        params["offset"] = max(0, int(args["offset"]))
    res = worker.call("decompile", params)
    return _format_decompile_response(res, target.strip(), worker.last_token)


def _handle_disasm(pool: WorkerPool, args: dict[str, Any]) -> str:
    target = args.get("target")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("md_disasm requires non-empty `target` (function name or 0x address)")
    worker = pool.get(args.get("path"))
    params = _target_selector(target)
    params["max_bytes"] = max(256, min(2_000_000, int(args.get("max_bytes", 30000))))
    if args.get("offset"):
        params["offset"] = max(0, int(args["offset"]))
    res = worker.call("disasm", params)
    text = res.get("text", "")
    if res.get("truncated"):
        nxt = res.get("next_offset")
        text += f"\n; [truncated at offset={nxt}; call md_disasm(target={json.dumps(target.strip())}, offset={nxt})]\n"
    return text


def _handle_query(pool: WorkerPool, args: dict[str, Any]) -> str:
    action = args.get("action")
    if not isinstance(action, str):
        raise ValueError("md_query requires string `action`")
    query = str(args.get("query") or "").strip()
    limit = max(1, min(500, int(args.get("limit", 30))))
    cursor = args.get("cursor")
    depth = max(1, min(8, int(args.get("depth", 1))))
    worker = pool.get(args.get("path"))

    def _with_paging(p: dict[str, Any]) -> dict[str, Any]:
        p["limit"] = limit
        if isinstance(cursor, str) and cursor.strip():
            p["cursor"] = cursor.strip()
        return p

    if action == "info":
        res = worker.call("info")
        worker.cached_info = res
        return json.dumps({"path": worker.binary_path, "pool": pool.open_paths(), "info": res}, indent=2)

    if action == "functions":
        p: dict[str, Any] = _with_paging({})
        if query:
            if query.startswith("re:") or query.startswith("regex:"):
                p["regex"] = query.split(":", 1)[1].strip()
            elif query.startswith("class:"):
                p["class"] = query.split(":", 1)[1].strip()
            elif query.startswith("flag:"):
                p["flag"] = query.split(":", 1)[1].strip()
            elif query.startswith("source:"):
                p["source"] = query.split(":", 1)[1].strip()
            else:
                p["name"] = query
        return json.dumps(worker.call("functions", p), indent=2)

    if action == "strings":
        p = _with_paging({})
        if query:
            if query.startswith("re:") or query.startswith("regex:"):
                p["regex"] = query.split(":", 1)[1].strip()
            else:
                p["grep"] = query
        return json.dumps(worker.call("strings", p), indent=2)

    if action in ("globals", "classes"):
        p = _with_paging({})
        if query:
            p["name"] = query
        return json.dumps(worker.call(action, p), indent=2)

    if action == "vtables":
        p = _with_paging({})
        if query:
            p["class"] = query
        return json.dumps(worker.call("vtables", p), indent=2)

    if action == "class":
        if not query:
            raise ValueError("action='class' requires `query` (exact class name or numeric class id)")
        p = {"id": int(query)} if query.isdigit() else {"name": query}
        return json.dumps(worker.call("class", p), indent=2)

    if action in ("callers", "callees"):
        if not query:
            raise ValueError(f"action='{action}' requires `query` (function name or 0x address)")
        p = _target_selector(query)
        p["depth"] = depth
        p["limit"] = limit
        return json.dumps(worker.call(action, p), indent=2)

    if action == "common_refs":
        refs = args.get("refs")
        if not isinstance(refs, list) or len(refs) < 2:
            raise ValueError(
                "action='common_refs' requires `refs` array of 2..8 objects, e.g. "
                "[{\"string\":\"error\"},{\"function\":\"ioctl\"}]"
            )
        p = _with_paging({"refs": refs})
        return json.dumps(worker.call("common_refs", p), indent=2)

    if action == "defs":
        p = _with_paging({})
        if query:
            if _is_hex_addr(query) or query.isdigit():
                p["value"] = query
            elif query.lower().startswith("group:"):
                p["group"] = query.split(":", 1)[1].strip()
            else:
                p["name"] = query
        return json.dumps(worker.call("defs", p), indent=2)

    if action == "hot_trees":
        p = {
            "depth": max(1, min(5, int(args.get("depth", 3)))),
            "limit": max(1, min(100, limit)),
        }
        if query in ("all", "entry", "hub"):
            p["role"] = query
        try:
            return json.dumps(worker.call("hot_trees", p), indent=2)
        except WorkerOpError as err:
            if err.code == "unknown-op":
                return _unsupported_op_notice(
                    worker,
                    "hot_trees",
                    "Fallback: use md_query(action='functions', limit=30) to inspect top functions.",
                )
            raise

    if action == "call_path":
        src = query
        dst = str(args.get("to") or "").strip()
        if "->" in src and not dst:
            left, right = src.split("->", 1)
            src, dst = left.strip(), right.strip()
        if not src or not dst:
            raise ValueError(
                "action='call_path' requires source and destination: pass query='funcA->funcB' "
                "or query='funcA', to='funcB'"
            )
        p = {
            "from": src,
            "to": dst,
            "max_depth": max(1, min(16, int(args.get("depth", 8)))),
            "decompile": bool(args.get("decompile", False)),
        }
        try:
            return json.dumps(worker.call("call_path", p), indent=2)
        except WorkerOpError as err:
            if err.code == "unknown-op":
                return _unsupported_op_notice(
                    worker,
                    "call_path",
                    "Fallback: use md_query(action='callees', query=from, depth=4) and md_query(action='callers', query=to, depth=4).",
                )
            raise

    if action == "xrefs":
        if not query:
            raise ValueError("action='xrefs' requires `query` (function, 0x addr, str:, class:, or global:)")
        if _is_hex_addr(query):
            return json.dumps(worker.call("xrefs", _with_paging({"address": query})), indent=2)
        for prefix, key in (("str:", "string"), ("string:", "string"), ("class:", "class"), ("global:", "global")):
            if query.lower().startswith(prefix):
                return json.dumps(
                    worker.call("xrefs", _with_paging({key: query[len(prefix):].strip()})),
                    indent=2,
                )
        try:
            return json.dumps(worker.call("xrefs", _with_paging({"function": query})), indent=2)
        except WorkerOpError as err:
            if err.code != "not-found":
                raise
            for fallback_key in ("global", "string"):
                try:
                    return json.dumps(worker.call("xrefs", _with_paging({fallback_key: query})), indent=2)
                except WorkerOpError:
                    continue
            raise

    raise ValueError(f"unsupported md_query action: `{action}`")


def _handle_hw(pool: WorkerPool, args: dict[str, Any]) -> str:
    action = args.get("action")
    if not isinstance(action, str):
        raise ValueError("md_hw requires string `action`")
    limit = max(1, min(500, int(args.get("limit", 30))))
    query = str(args.get("query") or "").strip()

    # inspect_container works on both open executables and standalone GPU/VBIOS/firmware files.
    if action == "inspect_container":
        target_path = args.get("path")
        extract_dir: str | None = None
        if query.lower().startswith("extract:"):
            extract_dir = query.split(":", 1)[1].strip()
        elif query and not target_path:
            target_path = query

        # If target_path is a standalone container (.rom/.vbios/.fatbin/.cubin/.hsaco) or no worker
        # is open, run `container --json` directly so raw firmware images don't need `serve`.
        if isinstance(target_path, str) and target_path.strip():
            resolved = os.path.realpath(os.path.expanduser(target_path.strip()))
            if not os.path.isfile(resolved):
                raise FileNotFoundError(f"container file not found: {target_path}")
            cmd = [_find_binary(), "container", resolved, "--json"]
            if extract_dir:
                cmd.extend(["--extract", extract_dir])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0)
            if proc.returncode != 0:
                raise RuntimeError((proc.stderr or proc.stdout).strip() or f"container exit {proc.returncode}")
            return proc.stdout.strip()

        worker = pool.get(None)
        p_cont: dict[str, Any] = {}
        if extract_dir:
            p_cont["extract_dir"] = extract_dir
        try:
            return json.dumps(worker.call("inspect_container", p_cont), indent=2)
        except WorkerOpError as err:
            if err.code == "unknown-op":
                return _unsupported_op_notice(
                    worker,
                    action,
                    "Upgrade to a mashbox-decomp build with container inspection enabled.",
                )
            raise

    worker = pool.get(args.get("path"))
    params: dict[str, Any] = {}
    if action == "hw_scan":
        params["limit"] = max(1, min(200, limit))
    elif action == "search_const":
        params["limit"] = limit
        if args.get("value") is not None:
            params["value"] = args["value"]
        if args.get("min_val") is not None:
            params["min"] = args["min_val"]
        if args.get("max_val") is not None:
            params["max"] = args["max_val"]
        if query:
            if query.lower().startswith("kind:"):
                params["kind"] = query.split(":", 1)[1].strip()
            elif "value" not in params and "min" not in params and (_is_hex_addr(query) or query.isdigit()):
                params["value"] = query
            else:
                params["name"] = query
        if not any(k in params for k in ("value", "min", "max")):
            raise ValueError("search_const requires `value` or `min_val`/`max_val` (e.g. value='0x10200c')")
    elif action == "search_bytes":
        if not query:
            raise ValueError("search_bytes requires hex pattern in `query` (e.g. query='48 8b ?? 00')")
        params["pattern"] = query
        params["limit"] = limit
    elif action == "read_mem":
        addr = args.get("address") if args.get("address") is not None else (query or None)
        if addr is None:
            raise ValueError("read_mem requires `address` (e.g. address='0x401000')")
        params["address"] = addr
        params["length"] = max(1, min(4096, int(args.get("length", 64))))
        fmt = str(args.get("fmt", "hex"))
        params["format"] = "hex" if fmt == "hexdump" else fmt
    else:
        raise ValueError(f"unsupported md_hw action: `{action}`")

    try:
        return json.dumps(worker.call(action, params), indent=2)
    except WorkerOpError as err:
        if err.code == "unknown-op":
            return _unsupported_op_notice(
                worker,
                action,
                "Upgrade to a mashbox-decomp build with hardware/container RE ops enabled.",
            )
        raise


def _handle_annotate(pool: WorkerPool, args: dict[str, Any]) -> str:
    action = args.get("action")
    if not isinstance(action, str):
        raise ValueError("md_annotate requires string `action`")
    worker = pool.get(args.get("path"))

    if action == "project_init":
        return json.dumps(worker.call("project_init"), indent=2)

    if action == "project_status":
        return json.dumps(worker.call("project_status"), indent=2)

    if action == "changes_since":
        tok = args.get("since_token")
        if tok is None:
            raise ValueError("changes_since requires integer `since_token` from an earlier response")
        return json.dumps(worker.call("changes_since", {"token": int(tok)}), indent=2)

    if action == "types":
        decl = args.get("decl")
        if not isinstance(decl, str) or not decl.strip():
            raise ValueError("action='types' requires C declaration in `decl` (e.g. 'struct Dev { uint32_t id; };')")
        return json.dumps(worker.call("annotate", {"types": decl}), indent=2)

    if action == "import_defs":
        header_path = args.get("header_path")
        header_text = args.get("header_text")
        if not header_path and not header_text:
            raise ValueError(
                "action='import_defs' requires `header_path` (path to .h file or dir) or `header_text` (inline #defines)"
            )
        p: dict[str, Any] = {}
        if isinstance(header_path, str) and header_path.strip():
            hp = os.path.expanduser(header_path.strip())
            if os.path.isdir(hp):
                p["dir"] = hp
            else:
                p["header_path"] = hp
        elif isinstance(header_text, str) and header_text.strip():
            p["header_text"] = header_text
        if isinstance(args.get("prefix"), str) and args["prefix"].strip():
            p["prefix"] = args["prefix"].strip()
        if isinstance(args.get("name"), str) and args["name"].strip():
            p["group"] = args["name"].strip()
        return json.dumps(worker.call("import_defs", p), indent=2)

    if action == "rename":
        target = args.get("target")
        new_name = args.get("name")
        if not isinstance(target, str) or not target.strip() or not isinstance(new_name, str) or not new_name.strip():
            raise ValueError("action='rename' requires `target` (func name/0x or 'global:0x..') and `name`")
        t = target.strip()
        if t.lower().startswith("global:"):
            rec = {"global": t.split(":", 1)[1].strip(), "name": new_name.strip()}
        else:
            rec = {"func": _resolve_func_address(worker, t), "name": new_name.strip()}
        return json.dumps(worker.call("annotate", {"record": rec}), indent=2)

    if action == "sig":
        target = args.get("target")
        sig = args.get("sig")
        if not isinstance(target, str) or not target.strip() or not isinstance(sig, str) or not sig.strip():
            raise ValueError("action='sig' requires `target` (func name/0x) and `sig` (C prototype)")
        rec = {"func": _resolve_func_address(worker, target), "sig": sig.strip()}
        return json.dumps(worker.call("annotate", {"record": rec}), indent=2)

    if action == "comment":
        target = args.get("target")
        comment = args.get("comment")
        if not isinstance(target, str) or not target.strip() or not isinstance(comment, str) or not comment.strip():
            raise ValueError("action='comment' requires `target` (func name/0x, 'line:0x..', or 'global:0x..') and `comment`")
        t = target.strip()
        if t.lower().startswith("line:"):
            rec = {"line": t.split(":", 1)[1].strip(), "comment": comment}
        elif t.lower().startswith("global:"):
            rec = {"global": t.split(":", 1)[1].strip(), "comment": comment}
        else:
            rec = {"func": _resolve_func_address(worker, t), "comment": comment}
        return json.dumps(worker.call("annotate", {"record": rec}), indent=2)

    raise ValueError(f"unsupported md_annotate action: `{action}`")


def _all_functions(worker: ServeWorker) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        p: dict[str, Any] = {"limit": 5000}
        if cursor is not None:
            p["cursor"] = cursor
        page = worker.call("functions", p)
        rows.extend(page.get("functions") or [])
        cursor = page.get("next")
        if not cursor or len(rows) >= 200_000:
            break
    return rows


def _handle_diff(pool: WorkerPool, args: dict[str, Any]) -> str:
    path_a = args.get("path_a")
    path_b = args.get("path_b")
    if not isinstance(path_a, str) or not path_a.strip() or not isinstance(path_b, str) or not path_b.strip():
        raise ValueError("md_diff requires both `path_a` and `path_b`")
    only_changed = bool(args.get("only_changed", True))
    limit = max(1, min(500, int(args.get("limit", 50))))
    func = args.get("function")

    resolved_b = os.path.realpath(os.path.expanduser(path_b.strip()))
    if not os.path.isfile(resolved_b):
        raise FileNotFoundError(f"binary not found: {path_b}")
    wa, _ = pool.open(path_a)

    # Prefer native semantic `diff` op (fd-diff: constants, MMIO, strings, callees & C diff).
    native_params: dict[str, Any] = {"other": resolved_b, "only_changed": only_changed, "limit": limit}
    if isinstance(func, str) and func.strip():
        native_params["function"] = func.strip()
    try:
        res = wa.call("diff", native_params)
        if isinstance(func, str) and func.strip() and isinstance(res.get("text"), str):
            meta = (
                f"/* diff {res.get('name_a') or func}@{res.get('address_a')} vs "
                f"{res.get('name_b') or func}@{res.get('address_b')} "
                f"status={res.get('status')} +{res.get('added_lines', 0)}/-{res.get('removed_lines', 0)} */\n"
            )
            body = res["text"]
            return meta + (body if body else "/* identical decompilation */\n")
        return json.dumps(res, indent=2)
    except WorkerOpError as err:
        if err.code != "unknown-op":
            raise

    # Fallback when running against an older binary without native `diff`.
    wb, _ = pool.open(path_b)
    if isinstance(func, str) and func.strip():
        target = func.strip()
        da = wa.call("decompile", {**_target_selector(target), "facts": False, "max_bytes": 200000})
        db = wb.call("decompile", {**_target_selector(target), "facts": False, "max_bytes": 200000})
        ta = da.get("text", "").splitlines(keepends=True)
        tb = db.get("text", "").splitlines(keepends=True)
        udiff = "".join(
            difflib.unified_diff(
                ta,
                tb,
                fromfile=f"{os.path.basename(wa.binary_path)}:{da.get('name', target)}@{da.get('address', '')}",
                tofile=f"{os.path.basename(wb.binary_path)}:{db.get('name', target)}@{db.get('address', '')}",
                n=3,
            )
        )
        if not udiff:
            return f"/* identical decompilation for {target} ({da.get('address')} vs {db.get('address')}) */\n"
        return udiff

    fa = _all_functions(wa)
    fb = _all_functions(wb)
    key_of = lambda row: row.get("demangled") or row.get("name") or row.get("address")
    map_a = {key_of(r): r for r in fa}
    map_b = {key_of(r): r for r in fb}
    added = [{"name": n, "address": r.get("address"), "size": r.get("size")} for n, r in map_b.items() if n not in map_a]
    removed = [{"name": n, "address": r.get("address"), "size": r.get("size")} for n, r in map_a.items() if n not in map_b]
    changed = []
    unchanged_count = 0
    for name, ra in map_a.items():
        rb = map_b.get(name)
        if rb is None:
            continue
        sa, sb = ra.get("size", 0), rb.get("size", 0)
        ia, ib = ra.get("instructions", 0), rb.get("instructions", 0)
        if sa != sb or ia != ib or ra.get("flags") != rb.get("flags"):
            changed.append({"name": name, "addr_a": ra.get("address"), "addr_b": rb.get("address"), "size_delta": sb - sa})
        else:
            unchanged_count += 1
    changed.sort(key=lambda r: abs(int(r.get("size_delta", 0))), reverse=True)
    return json.dumps(
        {
            "binary_a": wa.binary_path,
            "binary_b": wb.binary_path,
            "total_a": len(fa),
            "total_b": len(fb),
            "added_count": len(added),
            "removed_count": len(removed),
            "changed_count": len(changed),
            "unchanged_count": unchanged_count,
            "changed": changed[:limit],
            "added": [] if only_changed else added[:limit],
            "removed": [] if only_changed else removed[:limit],
        },
        indent=2,
    )


def _handle_tool(pool: WorkerPool, name: str, args: dict[str, Any]) -> str:
    if name == "md_open":
        return _handle_open(pool, args)
    if name == "md_decompile":
        return _handle_decompile(pool, args)
    if name == "md_disasm":
        return _handle_disasm(pool, args)
    if name == "md_query":
        return _handle_query(pool, args)
    if name == "md_hw":
        return _handle_hw(pool, args)
    if name == "md_annotate":
        return _handle_annotate(pool, args)
    if name == "md_diff":
        return _handle_diff(pool, args)
    raise KeyError(
        f"unknown tool `{name}`; available tools: " + ", ".join(t["name"] for t in TOOLS)
    )


def _write_msg(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _rpc_error(msg_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


def _wrap_modern(result: dict[str, Any], modern: bool) -> dict[str, Any]:
    if not modern:
        return result
    wrapped = {
        "resultType": "complete",
        "_meta": {SERVER_INFO_KEY: {"name": SERVER_NAME, "version": SERVER_VERSION}},
    }
    wrapped.update(result)
    return wrapped


def main() -> int:
    pool = WorkerPool()
    atexit.register(pool.close_all)

    def _on_signal(_signum: int, _frame: Any) -> None:
        pool.close_all()
        raise SystemExit(0)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                _write_msg(_rpc_error(None, -32700, f"parse error: {exc}"))
                continue
            if not isinstance(req, dict):
                _write_msg(_rpc_error(None, -32600, "request must be a JSON object"))
                continue

            msg_id = req.get("id")
            method = req.get("method")
            params = req.get("params") if isinstance(req.get("params"), dict) else {}

            # JSON-RPC notifications carry no id and expect no response.
            if msg_id is None:
                continue

            if not isinstance(method, str):
                _write_msg(_rpc_error(msg_id, -32600, "invalid request: missing method"))
                continue

            meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else None
            modern = False
            if meta is not None and VERSION_KEY in meta:
                requested = meta.get(VERSION_KEY)
                if requested not in ALL_PROTOCOLS:
                    _write_msg(
                        _rpc_error(
                            msg_id,
                            -32022,
                            "Unsupported protocol version",
                            {"supported": list(ALL_PROTOCOLS), "requested": requested},
                        )
                    )
                    continue
                if requested == MODERN_PROTOCOL and CAPABILITIES_KEY not in meta:
                    _write_msg(_rpc_error(msg_id, -32602, f"Invalid params: _meta needs {CAPABILITIES_KEY}"))
                    continue
                modern = requested == MODERN_PROTOCOL

            if method == "initialize":
                req_ver = params.get("protocolVersion")
                proto = req_ver if req_ver in ALL_PROTOCOLS else LEGACY_PROTOCOLS[0]
                _write_msg({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": _wrap_modern(
                        {
                            "protocolVersion": proto,
                            "capabilities": {"tools": {"listChanged": False}},
                            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                            "instructions": INSTRUCTIONS,
                        },
                        modern,
                    ),
                })
                continue

            if method == "server/discover":
                # MCP 2026-07-28 DiscoverResult (rmcp-compliant):
                # Include `ttlMs` and `cacheScope` (required by Rust rmcp's DiscoverResult),
                # and omit `_meta` so untagged ServerResult deserialization never confuses
                # DiscoverResult with CallToolResult.
                res: dict[str, Any] = {
                    "resultType": "complete",
                    "supportedVersions": list(ALL_PROTOCOLS),
                    "capabilities": {"tools": {"listChanged": False}},
                    "instructions": INSTRUCTIONS,
                    "ttlMs": 3600000,
                    "cacheScope": "public",
                }
                _write_msg({"jsonrpc": "2.0", "id": msg_id, "result": res})
                continue

            if method == "ping":
                _write_msg({"jsonrpc": "2.0", "id": msg_id, "result": _wrap_modern({}, modern)})
                continue

            if method == "tools/list":
                _write_msg({"jsonrpc": "2.0", "id": msg_id, "result": _wrap_modern({"tools": TOOLS}, modern)})
                continue

            if method == "resources/list":
                _write_msg({"jsonrpc": "2.0", "id": msg_id, "result": _wrap_modern({"resources": []}, modern)})
                continue

            if method == "prompts/list":
                _write_msg({"jsonrpc": "2.0", "id": msg_id, "result": _wrap_modern({"prompts": []}, modern)})
                continue

            if method == "tools/call":
                tname = params.get("name")
                if not isinstance(tname, str):
                    _write_msg(_rpc_error(msg_id, -32602, "tools/call requires params.name"))
                    continue
                targs = params.get("arguments")
                if targs is None:
                    targs = {}
                if not isinstance(targs, dict):
                    _write_msg(_rpc_error(msg_id, -32602, "tools/call arguments must be an object"))
                    continue
                try:
                    text = _handle_tool(pool, tname, targs)
                    _write_msg({
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": _wrap_modern(
                            {"content": [{"type": "text", "text": text}], "isError": False},
                            modern,
                        ),
                    })
                except KeyError as exc:
                    _write_msg(_rpc_error(msg_id, -32602, str(exc)))
                except Exception as exc:
                    _write_msg({
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": _wrap_modern(
                            {"content": [{"type": "text", "text": f"error: {exc}"}], "isError": True},
                            modern,
                        ),
                    })
                continue

            _write_msg(_rpc_error(msg_id, -32601, f"method not found: {method}"))
    finally:
        pool.close_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
