#!/usr/bin/env python3
"""End-to-end test suite for the 7-tool compact mashbox-decomp MCP server.

Tests:
  - MCP protocol conformance across revisions 2024-11-05 through 2026-07-28
  - Exact `tools/list` schema size & token budget (<= 1,100 tokens, strictly 7 tools)
  - Multi-binary LRU worker pool (reuse, switching, eviction)
  - All 7 tools: md_open, md_decompile, md_disasm, md_query, md_hw, md_annotate, md_diff
  - C `#define` register header import (`import_defs`) -> inline `/* REG_NAME */` in md_decompile
  - Graceful reporting for ops not yet compiled into the binary (md_hw / decompile_tree / hot_trees / call_path)
  - Structured error hints for bad args

Usage:
  MASHBOX_DECOMP_BIN=/path/to/fast-decomp python3 extras/mashbox-decomp-mcp/test_mcp.py
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SERVER_PY = HERE / "server.py"

FIXTURE_V1_C = r"""
#include <stdint.h>

__attribute__((noinline))
uint32_t nv_probe_regs(volatile uint8_t *bar0, uint32_t cmd) {
    uint32_t boot = *(volatile uint32_t *)(bar0 + 0x10200c);
    uint32_t pbus = *(volatile uint32_t *)(bar0 + 0x188040);
    if (cmd == 0xc020462aU) {
        return (boot ^ pbus) | 0x00010100U;
    }
    return boot + 1;
}

__attribute__((noinline))
const char *driver_banner(void) {
    return "mashbox_gpu_driver_v1";
}

int main(int argc, char **argv) {
    volatile uint8_t buf[16] = {0};
    return (int)nv_probe_regs(buf, (uint32_t)argc) + (int)(uintptr_t)driver_banner() + (int)(uintptr_t)argv;
}
"""

FIXTURE_V2_C = r"""
#include <stdint.h>

__attribute__((noinline))
uint32_t nv_probe_regs(volatile uint8_t *bar0, uint32_t cmd) {
    uint32_t boot = *(volatile uint32_t *)(bar0 + 0x10200c);
    uint32_t pbus = *(volatile uint32_t *)(bar0 + 0x188040);
    if (cmd == 0xc020462aU) {
        return (boot ^ pbus) | 0x00020200U;
    }
    return boot + pbus + 3;
}

__attribute__((noinline))
uint32_t nv_extra_v2(uint32_t x) {
    return x * 0x1337U;
}

__attribute__((noinline))
const char *driver_banner(void) {
    return "mashbox_gpu_driver_v2";
}

int main(int argc, char **argv) {
    volatile uint8_t buf[16] = {0};
    return (int)nv_probe_regs(buf, (uint32_t)argc) + (int)nv_extra_v2((uint32_t)argc)
        + (int)(uintptr_t)driver_banner() + (int)(uintptr_t)argv;
}
"""

SAMPLE_HEADER = r"""
#define NV_ZERO              0
#define NV_ONE               1
#define NV_PMC_BASE          0x00102000U
#define NV_PMC_BOOT_0        (NV_PMC_BASE + 0x0c)
#define NV_PBUS_PCI_NV_0     0x00188040UL
#define NV_IRQ_ENABLE        ((1U << 16) | (1U << 8))
#define NV_ESC_RM_ALLOC      0xc020462aU
#define NV_FUNC_SKIP(x)      ((x) + 0x10200c)
"""


class McpClient:
    def __init__(self, env: dict[str, str]) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-uI", str(SERVER_PY)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self._id = 0

    def close(self) -> None:
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
        self.proc.wait(timeout=5.0)
        assert self.proc.returncode == 0, f"server exited with {self.proc.returncode}: {self.proc.stderr.read() if self.proc.stderr else ''}"

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        req: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            req["params"] = params
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, "server closed stdout unexpectedly"
        resp = json.loads(line)
        assert resp.get("jsonrpc") == "2.0"
        assert resp.get("id") == self._id
        return resp

    def call_tool(self, name: str, arguments: dict[str, Any], expect_error: bool = False) -> str:
        resp = self.rpc("tools/call", {"name": name, "arguments": arguments})
        assert "result" in resp, f"unexpected RPC error for {name}: {resp}"
        res = resp["result"]
        assert res.get("isError") is expect_error, f"{name} isError={res.get('isError')}, body={res}"
        content = res.get("content") or []
        assert len(content) == 1 and content[0].get("type") == "text"
        return content[0]["text"]


def _compile(cc: str, src: str, out_path: Path) -> None:
    c_file = out_path.with_suffix(".c")
    c_file.write_text(src, encoding="utf-8")
    subprocess.run([cc, "-O2", "-o", str(out_path), str(c_file)], check=True)


def run_tests() -> None:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("C compiler (cc/gcc/clang) required to build test fixtures")

    env = os.environ.copy()
    env.setdefault("MASHBOX_DECOMP_MAX_WORKERS", "2")

    with tempfile.TemporaryDirectory(prefix="mashbox-mcp-test-") as tmp:
        tmp_path = Path(tmp)
        bin_v1 = tmp_path / "nv_driver_v1"
        bin_v2 = tmp_path / "nv_driver_v2"
        bin_v3 = tmp_path / "nv_driver_v3"
        _compile(cc, FIXTURE_V1_C, bin_v1)
        _compile(cc, FIXTURE_V2_C, bin_v2)
        shutil.copy2(bin_v1, bin_v3)
        header_file = tmp_path / "nv_regs.h"
        header_file.write_text(SAMPLE_HEADER, encoding="utf-8")

        client = McpClient(env)
        try:
            # 1. Legacy & modern protocol conformance (2024-11-05 .. 2026-07-28)
            for ver in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28"):
                init = client.rpc("initialize", {"protocolVersion": ver, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
                assert init["result"]["protocolVersion"] == ver
                assert init["result"]["serverInfo"]["name"] == "mashbox-decomp-mcp"
            client.notify("notifications/initialized")
            assert client.rpc("ping", {})["result"] == {}

            modern_meta = {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": {},
            }
            disc = client.rpc("server/discover", {"_meta": modern_meta})
            assert disc["result"]["resultType"] == "complete"
            assert "2026-07-28" in disc["result"]["supportedVersions"]
            assert isinstance(disc["result"].get("ttlMs"), int) and disc["result"]["ttlMs"] > 0
            assert disc["result"].get("cacheScope") in ("public", "private")
            assert "_meta" not in disc["result"]
            assert "protocolVersion" not in disc["result"] and "serverInfo" not in disc["result"]
            bad_ver = client.rpc(
                "tools/list",
                {"_meta": {"io.modelcontextprotocol/protocolVersion": "1999-01-01", "io.modelcontextprotocol/clientCapabilities": {}}},
            )
            assert bad_ver["error"]["code"] == -32022

            # 2. Exact tools/list schema count, byte size & token budget
            tl = client.rpc("tools/list", {})
            tools = tl["result"]["tools"]
            names = [t["name"] for t in tools]
            assert names == [
                "md_open",
                "md_decompile",
                "md_disasm",
                "md_query",
                "md_hw",
                "md_annotate",
                "md_diff",
                "md_analyze",
            ], names
            schema_json = json.dumps({"tools": tools}, separators=(",", ":"))
            schema_bytes = len(schema_json.encode("utf-8"))
            est_tokens = math.ceil(schema_bytes / 4)
            print(f"[M] tools/list: count={len(tools)}, bytes={schema_bytes}, est_tokens(4c)={est_tokens}")
            assert est_tokens <= 1100, f"tools/list schema too large: {est_tokens} tokens ({schema_bytes} bytes)"

            # 3. md_open + LRU pool reuse + driver hint
            opened1 = json.loads(client.call_tool("md_open", {"path": str(bin_v1), "jobs": 2}))
            assert opened1["reused"] is False
            assert "driver_hint" in opened1
            opened1_again = json.loads(client.call_tool("md_open", {"path": str(bin_v1)}))
            assert opened1_again["reused"] is True

            # 4. md_query (info, functions, strings, xrefs, callers, callees, common_refs, globals)
            funcs = json.loads(client.call_tool("md_query", {"action": "functions", "query": "nv_probe"}))
            assert funcs["total"] >= 1
            strs = json.loads(client.call_tool("md_query", {"action": "strings", "query": "mashbox_gpu"}))
            assert strs["total"] >= 1
            xrefs = json.loads(client.call_tool("md_query", {"action": "xrefs", "query": "str:mashbox_gpu"}))
            assert xrefs["total"] >= 1
            callers = json.loads(client.call_tool("md_query", {"action": "callers", "query": "nv_probe_regs", "depth": 2}))
            assert any(c["name"] == "main" for c in callers["callers"])
            callees = json.loads(client.call_tool("md_query", {"action": "callees", "query": "main", "depth": 1}))
            assert any(c["name"] == "nv_probe_regs" for c in callees["callees"])
            common = json.loads(
                client.call_tool(
                    "md_query",
                    {"action": "common_refs", "refs": [{"function": "nv_probe_regs"}, {"function": "driver_banner"}]},
                )
            )
            assert any(f["name"] == "main" for f in common["functions"])

            # 5. md_decompile & md_disasm
            dec_before = client.call_tool("md_decompile", {"target": "nv_probe_regs"})
            assert "nv_probe_regs" in dec_before and "0x10200c" in dec_before
            assert "NV_PMC_BOOT_0" not in dec_before
            dis = client.call_tool("md_disasm", {"target": "nv_probe_regs"})
            assert "; nv_probe_regs @" in dis

            # 6. md_annotate: project_init -> import_defs -> md_query(defs) -> md_decompile shows inline /* REG */!
            init_proj = json.loads(client.call_tool("md_annotate", {"action": "project_init"}))
            assert "project" in init_proj
            tok0 = json.loads(client.call_tool("md_query", {"action": "info"}))["info"]["token"]

            imp = json.loads(
                client.call_tool(
                    "md_annotate",
                    {"action": "import_defs", "header_path": str(header_file), "prefix": "NV_"},
                )
            )
            assert imp["written"] >= 4 and imp["skipped_function_like"] == 1

            defs_q = json.loads(client.call_tool("md_query", {"action": "defs", "query": "0x10200c"}))
            assert defs_q["total"] == 1 and defs_q["defs"][0]["name"] == "NV_PMC_BOOT_0"

            dec_after = client.call_tool("md_decompile", {"target": "nv_probe_regs"})
            assert "0x10200c /* NV_PMC_BOOT_0 */" in dec_after, dec_after
            assert "0x188040 /* NV_PBUS_PCI_NV_0 */" in dec_after, dec_after
            assert "0xc020462a /* NV_ESC_RM_ALLOC */" in dec_after, dec_after
            assert "0x10100 /* NV_IRQ_ENABLE */" in dec_after, dec_after
            assert "NV_ZERO" not in dec_after and "NV_ONE" not in dec_after

            # rename + comment + types + changes_since + project_status
            client.call_tool("md_annotate", {"action": "types", "decl": "struct GpuBar { uint32_t rev; };"})
            client.call_tool("md_annotate", {"action": "comment", "target": "nv_probe_regs", "comment": "reads BAR0 regs"})
            client.call_tool("md_annotate", {"action": "rename", "target": "driver_banner", "name": "gpu_banner_str"})
            changed = json.loads(client.call_tool("md_annotate", {"action": "changes_since", "since_token": tok0}))
            assert changed["total"] >= 2
            status = json.loads(client.call_tool("md_annotate", {"action": "project_status"}))
            assert status["status"]["defs"] >= 4

            # 7. Real 5-track hardware RE & multi-layer call-tree ops
            hw_resp = json.loads(client.call_tool("md_hw", {"action": "hw_scan", "limit": 20}))
            assert hw_resp.get("available") is not False and "summary" in hw_resp, hw_resp

            sc_resp = json.loads(client.call_tool("md_hw", {"action": "search_const", "value": "0x10200c"}))
            assert sc_resp.get("total", 0) >= 1, sc_resp
            assert any(h.get("name") == "nv_probe_regs" for h in sc_resp.get("matches", [])), sc_resp

            sc_range = json.loads(
                client.call_tool("md_hw", {"action": "search_const", "min_val": "0x100000", "max_val": "0x190000"})
            )
            assert sc_range.get("total", 0) >= 2, sc_range

            # search_bytes for the literal string "mashbox_gpu" (hex: 6d 61 73 68 62 6f 78)
            sb_resp = json.loads(client.call_tool("md_hw", {"action": "search_bytes", "query": "6d 61 73 68 62 6f 78"}))
            assert sb_resp.get("total", 0) >= 1, sb_resp
            str_addr = sb_resp["matches"][0]["address"]

            rm_resp = json.loads(
                client.call_tool("md_hw", {"action": "read_mem", "address": str_addr, "length": 32, "fmt": "ascii"})
            )
            assert "mashbox_gpu" in json.dumps(rm_resp), rm_resp

            # inspect_container on a synthetic standalone PCI Option ROM (0x55 0xAA + PCIR header)
            rom_file = tmp_path / "synthetic_vbios.rom"
            rom = bytearray(1024)
            rom[0:2] = b"\x55\xaa"
            rom[2] = 2  # 2 * 512 bytes
            rom[0x18:0x1a] = (0x40).to_bytes(2, "little")
            rom[0x40:0x44] = b"PCIR"
            rom[0x44:0x46] = (0x10de).to_bytes(2, "little")  # vendor
            rom[0x46:0x48] = (0x2684).to_bytes(2, "little")  # device
            rom[0x4a:0x4c] = (0x18).to_bytes(2, "little")  # PCIR struct length
            rom[0x50:0x52] = (2).to_bytes(2, "little")  # image length in 512B blocks
            rom[0x55] = 0x80  # last image indicator
            rom_file.write_bytes(bytes(rom))
            cont_resp = json.loads(
                client.call_tool("md_hw", {"action": "inspect_container", "path": str(rom_file)})
            )
            assert cont_resp.get("found") is True and cont_resp.get("outer_format") == "pci-option-rom", cont_resp
            assert cont_resp["pci_rom"]["images"][0]["pcir"]["vendor_name"] == "NVIDIA", cont_resp

            # Multi-layer call-tree ops: hot_trees, call_path (with decompile=True), md_decompile(depth=2)
            ht_resp = json.loads(client.call_tool("md_query", {"action": "hot_trees", "depth": 3, "limit": 10}))
            assert ht_resp.get("available") is not False and len(ht_resp.get("trees", [])) >= 1, ht_resp

            cp_resp = json.loads(
                client.call_tool(
                    "md_query",
                    {"action": "call_path", "query": "main->nv_probe_regs", "depth": 4, "decompile": True},
                )
            )
            assert cp_resp.get("available") is not False and len(cp_resp.get("paths", [])) >= 1, cp_resp
            assert "nv_probe_regs" in cp_resp.get("text", ""), cp_resp

            dt_resp = client.call_tool("md_decompile", {"target": "main", "depth": 2, "max_functions": 6})
            assert "decompile_tree" in dt_resp and "nv_probe_regs" in dt_resp, dt_resp

            # 8. md_diff: native semantic structural diff + per-function pseudocode diff
            struct_diff = json.loads(
                client.call_tool("md_diff", {"path_a": str(bin_v1), "path_b": str(bin_v2), "only_changed": False})
            )
            assert struct_diff.get("added_count", 0) >= 1, struct_diff
            assert any(f["name"] == "nv_extra_v2" for f in struct_diff.get("added", [])), struct_diff
            assert any(
                (f.get("name_a") == "nv_probe_regs" or f.get("name") == "nv_probe_regs")
                for f in struct_diff.get("changed", [])
            ), struct_diff

            func_diff = client.call_tool("md_diff", {"path_a": str(bin_v1), "path_b": str(bin_v2), "function": "nv_probe_regs"})
            assert "@@" in func_diff and ("0x10100" in func_diff or "0x20200" in func_diff), func_diff

            # 9. New unified agent features: surface, cross_refs, load_pack, field, md_analyze (deobf/slice/trace)
            surf = json.loads(client.call_tool("md_query", {"action": "surface", "path": str(bin_v1)}))
            assert "counts" in surf and "entries" in surf, surf

            pack_res = json.loads(client.call_tool("md_annotate", {"action": "load_pack", "name": "linux", "path": str(bin_v1)}))
            assert pack_res.get("pack") == "linux", pack_res

            xref_multi = json.loads(
                client.call_tool("md_query", {"action": "cross_refs", "refs": [str(bin_v1), str(bin_v2)]})
            )
            assert xref_multi["counts"]["shared_symbols"] >= 1, xref_multi

            deobf_res = json.loads(
                client.call_tool("md_analyze", {"action": "deobf", "target": "nv_probe_regs", "path": str(bin_v1)})
            )
            assert deobf_res.get("function_name") == "nv_probe_regs", deobf_res

            slice_res = json.loads(
                client.call_tool(
                    "md_analyze",
                    {"action": "slice", "target": "nv_probe_regs", "mode": "backward", "path": str(bin_v1)},
                )
            )
            assert slice_res.get("mode") == "backward", slice_res

            ext_res = json.loads(
                client.call_tool(
                    "md_analyze",
                    {"action": "extract", "target": "nv_probe_regs", "mode": "compile", "path": str(bin_v1)},
                )
            )
            assert ext_res.get("root_function") == "nv_probe_regs" and ext_res.get("compiles_cleanly") is True, ext_res

            sig_res = json.loads(client.call_tool("md_hw", {"action": "sig_info", "path": str(bin_v1)}))
            assert sig_res.get("format") == "elf" and "hardening" in sig_res, sig_res

            mig_res = json.loads(
                client.call_tool(
                    "md_annotate",
                    {"action": "migrate", "target": str(bin_v1), "path": str(bin_v2), "prefix": "dry_run"},
                )
            )
            assert mig_res.get("dry_run") is True and mig_res.get("migrated_count", 0) >= 1, mig_res

            # 9b. Exact 0x address query in functions, cache/timing status, and provenance action
            opened1_warm = json.loads(client.call_tool("md_open", {"path": str(bin_v1)}))
            assert opened1_warm.get("reused") is True, opened1_warm
            assert opened1_warm.get("cache", {}).get("status") == "warm_hit", opened1_warm
            assert opened1_warm["cache"].get("cold_open_ms") is not None, opened1_warm
            assert opened1_warm["cache"].get("warm_ms") is not None, opened1_warm

            fn_by_name = json.loads(
                client.call_tool("md_query", {"action": "functions", "query": "nv_probe_regs", "path": str(bin_v1)})
            )
            assert fn_by_name["functions"], fn_by_name
            probe_addr = fn_by_name["functions"][0]["address"]
            fn_by_addr = json.loads(
                client.call_tool("md_query", {"action": "functions", "query": probe_addr, "path": str(bin_v1)})
            )
            assert len(fn_by_addr["functions"]) == 1 and fn_by_addr["functions"][0]["address"] == probe_addr, fn_by_addr

            prov = json.loads(client.call_tool("md_query", {"action": "provenance", "path": str(bin_v1)}))
            assert "chains" in prov and "acl_strings_total" in prov, prov

            # 10. LRU eviction (max_workers=2): opening bin_v3 evicts oldest worker cleanly
            opened3 = json.loads(client.call_tool("md_open", {"path": str(bin_v3)}))
            assert len(opened3["pool"]) <= 2

            # 11. Structured self-correcting error hints on bad args
            err_msg = client.call_tool("md_annotate", {"action": "import_defs"}, expect_error=True)
            assert "header_path" in err_msg and "header_text" in err_msg
            err_cp = client.call_tool("md_query", {"action": "call_path", "query": "only_one"}, expect_error=True)
            assert "from->to" in err_cp or "funcA->funcB" in err_cp

            print("ALL MCP TESTS PASSED!")
        finally:
            client.close()


if __name__ == "__main__":
    run_tests()
