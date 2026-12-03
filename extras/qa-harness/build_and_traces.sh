#!/usr/bin/env bash
# Build the MASHBOX agent QA challenge binaries and generate exact execution traces.
# Run on a Linux x86-64 build host with gcc and objdump/nm.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$SCRIPT_DIR/src"
OUT_DIR="${OUT_DIR:-/dev/shm/mashbox-qa-bins}"

mkdir -p "$OUT_DIR"

COMMON_CFLAGS=(-std=c11 -O1 -Wall -Wextra -Werror -fno-inline -fno-omit-frame-pointer)

echo "[qa-harness] Building Challenge 1: mbx_engine_v1, mbx_engine_v2"
gcc "${COMMON_CFLAGS[@]}" -o "$OUT_DIR/mbx_engine_v1" "$SRC_DIR/mbx_engine_v1.c"
gcc "${COMMON_CFLAGS[@]}" -o "$OUT_DIR/mbx_engine_v2" "$SRC_DIR/mbx_engine_v2.c"

echo "[qa-harness] Building Challenge 2: mbx_obf_plugin"
gcc "${COMMON_CFLAGS[@]}" -o "$OUT_DIR/mbx_obf_plugin" "$SRC_DIR/mbx_obf_plugin.c"

echo "[qa-harness] Building Challenge 3: mbx_packet_parser"
gcc "${COMMON_CFLAGS[@]}" -fno-builtin-memcpy -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0 \
    -o "$OUT_DIR/mbx_packet_parser" "$SRC_DIR/mbx_packet_parser.c"

echo "[qa-harness] Building Challenge 4: mbx_client_surface (stripped)"
gcc "${COMMON_CFLAGS[@]}" -o "$OUT_DIR/mbx_client_surface" "$SRC_DIR/mbx_client_surface.c"
strip --strip-all "$OUT_DIR/mbx_client_surface"

echo "[qa-harness] Building Challenge 5: mbx_dispatch_trace"
gcc "${COMMON_CFLAGS[@]}" -fno-optimize-sibling-calls \
    -o "$OUT_DIR/mbx_dispatch_trace" "$SRC_DIR/mbx_dispatch_trace.c"

echo "[qa-harness] Generating exact JSON execution traces from compiled ELF addresses"
python3 - "$OUT_DIR" <<'PY'
import hashlib
import json
import os
import re
import subprocess
import sys

out_dir = sys.argv[1]
disp_bin = os.path.join(out_dir, "mbx_dispatch_trace")

# Extract symbol addresses and sizes via nm -S --defined-only
nm_out = subprocess.check_output(["nm", "-S", "--defined-only", disp_bin], text=True)
syms = {}
for line in nm_out.splitlines():
    parts = line.split()
    if len(parts) == 4:
        addr_hex, size_hex, sym_type, name = parts
        syms[name] = {
            "address": f"0x{int(addr_hex, 16):x}",
            "size": int(size_hex, 16),
        }
    elif len(parts) == 3:
        addr_hex, sym_type, name = parts
        syms[name] = {
            "address": f"0x{int(addr_hex, 16):x}",
            "size": 0,
        }

required_syms = [
    "main",
    "dispatch",
    "handle_health",
    "handle_infer",
    "handle_compact",
    "handle_recovery",
]
for s in required_syms:
    if s not in syms:
        raise RuntimeError(f"missing symbol in mbx_dispatch_trace: {s}")

# Extract exact indirect call instruction address inside dispatch() via objdump -d
obj_out = subprocess.check_output(["objdump", "-d", "--disassemble=dispatch", disp_bin], text=True)
indirect_call_va = None
for line in obj_out.splitlines():
    m = re.match(r"^\s*([0-9a-fA-F]+):\s+.*?\bcall\s+\*", line)
    if m:
        indirect_call_va = f"0x{int(m.group(1), 16):x}"
        break

if indirect_call_va is None:
    raise RuntimeError(f"could not locate indirect call instruction in dispatch():\n{obj_out}")

def make_block(sym_name, hits):
    info = syms[sym_name]
    return {
        "address": info["address"],
        "size": info["size"],
        "hits": hits,
        "function": sym_name,
    }

trace_normal = {
    "format": "fast-decomp-trace-v1",
    "name": "normal",
    "binary": "mbx_dispatch_trace",
    "base": "0x0",
    "blocks": [
        make_block("main", 2),
        make_block("dispatch", 2),
        make_block("handle_health", 1),
        make_block("handle_infer", 1),
    ],
    "indirect_calls": [
        {
            "from": indirect_call_va,
            "to": syms["handle_health"]["address"],
            "count": 1,
            "from_function": "dispatch",
            "to_function": "handle_health",
        },
        {
            "from": indirect_call_va,
            "to": syms["handle_infer"]["address"],
            "count": 1,
            "from_function": "dispatch",
            "to_function": "handle_infer",
        },
    ],
}

trace_recovery = {
    "format": "fast-decomp-trace-v1",
    "name": "recovery",
    "binary": "mbx_dispatch_trace",
    "base": "0x0",
    "blocks": [
        make_block("main", 1),
        make_block("dispatch", 1),
        make_block("handle_recovery", 1),
    ],
    "indirect_calls": [
        {
            "from": indirect_call_va,
            "to": syms["handle_recovery"]["address"],
            "count": 1,
            "from_function": "dispatch",
            "to_function": "handle_recovery",
        },
    ],
}

with open(os.path.join(out_dir, "trace_normal.json"), "w", encoding="utf-8") as f:
    json.dump(trace_normal, f, indent=2)
    f.write("\n")

with open(os.path.join(out_dir, "trace_recovery.json"), "w", encoding="utf-8") as f:
    json.dump(trace_recovery, f, indent=2)
    f.write("\n")

manifest = {
    "out_dir": out_dir,
    "binaries": {},
    "dispatch_symbols": {k: syms[k] for k in required_syms},
    "dispatch_indirect_call_va": indirect_call_va,
}
for name in [
    "mbx_engine_v1",
    "mbx_engine_v2",
    "mbx_obf_plugin",
    "mbx_packet_parser",
    "mbx_client_surface",
    "mbx_dispatch_trace",
]:
    p = os.path.join(out_dir, name)
    with open(p, "rb") as bf:
        h = hashlib.sha256(bf.read()).hexdigest()
    manifest["binaries"][name] = {"size": os.path.getsize(p), "sha256": h}

with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")

print(f"[qa-harness] Wrote trace_normal.json, trace_recovery.json, manifest.json (indirect callsite: {indirect_call_va})")
PY

echo "[qa-harness] Done. Artifacts in $OUT_DIR:"
ls -lh "$OUT_DIR"
