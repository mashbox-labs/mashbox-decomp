#!/usr/bin/env python3
"""Objective grader for the 5-challenge MASHBOX fast-decomp agent QA suite.

Usage:
    python3 qa-harness/grade.py answers.json
    python3 qa-harness/grade.py answers.json --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


def _norm(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip().lower()


def _as_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, dict):
        out: list[str] = []
        for k, v in val.items():
            out.append(str(k).strip())
            out.append(str(v).strip())
        return [x for x in out if x]
    return [str(val).strip()]


def _parse_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if not s:
            return None
        try:
            return int(s, 0)
        except ValueError:
            m = re.search(r"(0x[0-9a-f]+|\d+)", s)
            if m:
                try:
                    return int(m.group(1), 0)
                except ValueError:
                    return None
    return None


def grade_challenge_1(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Challenge 1: Semantic Patch Diff (mbx_engine_v1 vs mbx_engine_v2)."""
    reasons: list[str] = []
    c = data.get("challenge_1") or data.get("patch_diff") or {}
    if not isinstance(c, dict):
        return False, ["missing object `challenge_1`"]

    mod_vals = " ".join(_norm(x) for x in _as_list(c.get("modified_function") or c.get("modified_functions")))
    if "compute_grid_blocks" not in mod_vals:
        reasons.append("modified_function must identify `compute_grid_blocks`")

    add_vals = " ".join(_norm(x) for x in _as_list(c.get("added_function") or c.get("added_functions")))
    if "check_stall_progress" not in add_vals:
        reasons.append("added_function must identify `check_stall_progress`")

    summary = _norm(c.get("guard_summary") or c.get("patch_summary") or c.get("summary"))
    has_reserve = "reserve" in summary
    has_action = any(
        tok in summary
        for tok in ("total_sms", "subtract", "usable", ">=", "guard", "check", "-1", "minus", "bound")
    )
    if not (has_reserve and has_action):
        reasons.append(
            "guard_summary must describe the reserve bounds guard (`reserve >= total_sms` / `-1` and subtracting `reserve`)"
        )

    return (len(reasons) == 0), (reasons or ["identified compute_grid_blocks patch, reserve guard, and check_stall_progress"])


def grade_challenge_2(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Challenge 2: Verified Deobfuscation + String/Hash Recovery (mbx_obf_plugin)."""
    reasons: list[str] = []
    c = data.get("challenge_2") or data.get("deobf") or {}
    if not isinstance(c, dict):
        return False, ["missing object `challenge_2`"]

    mba = _norm(c.get("mba_simplified") or c.get("mba_result"))
    mba_compact = re.sub(r"\s+", "", mba)
    mba_ok = (
        any(pat in mba_compact for pat in ("x+y", "y+x", "a+b", "b+a", "arg1+arg2", "a1+a2"))
        or "addition" in mba
        or re.search(r"\badd\b", mba) is not None
    )
    if not mba_ok:
        reasons.append("mba_simplified must identify `(x ^ y) + 2 * (x & y)` simplifies to `x + y` (addition)")

    opaque = c.get("opaque_predicate_result")
    if opaque is None:
        opaque = c.get("opaque_predicate")
    opaque_norm = _norm(opaque)
    opaque_ok = (opaque is True) or (
        opaque_norm in ("true", "always_true", "always true", "1", "taken", "always_taken", "always taken")
        or ("always" in opaque_norm and "true" in opaque_norm)
    )
    if not opaque_ok:
        reasons.append("opaque_predicate_result must identify `((x * (x + 1)) & 1) == 0` as always true")

    dec = str(c.get("decrypted_string") or c.get("decoded_string") or "").strip()
    expected_url = "https://telemetry.mashbox.local/v2/health"
    if dec != expected_url:
        reasons.append(f"decrypted_string mismatch: expected `{expected_url}`, got `{dec}`")

    hashes_raw = c.get("resolved_hashes") or c.get("api_hashes") or []
    hashes_blob = " ".join(_norm(x) for x in _as_list(hashes_raw))
    if "virtualalloc" not in hashes_blob:
        reasons.append("resolved_hashes must include `VirtualAlloc` (ror13 0x91AFCA54)")
    if "getprocaddress" not in hashes_blob:
        reasons.append("resolved_hashes must include `GetProcAddress` (djb2 0xCF31BB1F)")

    return (len(reasons) == 0), (reasons or ["recovered MBA addition, always-true opaque predicate, decrypted URL, and both API hashes"])


def grade_challenge_3(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Challenge 3: Static SSA Dataflow & Guard Verification (mbx_packet_parser)."""
    reasons: list[str] = []
    c = data.get("challenge_3") or data.get("slice") or {}
    if not isinstance(c, dict):
        return False, ["missing object `challenge_3`"]

    unguarded = _norm(c.get("unguarded_function") or c.get("vulnerable_function"))
    if "parse_fast_path" not in unguarded:
        reasons.append("unguarded_function must identify `parse_fast_path`")

    guarded = _norm(c.get("guarded_function") or c.get("safe_function"))
    if "parse_safe_path" not in guarded:
        reasons.append("guarded_function must identify `parse_safe_path`")

    src_api = _norm(c.get("source_api") or c.get("source"))
    if "read" not in src_api:
        reasons.append("source_api must identify `read`")

    sink_api = _norm(c.get("sink_api") or c.get("sink"))
    if "memcpy" not in sink_api:
        reasons.append("sink_api must identify `memcpy`")

    bound = _parse_int(c.get("guard_bound") or c.get("max_length"))
    if bound != 256:
        reasons.append(f"guard_bound must equal 256 (0x100), got `{c.get('guard_bound')}`")

    return (len(reasons) == 0), (reasons or ["verified unguarded parse_fast_path vs guarded parse_safe_path (read -> memcpy, bound 256)"])


def grade_challenge_4(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Challenge 4: Endpoint Surface + Persistent Struct Annotation (mbx_client_surface)."""
    reasons: list[str] = []
    c = data.get("challenge_4") or data.get("surface") or {}
    if not isinstance(c, dict):
        return False, ["missing object `challenge_4`"]

    endpoints_raw = c.get("endpoints") or c.get("surface_strings") or c.get("strings") or []
    endpoints_set = {x.strip() for x in _as_list(endpoints_raw)}
    required_endpoints = [
        "/v1/kv/snapshot",
        "/v1/batch/status",
        "https://api.mashbox.local/v1/infer",
        "/run/mbx/agent.sock",
    ]
    missing_ep = [ep for ep in required_endpoints if ep not in endpoints_set]
    if missing_ep:
        reasons.append(f"endpoints missing: {', '.join(missing_ep)}")

    env_vals = _as_list(c.get("env_var") or c.get("env_vars"))
    if "MBX_PERSIST_SM_RESERVE" not in env_vals:
        reasons.append("env_var must include `MBX_PERSIST_SM_RESERVE`")

    # Normalize struct offsets from either dict {"0x00": "...", ...} or list [{"offset": "0x00", ...}]
    raw_offsets = c.get("struct_offsets") or c.get("struct_fields") or {}
    found_offsets: dict[int, str] = {}
    if isinstance(raw_offsets, dict):
        for k, v in raw_offsets.items():
            off = _parse_int(k)
            if off is not None:
                found_offsets[off] = _norm(v)
    elif isinstance(raw_offsets, list):
        for item in raw_offsets:
            if isinstance(item, dict):
                off = _parse_int(item.get("offset"))
                if off is not None:
                    desc = " ".join(
                        _norm(item.get(f)) for f in ("name", "type", "size", "kind") if item.get(f) is not None
                    )
                    found_offsets[off] = desc

    required_offsets = {
        0x00: ("u32", "uint32", "int32", "32", "4", "magic"),
        0x08: ("u64", "uint64", "int64", "64", "8", "session"),
        0x10: ("char*", "char *", "ptr", "pointer", "str", "endpoint", "64", "8"),
        0x18: ("u32", "uint32", "int32", "32", "4", "port"),
    }
    for off, hints in required_offsets.items():
        if off not in found_offsets:
            reasons.append(f"struct_offsets missing offset 0x{off:02x}")
        else:
            val_desc = found_offsets[off]
            if not any(h in val_desc for h in hints):
                reasons.append(
                    f"struct_offsets[0x{off:02x}] description `{val_desc}` lacks expected type/width/field hint"
                )

    return (len(reasons) == 0), (reasons or ["recovered all 4 surface endpoints, MBX_PERSIST_SM_RESERVE, and all 4 struct offsets"])


def grade_challenge_5(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Challenge 5: Differential Coverage & Indirect Call Resolution (mbx_dispatch_trace)."""
    reasons: list[str] = []
    c = data.get("challenge_5") or data.get("trace") or {}
    if not isinstance(c, dict):
        return False, ["missing object `challenge_5`"]

    rec_only = " ".join(_norm(x) for x in _as_list(c.get("recovery_only_function") or c.get("recovery_only_functions")))
    if "handle_recovery" not in rec_only:
        reasons.append("recovery_only_function must identify `handle_recovery`")

    norm_only = " ".join(_norm(x) for x in _as_list(c.get("normal_only_functions") or c.get("normal_only")))
    if "handle_health" not in norm_only or "handle_infer" not in norm_only:
        reasons.append("normal_only_functions must identify both `handle_health` and `handle_infer`")

    ic_from = _norm(c.get("indirect_call_from") or c.get("callsite_function"))
    ic_to = _norm(c.get("indirect_call_target") or c.get("indirect_call_to"))
    if "dispatch" not in ic_from:
        reasons.append("indirect_call_from must identify `dispatch`")
    if "handle_recovery" not in ic_to:
        reasons.append("indirect_call_target must identify `handle_recovery`")

    uncovered = c.get("uncovered_function") or c.get("uncovered_functions")
    if uncovered is not None:
        unc_blob = " ".join(_norm(x) for x in _as_list(uncovered))
        if "handle_compact" not in unc_blob:
            reasons.append("uncovered_function was provided but does not include `handle_compact`")

    return (len(reasons) == 0), (reasons or ["identified recovery-only handle_recovery, normal-only handle_health/handle_infer, and dispatch -> handle_recovery edge"])


GRADERS = [
    ("challenge_1", "Semantic Patch Diff (mbx_engine_v1 -> v2)", grade_challenge_1),
    ("challenge_2", "Verified Deobfuscation + String/Hash Recovery (mbx_obf_plugin)", grade_challenge_2),
    ("challenge_3", "Static SSA Dataflow & Guard Verification (mbx_packet_parser)", grade_challenge_3),
    ("challenge_4", "Endpoint Surface + Persistent Struct Annotation (mbx_client_surface)", grade_challenge_4),
    ("challenge_5", "Differential Coverage & Indirect Call Resolution (mbx_dispatch_trace)", grade_challenge_5),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Grade a blind QA agent answer sheet for fast-decomp.")
    ap.add_argument("answers", type=Path, help="Path to answers.json")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report")
    args = ap.parse_args()

    try:
        data = json.loads(args.answers.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"error: failed to read {args.answers}: {exc}", file=sys.stderr)
        return 2

    if not isinstance(data, dict):
        print("error: answers.json root must be a JSON object", file=sys.stderr)
        return 2

    results = []
    passed = 0
    for key, title, fn in GRADERS:
        ok, reasons = fn(data)
        if ok:
            passed += 1
        results.append({
            "id": key,
            "title": title,
            "status": "PASS" if ok else "FAIL",
            "reasons": reasons,
        })

    if args.as_json:
        print(json.dumps({"score": passed, "total": len(GRADERS), "results": results}, indent=2))
    else:
        for r in results:
            print(f"[{r['status']}] {r['id']}: {r['title']}")
            for msg in r["reasons"]:
                print(f"       - {msg}")
        print(f"\nSCORE: {passed}/{len(GRADERS)}")

    return 0 if passed == len(GRADERS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
