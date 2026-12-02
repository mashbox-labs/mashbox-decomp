#!/usr/bin/env python3
"""Benchmark harness for mashbox-decomp (and optional head-to-head Ghidra headless).

Measures load + whole-program analysis wall-clock time, discovered function count,
peak RSS, warm single-function decompile latency, and warm query latency across all
binaries in a fixtures directory, then emits a clean Markdown scorecard table.

Examples:
  python3 extras/bench/bench_vs_ghidra.py --fixtures-dir /path/to/fixtures
  MASHBOX_DECOMP_BIN=./target/release/fast-decomp python3 extras/bench/bench_vs_ghidra.py \\
      --fixtures-dir /path/to/fixtures --jobs 8 --json
  python3 extras/bench/bench_vs_ghidra.py --fixtures-dir /path/to/fixtures \\
      --ghidra-headless /opt/ghidra/support/analyzeHeadless
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _find_binary(explicit: str | None) -> str:
    candidates = [
        explicit or "",
        os.environ.get("MASHBOX_DECOMP_BIN", "").strip(),
        os.environ.get("FAST_DECOMP_BIN", "").strip(),
        shutil.which("mashbox-decomp") or "",
        shutil.which("fast-decomp") or "",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise SystemExit(
        "error: mashbox-decomp/fast-decomp binary not found; pass --bin or set MASHBOX_DECOMP_BIN"
    )


def _human_size(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _bench_one(fd_bin: str, binary: Path, jobs: int, timeout: float) -> dict[str, Any]:
    size_bytes = binary.stat().st_size
    row: dict[str, Any] = {
        "name": binary.name,
        "size_bytes": size_bytes,
        "status": "ok",
        "format": "-",
        "functions": 0,
        "open_ms": None,
        "bench_total_ms": None,
        "peak_rss_mb": None,
        "decompile_ms": None,
        "query_ms": None,
        "error": None,
    }

    # 1. Whole-pipeline `bench --json` for accurate load/discover/emit timing & peak RSS.
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [fd_bin, "bench", str(binary), "--jobs", str(jobs), "--no-project", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        row["status"] = "timeout"
        row["error"] = f"bench exceeded {timeout:.0f}s"
        return row

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        msg = err[-1] if err else f"exit {proc.returncode}"
        for prefix in (f"fast-decomp: {binary}: ", f"mashbox-decomp: {binary}: ", f"{binary}: "):
            if msg.startswith(prefix):
                msg = msg[len(prefix):]
        row["status"] = "unsupported" if proc.returncode == 2 else "error"
        row["error"] = msg
        return row

    bench_wall_ms = (time.perf_counter() - t0) * 1000.0
    try:
        bj = json.loads(proc.stdout)
        row["bench_total_ms"] = round(bj.get("total_seconds", bench_wall_ms / 1000.0) * 1000.0, 2)
        if "peak_rss_bytes" in bj and bj["peak_rss_bytes"]:
            row["peak_rss_mb"] = round(bj["peak_rss_bytes"] / (1024 * 1024), 1)
        elif "peak_rss_mb" in bj and bj["peak_rss_mb"]:
            row["peak_rss_mb"] = round(float(bj["peak_rss_mb"]), 1)
        if "functions" in bj:
            row["functions"] = int(bj["functions"])
    except Exception:
        row["bench_total_ms"] = round(bench_wall_ms, 2)

    # 2. Resident `serve` session: cold open + warm query + warm single-function decompile.
    t_open = time.perf_counter()
    serve = subprocess.Popen(
        [fd_bin, "serve", str(binary), "--jobs", str(jobs), "--no-project"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert serve.stdin is not None and serve.stdout is not None

        def _call(req: dict[str, Any]) -> dict[str, Any]:
            serve.stdin.write(json.dumps(req) + "\n")
            serve.stdin.flush()
            line = serve.stdout.readline()
            if not line:
                raise RuntimeError("serve closed early")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise RuntimeError(str(resp.get("error")))
            return resp["result"]

        info = _call({"id": 1, "op": "info"})
        row["open_ms"] = round((time.perf_counter() - t_open) * 1000.0, 2)
        row["format"] = f"{info.get('format', '?')}/{info.get('abi', '?')}"
        row["functions"] = int(info.get("functions", row["functions"]))
        if row["peak_rss_mb"] is None and info.get("resident_mb") is not None:
            row["peak_rss_mb"] = round(float(info["resident_mb"]), 1)

        # Warm query latency (`functions` + `strings`)
        tq0 = time.perf_counter()
        funcs = _call({"id": 2, "op": "functions", "limit": 50})
        _call({"id": 3, "op": "strings", "limit": 50})
        row["query_ms"] = round(((time.perf_counter() - tq0) / 2.0) * 1000.0, 2)

        # Warm decompile latency on up to 5 non-tiny functions
        flist = funcs.get("functions") or []
        sample = [f for f in flist if int(f.get("size", 0)) >= 16][:5] or flist[:5]
        if sample:
            td0 = time.perf_counter()
            for idx, f in enumerate(sample, start=10):
                _call({"id": idx, "op": "decompile", "address": f["address"], "facts": True})
            row["decompile_ms"] = round(((time.perf_counter() - td0) / len(sample)) * 1000.0, 2)
    except Exception as exc:
        row["error"] = str(exc)
    finally:
        try:
            if serve.stdin and not serve.stdin.closed:
                serve.stdin.close()
            serve.wait(timeout=3.0)
        except Exception:
            serve.kill()
            serve.wait(timeout=1.0)

    return row


def _bench_ghidra(headless: str, binary: Path, timeout: float) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="ghidra-bench-") as tmp:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [headless, tmp, "bench_proj", "-import", str(binary), "-deleteProject"],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {"ok": proc.returncode == 0, "total_ms": ms}
        except subprocess.TimeoutExpired:
            return {"ok": False, "total_ms": None, "error": "timeout"}


def _fmt_ms(v: float | None) -> str:
    if v is None:
        return "-"
    return f"{v / 1000.0:.2f}s" if v >= 1000.0 else f"{v:.1f}ms"


def _render_markdown(rows: list[dict[str, Any]], has_ghidra: bool) -> str:
    if has_ghidra:
        lines = [
            "| Binary | Size | Format | Functions | Full Bench [M] | Serve Open [M] | Warm Query [M] | Warm Decompile [M] | Peak RSS [M] | Ghidra Headless [M] | Speedup |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        lines = [
            "| Binary | Size | Format | Functions | Full Bench [M] | Serve Open [M] | Warm Query [M] | Warm Decompile [M] | Peak RSS [M] | Status |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ]

    for r in rows:
        rss = f"{r['peak_rss_mb']:.1f} MB" if r["peak_rss_mb"] is not None else "-"
        funcs = str(r["functions"]) if r["status"] == "ok" else "-"
        status = "OK" if r["status"] == "ok" else f"{r['status']}: {(r['error'] or '')[:48]}"
        if has_ghidra:
            g = r.get("ghidra") or {}
            gms = g.get("total_ms")
            speedup = (
                f"{gms / r['bench_total_ms']:.1f}x"
                if gms and r["bench_total_ms"] and r["bench_total_ms"] > 0
                else "-"
            )
            lines.append(
                f"| `{r['name']}` | {_human_size(r['size_bytes'])} | {r['format']} | {funcs} | "
                f"{_fmt_ms(r['bench_total_ms'])} | {_fmt_ms(r['open_ms'])} | "
                f"{_fmt_ms(r['query_ms'])} | {_fmt_ms(r['decompile_ms'])} | {rss} | "
                f"{_fmt_ms(gms)} | {speedup} |"
            )
        else:
            lines.append(
                f"| `{r['name']}` | {_human_size(r['size_bytes'])} | {r['format']} | {funcs} | "
                f"{_fmt_ms(r['bench_total_ms'])} | {_fmt_ms(r['open_ms'])} | "
                f"{_fmt_ms(r['query_ms'])} | {_fmt_ms(r['decompile_ms'])} | {rss} | {status} |"
            )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark mashbox-decomp on binary fixtures (optionally vs Ghidra).")
    ap.add_argument("--bin", help="Path to mashbox-decomp / fast-decomp binary (or set MASHBOX_DECOMP_BIN).")
    ap.add_argument(
        "--fixtures-dir",
        default=os.environ.get("MASHBOX_DECOMP_FIXTURES", ""),
        help="Directory containing binary fixtures to benchmark (or set MASHBOX_DECOMP_FIXTURES).",
    )
    ap.add_argument("binaries", nargs="*", help="Explicit binary files to benchmark in addition to --fixtures-dir.")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Worker threads (default: min(8, cpus)).")
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-binary timeout in seconds (default: 180).")
    ap.add_argument("--ghidra-headless", help="Optional path to Ghidra analyzeHeadless for head-to-head timing.")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of a Markdown table.")
    args = ap.parse_args()

    fd_bin = _find_binary(args.bin)
    targets: list[Path] = []
    if args.fixtures_dir:
        fdir = Path(args.fixtures_dir).expanduser().resolve()
        if not fdir.is_dir():
            raise SystemExit(f"error: fixtures dir not found: {fdir}")
        for p in sorted(fdir.iterdir()):
            if p.is_file() and not p.name.endswith((".txt", ".md", ".json", ".jsonl", ".h", ".c")):
                targets.append(p)
    for b in args.binaries:
        p = Path(b).expanduser().resolve()
        if p.is_file():
            targets.append(p)
    if not targets:
        raise SystemExit("error: no target binaries; pass --fixtures-dir DIR or explicit binary paths")

    rows: list[dict[str, Any]] = []
    for target in targets:
        row = _bench_one(fd_bin, target, args.jobs, args.timeout)
        if args.ghidra_headless and row["status"] == "ok":
            row["ghidra"] = _bench_ghidra(args.ghidra_headless, target, args.timeout)
        rows.append(row)

    if args.json:
        print(json.dumps({"binary": fd_bin, "jobs": args.jobs, "results": rows}, indent=2))
    else:
        print(_render_markdown(rows, bool(args.ghidra_headless)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
