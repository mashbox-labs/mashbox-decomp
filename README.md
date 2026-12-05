# mashbox-decomp

A static decompiler and reverse-engineering toolkit written in Rust for x86 (PE32), x86-64, and AArch64 (Apple Silicon) binaries, kernel drivers, and GPU firmware containers. It turns PE (PE32 and PE32+), ELF, Mach-O, Linux `.ko` (including `.ko.zst` and `.ko.xz`), and Windows `.sys` images into C-like pseudocode, with a resident JSON session and one 8-tool MCP server (`<= 1,100` schema tokens) for coding agents.

`mashbox-decomp` is a soft fork of [DimitriFourny/fast-decomp](https://github.com/DimitriFourny/fast-decomp) (MIT license), extending the core decompiler for kernel drivers, AArch64/Mach-O, hardware/MMIO navigation, multi-layer call-tree decompilation, binary diffing, GPU container inspection, verified IR deobfuscation, static SSA dataflow slicing, dynamic trace diffing, oracle-verified C11 extraction, patch-day project migration, read-only code-signature/hardening inspection, and C register header ingestion while staying close to upstream for clean rebases.

## Quick start

Requires Rust (pinned in `rust-toolchain.toml`).

```sh
git clone https://github.com/mashbox-labs/mashbox-decomp.git
cd mashbox-decomp
cargo build --release
export PATH="$PWD/target/release:$PATH"
```

Run against any ELF, PE, Mach-O, `.ko`, or `.sys` binary:

```sh
fast-decomp info target.ko
fast-decomp hot-trees target.ko --depth 3 --limit 10
fast-decomp hw-scan target.ko --limit 25
fast-decomp decompile-tree target.ko --function uvm_ioctl --depth 2
fast-decomp decompile target.ko --function uvm_ioctl
```

Import C `#define` register headers so non-trivial offsets and IOCTL codes print inline in decompiled C:

```sh
fast-decomp project init target.ko
fast-decomp annotate target.ko defs --header include/hw/dev_pmc.h --prefix NV_
fast-decomp defs target.ko --value 0x10200c
fast-decomp decompile target.ko --function nv_probe_regs
```

```c
int32_t nv_probe_regs(void *a1, uint32_t a2)
{
    uint32_t v1;

    v1 = *(uint32_u *)((uint64_t)a1 + 0x10200c /* NV_PMC_BOOT_0 */);
    return a2 == 0xc020462a /* NV_ESC_RM_ALLOC */
        ? (*(uint32_u *)((uint64_t)a1 + 0x188040 /* NV_PBUS_ALIAS | NV_PBUS_PCI_NV_0 */) ^ v1) | 0x10100 /* NV_IRQ_ENABLE */
        : v1 + 1;
}
```

## Capabilities

- **Architectures and formats:** x86 (PE32), x86-64, and AArch64 (`arm64` / `arm64e` universal Mach-O, ELF64, PE32, PE32+). Loads linked executables, shared libraries, Linux relocatable kernel modules (`.ko`, `.ko.zst`, `.ko.xz` with section relocation resolution), and Windows native kernel drivers (`.sys`, 32-bit and 64-bit).
- **Multi-layer call-tree exploration:** `hot-trees` ranks the busiest call subtrees across the whole binary (separating entry dispatchers from core hubs). `decompile-tree` walks up to 5 layers deep, scores branches by activity, and returns an ASCII heatmap plus bundled C pseudocode in one call. `call-path` finds shortest call chains from an entry point to a function or imported API and optionally decompiles every function on the path.
- **Hardware and driver search:** `hw-scan` maps MMIO/PCI/DMA/IRQ/IOCTL/firmware API touchpoints, base+displacement register clusters, IOCTL dispatchers, and pointer/PCI-ID tables. `search-const` searches decoded instructions for exact constants or BAR address ranges. `search-bytes` runs masked IDA/Ghidra-style hex pattern scans (`48 8b ?? ?? 00`). `read-mem` inspects mapped memory as hex, integers, resolved 64-bit pointers, ASCII, or UTF-16.
- **Binary diff and GPU/firmware containers:** `diff` compares two binaries by function name, code hash, and structural/semantic features (constants, MMIO, strings, callees) and prints per-function unified C diffs. `container` inspects and extracts CUDA fatbins/cubins/PTX, AMDGPU/HSACO and Clang offload bundles, PCI Option ROMs, and NVIDIA VBIOS BIT tables.
- **C register header importer:** `annotate FILE defs --header` / `--dir` parses C `#define` directives (hex/octal/binary/4CC literals, integer suffixes and casts, `BIT`/`NVBIT`/`GENMASK`, line continuations, cross-header constant folding), stores them in `<binary>.fdproj/defs.jsonl`, and annotates matching constants and `switch` cases inline as `/* NAME */` (skipping `0..15` by default).
- **Verified deobfuscation, SSA slicing, and dynamic traces:** `deobf` simplifies MBA arithmetic (verified bit-for-bit across 128 corner and random input vectors), flags opaque branches and CFF dispatchers, emulates bounded stack/XOR/rolling-key string decryptors, and resolves 343 Win32/NT/POSIX API hashes (`ror13`, `djb2`, `fnv1a_32`, `crc32`, `sdbm`). `slice` runs intra-procedural backward/forward SSA slicing and inter-procedural source-to-sink dataflow with dominating upper-bound guard detection. `trace` imports DynamoRIO `drcov` v2 or JSON execution traces into `<binary>.fdproj/traces/`, computes differential coverage between two runs, and overlays observed indirect-call targets inline onto decompiled C.
- **Oracle-verified extraction, patch-day migration, and signature inspection:** `extract` emits a target function and its local callees as standalone compilable C11 verified against the IR/AST oracle. `migrate` ports an existing `.fdproj/` (renames, signatures, `types.h`, `defs.jsonl`, comments) from an older build onto a newer build using semantic matching and flags modified functions in `review_needed`. `sig-info` inspects PE Authenticode/checksum/CFG/HVCI flags, Linux `.ko` module signatures and `.modinfo`/RELRO/NX/PIE, and macOS Mach-O `LC_CODE_SIGNATURE` Team ID, CDHash, and entitlements (read-only).
- **Persistent projects, type packs, and self-checking:** Renames, prototypes, C structs/enums (`types.h` plus curated `presets/types/{wdk,linux,posix_net}.h` packs), line comments, and register defs live in `<binary>.fdproj/` and apply to every CLI command and resident session. `selfcheck` verifies IR invariants and compares lifted IR, optimized IR, and emitted AST traces on random inputs.

## 8-tool MCP server for agents

`extras/mashbox-decomp-mcp/server.py` is a zero-dependency Python 3 stdio MCP server (protocol revisions `2024-11-05` through `2026-07-28`) that manages an LRU pool of up to 3 resident `fast-decomp serve` workers (default 4 threads per worker, capped by `FAST_DECOMP_MAX_JOBS`, with automatic idle reaping). The complete `tools/list` schema fits under 1,100 tokens across 8 tools:

| Tool | Role |
| --- | --- |
| `md_open` | Open or switch a binary in the 3-slot LRU worker pool; returns binary metadata and hints. |
| `md_decompile` | Decompile one function (`depth=0`) with facts and inline register defs, or a multi-layer call tree (`depth=1..5`). |
| `md_disasm` | Disassemble a function window by name or hex address. |
| `md_query` | Unified read-only index: `info`, `functions`, `strings`, `xrefs`, `callers`, `callees`, `common_refs`, `globals`, `classes`, `vtables`, `class`, `defs`, `hot_trees`, `call_path`, `surface`, `cross_refs`. |
| `md_hw` | Hardware, container, and signature RE: `hw_scan`, `search_const`, `search_bytes`, `read_mem`, `inspect_container`, `sig_info`. |
| `md_annotate` | Persistent `.fdproj` edits and rebase: `project_init`, `load_pack`, `import_defs`, `types`, `field`, `rename`, `sig`, `comment`, `changes_since`, `project_status`, `migrate`. |
| `md_diff` | Two-binary structural/semantic diff or per-function unified C diff. |
| `md_analyze` | Resident IR and trace passes: `deobf`, `slice`, `trace`, and `extract` (standalone verified C11). |

### Install the MCP server

Run one of the commands below from the cloned `mashbox-decomp` directory after `cargo build --release`:

**Claude Code**

```sh
claude mcp add --scope user mashbox-decomp \
  -e FAST_DECOMP_BIN="$PWD/target/release/fast-decomp" \
  -- "$PWD/extras/mashbox-decomp-mcp/run.sh"
```

**OpenAI Codex**

```sh
codex mcp add mashbox-decomp \
  --env FAST_DECOMP_BIN="$PWD/target/release/fast-decomp" \
  -- "$PWD/extras/mashbox-decomp-mcp/run.sh"
```

**Antigravity** (adds `mashbox-decomp` to `~/.gemini/config/mcp_config.json` without overwriting existing servers)

```sh
python3 -c '
import json, os, pathlib
p = pathlib.Path.home() / ".gemini/config/mcp_config.json"
p.parent.mkdir(parents=True, exist_ok=True)
cfg = json.loads(p.read_text()) if p.exists() else {}
cfg.setdefault("mcpServers", {})["mashbox-decomp"] = {
    "command": os.path.abspath("extras/mashbox-decomp-mcp/run.sh"),
    "env": {"FAST_DECOMP_BIN": os.path.abspath("target/release/fast-decomp")},
}
p.write_text(json.dumps(cfg, indent=2) + "\n")
'
```

**Other stdio MCP clients** (Cursor, Windsurf, etc.):

```json
{
  "mcpServers": {
    "mashbox-decomp": {
      "command": "/path/to/mashbox-decomp/extras/mashbox-decomp-mcp/run.sh",
      "env": {
        "FAST_DECOMP_BIN": "/path/to/mashbox-decomp/target/release/fast-decomp"
      }
    }
  }
}
```

An agent skill with workflow recipes for GPU/PCIe drivers, FPGA/MMIO firmware, Apple Silicon Mach-O binaries, and patch diffing is included in [`extras/skill/SKILL.md`](extras/skill/SKILL.md).

## Release benchmarks

Measured with `target/release/fast-decomp` using `--jobs 8` on a 24-thread Linux x86-64 host (`bench --json`, `serve` resident session, `hw-scan`, `hot-trees`, and `selfcheck`):

| Binary | Format / ABI | Size | Functions | Full Bench | Serve Open | Warm Decompile | Peak RSS | Selfcheck |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Linux NVIDIA UVM driver (`.ko`) | ELF64 ET_REL x86-64 | 58.9 MiB | 2,173 | 159.2 ms | 140.8 ms | 0.3 ms | 65.8 MB | PASS |
| Linux NVIDIA frontend driver (`.ko`) | ELF64 ET_REL x86-64 | 1.7 MiB | 204 | 31.4 ms | 26.2 ms | 0.3 ms | 23.1 MB | PASS |
| Linux Qualcomm AI driver (`.ko`) | ELF64 ET_REL x86-64 | 155.6 KiB | 226 | 23.7 ms | 18.2 ms | 0.2 ms | 20.1 MB | PASS |
| Windows PCI bus driver (`.sys`) | PE32+ x86-64 | 462.4 KiB | 1,186 | 64.5 ms | 59.2 ms | 0.7 ms | 35.9 MB | PASS |
| Windows null driver (`.sys`) | PE32+ x86-64 | 7.5 KiB | 12 | 8.0 ms | 6.6 ms | 0.2 ms | 20.1 MB | PASS |
| macOS `/bin/ls` (universal) | Mach-O `arm64e` | 246.6 KiB | 134 | 14.9 ms | 16.1 ms | 0.1 ms | 18.7 MB | PASS |
| macOS `/usr/bin/true` (universal) | Mach-O `arm64e` | 130.1 KiB | 1 | 13.2 ms | 9.9 ms | 0.3 ms | 11.6 MB | PASS |

### Head-to-head vs upstream `fast-decomp` (`b64727a`)

5-run interleaved median (`fast-decomp bench <bin> --jobs 8`, release builds on the same host, 0 verify failures):

| Binary | Format / ABI | Functions | Upstream `b64727a` | `mashbox-decomp` | Peak RSS (up / mb) | Notes |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Linux `/usr/bin/git` (3.9 MiB) | ELF64 x86-64 | 4,703 | 487.6 ms | 481.1 ms | 97.0 / 95.2 MB | Byte-identical C output |
| Linux `/usr/bin/tar` (422 KiB) | ELF64 x86-64 | 767 | 60.6 ms | 58.4 ms | 46.4 / 46.4 MB | Byte-identical C output |
| Linux `/usr/bin/ls` (139 KiB) | ELF64 x86-64 | 292 | 31.0 ms | 34.7 ms | 34.4 / 36.0 MB | Byte-identical C output (9-run median) |
| Windows PCI driver (`.sys`, 462 KiB) | PE32+ x86-64 | 1,186 | 55.7 ms | 54.7 ms | 37.2 / 38.6 MB | Native driver support |
| Linux NVIDIA UVM driver (`.ko`, 58.9 MiB) | ELF64 ET_REL | 2,173 | Unsupported | 153.1 ms | - / 72.1 MB | New format (`ET_REL` relocs) |
| macOS `/bin/ls` (universal, 247 KiB) | Mach-O `arm64e` | 134 | Unsupported | 11.7 ms | - / 20.3 MB | New architecture (AArch64) |

### Head-to-head vs Ghidra headless (`analyzeHeadless`)

Measured on the same 16-thread Linux x86-64 host (`mashbox-decomp` cold process wall time including full decompilation of every function to C and warm best-of-5 vs Ghidra `analyzeHeadless` import + auto-analysis with `-Xmx2G`):

| Binary | Format / Arch | Functions | Ghidra Headless | `mashbox-decomp` Cold / Warm | Peak RSS | Speedup (Cold / Warm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linux Qualcomm AI driver (`.ko`, 156 KiB) | ELF64 ET_REL x86-64 | 226 | 11,340 ms | 63 ms / 13.7 ms | 25.9 MB | 180x / 828x |
| Linux NVIDIA frontend (`.ko`, 1.7 MiB) | ELF64 ET_REL x86-64 | 204 | 19,105 ms | 37 ms / 14.8 ms | 29.6 MB | 516x / 1,291x |
| Windows PCI bus driver (`.sys`, 462 KiB) | PE32+ x86-64 | 1,186 | 21,140 ms | 85 ms / 45.3 ms | 47.4 MB | 249x / 467x |
| macOS `/bin/ls` (universal, 247 KiB) | Mach-O `arm64e` | 134 | 11,679 ms | 18 ms / 13.2 ms | 22.7 MB | 649x / 885x |

Upstream corpus benchmarks (including SQLite, OpenTTD, Node.js, Godot, and Ghidra 12.2 comparisons) are documented in [`docs/BENCHMARK.md`](docs/BENCHMARK.md). Reproduce driver/fixture timings locally with [`extras/bench/bench_vs_ghidra.py`](extras/bench/bench_vs_ghidra.py):

```sh
FAST_DECOMP_BIN=./target/release/fast-decomp python3 extras/bench/bench_vs_ghidra.py --fixtures-dir /path/to/fixtures
```

## Documentation

- [`docs/README.md`](docs/README.md): full index of guides, CLI/protocol references, and compiler/pipeline internals.
- [`docs/AGENTS-WORKFLOW.md`](docs/AGENTS-WORKFLOW.md) and [`docs/MCP-REFERENCE.md`](docs/MCP-REFERENCE.md): end-to-end agent recipes, 8-tool MCP schema reference, CLI flags, and type packs.
- [`docs/reference/CLI.md`](docs/reference/CLI.md), [`docs/reference/SERVE.md`](docs/reference/SERVE.md), [`docs/reference/PROJECT.md`](docs/reference/PROJECT.md): command line, resident JSON protocol, and `.fdproj` project format.
- [`AGENTS.md`](AGENTS.md): build, test, MCP wiring, and contribution guide for coding agents.
- [`extras/skill/SKILL.md`](extras/skill/SKILL.md): compact 4-step reverse-engineering workflow for agents.

## Upstream and license

Based on [DimitriFourny/fast-decomp](https://github.com/DimitriFourny/fast-decomp) by Dimitri Fourny and fast-decomp contributors. Licensed under the [MIT License](LICENSE). Third-party dependencies and library data keep their own notices in [`docs/THIRD-PARTY-NOTICES.md`](docs/THIRD-PARTY-NOTICES.md).
