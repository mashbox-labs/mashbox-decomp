---
name: mashbox-decomp
description: Static binary, game engine, and kernel driver reverse engineering with the 8-tool mashbox-decomp MCP server (x86-64, AArch64/Apple Silicon, ELF, PE, Mach-O, Linux .ko/.ko.zst/.ko.xz, Windows .sys, hot call trees, C register header import, C type packs, GPU containers, two-binary diff, verified IR deobfuscation, SSA dataflow slicing, dynamic trace diff, and endpoint surface inventory). Use when reversing binaries, games, drivers, firmware, Apple frameworks, or patch-diffing.
---

# mashbox-decomp Agent Workflow

`mashbox-decomp` exposes one compact 8-tool MCP facade (`<= 1,100` schema tokens) backed by an LRU pool of up to 3 resident workers (default 4 threads per worker, capped by `FAST_DECOMP_MAX_JOBS`, with idle reaping). Switching between two binaries is instant, and every decompiled function includes signature, caller/callee, and string facts plus inline register macro names from imported C headers.

## The 4-Step Workflow

1. **Open** the binary into the resident LRU pool:
   ```json
   md_open({"path": "/path/to/target.bin"})
   ```
2. **Orient in 1 to 2 calls** using hot call trees, hardware scan, endpoint surface inventory, or string/constant queries before reading individual functions:
   ```json
   md_query({"action": "hot_trees", "depth": 3, "limit": 10})
   md_query({"action": "surface", "limit": 30})
   md_hw({"action": "hw_scan", "limit": 25})
   md_query({"action": "strings", "query": "ioctl", "limit": 30})
   ```
3. **Deep-decompile and analyze in 1 call** to pull an entire hot branch, run verified IR deobfuscation, trace SSA dataflow and bounds guards, or diff dynamic execution traces:
   ```json
   md_decompile({"target": "uvm_ioctl", "depth": 3, "max_functions": 12, "rank_by": "activity"})
   md_query({"action": "call_path", "query": "driver_entry->MmMapIoSpace", "depth": 8, "decompile": true})
   md_analyze({"action": "deobf", "target": "decode_payload"})
   md_analyze({"action": "slice", "mode": "dataflow", "profile": "io-memory"})
   md_analyze({"action": "trace", "mode": "diff", "trace_a": "idle.json", "trace_b": "action.json"})
   ```
   Use `depth: 0` (default) for a single function with full facts, or `md_disasm` for exact instruction disassembly.
4. **Annotate, load type packs, import headers, and diff** to persist findings in `<binary>.fdproj/` and track changed functions with `changes_since`:
   ```json
   md_annotate({"action": "project_init"})
   md_annotate({"action": "load_pack", "name": "linux"})
   md_annotate({"action": "import_defs", "header_path": "/path/to/regs.h", "prefix": "NV_"})
   md_annotate({"action": "types", "decl": "struct Device { uint32_t id @ 0x0; uint64_t bar0 @ 0x10; };"})
   md_annotate({"action": "field", "target": "Device", "offset": "0x18", "name": "flags", "decl": "uint32_t"})
   md_annotate({"action": "sig", "target": "sub_1400", "sig": "int init_dev(struct Device *dev)"})
   md_annotate({"action": "rename", "target": "sub_1400", "name": "init_dev"})
   md_annotate({"action": "changes_since", "since_token": 0})
   ```

## Tool Reference (8 Tools)

| Tool | Purpose | Key Actions / Parameters |
| --- | --- | --- |
| `md_open` | Open/switch binary in LRU pool (ELF, PE, Mach-O, `.ko`/`.ko.zst`/`.ko.xz`, `.sys`) | `path`, optional `project`, `jobs` |
| `md_decompile` | Single C function (`depth=0`) or multi-layer hot tree (`depth=1..5`) | `target`, `depth`, `direction` (`callees`/`callers`/`both`), `max_functions`, `rank_by` (`activity`/`bfs`), `addresses`, `offset` |
| `md_disasm` | Exact disassembly window (x86-64 and AArch64) | `target`, `max_bytes`, `offset` |
| `md_query` | Read-only index, graphs, surface endpoints, cross-binary refs, defs, and paths | `info`, `functions`, `strings`, `xrefs`, `callers`, `callees`, `common_refs`, `globals`, `classes`, `vtables`, `class`, `defs`, `hot_trees`, `call_path` (`query`: `A->B`, `decompile`), `surface` (`urls`/`routes`/`ipc_paths`/`env_vars`/`network_apis`/`ioctl_hints`), `cross_refs` |
| `md_hw` | Hardware, driver, container, and signature RE | `hw_scan`, `search_const` (`value` or `min_val`/`max_val`), `search_bytes` (hex pattern with `??`), `read_mem` (`fmt`: `hex`/`u8`/`u16`/`u32`/`u64`/`ptrs`/`ascii`/`utf16`), `inspect_container` (CUDA fatbin/cubin/PTX, AMDGPU/HSACO, PCI ROM/VBIOS), `sig_info` (PE Authenticode/HVCI, `.ko` module sig, Mach-O `LC_CODE_SIGNATURE`/entitlements) |
| `md_annotate` | Persistent `.fdproj` edits, type packs, header import, and patch-day rebase | `project_init`, `load_pack` (`wdk`/`linux`/`posix_net`), `import_defs`, `types`, `field`, `rename`, `sig` (accepts optional `name`), `comment`, `changes_since`, `project_status`, `migrate` (`target`: old binary path, optional `prefix`: `dry_run`/`force`) |
| `md_diff` | Two-binary semantic structural diff or per-function unified C diff | `path_a`, `path_b`, optional `function`, `only_changed`, `limit` |
| `md_analyze` | Verified IR deobfuscation, SSA slicing, dynamic traces, and C11 extraction | `deobf` (`target`), `slice` (`mode`: `backward`/`forward`/`dataflow`, `target`, `var`, `profile`: `io-memory`/`command-exec`/`config-flow`, `source`, `sink`, `depth`), `trace` (`mode`: `import`/`diff`/`annotate`, `trace`, `trace_a`, `trace_b`, `target`, `name`), `extract` (`target`, optional `depth`, `limit`, `mode`: `compile`/`no_verify`) |

## Recipes

### 1. GPU and PCIe Kernel Drivers (`.ko` / `.ko.zst` / `.sys`)
```json
md_open({"path": "nvidia-uvm.ko"})
md_hw({"action": "hw_scan", "limit": 25})
md_hw({"action": "search_const", "min_val": "0x100000", "max_val": "0x1fffff"})
md_annotate({"action": "project_init"})
md_annotate({"action": "load_pack", "name": "linux"})
md_annotate({"action": "import_defs", "header_path": "include/hw/dev_pmc.h", "prefix": "NV_"})
md_query({"action": "defs", "query": "0x10200c"})
md_decompile({"target": "uvm_ioctl", "depth": 2, "rank_by": "activity"})
```

### 2. Two-Build Patch Diffing
```json
md_diff({"path_a": "build_v1", "path_b": "build_v2", "only_changed": false, "limit": 30})
md_diff({"path_a": "build_v1", "path_b": "build_v2", "function": "compute_grid_blocks"})
```

### 3. Verified Deobfuscation, Decrypted Strings, and API Hashes
```json
md_open({"path": "plugin.bin"})
md_analyze({"action": "deobf", "target": "decode_telemetry_url"})
md_analyze({"action": "deobf", "target": "lookup_plugin_api"})
```
Returns verified MBA rewrites (`verified: true` after 128-vector bit-exact checks), proven opaque branches, CFF dispatchers, reconstructed stack/XOR/rolling-key strings, and resolved API hashes (`ror13`, `djb2`, `fnv1a_32`, `crc32`, `sdbm`).

### 4. Static SSA Dataflow and Guard Checking
```json
md_open({"path": "parser.bin"})
md_analyze({"action": "slice", "mode": "dataflow", "profile": "io-memory"})
md_analyze({"action": "slice", "mode": "backward", "target": "parse_safe_path", "var": "memcpy"})
```
Each reported path includes `call_chain`, dominating `guards`, `guarded` (`true` or `false`), and `confidence` (`proven` for direct SSA flow, `likely` for stack/memory alias or inter-procedural forwarding).

### 5. Game Engine Motion Recovery and Differential Trace Coverage
```json
md_open({"path": "game_or_dispatcher.bin"})
md_analyze({"action": "trace", "mode": "diff", "trace_a": "trace_idle.json", "trace_b": "trace_jump.json"})
md_analyze({"action": "trace", "mode": "annotate", "target": "dispatch", "trace_a": "trace_idle.json", "trace_b": "trace_jump.json"})
```
Supports both DynamoRIO `drcov` v2 (binary and ASCII) and JSON traces with observed indirect-call / vtable edges.

### 6. Client Endpoint Surface and Stripped Struct Recovery
```json
md_open({"path": "client.bin"})
md_query({"action": "surface", "limit": 50})
md_annotate({"action": "project_init"})
md_annotate({"action": "types", "decl": "struct ClientCtx { uint32_t magic @ 0x0; uint64_t session_id @ 0x8; char *endpoint @ 0x10; uint32_t port @ 0x18; };"})
md_annotate({"action": "sig", "target": "0x11a0", "sig": "int init_client(struct ClientCtx *ctx)"})
md_decompile({"target": "0x11a0"})
```

## Token-Efficiency and Resource Hygiene

- Start with `md_query("hot_trees")` or `md_query("surface")` before reading individual functions.
- Pass `since_token` to `md_annotate("changes_since")` after renaming or adding structs/defs so you only re-read functions whose C output changed.
- Tune worker resource caps via environment variables: `FAST_DECOMP_JOBS` (default `4`), `FAST_DECOMP_MAX_JOBS` (default `8`), `MASHBOX_DECOMP_MAX_WORKERS` (default `3`), and `FAST_DECOMP_IDLE_SEC` (default `600`).
