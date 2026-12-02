---
name: mashbox-decomp
description: Static binary and kernel driver reverse engineering with the 7-tool mashbox-decomp MCP server (x86-64, AArch64/Apple Silicon, ELF, PE, Mach-O, Linux .ko/.ko.zst/.ko.xz, Windows .sys, multi-layer hot call trees, C register header import, GPU containers, and two-binary diff). Use when reversing binaries, GPU/PCIe drivers, firmware, Apple frameworks, or patch-diffing.
---

# mashbox-decomp Agent Workflow

`mashbox-decomp` exposes a compact 7-tool MCP facade backed by an LRU pool of up to 3 resident workers. Switching between two drivers or libraries is instant, and every decompiled function includes signature, caller/callee, and string facts plus inline register macro names from imported C headers.

## The 4-Step Workflow

1. **Open** the binary into the resident LRU pool:
   ```json
   md_open({"path": "/path/to/target.ko"})
   ```
2. **Orient in 1 to 2 calls** using hot call trees, hardware scan, or string/constant queries before reading individual functions:
   ```json
   md_query({"action": "hot_trees", "depth": 3, "limit": 10})
   md_hw({"action": "hw_scan", "limit": 25})
   md_query({"action": "strings", "query": "ioctl", "limit": 30})
   ```
3. **Deep-decompile in 1 call** to pull an entire hot branch (ASCII heatmap plus bundled C) instead of walking callees one by one:
   ```json
   md_decompile({"target": "uvm_ioctl", "depth": 3, "max_functions": 12, "rank_by": "activity"})
   ```
   Trace a path from an entry point to a callee or imported API in one shot:
   ```json
   md_query({"action": "call_path", "query": "driver_entry->MmMapIoSpace", "depth": 8, "decompile": true})
   ```
   Use `depth: 0` (default) for a single function with full facts, or `md_disasm` for exact instruction disassembly.
4. **Annotate, import headers, and diff** to persist findings in `<binary>.fdproj/` and track changed functions with `changes_since`:
   ```json
   md_annotate({"action": "project_init"})
   md_annotate({"action": "import_defs", "header_path": "/path/to/regs.h", "prefix": "NV_"})
   md_annotate({"action": "types", "decl": "struct Device { uint32_t id @ 0x0; uint64_t bar0 @ 0x10; };"})
   md_annotate({"action": "sig", "target": "sub_1400", "sig": "int init_dev(struct Device *dev)"})
   md_annotate({"action": "rename", "target": "sub_1400", "name": "init_dev"})
   md_annotate({"action": "changes_since", "since_token": 0})
   ```

## Tool Reference (7 Tools)

| Tool | Purpose | Key Actions / Parameters |
| --- | --- | --- |
| `md_open` | Open/switch binary in LRU pool (ELF, PE, Mach-O, `.ko`/`.ko.zst`/`.ko.xz`, `.sys`) | `path`, optional `project`, `jobs` |
| `md_decompile` | Single C function (`depth=0`) or multi-layer hot tree (`depth=1..5`) | `target`, `depth`, `direction` (`callees`/`callers`/`both`), `max_functions`, `rank_by` (`activity`/`bfs`), `addresses`, `offset` |
| `md_disasm` | Exact disassembly window (x86-64 and AArch64) | `target`, `max_bytes`, `offset` |
| `md_query` | Read-only index, graphs, defs, and paths | `info`, `functions`, `strings`, `xrefs`, `callers`, `callees`, `common_refs`, `globals`, `classes`, `vtables`, `class`, `defs`, `hot_trees` (`query`: `all`/`entry`/`hub`), `call_path` (`query`: `A->B`, `decompile`) |
| `md_hw` | Hardware, driver, and GPU container RE | `hw_scan`, `search_const` (`value` or `min_val`/`max_val`), `search_bytes` (hex pattern with `??`), `read_mem` (`fmt`: `hex`/`u8`/`u16`/`u32`/`u64`/`ptrs`/`ascii`/`utf16`), `inspect_container` (CUDA fatbin/cubin/PTX, AMDGPU/HSACO, PCI ROM/VBIOS) |
| `md_annotate` | Persistent `.fdproj` edits and header import | `project_init`, `import_defs`, `types`, `rename`, `sig`, `comment`, `changes_since`, `project_status` |
| `md_diff` | Two-binary semantic structural diff or per-function unified C diff | `path_a`, `path_b`, optional `function`, `only_changed`, `limit` |

## Recipes

### 1. GPU and PCIe Kernel Drivers (`.ko` / `.ko.zst` / `.sys`)
```json
md_open({"path": "nvidia-uvm.ko"})
md_hw({"action": "hw_scan", "limit": 25})
md_hw({"action": "search_const", "min_val": "0x100000", "max_val": "0x1fffff"})
md_annotate({"action": "project_init"})
md_annotate({"action": "import_defs", "header_path": "include/hw/dev_pmc.h", "prefix": "NV_"})
md_query({"action": "defs", "query": "0x10200c"})
md_decompile({"target": "uvm_ioctl", "depth": 2, "rank_by": "activity"})
```
Non-trivial register offsets and IOCTL codes automatically print inline as `0x10200c /* NV_PMC_BOOT_0 */`. Trivial constants (`0..15`) are skipped by default.

### 2. GPU Containers, VBIOS, FPGA, and MMIO Dispatchers
```json
md_hw({"action": "inspect_container", "path": "vbios.rom"})
md_hw({"action": "inspect_container", "path": "libcuda_kernel.so", "query": "extract:/tmp/slices"})
md_open({"path": "fpga_drv.sys"})
md_hw({"action": "search_const", "value": "0x8004667e"})
md_hw({"action": "search_bytes", "query": "0f 30 ?? ??"})
md_hw({"action": "read_mem", "address": "0x140020000", "length": 128, "fmt": "ptrs"})
```

### 3. Apple Silicon (`arm64` / `arm64e`) Mach-O Binaries and Frameworks
```json
md_open({"path": "AppleNeuralEngine.framework/AppleNeuralEngine"})
md_query({"action": "hot_trees", "depth": 3, "query": "entry"})
md_query({"action": "classes", "query": "ANE"})
md_decompile({"target": "sub_100004200", "depth": 2})
```

### 4. Bug Bounty and Patch Diffing
```json
md_diff({"path_a": "driver_v1.sys", "path_b": "driver_v2.sys", "only_changed": true, "limit": 30})
md_diff({"path_a": "driver_v1.sys", "path_b": "driver_v2.sys", "function": "parse_ioctl"})
md_query({"action": "call_path", "query": "DriverEntry->parse_ioctl", "depth": 8, "decompile": true, "path": "driver_v1.sys"})
```

## Token-Efficiency Tips

- Start with `md_query("hot_trees")` and `md_decompile(target, depth=3)` instead of issuing dozens of single-function calls.
- Use `md_query("xrefs", query="str:...")` or `md_query("common_refs", refs=[...])` to jump straight to functions combining two strings or APIs.
- Use `md_query("functions", query="re:^nv_.*ioctl$")` for regex search, `class:Foo` for class methods, or `flag:noreturn` for discovery flags.
- Pass `since_token` from your last read to `md_annotate("changes_since")` after renaming or adding structs/defs so you only re-read functions whose C output changed.
