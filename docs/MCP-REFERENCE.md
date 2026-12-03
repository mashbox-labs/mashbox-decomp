# MCP and CLI Reference

`mashbox-decomp` provides one unified CLI binary (`fast-decomp`) and one zero-dependency Python 3 stdio MCP server (`extras/mashbox-decomp-mcp/server.py`). The MCP server implements protocol revisions `2024-11-05` through `2026-07-28` (including `server/discover` and stateless per-request version headers) and keeps the full 8-tool `tools/list` schema under 1,100 tokens.

## Environment Variables

| Variable | Default | Range | Purpose |
| --- | --- | --- | --- |
| `MASHBOX_DECOMP_BIN` / `FAST_DECOMP_BIN` | auto-detected | path | Path to `fast-decomp` release binary. |
| `FAST_DECOMP_JOBS` | `4` | `1..FAST_DECOMP_MAX_JOBS` | Default worker threads per opened binary. |
| `FAST_DECOMP_MAX_JOBS` | `8` | `1..64` | Hard cap on `--jobs` per worker so background analysis does not starve co-located workloads. |
| `MASHBOX_DECOMP_MAX_WORKERS` / `FAST_DECOMP_MAX_WORKERS` | `3` | `1..8` | Maximum concurrent resident `serve` workers in the LRU pool. |
| `FAST_DECOMP_IDLE_SEC` | `600` | `0+` | Reap workers idle longer than N seconds before each tool call (`0` disables). |

## MCP Tools (8 Tools, `md_*` Convention)

### `md_open`
Opens or switches the active binary in the LRU pool. Reuses an existing worker when canonical path, file mtime, and file size match.
- Required: `path`
- Optional: `project` (existing `.fdproj` directory), `jobs` (integer, capped by `FAST_DECOMP_MAX_JOBS`)
- Returns: `{reused, path, jobs, pool, driver_hint, info}`

### `md_decompile`
Decompiles one function (`depth=0`, default) with signature/caller/callee/string facts and inline register defs, or a multi-layer call tree (`depth=1..5`).
- Required: `target` (function name in any form or `0x` address)
- Optional: `path`, `addresses` (bool), `max_bytes`, `offset`, `depth`, `direction` (`callees`/`callers`/`both`), `max_functions`, `rank_by` (`activity`/`bfs`)

### `md_disasm`
Disassembles one function block-by-block (x86-64 via `iced-x86` or AArch64).
- Required: `target`
- Optional: `path`, `max_bytes`, `offset`

### `md_query`
Read-only queries against the open resident session (or across open pool binaries for `cross_refs`).
- Required: `action`
- Actions:
  - `info`, `functions` (`query`: substring, `re:...`, `class:...`, `flag:...`, `source:...`), `strings` (`query`: substring or `re:...`), `xrefs` (`query`: func, `0x...`, `str:...`, `class:...`, `global:...`), `callers`, `callees`, `common_refs` (`refs`: array of `{function|address|string|global|class}`), `globals`, `classes`, `vtables`, `class`, `defs`, `hot_trees` (`query`: `all`/`entry`/`hub`), `call_path` (`query`: `A->B`, `decompile`: bool)
  - `surface`: extracts `urls`, `routes`, `ipc_paths`, `env_vars`, `network_apis` (with batch-resolved direct callers), and `ioctl_hints`. Filter `query` by category name or substring.
  - `cross_refs`: compares all open binaries in the LRU pool (or `refs: [path1, path2]`) for shared non-boilerplate symbols, IPC/device paths, and URL/route endpoints.
- Optional: `query`, `limit` (MCP default `30`, max `500`; resident `serve` session supports up to `5000`), `cursor`, `depth`, `refs`, `to`, `decompile`, `path`

### `md_hw`
Hardware, driver, memory, GPU/firmware container, and read-only code-signature/hardening inspection.
- Required: `action` in `hw_scan`, `search_const`, `search_bytes`, `read_mem`, `inspect_container`, `sig_info`
- `sig_info`: returns PE Authenticode/checksum/CFG/HVCI flags, Linux `.ko` module signatures and `.modinfo`/RELRO/NX/PIE, or macOS Mach-O `LC_CODE_SIGNATURE` Team ID, CDHash, and entitlements (read-only).
- Optional: `query`, `value`, `min_val`, `max_val`, `address`, `length`, `fmt` (`hex`/`u8`/`u16`/`u32`/`u64`/`ptrs`/`ascii`/`utf16`), `limit`, `path`

### `md_annotate`
Persists discoveries into `<binary>.fdproj/`, migrates projects across builds, and reloads the resident session live.
- Required: `action`
- Actions:
  - `project_init`, `project_status`, `changes_since` (`since_token`)
  - `load_pack`: loads curated C struct pack (`name`: `wdk`, `linux`, or `posix_net`) from `presets/types/`; auto-initializes `.fdproj` if missing.
  - `types` (`decl`: C struct/enum/typedef declarations; explicit offsets use `@ 0xOFFSET`, e.g. `struct Ctx { uint32_t magic @ 0x0; uint64_t sid @ 0x8; };`)
  - `field` (`target`: struct name or `Struct+0x10`, `offset`, `name`, `decl`: C field type)
  - `rename` (`target`: func or `global:0x...`, `name`)
  - `sig` (`target`, `sig`: C prototype, optional `name` to rename in the same call)
  - `comment` (`target`: func, `line:0x...`, or `global:0x...`, `comment`)
  - `import_defs` (`header_path` or `header_text`, optional `prefix`, `name`)
  - `migrate` (`target`: path to old binary build, optional `header_path`: old `.fdproj` dir, optional `prefix`: `dry_run` or `force`). Ports annotations, `types.h`, and `defs.jsonl` onto the open binary and lists modified functions in `review_needed`.

### `md_diff`
Two-binary structural and semantic diff (returns JSON), or per-function unified C diff when `function` is set (returns unified diff text).
- Required: `path_a`, `path_b`
- Optional: `function`, `only_changed` (bool, default `true`), `limit` (default `50`)

### `md_analyze`
Resident IR deobfuscation, SSA slicing/dataflow, dynamic trace analysis, and oracle-verified C11 extraction (runs directly inside the open `serve` session).
- Required: `action` in `deobf`, `slice`, `trace`, `extract`
- `deobf`: `target` (required), optional `path`. Returns JSON `{function_name, function_va, mba_rewrites, opaque_branches, cff, decoded_strings, resolved_hashes, summary}`.
- `slice`: optional `target`, `mode` (`backward`/`forward`/`dataflow`), `var`, `profile` (`io-memory`/`command-exec`/`config-flow`), `source` (CSV), `sink` (CSV), `depth`, `limit`, `path`. Returns JSON `{mode, function_name, function_va, profile, slice_nodes, dataflow_paths, summary}`. For size-bearing sinks (`memcpy`, `malloc`, etc.), `guarded: true` requires an upper-bound/range check rather than a lower-bound `>= 1` check.
- `trace`: `mode` (`import`/`diff`/`annotate`), `trace`, `trace_a`, `trace_b` (each accepts either a file path or a previously imported trace name), `name`, `target` (for `annotate`), `path`. `import` and `diff` return JSON (`import` persists normalized JSON into `<binary>.fdproj/traces/<name>.json`); `annotate` returns plain C text overlaid with coverage and observed indirect-call targets.
- `extract`: `target` (required), optional `depth` (default `3`), `limit` (max functions, default `16`), `mode` (`compile` to run `cc -std=c11 -fsyntax-only`, `no_verify` to skip oracle checks), `path`. Returns JSON `{root_function, root_va, functions, external_deps, verdict, compiles_cleanly, c_source, summary}`.

## New CLI Subcommands

```sh
fast-decomp deobf FILE (--function NAME | --address VA) [--no-mba] [--no-opaque] [--no-cff] [--emu-strings] [--resolve-hashes] [--json] [--jobs N]
fast-decomp slice FILE [--function NAME | --address VA] [--direction backward|forward|dataflow] [--var NAME] [--profile io-memory|command-exec|config-flow] [--source CSV] [--sink CSV] [--depth N] [--limit N] [--json] [--jobs N]
fast-decomp trace FILE (import|diff|annotate) [--trace PATH] [--trace-a PATH] [--trace-b PATH] [--name LABEL] [--function NAME | --address VA] [--json] [--jobs N]
fast-decomp extract FILE (--function NAME | --address VA) [--depth N] [--max-functions N] [--no-verify] [--vectors N] [--compile-check] [--out PATH] [--json] [--jobs N]
fast-decomp migrate OLD_BIN NEW_BIN [--old-project DIR] [--new-project DIR] [--min-confidence F] [--dry-run] [--force] [--json] [--jobs N]
fast-decomp sig-info FILE [--json]
```

## Curated C Type Packs (`presets/types/`)

- `wdk.h`: `UNICODE_STRING`, `LIST_ENTRY`, `OBJECT_ATTRIBUTES`, `IO_STATUS_BLOCK`, `IO_STACK_LOCATION`, `IRP`, `DEVICE_OBJECT`, `DRIVER_OBJECT`
- `linux.h`: `list_head`, `iovec`, `sockaddr_in`, `msghdr`, `epoll_event`, `timespec`
- `posix_net.h`: `tlv_header`, `http_request_ctx`, `ring_buffer`
