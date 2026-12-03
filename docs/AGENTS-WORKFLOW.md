# Agent Workflows for `mashbox-decomp`

Practical multi-step recipes using the single `md_*` MCP convention. Every call runs against a resident `fast-decomp serve` worker inside the LRU pool so follow-up queries answer in milliseconds.

## 1. First-Pass Binary Triage and Surface Inventory

Open the binary once, pull the top call trees, and inventory network/IPC/endpoint surfaces before reading individual functions.

```json
md_open({"path": "service_client"})
md_query({"action": "hot_trees", "depth": 3, "limit": 10})
md_query({"action": "surface", "limit": 40})
```

`surface` returns categorized matches (`urls`, `routes`, `ipc_paths`, `env_vars`, `network_apis`, `ioctl_hints`) with the referencing functions attached so you can jump straight into `md_decompile` on the exact handler.

## 2. Persistent Struct Recovery and Incremental Refresh

When reversing stripped binaries or unnamed context structs, declare the layout once and anchor it on one function signature. Type propagation updates callers and callees across the binary.

```json
md_annotate({"action": "project_init"})
md_annotate({"action": "load_pack", "name": "linux"})
md_annotate({"action": "types", "decl": "struct SessionCtx { uint32_t magic @ 0x0; uint64_t id @ 0x8; char *url @ 0x10; uint32_t port @ 0x18; };"})
md_annotate({"action": "sig", "target": "0x11a0", "sig": "int open_session(struct SessionCtx *ctx)"})
md_annotate({"action": "changes_since", "since_token": 0})
md_decompile({"target": "0x11a0"})
```

Pass the `token` returned by earlier reads to `changes_since` so you only re-read functions whose C output actually changed.

## 3. Two-Build Patch Diffing

Diff two builds of a binary (symbolled or stripped) to rank changed functions by semantic delta, then pull the unified C diff for top hits.

```json
md_diff({"path_a": "engine_v1", "path_b": "engine_v2", "only_changed": false, "limit": 25})
md_diff({"path_a": "engine_v1", "path_b": "engine_v2", "function": "compute_grid_blocks"})
```

`only_changed: false` includes added and removed functions alongside modified ones.

## 4. Verified IR Deobfuscation, Decrypted Strings, and API Hashes

Run `md_analyze(action="deobf")` on suspicious helpers to simplify MBA arithmetic, flag opaque branches, detect control-flow flattening dispatchers, emulate bounded string decryptors, and resolve API hash constants (`ror13`, `djb2`, `fnv1a_32`, `crc32`, `sdbm`).

```json
md_open({"path": "plugin.bin"})
md_analyze({"action": "deobf", "target": "mba_combine_offsets"})
md_analyze({"action": "deobf", "target": "decode_telemetry_url"})
md_analyze({"action": "deobf", "target": "lookup_plugin_api"})
```

Every MBA simplification is tested across 128 corner and random bit-width vectors; only bit-exact rewrites report `verified: true`.

## 5. Static SSA Program Slicing and Guard Checking

Trace whether inputs flow from sources to sinks and whether a dominating bounds or null check guards the sink block.

```json
md_open({"path": "packet_parser"})
md_analyze({"action": "slice", "mode": "dataflow", "profile": "io-memory"})
md_analyze({"action": "slice", "mode": "backward", "target": "parse_safe_path", "var": "memcpy"})
md_analyze({"action": "slice", "mode": "forward", "target": "read_config", "var": "getenv"})
```

Built-in profiles: `io-memory`, `command-exec`, and `config-flow`. Custom source/sink pairs work via `source` and `sink` comma-separated parameters.

## 6. Differential Execution Coverage and Indirect Call Resolution

For game movement recovery (idle trace vs jump/action trace) or mode dispatchers (normal trace vs recovery trace), diff two `drcov` v2 or JSON traces to isolate functions unique to one execution path and overlay observed indirect-call targets onto decompiled C.

```json
md_open({"path": "dispatcher"})
md_analyze({"action": "trace", "mode": "import", "trace": "trace_normal.json", "name": "normal"})
md_analyze({"action": "trace", "mode": "import", "trace": "trace_recovery.json", "name": "recovery"})
md_analyze({"action": "trace", "mode": "diff", "trace_a": "normal", "trace_b": "recovery"})
md_analyze({"action": "trace", "mode": "annotate", "target": "dispatch", "trace_a": "normal", "trace_b": "recovery"})
```

## 7. Multi-Binary Cross-Referencing

Link client and daemon binaries (or a driver and its userspace library) in one call to find shared symbols, device/pipe paths, and HTTP/WS endpoints.

```json
md_query({"action": "cross_refs", "refs": ["/path/to/client", "/path/to/daemon"], "limit": 50})
```

## 8. Oracle-Verified Compilable C11 Extraction

Extract a function (such as a movement physics integrator or parser helper) along with its local callees into standalone compilable C11 and verify bit-exact equivalence against the IR/AST oracle.

```json
md_open({"path": "game_engine"})
md_analyze({"action": "extract", "target": "step_velocity", "depth": 3, "mode": "compile"})
```

## 9. Patch-Day Annotation Rebase and Signature Inspection

When a new driver or engine build ships, inspect signature/hardening metadata (`sig_info`), preview the migration (`dry_run`), then port your `.fdproj/` onto the new build and inspect only `review_needed`.

```json
md_open({"path": "driver_v2.sys"})
md_hw({"action": "sig_info"})
md_annotate({"action": "migrate", "target": "driver_v1.sys", "prefix": "dry_run"})
md_annotate({"action": "migrate", "target": "driver_v1.sys"})
```
