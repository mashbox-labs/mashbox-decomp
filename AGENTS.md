# AGENTS.md

Operational guide for coding and reverse-engineering agents working in `mashbox-decomp`.

## Workspace overview

`mashbox-decomp` is a Rust workspace (soft fork of `DimitriFourny/fast-decomp`) organized into focused crates under `crates/`:

- `fd-image`: PE32+, ELF64 (linked and `ET_REL` `.ko`/`.ko.zst`/`.ko.xz`), Mach-O (`x86_64`, `arm64`, `arm64e` universal).
- `fd-x86` / `fd-arm64`: instruction decoders, ISA descriptors, and IR lifters.
- `fd-discover`, `fd-ir`, `fd-opt`, `fd-analysis`, `fd-structure`: CFG recovery, SSA optimization, interface/type analysis, and control-flow structuring.
- `fd-emit`: AST lowering and C printer (including inline `/* NAME */` constant annotations via `Names::constant_comment`).
- `fd-project`: `<binary>.fdproj/` reader/writer (`project.toml`, `annotations.jsonl`, `types.h`, `defs.jsonl`).
- `fd-pipeline`: whole-program driver, resident session (`Resident`), hardware scanner (`hw_scan`), and multi-layer call-tree explorer (`decompile_tree`, `hot_trees`, `call_path`).
- `fd-diff`: structural and semantic two-binary differ.
- `fd-containers`: GPU and firmware container inspector (CUDA fatbin/cubin/PTX, AMDGPU/HSACO, Clang offload bundles, PCI Option ROM, NVIDIA VBIOS BIT).
- `fd-cli`: the `fast-decomp` CLI, `serve` JSONL daemon, and native `mcp` command.
- `extras/mashbox-decomp-mcp/`: zero-dependency 7-tool multi-binary LRU-pooled MCP stdio server (`server.py`, `run.sh`, `test_mcp.py`).
- `extras/skill/SKILL.md`: reverse-engineering workflow skill for agents.
- `extras/bench/bench_vs_ghidra.py`: reproducible Markdown/JSON benchmark runner.

## Build and test

```sh
# Release binary
cargo build --release

# Formatting and lints (workspace denies unsafe_code and unused_must_use)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# Rust tests
cargo test --workspace

# MCP end-to-end test suite (uses synthetic compiled C fixtures; requires cc/gcc/clang)
FAST_DECOMP_BIN=./target/release/fast-decomp python3 extras/mashbox-decomp-mcp/test_mcp.py
```

## Using the 7-tool MCP server

Connect any stdio MCP client to `extras/mashbox-decomp-mcp/run.sh` with `FAST_DECOMP_BIN` (or `MASHBOX_DECOMP_BIN`) pointing to the compiled binary:

1. `md_open(path, project?, jobs?)`: opens or switches a binary in the 3-slot LRU worker pool.
2. `md_query(action, query?, limit?, cursor?, depth?, refs?, to?, decompile?, path?)`: runs `info`, `functions`, `strings`, `xrefs`, `callers`, `callees`, `common_refs`, `globals`, `classes`, `vtables`, `class`, `defs`, `hot_trees`, `call_path`.
3. `md_hw(action, query?, value?, min_val?, max_val?, address?, length?, fmt?, limit?, path?)`: runs `hw_scan`, `search_const`, `search_bytes`, `read_mem`, `inspect_container`.
4. `md_decompile(target, path?, addresses?, max_bytes?, offset?, depth?, direction?, max_functions?, rank_by?)`: single-function C (`depth=0`) with facts and inline register defs, or multi-layer hot call tree (`depth=1..5`).
5. `md_disasm(target, path?, max_bytes?, offset?)`: exact disassembly window.
6. `md_annotate(action, target?, name?, sig?, decl?, comment?, header_path?, header_text?, prefix?, since_token?, path?)`: persists project edits (`project_init`, `import_defs`, `types`, `rename`, `sig`, `comment`, `changes_since`, `project_status`).
7. `md_diff(path_a, path_b, function?, only_changed?, limit?)`: two-binary semantic diff or per-function unified C diff.

Keep the MCP surface strictly at 7 tools and under 1,100 schema tokens (`test_mcp.py` enforces this budget automatically).

## Soft-fork contribution hygiene

- Keep changes modular and additive so rebasing onto `upstream/main` (`DimitriFourny/fast-decomp`) stays low-conflict.
- Do not introduce `unsafe` code (`unsafe_code = "deny"` is enforced workspace-wide).
- Keep all tests self-contained with synthetic fixtures or parameterized via CLI flags and environment variables; never commit host-specific paths, private binaries, or credentials.
- Run `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test`, and `test_mcp.py` before committing.
