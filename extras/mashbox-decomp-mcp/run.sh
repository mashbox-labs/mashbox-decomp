#!/usr/bin/env bash
# MCP stdio entry: compact 7-tool multi-binary LRU facade over `mashbox-decomp serve`.
set -euo pipefail
B="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONIOENCODING=utf-8
if [[ -z "${MASHBOX_DECOMP_BIN:-}" && -z "${FAST_DECOMP_BIN:-}" ]]; then
    if [[ -x "$HOME/.local/bin/mashbox-decomp" ]]; then
        export MASHBOX_DECOMP_BIN="$HOME/.local/bin/mashbox-decomp"
    elif [[ -x "$HOME/.local/bin/fast-decomp" ]]; then
        export FAST_DECOMP_BIN="$HOME/.local/bin/fast-decomp"
    fi
fi
exec python3 -uI "$B/server.py" "$@"
