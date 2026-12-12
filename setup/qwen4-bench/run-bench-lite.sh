#!/usr/bin/env bash
# Preserve the old command name while sharing all the full runner's checks.
set -euo pipefail
LITE=1 exec bash "$HOME/llm/bench/run-bench.sh" "$@"
