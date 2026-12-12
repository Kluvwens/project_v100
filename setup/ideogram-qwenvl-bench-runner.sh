#!/usr/bin/env bash
set -euo pipefail
source "$HOME/gemma-ab/ideogram-bench-common.sh"
start_qwenvl
run_t2i
run_edit qwen3vl qvl-edit-base.json
run_edit qwen3vl qvl-edit-hints.json --hints --guards
finish_bench
