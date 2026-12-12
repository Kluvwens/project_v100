#!/usr/bin/env bash
set -euo pipefail
source "$HOME/gemma-ab/ideogram-bench-common.sh"
# Historical two-model comparison. Both models must be present before taking the GPU.
G=$HOME/models/llm/gemma4-e4b-hauhau
gm=$G/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf
gp=$G/mmproj-Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-f16.gguf
q=/mnt/hdd/llm/ideogram46-magic
begin_bench "$gm" "$gp" "$q/magic-q4_k_m.gguf" "$q/magic-mmproj-f16.gguf" ideogram-edit-bench.py
serve -m "$q/magic-q4_k_m.gguf" --mmproj "$q/magic-mmproj-f16.gguf"
run_edit qwen edit-qwen.json
serve -m "$gm" --mmproj "$gp" --jinja --reasoning-budget 0
run_edit gemma edit-gemma-base.json
run_edit gemma edit-gemma-hints.json --hints --guards
run_edit gemma edit-gemma-look.json --look --hints --guards
serve -m "$gm" --mmproj "$gp" --jinja --reasoning-budget 0 --image-min-tokens 1120 --image-max-tokens 1120
run_edit gemma edit-gemma-look-hires.json --look --hints --guards
finish_bench
