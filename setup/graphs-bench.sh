#!/bin/bash
# Time /imagine jobs on the 16 GB card's ComfyUI (:8189): each model 3 times in a row (seeds 42-44, square, fast; the
# first run includes loading), reading "Prompt executed in" from ~/comfy16.log. Used to A/B ComfyUI's
# --fast diffusion_graphs (CUDA graphs for Qwen Image 2.1 and Krea 2, v0.49.0).
#   bash ~/graphs-bench.sh TAG [model ...]      -> ~/discord-bot/test-out.gb-TAG/ + times on stdout
set -u
TAG=${1:?usage: graphs-bench.sh TAG [model ...]}; shift
MODELS=("$@"); [[ ${#MODELS[@]} -eq 0 ]] && MODELS=(qwen21 qwen21base noctq omni kroma wulver)
cd ~/discord-bot
OUT=~/discord-bot/test-out.gb-$TAG; mkdir -p "$OUT"
PROMPT="A red fox in a knitted scarf reading a book under a street lamp on a snowy evening, cinematic light"
for m in "${MODELS[@]}"; do
    times=()
    for i in 1 2 3; do
        n=$(grep -c "Prompt executed in" ~/comfy16.log 2>/dev/null || true)
        n=${n:-0}
        if err=$(SEED=$((41 + i)) TEST_OUT=$OUT COMFY_URL=http://127.0.0.1:8189 venv/bin/python test-graphs.py imagine "$m" "$PROMPT" square 2>&1); then
            mv "$OUT/imagine-$m-fast-square.png" "$OUT/$m-$i.png" 2>/dev/null
            t=$(grep "Prompt executed in" ~/comfy16.log | sed -n "$((n + 1))p" | grep -oE "[0-9.]+ seconds" | cut -d' ' -f1)
            times+=("${t:-FAIL}")
        else
            printf "  %s run %d failed: %s\n" "$m" "$i" "$(printf '%s\n' "$err" | tail -n 3 | tr '\n' ' ')" >&2
            times+=(FAIL)
        fi
    done
    printf "%-12s %s\n" "$m" "${times[*]}"
done
