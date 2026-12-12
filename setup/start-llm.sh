#!/usr/bin/env bash
# Start llama-server (mistrjirka v100-optimized fork) in tmux session "llm" on :8080, LAN-visible.
# Uses the fork's tested V100 32 GB Qwen3.8-27B preset plus MTP speculative decoding (draft 2: 32 -> 53 tok/s,
# +2.8 GB VRAM). The launcher checks both queues before taking the GPU.
#   bash start-llm.sh [model.gguf]
MODEL=${1:-$HOME/models/llm/Qwen3.8-27B-Q4_K_M.gguf}
# Run on the 32 GB V100 (the 16 GB card enumerates first since 2026-11-24); CUDA0 below is then that card.
# Pinned by UUID so a slot change can't move it. Override: GPU=<uuid or index> bash start-llm.sh
GPU=${GPU:-GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3}

source "$HOME/gpu-handoff.sh" || exit 1
[[ -s $MODEL ]] || { echo "Missing model: $MODEL" >&2; exit 1; }
[[ -x "$HOME/llm/llama-volta/build/bin/llama-server" ]] || { echo "Missing executable: $HOME/llm/llama-volta/build/bin/llama-server" >&2; exit 1; }
gpu_take_for_llm || exit 1

listeners=$(ss -Htln 'sport = :8080') || exit 1
[[ -z $listeners ]] || exit 1
tmux new -d -s llm 9>&- "CUDA_VISIBLE_DEVICES=$GPU $HOME/llm/llama-volta/build/bin/llama-server --model $MODEL --alias qwen \
    --device CUDA0 --split-mode none --gpu-layers all --fit off \
    --ctx-size 131072 --parallel 1 --batch-size 4096 --ubatch-size 4096 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    --jinja --host 0.0.0.0 --port 8080 2>&1 | tee $HOME/llm/server.log"

for _ in $(seq 1 90); do
    curl -s -m 2 http://127.0.0.1:8080/health | grep -q ok && { echo "llama-server up: $MODEL"; exit 0; }
    sleep 2
done
echo "llama-server did not come up; last log lines:"
tail -20 "$HOME/llm/server.log"
exit 1
