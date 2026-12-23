#!/usr/bin/env bash
# (Re)start llama-server (mistrjirka v100-optimized fork) in tmux session "llm" on :8080, LAN-visible.
# Uses the fork's tested V100 32 GB Qwen3.8-27B preset plus MTP speculative decoding (draft 2: 32 -> 53 tok/s,
# +2.8 GB VRAM). Stop ComfyUI first: both won't fit in VRAM.
#   bash start-llm.sh [model.gguf]     (the default, Qwen3.8-27B, was deleted 2026-12-22: pass a model)
MODEL=${1:-$HOME/models/llm/Qwen3.8-27B-Q4_K_M.gguf}
# Run on the 32 GB V100 (the 16 GB card enumerates first since 2026-11-24); CUDA0 below is then that card.
# Pinned by UUID so a slot change can't move it. Override: GPU=<uuid or index> bash start-llm.sh
GPU=${GPU:-GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3}

tmux kill-session -t =llm 2>/dev/null
# wait until whatever served :8080 (ninfer, RustingStrata or llama-server) has let go of the port
for _ in $(seq 1 40); do
    ss -Htln 'sport = :8080' | grep -q . || break
    sleep 0.5
done
rm -f "$HOME/llm/server.log"
tmux new -d -s llm "CUDA_VISIBLE_DEVICES=$GPU $HOME/llm/llama-volta/build/bin/llama-server --model $MODEL --alias qwen \
    --device CUDA0 --split-mode none --gpu-layers all --fit off \
    --ctx-size 131072 --parallel 1 --batch-size 4096 --ubatch-size 4096 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    --jinja --host 0.0.0.0 --port 8080 2>&1 | tee $HOME/llm/server.log"

for _ in $(seq 1 90); do
    if ! tmux has-session -t =llm 2>/dev/null; then
        echo "llama-server exited early; last log lines:"
        tail -20 "$HOME/llm/server.log"
        exit 1
    fi
    curl -s -m 2 http://127.0.0.1:8080/health | grep -q ok && { echo "llama-server up: $MODEL"; exit 0; }
    sleep 2
done
echo "llama-server did not come up; last log lines:"
tail -20 "$HOME/llm/server.log"
exit 1
