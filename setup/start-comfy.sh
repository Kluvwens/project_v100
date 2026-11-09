#!/usr/bin/env bash
# (Re)start ComfyUI in tmux session "comfy", listening on the LAN.
# Extra args are passed through to ComfyUI, e.g.:  bash start-comfy.sh --fp16-unet
# --fp16-unet: the V100 has no native bf16, and without it ComfyUI falls back to fp32 (very slow).
ARGS=("$@")
[[ ${#ARGS[@]} -eq 0 ]] && ARGS=(--fp16-unet)

tmux kill-session -t comfy 2>/dev/null && sleep 2
[[ -f ~/comfy.log ]] && mv ~/comfy.log ~/comfy.prev.log
# TORCHINDUCTOR_COMPILE_THREADS=1: v100_fp16's few fused kernels compile in-process instead of through a pool of
# 12 workers that then stays resident (~0.5 GB RAM)
tmux new -d -s comfy "cd ~/ComfyUI && TORCHINDUCTOR_COMPILE_THREADS=1 venv/bin/python main.py --listen 0.0.0.0 --port 8188 ${ARGS[*]} 2>&1 | tee ~/comfy.log"

for _ in $(seq 1 60); do
    curl -s -o /dev/null -m 2 http://127.0.0.1:8188/system_stats && { echo "ComfyUI up with: ${ARGS[*]}"; exit 0; }
    sleep 2
done
echo "ComfyUI did not come up; last log lines:"
tail -20 ~/comfy.log
exit 1
