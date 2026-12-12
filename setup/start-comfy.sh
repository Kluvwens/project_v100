#!/usr/bin/env bash
# (Re)start ComfyUI in tmux, listening on the LAN. Since 2026-11-24 there are two, one per V100:
#   bash start-comfy.sh            32 GB card, :8188, tmux "comfy",   ~/comfy.log    (video + the H3 image models)
#   CARD=16 bash start-comfy.sh    16 GB card, :8189, tmux "comfy16", ~/comfy16.log  (all other image models)
# Both share the ComfyUI install, models, custom nodes and input folder. The 16 GB one keeps its own output subfolder,
# temp folder and user folder (settings, sidebar workflows, comfyui.db): ComfyUI empties its temp folder at startup
# and two processes on one sqlite file would lock each other.
# Extra args are passed through to ComfyUI, e.g.:  bash start-comfy.sh --fp16-unet
# --fp16-unet: the V100 has no native bf16, and without it ComfyUI falls back to fp32 (very slow).
# --enable-triton-backend is left off (tried 2026-12-10: -1.5..-5 % per job on the 16 GB card, nothing on H3; user's
#   call). If passed, v100_fp16 limits it to the RoPE/adaLN ops; its fp8/int8/nvfp4 kernels don't compile on sm_70.
ARGS=("$@")
[[ ${#ARGS[@]} -eq 0 ]] && ARGS=(--fp16-unet)
# Cards are pinned by UUID: the 16 GB card enumerates first (GPU 0), so plain indexes would swap them, and a slot
# change can't move a job to the wrong card. Override: GPU=<uuid or index> PORT=<port> bash start-comfy.sh
if [[ -L ~/ComfyUI/output && $(readlink ~/ComfyUI/output) == /mnt/hdd/* ]] && ! mountpoint -q /mnt/hdd; then
    echo "ComfyUI ($CARD): /mnt/hdd is not mounted (~/ComfyUI/output points there)"
    exit 1
fi
# input/ lives on the boot SSD since 2026-11-25 (setup/input-to-ssd.sh); a dangling link would break every upload
if [[ -L ~/ComfyUI/input && ! -d ~/ComfyUI/input/ ]]; then
    echo "ComfyUI ($CARD): ~/ComfyUI/input points to $(readlink ~/ComfyUI/input), which doesn't exist"
    exit 1
fi
if [[ ${CARD:-32} == 16 ]]; then
    GPU=${GPU:-GPU-17b166e3-ccc3-8371-2f2b-2e9185a98bee}
    PORT=${PORT:-8189}
    NAME=comfy16
    EXTRA=(--output-directory "$HOME/ComfyUI/output/card16" --temp-directory "$HOME/comfy16"
           --user-directory "$HOME/comfy16/user")
else
    GPU=${GPU:-GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3}
    PORT=${PORT:-8188}
    NAME=comfy
    EXTRA=()
fi
LOG=~/$NAME.log

source "$HOME/gpu-handoff.sh" || exit 1
LANE=big
[[ $NAME == comfy16 ]] && LANE=small
gpu_lock "$LANE" || exit 1
if [[ $LANE == big ]]; then
    llm_port=$(ss -Htln 'sport = :8080') || exit 1
    [[ -z $llm_port ]] || { echo "port 8080 is busy" >&2; exit 1; }
fi
if [[ $LANE == big ]] && { tmux has-session -t =llm 2>/dev/null || tmux has-session -t =benchllm 2>/dev/null; }; then
    echo "LLM owns the 32 GB card" >&2
    exit 1
fi
if tmux has-session -t "=$NAME" 2>/dev/null; then
    if [[ ${V100_ENSURE:-0} == 1 ]]; then
        # A failed /system_stats probe does not authorize a restart.
        curl -fsS -m 3 -o /dev/null "http://127.0.0.1:$PORT/system_stats"
        exit $?
    fi
    gpu_stop_idle "$LANE" "$PORT" "$NAME" || exit 1
else
    # Nothing to interrupt. Jobs waiting in the bot are no reason to refuse: they need this ComfyUI.
    listeners=$(ss -Htln "sport = :$PORT") || exit 1
    [[ -z $listeners ]] || { echo "Port $PORT still in use" >&2; exit 1; }
fi
if [[ $LANE == small ]]; then
    # make-workflows.py writes each lane directly. Preserve edits to existing local workflows.
    mkdir -p ~/ComfyUI/output/card16 ~/comfy16/user/default || exit 1
    if [[ ! -e ~/comfy16/user/default/comfy.settings.json ]]; then
        cp -rn ~/ComfyUI/user/default/. ~/comfy16/user/default/ || exit 1
    fi
fi
[[ -f $LOG ]] && mv "$LOG" "${LOG%.log}.prev.log"
# TORCHINDUCTOR_COMPILE_THREADS=1: v100_fp16's few fused kernels compile in-process instead of through a pool of
# 12 workers that then stays resident (~0.5 GB RAM)
tmux new -d -s "$NAME" 9>&- "cd ~/ComfyUI && V100_LANE=$LANE CUDA_VISIBLE_DEVICES=$GPU TORCHINDUCTOR_COMPILE_THREADS=1 venv/bin/python main.py --listen 0.0.0.0 --port $PORT ${EXTRA[*]} ${ARGS[*]} 2>&1 | tee $LOG" || exit 1

for _ in $(seq 1 60); do
    curl -fs -o /dev/null -m 2 "http://127.0.0.1:$PORT/system_stats" && { echo "ComfyUI ($NAME, :$PORT) up with: ${ARGS[*]}"; exit 0; }
    sleep 2
done
echo "ComfyUI ($NAME) did not come up; last log lines:"
tail -20 "$LOG"
exit 1
