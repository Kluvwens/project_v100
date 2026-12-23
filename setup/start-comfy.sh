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
CARD=${CARD:-32}
if [[ -L ~/ComfyUI/output && $(readlink ~/ComfyUI/output) == /mnt/hdd/* ]] && ! mountpoint -q /mnt/hdd; then
    echo "ComfyUI ($CARD): /mnt/hdd is not mounted (~/ComfyUI/output points there)"
    exit 1
fi
# input/ lives on the boot SSD since 2026-11-25 (setup/input-to-ssd.sh); a dangling link would break every upload
if [[ -L ~/ComfyUI/input && ! -d ~/ComfyUI/input/ ]]; then
    echo "ComfyUI ($CARD): ~/ComfyUI/input points to $(readlink ~/ComfyUI/input), which doesn't exist"
    exit 1
fi
# Cards are pinned by UUID: the 16 GB card enumerates first (GPU 0), so plain indexes would swap them, and a slot
# change can't move a job to the wrong card. Override: GPU=<uuid or index> PORT=<port> bash start-comfy.sh
if [[ $CARD == 16 ]]; then
    GPU=${GPU:-GPU-17b166e3-ccc3-8371-2f2b-2e9185a98bee}
    PORT=${PORT:-8189}
    NAME=comfy16
    EXTRA=(--output-directory "$HOME/ComfyUI/output/card16" --temp-directory "$HOME/comfy16"
           --user-directory "$HOME/comfy16/user")
    mkdir -p ~/ComfyUI/output/card16 ~/comfy16/user/default
    # first start: same settings as the main one; always refresh sidebar workflows so make-workflows.py reaches :8189
    [[ -e ~/comfy16/user/default/comfy.settings.json ]] || cp -r ~/ComfyUI/user/default/. ~/comfy16/user/default/
    [[ -d ~/ComfyUI/user/default/workflows ]] && cp -r ~/ComfyUI/user/default/workflows ~/comfy16/user/default/
else
    GPU=${GPU:-GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3}
    PORT=${PORT:-8188}
    NAME=comfy
    EXTRA=()
fi
LOG=~/$NAME.log

# "=name": exact match. A plain -t comfy also matches comfy16 when "comfy" itself isn't running.
tmux kill-session -t "=$NAME" 2>/dev/null && sleep 2
# keep the last 5 logs (.prev.log = newest, then .prev2.log ...): a hang or crash is often looked at a few starts later
P=${LOG%.log}.prev
if [[ -f $LOG ]]; then
    for i in 4 3 2; do [[ -f $P$i.log ]] && mv "$P$i.log" "$P$((i + 1)).log"; done
    [[ -f $P.log ]] && mv "$P.log" "${P}2.log"
    mv "$LOG" "$P.log"
fi
# TORCHINDUCTOR_COMPILE_THREADS=1: v100_fp16's few fused kernels compile in-process instead of through a pool of
# 12 workers that then stays resident (~0.5 GB RAM)
# prlimit --core=1: the kernel skips the crash dump. On 2026-12-22 Ubuntu's apport took 14 min to write a 19 GB one, and the
# dead ComfyUI looked hung all that time (job 873). The error itself is still in the log.
tmux new -d -s "$NAME" "cd ~/ComfyUI && CUDA_VISIBLE_DEVICES=$GPU TORCHINDUCTOR_COMPILE_THREADS=1 prlimit --core=1:1 venv/bin/python main.py --listen 0.0.0.0 --port $PORT ${EXTRA[*]} ${ARGS[*]} 2>&1 | tee $LOG"

for _ in $(seq 1 60); do
    curl -s -o /dev/null -m 2 "http://127.0.0.1:$PORT/system_stats" && { echo "ComfyUI ($NAME, :$PORT) up with: ${ARGS[*]}"; exit 0; }
    sleep 2
done
echo "ComfyUI ($NAME) did not come up; last log lines:"
tail -20 "$LOG"
exit 1
