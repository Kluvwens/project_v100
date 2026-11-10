#!/bin/bash
# The two modes extra-checks.sh leaves out, on both kernels: reference-to-video with a picture (the ref2va model and
# LoRA, which /video_ref uses) and text-to-video with the strongest extra LoRA (furry at 1.0). Runs them on the
# installed kernel, restarts ComfyUI on the old build (V100_H3_FLASH_SO) and runs them again, then restores ComfyUI.
#   setsid nohup bash more-checks.sh > /dev/null 2>&1 < /dev/null &      -> ~/h3attn-dev/more-checks.log
OLD=~/h3attn/build.stock-20261028/h3_flash_v100.so
LOGF=~/h3attn-dev/more-checks.log
PY=~/ComfyUI/venv/bin/python
: > "$LOGF"
say() { echo "$(date -u +%T) $*" >> "$LOGF"; }
idle() {
    python3 -c "import json,sys; sys.exit(bool(json.load(open('$HOME/discord-bot/state.json'))['jobs']))" &&
        [[ $(curl -s -m 5 localhost:8188/queue) == '{"queue_running": [], "queue_pending": []}' ]]
}
start() {
    for _ in $(seq 1 120); do idle && break; sleep 15; done
    tmux kill-session -t comfy 2>/dev/null && sleep 2
    [[ -f ~/comfy.log ]] && mv ~/comfy.log ~/comfy.prev.log
    tmux new -d -s comfy "cd ~/ComfyUI && $1 TORCHINDUCTOR_COMPILE_THREADS=1 venv/bin/python main.py --listen 0.0.0.0 --port 8188 --fp16-unet 2>&1 | tee ~/comfy.log"
    for _ in $(seq 1 90); do curl -s -o /dev/null -m 2 http://127.0.0.1:8188/system_stats && break; sleep 2; done
    say "ComfyUI up [$1] override lines: $(grep -ac 'attention kernel override' ~/comfy.log)"
}
cool() { for _ in $(seq 1 40); do [[ $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) -le 42 ]] && break; sleep 5; done; }
run() {
    cd ~
    cool; say "$1 ref (start $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C): $($PY ~/h3-compare.py base ref 42 2>&1 | grep RESULT)"
    cool; say "$1 furry (start $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C): $($PY ~/h3-compare.py furry:1.0 t2v 42 2>&1 | grep RESULT)"
}
for _ in $(seq 1 120); do idle && break; sleep 15; done
say "installed kernel already running: override lines $(grep -ac 'attention kernel override' ~/comfy.log)"
run new
start "V100_H3_FLASH_SO=$OLD"
run old
start ""
say "done; ComfyUI is back on the installed kernel"
