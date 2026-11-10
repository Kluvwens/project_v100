#!/bin/bash
# A/B the installed attention kernel against a dev build in real H3 jobs: the same 5 s Pika clip (seed 42, fresh
# model load each time, via ~/h3-compare.py) and a 10 s clip (~/h3-test.py) on each kernel. ComfyUI is restarted
# for each kernel (v100_fp16 reads V100_H3_FLASH_SO at startup) and left on the installed kernel at the end.
#   bash ab-job.sh ~/h3attn-dev/build-<name>/<name>.so      -> results in ~/h3attn-dev/ab-job.log
# It waits for the bot to be idle before every restart; a bot job that arrives mid-test just queues behind.
DEV=${1:?path to the dev .so}
LOGF=~/h3attn-dev/ab-job.log
PY=~/ComfyUI/venv/bin/python
: > "$LOGF"
say() { echo "$(date -u +%T) $*" | tee -a "$LOGF"; }
idle() {
    python3 -c "import json,sys; sys.exit(bool(json.load(open('$HOME/discord-bot/state.json'))['jobs']))" &&
        [[ $(curl -s -m 5 localhost:8188/queue) == '{"queue_running": [], "queue_pending": []}' ]]
}
start() {  # $1 = extra environment for ComfyUI ("" = as start-comfy.sh)
    for _ in $(seq 1 120); do idle && break; sleep 15; done
    tmux kill-session -t comfy 2>/dev/null && sleep 2
    [[ -f ~/comfy.log ]] && mv ~/comfy.log ~/comfy.prev.log
    tmux new -d -s comfy "cd ~/ComfyUI && $1 TORCHINDUCTOR_COMPILE_THREADS=1 venv/bin/python main.py --listen 0.0.0.0 --port 8188 --fp16-unet 2>&1 | tee ~/comfy.log"
    for _ in $(seq 1 90); do curl -s -o /dev/null -m 2 http://127.0.0.1:8188/system_stats && break; sleep 2; done
    say "ComfyUI up [$1] $(grep -a 'attention kernel override' ~/comfy.log | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-120)"
}
last_bar() { tr '\r' '\n' < ~/comfy.log | grep -a ' 6/6 \[' | tail -1 | grep -ao '6/6 \[[^]]*\]'; }
run() {  # $1 = label
    cd ~
    say "$1 5s: $($PY ~/h3-compare.py base t2v 42 2>&1 | grep RESULT)"
    say "$1 10s: $(H3_SEED=42 $PY ~/h3-test.py 864 480 10 2>&1 | grep -E 'status:|output' | tr '\n' ' ' | cut -c1-300)"
    say "$1 10s sampler: $(last_bar)   gpu $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C"
}
start ""
run live
start "V100_H3_FLASH_SO=$DEV"
run dev
start ""
say "done; ComfyUI is back on the installed kernel"
