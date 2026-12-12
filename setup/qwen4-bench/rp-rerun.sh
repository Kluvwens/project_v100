#!/usr/bin/env bash
# 2026-12-11: RP-only rerun, Qwen4 Unbound v1.3 vs v1.2, model-card settings, fresh seeds 4-7 (3 scenes x 4 = 12 transcripts
# per setting). Effort low uses the SillyTavern preset plus the v1.3 card's 5,000-token thinking cap (sent per request as
# ninfer's thinking_budget); effort off uses 0.7 / 0.95 / 20. One model at a time, then the card goes back to ComfyUI.
#   tmux new -d -s rprerun "bash ~/llm/bench/rp-rerun.sh"
set -euo pipefail
umask 077
source "$HOME/llm/bench/bench-common.sh"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
B=~/llm/bench/out
log() { echo "[$(date -Is)] $*"; }
COMMON='"top_k":20,"presence_penalty":0,"frequency_penalty":0'
run_model() {  # run_model LABEL MODEL
    local L=$1 M=$2 O=$B/$1
    start_run "$L" "$O" "$0" "$M"
    log "$L: RP low + 5k thinking cap"
    [ -f "$O/rp-low.json" ] || python3 ~/llm-rp-test.py --label "$L-rp-low" --out "$O/rp-low.json" --seeds 4,5,6,7 \
        --temp 0.7 --top-p 0.95 --extra "{\"reasoning_effort\":\"low\",\"thinking_budget\":5000,\"min_p\":0.05,$COMMON}" > "$O/rp-low.log" 2>&1
    log "$L: RP off"
    [ -f "$O/rp-off.json" ] || python3 ~/llm-rp-test.py --label "$L-rp-off" --out "$O/rp-off.json" --seeds 4,5,6,7 \
        --temp 0.7 --top-p 0.95 --extra "{\"reasoning_effort\":\"none\",\"min_p\":0,$COMMON}" > "$O/rp-off.log" 2>&1
    grep -h SUMMARY "$O/rp-low.log" "$O/rp-off.log" | cut -c1-200
    finish_run "$O"
}
run_model "v13b-$stamp" ~/models/llm/qwen4-unbound-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer
run_model "v12b-$stamp" /mnt/hdd/llm/qwen4-unbound-v1.2/qwen4-35b-a3b-unbound-q4km-vision.ninfer
touch "$B/rprerun-$stamp.DONE"
log DONE
