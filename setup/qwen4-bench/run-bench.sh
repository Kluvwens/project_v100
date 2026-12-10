#!/usr/bin/env bash
# Full Qwen4 Unbound benchmark for one model (2026-12-10). Run in tmux, one model after the other:
#   tmux new -d -s qbench "bash ~/llm/bench/run-bench.sh v10 ~/models/llm/qwen4-unbound-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer; bash ~/llm/bench/run-bench.sh v12 /mnt/hdd/llm/qwen4-unbound-v1.2/qwen4-35b-a3b-unbound-q4km-vision.ninfer"
# Settings per job type follow the model card (same card for v1.0 and v1.2); see qwen4_bench.py.
# Steps aside for the Discord bot's big-lane jobs between and inside blocks, and gives the card back at the end.
set -uo pipefail
LABEL=$1
MODEL=$2
B=~/llm/bench
OUT=$B/out/$LABEL
mkdir -p "$OUT"
export BENCH_START="EXTRA_ARGS='--request-log-jsonl $OUT/reqlog.jsonl' bash ~/start-ninfer.sh $MODEL"
log() { echo "[$(date -Is)] $*"; }
step() { python3 $B/qwen4_bench.py yield --label "$LABEL"; log "$1"; }

COMMON='"top_k":20,"presence_penalty":0,"frequency_penalty":0'

while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('/home/alara/discord-bot/state.json'))['jobs']) else 1)"; do
    log "waiting for the bot's big-lane jobs"; sleep 30
done
tmux kill-session -t =comfy 2>/dev/null || true
eval "$BENCH_START" || { log "LLM failed to start"; env -u CARD bash ~/start-comfy.sh; exit 1; }

step "RP, effort low, SillyTavern preset (0.7 / 0.95 / 20 / min_p 0.05)"
[ -f "$OUT/rp-low.json" ] || python3 ~/llm-rp-test.py --label "$LABEL-rp-low" --out "$OUT/rp-low.json" --seeds 1,2,3 \
    --temp 0.7 --top-p 0.95 --extra "{\"reasoning_effort\":\"low\",\"min_p\":0.05,$COMMON}" > "$OUT/rp-low.log" 2>&1

step "RP, effort off (0.7 / 0.95 / 20)"
[ -f "$OUT/rp-off.json" ] || python3 ~/llm-rp-test.py --label "$LABEL-rp-off" --out "$OUT/rp-off.json" --seeds 1,2,3 \
    --temp 0.7 --top-p 0.95 --extra "{\"reasoning_effort\":\"none\",\"min_p\":0,$COMMON}" > "$OUT/rp-off.log" 2>&1

step "hard suite x3, effort high (0.6 / 0.95 / 20)"
[ -f "$OUT/hard3.json" ] || python3 ~/llm-qual-eval.py --suite hard --repeat 3 --temp 0.6 --top-p 0.95 \
    --min-max-tokens 32768 --extra "{\"min_p\":0,$COMMON}" \
    --label "$LABEL-hard3" --json-out "$OUT/hard3.json" > "$OUT/hard3.log" 2>&1
# (no reasoning_effort = the template's real "high"; ninfer turns a requested "high" into "xhigh")

bench() {  # bench BLOCK EFFORT...
    local blk=$1; shift
    for e in "$@"; do
        step "$blk, effort $e"
        python3 $B/qwen4_bench.py "$blk" --label "$LABEL" --effort "$e" >> "$OUT/run.log" 2>&1
    done
}
bench code none low
if [ "${LITE:-0}" != 1 ]; then
bench code high
bench math none low high xhigh
bench ifeval none low
bench mmlupro low high
bench longctx high
bench aime ${AIME_EFFORTS:-low high xhigh}
fi

log "giving the card back to ComfyUI"
tmux kill-session -t =llm 2>/dev/null || true
sleep 3
env -u CARD bash ~/start-comfy.sh
touch "$OUT/DONE"
log "DONE $LABEL"
