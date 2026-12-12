#!/usr/bin/env bash
# One model per label. Use a fresh label when changing model, inputs or settings.
set -euo pipefail
umask 077
source "$HOME/llm/bench/bench-common.sh"
PYTHONPATH="$HOME" python3 -c 'import grade_sandbox; grade_sandbox.check_runtime()'
LABEL=$1
MODEL=$2
B=~/llm/bench
OUT=$B/out/$LABEL
start_run "$LABEL" "$OUT" "$0" "$MODEL"
log() { echo "[$(date -Is)] $*"; }
step() { python3 $B/qwen4_bench.py yield --label "$LABEL"; log "$1"; }

COMMON='"top_k":20,"presence_penalty":0,"frequency_penalty":0'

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
finish_run "$OUT"
log "DONE $LABEL"
