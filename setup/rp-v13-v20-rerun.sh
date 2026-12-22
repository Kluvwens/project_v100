#!/usr/bin/env bash
# 2026-12-21: Unbound v1.3 vs v2.0 on the same engine (ninfer 0.27.0): RP with fresh seeds 8-11 at low and off (settings of
# rp-rerun.sh / glimmer-v20-test.sh), long context at low, and the vision check. Steps aside for the bot between steps.
#   tmux new -d -s rp27 "bash ~/rp-v13-v20-rerun.sh 2>&1 | tee ~/llm/bench/out/rp27.log"
set -uo pipefail
A=qwen4-35b-a3b-unbound-q4km-vision.ninfer
B=$HOME/llm/bench/out
Q='"top_k":20,"presence_penalty":0,"frequency_penalty":0'
SEEDS=8,9,10,11
log() { echo "[$(date -Is)] $*"; }
for M in v13c:qwen4-unbound-ninfer v20c:qwen4-unbound-v2.0-ninfer; do
    L=${M%%:*}; O=$B/$L; mkdir -p "$O"
    export BENCH_START="bash ~/start-ninfer.sh $HOME/models/llm/${M#*:}/$A"
    while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('/home/alara/discord-bot/state.json'))['jobs']) else 1)"; do sleep 20; done
    tmux kill-session -t =comfy 2>/dev/null; tmux kill-session -t =llm 2>/dev/null
    for _ in $(seq 1 90); do
        [ "$(nvidia-smi -i GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] \
            && ! ss -Htan "sport = :8080" | grep -q . && break; sleep 1
    done
    eval "$BENCH_START" || { log "$L failed to start"; break; }
    step() { python3 ~/llm/bench/qwen4_bench.py yield --label "$L"; log "$L: $1"; }
    step vision; ~/ComfyUI/venv/bin/python ~/llm/bench/vision_check.py "$O/vision.json" > "$O/vision.log" 2>&1; grep -E "^VISION|Error" "$O/vision.log"
    step "RP low"; python3 ~/llm-rp-test.py --label "$L-low" --out "$O/rp-low.json" --seeds $SEEDS --temp 0.7 --top-p 0.95 \
        --extra "{\"reasoning_effort\":\"low\",\"thinking_budget\":5000,\"min_p\":0.05,$Q}" > "$O/rp-low.log" 2>&1; grep SUMMARY "$O/rp-low.log" | cut -c1-520
    step "RP off"; python3 ~/llm-rp-test.py --label "$L-off" --out "$O/rp-off.json" --seeds $SEEDS --temp 0.7 --top-p 0.95 \
        --extra "{\"reasoning_effort\":\"none\",\"min_p\":0,$Q}" > "$O/rp-off.log" 2>&1; grep SUMMARY "$O/rp-off.log" | cut -c1-520
    step "long context, low"; python3 ~/llm/bench/qwen4_bench.py longctx --label "$L" --effort low > "$O/longctx.log" 2>&1
    python3 -c "
import json;r=[json.loads(l) for l in open('$O/longctx-low.jsonl')]
print('LONGCTX',sum(x['correct'] for x in r),'/',len(r),'missed',[(x['id'],x['content'][:60],x['truth']) for x in r if not x['correct']])"
done
tmux kill-session -t =llm 2>/dev/null; sleep 5
env -u CARD bash ~/start-comfy.sh
log "rp27: ALL DONE"
