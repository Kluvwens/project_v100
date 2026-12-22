#!/usr/bin/env bash
# 2026-12-21: tool calling (tool_check.py) on Unbound v1.3, v2.0, v1.4 and Glimmer 1.5; plus Glimmer's long context and vision.
# Waits for rp-v13-v20-rerun.sh.   tmux new -d -s tools27 "bash ~/tools-longctx-check.sh 2>&1 | tee ~/llm/bench/out/tools27.log"
set -uo pipefail
A=qwen4-35b-a3b-unbound-q4km-vision.ninfer
M=$HOME/models/llm
B=$HOME/llm/bench/out
until grep -q "ALL DONE" "$B/rp27.log" || ! tmux has-session -t =rp27 2>/dev/null; do sleep 3; done
log() { echo "[$(date -Is)] $*"; }
begin() {  # begin LABEL START_COMMAND
    L=$1; O=$B/$L; mkdir -p "$O"; export BENCH_START="$2"
    while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('/home/alara/discord-bot/state.json'))['jobs']) else 1)"; do sleep 20; done
    tmux kill-session -t =comfy 2>/dev/null; tmux kill-session -t =llm 2>/dev/null
    for _ in $(seq 1 90); do
        [ "$(nvidia-smi -i GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] \
            && ! ss -Htan "sport = :8080" | grep -q . && break; sleep 1
    done
    eval "$BENCH_START" || { log "$L failed to start"; return 1; }
}
step() { python3 ~/llm/bench/qwen4_bench.py yield --label "$L"; log "$L: $1"; }
tools() {  # tools NAME TEMP TOPK EXTRA
    step "tools $1"; python3 ~/llm/bench/tool_check.py "$O/tools-$1.json" --temp "$2" --top-k "$3" --extra "$4" > "$O/tools-$1.log" 2>&1; tail -1 "$O/tools-$1.log"
}
for X in v13c:$M/qwen4-unbound-ninfer v20c:$M/qwen4-unbound-v2.0-ninfer v14c:/mnt/hdd/llm/qwen4-unbound-v1.4; do
    begin "${X%%:*}" "bash ~/start-ninfer.sh ${X#*:}/$A" || continue
    tools low 0.7 20 '{"reasoning_effort":"low"}'
    tools high 0.6 20 '{}'
done
if begin glimmer "CTX=131072 bash ~/start-glimmer.sh"; then
    export BENCH_SAMPLER='{"temperature":1.0,"top_p":0.95,"top_k":64}'
    tools low 1.0 64 '{"chat_template_kwargs":{"reasoning_effort":"low"}}'
    step vision; ~/ComfyUI/venv/bin/python ~/llm/bench/vision_check.py "$O/vision.json" '{"chat_template_kwargs":{"reasoning_effort":"low"},"temperature":1.0,"top_k":64}' > "$O/vision.log" 2>&1; grep -E "^VISION|Error" "$O/vision.log"
    step "long context, low"; python3 ~/llm/bench/qwen4_bench.py longctx --label glimmer --effort low > "$O/longctx.log" 2>&1
    python3 -c "
import json;r=[json.loads(l) for l in open('$O/longctx-low.jsonl')]
print('LONGCTX',sum(x['correct'] for x in r),'/',len(r),'missed',[(x['id'],x['content'][:60],x['truth']) for x in r if not x['correct']])"
fi
tmux kill-session -t =llm 2>/dev/null; sleep 5
env -u CARD bash ~/start-comfy.sh
log "tools27: ALL DONE"
