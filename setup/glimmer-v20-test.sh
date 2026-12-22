#!/usr/bin/env bash
# 2026-12-21: Qwen4 Unbound v2.0 and Muse-Glimmer-1.5-30B-Unbound against v1.3 (the default). Same tests, seeds and
# settings as v1.3 (12-11) and v1.4 (12-14): RP seeds 4-7, then the lite suite (RP seeds 1-3, hard x3, HumanEval+).
# The engine changed since then (ninfer 0.25.0 -> 0.27.0), so v1.3 reruns hard x3 and HumanEval+ low as a control.
# Glimmer uses Meta's sampling (1.0 / 0.95 / 64) and has no thinking-off mode, so its RP and code run at low only.
#   tmux new -d -s g20 "bash ~/glimmer-v20-test.sh 2>&1 | tee -a ~/llm/bench/out/qbench-v20.log"
set -uo pipefail
A=qwen4-35b-a3b-unbound-q4km-vision.ninfer
V13=$HOME/models/llm/qwen4-unbound-ninfer/$A
V20=$HOME/models/llm/qwen4-unbound-v2.0-ninfer/$A
B=$HOME/llm/bench/out
Q='"top_k":20,"presence_penalty":0,"frequency_penalty":0'
G='"top_k":64,"min_p":0,"presence_penalty":0,"frequency_penalty":0'
log() { echo "[$(date -Is)] $*"; }
wait_bot() {
    while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('/home/alara/discord-bot/state.json'))['jobs']) else 1)"; do
        log "waiting for the bot's big-lane jobs"; sleep 30
    done
}
begin() {  # begin LABEL START_COMMAND
    L=$1; O=$B/$L; mkdir -p "$O"
    export BENCH_START="$2"
    wait_bot
    tmux kill-session -t =comfy 2>/dev/null || true
    tmux kill-session -t =llm 2>/dev/null || true
    # the old server needs a few seconds to give its VRAM back
    for _ in $(seq 1 60); do
        [ "$(nvidia-smi -i GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] && break; sleep 1
    done
    sleep 3
    # ninfer cannot bind while closed connections of the previous server sit in TIME_WAIT (llama-server leaves some)
    for _ in $(seq 1 90); do ss -Htan "sport = :8080" | grep -q . || break; sleep 1; done
    eval "$BENCH_START" || { log "$L: LLM failed to start"; env -u CARD bash ~/start-comfy.sh; exit 1; }
}
step() { python3 ~/llm/bench/qwen4_bench.py yield --label "$L"; log "$L: $1"; }
rp() {  # rp FILE SEEDS TEMP EXTRA
    [ -f "$O/$1.json" ] || python3 ~/llm-rp-test.py --label "$L-$1" --out "$O/$1.json" --seeds "$2" \
        --temp "$3" --top-p 0.95 --extra "$4" > "$O/$1.log" 2>&1
    grep -h SUMMARY "$O/$1.log" | cut -c1-420
}
hard() {  # hard TEMP EXTRA
    [ -f "$O/hard3.json" ] || python3 ~/llm-qual-eval.py --suite hard --repeat 3 --temp "$1" --top-p 0.95 \
        --min-max-tokens 32768 --extra "$2" --label "$L-hard3" --json-out "$O/hard3.json" > "$O/hard3.log" 2>&1
    grep -h TOTAL "$O/hard3.log"
}
code() { python3 ~/llm/bench/qwen4_bench.py code --label "$L" --effort "$1" >> "$O/run.log" 2>&1; tail -1 "$O/run.log"; }

if [ "${SKIP_V20:-0}" != 1 ]; then
begin v20b "EXTRA_ARGS='--request-log-jsonl $B/v20b/reqlog.jsonl' bash ~/start-ninfer.sh $V20"
step "RP low, seeds 4-7, 5k cap"; rp rp-low 4,5,6,7 0.7 "{\"reasoning_effort\":\"low\",\"thinking_budget\":5000,\"min_p\":0.05,$Q}"
step "RP off, seeds 4-7"; rp rp-off 4,5,6,7 0.7 "{\"reasoning_effort\":\"none\",\"min_p\":0,$Q}"
L=v20; O=$B/v20; mkdir -p "$O"
step "RP low, seeds 1-3"; rp rp-low 1,2,3 0.7 "{\"reasoning_effort\":\"low\",\"min_p\":0.05,$Q}"
step "RP off, seeds 1-3"; rp rp-off 1,2,3 0.7 "{\"reasoning_effort\":\"none\",\"min_p\":0,$Q}"
step "hard x3, high"; hard 0.6 "{\"min_p\":0,$Q}"
step "HumanEval+ off"; code none
step "HumanEval+ low"; code low
log "PHASE v20 done"
fi

begin v13e27 "EXTRA_ARGS='--request-log-jsonl $B/v13e27/reqlog.jsonl' bash ~/start-ninfer.sh $V13"
step "control: hard x3, high"; hard 0.6 "{\"min_p\":0,$Q}"
step "control: HumanEval+ low"; code low
log "PHASE v13 control done"

begin glimmer "bash ~/start-glimmer.sh"
export BENCH_SAMPLER='{"temperature":1.0,"top_p":0.95,"top_k":64}'
LOW="{\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"},$G}"
step "RP low, seeds 4-7"; rp rp-low-b 4,5,6,7 1.0 "$LOW"
step "RP low, seeds 1-3"; rp rp-low 1,2,3 1.0 "$LOW"
step "hard x3, high"; hard 1.0 "{\"chat_template_kwargs\":{\"reasoning_effort\":\"high\"},$G}"
step "HumanEval+ low"; code low
log "PHASE glimmer done"

log "giving the card back to ComfyUI"
tmux kill-session -t =llm 2>/dev/null || true
sleep 3
env -u CARD bash ~/start-comfy.sh
touch "$B/v20-glimmer.DONE"
log "ALL DONE"
