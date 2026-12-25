#!/usr/bin/env bash
# 2026-12-23: TheDrummer's Amuse-Glummer-30B-v1 (a finetune of Muse Glimmer 1.5) against Unbound v1.3 and Glimmer 1.5 Unbound.
# Same scenes, seeds and prompts as their saved runs, Meta's sampler. Short chats run 4 at a time (4 server slots); speed and the
# long chat run alone on the normal launcher settings. Finished parts are skipped. Gives the 32 GB card back to ComfyUI at the end.
#   tmux new -d -s amuse "bash ~/amuse-test.sh 2>&1 | tee -a ~/llm/bench/out/amuse/run.log"
set -uo pipefail
O=$HOME/llm/bench/out/amuse; mkdir -p "$O"; cd ~/llm/bench || exit 1
export DIR=$HOME/models/llm/muse-glimmer-1.5-unbound ALIAS=amuse  # vision file and drafter are Glimmer's
M=$HOME/models/llm/amuse-glummer-30b/Amuse-Glummer-30B-v1-Q5_K_M.gguf
G='"top_k":64,"min_p":0,"presence_penalty":0,"frequency_penalty":0'
log() { echo "[$(date -u +%T)] $*"; }
start() {  # start COMMAND
    export BENCH_START="$1"
    while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('$HOME/discord-bot/state.json'))['jobs']) else 1)"; do sleep 10; done
    tmux kill-session -t =comfy 2>/dev/null; tmux kill-session -t =llm 2>/dev/null
    for _ in $(seq 1 90); do
        [ "$(nvidia-smi -i GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] && break; sleep 1
    done
    eval "$BENCH_START" > "$O/start.log" 2>&1 || { log "does not start"; tail -8 "$O/start.log"; exit 1; }
}
rp() {  # rp NAME EFFORT SEEDS
    python3 qwen4_bench.py yield --label amuse
    local s
    for s in $3; do
        [ -f "$O/$1-$s.json" ] || python3 ~/llm-rp-test.py --label "amuse-$2" --out "$O/$1-$s.json" --seeds "$s" --temp 1.0 --top-p 0.95 \
            --extra "{\"chat_template_kwargs\":{\"reasoning_effort\":\"$2\"},$G}" > "$O/$1-$s.log" 2>&1 &
    done
    wait
    log "$1: $(python3 - "$O" "$1" $3 <<'P'
import importlib.util, json, os, sys
o, n, *seeds = sys.argv[1:]
spec = importlib.util.spec_from_file_location("rp", os.path.expanduser("~/llm-rp-test.py")); rp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)
t = [x for s in seeds for x in json.load(open(f"{o}/{n}-{s}.json"))["transcripts"]]
json.dump({"label": n, "summary": rp.summary(t), "transcripts": t}, open(f"{o}/{n}.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(rp.summary(t)))
P
)"
}
for part in ${PARTS:-speed rp long}; do
    case $part in
        speed) start "bash $HOME/start-glimmer.sh $M"
               SEEDS=2 python3 speed_ab.py amuse-q5 | tee "$O/speed.json" ;;
        rp)    start "env CTX=65536 VISION=0 EXTRA_ARGS='--parallel 4' bash $HOME/start-glimmer.sh $M"
               rp rp-low low "8 9 10 11"; rp rp-medium medium "8 9 10 11"; rp rp-low-b low "4 5 6 7"
               python3 tool_check.py "$O/tools-low.json" --repeat 1 --temp 1.0 --top-k 64 --extra '{"chat_template_kwargs":{"reasoning_effort":"low"}}' > "$O/tools-low.log" 2>&1
               log "tools: $(tail -1 "$O/tools-low.log")" ;;
        long)  start "bash $HOME/start-glimmer.sh $M"
               REPS=2 python3 longreal/longreal.py rp 130k "$O/longreal-rp-130k.json" '{"chat_template_kwargs":{"reasoning_effort":"low"},"temperature":1.0,"top_k":64}' 2>&1 | tail -1 ;;
    esac
    log "part $part done"
done
tmux kill-session -t =llm 2>/dev/null; sleep 5
env -u CARD bash ~/start-comfy.sh | tail -1
log "ALL DONE"
