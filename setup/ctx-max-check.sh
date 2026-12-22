#!/usr/bin/env bash
# 2026-12-21: how much context each LLM can really use on the 32 GB card with today's 8-bit KV cache (ninfer requires int8 for
# Qwen4). Loads the largest context that fits, checks normal speed, then looks up 60 exact numbers in logs of 117k / 250k / 400k / 900k tokens.
#   tmux new -d -s ctx27 "bash ~/ctx-max-check.sh 2>&1 | tee ~/llm/bench/out/ctx27.log"    ONLY=qwen / ONLY=glimmer runs one model, SIZES="250000" picks the log sizes
set -uo pipefail
B=$HOME/llm/bench/out/ctxmax; mkdir -p "$B"
V20=$HOME/models/llm/qwen4-unbound-v2.0-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer
vram() { nvidia-smi -i GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 --query-gpu=memory.used --format=csv,noheader,nounits; }
wait_bot() { while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('/home/alara/discord-bot/state.json'))['jobs']) else 1)"; do sleep 10; done; }
free_card() {
    wait_bot; tmux kill-session -t =comfy 2>/dev/null; tmux kill-session -t =llm 2>/dev/null
    for _ in $(seq 1 90); do [ "$(vram)" -lt 1500 ] && ! ss -Htan "sport = :8080" | grep -q . && break; sleep 1; done
}
look() {  # look NAME LIMIT EXTRA
    for T in ${SIZES:-117000 250000 400000 900000}; do
        [ $((T + 8000)) -gt "$2" ] && continue
        python3 ~/llm/bench/qwen4_bench.py yield --label ctxmax
        echo "$1 $T: $(python3 ~/llm/bench/ctx_lookup.py $T "$B/$1-$T.json" "$3" | tail -1 | cut -c1-420) VRAM $(vram) MiB"
    done
}
if [ "${ONLY:-qwen}" = qwen ]; then  # v1.3 and v2.0 have the same size and layout, so v2.0 stands for both
for C in 1048576 786432 524288 393216 262144; do
    free_card
    export BENCH_START="env CTX=$C bash $HOME/start-ninfer.sh $V20"
    if eval "$BENCH_START" > "$B/qwen.start" 2>&1; then
    grep -E "capacity \||VRAM:|expert cache: [0-9]+ frames|fit" ~/llm/ninfer-server.log | cut -c1-330
    N=$C; echo "qwen loads at $C, VRAM $(vram) MiB"
    python3 ~/llm-qual-eval.py --suite hard --repeat 1 --temp 0.6 --top-p 0.95 --min-max-tokens 32768 --extra '{"min_p":0,"top_k":20,"presence_penalty":0,"frequency_penalty":0}' \
        --label ctxmax --json-out "$B/hard.json" > "$B/hard.log" 2>&1; grep TOTAL "$B/hard.log"
    awk '/ tg /{split($0,a,"tg"); split(a[2],b," "); s+=b[1]; n++} END{print "normal speed at this setting:", s/n, "t/s"}' "$B/hard.log"
    look qwen "$N" '{"reasoning_effort":"low"}'
    grep -E "request: [0-9]{5,} prompt" ~/llm/ninfer-server.log | cut -c1-260
    break; fi
    echo "qwen $C does not load"; tail -3 "$B/qwen.start" | cut -c1-300
done; fi
if [ "${ONLY:-glimmer}" = glimmer ]; then
for C in 1048576 786432 524288 393216 262144; do
    free_card; export BENCH_START="env CTX=$C bash $HOME/start-glimmer.sh"
    if eval "$BENCH_START" > "$B/glimmer.start" 2>&1; then
        echo "glimmer loads at $C, VRAM $(vram) MiB"
        L=$C; [ $L -gt 500000 ] && L=500000  # no 900k run: Glimmer reads too slowly
        look glimmer $L '{"chat_template_kwargs":{"reasoning_effort":"low"},"temperature":1.0,"top_k":64}'
        grep -E "prompt eval time|  eval time" ~/llm/glimmer-server.log | cut -c1-200; break
    fi
    echo "glimmer $C does not load"
done
fi
tmux kill-session -t =llm 2>/dev/null; sleep 5
env -u CARD bash ~/start-comfy.sh
echo "ctx27: ALL DONE"
