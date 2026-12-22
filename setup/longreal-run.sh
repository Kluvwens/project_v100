#!/usr/bin/env bash
# 2026-12-22: realistic long-context test (setup/qwen4-bench/longreal/) on Unbound v1.3, v2.0 and Glimmer 1.5 at the launchers' settings,
# except the context size at 480k (Glimmer) and 900k (all; Glimmer also without vision, to leave room on the card).
#   tmux new -d -s lr "bash ~/longreal-run.sh 2>&1 | tee -a ~/llm/bench/out/longreal.log"
#   MODELS="v13 glimmer" RUNS="rp:short proj:240k" REPS=2 KEEP=1 (don't restart ComfyUI at the end)    finished runs are skipped
set -uo pipefail
B=$HOME/llm/bench/out/longreal; mkdir -p "$B"
MODELS=${MODELS:-"v13 v20 glimmer"}; RUNS=${RUNS:-"rp:short proj:short rp:130k proj:130k rp:240k proj:240k"}
export REPS=${REPS:-2}
vram() { nvidia-smi -i GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 --query-gpu=memory.used --format=csv,noheader,nounits; }
free_card() {
    while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('$HOME/discord-bot/state.json'))['jobs']) else 1)"; do sleep 10; done
    tmux kill-session -t =comfy 2>/dev/null; tmux kill-session -t =llm 2>/dev/null
    for _ in $(seq 1 90); do [ "$(vram)" -lt 1500 ] && ! ss -Htan "sport = :8080" | grep -q . && break; sleep 1; done
}
start_cmd() {  # start_cmd MODEL SIZE
    local V20=$HOME/models/llm/qwen4-unbound-v2.0-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer Q="" G=""
    [ "$2" = 900k ] && { Q="env CTX=1048576"; G="env VISION=0 CTX=${GLIMMER_900K_CTX:-1048576}"; }
    [ "$2" = 480k ] && G="env CTX=524288"
    case $1 in
        v13) echo "$Q bash $HOME/start-ninfer.sh";;
        v20) echo "$Q bash $HOME/start-ninfer.sh $V20";;
        glimmer) echo "$G bash $HOME/start-glimmer.sh";;
    esac
}
UP=""
for M in $MODELS; do
    E='{"reasoning_effort":"low"}'
    [ "$M" = glimmer ] && E='{"chat_template_kwargs":{"reasoning_effort":"low"},"temperature":1.0,"top_k":64}'
    for R in $RUNS; do
        P=${R%:*}; S=${R#*:}; OUT="$B/$M-$P-$S.json"
        grep -q "^$M LONGREAL $P $S" "$B/done.log" 2>/dev/null && continue
        export BENCH_START="$(start_cmd "$M" "$S")"
        if [ "$UP" != "$BENCH_START" ]; then
            free_card
            eval "$BENCH_START" > "$B/$M-$S.start" 2>&1 || { echo "$M does not start for $S"; tail -5 "$B/$M-$S.start"; UP=""; continue; }
            UP=$BENCH_START
        fi
        python3 ~/llm/bench/qwen4_bench.py yield --label longreal > /dev/null
        LINE="$M $(python3 ~/llm/bench/longreal/longreal.py "$P" "$S" "$OUT" "$E" 2>&1 | tail -1) | VRAM $(vram) MiB"
        echo "$LINE"; case $LINE in *" LONGREAL "*) echo "$LINE" >> "$B/done.log";; esac
    done
done
echo "longreal: RUNS DONE"
[ -n "${KEEP:-}" ] && exit 0
tmux kill-session -t =llm 2>/dev/null; sleep 5
env -u CARD bash ~/start-comfy.sh
echo "longreal: ALL DONE"
