#!/usr/bin/env bash
# 2026-12-21: does 32-bit math in the engines fix the long-context misses? One log per server, read once, then asked about in follow-ups (ctx_ask.py).
#   bash ctx-precision-check.sh ARM...     arms: qwen-now qwen-fp32 qwen-512 qwen-512-tuned glim-now glim-fp32 glim-fp32-f16kv ; QT / GT = log size for Qwen / Glimmer
set -uo pipefail
B=$HOME/llm/bench/out/ctxprec; mkdir -p "$B"; QT=${QT:-900000}; GT=${GT:-400000}
V20=$HOME/models/llm/qwen4-unbound-v2.0-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer
vram() { nvidia-smi -i GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 --query-gpu=memory.used --format=csv,noheader,nounits; }
wait_bot() { while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('/home/alara/discord-bot/state.json'))['jobs']) else 1)"; do sleep 5; done; }
free_card() {
    wait_bot; tmux kill-session -t =comfy 2>/dev/null; tmux kill-session -t =llm 2>/dev/null
    for _ in $(seq 1 90); do [ "$(vram)" -lt 1500 ] && ! ss -Htan "sport = :8080" | grep -q . && break; sleep 1; done
}
sed 's/NINFER_SM70_TENSOR_CORES=1/NINFER_SM70_TENSOR_CORES=0/' ~/start-ninfer.sh > "$B/start-ninfer-fp32.sh"   # test copy, the real launcher is untouched
F32=$HOME/llm/llama-volta/build-fp32/bin/llama-server
GX='{"chat_template_kwargs":{"reasoning_effort":"low"},"temperature":1.0,"top_k":64}'
for A in "$@"; do
    free_card
    case $A in
        qwen-now)        S=(env CTX=1048576 "EXTRA_ARGS=--host-context-mib 14336" bash $HOME/start-ninfer.sh $V20);        T=$QT; X='{"reasoning_effort":"low"}' ;;
        qwen-fp32)       S=(env CTX=1048576 "EXTRA_ARGS=--host-context-mib 14336" bash $B/start-ninfer-fp32.sh $V20);      T=$QT; X='{"reasoning_effort":"low"}' ;;
        qwen-512)        S=(bash $HOME/start-ninfer.sh $V20);        T=$QT; X='{"reasoning_effort":"low"}' ;;   # launcher exactly as it is
        qwen-512-tuned)  S=(env PREFILL_CHUNK=4096 "EXTRA_ARGS=--host-context-mib 14336" bash $HOME/start-ninfer.sh $V20); T=$QT; X='{"reasoning_effort":"low"}' ;;
        glim-now)        S=(env CTX=409600 VISION=0 bash $HOME/start-glimmer.sh);    T=$GT; X=$GX ;;
        glim-fp32)       S=(env CTX=409600 VISION=0 BIN=$F32 bash $HOME/start-glimmer.sh); T=$GT; X=$GX ;;
        glim-fp32-f16kv) S=(env CTX=409600 VISION=0 KV=f16 BIN=$F32 bash $HOME/start-glimmer.sh); T=$GT; X=$GX ;;
        *) echo "unknown arm $A"; continue ;;
    esac
    if "${S[@]}" > "$B/$A.start" 2>&1; then
        echo "[$(date -u +%H:%M:%S)] $A: $(python3 ~/llm/bench/speed_probe.py "$X" | tail -1)"
        echo "[$(date -u +%H:%M:%S)] $A $T: $(python3 ~/llm/bench/ctx_ask.py "$T" "$B/$A-$T.json" "$X" | tail -1) | VRAM $(vram) MiB"
        cp ~/llm/"$([[ $A == qwen* ]] && echo ninfer || echo glimmer)"-server.log "$B/$A-$T.server.log"
    else echo "$A did not start"; tail -4 "$B/$A.start" | cut -c1-300; fi
done
tmux kill-session -t =llm 2>/dev/null; sleep 5
env -u CARD bash ~/start-comfy.sh
echo "ctxprec: ALL DONE"
