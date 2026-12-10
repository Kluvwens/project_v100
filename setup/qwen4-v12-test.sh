#!/usr/bin/env bash
# 2026-12-10: Qwen4-35B-A3B-Unbound v1.2 on ninfer, A/B against the saved v1.0 runs from 2026-12-08/09.
# Converts the v1.2 Q4_K_M shard (engram Q8_0 + mmproj are the same files as v1.0), starts it on the 32 GB card,
# runs the speed bench and the same eval set v1.0 got (hard x5, base x2, 10 languages, 3 RP scenes x 3 seeds),
# then gives the card back to ComfyUI. Run in tmux: tmux new -d -s q4v12 "bash ~/qwen4-v12-test.sh"
set -uo pipefail
G=/mnt/hdd/llm/qwen4-unbound-v1.2/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf
OUTD=$HOME/models/llm/qwen4-unbound-v1.2-ninfer
A=$OUTD/qwen4-35b-a3b-unbound-q4km-vision.ninfer
L=qwen4-v12
cd ~/llm
log() { echo "[$(date -Is)] $*"; }

if [ ! -f "$A" ]; then
    log "converting v1.2"
    ~/ComfyUI/venv/bin/python ~/llm/convert_qwen4_unbound.py --q4 "$G" --out "$A" \
        --name Qwen4-35B-A3B-Unbound-v1.2-Q4_K_M > "$OUTD/convert-v12.log" 2>&1 || { log "convert failed"; tail -20 "$OUTD/convert-v12.log"; exit 1; }
    tail -3 "$OUTD/convert-v12.log"
fi

# only take the 32 GB card while the bot has nothing queued or running
for _ in $(seq 1 360); do
    n=$(python3 -c "import json;print(len(json.load(open('/home/alara/discord-bot/state.json')).get('jobs',[])))")
    [ "$n" = "0" ] && break
    log "bot has $n job(s); waiting"; sleep 10
done
tmux kill-session -t =comfy 2>/dev/null || true
bash ~/start-ninfer.sh "$A" || { log "ninfer failed to start"; env -u CARD bash ~/start-comfy.sh; exit 1; }

log "bench"
python3 ~/llm-bench.py --label $L-ninfer --json-out bench-$L-ninfer.json > bench-$L-ninfer.log 2>&1
log "deep test"
bash ~/llm/deep-test.sh $L
log "hard x2 + base"
bash ~/llm/run-eval.sh $L
grep -h "TOTAL" deep-hard-$L.log hard-$L.log deep-base-$L.log base-$L.log
grep -h SUMMARY deep-lang-$L.log

log "giving the card back to ComfyUI"
tmux kill-session -t =llm 2>/dev/null || true
sleep 3
# a tmux server started by start-comfy16.sh carries CARD=16 into every session; unset it or this restarts comfy16
env -u CARD bash ~/start-comfy.sh
touch ~/llm/$L-test.done
log "DONE"
