#!/usr/bin/env bash
# 2026-12-13: Qwen4 Unbound v1.4: download the new Q4_K_M shard 1, convert, then the same tests v1.3 got on 12-11:
# RP low/off seeds 4-7 (5k thinking cap at low, as rp-rerun.sh) and the lite suite (RP seeds 1-3, hard x3, HumanEval+).
# Engram Q8_0 (5264f7d4...), shard 2 (4efe6316...) and mmproj-Q8_0 (e06be4b4...) are byte-identical to v1.3, so only
# shard 1 is new. The .ngram is shared: a symlink made before converting makes the converter reuse it.
#   tmux new -d -s q4v14 "bash ~/qwen4-v14-test.sh 2>&1 | tee -a ~/llm/bench/out/qbench-v14.log"
set -uo pipefail
D=/mnt/hdd/llm/qwen4-unbound-v1.4
G=Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf
URL="https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/resolve/v1.4/Q4_K_M/$G"
SHA=363ff3fa2e4011d227aedf2504eb733fa77ab11c8d95f65a9e33f184da21d52b
SIZE=23227867264
OUTD=$HOME/models/llm/qwen4-unbound-v1.4-ninfer
A=qwen4-35b-a3b-unbound-q4km-vision.ninfer
NG=$HOME/models/llm/qwen4-unbound-ninfer/$A.ngram
B=~/llm/bench/out
COMMON='"top_k":20,"presence_penalty":0,"frequency_penalty":0'
log() { echo "[$(date -Is)] $*"; }
mkdir -p "$D" "$OUTD"

if [ ! -f "$D/$G.ok" ]; then
    log "downloading v1.4 $G"
    curl -sS -L -C - --fail --retry 5 --retry-delay 5 --output "$D/$G.part" "$URL" || { log "download failed"; exit 1; }
    [ "$(stat -c%s "$D/$G.part")" = "$SIZE" ] || { log "size mismatch"; exit 1; }
    log "verifying sha256"
    echo "$SHA  $D/$G.part" | sha256sum -c - || exit 1
    mv -f "$D/$G.part" "$D/$G"; touch "$D/$G.ok"
fi
log "download verified"

if [ ! -f "$OUTD/$A" ]; then
    ln -sfn "$NG" "$OUTD/$A.ngram"
    log "converting v1.4"
    ~/ComfyUI/venv/bin/python ~/llm/convert_qwen4_unbound.py --q4 "$D/$G" --out "$OUTD/$A" --name Qwen4-35B-A3B-Unbound-v1.4-Q4_K_M \
        > "$OUTD/convert-v14.log" 2>&1 || { log "convert failed"; tail -20 "$OUTD/convert-v14.log"; exit 1; }
    tail -3 "$OUTD/convert-v14.log"
fi

# RP rerun seeds (as rp-rerun.sh's run_model), then the lite suite, which gives the card back to ComfyUI at the end.
O=$B/v14b; mkdir -p "$O"
while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('/home/alara/discord-bot/state.json'))['jobs']) else 1)"; do
    log "waiting for the bot's big-lane jobs"; sleep 30
done
tmux kill-session -t =comfy 2>/dev/null || true
EXTRA_ARGS="--request-log-jsonl $O/reqlog.jsonl" bash ~/start-ninfer.sh "$OUTD/$A" || { log "LLM failed to start"; env -u CARD bash ~/start-comfy.sh; exit 1; }
log "v14b: RP low + 5k thinking cap"
[ -f "$O/rp-low.json" ] || python3 ~/llm-rp-test.py --label v14b-rp-low --out "$O/rp-low.json" --seeds 4,5,6,7 \
    --temp 0.7 --top-p 0.95 --extra "{\"reasoning_effort\":\"low\",\"thinking_budget\":5000,\"min_p\":0.05,$COMMON}" > "$O/rp-low.log" 2>&1
log "v14b: RP off"
[ -f "$O/rp-off.json" ] || python3 ~/llm-rp-test.py --label v14b-rp-off --out "$O/rp-off.json" --seeds 4,5,6,7 \
    --temp 0.7 --top-p 0.95 --extra "{\"reasoning_effort\":\"none\",\"min_p\":0,$COMMON}" > "$O/rp-off.log" 2>&1
grep -h SUMMARY "$O/rp-low.log" "$O/rp-off.log" | cut -c1-200
tmux kill-session -t =llm 2>/dev/null || true
sleep 3

LITE=1 bash ~/llm/bench/run-bench-lite.sh v14 "$OUTD/$A"
