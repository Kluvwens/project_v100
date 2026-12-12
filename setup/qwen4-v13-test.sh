#!/usr/bin/env bash
# 2026-12-11: Qwen4 Unbound v1.3: wait for the download, convert, then the same card-settings short suite v1.0/v1.2 got on 12-10.
set -euo pipefail
G=/mnt/hdd/llm/qwen4-unbound-v1.3/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf
OUTD=$HOME/models/llm/qwen4-unbound-v1.3-ninfer
A=$OUTD/qwen4-35b-a3b-unbound-q4km-vision.ninfer
log() { echo "[$(date -Is)] $*"; }
while [ ! -f "$G.ok" ]; do tmux has-session -t =dl-q4v13 2>/dev/null || { log "download ended without .ok"; exit 1; }; sleep 10; done
log "download verified"
mkdir -p "$OUTD"
if [ ! -f "$A" ]; then
    log "converting v1.3"
    ~/ComfyUI/venv/bin/python ~/llm/convert_qwen4_unbound.py --q4 "$G" --out "$A" --name Qwen4-35B-A3B-Unbound-v1.3-Q4_K_M \
        > "$OUTD/convert-v13.log" 2>&1 || { log "convert failed"; tail -20 "$OUTD/convert-v13.log"; exit 1; }
    tail -3 "$OUTD/convert-v13.log"
fi
LITE=1 bash ~/llm/bench/run-bench.sh v13 "$A"
