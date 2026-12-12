#!/usr/bin/env bash
# 2026-12-10: Qwen4-35B-A3B-Unbound v1.2 on ninfer, A/B against the saved v1.0 runs from 2026-12-08/09.
# Converts the v1.2 Q4_K_M shard (engram Q8_0 + mmproj are the same files as v1.0), starts it on the 32 GB card,
# runs the speed bench and the same eval set v1.0 got (hard x5, base x2, 10 languages, 3 RP scenes x 3 seeds),
# then gives the card back to ComfyUI. Run in tmux: tmux new -d -s q4v12 "bash ~/qwen4-v12-test.sh"
set -euo pipefail
G=/mnt/hdd/llm/qwen4-unbound-v1.2/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf
OUTD=$HOME/models/llm/qwen4-unbound-v1.2-ninfer
A=$OUTD/qwen4-35b-a3b-unbound-q4km-vision.ninfer
L=qwen4-v12
mkdir -p "$OUTD"
cd ~/llm
log() { echo "[$(date -Is)] $*"; }

if [ ! -f "$A" ]; then
    log "converting v1.2"
    ~/ComfyUI/venv/bin/python ~/llm/convert_qwen4_unbound.py --q4 "$G" --out "$A" \
        --name Qwen4-35B-A3B-Unbound-v1.2-Q4_K_M > "$OUTD/convert-v12.log" 2>&1 || { log "convert failed"; tail -20 "$OUTD/convert-v12.log"; exit 1; }
    tail -3 "$OUTD/convert-v12.log"
fi

source "$HOME/llm/bench/bench-common.sh"
test -s deep-test.sh && test -s run-eval.sh || { echo "Missing historical evaluation scripts"; exit 1; }
PYTHONPATH="$HOME" python3 -c 'import grade_sandbox; grade_sandbox.check_runtime()'
python3 "$HOME/qwen_artifact.py" "$A" v1.2
[[ ! -e $L-test.done && ! -e bench-$L-ninfer.json ]] || { echo "Existing run. Choose a fresh label."; exit 1; }
start_run "$L" "$HOME/llm/bench/out/$L" "$0" "$A"

log "bench"
python3 ~/llm-bench.py --label $L-ninfer --json-out bench-$L-ninfer.json > bench-$L-ninfer.log 2>&1
log "deep test"
bash ~/llm/deep-test.sh $L
log "hard x2 + base"
bash ~/llm/run-eval.sh $L
grep -h "TOTAL" deep-hard-$L.log hard-$L.log deep-base-$L.log base-$L.log
grep -h SUMMARY deep-lang-$L.log

log "giving the card back to ComfyUI"
finish_run "$HOME/llm/bench/out/$L"
touch ~/llm/$L-test.done
log "DONE"
