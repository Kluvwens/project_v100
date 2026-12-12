#!/usr/bin/env bash
# Start ninfer-serve (0.25.0, V100 build) with Inkling-2-Mini-Unbound v3.1 in tmux session "llm" on :8080.
# The artifact is our exact repack of nokeepai's v3.1 NVFP4 checkpoint (setup/inkling2-to-gguf.sh, then
# ninfer's inkling2_gguf recipe via setup/inkling2-ninfer-convert.sh), with Unsloth's DSpark drafter and BF16
# vision tower: nothing re-quantized. The launcher checks both queues before taking the 32 GB GPU.
#
# Defaults: vision on, Inco's DFlash2 drafter (dflash2/ beside the model, pinned like ninfer's
# download-model.sh; 101-148 t/s vs DSpark's 82-137, identical outputs: speculation here never changes the answer;
# falls back to the model's own DSpark drafter when that folder is missing), 131,072 context (262,144 fits too: CTX=262144), FP16 KV (exact; KV=int8 is a lossy opt-in for
# Inkling), and --reasoning-loop conclude (every 512 thinking tokens, a run that keeps repeating 12-word passages
# is closed and the model is told to answer; the Unbound card says v3.1 still loops sometimes; LOOP=off).
#
# Usage:
#   bash start-inkling.sh [model.ninfer]
#   SPEC=dspark bash start-inkling.sh       # the model's own DSpark drafter instead (same output, slower)
#   SPEC=none VISION=0 CTX=262144 LOOP=off bash start-inkling.sh
set -euo pipefail

BIN=${BIN:-$HOME/llm/ninfer-v100/ninfer-v100-linux-x64-0.25.0-rtx3090/ninfer-serve}
MODEL=${1:-$HOME/models/llm/inkling2-unbound-ninfer/inkling2-mini-unbound-v31.ninfer}
DFLASH2_DIR=${DFLASH2_DIR:-$HOME/models/llm/inkling2-unbound-ninfer/dflash2}
DEVICE=${DEVICE:-1}
CTX=${CTX:-131072}
KV=${KV:-fp16}
SPEC=${SPEC:-dflash2}
[ "$SPEC" = dflash2 ] && [ ! -f "$DFLASH2_DIR/model.safetensors" ] && SPEC=dspark
VISION=${VISION:-1}
LOOP=${LOOP:-conclude}
EXTRA_ARGS=${EXTRA_ARGS:-}
LOG=$HOME/llm/ninfer-server.log

ulimit -l unlimited 2>/dev/null || true
MEMLOCK=$(ulimit -l)
ARGS="$MODEL --host 0.0.0.0 --port 8080 --model-id inkling --max-context $CTX --kv-dtype $KV --reasoning-loop $LOOP"
if [ "$MEMLOCK" != "unlimited" ]; then
    ARGS="$ARGS --allow-unlocked-host-memory"   # memlock is ~8 GB here; the real pins decide (see start-ninfer.sh)
fi
[ "$VISION" != "0" ] && ARGS="$ARGS --vision"
case "$SPEC" in
    dspark) ARGS="$ARGS --spec dspark" ;;
    dflash2) ARGS="$ARGS --spec dflash2 --draft-model $DFLASH2_DIR" ;;
    none) ;;
    *) echo "SPEC must be dspark, dflash2 or none" >&2; exit 2 ;;
esac

source "$HOME/gpu-handoff.sh" || exit 1
[[ -s $MODEL ]] || { echo "Missing model: $MODEL" >&2; exit 1; }
[[ -x "$BIN" ]] || { echo "Missing executable: $BIN" >&2; exit 1; }
gpu_take_for_llm || exit 1
# wait until whatever served :8080 (ninfer, RustingStrata or llama-server) has let go of the port
for _ in $(seq 1 40); do
    ss -Htln 'sport = :8080' | grep -q . || break
    sleep 0.5
done
listeners=$(ss -Htln 'sport = :8080')
[[ -z $listeners ]] || { echo "port 8080 is still busy" >&2; exit 1; }
rm -f "$LOG"
tmux new -d -s llm 9>&- "ulimit -l unlimited 2>/dev/null || true; LD_LIBRARY_PATH=/usr/local/cuda/lib64 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$DEVICE NINFER_SM70_TENSOR_CORES=1 $BIN $ARGS $EXTRA_ARGS 2>&1 | tee $LOG"

for _ in $(seq 1 60); do
    if ! tmux has-session -t =llm 2>/dev/null; then
        echo "ninfer-serve exited early; last log lines:"
        tail -25 "$LOG"
        exit 1
    fi
    if curl -sf -m 3 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
        echo "ninfer-serve up: $MODEL (spec=$SPEC, vision=$VISION, ctx=$CTX, kv=$KV, loop=$LOOP)"
        exit 0
    fi
    sleep 2
done
echo "ninfer-serve did not finish loading in time; last log lines:"
tail -25 "$LOG"
exit 1
