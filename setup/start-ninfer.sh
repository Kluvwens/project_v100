#!/usr/bin/env bash
# Start ashalliants/ninfer-3090 v0.25.0 (V100 build) in tmux session "llm" on :8080, LAN-visible.
# Defaults to our converted Qwen4-35B-A3B-Unbound v1.3 (since 2026-12-11; v1.2 and v1.0 are archived in /mnt/hdd/llm/qwen4-unbound-v1.2/ and -v1/)
# (Q4_K_M + Q5_K/Q6_K cap + Q8_0 engram + vision) on
# the 32 GB V100: 131k ctx, INT8 KV, MTP-3, 100% of all 10,240 experts in VRAM (~28.4 GiB, 4.06 GiB
# free via elastic KV), --vision ready (~192 ms encode, 1.75 s total, ~24 GiB host RSS / 37 GiB free),
# and the 20.35 GiB n-gram table read via O_DIRECT NVMe (NGRAM_RAM=0, ~143-158 t/s decode, ~1,985 t/s
# 22k prefill; pass NGRAM_RAM=auto to hold the n-gram table in host RAM instead).
# The launcher checks both queues before taking the 32 GB GPU.
#
# For the ultra-lean 6.5 GiB host-RAM / ~12 s boot mode (no vision), run:
#   bash start-ninfer-novision.sh
#
# Usage:
#   bash start-ninfer.sh [model.ninfer]
#   DRAFT=2 bash start-ninfer.sh
#   NGRAM_RAM=auto bash start-ninfer.sh
#   VISION=0 bash start-ninfer.sh
set -euo pipefail

BIN=${BIN:-$HOME/llm/ninfer-v100/ninfer-v100-linux-x64-0.25.0-rtx3090/ninfer-serve}
MODEL=${1:-$HOME/models/llm/qwen4-unbound-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer}
if [[ $# == 0 && -f $HOME/.v100-ninfer-model ]]; then
    IFS= read -r MODEL < "$HOME/.v100-ninfer-model"
fi
DEVICE=${DEVICE:-1}
CTX=${CTX:-131072}
KV=${KV:-int8}
DRAFT=${DRAFT:-3}
PREFILL_CHUNK=${PREFILL_CHUNK:-1024}
NGRAM_RAM=${NGRAM_RAM:-0}
VISION=${VISION:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}
LOG=$HOME/llm/ninfer-server.log

ulimit -l unlimited 2>/dev/null || true
MEMLOCK=$(ulimit -l)
MEMLOCK_OK=0
if [ "$MEMLOCK" = "unlimited" ] || [ "${MEMLOCK:-0}" -ge 26214400 ] 2>/dev/null; then
    MEMLOCK_OK=1
fi

MODE_ARGS=""
if [ "$VISION" != "0" ]; then
    MODE_ARGS="--vision"
    if [ "$MEMLOCK_OK" -eq 0 ]; then
        MODE_ARGS="$MODE_ARGS --allow-unlocked-host-memory"
    fi
else
    MODE_ARGS="--partial-ram-residency"
fi

SPEC_ARGS=""
if [ "$DRAFT" -gt 0 ] 2>/dev/null; then
    SPEC_ARGS="--spec mtp --draft-tokens $DRAFT --mtp-joint-acceptance --gdn-async-commit"
fi

ARGS="$MODEL $MODE_ARGS --host 0.0.0.0 --port 8080 --model-id qwen"
ARGS="$ARGS --max-concurrency 1 --max-context $CTX --kv-capacity $CTX --kv-dtype $KV"
ARGS="$ARGS --prefill-chunk $PREFILL_CHUNK --ngram-ram-mib $NGRAM_RAM"
ARGS="$ARGS --shared-expert-stream --gdn-head-map --moe-precast-input $SPEC_ARGS $EXTRA_ARGS"

source "$HOME/gpu-handoff.sh" || exit 1
[[ -s $MODEL ]] || { echo "Missing model: $MODEL" >&2; exit 1; }
if [[ $MODEL == *qwen4-35b-a3b-unbound-q4km-vision.ninfer ]]; then
    python3 "$HOME/qwen_artifact.py" "$MODEL"
fi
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
tmux new -d -s llm -e "V100_RUN_ID=${V100_RUN_ID:-}" 9>&- "ulimit -l unlimited 2>/dev/null || true; LD_LIBRARY_PATH=/usr/local/cuda/lib64 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$DEVICE NINFER_SM70_TENSOR_CORES=1 $BIN $ARGS 2>&1 | tee $LOG"

for _ in $(seq 1 180); do  # 6 min: loads from the HDD take ~2-3 min
    if ! tmux has-session -t =llm 2>/dev/null; then
        echo "ninfer-serve exited early; last log lines:"
        tail -25 "$LOG"
        exit 1
    fi
    if curl -sf -m 3 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
        echo "ninfer-serve up: $MODEL ($MODE_ARGS, draft=$DRAFT)"
        exit 0
    fi
    sleep 2
done
echo "ninfer-serve did not finish loading in time; last log lines:"
tail -25 "$LOG"
exit 1
