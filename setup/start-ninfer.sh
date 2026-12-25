#!/usr/bin/env bash
# (Re)start ashalliants/ninfer-3090 v0.27.0 (V100 build) in tmux session "llm" on :8080, LAN-visible.
# Defaults to our converted Qwen4-35B-A3B-Unbound v1.3 (since 2026-12-11; v1.2 and v1.0 were deleted 2026-12-22, v1.4 and v2.0 are in /mnt/hdd/llm/)
# (Q4_K_M + Q5_K/Q6_K cap + Q8_0 engram + vision) on
# the 32 GB V100: 512k ctx, INT8 KV, MTP-3, 100% of all 10,240 experts in VRAM (~28.4 GiB, 4.06 GiB
# free via elastic KV), --vision ready (~192 ms encode, 1.75 s total, ~24 GiB host RSS / 37 GiB free),
# and the 20.35 GiB n-gram table read via O_DIRECT NVMe (NGRAM_RAM=0, ~143-158 t/s decode, ~4,700 t/s
# prefill; pass NGRAM_RAM=auto to hold the n-gram table in host RAM instead).
# Stop the 32 GB ComfyUI first (`tmux kill-session -t =comfy`): both won't fit in VRAM.
#
# For the lean ~15 GiB host-RAM / ~12 s boot mode (no vision), run:
#   bash start-ninfer-novision.sh
#
# Usage:
#   bash start-ninfer.sh [model.ninfer]
#   DRAFT=2 bash start-ninfer.sh
#   NGRAM_DRAFT=0 bash start-ninfer.sh      # disable n-gram copy drafting alongside MTP
#   HOST_CTX_MIB=8192 bash start-ninfer.sh  # RAM for saved chats (fixed at startup, ~12.5 KiB per token)
#   NVME_CTX_MIB=0 bash start-ninfer.sh     # saved chats in RAM only (default: up to 16 GB more in a scratch file on the NVMe)
#   NGRAM_RAM=auto bash start-ninfer.sh
#   VISION=0 bash start-ninfer.sh
set -euo pipefail

# Our 0.27.0 build: prompts read ~69 % faster than the release (setup/llm-speedup/README.md). Release: BIN=$HOME/llm/ninfer-v100/ninfer-v100-linux-x64-0.27.0-rtx3090/ninfer-serve
BIN=${BIN:-$HOME/llm/ninfer-v100/ninfer-0.27.0-q4k-down/ninfer-serve}
MODEL=${1:-$HOME/models/llm/qwen4-unbound-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer}
DEVICE=${DEVICE:-1}
CTX=${CTX:-524288}
KV=${KV:-int8}
DRAFT=${DRAFT:-3}
NGRAM_DRAFT=${NGRAM_DRAFT:-15}
PREFILL_CHUNK=${PREFILL_CHUNK:-1024}
NGRAM_RAM=${NGRAM_RAM:-0}
VISION=${VISION:-1}
HOST_CTX_MIB=${HOST_CTX_MIB:-4096}
NVME_CTX_MIB=${NVME_CTX_MIB:-16384}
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
else
    MODE_ARGS="--partial-ram-residency"
fi
if [ "$MEMLOCK_OK" -eq 0 ]; then  # both modes pin more than the 8 MB the tmux server may lock
    MODE_ARGS="$MODE_ARGS --allow-unlocked-host-memory"
fi

SPEC_ARGS=""
if [ "$DRAFT" -gt 0 ] 2>/dev/null; then
    SPEC_ARGS="--spec mtp --draft-tokens $DRAFT --mtp-joint-acceptance --gdn-async-commit"
    if [ "$NGRAM_DRAFT" -gt 0 ] 2>/dev/null; then
        SPEC_ARGS="$SPEC_ARGS --ngram-draft-tokens $NGRAM_DRAFT"
    fi
fi

ARGS="$MODEL $MODE_ARGS --host 0.0.0.0 --port 8080 --model-id qwen"
ARGS="$ARGS --max-concurrency 1 --max-context $CTX --kv-capacity $CTX --kv-dtype $KV --host-context-mib $HOST_CTX_MIB"
if [ "$NVME_CTX_MIB" -gt 0 ] 2>/dev/null; then  # grows as needed, removed at exit; ~/llm is on the NVMe even when the model is on the HDD
    ARGS="$ARGS --context-nvme-mib $NVME_CTX_MIB --context-nvme-dir $HOME/llm"
fi
ARGS="$ARGS --prefill-chunk $PREFILL_CHUNK --ngram-ram-mib $NGRAM_RAM"
ARGS="$ARGS --shared-expert-stream --gdn-head-map --moe-precast-input $SPEC_ARGS $EXTRA_ARGS"

# whatever serves :8080 now; Mistral 5's 45 GiB of pinned RAM takes some seconds after the kill to come back
OLD=$(ss -Htlnp 'sport = :8080' | grep -oP 'pid=\K[0-9]+' | sort -u || true)
tmux kill-session -t =llm 2>/dev/null || true
for pid in $OLD; do
    for _ in $(seq 1 120); do [ -d "/proc/$pid" ] || break; sleep 0.5; done
done
# wait until whatever served :8080 (ninfer, RustingStrata or llama-server) has let go of the port
for _ in $(seq 1 40); do
    ss -Htln 'sport = :8080' | grep -q . || break
    sleep 0.5
done
rm -f "$LOG"
tmux new -d -s llm "ulimit -l unlimited 2>/dev/null || true; LD_LIBRARY_PATH=/usr/local/cuda/lib64 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$DEVICE NINFER_SM70_TENSOR_CORES=1 $BIN $ARGS 2>&1 | tee $LOG"

for _ in $(seq 1 180); do  # 6 min: loads from the HDD take ~2-3 min
    if ! tmux has-session -t =llm 2>/dev/null; then
        echo "ninfer-serve exited early; last log lines:"
        tail -25 "$LOG"
        exit 1
    fi
    if curl -sf http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
        echo "ninfer-serve up: $MODEL ($MODE_ARGS, draft=$DRAFT, ngram_draft=$NGRAM_DRAFT, host_ctx=${HOST_CTX_MIB}MiB, nvme_ctx=${NVME_CTX_MIB}MiB)"
        exit 0
    fi
    sleep 2
done
echo "ninfer-serve did not finish loading in time; last log lines:"
tail -25 "$LOG"
exit 1
