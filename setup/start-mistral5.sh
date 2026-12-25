#!/usr/bin/env bash
# (Re)start llama-server (our llama-volta build) with Mistral-5-Nano-95B-A7B-Unbound (MXFP4_MOE + Q8_0 vision)
# in tmux session "llm" on :8080. The model (50 GiB) does not fit in the 32 GB V100: all experts are kept in pinned
# RAM (~45 GiB) and the most used ones are cached in VRAM (--moe-cache-fit picks the sizes; docs/moe-cache.md in llama.cpp).
# Runs on the 32 GB V100 (pinned by UUID). Stop the 32 GB ComfyUI first (`tmux kill-session -t =comfy`).
#
# Recommended sampling (model card): temperature 1.0, top_p 1.0, min_p 0.005 (top_p 0.95 causes loops).
# Reasoning effort via chat_template_kwargs: {"reasoning_effort": "low"|"high"|"max"} (default high).
#
# Usage:
#   bash start-mistral5.sh [model.gguf]
#   SPEC=mtp DRAFT_NMAX=1 bash start-mistral5.sh   # MTP drafting: edits +18 %, code +7 %, prose same, reading -20 % (MISTRAL5-NANO.md)
#   NCMOE=23 bash start-mistral5.sh        # fixed split, first 23 layers in RAM: a third slower, but 30 GB of RAM stay free
#   VISION=0 bash start-mistral5.sh
#   CTX=262144 bash start-mistral5.sh
#   EXTRA_ARGS="..." bash start-mistral5.sh
set -euo pipefail

BIN=${BIN:-$HOME/llm/llama-dev/build-fp32/bin/llama-server}
DIR=${DIR:-$HOME/models/llm/mistral5-nano-unbound}
MODEL=${1:-$DIR/MXFP4_MOE/Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-00001-of-00002.gguf}
MMPROJ=${MMPROJ:-$DIR/mmproj-Q8_0.gguf}
DRAFT=${DRAFT:-$DIR/MTP/mtp-Mistral-5-Nano-95B-A7B-Unbound-MXFP4.gguf}
TEMPLATE=${TEMPLATE:-$DIR/chat-template-unsloth.jinja}  # matches Mistral's tokenizer more often than the one in the GGUF
GPU=${GPU:-GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3}
ALIAS=${ALIAS:-mistral5}
CTX=${CTX:-131072}
KV=${KV:-q8_0}
VISION=${VISION:-1}
SPEC=${SPEC:-none}
DRAFT_NMAX=${DRAFT_NMAX:-3}
NCMOE=${NCMOE:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
LOG=$HOME/llm/mistral5-server.log

for f in "$BIN" "$MODEL" "$TEMPLATE"; do
    [ -f "$f" ] || { echo "missing: $f" >&2; exit 2; }
done

ARGS="--model $MODEL --alias $ALIAS --device CUDA0 --split-mode none --gpu-layers all --fit off"
ARGS="$ARGS --ctx-size $CTX --parallel 1 --flash-attn on --cache-type-k $KV --cache-type-v $KV"
ARGS="$ARGS --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --jinja --chat-template-file $TEMPLATE"
ARGS="$ARGS --host 0.0.0.0 --port 8080"
if [ -n "$NCMOE" ]; then
    ARGS="$ARGS --n-cpu-moe $NCMOE"
else
    ARGS="$ARGS --moe-cache-fit"
fi
if [ "$VISION" != "0" ] && [ -f "$MMPROJ" ]; then
    ARGS="$ARGS --mmproj $MMPROJ"
fi
case $SPEC in
    none) ;;
    mtp) ARGS="$ARGS --spec-type draft-mtp -md $DRAFT --spec-draft-n-max $DRAFT_NMAX" ;;
    *) echo "SPEC must be mtp or none" >&2; exit 2 ;;
esac

# whatever serves :8080 now; with 45 GiB of pinned RAM it needs some seconds after the kill to give the VRAM back
OLD=$(ss -Htlnp 'sport = :8080' | grep -oP 'pid=\K[0-9]+' | sort -u || true)
tmux kill-session -t =llm 2>/dev/null || true
for pid in $OLD; do
    for _ in $(seq 1 120); do [ -d "/proc/$pid" ] || break; sleep 0.5; done
done
for _ in $(seq 1 40); do
    ss -Htln 'sport = :8080' | grep -q . || break
    sleep 0.5
done
rm -f "$LOG"
tmux new -d -s llm "CUDA_VISIBLE_DEVICES=$GPU $BIN $ARGS $EXTRA_ARGS 2>&1 | tee $LOG"

for _ in $(seq 1 180); do
    if ! tmux has-session -t =llm 2>/dev/null; then
        echo "llama-server exited early; last log lines:"
        tail -25 "$LOG"
        exit 1
    fi
    if curl -sf -m 2 http://127.0.0.1:8080/health | grep -q ok; then
        echo "llama-server up: $MODEL (alias=$ALIAS, ctx=$CTX, kv=$KV, spec=$SPEC, vision=$VISION, experts=$([ -n "$NCMOE" ] && echo "first $NCMOE layers in RAM" || echo "RAM + VRAM cache"))"
        exit 0
    fi
    sleep 2
done
echo "llama-server did not come up in time; last log lines:"
tail -25 "$LOG"
exit 1
