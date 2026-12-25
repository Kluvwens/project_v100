#!/usr/bin/env bash
# (Re)start ninfer-all (our V100 build, setup/mistral5-ninfer/) with Mistral-5-Nano-95B-A7B-Unbound
# in tmux session "llm" on :8080. All experts are kept in pinned RAM (~45 GiB); the most used ones are cached in VRAM.
# Runs on the 32 GB V100. Stop the 32 GB ComfyUI first (`tmux kill-session -t =comfy`).
# The llama.cpp version of the same model is start-mistral5.sh.
#
# Reasoning effort per request: "reasoning_effort": "low"|"high"|"max" (default high). Sampling defaults: temperature 1, top_p 1, min_p 0.005.
#
# Usage:
#   bash start-mistral5-ninfer.sh [model.ninfer]
#   SPEC=none bash start-mistral5-ninfer.sh     # no MTP drafts
#   VISION=0 bash start-mistral5-ninfer.sh
#   CTX=262144 bash start-mistral5-ninfer.sh
#   RESIDENCY=disk bash start-mistral5-ninfer.sh   # ~10 GB of RAM instead of ~57: experts from disk, cached in free RAM. ~10 % slower once warm, ~22 t/s if RAM is short (measured on the NVMe)
#   EXTRA_ARGS="..." bash start-mistral5-ninfer.sh
set -euo pipefail

BIN=${BIN:-$HOME/llm/ninfer-all/ninfer-serve}
MODEL=${1:-$HOME/models/llm/mistral5-nano-ninfer/mistral5-nano-unbound-mxfp4.ninfer}
PROFILE=${PROFILE:-${MODEL%.ninfer}.experts}   # recorded expert counts: the cache starts with the most used experts
GPU=${GPU:-GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3}
ALIAS=${ALIAS:-mistral5}
CTX=${CTX:-131072}
VISION=${VISION:-1}
SPEC=${SPEC:-auto}        # auto = the engine's own choice: 2 MTP drafts + context lookup
RESIDENCY=${RESIDENCY:-host}
HOST_CACHE_MIB=${HOST_CACHE_MIB:-3072}   # pinned RAM for saved chats. The engine default (8192) uses up the 64 GB with 45 GiB of experts and froze the server on 2026-12-23
EXTRA_ARGS=${EXTRA_ARGS:-}
LOG=$HOME/llm/mistral5-ninfer.log

for f in "$BIN" "$MODEL"; do
    [ -f "$f" ] || { echo "missing: $f" >&2; exit 2; }
done

ARGS="$MODEL --expert-residency $RESIDENCY --max-context $CTX --max-concurrency 1 --model-id $ALIAS --host 0.0.0.0 --port 8080 --host-cache-mib $HOST_CACHE_MIB"
[ "$VISION" = "0" ] || ARGS="$ARGS --vision"
[ "$SPEC" = "auto" ] || ARGS="$ARGS --spec $SPEC"
[ ! -f "$PROFILE" ] || ARGS="$ARGS --expert-profile $PROFILE"

# whatever serves :8080 now; with 45 GiB of pinned RAM it needs some seconds after the kill to give the memory back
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
tmux new -d -s llm "LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64 CUDA_VISIBLE_DEVICES=$GPU $BIN $ARGS $EXTRA_ARGS 2>&1 | tee $LOG"

for _ in $(seq 1 180); do
    if ! tmux has-session -t =llm 2>/dev/null; then
        echo "ninfer-serve exited early; last log lines:"
        tail -25 "$LOG"
        exit 1
    fi
    if curl -sf -m 2 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
        echo "ninfer-serve up: $MODEL (alias=$ALIAS, ctx=$CTX, spec=$SPEC, vision=$VISION, experts=$RESIDENCY)"
        exit 0
    fi
    sleep 2
done
echo "ninfer-serve did not finish loading in time; last log lines:"
tail -25 "$LOG"
exit 1
