#!/usr/bin/env bash
# (Re)start llama-server (mistrjirka/llama.cpp v100-optimized) with Muse-Glimmer-1.5-30B-Unbound
# (Q4_K_M + Q8_0 vision mmproj + DFlash-2 Q4_0 speculative drafter, n_max=7) in tmux session "llm" on :8080.
# Defaults to the FP32-accumulating FlashAttention build (build-fp32/) for long-context accuracy
# (95/100 @ 223k, 81/100 @ 357k vs 87/52 on FP16 FA). Set FP32_FA=0 for the FP16 FA build.
# Runs on the 32 GB V100 (pinned by UUID). Stop the 32 GB ComfyUI first (`tmux kill-session -t =comfy`).
#
# Recommended sampling (model card): temperature 1.0, top_p 0.95, top_k 64 (avoid greedy temp=0).
# Reasoning effort via chat_template_kwargs: {"reasoning_effort": "low"|"medium"|"high"|"xhigh"}.
#
# Usage:
#   bash start-glimmer.sh [model.gguf]
#   FP32_FA=0 bash start-glimmer.sh        # FP16 FlashAttention build (slightly faster prose, worse >200k ctx)
#   DRAFT_NMAX=3 bash start-glimmer.sh     # override DFlash-2 draft length
#   VISION=0 bash start-glimmer.sh
#   SPEC=none bash start-glimmer.sh
#   CTX=393216 bash start-glimmer.sh
set -euo pipefail

FP32_FA=${FP32_FA:-1}
if [ -z "${BIN:-}" ]; then
    if [ "$FP32_FA" != "0" ] && [ -x "$HOME/llm/llama-dev/build-fp32/bin/llama-server" ]; then
        BIN="$HOME/llm/llama-dev/build-fp32/bin/llama-server"  # llama-volta + our Q6_K patch, 2.7 % faster writing steps (setup/llm-speedup/README.md)
    elif [ "$FP32_FA" != "0" ] && [ -x "$HOME/llm/llama-volta/build-fp32/bin/llama-server" ]; then
        BIN="$HOME/llm/llama-volta/build-fp32/bin/llama-server"
    else
        BIN="$HOME/llm/llama-volta/build/bin/llama-server"
    fi
fi
DIR=${DIR:-$HOME/models/llm/muse-glimmer-1.5-unbound}
MODEL=${1:-$DIR/Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf}
MMPROJ=${MMPROJ:-$DIR/mmproj-Muse-Glimmer-1.5-30B-Unbound-Q8_0.gguf}
DRAFT=${DRAFT:-$DIR/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf}
GPU=${GPU:-GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3}
ALIAS=${ALIAS:-glimmer}
CTX=${CTX:-262144}
KV=${KV:-q8_0}
VISION=${VISION:-1}
SPEC=${SPEC:-dflash2}
DRAFT_NMAX=${DRAFT_NMAX:-7}
BATCH=${BATCH:-2048}
UBATCH=${UBATCH:-512}
EXTRA_ARGS=${EXTRA_ARGS:-}
LOG=$HOME/llm/glimmer-server.log

ARGS="--model $MODEL --alias $ALIAS --device CUDA0 --split-mode none --gpu-layers all --fit off"
ARGS="$ARGS --ctx-size $CTX --parallel 1 --batch-size $BATCH --ubatch-size $UBATCH"
ARGS="$ARGS --flash-attn on --cache-type-k $KV --cache-type-v $KV"
ARGS="$ARGS --temp 1.0 --top-p 0.95 --top-k 64 --jinja --host 0.0.0.0 --port 8080"

if [ "$VISION" != "0" ] && [ -f "$MMPROJ" ]; then
    ARGS="$ARGS --mmproj $MMPROJ"
fi
if [ "$SPEC" = "dflash2" ] && [ -f "$DRAFT" ]; then
    ARGS="$ARGS --spec-type draft-dflash2 -md $DRAFT --spec-draft-n-max $DRAFT_NMAX"
elif [ "$SPEC" != "none" ] && [ "$SPEC" != "dflash2" ]; then
    echo "SPEC must be dflash2 or none" >&2
    exit 2
fi

# whatever serves :8080 now; Mistral 5's 45 GiB of pinned RAM takes some seconds after the kill to come back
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

for _ in $(seq 1 120); do
    if ! tmux has-session -t =llm 2>/dev/null; then
        echo "llama-server exited early; last log lines:"
        tail -25 "$LOG"
        exit 1
    fi
    if curl -sf -m 2 http://127.0.0.1:8080/health | grep -q ok; then
        echo "llama-server up: $MODEL (alias=$ALIAS, ctx=$CTX, kv=$KV, spec=$SPEC/$DRAFT_NMAX, vision=$VISION, fp32_fa=$FP32_FA)"
        exit 0
    fi
    sleep 2
done
echo "llama-server did not come up in time; last log lines:"
tail -25 "$LOG"
exit 1
