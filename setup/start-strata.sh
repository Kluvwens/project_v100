#!/usr/bin/env bash
# Start RustingStrata v1.7.0 in tmux session "llm" on :8080, LAN-visible.
# Defaults to Qwen4-35B-A3B-Unbound (Q4_K_M + Q8_0 engram + mmproj-Q8_0) on the 32 GB V100,
# 131k ctx, q8 KV, and MTP-2 (~103-127 t/s decode, ~1,989 t/s 22k prefill, 25.3 GiB VRAM).
# The launcher checks both queues before taking the 32 GB GPU.
# Supports `--auto-unload` (set AUTO_UNLOAD=600) and `POST http://v100.local:8080/api/unload`.
#
# Usage:
#   bash start-strata.sh [model.gguf]
#   PLE=~/models/llm/qwen4-unbound/Qwen4-35B-A3B-Unbound-engram-Q8_0.gguf bash start-strata.sh
set -euo pipefail

RS=${RS:-$HOME/.local/bin/rustingstrata}
# The GGUFs live on the HDD since 2026-12-09 (~/models/llm/qwen4-unbound is a symlink to /mnt/hdd/llm/qwen4-unbound), so loads are slower; ninfer is the default engine.
DIR=${DIR:-$HOME/models/llm/qwen4-unbound}
MODEL=${1:-$DIR/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf}
PLE=${PLE:-$DIR/Qwen4-35B-A3B-Unbound-engram-Q8_0.gguf}
MMPROJ=${MMPROJ:-$DIR/mmproj-Q8_0.gguf}
DEVICE=${DEVICE:-1}
CTX=${CTX:-131072}
KV=${KV:-q8}
MTP=${MTP:-2}
AUTO_UNLOAD=${AUTO_UNLOAD:-0}
ALLOWED_HOSTS=${ALLOWED_HOSTS:-v100.local}   # Host names besides localhost; add the IP (comma-separated) if v100.local does not resolve
EXTRA_ARGS=${EXTRA_ARGS:-}

ARGS="--gpu --backend cuda --device $DEVICE --model $MODEL --alias qwen --ctx $CTX --kv $KV --mtp $MTP --addr 0.0.0.0:8080 --allowed-hosts $ALLOWED_HOSTS"
[ -n "$PLE" ] && [ -f "$PLE" ] && ARGS="$ARGS --ple $PLE"
[ -n "$MMPROJ" ] && [ -f "$MMPROJ" ] && ARGS="$ARGS --mmproj $MMPROJ"
[ "$AUTO_UNLOAD" -gt 0 ] 2>/dev/null && ARGS="$ARGS --auto-unload $AUTO_UNLOAD"

source "$HOME/gpu-handoff.sh" || exit 1
[[ -s $MODEL ]] || { echo "Missing model: $MODEL" >&2; exit 1; }
[[ -x "$RS" ]] || { echo "Missing executable: $RS" >&2; exit 1; }
gpu_take_for_llm || exit 1
# wait until whatever served :8080 (ninfer, RustingStrata or llama-server) has let go of the port
for _ in $(seq 1 40); do
    ss -Htln 'sport = :8080' | grep -q . || break
    sleep 0.5
done
listeners=$(ss -Htln 'sport = :8080')
[[ -z $listeners ]] || { echo "port 8080 is still busy" >&2; exit 1; }
rm -f "$HOME/llm/strata-server.log"
tmux new -d -s llm 9>&- "CUDA_DEVICE_ORDER=PCI_BUS_ID $RS serve $ARGS $EXTRA_ARGS 2>&1 | tee $HOME/llm/strata-server.log"

for _ in $(seq 1 90); do
    if ! tmux has-session -t =llm 2>/dev/null; then
        echo "RustingStrata exited early; last log lines:"
        tail -25 "$HOME/llm/strata-server.log"
        exit 1
    fi
    grep -q "loaded qwen" "$HOME/llm/strata-server.log" 2>/dev/null && { echo "RustingStrata up: $MODEL"; exit 0; }
    sleep 2
done
echo "RustingStrata did not finish loading in time; last log lines:"
tail -25 "$HOME/llm/strata-server.log"
exit 1
