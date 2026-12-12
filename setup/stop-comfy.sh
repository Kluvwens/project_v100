#!/usr/bin/env bash
# Stop a managed lane only after checking both the bot and the web queue.
set -eu
source "$HOME/gpu-handoff.sh"
case ${CARD:-32} in
    16) gpu_lock small; gpu_stop_idle small 8189 comfy16 ;;
    32) gpu_lock big; gpu_stop_idle big 8188 comfy ;;
    *) echo "Expected CARD=16 or CARD=32" >&2; exit 1 ;;
esac
