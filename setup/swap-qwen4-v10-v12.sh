#!/usr/bin/env bash
# Legacy entry point. Select the tested artifact without moving either build or its volume.
set -euo pipefail
model=/mnt/hdd/llm/qwen4-unbound-v1.2/qwen4-35b-a3b-unbound-q4km-vision.ninfer
exec python3 "$HOME/select-ninfer.py" "$model" v1.2
