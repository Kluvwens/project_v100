#!/usr/bin/env bash
# Legacy entry point. Select the tested artifact without moving either build or its volume.
set -euo pipefail
model=$HOME/models/llm/qwen4-unbound-v1.3-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer
if [[ ! -f $model ]]; then
    model=$HOME/models/llm/qwen4-unbound-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer
fi
exec python3 "$HOME/select-ninfer.py" "$model" v1.3
