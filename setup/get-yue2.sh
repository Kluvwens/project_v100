#!/usr/bin/env bash
# Download YuE2-3B (bf16 single checkpoint) and SheetSage2 (bf16 audio encoder for music covers) from Comfy-Org/YuE2,
# verify SHA-256, and convert to fp16 for the V100 (no native bf16; int8_convrot can't run on sm_70 torch._int_mm).
set -euo pipefail
M=$HOME/ComfyUI/models
PY=$HOME/ComfyUI/venv/bin/python

get() {  # url dest sha256
    echo "Downloading $(basename "$2")..."
    curl -L -C - --retry 5 -sS -o "$2" "$1"
    echo "$3  $2" | sha256sum -c -
}

mkdir -p "$M/checkpoints" "$M/audio_encoders"

get https://huggingface.co/Comfy-Org/YuE2/resolve/main/checkpoints/yue2_3b_bf16.safetensors \
    "$M/checkpoints/yue2_3b_bf16.safetensors" \
    33765adbf9813c9a50318218760b2fd819a319862460a04884607581961c6fee

get https://huggingface.co/Comfy-Org/YuE2/resolve/main/audio_encoders/sheetsage2_bf16.safetensors \
    "$M/audio_encoders/sheetsage2_bf16.safetensors" \
    5fd960ce3df281e3f3a889d174584d88f96247711480cf96377b12d7e8b6adc5

echo "Converting yue2_3b_bf16 -> yue2_3b_fp16..."
"$PY" "$HOME/to_fp16.py" \
    "$M/checkpoints/yue2_3b_bf16.safetensors" \
    "$M/checkpoints/yue2_3b_fp16.safetensors"

echo "Converting sheetsage2_bf16 -> sheetsage2_fp16..."
"$PY" "$HOME/to_fp16.py" \
    "$M/audio_encoders/sheetsage2_bf16.safetensors" \
    "$M/audio_encoders/sheetsage2_fp16.safetensors"

echo "ALL DONE"
