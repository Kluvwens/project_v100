#!/usr/bin/env bash
# Download the V100-friendly MiniMax H3 file set into ComfyUI's model folders, plus the Pika H3 Flex LoRAs.
#   bash get-h3.sh          # download (resumable; re-run to continue)
#   bash get-h3.sh --check  # only check URLs and sizes
set -euo pipefail

COMFY=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main
PIKA=https://huggingface.co/Pika-Labs/Pika-H3-Flex/resolve/main/comfy
MODELS=~/ComfyUI/models
# "<repo base> <path>": the path is the same under the repo and under ~/ComfyUI/models
FILES=(
    "$COMFY diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
    "$COMFY diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
    "$COMFY text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    "$COMFY vae/minimax_h3_sol_vae_fp16.safetensors"
    # vae/minimax_h3_video_vae_fp16.safetensors (old VAE, deleted 2026-10-31; only needed after comfyui-rollback.sh)
    "$COMFY vae/minimax_h3_audio_vae_fp32.safetensors"
    "$PIKA loras/pika_h3_flex_fl2va_comfy_bf16.safetensors"
    "$PIKA loras/pika_h3_flex_ref2va_comfy_bf16.safetensors"
)

for entry in "${FILES[@]}"; do
    read -r base f <<< "$entry"
    size=$(curl -sIL "$base/$f" | grep -i '^content-length' | tail -1 | tr -dc '0-9')
    status=$(curl -sIL -o /dev/null -w '%{http_code}' "$base/$f")
    printf '%-70s HTTP %s  %6.2f GB\n' "$f" "$status" "$(echo "${size:-0}/1000000000" | bc -l)"
    [[ $status == 200 ]] || { echo "Not downloadable: $f"; exit 1; }
done
[[ ${1:-} == --check ]] && exit 0

for entry in "${FILES[@]}"; do
    read -r base f <<< "$entry"
    mkdir -p "$MODELS/$(dirname "$f")"
    echo "==> $f"
    wget -c -q --show-progress --progress=dot:giga -O "$MODELS/$f" "$base/$f"
done
echo "ALL DONE"
for entry in "${FILES[@]}"; do echo "$MODELS/${entry#* }"; done | xargs du -ch | tail -1
