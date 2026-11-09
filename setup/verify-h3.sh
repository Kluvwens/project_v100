#!/usr/bin/env bash
# Compare local H3 files against Hugging Face's LFS sha256 (x-linked-etag).
set -uo pipefail
COMFY=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main
PIKA=https://huggingface.co/Pika-Labs/Pika-H3-Flex/resolve/main/comfy
MODELS=~/ComfyUI/models
for entry in "$COMFY diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors" \
             "$COMFY diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors" \
             "$COMFY text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
             "$COMFY vae/minimax_h3_sol_vae_fp16.safetensors" \
             "$COMFY vae/minimax_h3_audio_vae_fp32.safetensors" \
             "$PIKA loras/pika_h3_flex_fl2va_comfy_bf16.safetensors" \
             "$PIKA loras/pika_h3_flex_ref2va_comfy_bf16.safetensors"; do
    read -r base f <<< "$entry"
    want=$(curl -sIL "$base/$f" | grep -i '^x-linked-etag' | tail -1 | tr -d '"\r' | awk '{print $2}')
    got=$(sha256sum "$MODELS/$f" | awk '{print $1}')
    [[ $want == "$got" ]] && echo "OK       $f" || echo "MISMATCH $f (want $want got $got)"
done
