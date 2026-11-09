#!/usr/bin/env bash
# Download MOSS-Image SFT + Kromoss (bf16 DiTs) and their shared Qwen3.5-9B text encoder and FLUX.2 small VAE
# into ComfyUI, verifying SHA-256. int8/w4a8 variants are skipped: torch._int_mm doesn't run on sm_70.
set -u
M=$HOME/ComfyUI/models
get() {  # url dest sha256
    curl -L -C - --retry 5 -s -o "$2" "$1" && echo "$3  $2" | sha256sum -c - || echo "FAILED: $2"
}
H=https://huggingface.co
get $H/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_sft_bf16.safetensors \
    $M/diffusion_models/moss_image_sft_bf16.safetensors f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f
get $H/lodestones/Kromoss/resolve/main/diffusion_models/kromoss_bf16.safetensors \
    $M/diffusion_models/kromoss_bf16.safetensors 54c863b9392f7b6a02f557d32a416b22765b4ffbee322ade9945e379f09adaba
get $H/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors \
    $M/vae/flux2-vae_small.safetensors d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b
get $H/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_bf16.safetensors \
    $M/text_encoders/qwen3.5_9b_bf16.safetensors 7e6e9f08d598f829cb940e60ac0c698e1f1c27a47daffd7e598cd78c78b4cc53

# Smaller encoder: GPTQ-calibrated fp8 Qwen3.5-9B in ComfyUI's scaled-fp8 format (sorryhyun), 9.9 GB vs 18.4 GB fp16.
get $H/sorryhyun/MOSS-Image-Qwen3.5-9B-fp8/resolve/main/qwen35_9b_fp8_e4m3fn.safetensors \
    $M/text_encoders/qwen35_9b_fp8_e4m3fn.safetensors cdce8f32c0b7addd114a3abeb6804f314e7b5a4b3a7304c5159683d5e9208b7a
echo ALL DONE
