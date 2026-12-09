#!/usr/bin/env bash
# Ideogram 4.6 for the 32 GB V100 (ComfyUI >= 56af7a596, 2026-12-09):
#   - official bf16 DiT + Magic Prompt LoRA from the gated ideogram-ai/Ideogram-4.6-dev-Comfy (accept the
#     non-commercial license on Hugging Face, then `~/ComfyUI/venv/bin/hf auth login` with a read token)
#   - official Flux.2 VAE from the ungated Comfy-Org/Ideogram-4 (the installed flux2-vae_small is a reduced decoder)
#   - DiT converted locally to per-tensor scaled fp8 with the layer list of Comfy-Org's ideogram4_fp8_scaled
#     (211 fp8 layers; the official int8_convrot file needs torch._int_mm, which sm_70 lacks)
# Text encoder: the installed qwen3vl_8b_nvfp4 (has lm_head + vision tower, so Magic Prompt works).
# The bf16 file stays in ~/ideogram46/ for the fp8-vs-bf16 A/B; delete it afterwards.
#   bash get-ideogram46.sh
set -euo pipefail
M=$HOME/ComfyUI/models
W=$HOME/ideogram46
mkdir -p "$W"
cd "$W"

if [[ ! -s $M/vae/flux2-vae.safetensors ]]; then
    curl -L -C - --retry 5 -s -o $M/vae/flux2-vae.safetensors \
        https://huggingface.co/Comfy-Org/Ideogram-4/resolve/main/vae/flux2-vae.safetensors
fi
echo "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3  $M/vae/flux2-vae.safetensors" | sha256sum -c -

~/ComfyUI/venv/bin/hf download ideogram-ai/Ideogram-4.6-dev-Comfy \
    diffusion_models/ideogram_4.6_bf16.safetensors \
    loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors \
    model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL \
    --local-dir "$W/dl"
cp --update=none "$W/dl/loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors" $M/loras/
ln -sfn "$W/dl/diffusion_models/ideogram_4.6_bf16.safetensors" $M/diffusion_models/ideogram_4.6_bf16.safetensors

# fp8 template (header only, from Comfy-Org's Ideogram 4 fp8_scaled) is made by remote-header.py
[[ -s $W/ideogram4_fp8_template.json ]] || python3 -I ~/remote-header.py \
    https://huggingface.co/Comfy-Org/Ideogram-4/resolve/main/diffusion_models/ideogram4_fp8_scaled.safetensors \
    "$W/ideogram4_fp8_template.json"
~/ComfyUI/venv/bin/python -I ~/to_fp8_scaled.py "$W/dl/diffusion_models/ideogram_4.6_bf16.safetensors" \
    $M/diffusion_models/ideogram_4.6_fp8_scaled.safetensors "$W/ideogram4_fp8_template.json"
ls -la $M/diffusion_models/ideogram_4.6_* $M/loras/qwen3vl_8b_ideogram_4.6_* $M/vae/flux2-vae.safetensors
echo ALL DONE
