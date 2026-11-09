#!/usr/bin/env bash
# Download Krea 2 Wulver v0.5 turbo (fp8) + Krea 2 text encoder and VAE into ComfyUI, verify SHA-256.
set -u
M=$HOME/ComfyUI/models
get() {  # url dest sha256
    curl -L -C - --retry 5 -s -o "$2" "$1" && echo "$3  $2" | sha256sum -c - || echo "FAILED: $2"
}
get https://huggingface.co/Vaelico/Wulver/resolve/main/Wulver_v0.5_fp8_e4m3fn.safetensors \
    $M/diffusion_models/Wulver_v0.5_fp8_e4m3fn.safetensors ef8b8e1cf596e9564df79d9688af3c6faf85772b3226f1ba880db9970271619e
get https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_bf16.safetensors \
    $M/text_encoders/qwen3vl_4b_bf16.safetensors 36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34
get https://huggingface.co/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors \
    $M/vae/qwen_image_vae.safetensors a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f
mkdir -p $HOME/ComfyUI/user/default/workflows
get https://huggingface.co/Vaelico/Wulver/resolve/main/Wulver_workflow.json \
    $HOME/ComfyUI/user/default/workflows/Wulver_workflow.json 3040420f4aa830a2611fb5d202ae9b227f6e87ed4ca3c6657fd00312b26ebd07


# Kroma v0.3.1 turbo OPD (Krea 2 finetune, bf16): the int8 W8A8 copy can't run on sm_70 (torch._int_mm).
# Uses the same Krea 2 text encoder and VAE as above. Run with: bash get-krea2.sh kroma
if [[ "${1:-}" == "kroma" ]]; then
    get https://huggingface.co/lodestones/Kroma/resolve/main/kroma-v0.3.1-turbo-opd.safetensors \
        $M/diffusion_models/kroma-v0.3.1-turbo-opd.safetensors 3cfb5bc847c804ea8e8f894677f7e16ebe4c9ff0f978896cc5e7eb1e64fc7d82
fi

# Smaller encoder: official Comfy-Org scaled-fp8 Qwen3-VL-4B, 5.2 GB vs 8.5 GB fp16. Run with: bash get-krea2.sh fp8te
if [[ "${1:-}" == "fp8te" ]]; then
    get https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors \
        $M/text_encoders/qwen3vl_4b_fp8_scaled.safetensors 54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094
fi
echo ALL DONE
