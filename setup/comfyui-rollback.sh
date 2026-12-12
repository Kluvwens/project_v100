#!/bin/bash
# Roll ComfyUI back to the last known-good version before an update, then restart it.
#   ~/comfyui-rollback.sh            -> master 56af7a596 (Ideogram 4.6, the version from 2026-12-09 until the same
#                                       day's update to the v0.48.0 tag 96489a738)
#   ~/comfyui-rollback.sh <commit> <frontend> <templates> <embedded-docs> <comfy-kitchen> <comfy-aimdo>
# Only ComfyUI's own git checkout and its pinned pip packages change. Custom nodes (v100_fp16, h3attn build),
# models, workflows and the bot live outside the checkout and are left alone. Check the bot queue is empty first
# Pause submissions and drain both lanes before running. Both instances share one environment.
# Older points:
#   43fe2cb06 1.61.13 0.11.127 0.5.18 0.2.42 0.6.2 (v0.47+, 2026-12-07 .. 12-09). Can't load Ideogram 4.6: take the
#     ideogram46 models out of the bot/workflows before rolling back that far.
#   989d93d0d 1.58.5 0.11.105 0.5.16 0.2.41 0.6.0 (v0.45.0, 2026-11-10 .. 12-07). Can't load Ideogram 4.6 either.
#   b5a43215 1.57.6 0.11.100 0.5.15 0.2.40 0.6.0 (2026-10-30 .. 11-10). Can't load MiniMax-H3-Image
#     (minimax_h3_image_*): take the h3image model out of the bot/workflows before rolling back that far.
#   87c0efc2 1.57.4 0.11.98 0.5.15 0.2.40 0.6.0 (before the 2026-10-30 update for the Sol-H3-VAE). It can't
#     load the SOL VAE: set make-workflows.py h3() back to minimax_h3_video_vae_fp16.safetensors, re-run
#     make-workflows.py and restart the bot (see COMMANDS.md). That VAE was deleted 2026-10-31; re-download it (4.9 GB):
#   wget -c -O ~/ComfyUI/models/vae/minimax_h3_video_vae_fp16.safetensors https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors
set -e
COMMIT=${1:-56af7a596}
FRONTEND=${2:-1.61.13}
TEMPLATES=${3:-0.11.128}
DOCS=${4:-0.5.19}
KITCHEN=${5:-0.2.43}
AIMDO=${6:-0.6.2}
cd ~/ComfyUI
# input/ and output/ are symlinks to /srv/comfyui-input and /mnt/hdd/comfyui-output (since 2026-11-11 / 11-26), so
# their tracked placeholders (input/example.png, output/_output_images_will_be_put_here) always show as deleted
git diff --quiet HEAD -- . ':(exclude)input' ':(exclude)output' ||
    { echo "Check tracked ComfyUI changes before rollback"; exit 1; }
target=$(git rev-parse --verify --end-of-options "$COMMIT^{commit}")
source "$HOME/gpu-handoff.sh"
gpu_lock big
exec 8>"$HOME/.v100-small.lock"
flock -n 8
for session in llm benchllm; do
    if tmux has-session -t "=$session" 2>/dev/null; then echo "Stop $session first"; exit 1; fi
done
for lane in big small; do
    port=8188; session=comfy
    if [[ $lane == small ]]; then port=8189; session=comfy16; fi
    mode=stopped
    if tmux has-session -t "=$session" 2>/dev/null; then mode=running; fi
    gpu_idle "$lane" "$port" "$mode"
done
gpu_stop_idle small 8189 comfy16
gpu_stop_idle big 8188 comfy
git checkout -q --detach "$target"
venv/bin/pip install -q "comfyui-frontend-package==$FRONTEND" "comfyui-workflow-templates==$TEMPLATES" \
    "comfyui-embedded-docs==$DOCS" "comfy-kitchen==$KITCHEN" "comfy-aimdo==$AIMDO"
git log -1 --format="ComfyUI now at %h (%cd)" --date=short
exec 8>&- 9>&-
env -u CARD V100_ENSURE=1 bash ~/start-comfy.sh
CARD=16 V100_ENSURE=1 bash ~/start-comfy.sh
