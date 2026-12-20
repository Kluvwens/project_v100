#!/bin/bash
# Roll ComfyUI back to the last known-good version before an update, then restart it.
#   ~/comfyui-rollback.sh            -> the v0.48.0 tag 96489a738 (2026-12-10 until the 2026-12-20 update to the
#                                       v0.49.0 tag 81ede5430)
#   ~/comfyui-rollback.sh <commit> <frontend> <templates> <embedded-docs> <comfy-kitchen> <comfy-aimdo>
# Only ComfyUI's own git checkout and its pinned pip packages change. Custom nodes (v100_fp16, h3attn build),
# models, workflows and the bot live outside the checkout and are left alone. Check the bot queue is empty first
# (both ComfyUIs: :8188 and :8189). Restarts the 32 GB card's ComfyUI; restart the 16 GB one with
# `bash ~/start-comfy16.sh` (kill tmux -t =comfy16 first) or let the bot start it.
#
# Older points:
#   56af7a596 1.61.13 0.11.128 0.5.19 0.2.43 0.6.2 (master with Ideogram 4.6, 2026-12-09 .. 12-10).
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
COMMIT=${1:-96489a738}
FRONTEND=${2:-1.61.13}
TEMPLATES=${3:-0.11.130}
DOCS=${4:-0.5.19}
KITCHEN=${5:-0.2.43}
AIMDO=${6:-0.6.2}
cd ~/ComfyUI
# input/ and output/ are symlinks to /srv/comfyui-input and /mnt/hdd/comfyui-output (since 2026-11-11 / 11-26), so
# their tracked placeholders (input/example.png, output/_output_images_will_be_put_here) always show as deleted
git status --short --untracked-files=no -- . ':(exclude)input' ':(exclude)output' | grep -q . &&
    { echo "ComfyUI has local edits to tracked files; not touching it"; exit 1; }
git checkout -q "$COMMIT"
venv/bin/pip install -q "comfyui-frontend-package==$FRONTEND" "comfyui-workflow-templates==$TEMPLATES" \
    "comfyui-embedded-docs==$DOCS" "comfy-kitchen==$KITCHEN" "comfy-aimdo==$AIMDO"
git log -1 --format="ComfyUI now at %h (%cd)" --date=short
bash ~/start-comfy.sh
