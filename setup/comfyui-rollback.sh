#!/bin/bash
# Roll ComfyUI back to the last known-good version before an update, then restart it.
#   ~/comfyui-rollback.sh            -> commit b5a43215 (the version from 2026-10-30 until the 2026-11-10 update to
#                                       v0.45 for MiniMax-H3-Image)
#   ~/comfyui-rollback.sh <commit> <frontend> <templates> <embedded-docs> <comfy-kitchen>
# Only ComfyUI's own git checkout and its pinned pip packages change. Custom nodes (v100_fp16, h3attn build),
# models, workflows and the bot live outside the checkout and are left alone. Check the bot queue is empty first.
# b5a43215 can't load MiniMax-H3-Image (minimax_h3_image_*): take it out of the bot/workflows before rolling back.
#
# Older point: 87c0efc2 1.57.4 0.11.98 0.5.15 0.2.40 (before the 2026-10-30 update for the Sol-H3-VAE). It can't
# load the SOL VAE: set make-workflows.py h3() back to minimax_h3_video_vae_fp16.safetensors, re-run
# make-workflows.py and restart the bot (see COMMANDS.md). That VAE was deleted 2026-10-31; re-download it (4.9 GB):
#   wget -c -O ~/ComfyUI/models/vae/minimax_h3_video_vae_fp16.safetensors https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors
set -e
COMMIT=${1:-b5a43215}
FRONTEND=${2:-1.57.6}
TEMPLATES=${3:-0.11.100}
DOCS=${4:-0.5.15}
KITCHEN=${5:-0.2.40}
cd ~/ComfyUI
# input/ and output/ are symlinks to /srv/comfyui-input and /mnt/hdd/comfyui-output (since 2026-11-11 / 11-26), so
# their tracked placeholders (input/example.png, output/_output_images_will_be_put_here) always show as deleted
git status --short --untracked-files=no -- . ':(exclude)input' ':(exclude)output' | grep -q . &&
    { echo "ComfyUI has local edits to tracked files; not touching it"; exit 1; }
git checkout -q "$COMMIT"
venv/bin/pip install -q "comfyui-frontend-package==$FRONTEND" "comfyui-workflow-templates==$TEMPLATES" \
    "comfyui-embedded-docs==$DOCS" "comfy-kitchen==$KITCHEN"
git log -1 --format="ComfyUI now at %h (%cd)" --date=short
bash ~/start-comfy.sh
