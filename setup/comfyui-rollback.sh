#!/bin/bash
# Roll ComfyUI back to the last known-good version before an update, then restart it.
#   ~/comfyui-rollback.sh            -> commit 87c0efc2 (2026-10-27, before the 2026-10-30 update for the Sol-H3-VAE)
#   ~/comfyui-rollback.sh <commit> <frontend-version> <templates-version>
# Only ComfyUI's own git checkout and its two pinned UI packages change. Custom nodes (v100_fp16, h3attn build),
# models, workflows and the bot live outside the checkout and are left alone. Check the bot queue is empty first.
# 87c0efc2 can't load the SOL VAE: afterwards set make-workflows.py h3() back to minimax_h3_video_vae_fp16.safetensors,
# re-run make-workflows.py and restart the bot (see COMMANDS.md).
# That old VAE was deleted 2026-10-31 to save space, so re-download it first (4.9 GB):
#   wget -c -O ~/ComfyUI/models/vae/minimax_h3_video_vae_fp16.safetensors https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors
set -e
COMMIT=${1:-87c0efc2}
FRONTEND=${2:-1.57.4}
TEMPLATES=${3:-0.11.98}
cd ~/ComfyUI
git status --short --untracked-files=no | grep -q . && { echo "ComfyUI has local edits to tracked files; not touching it"; exit 1; }
git checkout -q "$COMMIT"
venv/bin/pip install -q "comfyui-frontend-package==$FRONTEND" "comfyui-workflow-templates==$TEMPLATES"
git log -1 --format="ComfyUI now at %h (%cd)" --date=short
bash ~/start-comfy.sh
