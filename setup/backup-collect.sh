#!/bin/bash
# Server side of setup/backup-server.ps1: pack the small things that exist only on this box into
# /tmp/v100-backup.tgz. No models (re-downloadable, 200 GB), no venvs, no outputs, and not the Discord token
# (make a new one in the Discord developer portal if the disk dies).
set -e
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cd ~

# versions of everything that was hard to get working
mkdir -p "$T/versions" "$T/system"
{
    echo "backup taken: $(date -u '+%F %T') UTC"
    echo "kernel: $(uname -r)"
    echo "os: $(. /etc/os-release && echo "$PRETTY_NAME")"
    echo "nvidia driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
    echo "gpus: $(nvidia-smi --query-gpu=index,name,memory.total,uuid --format=csv,noheader 2>/dev/null | paste -sd'; ')"
    echo "cuda toolkit: $(/usr/local/cuda/bin/nvcc --version 2>/dev/null | tail -1)"
    echo "python: $(python3 -V 2>&1)"
    echo "comfyui: $(git -C ~/ComfyUI log -1 --format='%h %cd %s' --date=short)"
    echo "comfyui local edits: $(git -C ~/ComfyUI status --short --untracked-files=no | wc -l)"
    echo "llama.cpp fork: $(git -C ~/llm/llama-volta log -1 --format='%h %cd' --date=short 2>/dev/null) ($(git -C ~/llm/llama-volta remote get-url origin 2>/dev/null))"
    echo "custom nodes: $(ls ~/ComfyUI/custom_nodes | grep -vE '__pycache__|example' | paste -sd' ')"
    echo "h3attn build: $(ls ~/h3attn/build/*.so 2>/dev/null | xargs -n1 basename | paste -sd' ')"
} > "$T/versions/versions.txt"
~/ComfyUI/venv/bin/pip freeze 2>/dev/null > "$T/versions/comfyui-venv-freeze.txt"
~/discord-bot/venv/bin/pip freeze 2>/dev/null > "$T/versions/bot-venv-freeze.txt"
# which model files are installed (name, bytes, date): the shopping list for a rebuild
(cd ~/ComfyUI/models && find . -type f -size +1M -printf '%P\t%s\t%TY-%Tm-%Td\n' | sort) > "$T/versions/model-files.tsv"
find ~/models -type f -size +1M -printf '%P\t%s\t%TY-%Tm-%Td\n' 2>/dev/null | sort > "$T/versions/llm-files.tsv"
crontab -l > "$T/system/crontab.txt" 2>/dev/null || true
cp /etc/systemd/system/{v100-bot,wifi-watchdog,wifi-powersave-off,nvidia-power-limit,fancurve}.service "$T/system/" 2>/dev/null || true
cp /etc/udev/rules.d/70-arctic-fan.rules "$T/system/" 2>/dev/null || true
cp /etc/systemd/resolved.conf.d/99-v100-dns.conf "$T/system/" 2>/dev/null || true
cp /usr/local/sbin/wifi-watchdog.sh "$T/system/" 2>/dev/null || true
cp ~/ComfyUI/venv/pip.conf ~/ComfyUI/venv/v100-constraints.txt "$T/system/" 2>/dev/null || true

tar czf /tmp/v100-backup.tgz --ignore-failed-read \
    --exclude='__pycache__' --exclude='.git' --exclude='token.txt' --exclude='venv' --exclude='pending' \
    --exclude='test-out' --exclude='*.png' --exclude='*.mp4' --exclude='*.safetensors' \
    -C "$T" versions system \
    -C ~ discord-bot $(ls -d discord-bot.bak-* fancurve comfy16/user 2>/dev/null) templog \
    ComfyUI/user ComfyUI/custom_nodes \
    h3attn/build h3attn/build.py h3attn/bench.py \
    h3image-civit pika-templates plbench \
    $(ls *.sh *.py 2>/dev/null)
ls -l /tmp/v100-backup.tgz | awk '{printf "packed %.1f MB\n", $5 / 1048576}'
