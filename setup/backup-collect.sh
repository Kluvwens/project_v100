#!/bin/bash
# Invoked by backup-server.ps1 inside a fresh private directory.
set -euo pipefail
umask 077
shopt -s nullglob
dest=$1
[[ $dest =~ ^/tmp/v100-backup\.[A-Za-z0-9]{8}$ && -O $dest && ! -L $dest ]]
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cd "$HOME"
# The bot may keep working: its changing files are copied first and packed from that copy. Uploads (pending/) are left
# out, so a job that was queued with a picture can't be restored from this backup, only looked up.
mkdir -p "$T/live/discord-bot"
cp -p discord-bot/{state.json,jobs.jsonl,config.toml} "$T/live/discord-bot/"
python3 - "$T/live/discord-bot" <<'PY'
import json, pathlib, sys
live = pathlib.Path(sys.argv[1])
jobs = json.loads((live / "state.json").read_bytes())["jobs"]
log = live / "jobs.jsonl"
data = log.read_bytes()
log.write_bytes(data[:data.rfind(b"\n") + 1])  # drop a record the bot was still writing
for line in log.read_bytes().splitlines():
    json.loads(line)
if jobs:
    print("note: %d job(s) were queued or running, their uploads are not in the backup" % len(jobs))
PY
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
    echo "llama.cpp fork: $(git -C ~/llm/llama-volta log -1 --format='%h %cd' --date=short)"
    echo "custom nodes: $(ls ~/ComfyUI/custom_nodes | grep -vE '__pycache__|example' | paste -sd' ')"
    echo "h3attn build: $(ls ~/h3attn/build/*.so 2>/dev/null | xargs -n1 basename | paste -sd' ')"
} > "$T/versions/versions.txt"
git -C ComfyUI rev-parse HEAD > "$T/versions/comfyui-commit.txt"
git -C ComfyUI diff --binary HEAD -- . ':(exclude)input' ':(exclude)output' > "$T/versions/comfyui.patch"
for app in ComfyUI discord-bot; do
    "$app/venv/bin/pip" freeze | sed -E 's#(https?://)[^/[:space:]]+@#\1#g' > "$T/versions/$app-freeze.txt"
    test -s "$T/versions/$app-freeze.txt"
done
mv "$T/versions/ComfyUI-freeze.txt" "$T/versions/comfyui-venv-freeze.txt"
mv "$T/versions/discord-bot-freeze.txt" "$T/versions/bot-venv-freeze.txt"
(cd ComfyUI/models && find -L . -type f -size +1M -printf '%P\t%s\t%TY-%Tm-%Td\n' | sort) > "$T/versions/model-files.tsv"
find -L models /mnt/hdd/llm -type d \( -name .venv -o -name venv -o -name vllm-cache -o -name .git \) -prune -o \
    -type f -size +1M -printf '%p\t%s\t%TY-%Tm-%Td\n' | sort > "$T/versions/llm-files.tsv"
crontab -l > "$T/system/crontab.txt"
findmnt --fstab --list --output SOURCE,TARGET,FSTYPE > "$T/system/mounts.txt"
cp /etc/systemd/system/{v100-bot,fancurve}.service /etc/udev/rules.d/70-arctic-fan.rules \
   /etc/modprobe.d/rtw88.conf "$T/system/"
for file in /etc/systemd/system/{wifi-watchdog,wifi-powersave-off,nvidia-power-limit}.service \
        /etc/systemd/resolved.conf.d/99-v100-dns.conf /usr/local/sbin/wifi-watchdog.sh \
        ComfyUI/venv/{pip.conf,v100-constraints.txt}; do
    if [[ -f $file ]]; then cp "$file" "$T/system/"; else echo "Absent: $file" >> "$T/system/optional.txt"; fi
done
# Copy SQLite databases through the backup API so open WAL transactions cannot tear the snapshot.
python3 - "$T" <<'PY'
import pathlib, sqlite3, sys
for root in ["ComfyUI/user", "comfy16/user"]:
    for p in pathlib.Path(root).rglob("*.db"):
        target = pathlib.Path(sys.argv[1]) / "databases" / p
        target.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True) as src, sqlite3.connect(target) as dst:
            src.backup(dst)
            if dst.execute("pragma quick_check").fetchone() != ("ok",):
                raise ValueError("invalid database")
PY
items=(discord-bot fancurve ComfyUI/user comfy16/user ComfyUI/custom_nodes h3attn/{build,build-d256,src,src-d256,build.py,bench.py}
       llm/convert_qwen4_unbound.py llm/bench/*.py llm/bench/*.sh llm/*.sh *.sh *.py)
items+=(gemma-ab/*.sh gemma-ab/*.py h3attn/tune/*.py)
for file in discord-bot.bak-* templog h3image-civit pika-templates plbench; do
    if [[ -e $file ]]; then items+=("$file"); fi
done
for dir in h3attn/{build,build-d256}; do
    modules=("$dir"/*.so)
    [[ -s ${modules[0]} ]]
done
test -s llm/bench/qwen4_bench.py
test -s "$T/versions/model-files.tsv"
test -s "$T/versions/llm-files.tsv"
archive=$dest/backup.tgz
rc=0  # tar exits 1 when a file (the temperature log) grew while it was read: fine
tar cf "$T/backup.tar" --hard-dereference --exclude='discord-bot/state.json' --exclude='discord-bot/jobs.jsonl' \
    --exclude='discord-bot/config.toml' --exclude='__pycache__' --exclude='.git' --exclude='token.txt*' --exclude='venv' \
    --exclude='pending' --exclude='test-out' --exclude='*.db' --exclude='*.db-*' --exclude='*.log' \
    --exclude='*.png' --exclude='*.mp4' --exclude='*.jpg' --exclude='*.wav' --exclude='*.safetensors' \
    --exclude='*.gguf' --exclude='*.ninfer*' --exclude='magic-captions.jsonl*' --exclude='state.json.*' \
    --exclude='.controller.lock' --exclude='override.json' --exclude='status.json' --exclude='.env*' \
    "${items[@]}" -C "$T" versions system || rc=$?
[[ $rc -le 1 ]] || exit "$rc"
tar rf "$T/backup.tar" -C "$T/live" discord-bot
if [[ -d $T/databases ]]; then
    # Add database copies at their normal restore paths in a separate pass before compression.
    (cd "$T/databases" && tar rf "$T/backup.tar" *)
fi
python3 - "$T/backup.tar" <<'PY'
import pathlib, sys, tarfile
with tarfile.open(sys.argv[1]) as tar:
    for entry in tar:
        path = pathlib.PurePosixPath(entry.name)
        if (not (entry.isdir() or entry.isfile()) or path.is_absolute() or ".." in path.parts
                or ":" in entry.name or chr(92) in entry.name or path.name.lower().startswith("token.txt")):
            sys.exit("Unexpected archive member: " + entry.name)
PY
gzip -c "$T/backup.tar" > "$archive"
sha256sum "$archive" > "$dest/sha256"
