#!/usr/bin/env bash
# Move Muse-Glimmer-1.5 (23 GB) from the NVMe to the boot SSD (Samsung 840), 2026-12-22, user's call.
#   ssh -t alara@v100.local "bash ~/glimmer-to-ssd.sh"     (asks for sudo once, to create /srv/llm)
# Copies, compares every file, then puts a link at the old path, so start-glimmer.sh works unchanged.
set -euo pipefail
SRC=$HOME/models/llm/muse-glimmer-1.5-unbound
DST=/srv/llm/muse-glimmer-1.5-unbound

[[ -L $SRC ]] && { echo "already moved: $SRC -> $(readlink "$SRC")"; exit 0; }
[[ $(df --output=source /srv | tail -1) == $(df --output=source / | tail -1) ]] || { echo "/srv isn't on the boot SSD"; exit 1; }
if pgrep -f "llama-server.*muse-glimmer" >/dev/null; then echo "Glimmer is running; stop it first"; exit 1; fi

[[ -d /srv/llm && -w /srv/llm ]] || sudo install -d -o "$USER" -g "$USER" -m 755 /srv/llm
mkdir -p "$DST"
echo "copying..."
cp -a "$SRC/." "$DST/"
sync -f "$DST"
echo "comparing..."
( cd "$SRC"; find . -type f -print0 ) | while IFS= read -r -d '' f; do
    dd if="$DST/$f" iflag=direct bs=16M status=none | cmp - "$SRC/$f" || { echo "$f differs; nothing removed"; exit 1; }
done
mv "$SRC" "$SRC.moved"
ln -s "$DST" "$SRC"
rm -r "$SRC.moved"
echo "done: $SRC -> $DST"
df -h / /mnt/nvme
