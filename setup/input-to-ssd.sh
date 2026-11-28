#!/bin/bash
# Move ComfyUI's input folder (bot uploads for /edit, /video, /imagine character, plus the test pictures) from the
# WD HDD to the boot SSD (Samsung 840, root filesystem), 2026-11-25, user's call. The HDD spins down when idle, so
# the first upload or input/ listing after a quiet spell waited 3-8 s for it to spin up; outputs stay on the HDD.
# Both ComfyUIs (:8188 and :8189) share this folder through the ~/ComfyUI/input link.
#   ssh -t alara@v100.local "bash ~/input-to-ssd.sh"     (asks for sudo once, to create /srv/comfyui-input)
# Safe while ComfyUI and the bot run: copy, swap the link in one step, then copy whatever landed on the HDD meanwhile.
# The HDD copy is kept as /mnt/hdd/comfyui-input.old; delete it once everything works.
set -e
SRC=/mnt/hdd/comfyui-input
DST=/srv/comfyui-input
LINK=~/ComfyUI/input

if [[ $(readlink "$LINK") == "$DST" ]]; then echo "already on the SSD: $LINK -> $DST"; exit 0; fi
[[ $(readlink "$LINK") == "$SRC" ]] || { echo "$LINK doesn't point to $SRC; not touching it"; exit 1; }
mountpoint -q /mnt/hdd || { echo "/mnt/hdd isn't mounted"; exit 1; }
[[ $(df --output=source "$(dirname "$DST")" | tail -1) == $(df --output=source / | tail -1) ]] \
    || { echo "$(dirname "$DST") isn't on the root (SSD) filesystem"; exit 1; }

[[ -d $DST && -w $DST ]] || sudo install -d -o "$USER" -g "$USER" -m 755 "$DST"

rsync -a "$SRC/" "$DST/"
ln -s "$DST" "$LINK.new" && mv -T "$LINK.new" "$LINK"   # atomic swap of the symlink
sleep 2                                                 # let any write that started on the old path finish
rsync -a "$SRC/" "$DST/"
mv "$SRC" "$SRC.old"
echo "moved $LINK -> $DST ($(du -sh "$DST" | cut -f1), $(find "$DST" -type f | wc -l) files)"
df -h / /mnt/hdd | tail -2
