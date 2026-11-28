#!/bin/bash
# Move outputs and test pictures from the NVMe (/home) to the WD 1 TB HDD (/mnt/hdd), leaving a symlink at each old
# path so ComfyUI, the bot and the test scripts keep working unchanged (2026-11-11, user's call). Models, tools, the
# bot code and backups stay on the NVMe. Safe while ComfyUI runs: each folder is copied first, then swapped for the
# link in one step, then whatever landed in the old folder meanwhile is copied over before it's removed.
#   bash ~/move-to-hdd.sh            (again later: already-moved folders are skipped)
set -e
HDD=/mnt/hdd
mountpoint -q $HDD || { echo "$HDD isn't mounted"; exit 1; }
mkdir -p $HDD/tests

move() {  # move <path> <target on the HDD>
    local src=$1 dst=$2
    [ -L "$src" ] && { echo "skip $src (already a link)"; return; }
    [ -e "$src" ] || { echo "skip $src (not there)"; return; }
    rsync -a "$src" "$(dirname "$dst")/.staging-$(basename "$dst")/"
    mv "$(dirname "$dst")/.staging-$(basename "$dst")/$(basename "$src")" "$dst"
    rmdir "$(dirname "$dst")/.staging-$(basename "$dst")"
    mv "$src" "$src.moving" && ln -s "$dst" "$src"
    [ -d "$src.moving" ] && rsync -a "$src.moving/" "$dst/"
    rm -rf "$src.moving"
    echo "moved $src -> $dst ($(du -sh "$dst" | cut -f1))"
}

move ~/ComfyUI/output $HDD/comfyui-output
# ~/ComfyUI/input was moved here too on 2026-11-11, then to the boot SSD on 2026-11-25 (input-to-ssd.sh: the HDD's
# spin-up delayed the first upload after idle). Don't move it back.
move ~/discord-bot/test-out $HDD/tests/bot-test-out
for d in baseline-post045 baseline-pre045 baseline-pre045b fizgig-look fizgig-page h3image-page h3img h3img-pad \
         h3-labeled h3sheets h3sheets2 h3sheets3 h3sheets4 h3sheets5 h3sheets6 krea-hr-kroma krea-hr-wulver kroma-hr \
         letcmp matrix-out qi21-drift qi21-edits qi21-matrix review speed10-labeled upd-cmp \
         anima-rating.png anima-rating2.png; do
    move ~/$d $HDD/tests/$d
done
df -h /home $HDD | tail -2
