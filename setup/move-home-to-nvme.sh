#!/bin/bash
# Run once on the server (2026-11-09):   sudo bash ~/move-home-to-nvme.sh
#
# Moves /home (ComfyUI and its models, LLM, bot, test output: ~221 GB) and the 48 GB swap file from the
# Samsung 840 SATA SSD onto the 970 EVO Plus NVMe (/mnt/nvme, set up by format-nvme.sh). The OS stays on the 840.
#
# /home/alara keeps the same path: /mnt/nvme/home is bind-mounted on /home, so the bot service, cron, start-comfy.sh
# and every script work unchanged. The old copy is kept at /home.ssd-old until you delete it.
#
# It stops the bot, ComfyUI, the LLM and cron while it copies (~10 min), then starts them again.
# It won't start if a ComfyUI job is running or queued.
#
# Undo (before deleting /home.ssd-old):
#   sudo systemctl stop v100-bot; tmux kill-server; sudo umount /home; sudo rmdir /home; sudo mv /home.ssd-old /home
#   then remove the "/mnt/nvme/home /home" line from /etc/fstab
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run it with sudo: sudo bash $0"; exit 1; }

NV=/mnt/nvme
U=alara
mountpoint -q "$NV" || { echo "$NV isn't mounted - nothing done"; exit 1; }
findmnt -n /home >/dev/null && { echo "/home is already a separate mount ($(findmnt -n -o SOURCE /home)) - nothing done"; exit 1; }
[[ -e /home.ssd-old ]] && { echo "/home.ssd-old already exists - nothing done"; exit 1; }
[[ -e $NV/home ]] && { echo "$NV/home already exists - nothing done"; exit 1; }

need=$(( $(du -sxk /home | cut -f1) + 48*1024*1024 + 10*1024*1024 ))
free=$(df -k --output=avail "$NV" | tail -1)
(( free > need )) || { echo "not enough room on $NV - nothing done"; exit 1; }

# Don't cut off a render
q=$(curl -s -m 3 http://127.0.0.1:8188/queue || true)
if [[ -n $q ]] && ! python3 -c 'import json,sys; d=json.loads(sys.argv[1]); sys.exit(1 if d["queue_running"] or d["queue_pending"] else 0)' "$q"; then
    echo "ComfyUI has a job running or queued - run /pause in Discord, let it finish, then try again"; exit 1
fi

echo "== stopping the bot, ComfyUI, the LLM and cron"
systemctl stop v100-bot
sudo -u $U tmux kill-session -t comfy 2>/dev/null || true
sudo -u $U tmux kill-session -t llm 2>/dev/null || true
systemctl stop cron
sleep 3

echo "== copying /home to $NV/home ($(du -sxh /home | cut -f1))"
mkdir "$NV/home"
chmod 755 "$NV/home"
rsync -aHAX --numeric-ids --info=progress2 /home/ "$NV/home/"

echo "== checking the copy"
diffs=$(rsync -aHAXn --numeric-ids --delete --itemize-changes /home/ "$NV/home/" | grep -v '^\.d' || true)
if [[ -n $diffs ]]; then
    echo "the copy doesn't match /home - stopping here, /home untouched. Differences:"; echo "$diffs" | head -20
    systemctl start cron; systemctl start v100-bot
    exit 1
fi
echo "copy matches"

echo "== switching /home to the NVMe"
mv /home /home.ssd-old
mkdir /home
chmod 755 /home
sed -i '\#[[:space:]]/home[[:space:]]#d' /etc/fstab
echo "$NV/home /home none bind,nofail,x-systemd.requires-mounts-for=$NV 0 0" >> /etc/fstab
systemctl daemon-reload
mount /home
findmnt /home
[[ -f /home/$U/ComfyUI/main.py ]] || { echo "ComfyUI missing under the new /home - check before going on"; exit 1; }

echo "== moving swap to the NVMe"
fallocate -l 48G "$NV/swap.img"
chmod 600 "$NV/swap.img"
mkswap -q "$NV/swap.img"
swapon "$NV/swap.img"
swapoff /swap.img
sed -i '\#^/swap.img[[:space:]]#d' /etc/fstab
echo "$NV/swap.img none swap sw,nofail,x-systemd.requires-mounts-for=$NV 0 0" >> /etc/fstab
rm -f /swap.img
systemctl daemon-reload
swapon --show

echo "== starting cron, the bot and ComfyUI"
systemctl start cron
systemctl start v100-bot
sudo -u $U -H bash -c "cd /home/$U && bash /home/$U/start-comfy.sh"

echo
echo "== done"
df -h / "$NV"
echo
echo "The old home folder is still on the SSD at /home.ssd-old ($(du -sxh /home.ssd-old | cut -f1))."
echo "Log out and back in (your current shell is still sitting in the old folder)."
echo "Once everything works, free the space with:   sudo rm -rf /home.ssd-old"
