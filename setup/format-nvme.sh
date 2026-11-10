#!/bin/bash
# Run once on the server (2026-11-09):   sudo bash ~/format-nvme.sh
#
# Erases the two data drives and makes each one ext4 partition, owned by alara, mounted at every boot
# (nofail, so a dead drive never stops a boot):
#   Samsung 970 EVO Plus 1TB NVMe (serial S59ANM0NB07234T) -> /mnt/nvme  (label nvme)
#   WD Blue 1TB hard drive WD10EZEX (serial WD-WMC3F0F8A1HC) -> /mnt/hdd   (label hdd)
# Drives are picked by serial number, never by /dev/nvme0n1 or /dev/sdb, so the boot SSD (Samsung 840) can't be
# hit by mistake. For each drive it shows what's on it and waits for you to type ERASE; any other answer skips
# that drive.
set -e
[[ $EUID -eq 0 ]] || { echo "run it with sudo: sudo bash $0"; exit 1; }

OWNER=alara

format_drive() {   # by-id path, mount point, label
    local DISK=$1 MNT=$2 LABEL=$3
    echo
    echo "################ $LABEL -> $MNT"
    [[ -b $DISK ]] || { echo "$DISK isn't connected - skipped"; return; }
    local DEV; DEV=$(readlink -f "$DISK")
    lsblk -o NAME,SIZE,MODEL,SERIAL,FSTYPE,LABEL,MOUNTPOINTS "$DEV"

    # Refuse if any part of it is in use: mounted, LVM, or holding /
    if lsblk -nro MOUNTPOINTS "$DEV" | grep -q .; then echo "part of $DEV is mounted - skipped"; return; fi
    if pvs --noheadings -o pv_name 2>/dev/null | grep -q "$DEV"; then echo "$DEV is an LVM volume - skipped"; return; fi
    if [[ $(findmnt -n -o SOURCE /) == "$DEV"* ]]; then echo "$DEV holds / - skipped"; return; fi

    echo "-- what's on it now (read-only look)"
    local p
    for p in $(lsblk -nrpo NAME,FSTYPE "$DEV" | awk '$2=="ntfs"{print $1}'); do
        echo "   $p:"
        ntfsinfo -m "$p" 2>/dev/null | grep -iE 'volume name|volume size|free clusters' || true
        ntfsls -f "$p" 2>/dev/null | grep -vE '^\$|^System Volume Information$' | head -40 || echo "   (couldn't read it)"
    done

    local answer
    read -r -p "Type ERASE to wipe everything on $DEV ($LABEL) and format it as ext4: " answer
    [[ $answer == ERASE ]] || { echo "$LABEL not erased - skipped"; return; }

    echo "-- wiping and partitioning"
    local part
    for part in $(lsblk -nrpo NAME,TYPE "$DEV" | awk '$2=="part"{print $1}'); do wipefs -a "$part"; done
    wipefs -a "$DEV"
    printf 'label: gpt\n,,L\n' | sfdisk --quiet "$DEV"
    udevadm settle
    local PART; PART=$(lsblk -nrpo NAME,TYPE "$DEV" | awk '$2=="part"{print $1; exit}')
    [[ -b $PART ]] || { echo "new partition on $DEV didn't appear"; exit 1; }

    echo "-- formatting $PART as ext4 (label $LABEL, no reserved root blocks)"
    mkfs.ext4 -F -L "$LABEL" -m 0 "$PART"
    local UUID; UUID=$(blkid -s UUID -o value "$PART")

    echo "-- mounting at $MNT and adding it to fstab"
    mkdir -p "$MNT"
    sed -i "\#[[:space:]]$MNT[[:space:]]#d" /etc/fstab
    echo "UUID=$UUID $MNT ext4 defaults,noatime,nofail 0 2" >> /etc/fstab
    systemctl daemon-reload
    mount "$MNT"
    chown "$OWNER:$OWNER" "$MNT"
    df -h "$MNT"
}

format_drive /dev/disk/by-id/nvme-Samsung_SSD_970_EVO_Plus_1TB_S59ANM0NB07234T /mnt/nvme nvme
format_drive /dev/disk/by-id/ata-WDC_WD10EZEX-08M2NA0_WD-WMC3F0F8A1HC          /mnt/hdd  hdd

echo
echo "################ done"
grep -E ' /mnt/(nvme|hdd) ' /etc/fstab || true
systemctl is-enabled fstrim.timer >/dev/null 2>&1 && echo "weekly TRIM for the NVMe: on (fstrim.timer)" \
    || echo "weekly TRIM for the NVMe: off - turn on with: systemctl enable --now fstrim.timer"
