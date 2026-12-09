#!/usr/bin/env bash
# Pin the V100's Wi-Fi to the 5 GHz band (run 2026-12-08: adds `band: 5GHz` below the password in netplan).
# Catch: with the band pinned there is no 2.4 GHz fallback if the router's 5 GHz radio goes away.
#   sudo bash ~/pin-5ghz.sh
# Undo: sudo cp /etc/netplan/60-wifi.yaml.pre-5ghz /etc/netplan/60-wifi.yaml && sudo netplan apply
# The backup is only made when the band line is added, so running it again can't overwrite the unpinned copy.
set -euo pipefail
CONF=/etc/netplan/60-wifi.yaml
if ! grep -qE '^\s+band:' "$CONF"; then
    cp -p "$CONF" "${CONF}.pre-5ghz"   # holds the Wi-Fi password: keep it root-only like the original
    chmod 600 "${CONF}.pre-5ghz"
    python3 -c '
p = "/etc/netplan/60-wifi.yaml"
lines = open(p).read().splitlines()
out = []
for l in lines:
    out.append(l)
    if l.lstrip().startswith("password:"):
        indent = l[:len(l) - len(l.lstrip())]
        out.append(f"{indent}band: 5GHz")
open(p, "w").write("\n".join(out) + "\n")
'
fi
chmod 600 "$CONF"
netplan generate
echo "Config valid. Applying (SSH may pause a few seconds)..."
netplan apply
sleep 3
iw dev wlx58d812ba32d8 link | grep -E 'SSID|freq|signal|bitrate' || true
