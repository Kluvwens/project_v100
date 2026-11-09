#!/usr/bin/env bash
# Wi-Fi setup for the V100 box (Ubuntu Server 24.04, netplan + networkd).
# Run on the server:  sudo bash wifi-setup.sh
#
# Ethernet stays preferred whenever it's plugged in (lower route metric);
# Wi-Fi takes over when it isn't. Both are marked optional so boot doesn't
# stall waiting for whichever one is missing.
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "Run with sudo."; exit 1; }

WIFI_IF=$(ls -d /sys/class/net/*/wireless 2>/dev/null | head -1 | cut -d/ -f5)
ETH_IF=enp0s25
[[ -n $WIFI_IF ]] || { echo "No wireless interface found. Is the adapter plugged in?"; exit 1; }
echo "Wi-Fi interface: $WIFI_IF"

if ! command -v wpa_supplicant >/dev/null; then
    echo "Installing wpasupplicant (needs Ethernet for this step)..."
    apt-get update -qq
    apt-get -y install wpasupplicant iw
fi

ip link set "$WIFI_IF" up
echo
echo "Networks this adapter can see (2.4 GHz only):"
iw dev "$WIFI_IF" scan 2>/dev/null | awk -F': ' '/^\s*SSID:/ && $2 != "" {print "  " $2}' | sort -u || true
echo

read -rp "Wi-Fi network name (SSID): " SSID
# Shown while typing on purpose: blind typing caused handshake failures.
read -rp "Wi-Fi password (visible as you type, case-sensitive): " PSK
[[ -n $SSID && ${#PSK} -ge 8 ]] || { echo "SSID empty or password shorter than 8 characters."; exit 1; }

# Escape for a double-quoted YAML string.
esc() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }

CONF=/etc/netplan/60-wifi.yaml
umask 077
cat > "$CONF" <<EOF
network:
  version: 2
  ethernets:
    $ETH_IF:
      dhcp4: true
      optional: true
      dhcp4-overrides:
        route-metric: 100
  wifis:
    $WIFI_IF:
      dhcp4: true
      optional: true
      dhcp4-overrides:
        route-metric: 600
      access-points:
        "$(esc "$SSID")":
          password: "$(esc "$PSK")"
EOF
chmod 600 "$CONF"
unset PSK

netplan generate
echo "Applying network config (SSH may pause for a few seconds)..."
netplan apply

echo "Waiting for Wi-Fi to connect..."
for i in $(seq 1 30); do
    addr=$(ip -4 -br addr show "$WIFI_IF" | awk '{print $3}')
    [[ -n $addr ]] && break
    sleep 1
done

if [[ -n ${addr:-} ]]; then
    echo "Connected: $WIFI_IF has $addr"
    iw dev "$WIFI_IF" link | grep -E 'SSID|signal|tx bitrate' || true
else
    echo "No IP on $WIFI_IF after 30s. Check: journalctl -u netplan-wpa-$WIFI_IF -n 30"
    echo "Common causes: wrong password, 5 GHz-only network, or WPA3-only security."
fi
