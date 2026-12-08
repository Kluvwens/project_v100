#!/bin/bash
# One-time setup so the V100 box can live in another room on Wi-Fi, with no monitor, keyboard or Ethernet.
# Run on the server: sudo bash ~/headless.sh   (safe to run again)
set -e
WIFI=wlx58d812ba32d8   # TP-Link Archer T3U

# 1. Wi-Fi power saving off at every boot. It's on by default and adds lag and dropouts on USB adapters;
#    this box is on mains power, so there's nothing to save. A service tied to the interface rather than a
#    udev rule: at udev "add" time the adapter is still called wlan0, so a rule matching $WIFI never fires.
rm -f /etc/udev/rules.d/70-wifi-powersave.rules
cat > /etc/systemd/system/wifi-powersave-off.service <<EOF
[Unit]
Description=Wi-Fi power saving off on $WIFI
BindsTo=sys-subsystem-net-devices-$WIFI.device
After=sys-subsystem-net-devices-$WIFI.device

[Service]
Type=oneshot
ExecStart=/usr/sbin/iw dev $WIFI set power_save off

[Install]
WantedBy=sys-subsystem-net-devices-$WIFI.device
EOF

# 1b. Disable rtw88_core firmware Deep PS (separate from `iw set power_save off`). Takes effect on next reboot/module load.
echo 'options rtw88_core disable_lps_deep=Y' > /etc/modprobe.d/rtw88.conf

# 2. GPU power limit 200 W at every boot (since 2026-11-04; was 220 W). Tested on the Pika H3 job: +3.5%
#    sampling time vs 220 W, ~4 C cooler; 220 W was +1.3% vs 250 W with 77 C instead of 83 C peak. See
#    OPTIMIZATIONS.md. Persistence mode keeps the driver loaded; without it the limit is lost as soon as
#    nothing is using the GPU.
cat > /etc/systemd/system/nvidia-power-limit.service <<EOF
[Unit]
Description=Tesla V100 power limit 200 W

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi -pm 1
ExecStart=/usr/bin/nvidia-smi -pl 200

[Install]
WantedBy=multi-user.target
EOF

# 3. Reachable as v100.local whatever address the router hands out (Windows resolves .local names itself)
apt-get install -y avahi-daemon

systemctl daemon-reload
systemctl enable --now wifi-powersave-off.service
systemctl enable nvidia-power-limit.service
systemctl restart nvidia-power-limit.service

echo
/usr/sbin/iw dev "$WIFI" get power_save
nvidia-smi --query-gpu=power.limit,persistence_mode --format=csv,noheader
