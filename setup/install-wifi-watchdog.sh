#!/bin/bash
# Run as: sudo bash ~/install-wifi-watchdog.sh
set -e
install -m 755 /home/alara/wifi-watchdog.sh /usr/local/sbin/wifi-watchdog.sh
install -m 644 /home/alara/wifi-watchdog.service /etc/systemd/system/wifi-watchdog.service
systemctl daemon-reload
systemctl enable --now wifi-watchdog
systemctl --no-pager status wifi-watchdog | head -5
