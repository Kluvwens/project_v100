#!/bin/bash
# Wi-Fi watchdog for the TP-Link Archer T3U (rtw_8822bu). Under long uploads its firmware can stop sending TX reports
# ("failed to get tx report from firmware") and the link dies while the interface still looks up; replugging fixes it.
# This does the replug in software: if the gateway doesn't answer over Wi-Fi for ~2 min, the USB device is
# de-authorized and re-authorized (driver unbinds and re-probes; wifi-powersave-off.service re-runs on the new device).
# Installed as /usr/local/sbin/wifi-watchdog.sh, run by wifi-watchdog.service. Logs: journalctl -u wifi-watchdog
VID=2357 PID=012d
IFACE=wlx58d812ba32d8
FAILS_TO_RESET=4  # x 30 s
COOLDOWN=300      # s after a reset before checking again

fails=0
while true; do
    sleep 30
    gw=$(ip -4 route show default dev "$IFACE" 2>/dev/null | awk '{print $3; exit}')
    if [ -n "$gw" ] && ping -c 2 -W 3 -I "$IFACE" "$gw" >/dev/null 2>&1; then
        fails=0
        continue
    fi
    fails=$((fails + 1))
    logger -t wifi-watchdog "no reply from gateway ${gw:-?} on $IFACE ($fails/$FAILS_TO_RESET)"
    [ "$fails" -lt "$FAILS_TO_RESET" ] && continue
    for d in /sys/bus/usb/devices/*; do
        if [ "$(cat "$d/idVendor" 2>/dev/null)" = "$VID" ] && [ "$(cat "$d/idProduct" 2>/dev/null)" = "$PID" ]; then
            logger -t wifi-watchdog "resetting USB Wi-Fi at $d"
            echo 0 > "$d/authorized"
            sleep 3
            echo 1 > "$d/authorized"
        fi
    done
    fails=0
    sleep "$COOLDOWN"
done
