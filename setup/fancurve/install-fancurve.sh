#!/bin/bash
# Run as: sudo bash ~/fancurve/install-fancurve.sh
set -e
install -m 644 /home/alara/fancurve/70-arctic-fan.rules /etc/udev/rules.d/70-arctic-fan.rules
udevadm control --reload
udevadm trigger --subsystem-match=hidraw --action=add
udevadm settle
ls -l /dev/arctic-fan /dev/hidraw* || echo "check the fan controller connection"
install -m 644 /home/alara/fancurve/fancurve.service /etc/systemd/system/fancurve.service
systemctl daemon-reload
systemctl enable fancurve
systemctl restart fancurve
sleep 5
systemctl --no-pager status fancurve | head -12
