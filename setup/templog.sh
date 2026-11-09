#!/usr/bin/env bash
# Log temperatures, power, Wi-Fi signal and GPU memory health every 15 s to ~/templog/YYYY-MM.csv.
# Runs from cron once a minute and takes 4 samples per run:
#   * * * * * bash $HOME/templog.sh
# The idle Radeon's temperature roughly tracks the air inside the case, so it doubles as a room/case proxy.
DIR=$HOME/templog
WIFI=wlx58d812ba32d8
mkdir -p "$DIR"

# ecc_* are the V100's lifetime HBM ECC error counts, retired_pages the pages it has retired for good (single +
# double bit), retire_pending a retirement waiting for the next driver reload. templog-report.py flags changes.
HEADER="time,gpu_c,hbm_c,gpu_w,gpu_util,sm_mhz,throttle,cpu_c,radeon_c,load1,wifi_dbm"
ECC_HEADER="ecc_corrected,ecc_uncorrected,retired_pages,retire_pending"

for i in 1 2 3 4; do
    f=$DIR/$(date +%Y-%m).csv
    [[ -f $f ]] || echo "$HEADER,$ECC_HEADER" > "$f"
    # files started before the ECC columns: extend the header; older rows just have them empty
    head -1 "$f" | grep -q ecc_ || sed -i "1s/\$/,$ECC_HEADER/" "$f"
    IFS=', ' read -r gpu hbm watts util mhz hw sw pcap sbe dbe rsbe rdbe pending < <(/usr/bin/nvidia-smi \
        --format=csv,noheader,nounits \
        --query-gpu=temperature.gpu,temperature.memory,power.draw,utilization.gpu,clocks.sm,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap,ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total,retired_pages.sbe,retired_pages.dbe,retired_pages.pending \
        | sed 's/Not Active/no/g; s/Active/yes/g')
    throttle=""
    [[ $hw == yes ]] && throttle+="hw-thermal "
    [[ $sw == yes ]] && throttle+="sw-thermal "
    [[ $pcap == yes ]] && throttle+="power-cap "
    for h in /sys/class/hwmon/hwmon*; do
        [[ $(cat "$h/name") == coretemp ]] && cpu=$(( $(cat "$h/temp1_input") / 1000 ))
        [[ $(cat "$h/name") == radeon ]] && radeon=$(( $(cat "$h/temp1_input") / 1000 ))
    done
    load=$(cut -d' ' -f1 /proc/loadavg)
    dbm=$(/usr/sbin/iw dev $WIFI link 2>/dev/null | awk '/signal/ {print $2}')
    retired=""  # stays empty if nvidia-smi failed, instead of a false 0
    [[ $rsbe =~ ^[0-9]+$ && $rdbe =~ ^[0-9]+$ ]] && retired=$((rsbe + rdbe))
    echo "$(date +%F\ %T),$gpu,$hbm,$watts,$util,$mhz,${throttle% },$cpu,$radeon,$load,$dbm,$sbe,$dbe,$retired,${pending,,}" >> "$f"
    if [[ $i -lt 4 ]]; then sleep 15; fi
done
