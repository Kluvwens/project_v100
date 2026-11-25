#!/usr/bin/env bash
# Log temperatures, power, Wi-Fi signal and GPU memory health every 15 s to ~/templog/YYYY-MM.csv.
# Runs from cron once a minute and takes 4 samples per run:
#   * * * * * bash $HOME/templog.sh
# radeon_c was the idle R7 370's temperature (a case-air proxy); the card left on 2026-11-10, so it stays empty.
DIR=$HOME/templog
WIFI=wlx58d812ba32d8
# Cards are picked by UUID, not index: since the 16 GB card went in (2026-11-24) it enumerates first.
# The original columns (gpu_c ... retire_pending) are always the 32 GB card, so old rows stay comparable;
# g16_* columns are the 16 GB card (empty before 2026-11-24).
GPU32=GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3
GPU16=GPU-17b166e3-ccc3-8371-2f2b-2e9185a98bee
mkdir -p "$DIR"

# ecc_* are the V100's lifetime HBM ECC error counts, retired_pages the pages it has retired for good (single +
# double bit), retire_pending a retirement waiting for the next driver reload. templog-report.py flags changes.
HEADER="time,gpu_c,hbm_c,gpu_w,gpu_util,sm_mhz,throttle,cpu_c,radeon_c,load1,wifi_dbm"
ECC_HEADER="ecc_corrected,ecc_uncorrected,retired_pages,retire_pending"
G16_HEADER="g16_c,g16_hbm_c,g16_w,g16_util,g16_mhz,g16_throttle,g16_ecc_corrected,g16_ecc_uncorrected,g16_retired_pages,g16_retire_pending"

# Prints "temp,hbm,watts,util,mhz,throttle,ecc_corrected,ecc_uncorrected,retired,pending" for one card;
# all fields empty if nvidia-smi fails (card missing), instead of false numbers.
gpu_fields() {
    local gpu hbm watts util mhz hw sw pcap sbe dbe rsbe rdbe pending throttle="" retired=""
    IFS=', ' read -r gpu hbm watts util mhz hw sw pcap sbe dbe rsbe rdbe pending < <(/usr/bin/nvidia-smi -i "$1" \
        --format=csv,noheader,nounits \
        --query-gpu=temperature.gpu,temperature.memory,power.draw,utilization.gpu,clocks.sm,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap,ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total,retired_pages.sbe,retired_pages.dbe,retired_pages.pending \
        2>/dev/null | sed 's/Not Active/no/g; s/Active/yes/g')
    [[ $gpu =~ ^[0-9]+$ ]] || { echo ",,,,,,,,,"; return; }
    [[ $hw == yes ]] && throttle+="hw-thermal "
    [[ $sw == yes ]] && throttle+="sw-thermal "
    [[ $pcap == yes ]] && throttle+="power-cap "
    [[ $rsbe =~ ^[0-9]+$ && $rdbe =~ ^[0-9]+$ ]] && retired=$((rsbe + rdbe))
    echo "$gpu,$hbm,$watts,$util,$mhz,${throttle% },$sbe,$dbe,$retired,${pending,,}"
}

for i in 1 2 3 4; do
    f=$DIR/$(date +%Y-%m).csv
    [[ -f $f ]] || echo "$HEADER,$ECC_HEADER,$G16_HEADER" > "$f"
    # files started before the ECC / g16 columns: extend the header; older rows just have them empty
    head -1 "$f" | grep -q ecc_ || sed -i "1s/\$/,$ECC_HEADER/" "$f"
    head -1 "$f" | grep -q g16_ || sed -i "1s/\$/,$G16_HEADER/" "$f"
    IFS=, read -r gpu hbm watts util mhz throttle sbe dbe retired pending <<< "$(gpu_fields $GPU32)"
    g16=$(gpu_fields $GPU16)
    cpu=""
    for h in /sys/class/hwmon/hwmon*; do
        [[ $(cat "$h/name") == coretemp ]] && cpu=$(( $(cat "$h/temp1_input") / 1000 ))
    done
    load=$(cut -d' ' -f1 /proc/loadavg)
    dbm=$(/usr/sbin/iw dev $WIFI link 2>/dev/null | awk '/signal/ {print $2}')
    echo "$(date +%F\ %T),$gpu,$hbm,$watts,$util,$mhz,$throttle,$cpu,,$load,$dbm,$sbe,$dbe,$retired,$pending,$g16" >> "$f"
    if [[ $i -lt 4 ]]; then sleep 15; fi
done
