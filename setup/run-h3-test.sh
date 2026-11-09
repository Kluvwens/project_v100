#!/usr/bin/env bash
# Run h3-test.py while logging GPU (2s) and RAM/swap (5s), then print peaks.
#   bash run-h3-test.sh [width height seconds [steps]]
nvidia-smi --query-gpu=timestamp,memory.used,power.draw,temperature.gpu,utilization.gpu \
    --format=csv,noheader,nounits -l 2 > ~/gpu-log.csv 2>&1 &
smi=$!
vmstat -S M 5 > ~/vm-log.txt 2>&1 &
vm=$!
log_start=$(wc -l < ~/comfy.log)

python3 ~/h3-test.py "$@"
rc=$?
kill $smi $vm 2>/dev/null

echo
echo "PEAK_VRAM_MiB:    $(cut -d, -f2 ~/gpu-log.csv | sort -n | tail -1)"
echo "MAX_POWER_W:      $(cut -d, -f3 ~/gpu-log.csv | sort -n | tail -1)"
echo "MAX_TEMP_C:       $(cut -d, -f4 ~/gpu-log.csv | sort -n | tail -1)"
echo "MAX_SWAP_USED_MB: $(awk 'NR>2{print $3}' ~/vm-log.txt | sort -n | tail -1)"
echo "MIN_FREE_RAM_MB:  $(awk 'NR>2{print $4}' ~/vm-log.txt | sort -n | head -1)"
echo "--- ComfyUI log for this run ---"
tail -n +"$((log_start + 1))" ~/comfy.log | tr '\r' '\n' | grep -vE '^\s*$' | grep -vE '^\s*[0-9]+%\|' | tail -40
exit $rc
