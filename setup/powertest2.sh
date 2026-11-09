#!/usr/bin/env bash
# Real-job power test at whatever limit is set now: the bot's video job (H3 + Pika 6-step, 5 s 864x480).
# A tiny job loads every model first, then RUNS timed runs (seeds 43, 44, ...: the same seed twice would hit
# ComfyUI's result cache; the seed doesn't change the speed), with GPU/HBM temp, power and clocks
# logged every second. Set the limit first (sudo nvidia-smi -pl W) and /pause the bot.
#   bash powertest2.sh <label> [runs=2]
LABEL=$1; RUNS=${2:-2}
OUT=~/power2-$LABEL.txt; CSV=~/power2-$LABEL.csv
curl -s -o /dev/null http://127.0.0.1:8188/system_stats || bash ~/start-comfy.sh > /dev/null
H3_SEED=7 python3 ~/h3-test.py 512 288 1 2 > /dev/null
nvidia-smi --query-gpu=timestamp,power.draw,temperature.gpu,temperature.memory,clocks.sm,utilization.gpu,clocks_event_reasons.active \
    --format=csv,noheader,nounits -l 1 > $CSV &
SMI=$!
{
echo "== $LABEL: limit $(nvidia-smi --query-gpu=power.limit --format=csv,noheader), start $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) C"
for i in $(seq $RUNS); do
    L0=$(wc -l < ~/comfy.log); T0=$(date +%s)
    H3_SEED=$((42 + i)) python3 ~/h3-test.py 864 480 5 | grep -q "status: success" || echo "run $i FAILED"
    echo "run $i: total $(( $(date +%s) - T0 )) s, sampling $(tail -n +$L0 ~/comfy.log | tr "\r" "\n" | grep -E " 6/6 \[" | tail -1 | grep -o -E "\[[0-9:]+<[^]]*\]")"
done
} > $OUT 2>&1
kill $SMI
awk -F", " '$6>90 {n++; p+=$2; t+=$3; m+=$4; c+=$5; if($2>pm)pm=$2; if($3>tm)tm=$3; if($4>mm)mm=$4} END {printf "busy %d s: avg %.0f W (max %.0f), GPU avg %.1f C (max %d), HBM max %d C, avg SM clock %.0f MHz\n", n, p/n, pm, t/n, tm, mm, c/n}' $CSV >> $OUT
awk -F", " '$6>90 && $7 != "0x0000000000000000" {print $7}' $CSV | sort | uniq -c | sed "s/0x0000000000000004/power cap/; s/0x0000000000000020/sw thermal slowdown/" >> $OUT
cat $OUT
