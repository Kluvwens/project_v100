#!/usr/bin/env bash
# Speed of Mistral 5 Nano with different settings: restart the server per setup, then speed_ab.py (~2 min each).
#   bash mistral5-speed.sh fit mtp2 mtp3 share split      results: ~/llm/bench/out/mistral5/speed.log
O=~/llm/bench/out/mistral5; mkdir -p "$O"
for c in "$@"; do
    case $c in
        fit)   env=() ;;
        mtp1)  env=(SPEC=mtp DRAFT_NMAX=1) ;;
        mtp2)  env=(SPEC=mtp DRAFT_NMAX=2) ;;
        mtp3)  env=(SPEC=mtp DRAFT_NMAX=3) ;;
        share) env=("EXTRA_ARGS=--moe-cache-cpu-share 0.5 -t 14") ;;
        split) env=(NCMOE=23 "EXTRA_ARGS=-ub 2048 -b 2048 -lm none") ;;
        *) echo "unknown setup $c"; continue ;;
    esac
    # the running server already has the default setup: do not reload it for "fit"
    if [ "$c" != fit ] || ! curl -sf -m 2 localhost:8080/health >/dev/null; then
        env "${env[@]}" bash ~/start-mistral5.sh > "$O/start-$c.log" 2>&1 || { echo "$c: DID NOT START"; tail -5 "$O/start-$c.log"; continue; }
    fi
    SEEDS=2 python3 ~/llm/bench/speed_ab.py "mistral5-$c" 300 2>&1 | tail -1
    cp ~/llm/mistral5-server.log "$O/server-$c.log"
    grep -oE "draft acceptance[^,]*, *mean len[^,]*|draft acceptance.*" "$O/server-$c.log" | tail -6 | cut -c1-120
done | tee -a "$O/speed.log"
echo ALL DONE | tee -a "$O/speed.log"
