#!/usr/bin/env bash
# 2026-12-21: did ninfer 0.27.0 make v1.3 worse at code than 0.25.0? HumanEval+ low, same weights, fresh seeds (BENCH_SEED).
# Waits for glimmer-v20-test.sh to finish.   tmux new -d -s eab "bash ~/ninfer-engine-ab.sh 2>&1 | tee ~/llm/bench/out/engine-ab.log"
set -uo pipefail
B=$HOME/llm/bench/out
until [ -f "$B/v20-glimmer.DONE" ]; do sleep 20; done
export BENCH_SEED=${BENCH_SEED:-1000}
for V in 0.25.0 0.27.0; do
    L=v13-e$V-s$BENCH_SEED; mkdir -p "$B/$L"
    export BENCH_START="BIN=$HOME/llm/ninfer-v100/ninfer-v100-linux-x64-$V-rtx3090/ninfer-serve bash ~/start-ninfer.sh"
    while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('/home/alara/discord-bot/state.json'))['jobs']) else 1)"; do sleep 30; done
    tmux kill-session -t =comfy 2>/dev/null; tmux kill-session -t =llm 2>/dev/null
    for _ in $(seq 1 90); do
        [ "$(nvidia-smi -i GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] \
            && ! ss -Htan "sport = :8080" | grep -q . && break; sleep 1
    done
    eval "$BENCH_START" || { echo "engine-ab: $V failed to start"; break; }
    python3 ~/llm/bench/qwen4_bench.py code --label "$L" --effort low > "$B/$L/run.log" 2>&1
    echo "engine-ab $V: $(tail -1 "$B/$L/run.log")"
done
tmux kill-session -t =llm 2>/dev/null; sleep 5
env -u CARD bash ~/start-comfy.sh
echo "engine-ab: ALL DONE"
