#!/usr/bin/env bash
# Speed A/B of launcher settings, one server start per setup. Lines on stdin: LABEL|LAUNCHER|ENV ASSIGNMENTS|MAX_TOKENS
# Leaves the 32 GB ComfyUI running (idle it only holds ~0.3 GB) and stops only the LLM it started.
set -uo pipefail
while IFS='|' read -r L S E N <&3; do
    [ -n "$L" ] || continue
    while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('$HOME/discord-bot/state.json'))['jobs']) else 1)"; do echo "waiting for the bot"; sleep 20; done
    tmux kill-session -t =llm 2>/dev/null
    for _ in $(seq 1 60); do  # the old server gives its memory back a few seconds after it lets go of the port
        [ "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] && break; sleep 1
    done
    if ! eval "env $E bash ~/$S" > /tmp/ab-start.log 2>&1; then echo "$L: FAILED TO START"; tail -6 /tmp/ab-start.log | cut -c1-400; continue; fi
    timeout 420 python3 ~/llm/bench/speed_ab.py "$L" "$N" || echo "$L: bench failed"
done 3<&0
tmux kill-session -t =llm 2>/dev/null
echo ALL-DONE
