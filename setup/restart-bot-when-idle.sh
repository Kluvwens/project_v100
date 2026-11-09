#!/usr/bin/env bash
# Restart the Discord bot (USR1, no sudo) as soon as it has no jobs and ComfyUI is idle.
while true; do
    if python3 -c "import json,sys; sys.exit(bool(json.load(open(\"$HOME/discord-bot/state.json\"))[\"jobs\"]))" &&
       [[ $(curl -s localhost:8188/queue) == "{\"queue_running\": [], \"queue_pending\": []}" ]]; then
        kill -USR1 "$(systemctl show -p MainPID --value v100-bot)" && echo "$(date +%T) restarted"
        exit
    fi
    sleep 30
done
