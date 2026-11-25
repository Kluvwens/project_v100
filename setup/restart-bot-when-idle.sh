#!/usr/bin/env bash
# Restart the Discord bot (USR1, no sudo) as soon as it has no jobs and both ComfyUIs (:8188 32 GB card, :8189 16 GB
# card) are idle. A ComfyUI that isn't running counts as idle.
idle() { local q; q=$(curl -s -m 3 "localhost:$1/queue") || return 0
         [[ -z $q || $q == "{\"queue_running\": [], \"queue_pending\": []}" ]]; }
while true; do
    if python3 -c "import json,sys; sys.exit(bool(json.load(open(\"$HOME/discord-bot/state.json\"))[\"jobs\"]))" &&
       idle 8188 && idle 8189; then
        kill -USR1 "$(systemctl show -p MainPID --value v100-bot)" && echo "$(date +%T) restarted"
        exit
    fi
    sleep 30
done
