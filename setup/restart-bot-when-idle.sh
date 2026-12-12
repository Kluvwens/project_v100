#!/usr/bin/env bash
# Restart the Discord bot as soon as it has no jobs and both ComfyUIs (:8188 32 GB card, :8189 16 GB card) are idle.
# Uses `sudo -n systemctl restart v100-bot` when /etc/sudoers.d/v100-bot is installed (clean journal), else USR1.
idle() {
    local session=comfy
    [[ $1 == 8189 ]] && session=comfy16
    if ! tmux has-session -t "=$session" 2>/dev/null; then
        local listeners
        listeners=$(ss -Htln "sport = :$1") || return 1
        [[ -z $listeners ]] && return 0
    fi
    curl -fsS -m 3 "http://127.0.0.1:$1/queue" |
        python3 -c 'import json,sys; q=json.load(sys.stdin); sys.exit(q["queue_running"]!=[] or q["queue_pending"]!=[])'
}
set -o pipefail
while true; do
    if python3 -c "import json,sys; sys.exit(bool(json.load(open(\"$HOME/discord-bot/state.json\"))[\"jobs\"]))" &&
       idle 8188 && idle 8189; then
        if sudo -n /usr/bin/systemctl restart v100-bot 2>/dev/null; then
            echo "$(date +%T) restarted (systemctl)"
        else
            pid=$(systemctl show -p MainPID --value v100-bot) || exit 1
            [[ $pid =~ ^[1-9][0-9]*$ ]] || exit 1
            kill -USR1 "$pid" && echo "$(date +%T) restarted (USR1)"
        fi
        exit
    fi
    sleep 30
done
