#!/usr/bin/env bash
# Source from a launcher. Lock covers health checks through readiness, including cold model loads.
# The matching ComfyUI middleware takes a shared lock while accepting HTTP prompts.
gpu_lock() {
    exec 9>"$HOME/.v100-$1.lock"
    flock -n 9 || { echo "GPU handoff already in progress ($1)" >&2; return 1; }
}

gpu_idle() {
    python3 - "$1" "$2" "$3" <<'PY'
import json, pathlib, sys, urllib.request
lane, port, session = sys.argv[1:]
state = pathlib.Path.home() / 'discord-bot/state.json'
if not state.exists() and (state.parent / "config.toml").exists():
    sys.exit("bot state unavailable")
if state.exists():
    jobs = json.loads(state.read_bytes())["jobs"]
    if any(j.get("lane", "big") == lane for j in jobs):
        sys.exit("bot has work on " + lane)
if session == "running":
    with urllib.request.urlopen("http://127.0.0.1:" + port + "/queue", timeout=4) as r:
        if r.headers.get("X-V100-Lane") != lane:
            sys.exit("no admission guard: drain and stop the legacy ComfyUI manually first")
        q = json.load(r)
        if q["queue_running"] != [] or q["queue_pending"] != []:
            sys.exit("ComfyUI has running or pending work")
PY
}

gpu_stop_idle() {
    local lane=$1 port=$2 session=$3
    if tmux has-session -t "=$session" 2>/dev/null; then
        gpu_idle "$lane" "$port" running || return 1
        tmux kill-session -t "=$session" || return 1
        sleep 2
    else
        gpu_idle "$lane" "$port" stopped || return 1
    fi
    local listeners
    listeners=$(ss -Htln "sport = :$port") || return 1
    [[ -z $listeners ]] || { echo "Port $port still in use" >&2; return 1; }
}

gpu_take_for_llm() {
    gpu_lock big || return 1
    tmux has-session -t =benchllm 2>/dev/null && { echo "benchmark owns the GPU" >&2; return 1; }
    local port
    port=$(ss -Htln 'sport = :8080') || return 1
    if tmux has-session -t =llm 2>/dev/null || [[ -n $port ]]; then
        echo "An LLM is already running. Drain it and stop it explicitly first." >&2
        return 1
    fi
    gpu_stop_idle big 8188 comfy
}
