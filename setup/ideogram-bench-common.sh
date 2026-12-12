#!/usr/bin/env bash
# Source from a caption benchmark. Only our own server can satisfy readiness or be stopped.
set -euo pipefail
umask 077
source "$HOME/gpu-handoff.sh"
cd "$HOME/gemma-ab"
P=$HOME/ComfyUI/venv/bin/python
SRV=$HOME/llm/llama-volta/build/bin/llama-server
M=$HOME/models/llm/qwen3vl-8b-abliterated
[[ -x $P && -x $SRV ]]
run_id=$(python3 -c 'import uuid;print(uuid.uuid4().hex)')
OUT=$HOME/gemma-ab/out/$(date -u +%Y%m%dT%H%M%SZ)-$run_id
mkdir -p "$OUT"
owns_bench() {
    local owner
    owner=$(tmux show-environment -t =benchllm V100_RUN_ID 2>/dev/null) || return 1
    [[ $owner == "V100_RUN_ID=$run_id" ]]
}
stop_bench() {
    if tmux has-session -t =benchllm 2>/dev/null; then
        owns_bench || { echo "Benchmark session changed owner" >&2; return 1; }
        tmux kill-session -t =benchllm || return 1
        sleep 3
    fi
}
restore_card() {
    local rc=$?
    trap - EXIT
    stop_bench || rc=1
    exec 9>&-
    env -u CARD V100_ENSURE=1 bash "$HOME/start-comfy.sh" || rc=1
    exit "$rc"
}
begin_bench() {
    local file
    for file in "$@"; do
        [[ -s $file ]] || { echo "Missing benchmark input: $file" >&2; exit 1; }
    done
    gpu_take_for_llm
    trap restore_card EXIT
    trap 'exit 130' INT TERM
}
serve() {
    local n
    stop_bench
    local listeners
    listeners=$(ss -Htln 'sport = :8080')
    [[ -z $listeners ]] || { echo "Port is busy" >&2; exit 1; }
    tmux new -d -s benchllm -e "V100_RUN_ID=$run_id" 9>&- bash -c \
        'log=$1; shift; exec env CUDA_VISIBLE_DEVICES=GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 "$@" >>"$log" 2>&1' \
        bench "$OUT/server.log" "$SRV" "$@" -ngl 99 -c 16384 -fa on --host 127.0.0.1 --port 8080
    for n in $(seq 90); do
        owns_bench || break
        if curl -fs -m 2 http://127.0.0.1:8080/health | python3 -c 'import json,sys; sys.exit(json.load(sys.stdin).get("status")!="ok")' 2>/dev/null; then
            owns_bench && return 0
        fi
        sleep 2
    done
    echo "Server failed to start. See $OUT/server.log" >&2
    exit 1
}
start_qwenvl() {
    local model=$M/Qwen3-VL-8B-Instruct-abliterated-v2.Q4_K_M.gguf
    local projector=$M/Qwen3-VL-8B-Instruct-abliterated-v2.mmproj-f16.gguf
    begin_bench "$model" "$projector" "$HOME/keepwords-ab.json" ideogram-gemma-ab.py
    serve -m "$model" --mmproj "$projector" --jinja --reasoning-budget 0
}
run_t2i() {
    owns_bench
    "$P" ideogram-gemma-ab.py http://127.0.0.1:8080 "$HOME/ComfyUI/custom_nodes/ideogram_magic_fast" \
        "$HOME/keepwords-ab.json" "$OUT/qvl-t2i.json"
}
run_edit() {
    local backend=$1 output=$2
    shift 2
    owns_bench
    "$P" ideogram-edit-bench.py http://127.0.0.1:8080 "$backend" "$OUT/$output" "$@"
}
finish_bench() {
    stop_bench
    exec 9>&-
    env -u CARD V100_ENSURE=1 bash "$HOME/start-comfy.sh"
    trap - EXIT INT TERM
    touch "$OUT/DONE"
    echo "Benchmark complete in $OUT"
}
