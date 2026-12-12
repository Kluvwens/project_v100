#!/usr/bin/env bash
# h3-enhancer-bench.py on the 32 GB card (port 8080: the bot holds new video jobs while it answers)
cd ~/h3-enhancer || exit 1
M=~/models/llm/qwen3vl-8b-abliterated/Qwen3-VL-8B-Instruct-abliterated-v2
SRV=~/llm/llama-volta/build/bin/llama-server
export ENHANCER_DIR=~/h3-enhancer
serve() {
  tmux kill-session -t =benchllm 2>/dev/null; sleep 2
  until curl -s -m 3 localhost:8188/queue | grep -q '"queue_running": \[\], "queue_pending": \[\]'; do sleep 10; done
  curl -s -X POST localhost:8188/free -H 'Content-Type: application/json' -d '{"unload_models":true,"free_memory":true}'; sleep 3
  env -u CARD tmux new -d -s benchllm "CUDA_VISIBLE_DEVICES=1 $SRV -m $M.Q4_K_M.gguf --mmproj $M.mmproj-f16.gguf --jinja --reasoning-budget 0 $* -ngl 99 -c 16384 -np 1 -fa on --port 8080 > ~/h3-enhancer/server.log 2>&1"
  for i in $(seq 60); do curl -s -m 2 localhost:8080/health | grep -q ok && return; sleep 1; done
  echo "server failed"; tail -5 server.log; exit 1
}
serve
~/ComfyUI/venv/bin/python h3-enhancer-bench.py http://localhost:8080 "${1:-out.json}" "${@:2}" 2>&1 | grep -vi "warning\|^$"
tmux kill-session -t =benchllm; echo "8080 freed"
