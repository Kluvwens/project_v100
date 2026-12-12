#!/usr/bin/env bash
# abliterated Qwen3-VL-8B Instruct through the node enhancer (gemma_enhancer.py): T2I bench + edit bench, port 8080
cd ~/gemma-ab
M=~/models/llm/qwen3vl-8b-abliterated; SRV=~/llm/llama-volta/build/bin/llama-server
idle() { for p in 8188 8189; do q=$(curl -s -m 3 localhost:$p/queue); [[ $q == "{\"queue_running\": [], \"queue_pending\": []}" ]] || return 1; done; }
until idle; do sleep 20; done
curl -s -X POST localhost:8188/free -H "Content-Type: application/json" -d "{\"unload_models\": true, \"free_memory\": true}" >/dev/null; sleep 5
env -u CARD tmux new -d -s benchllm "CUDA_VISIBLE_DEVICES=1 $SRV -m $M/Qwen3-VL-8B-Instruct-abliterated-v2.Q4_K_M.gguf --mmproj $M/Qwen3-VL-8B-Instruct-abliterated-v2.mmproj-f16.gguf --jinja --reasoning-budget 0 -ngl 99 -c 16384 -fa on --port 8080 > ~/gemma-ab/bench-server.log 2>&1"
for i in $(seq 90); do curl -s -m 2 localhost:8080/health | grep -q ok && break; sleep 2; done
curl -s -m 2 localhost:8080/health | grep -q ok || { echo "server failed"; tail -5 bench-server.log; tmux kill-session -t =benchllm; exit 1; }
P=~/ComfyUI/venv/bin/python
$P ideogram-gemma-ab.py http://localhost:8080 ~/ComfyUI/custom_nodes/ideogram_magic_fast /home/alara/keepwords-ab.json qvl-t2i-2.json 2>&1 | grep -v -i "pytorch\|warning\|^$"
$P ideogram-edit-bench.py http://localhost:8080 gemma qvl-edit-base-2.json 2>&1 | grep -v -i "pytorch\|warning\|^$"
$P ideogram-edit-bench.py http://localhost:8080 gemma qvl-edit-hints-2.json --hints --guards 2>&1 | grep -v -i "pytorch\|warning\|^$"
tmux kill-session -t =benchllm; echo "8080 freed; qwenvl bench done"
