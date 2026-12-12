#!/usr/bin/env bash
# edit bench phases on the 32 GB card, port 8080 (bot holds new video-lane jobs while it answers)
cd ~/gemma-ab
G=~/models/llm/gemma4-e4b-hauhau; SRV=~/llm/llama-volta/build/bin/llama-server
idle() { for p in 8188 8189; do q=$(curl -s -m 3 localhost:$p/queue); [[ $q == "{\"queue_running\": [], \"queue_pending\": []}" ]] || return 1; done; }
serve() {  # $@ = model args
  tmux kill-session -t =benchllm 2>/dev/null; sleep 2
  until idle; do sleep 20; done
  env -u CARD tmux new -d -s benchllm "CUDA_VISIBLE_DEVICES=1 $SRV $* -ngl 99 -c 16384 -fa on --port 8080 > ~/gemma-ab/bench-server.log 2>&1"
  for i in $(seq 90); do curl -s -m 2 localhost:8080/health | grep -q ok && return; sleep 2; done; echo "server failed"; exit 1
}
run() { ~/ComfyUI/venv/bin/python ideogram-edit-bench.py http://localhost:8080 "$@" 2>&1 | grep -v -i "pytorch\|warning\|^$"; }
serve -m /mnt/hdd/llm/ideogram46-magic/magic-q4_k_m.gguf --mmproj /mnt/hdd/llm/ideogram46-magic/magic-mmproj-f16.gguf
run qwen edit-qwen.json
GM="-m $G/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf --mmproj $G/mmproj-Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-f16.gguf --jinja --reasoning-budget 0"
serve $GM
grep -i "image\|mtmd\|clip" bench-server.log | grep -i "token\|patch\|size" | head -6
run gemma edit-gemma-base.json
run gemma edit-gemma-hints.json --hints --guards
run gemma edit-gemma-look.json --look --hints --guards
grep -i "image slice\|image.*encoded\|n_tokens" bench-server.log | tail -3
serve $GM --image-min-tokens 1120 --image-max-tokens 1120
run gemma edit-gemma-look-hires.json --look --hints --guards
grep -i "image slice\|image.*encoded" bench-server.log | tail -2
tmux kill-session -t =benchllm; echo "8080 freed; bench done"
