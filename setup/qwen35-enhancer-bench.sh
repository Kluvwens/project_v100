#!/usr/bin/env bash
# Qwen3.5 9B / 4B (Huihui abliterated, Q4_K_M + mmproj f16) vs the live Qwen3-VL-8B as the Magic Prompt enhancer.
# Every section waits until the 32 GB card's ComfyUI is idle, frees it, runs one llama-server on :8080 (the bot holds
# new video-lane jobs while :8080 answers) and stops it again, so video jobs can run between sections.
# usage: bash qwen35-enhancer-bench.sh [sections...]   sections: MODEL:SECTION, e.g. q4:speed q9:t2i q8:video
#   models q8 (Qwen3-VL-8B, live), q9 (Qwen3.5-9B), q4 (Qwen3.5-4B)
#   sections speed (8 live T2I prompts, llama-server timings), t2i (ideogram-gemma-ab.py, 48 captions),
#            edit (ideogram-edit-bench.py, 33), video (h3-enhancer-bench.py, 60), refs (--refs), places (--refs --places)
# results: ~/qwen35-bench/<model>-<section>.{json,log}
set -u
B=~/qwen35-bench; mkdir -p $B; cd $B || exit 1
SRV=~/llm/llama-volta/build/bin/llama-server
PY=~/ComfyUI/venv/bin/python
NODE=~/ComfyUI/custom_nodes/ideogram_magic_fast
GPU=GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3  # 32 GB card
L=~/models/llm
declare -A MODEL=(
  [q8]="$L/qwen3vl-8b-abliterated/Qwen3-VL-8B-Instruct-abliterated-v2.Q4_K_M.gguf --mmproj $L/qwen3vl-8b-abliterated/Qwen3-VL-8B-Instruct-abliterated-v2.mmproj-f16.gguf"
  [q9]="$L/qwen35-9b-abliterated/Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf --mmproj $L/qwen35-9b-abliterated/Huihui-Qwen3.5-9B-abliterated.mmproj-f16.gguf"
  [q4]="$L/qwen35-4b-abliterated/Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf --mmproj $L/qwen35-4b-abliterated/Huihui-Qwen3.5-4B-abliterated.mmproj-f16.gguf"
)
URL=http://127.0.0.1:8080
idle() { [[ $(curl -s -m 3 localhost:8188/queue) == '{"queue_running": [], "queue_pending": []}' ]]; }
stop() { tmux kill-session -t =benchllm 2>/dev/null; sleep 2; }
serve() {  # model
  stop
  until idle; do sleep 15; done
  curl -s -X POST localhost:8188/free -H 'Content-Type: application/json' -d '{"unload_models":true,"free_memory":true}' >/dev/null
  sleep 4
  local t0=$(date +%s.%N)
  env -u CARD tmux new -d -s benchllm "CUDA_VISIBLE_DEVICES=$GPU $SRV -m ${MODEL[$1]} --jinja --reasoning-budget 0 --chat-template-kwargs '{\"enable_thinking\":false}' -ngl 99 -c 16384 -np 1 -fa on --no-warmup --host 127.0.0.1 --port 8080 --no-webui > $B/server-$1.log 2>&1"
  for i in $(seq 1200); do
    curl -s -m 1 localhost:8080/health | grep -q ok && { echo "$1 server up in $(echo "$(date +%s.%N) - $t0" | bc) s"; return 0; }
    tmux has-session -t =benchllm 2>/dev/null || break
    sleep 0.1
  done
  echo "$1 server failed"; tail -5 $B/server-$1.log; stop; return 1
}
quiet() { grep -v -i "pytorch\|warning\|cu130\|^$"; }
for job in "$@"; do
  m=${job%%:*}; s=${job#*:}; out=$B/$m-$s
  echo "=== $m $s $(date -u +%H:%M:%S)"
  serve $m || continue
  case $s in
    speed)  $PY $B/enhancer-speed-bench.py $URL 8 $m 2>&1 | quiet ;;
    t2i)    $PY $B/ideogram-gemma-ab.py $URL $NODE ~/keepwords-ab.json $out.json 2>&1 | quiet > $out.log ;;
    edit)   $PY $B/ideogram-edit-bench.py $URL enhancer $out.json 2>&1 | quiet > $out.log ;;
    video)  $PY $B/h3-enhancer-bench.py $URL $out.json 2>&1 | quiet > $out.log ;;
    refs)   $PY $B/h3-enhancer-bench.py $URL $out.json --refs 2>&1 | quiet > $out.log ;;
    places) $PY $B/h3-enhancer-bench.py $URL $out.json --refs --places 2>&1 | quiet > $out.log ;;
    *) echo "unknown section $s" ;;
  esac
  [[ -f $out.log ]] && tail -4 $out.log
  stop
done
echo "=== all done $(date -u +%H:%M:%S); 8080 freed"
