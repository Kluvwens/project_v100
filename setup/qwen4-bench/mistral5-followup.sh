#!/usr/bin/env bash
# Follow-up waiting time of Mistral 5 Nano with different checkpoint settings, then give the 32 GB card back to ComfyUI.
P=~/llm/bench/followup_probe.py
python3 $P "default"
EXTRA_ARGS="--checkpoint-min-step 256" bash ~/start-mistral5.sh >/dev/null && python3 $P "min-step 256"
EXTRA_ARGS="--checkpoint-min-step 256 --checkpoint-recurrent-prev" bash ~/start-mistral5.sh >/dev/null && python3 $P "min-step 256 + recurrent-prev"
EXTRA_ARGS="--checkpoint-min-step 256 -ub 2048 -b 2048" bash ~/start-mistral5.sh >/dev/null && python3 $P "min-step 256, ubatch 2048"
tmux kill-session -t =llm
while pgrep -f build-fp32/bin/llama-server >/dev/null; do sleep 1; done
env -u CARD bash ~/start-comfy.sh | tail -2
echo ALL DONE
