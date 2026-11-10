#!/bin/bash
# The checks beyond plain text-to-video for an attention kernel change, on whatever kernel ComfyUI is running:
# H3 one-frame image edits where exact lettering matters (bot setup: Pika, 2 MP, Task: wrapper), a text poster,
# and a start+end-frame video. Same seed and same order every time, starting from unloaded models, so two runs
# on the same kernel match and two kernels can be compared.
#   bash extra-checks.sh <tag>     -> ~/h3img/<case>_<tag>.png, ~/h3attn-dev/checks_<tag>.log (RESULT line = the video)
TAG=${1:?tag, e.g. old or new}
LOGF=~/h3attn-dev/checks_$TAG.log
PY=~/ComfyUI/venv/bin/python
cd ~
{
    echo "kernel override lines in comfy.log: $(grep -ac 'attention kernel override' ~/comfy.log)"
    curl -s -X POST -H 'Content-Type: application/json' -d '{"unload_models": true, "free_memory": true}' localhost:8188/free
    sleep 3
    LORA=pika WRAP=1 TAG=_$TAG $PY ~/h3img-test.py sign_text label_text t2i_poster 2>&1 | tail -8
    $PY ~/h3-compare.py base flf 42 2>&1 | grep RESULT
    echo "finished $(date -u +%T)"
} > "$LOGF" 2>&1
