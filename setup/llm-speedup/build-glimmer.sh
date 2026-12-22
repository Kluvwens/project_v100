#!/usr/bin/env bash
# Build the Glimmer engine (mistrjirka/llama.cpp, FP32 attention) with our patch.   On the server:   bash build-glimmer.sh [COMMIT]
#   default 4b808fee4 (what start-glimmer.sh runs today). For an update: git -C ~/llm/llama-dev fetch origin, then pass the new commit.
# Result: ~/llm/llama-dev/build-fp32/bin/llama-server. Use it with  BIN=<that path> bash ~/start-glimmer.sh
set -euo pipefail
C=${1:-4b808fee4}
HERE=$(cd "$(dirname "$0")" && pwd); D=$HOME/llm/llama-dev
[ -d "$D/.git" ] || git clone https://github.com/mistrjirka/llama.cpp "$D"
cd "$D"
# take our own patches off first, so they do not count as local changes when moving to a new version
for p in "$HERE"/patches/llama-volta-*.patch; do git apply --reverse --check "$p" 2>/dev/null && git apply --reverse "$p"; done
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "$D has other local changes; save or undo them first"; exit 1; fi
git checkout -q --detach "$C"
for p in "$HERE"/patches/llama-volta-*.patch; do
    if git apply --reverse --check "$p" 2>/dev/null; then echo "already applied: $(basename "$p")"
    else git apply --check "$p" && git apply "$p" && echo "applied: $(basename "$p")"; fi
done
export PATH=$HOME/llm/tools/bin:/usr/local/cuda/bin:$PATH
cmake -B build-fp32 -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DGGML_CUDA_FA_FP32_ACC=ON
nice -n 10 cmake --build build-fp32 -j "${JOBS:-24}" --target llama-server
ls -la build-fp32/bin/llama-server
