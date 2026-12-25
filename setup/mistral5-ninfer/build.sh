#!/usr/bin/env bash
# Build iamwavecut/ninfer-all for the V100 (sm_70, CUDA 12.9).   Runs on the server:   bash build.sh [COMMIT]
# ninfer-all-local-build.patch: uses the installed FFmpeg packages and leaves HTTPS out (https:// picture links and
# Hugging Face downloads are refused), so the build downloads nothing but the source itself.
# Result: ~/llm/ninfer-all/ninfer-serve and ninfer, the path start-mistral5-ninfer.sh uses.
set -euo pipefail
COMMIT=${1:-b107e4c}
HERE=$(cd "$(dirname "$0")" && pwd); S=${SRC:-$HOME/llm/ninfer-all/src}; I=$HOME/llm/ninfer-all
[ -d "$S/.git" ] || git clone https://github.com/iamwavecut/ninfer-all "$S"
cd "$S"
[ "$(git rev-parse --short=7 HEAD)" = "$COMMIT" ] || git checkout --detach "$COMMIT"
P=$HERE/ninfer-all-local-build.patch
if git apply --reverse --check "$P" 2>/dev/null; then echo "patch already applied"; else git apply "$P"; fi
export PATH=$HOME/llm/tools/bin:$PATH
cmake -S . -B build-sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DNINFER_BUILD_APPS=ON -DNINFER_SYSTEM_MEDIA=ON \
    -DNINFER_NO_TLS=ON -DNINFER_CUDA_PTX=OFF
nice -n 15 ninja -C build-sm70 -j "${JOBS:-18}" ninfer-serve ninfer
mkdir -p "$I"
for b in ninfer-serve ninfer; do cp build-sm70/apps/$b "$I/$b.new" && mv "$I/$b.new" "$I/$b"; done
echo "installed: $I/ninfer-serve"
