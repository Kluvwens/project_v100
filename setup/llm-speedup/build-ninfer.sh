#!/usr/bin/env bash
# Build ninfer for the V100 with our patches.   Runs on the server:   bash build-ninfer.sh [TAG_OR_COMMIT]
#   default v0.27.0-rtx3090 (what start-ninfer.sh runs today). For an update: git -C ~/llm/ninfer-dev/src fetch --tags, then pass the new tag.
# Patches: patches/ninfer-*.patch next to this script. If one no longer applies, the script stops before building:
#   check whether upstream now does it itself (serves() in src/ops/offloaded_sparse_moe/cuda/expert_hmma_sm70.cu accepts a Q4_K down).
# Result: ~/llm/ninfer-v100/ninfer-<version>-q4k-down/ninfer-serve (~20 min), the path start-ninfer.sh uses.
set -euo pipefail
TAG=${1:-v0.27.0-rtx3090}
HERE=$(cd "$(dirname "$0")" && pwd); W=$HOME/llm/ninfer-dev; D=$W/$TAG; R=$W/deps/root
[ -d "$W/src/.git" ] || git clone https://github.com/ashalliants/ninfer-3090 "$W/src"
SYS=0; pkg-config --exists libavformat libavcodec libavutil libswscale libcurl libzstd 2>/dev/null && SYS=1   # installed with apt: use those
if [ "$SYS" = 0 ] && [ ! -x "$R/bin/pkg-config" ]; then   # otherwise unpack the Ubuntu packages privately, no sudo needed
    mkdir -p "$W/deps/debs" "$R/bin"; cd "$W/deps/debs"
    apt-get download libpkgconf3 pkgconf-bin libavcodec-dev libavformat-dev libavutil-dev libswresample-dev libswscale-dev libcurl4-openssl-dev libzstd-dev
    for f in *.deb; do dpkg-deb -x "$f" "$R"; done
    L=$R/usr/lib/x86_64-linux-gnu; cd "$L"
    for l in *.so; do [ -e "$l" ] || ln -sfn "/lib/x86_64-linux-gnu/$(basename "$(readlink "$l")")" "$l"; done
    ln -sfn "$(readlink "$L/libzstd.so")" "$R/usr/lib/libzstd.so"
    sed -i '/^Requires.private/d' pkgconfig/*.pc
    printf '#!/bin/sh\nexport LD_LIBRARY_PATH=%s PKG_CONFIG_LIBDIR=%s/pkgconfig PKG_CONFIG_SYSROOT_DIR=%s PKG_CONFIG_PATH=\nexec %s/usr/bin/pkgconf "$@"\n' "$L" "$L" "$R" "$R" > "$R/bin/pkg-config"
    chmod +x "$R/bin/pkg-config"
fi
[ -d "$D" ] || git -C "$W/src" worktree add --detach "$D" "$TAG"
cd "$D"
for p in "$HERE"/patches/ninfer-*.patch; do
    if git apply --reverse --check "$p" 2>/dev/null; then echo "already applied: $(basename "$p")"
    else git apply --check "$p" && git apply "$p" && echo "applied: $(basename "$p")"; fi
done
[ "$SYS" = 1 ] || PATH=$R/bin:$PATH
export PATH=$HOME/llm/tools/bin:/usr/local/cuda/bin:$PATH
JOBS=${JOBS:-22} nice -n 10 bash scripts/v100_build.sh ninfer-serve
V=${TAG#v}; I=$HOME/llm/ninfer-v100/ninfer-${V%-rtx3090}-q4k-down; mkdir -p "$I"
cp "$D/build-v100/apps/ninfer-serve" "$I/ninfer-serve.new" && mv "$I/ninfer-serve.new" "$I/ninfer-serve"   # never writes into a running engine
echo "installed: $I/ninfer-serve (set it as BIN in start-ninfer.sh if the version changed; $D can be deleted)"
