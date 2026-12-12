#!/usr/bin/env bash
# 2026-12-11: Qwen4 Unbound v1.3 becomes the default on the NVMe (start-ninfer.sh); v1.2 is archived on the HDD next to its
# GGUF (user's call after the v1.3 test in QWEN4-UNBOUND-V10-V12.md). The shared .ngram table stays on the NVMe; the HDD
# archive gets a symlink to it.
set -euo pipefail
N=~/models/llm/qwen4-unbound-ninfer
N13=~/models/llm/qwen4-unbound-v1.3-ninfer
H12=/mnt/hdd/llm/qwen4-unbound-v1.2
A=qwen4-35b-a3b-unbound-q4km-vision.ninfer
tmux has-session -t =llm 2>/dev/null && { echo "stop the LLM first (tmux kill-session -t =llm)"; exit 1; }
grep -q 'v1.2' $N/$A.conversion.json || { echo "NVMe default build is not v1.2; already swapped?"; exit 1; }
grep -q 'v1.3' $N13/$A.conversion.json || { echo "$N13 build is not v1.3"; exit 1; }

echo "[$(date -Is)] v1.2 -> HDD"
SZ=$(stat -c%s $N/$A)
mv -v $N/$A $N/$A.conversion.json $N/convert-v12.log $H12/
[ -f $N/$A.expert-state ] && mv -v $N/$A.expert-state $H12/
[ "$(stat -c%s $H12/$A)" = "$SZ" ] || { echo "v1.2 size mismatch"; exit 1; }
ln -sfn $N/$A.ngram $H12/$A.ngram

echo "[$(date -Is)] v1.3 -> NVMe default (same filesystem: rename)"
rm -f $N13/$A.ngram  # symlink to $N/$A.ngram
mv -v $N13/$A $N13/$A.conversion.json $N13/convert-v13.log $N/
[ -f $N13/$A.expert-state ] && mv -v $N13/$A.expert-state $N/
rmdir $N13

echo "[$(date -Is)] DONE"
grep -o '"name": *"[^"]*"' $N/$A.conversion.json $H12/$A.conversion.json
ls -la $N $H12
