#!/usr/bin/env bash
# 2026-12-10: Qwen4 Unbound v1.2 becomes the default on the NVMe (start-ninfer.sh), v1.0 is archived on the HDD (user's call
# after the card-settings A/B in QWEN4-UNBOUND-V10-V12.md). The shared .ngram table stays on the NVMe; the HDD archive gets a
# symlink to it. GGUFs stay on the HDD (v1.0 in qwen4-unbound/, used by Strata; v1.2 in qwen4-unbound-v1.2/).
set -euo pipefail
N=~/models/llm/qwen4-unbound-ninfer
H10=/mnt/hdd/llm/qwen4-unbound-v1
H12=/mnt/hdd/llm/qwen4-unbound-v1.2
A=qwen4-35b-a3b-unbound-q4km-vision.ninfer
tmux has-session -t =llm 2>/dev/null && { echo "stop the LLM first (tmux kill-session -t =llm)"; exit 1; }
grep -q '"Qwen4-35B-A3B-Unbound-Q4_K_M"' $N/$A.conversion.json || { echo "NVMe build is not v1.0; already swapped?"; exit 1; }
grep -q 'v1.2' $H12/$A.conversion.json || { echo "HDD build is not v1.2"; exit 1; }

mkdir -p $H10
echo "[$(date -Is)] v1.0 -> HDD"
SZ=$(stat -c%s $N/$A)
mv -v $N/$A $N/$A.conversion.json $N/$A.expert-state $N/convert.log $H10/
[ "$(stat -c%s $H10/$A)" = "$SZ" ] || { echo "v1.0 size mismatch"; exit 1; }
ln -sfn $N/$A.ngram $H10/$A.ngram

echo "[$(date -Is)] v1.2 -> NVMe"
SZ=$(stat -c%s $H12/$A)
rm -f $H12/$A.ngram  # symlink; the real table is in $N
mv -v $H12/$A $H12/$A.conversion.json $H12/$A.expert-state $H12/convert-v12.log $N/
[ "$(stat -c%s $N/$A)" = "$SZ" ] || { echo "v1.2 size mismatch"; exit 1; }

echo "[$(date -Is)] DONE"
grep -o '"name": *"[^"]*"' $N/$A.conversion.json $H10/$A.conversion.json
ls -la $N $H10 $H12
