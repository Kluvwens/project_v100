#!/bin/bash
# SnapRef v1a (live) vs v2a (HF 0ppxnhximxr/snapref-v2a, same node, only the weights differ), 2026-11-10.
# Same references, seeds and trained defaults (mode cs, strength 0, no separate ref guidance) for both.
# 4 characters x 5 scenes x {full 30 steps er_sde CFG 4.5, turbo 0.6/14 CFG 1} x {v1a, v2a}. Scenes 4-5 test how well
# the character is fitted into the scene (strong lighting, unusual camera/pose) - the reported v2a weakness.
P=~/ComfyUI/venv/bin/python; T=~/anima-ref-test.py
AK=animaika_v49_fp16.safetensors; NF=novaFurryAM_v30_fp16.safetensors; NO=novaOrangeAM_v30A_fp16.safetensors
S1="solo, cowboy shot, sitting, cafe, holding cup, smile, looking at viewer, indoors, window, day"
S2="solo, full body, walking, city, street, night, rain, holding umbrella, neon lights"
S3="solo, upper body, beach, ocean, sunset, wind, waving, smile"
S4="solo, sitting by a campfire, forest, night, dark, firelight, warm lighting, from side, looking at fire"
S5="solo, full body, jumping, from below, dynamic pose, blue sky, clouds, motion blur, dutch angle"
export ADAPTER=snapref
run() {  # tag unet ref subject seed
  local i=0
  for S in "$S1" "$S2" "$S3" "$S4" "$S5"; do
    i=$((i+1))
    for v in v1a v2a; do
      SNAP_FILE=snapref_$v.safetensors $P $T s2_${1}_s${i}_$v $2 $3 "$4, $S" $5 | tail -1
      SNAP_FILE=snapref_$v.safetensors $P $T s2_${1}_s${i}_${v}_turbo $2 $3 "$4, $S" $5 turbo | tail -1
    done
  done
}
run oc   $AK v100_ref_oc.png   "1girl" 42
run no   $NO v100_ref_oc.png   "1girl" 43
run boy  $NO v100_ref_boy.png  "1boy" 44
run wolf $NF v100_ref_wolf.png "1girl, furry female, anthro" 45
echo ALL DONE
