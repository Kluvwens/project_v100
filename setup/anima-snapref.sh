#!/bin/bash
# SnapRef v1a vs the live Anima Ref Adapter v2, 2026-11-07. Same references (made by anima-ref.sh on 2026-11-06),
# scenes and seed 42 as the 2026-11-06 adapter runs, so the old animaref/ak_*.png etc. are the Ref Adapter side.
# full = 30 steps er_sde CFG 4.5; turbo = anima-turbo-lora 0.6, 14 steps, CFG 1 (the bot's fast recipe).
# SnapRef at its trained defaults (strength 0, no separate reference guidance) unless noted.
P=~/ComfyUI/venv/bin/python; T=~/anima-ref-test.py
AK=animaika_v49_fp16.safetensors; NF=novaFurryAM_v30_fp16.safetensors; NO=novaOrangeAM_v30A_fp16.safetensors
S1="1girl, solo, cowboy shot, sitting, cafe, holding cup, smile, looking at viewer, indoors, window, day"
S2="1girl, solo, full body, walking, city, street, night, rain, holding umbrella, neon lights"
S3="1girl, solo, upper body, beach, ocean, sunset, wind, waving, smile"
F="furry female, anthro, "
OC=v100_ref_oc.png; WOLF=v100_ref_wolf.png
ls ~/ComfyUI/input/$OC ~/ComfyUI/input/$WOLF || exit 1
export ADAPTER=snapref
$P $T sr_ak_s1 $AK $OC "$S1" | tail -1
$P $T sr_ak_s2 $AK $OC "$S2" | tail -1
$P $T sr_ak_s3 $AK $OC "$S3" | tail -1
$P $T sr_no_s1 $NO $OC "$S1" | tail -1
$P $T sr_nf_s1 $NF $WOLF "$F$S1" | tail -1
$P $T sr_nf_s2 $NF $WOLF "$F$S2" | tail -1
$P $T sr_ak_s2_turbo $AK $OC "$S2" 42 turbo | tail -1
$P $T sr_ak_s1_turbo $AK $OC "$S1" 42 turbo | tail -1
$P $T sr_nf_s2_turbo $NF $WOLF "$F$S2" 42 turbo | tail -1
SNAP_STRENGTH=1.5 $P $T sr_ak_s2_str15 $AK $OC "$S2" | tail -1
$P $T sr_ak_s2_rg6 $AK $OC "$S2" 42 rg=6 | tail -1
# Ref Adapter reruns for timing on today's server state (pictures should match 2026-11-06)
export ADAPTER=arc
$P $T arc_ak_s2 $AK $OC "$S2" | tail -1
$P $T arc_ak_s2_turbo $AK $OC "$S2" 42 turbo | tail -1
$P $T arc_nf_s2 $NF $WOLF "$F$S2" | tail -1
echo ALL DONE
