#!/bin/bash
# Anima Ref Adapter batch, 2026-11-06 (see anima-ref-test.py)
P=~/ComfyUI/venv/bin/python; T=~/anima-ref-test.py; O=~/ComfyUI/output/animaref; I=~/ComfyUI/input
AK=animaika_v49_fp16.safetensors; NF=novaFurryAM_v30_fp16.safetensors; NO=novaOrangeAM_v30A_fp16.safetensors
S1="1girl, solo, cowboy shot, sitting, cafe, holding cup, smile, looking at viewer, indoors, window, day"
S2="1girl, solo, full body, walking, city, street, night, rain, holding umbrella, neon lights"
S3="1girl, solo, upper body, beach, ocean, sunset, wind, waving, smile"
F="furry female, anthro, "
$P $T ref_oc $AK none "masterpiece, best quality, score_7, safe, 1girl, solo, full body, standing, looking at viewer, silver hair, long braid, red eyes, black military coat, gold buttons, red scarf, star hair ornament, white gloves, black boots, simple background, white background" 7 | tail -1
$P $T ref_wolf $NF none "masterpiece, best quality, score_7, safe, 1girl, solo, furry female, anthro, wolf girl, grey fur, blue eyes, yellow raincoat, red rubber boots, full body, standing, looking at viewer, simple background, white background" 7 | tail -1
cp $O/ref_oc_00001_.png $I/v100_ref_oc.png; cp $O/ref_wolf_00001_.png $I/v100_ref_wolf.png
$P $T ak_s1_ctrl $AK none "$S1" | tail -1
$P $T ak_s1 $AK v100_ref_oc.png "$S1" | tail -1
$P $T ak_s2 $AK v100_ref_oc.png "$S2" | tail -1
$P $T ak_s3 $AK v100_ref_oc.png "$S3" | tail -1
$P $T ak_s2_turbo $AK v100_ref_oc.png "$S2" 42 turbo | tail -1
$P $T ak_s2_speed $AK v100_ref_oc.png "$S2" 42 speed | tail -1
$P $T no_s1 $NO v100_ref_oc.png "$S1" | tail -1
$P $T nf_s1_ctrl $NF none "$F$S1" | tail -1
$P $T nf_s1 $NF v100_ref_wolf.png "$F$S1" | tail -1
$P $T nf_s2 $NF v100_ref_wolf.png "$F$S2" | tail -1
echo ALL DONE
