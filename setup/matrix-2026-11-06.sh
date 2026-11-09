#!/bin/bash
# Bigger comparison batch, 2026-11-06 (user: more samples). Run detached:
#   setsid nohup ~/matrix-2026-11-06.sh > ~/matrix.log 2>&1 < /dev/null &
# 1. Anima Ref Adapter matrix: 3 characters x 3 scenes x 12 variants
#    adapter (a) / none (n)  x  full 30 steps (f) / turbo 0.6/14 (t)  x  SPEED off (0) / light (1) / strong (2)
#    SPEED light/strong = first 10/15 of 30 steps, or first 5/7 of 14 turbo steps, at half size.
# 2. Plain Anima prompts (no reference): 4 prompts x 6 variants (f0 f1 f2 t0 t1 t2).
# 3. Krea 2 SPEED: Kroma + Wulver x 5 prompts x base/m2/m3.
# Each line in matrix.log is one RESULT JSON. Grouped by model to keep model switches down.
P=~/ComfyUI/venv/bin/python; T=~/anima-ref-test.py; S=~/speed-test.py
AK=animaika_v49_fp16.safetensors; NF=novaFurryAM_v30_fp16.safetensors; NO=novaOrangeAM_v30A_fp16.safetensors
RD=rdbtAnima_v30BaseSma_fp16.safetensors

cp ~/ComfyUI/output/animaref/ref_boy_00001_.png ~/ComfyUI/input/v100_ref_boy.png

# case TAG UNET REFIMG SEED "SCENE"
case_run() {
  local tag=$1 unet=$2 ref=$3 seed=$4 scene=$5
  for a in a n; do
    local r=$ref; [[ $a == n ]] && r=none
    $P $T m_${tag}_${a}f0 $unet $r "$scene" $seed | tail -1
    $P $T m_${tag}_${a}f1 $unet $r "$scene" $seed speed=10 | tail -1
    $P $T m_${tag}_${a}f2 $unet $r "$scene" $seed speed=15 | tail -1
    $P $T m_${tag}_${a}t0 $unet $r "$scene" $seed turbo | tail -1
    $P $T m_${tag}_${a}t1 $unet $r "$scene" $seed turbo speed=5 | tail -1
    $P $T m_${tag}_${a}t2 $unet $r "$scene" $seed turbo speed=7 | tail -1
  done
}
# plain TAG UNET SEED "FULL PROMPT"
plain_run() {
  local tag=$1 unet=$2 seed=$3 prompt=$4
  $P $T p_${tag}_nf0 $unet none "$prompt" $seed | tail -1
  $P $T p_${tag}_nf1 $unet none "$prompt" $seed speed=10 | tail -1
  $P $T p_${tag}_nf2 $unet none "$prompt" $seed speed=15 | tail -1
  $P $T p_${tag}_nt0 $unet none "$prompt" $seed turbo | tail -1
  $P $T p_${tag}_nt1 $unet none "$prompt" $seed turbo speed=5 | tail -1
  $P $T p_${tag}_nt2 $unet none "$prompt" $seed turbo speed=7 | tail -1
}

Q="masterpiece, best quality, score_7, safe,"
# --- animaika: the silver-haired officer + a plain prompt
case_run oc_library $AK v100_ref_oc.png 101 "1girl, solo, upper body, reading, holding book, library, bookshelf, indoors, sunlight"
case_run oc_forest  $AK v100_ref_oc.png 102 "1girl, solo, full body, running, forest, autumn leaves, from side, wind"
case_run oc_night   $AK v100_ref_oc.png 103 "1girl, solo, portrait, close-up, looking up, night sky, stars, smile"
plain_run witch $AK 301 "$Q 1girl, solo, witch, purple robe, pointy hat, flying on broom, over a city at night, full moon, stars"
# --- novaOrange: the boy with glasses + a plain landscape
case_run boy_cafe   $NO v100_ref_boy.png 104 "1boy, solo, cowboy shot, sitting, cafe, holding cup, smile, looking at viewer, indoors, window, day"
case_run boy_rain   $NO v100_ref_boy.png 105 "1boy, solo, full body, walking, city, street, night, rain, holding umbrella, neon lights"
case_run boy_forest $NO v100_ref_boy.png 106 "1boy, solo, full body, running, forest, autumn leaves, from side, wind"
export WIDTH=1216 HEIGHT=832
plain_run shrine $NO 302 "$Q no humans, scenery, japanese shrine on a mountain, cherry blossoms, stone stairs, morning fog, detailed background"
unset WIDTH HEIGHT
# --- novaFurry: the wolf + a plain anthro prompt
F="furry female, anthro,"
case_run wolf_library $NF v100_ref_wolf.png 107 "$F 1girl, solo, upper body, reading, holding book, library, bookshelf, indoors, sunlight"
case_run wolf_beach   $NF v100_ref_wolf.png 108 "$F 1girl, solo, upper body, beach, ocean, sunset, wind, waving, smile"
case_run wolf_night   $NF v100_ref_wolf.png 109 "$F 1girl, solo, portrait, close-up, looking up, night sky, stars, smile"
plain_run chef $NF 303 "$Q 1boy, solo, furry male, anthro, red panda, chef uniform, cooking in a busy restaurant kitchen, steam, warm lighting"
# --- rdbt: a plain two-character scene
export WIDTH=1216 HEIGHT=832
plain_run train $RD 304 "$Q 2girls, sitting on a train, window, sunset, chatting, school uniform, warm light"
unset WIDTH HEIGHT

# --- Krea 2 SPEED
declare -A KP=(
  [fisherman]="A close-up portrait photograph of an elderly fisherman with a weathered face and a grey knit cap, soft overcast light, harbor in the background, shallow depth of field."
  [valley]="A wide landscape painting of a misty mountain valley at dawn, a winding river, pine forests, a small wooden cabin with smoke rising from the chimney."
  [bakery]="A cozy bakery storefront at night with a hand-painted wooden sign that reads \"SUNRISE BAKERY\", warm light in the windows, rain on the street."
  [leopard]="sfw, An anthropomorphic snow leopard woman mechanic in grease-stained overalls, holding a wrench, standing in a cluttered garage workshop, cinematic lighting."
  [alchemist]="A detailed fantasy alchemist's desk covered in glass potion bottles, open spellbooks, candles and brass instruments, warm candlelight, digital painting."
)
for m in kroma wulver; do
  seed=201
  for k in fisherman valley bakery leopard alchemist; do
    for v in base m2 m3; do PROMPT="${KP[$k]}" TAG=$k $P $S $m $v $seed | tail -1; done
    seed=$((seed + 1))
  done
done
echo ALL DONE
