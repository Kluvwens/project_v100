#!/bin/bash
# Frieren H3 V1 LoRA (user's file, 2026-12-05) on the bot's video graph (Pika 6-step, fp8 pruned H3, 864x480 5 s,
# seed 42), via make-workflows H3_EXTRA_LORAS["frieren"] and h3-compare.py KEY:N. Two Frieren prompts and one
# unrelated anime prompt (does it pull every character toward Frieren?): Pika alone vs LoRA 1.0 vs 0.6; then
# reference mode (fox) Pika alone vs LoRA 1.0. Log lines "RESULT ..." (lora_keys_skipped counts "lora key not
# loaded" lines); videos in ComfyUI/output/video/cmp_*, 4-frame sheets in /tmp/cmp_*.png.
P=~/ComfyUI/venv/bin/python; C=~/h3-compare.py
declare -A PR
PR[walk]="Anime style animation. Frieren, the elf mage with long white hair in twin tails, green eyes and a white and gold coat, walks through a sunny flower meadow holding her staff, the wind moving her hair and the flowers. Audio: gentle wind, birdsong, soft orchestral music."
PR[camp]="Anime style animation. Frieren sits by a campfire at night in a dark forest, reading an old grimoire. She looks up and says calmly: \"This spell is useless, but I like it.\" Audio: crackling fire, crickets, her quiet voice."
PR[knight]="Anime style animation. A young knight with short red hair and silver armor runs across a stone bridge in heavy rain, drawing his sword, lightning flashing behind the castle. Audio: rain, thunder, armor clanking, heroic music."
for k in walk camp knight; do
  export PROMPT="${PR[$k]}"
  for v in base frieren:1.0 frieren:0.6; do
    echo "== t2v $k $v"; $P $C $v t2v 2>&1 | tail -1
    t=${v/:/x}; cp /tmp/cmp_${t}_t2v_s42.png /tmp/frieren_${k}_${t}.png
    for f in ~/ComfyUI/output/video/cmp_${t}_t2v_s42_*; do cp "$f" ~/frieren-test/${k}_${t}.${f##*.}; done
  done
done
unset PROMPT
for v in base frieren:1.0; do
  echo "== ref $v"; $P $C $v ref 2>&1 | tail -1
  t=${v/:/x}; cp /tmp/cmp_${t}_ref_s42.png /tmp/frieren_ref_${t}.png
  for f in ~/ComfyUI/output/video/cmp_${t}_ref_s42_*; do cp "$f" ~/frieren-test/ref_${t}.${f##*.}; done
done
cp /tmp/frieren_*.png ~/frieren-test/
echo ALL DONE
