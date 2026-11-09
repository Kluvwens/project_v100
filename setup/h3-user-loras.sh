#!/bin/bash
# The user's three H3 LoRAs on the bot's video graph (Pika 6-step, fp8 pruned H3, 864x480 5 s, seed 42), 2026-11-07:
# make-workflows H3_EXTRA_LORAS nsfwanime / hmrealism / furry stacked after Pika (h3-compare.py KEY:N).
# Each LoRA gets a prompt in its own style (SFW): Pika alone vs LoRA 1.0 vs 0.6, then reference mode at 1.0 (the
# single file also goes on the ref2va model) against Pika alone. Log lines "RESULT ..." (lora_keys_skipped counts
# "lora key not loaded" lines); videos in ComfyUI/output/video/cmp_*, 4-frame sheets in /tmp/cmp_*.png.
P=~/ComfyUI/venv/bin/python; C=~/h3-compare.py
declare -A PR
PR[nsfwanime]="Anime style animation. A young woman with long pink hair and a white sundress dances happily in a sunlit bedroom, her skirt swirling, curtains moving in the breeze. Audio: upbeat pop music, light footsteps."
PR[hmrealism]="Realistic cinematic look. A woman with long dark hair in a red summer dress walks barefoot along the shoreline at sunset, looking back at the camera and smiling, waves washing over her feet. Audio: waves, wind, seagulls."
PR[furry]="Stylized 3D animation. An anthro fox woman with orange fur, green eyes and a barmaid outfit carries two mugs of beer through a busy medieval tavern, laughing, candlelight flickering. Audio: tavern chatter, lute music, clinking mugs."
for k in nsfwanime hmrealism furry; do
  export PROMPT="${PR[$k]}"
  for v in base $k:1.0 $k:0.6; do
    echo "== t2v $k $v"; $P $C $v t2v 2>&1 | tail -1
    [ "$v" = base ] && cp /tmp/cmp_base_t2v_s42.png /tmp/cmp_base_t2v_s42_$k.png
  done
done
unset PROMPT
echo "== ref base"; $P $C base ref 2>&1 | tail -1
for k in nsfwanime hmrealism furry; do echo "== ref $k"; $P $C $k:1.0 ref 2>&1 | tail -1; done
echo ALL DONE
