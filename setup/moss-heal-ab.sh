#!/bin/bash
# MOSS-Image-heal A/B, 2026-11-07 (KBlueLeaf/MOSS-Image-heal fp16: Base finetuned on ~1M danbooru posts so the
# residual stream stays far under the fp16 max). Against the bot's two MOSS setups, 1024x1024, seed 42:
#   sft4      MOSS SFT + akhaliq 4-step v2.0 LoRA, 4 steps CFG 1   (bot "moss")
#   krom8     Kromoss + DMD2 8-step LoRA, 8 steps CFG 1            (bot "kromoss")
#   heal      heal, card recipe: 16 steps euler CFG 3, card negative, no SLG
#   heal4     heal + the SFT 4-step LoRA (trained on SFT; does it carry over?)
#   heal8     heal + the Kromoss DMD2 8-step LoRA
# Outputs ComfyUI/output/mossheal/<cfg>_<prompt>_*.png, log lines "RESULT ..." from moss-test.py output.
P=~/ComfyUI/venv/bin/python; T=~/moss-test.py
SFT=moss_image_sft_fp16.safetensors; KR=kromoss_fp16.safetensors; HL=moss_image_heal_fp16.safetensors
NEG="worst quality, low quality, bad quality, old, lowres, blurry, cropped, jpeg artifacts, watermark, signature, bad anatomy, bad hands, extra digits, fewer digits, nsfw, explicit"
declare -A PR
PR[shop]='A cozy bookshop on a rainy evening, warm lamplight spilling through a fogged front window onto the wet cobblestone street. A tabby cat sleeps on a stack of old books in the display, and a hand-painted sign above the door reads "MOSS & PAGES". Cinematic photograph, shallow depth of field.'
PR[anime]='1girl, solo, silver hair, long braid, red eyes, black military coat, red scarf, white gloves, standing on a snowy train platform at night, falling snow, warm station lights, looking at viewer. An anime illustration of a young woman waiting for a train in the snow.'
PR[fox]='furry female, anthro, fox girl, orange fur, green eyes, barmaid outfit, carrying two mugs of beer in a busy medieval tavern, wooden beams, candlelight, smiling. A detailed fantasy illustration of an anthro fox barmaid.'
PR[photo]='Close-up portrait photograph of an elderly fisherman with a grey beard and a weathered face, wearing a yellow raincoat, standing on a harbor pier in soft overcast light, boats blurred in the background.'
run() { # cfg-tag prompt-key args...
  local c=$1 k=$2; shift 2
  echo "== $c $k"; $P $T --prompt "${PR[$k]}" --prefix "mossheal/${c}_$k" "$@" 2>&1 | grep -E "^MOSS test|status:|HTTP|exception_message" | tr '\n' ' '; echo
}
for k in shop anime fox photo; do run sft4 $k --model $SFT --lora moss_image_sft_4step_v2.0.safetensors --steps 4; done
for k in shop anime fox photo; do run krom8 $k --model $KR --lora; done
for k in shop anime fox photo; do run heal $k --model $HL --steps 16 --cfg 3 --sampler euler --no-slg --neg "$NEG"; done
for k in shop anime fox photo; do run heal4 $k --model $HL --lora moss_image_sft_4step_v2.0.safetensors --steps 4; done
for k in shop anime fox photo; do run heal8 $k --model $HL --lora; done
echo ALL DONE
