# Furry Enhancer Qwen2.1 V1.5 (the user's LoRA, 2026-11-07; make-workflows QI21_EXTRA_LORAS["furry"]) on the bot's
# Qwen 2.1 models (base, redqw21 with the split copy, NoctQ), stacked after the bot's few-step LoRAs exactly as the
# bot routes the prompt (qwen21_route: short prompts get turbo + upsampler 0.5). Strength 0 (control) / 0.6 / 1.0,
# seed 42. Results ~/qi21-matrix/furrylora/<case>__<model>__x<strength>.png, times.json, sheet_<case>.jpg
# (rows = models, columns = strengths).
#   ~/ComfyUI/venv/bin/python qi21-furry-lora-test.py [model ...]     (models: base red noctq; default all)
import json
import os
import shutil
import sys

from PIL import Image, ImageDraw

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "qi21-matrix/furrylora")
mx = {}
exec(open(os.path.join(HOME, "qi21-lora-matrix.py")).read().replace("\nmain()\n", "\n"), mx)
mw, run = mx["mw"], mx["run"]
MODELS = {"base": mw.QI21_BASE, "red": mw.QI21_UNET, "noctq": mw.QI21_NOCTQ}
STRENGTHS = [0.0, 0.6, 1.0]
# name: (prompt, edit input from ComfyUI/input/qi21test or None)
CASES = {
    "fox_knight": ("anthro fox knight in silver armor", None),
    "wolf_rain": ("A furry anthro wolf girl with grey fur and blue eyes, wearing a yellow raincoat and red rubber "
                  "boots, standing on a rainy city street at night, neon signs reflected in the puddles. Detailed "
                  "digital illustration.", None),
    "panda_photo": ("Photograph of an anthropomorphic red panda barista making latte art behind a cafe counter, warm "
                    "morning light, shallow depth of field.", None),
    "human_ctrl": ("Close-up portrait photograph of an elderly fisherman with a grey beard and a weathered face, "
                   "wearing a yellow raincoat on a harbor pier in soft overcast light.", None),
    "edit_fox": ("Turn the person in the first image into an anthro fox with orange fur. Keep the pose, the clothes "
                 "and the background.", "portrait"),
}

os.makedirs(OUT, exist_ok=True)
tpath = os.path.join(OUT, "times.json")
times = json.load(open(tpath)) if os.path.exists(tpath) else {}
for model in sys.argv[1:] or MODELS:
    for case, (prompt, src) in CASES.items():
        for x in STRENGTHS:
            name = f"{case}__{model}__x{x:g}"
            if os.path.exists(os.path.join(OUT, name + ".png")):
                continue
            text, fast, _ = mw.qwen21_route(prompt, edit=bool(src))
            g = mw.qwen21(MODELS[model], edit=1 if src else 0, prompt=text, fast=fast, extra=("furry", x))
            if src:
                g["img1"]["inputs"]["image"] = f"qi21test/{src}.png"
            g["noise"]["inputs"]["noise_seed"] = 42
            path, secs = run(g)
            shutil.copy(path, os.path.join(OUT, name + ".png"))
            times[name] = secs
            json.dump(times, open(tpath, "w"), indent=0)
            print(f"{name}: {secs:.1f}s ({fast})", flush=True)

C = 384
for case in CASES:
    S = Image.new("RGB", (C * len(STRENGTHS), (C + 18) * len(MODELS)), "white")
    d = ImageDraw.Draw(S)
    for r, model in enumerate(MODELS):
        for c, x in enumerate(STRENGTHS):
            p = os.path.join(OUT, f"{case}__{model}__x{x:g}.png")
            if os.path.exists(p):
                im = Image.open(p).convert("RGB")
                im.thumbnail((C, C))
                S.paste(im, (c * C, r * (C + 18) + 18))
            d.text((c * C + 4, r * (C + 18) + 3), f"{case} | {model} | furry {x:g}", fill="black")
    S.save(os.path.join(OUT, f"sheet_{case}.jpg"), quality=85)
print("ALL DONE")
