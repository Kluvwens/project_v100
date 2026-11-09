# Does the Pruna upsampled LoRA drop "furry/anthro" on short prompts? (2026-11-01: in the LoRA matrix it turned an
# anthro catgirl into a human with a cat tail on redqw21.) Short furry prompts, redqw21, plain vs upsampled, 2 seeds.
# Results ~/qi21-matrix/furry/<case>__s<seed>__<lora>.png and sheet.jpg (rows = prompt+seed, columns = LoRA).
#   ~/ComfyUI/venv/bin/python qi21-furry-test.py
import os
import shutil

from PIL import Image, ImageDraw

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "qi21-matrix/furry")
mx = {}
exec(open(os.path.join(HOME, "qi21-lora-matrix.py")).read().replace("\nmain()\n", "\n"), mx)
mw, run = mx["mw"], mx["run"]

PROMPTS = {
    "fox_knight": "anthro fox knight in silver armor",
    "wolf_beach": "furry wolf girl at the beach",
    "rabbit_chef": "anthro rabbit chef cooking in a kitchen",
    "catboy": "cute catboy reading a book",
    "kemono": "kemono dragon girl, anime style",
    "fursona": "my fursona, a red panda barista",
}
SEEDS, LORAS = [42, 7], ["pruna6", "pruna6up"]

os.makedirs(OUT, exist_ok=True)
for case, prompt in PROMPTS.items():
    for seed in SEEDS:
        for lora in LORAS:
            name = f"{case}__s{seed}__{lora}"
            if os.path.exists(os.path.join(OUT, name + ".png")):
                continue
            g = mw.qwen21(mw.QI21_UNET, prompt=prompt, fast=lora)
            g["noise"]["inputs"]["noise_seed"] = seed
            path, secs = run(g)
            shutil.copy(path, os.path.join(OUT, name + ".png"))
            print(f"{name}: {secs:.1f}s", flush=True)

C = 360  # two prompt+seed pairs per row: plain | upsampled | plain | upsampled
pairs = [(c, s) for c in PROMPTS for s in SEEDS]
S = Image.new("RGB", (C * 4, (C + 18) * (len(pairs) // 2)), "white")
d = ImageDraw.Draw(S)
for i, (case, seed) in enumerate(pairs):
    x0, y = (i % 2) * 2 * C, (i // 2) * (C + 18)
    for j, lora in enumerate(LORAS):
        im = Image.open(os.path.join(OUT, f"{case}__s{seed}__{lora}.png")).convert("RGB").resize((C, C))
        S.paste(im, (x0 + j * C, y + 18))
        d.text((x0 + j * C + 4, y + 3), f"{PROMPTS[case][:38]} | s{seed} | {lora}", fill="black")
S.save(os.path.join(OUT, "sheet.jpg"), quality=85)
