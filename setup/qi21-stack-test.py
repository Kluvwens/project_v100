# Turbo + the Pruna upsampled LoRA stacked at low strength (make-workflows "turbo+upN"), 2026-11-01: does it keep
# turbo's clean look and borrow the upsampler's prompt following on short prompts? Short prompts, both models,
# 2 seeds; columns turbo | turbo+up0.3 | turbo+up0.5 | Pruna upsampled. Reuses matching qi21-lora-matrix.py and
# qi21-furry-test.py results. Output ~/qi21-matrix/stack/<case>__s<seed>__<model>__<fast>.png + sheet_<model>.jpg.
#   [QUICK=1] ~/ComfyUI/venv/bin/python qi21-stack-test.py     (QUICK: 3 prompts, redqw21, seed 42)
import os
import shutil

from PIL import Image, ImageDraw

HOME = os.path.expanduser("~")
M = os.path.join(HOME, "qi21-matrix")
OUT = os.path.join(M, "stack")
mx = {}
exec(open(os.path.join(HOME, "qi21-lora-matrix.py")).read().replace("\nmain()\n", "\n"), mx)
mw, run, MODELS = mx["mw"], mx["run"], mx["MODELS"]

PROMPTS = {"short_kill": "computer kill this man", "short_dragon": "a dragon", "short_city": "cyberpunk city at night",
           "short_oldman": "old fisherman portrait",
           "short_catgirl": "furry anthro catgirl in a witch costume, halloween",
           "fox_knight": "anthro fox knight in silver armor"}
SEEDS = [42, 7]
if os.environ.get("QUICK") == "1":  # 3 prompts, redqw21, seed 42
    PROMPTS = {k: PROMPTS[k] for k in ("short_kill", "short_dragon", "short_catgirl")}
    MODELS, SEEDS = {"red": MODELS["red"]}, [42]
FASTS = ["turbo", "turbo+up0.3", "turbo+up0.5", "pruna6up"]
LABEL = {"turbo": "turbo", "turbo+up0.3": "turbo + upsampler 0.3", "turbo+up0.5": "turbo + upsampler 0.5",
         "pruna6up": "Pruna upsampled (old)"}

os.makedirs(OUT, exist_ok=True)
for model in MODELS:
    for case, prompt in PROMPTS.items():
        for seed in SEEDS:
            for fast in FASTS:
                dst = os.path.join(OUT, f"{case}__s{seed}__{model}__{fast}.png")
                old = os.path.join(M, f"{case}__s{seed}__{model}__{fast}.png")
                if os.path.exists(dst):
                    continue
                if os.path.exists(old):
                    shutil.copy(old, dst)
                    continue
                g = mw.qwen21(MODELS[model], prompt=prompt, fast=fast)
                g["noise"]["inputs"]["noise_seed"] = seed
                path, secs = run(g)
                shutil.copy(path, dst)
                print(f"{os.path.basename(dst)}: {secs:.1f}s", flush=True)

    C = 300
    rows = [(c, s) for c in PROMPTS for s in SEEDS]
    S = Image.new("RGB", (C * 4, 20 + (C + 16) * len(rows)), "white")
    d = ImageDraw.Draw(S)
    for j, fast in enumerate(FASTS):
        d.text((j * C + 4, 4), f"{model} | {LABEL[fast]}", fill="black")
    for r, (case, seed) in enumerate(rows):
        y = 20 + r * (C + 16)
        d.text((4, y + 2), f"{PROMPTS[case]} | s{seed}", fill="red")
        for j, fast in enumerate(FASTS):
            im = Image.open(os.path.join(OUT, f"{case}__s{seed}__{model}__{fast}.png")).convert("RGB")
            S.paste(im.resize((C, C)), (j * C, y + 16))
    S.save(os.path.join(OUT, f"sheet_{model}.jpg"), quality=86)
