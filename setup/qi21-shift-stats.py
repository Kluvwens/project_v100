# How often do Qwen 2.1 edits shift, and does it depend on the model, LoRA or picture? One edit per seed per setup,
# phase-correlation shift vs the input (see qi21-shift-probe.py). "flip" uses the mirrored bookshop: if that also
# moves left, the bias is in the model/code, not the picture's content.
#   [SEEDS=8] ~/ComfyUI/venv/bin/python qi21-shift-stats.py [setup ...]
import importlib.util
import os
import sys

from PIL import Image, ImageOps

HOME = os.path.expanduser("~")
src_code = open(os.path.join(HOME, "qi21-shift-probe.py")).read().split("src = Image.open(SRC)")[0]
ns = {}
exec(src_code, ns)
shift, run, mw = ns["shift"], ns["run"], ns["mw"]
IN = os.path.join(HOME, "ComfyUI/input")
flip = os.path.join(IN, "qi21test/bookshop_flip.png")
if not os.path.exists(flip):
    ImageOps.mirror(Image.open(os.path.join(IN, "qi21test/bookshop.png"))).save(flip)

SETUPS = {
    "redqw21_pruna6": (dict(unet=mw.QI21_UNET), "qi21test/bookshop.png"),
    "redqw21_25steps": (dict(unet=mw.QI21_UNET, turbo=False), "qi21test/bookshop.png"),
    "base_pruna6": (dict(unet=mw.QI21_BASE), "qi21test/bookshop.png"),
    "base_25steps": (dict(unet=mw.QI21_BASE, turbo=False), "qi21test/bookshop.png"),
    "redqw21_pruna6_flip": (dict(unet=mw.QI21_UNET), "qi21test/bookshop_flip.png"),
    "redqw21_pruna6_portrait": (dict(unet=mw.QI21_UNET), "qi21test/portrait.png"),
}
SEEDS = range(1, int(os.environ.get("SEEDS", 8)) + 1)
PROMPT = "Make the colors slightly warmer. Keep everything else exactly the same."

for name in sys.argv[1:] or SETUPS:
    kw, pic = SETUPS[name]
    ref = Image.open(os.path.join(IN, pic)).convert("RGB")
    shifts = []
    for seed in SEEDS:
        g = mw.qwen21(edit=1, prompt=PROMPT, **kw)
        g["img1"]["inputs"]["image"] = pic
        for n in g.values():
            for key in ("seed", "noise_seed"):
                if key in n["inputs"]:
                    n["inputs"][key] = seed
        shifts.append(shift(ref, Image.open(run(g)).convert("RGB")))
    moved = [s for s in shifts if abs(s[0]) > 8 or abs(s[1]) > 8]
    print(f"{name}: {len(moved)}/{len(shifts)} shifted | {shifts}", flush=True)
