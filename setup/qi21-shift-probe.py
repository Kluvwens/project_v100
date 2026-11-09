# Which part makes Qwen 2.1 edits shift left? One edit of the bookshop picture per setup (same prompt and seed),
# phase-correlation shift of the result against the input. Also measures saved results from earlier tests.
#   ~/ComfyUI/venv/bin/python qi21-shift-probe.py
import importlib.util
import json
import os
import time
import urllib.request

import numpy as np
from PIL import Image

HOME = os.path.expanduser("~")
spec = importlib.util.spec_from_file_location("mw", os.path.join(HOME, "make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)
SRC = os.path.join(HOME, "ComfyUI/input/qi21test/bookshop.png")
PROMPT = "Make the colors slightly warmer. Keep everything else exactly the same."


def shift(a, b):
    a = np.asarray(a.convert("L"), dtype=np.float64)
    b = np.asarray(b.convert("L").resize((a.shape[1], a.shape[0])), dtype=np.float64)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    r = np.fft.fft2((b - b.mean()) * win) * np.conj(np.fft.fft2((a - a.mean()) * win))
    c = np.abs(np.fft.ifft2(r / (np.abs(r) + 1e-9)))
    y, x = np.unravel_index(np.argmax(c), c.shape)
    h, w = c.shape
    return int(x - w if x > w // 2 else x), int(y - h if y > h // 2 else y)


def run(g):
    g = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()}
    req = urllib.request.Request("http://127.0.0.1:8188/prompt", json.dumps({"prompt": g}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    while True:
        time.sleep(1)
        h = json.load(urllib.request.urlopen(f"http://127.0.0.1:8188/history/{pid}"))
        if pid in h:
            im = next(iter(h[pid]["outputs"].values()))["images"][0]
            return os.path.join(HOME, "ComfyUI/output", im["subfolder"], im["filename"])


src = Image.open(SRC).convert("RGB")
print("saved results from earlier tests (vs bookshop):")
for f in ("qi21-edits/sign_text_turbo.png", "qi21-edits/sign_text_pruna6.png", "qi21-edits/full_sign_text.png",
          "qi21-edits/sign_text_basepruna.png", "qi21-edits/sign_text_baseturbo.png",
          "ComfyUI/input/qi21test/chain_official_fp32_1.png"):
    p = os.path.join(HOME, f)
    if os.path.exists(p):
        print(f"  {f}: {shift(src, Image.open(p).convert('RGB'))}", flush=True)

setups = {
    "redqw21 pruna6": dict(unet=mw.QI21_UNET),
    "redqw21 turbo": dict(unet=mw.QI21_UNET, fast="turbo"),
    "redqw21 25 steps no LoRA": dict(unet=mw.QI21_UNET, turbo=False),
    "base pruna6": dict(unet=mw.QI21_BASE),
    "base 25 steps no LoRA": dict(unet=mw.QI21_BASE, turbo=False),
}
print("new single edits (vs bookshop):")
for name, kw in setups.items():
    g = mw.qwen21(edit=1, prompt=PROMPT, **kw)
    g["img1"]["inputs"]["image"] = "qi21test/bookshop.png"
    for n in g.values():
        for key in ("seed", "noise_seed"):
            if key in n["inputs"]:
                n["inputs"][key] = 42
    print(f"  {name}: {shift(src, Image.open(run(g)).convert('RGB'))}", flush=True)
