# Chained-edit drift: edit a picture, edit the result, ... (what friends do with the bot's Edit this button) and
# measure how far the content moves per step with phase correlation, separately in the left and right halves
# (equal shifts = a sideways move, different = a zoom). Variants: the bot's graph (edit resolution 1024) and
# resolution 0 (keep the picture's own size). Results ~/qi21-drift/<variant>_<pic>_<step>.png and drift.jpg.
#   ~/ComfyUI/venv/bin/python qi21-drift-test.py [steps]
import importlib.util
import json
import os
import shutil
import sys
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "qi21-drift")
IN = os.path.join(HOME, "ComfyUI/input")
spec = importlib.util.spec_from_file_location("mw", os.path.join(HOME, "make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
PICS = {"portrait": "qi21test/portrait.png", "bookshop": "qi21test/bookshop.png"}
PROMPTS = ["Make the colors slightly warmer. Keep everything else exactly the same.",
           "Add a small potted plant somewhere in the background. Keep everything else exactly the same.",
           "Make the lighting a little softer. Keep everything else exactly the same."]
VARIANTS = {"res1024": 1024, "res0": 0}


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


def shift(a, b):
    """(dx, dy) that moves a onto b, by phase correlation on grayscale (positive dx = content moved right)."""
    a = np.asarray(a.convert("L"), dtype=np.float64)
    b = np.asarray(b.convert("L"), dtype=np.float64)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    c = np.abs(np.fft.ifft2(r / (np.abs(r) + 1e-9)))
    y, x = np.unravel_index(np.argmax(c), c.shape)
    h, w = c.shape
    return (x - w if x > w // 2 else x), (y - h if y > h // 2 else y)


os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(IN, "qi21drift"), exist_ok=True)
rows = []
for vname, res in VARIANTS.items():
    for pname, src in PICS.items():
        cur, frames = src, [Image.open(os.path.join(IN, src)).convert("RGB")]
        total = [0, 0]
        for step in range(1, STEPS + 1):
            g = mw.qwen21(edit=1, prompt=PROMPTS[(step - 1) % len(PROMPTS)])
            g["img1"]["inputs"]["image"] = cur
            g["cond"]["inputs"]["resolution"] = res
            g["noise"]["inputs"]["noise_seed"] = 42 + step
            out = run(g)
            name = f"{vname}_{pname}_{step}"
            shutil.copy(out, os.path.join(OUT, name + ".png"))
            shutil.copy(out, os.path.join(IN, "qi21drift", name + ".png"))
            cur = f"qi21drift/{name}.png"
            prev, new = frames[-1], Image.open(out).convert("RGB")
            if new.size != prev.size:
                print(f"{name}: size changed {prev.size} -> {new.size}", flush=True)
                new_cmp = new.resize(prev.size, Image.LANCZOS)
            else:
                new_cmp = new
            w, h = prev.size
            left = shift(prev.crop((0, 0, w // 2, h)), new_cmp.crop((0, 0, w // 2, h)))
            right = shift(prev.crop((w // 2, 0, w, h)), new_cmp.crop((w // 2, 0, w, h)))
            whole = shift(prev, new_cmp)
            total = [total[0] + whole[0], total[1] + whole[1]]
            frames.append(new)
            print(f"{name}: {new.size} shift whole {whole} left half {left} right half {right} | total {tuple(total)}",
                  flush=True)
        rows.append((f"{vname} {pname}: total shift {tuple(total)} px after {STEPS} edits", frames))

H = 300
sheet = Image.new("RGB", (max(sum(round(f.width * H / f.height) + 6 for f in fr) for _, fr in rows), len(rows) * (H + 28)),
                  "white")
d = ImageDraw.Draw(sheet)
for r, (label, frames) in enumerate(rows):
    d.text((4, r * (H + 28) + 6), label, fill="black")
    x = 0
    for f in frames:
        t = f.resize((round(f.width * H / f.height), H))
        sheet.paste(t, (x, r * (H + 28) + 24))
        x += t.width + 6
sheet.save(os.path.join(OUT, "drift.jpg"), quality=90)
print("done")
