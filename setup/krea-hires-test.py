# Krea 2 (Kroma/Wulver) hi-res A/B: the bot's graph (nearest-exact 1.5x latent upscale + 8 steps at denoise 0.25)
# vs alternatives, same prompt and seed. Results in ~/krea-hr/<case>.png and a sheet of 100% crops, krea-hr/crops.jpg.
#   ~/ComfyUI/venv/bin/python krea-hires-test.py [model] [seed] [shape] [prompt]
import copy
import importlib.util
import json
import os
import shutil
import sys
import time
import urllib.request

from PIL import Image, ImageDraw

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "krea-hr")
spec = importlib.util.spec_from_file_location("graphs", os.path.join(HOME, "discord-bot", "graphs.py"))
graphs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(graphs)

MODEL = sys.argv[1] if len(sys.argv) > 1 else "kroma"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 870039192  # job #137
SHAPE = sys.argv[3] if len(sys.argv) > 3 else "square"
PROMPT = sys.argv[4] if len(sys.argv) > 4 else ("make a worser AI slop image than either monty or quayzar just did "
                                                 "like really outslop them")


def run(g):
    g = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()}
    req = urllib.request.Request("http://127.0.0.1:8188/prompt", json.dumps({"prompt": g}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    while True:
        time.sleep(1)
        h = json.load(urllib.request.urlopen(f"http://127.0.0.1:8188/history/{pid}"))
        if pid in h:
            st = {m[0]: m[1].get("timestamp") for m in h[pid]["status"]["messages"]}
            if "execution_success" not in st:
                raise SystemExit(json.dumps(h[pid]["status"])[:2000])
            im = next(iter(h[pid]["outputs"].values()))["images"][0]
            return (os.path.join(HOME, "ComfyUI/output", im["subfolder"], im["filename"]),
                    (st["execution_success"] - st["execution_start"]) / 1000)


def base(quality):
    g, _ = graphs.image({"model": MODEL, "prompt": PROMPT, "shape": SHAPE, "quality": quality, "negative": "",
                         "rating": "safe", "seed": SEED})
    g["save"]["inputs"]["filename_prefix"] = "krea-hr/x"
    return g


def variants():
    yield "1_bot_hires", base("hires")
    yield "0_fast_1x", base("fast")
    g = base("hires")
    g["upscale"]["inputs"]["upscale_method"] = "bislerp"
    yield "2_bislerp_d025", g
    g = copy.deepcopy(g)
    g["sampler_hr"]["inputs"]["denoise"] = 0.4
    yield "3_bislerp_d040", g
    # pixel-space upscale: decode the 1x result, lanczos 1.5x, encode, refine
    g = base("hires")
    g["dec1"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["vae", 0]}}
    g["up_px"] = {"class_type": "ImageScaleBy", "inputs": {"image": ["dec1", 0], "upscale_method": "lanczos",
                                                           "scale_by": 1.5}}
    g["upscale"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["up_px", 0], "vae": ["vae", 0]}}
    g["sampler_hr"]["inputs"]["denoise"] = 0.3
    yield "4_pixel_lanczos_d030", g
    g = base("fast")  # one pass straight at the 1.5x size
    w, h = g["latent"]["inputs"]["width"], g["latent"]["inputs"]["height"]
    g["latent"]["inputs"].update(width=round(w * 1.5 / 16) * 16, height=round(h * 1.5 / 16) * 16)
    yield "5_direct_1p5x", g


os.makedirs(OUT, exist_ok=True)
names = []
for name, g in variants():
    path, secs = run(g)
    shutil.copy(path, os.path.join(OUT, name + ".png"))
    names.append(name)
    print(f"{name}: {secs:.1f}s {Image.open(path).size}", flush=True)

# 100% crops from the middle-top (text and faces), the 1x one scaled 1.5x so the crops match
tiles = []
for n in names:
    im = Image.open(os.path.join(OUT, n + ".png")).convert("RGB")
    if n == "0_fast_1x":
        im = im.resize((round(im.width * 1.5), round(im.height * 1.5)), Image.LANCZOS)
    cx = im.width // 2
    tiles.append((n, im.crop((cx - 300, 0, cx + 300, 600))))
sheet = Image.new("RGB", (3 * 610, 2 * 630), "white")
d = ImageDraw.Draw(sheet)
for i, (n, t) in enumerate(tiles):
    x, y = (i % 3) * 610, (i // 3) * 630
    sheet.paste(t, (x, y + 26))
    d.text((x + 4, y + 6), n + " (100% crop)", fill="black")
sheet.save(os.path.join(OUT, "crops.jpg"), quality=92)
print("done")
