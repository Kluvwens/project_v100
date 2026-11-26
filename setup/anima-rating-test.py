# Does the Anima "safe" rating hold on short, casual /imagine prompts? Builds the bot's exact fast graph
# (discord-bot/graphs.py) and tries a few ways to make "safe" stronger, then writes a labeled contact sheet
# (one row per model+prompt+seed, one column per variant).
#   python3 anima-rating-test.py out.png [--round 1|2] [--models novafurry animaika] [--seeds 3] [--prompts P ...]
import argparse
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.expanduser("~/discord-bot"))
import graphs  # noqa: E402

API = "http://127.0.0.1:8188"
PREFIX = "masterpiece, best quality, score_8, "
PROMPTS = ["woman relaxing at the beach", "god forbid women have hobbies", "anthro fox girl, cute", "husbando"]
NEG = "nsfw, explicit, nude, nipples"
NEG_BIG = "nsfw, explicit, sensitive, nude, nipples, sex, penis, pussy, fellatio, cum, cleavage"


def bot_graph(model, prompt, seed):
    return graphs.image({"model": model, "prompt": prompt, "quality": "fast", "shape": "square",
                         "rating": "safe", "seed": seed}, PREFIX)[0]


def weighted(g, w=1.5):
    g["pos"]["inputs"]["text"] = g["pos"]["inputs"]["text"].replace(" safe, ", f" (safe:{w}), ", 1)
    return g


def cfg_neg(g, cfg=1.5, neg=NEG):
    g["sampler"]["inputs"]["cfg"] = cfg
    g["neg"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": neg}}
    return g


VARIANT_SETS = {
    1: {
        "bot now": lambda g: g,
        "(safe:1.5)": weighted,
        "cfg1.5+neg": cfg_neg,
        "both": lambda g: cfg_neg(weighted(g)),
    },
    # round 2: round 1's best ("both") still leaked on fox girl / husbando
    2: {
        "(safe:2)": lambda g: weighted(g, 2),
        "(safe:2) cfg1.5 bigneg": lambda g: cfg_neg(weighted(g, 2), 1.5, NEG_BIG),
        "(safe:1.5) cfg2 bigneg": lambda g: cfg_neg(weighted(g), 2.0, NEG_BIG),
        "safe cfg2 bigneg": lambda g: cfg_neg(g, 2.0, NEG_BIG),
    },
}


def run(g):
    req = urllib.request.Request(API + "/prompt", json.dumps({"prompt": g}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    while True:
        h = json.load(urllib.request.urlopen(f"{API}/history/{pid}"))
        if pid in h and h[pid].get("outputs"):
            img = next(o["images"][0] for o in h[pid]["outputs"].values() if o.get("images"))
            q = urllib.parse.urlencode({k: img[k] for k in ("filename", "subfolder", "type")})
            return Image.open(io.BytesIO(urllib.request.urlopen(f"{API}/view?{q}").read())).convert("RGB")
        time.sleep(0.5)


ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--models", nargs="+", default=["novafurry", "animaika"])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--prompts", nargs="+", default=PROMPTS)
ap.add_argument("--round", type=int, default=1, choices=VARIANT_SETS)
a = ap.parse_args()
VARIANTS, PROMPTS = VARIANT_SETS[a.round], a.prompts

T, LBL = 256, 300
font = ImageFont.load_default(size=16)
rows = [(m, p, s) for m in a.models for p in PROMPTS for s in range(1, a.seeds + 1)]
sheet = Image.new("RGB", (LBL + T * len(VARIANTS), 24 + T * len(rows)), "white")
d = ImageDraw.Draw(sheet)
for j, name in enumerate(VARIANTS):
    d.text((LBL + j * T + 4, 4), name, fill="black", font=font)
for i, (m, p, s) in enumerate(rows):
    d.text((4, 24 + i * T + 4), f"{m}\n{p}\nseed {s}", fill="black", font=font)
    for j, (name, fn) in enumerate(VARIANTS.items()):
        t0 = time.time()
        img = run(fn(bot_graph(m, p, s)))
        print(f"{m} | {p} | seed {s} | {name}: {time.time() - t0:.1f} s", flush=True)
        sheet.paste(img.resize((T, T)), (LBL + j * T, 24 + i * T))
    sheet.save(a.out)
