# Tests for make-workflows.qwen21_route (short-prompt upsampler LoRA, transparency wording): the same prompt with
# plain Pruna vs the upsampled one around the 15-word cut-off, upsampled at hi-res, and routed transparency for
# text-to-image and edits. Results in ~/qi21-edits/route_*.png, sheets route_N.jpg (transparent ones on a checkerboard).
#   [ONLY_RGBA=1] ~/ComfyUI/venv/bin/python qi21-route-test.py
import importlib.util
import json
import os
import shutil
import time
import urllib.request

from PIL import Image, ImageDraw

HOME = os.path.expanduser("~")
R = os.path.join(HOME, "qi21-edits")
spec = importlib.util.spec_from_file_location("mw", os.path.join(HOME, "make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

BOUNDARY = [  # (name, prompt): 6 to 22 words
    ("style6", "anime girl with blue hair, watercolor"),
    ("knight10", "a knight in silver armor standing in a misty forest"),
    ("cabin13", "a small wooden cabin by a frozen lake under the green northern lights at night"),
    ("market15", "a busy night market in Taipei with steaming food stalls, paper lanterns and crowds of people"),
    ("robot18", "a rusty old robot sitting alone on a park bench feeding pigeons, autumn leaves on the ground, "
                "soft morning light"),
    ("kitchen22", "a cozy farmhouse kitchen with copper pots hanging above a wooden table, fresh bread and flowers "
                  "on the table, sunlight streaming through a small window"),
]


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
            im = next(iter(h[pid]["outputs"].values()))["images"][0]
            return (os.path.join(HOME, "ComfyUI/output", im["subfolder"], im["filename"]),
                    (st["execution_success"] - st["execution_start"]) / 1000)


def job(name, prompt, fast, edit=None, size=1024):
    g = mw.qwen21(edit=1 if edit else 0, prompt=prompt, fast=fast)
    if edit:
        g["img1"]["inputs"]["image"] = edit
    else:
        g["latent"]["inputs"].update(width=size, height=size)
    g["noise"]["inputs"]["noise_seed"] = 42
    path, secs = run(g)
    shutil.copy(path, os.path.join(R, f"route_{name}.png"))
    print(f"{name}: {secs:.1f}s ({fast}, {len(prompt.split())} words)", flush=True)


def checker(w, h, n=32):
    c = Image.new("RGB", (w, h), (235, 235, 235))
    d = ImageDraw.Draw(c)
    for y in range(0, h, n):
        for x in range(0, w, n):
            if (x // n + y // n) % 2:
                d.rectangle((x, y, x + n - 1, y + n - 1), fill=(190, 190, 190))
    return c


rows = []
ONLY_RGBA = os.environ.get("ONLY_RGBA") == "1"  # just the routed transparency cases
for name, prompt in ([] if ONLY_RGBA else BOUNDARY):
    for fast in ("pruna6", "pruna6up"):
        job(f"{name}_{fast}", prompt, fast)
    routed = mw.qwen21_route(prompt)[1]
    rows.append((f"{name} ({len(prompt.split())} words; route picks {routed}): {prompt}",
                 [f"route_{name}_pruna6", f"route_{name}_pruna6up"]))
for name in ([] if ONLY_RGBA else ("short_dragon", "short_city")):  # upsampled at the bot's hi-res size
    prompt = {"short_dragon": "a dragon", "short_city": "cyberpunk city at night"}[name]
    job(f"hr_{name}", prompt, "pruna6up", size=1536)
    rows.append((f"hi-res 1536 upsampled: {prompt}", [f"route_hr_{name}"]))
for name, raw, edit in (("rgba_cat", "a cute cartoon cat sticker", None),
                        ("rgba_rocket", "a rocket ship logo with no background", None),
                        ("rgba_rmbg", "remove the background", "qi21test/portrait.png"),
                        ("rgba_rmbg2", "make the background transparent, keep the bag", "qi21test/coffee.png")):
    prompt, fast, notes = mw.qwen21_route(raw, edit=bool(edit))
    job(name, prompt, fast, edit=edit)
    rows.append((f"routed '{raw}' -> {fast}, notes {notes}", [f"route_{name}"]))

H, sheets = 400, []
for i in range(0, len(rows), 4):
    chunk = rows[i:i + 4]
    tiles = []
    for label, files in chunk:
        ims = []
        for f in files:
            im = Image.open(os.path.join(R, f + ".png")).convert("RGBA")
            im = im.resize((round(im.width * H / im.height), H), Image.LANCZOS)
            bg = checker(*im.size).convert("RGBA")
            bg.alpha_composite(im)
            ims.append(bg.convert("RGB"))
        tiles.append((label, ims))
    sheet = Image.new("RGB", (max(sum(im.width + 10 for im in ims) for _, ims in tiles), len(tiles) * (H + 30)),
                      "white")
    d = ImageDraw.Draw(sheet)
    for r, (label, ims) in enumerate(tiles):
        d.text((4, r * (H + 30) + 6), label[:170], fill="black")
        x = 0
        for im in ims:
            sheet.paste(im, (x, r * (H + 30) + 26))
            x += im.width + 10
    sheet.save(os.path.join(R, f"route_{i // 4 + 1}.jpg"), quality=90)
print("sheets done")
