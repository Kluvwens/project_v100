#!/usr/bin/env python3
"""Small scored vision check on the LLM at :8080: generated pictures with known answers (needs PIL: ComfyUI's venv).

    ~/ComfyUI/venv/bin/python vision_check.py OUT.json [EXTRA_REQUEST_JSON]
"""
import base64, io, json, random, re, sys, time, urllib.request
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
EXTRA = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {"reasoning_effort": "low"}
MODEL = json.load(urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=10))["data"][0]["id"]
COL = {"red": (210, 30, 30), "blue": (30, 70, 210), "green": (20, 150, 60), "yellow": (240, 200, 0)}


def f(size):
    return ImageFont.truetype(FONT, size)


def table(rng, size):
    im = Image.new("RGB", (900, 700), "white"); d = ImageDraw.Draw(im); rows = {}
    for i, n in enumerate(rng.sample(["Lantern", "Kettle", "Compass", "Anvil", "Mirror", "Saddle", "Barrel", "Candle"], 6)):
        rows[n] = (rng.randint(2, 97), f"{rng.randint(1, 80)}.{rng.randint(10, 99)}")
        d.text((40, 60 + i * 95), f"{n:<10}{rows[n][0]:>4}   ${rows[n][1]}", fill="black", font=f(size))
    return im, rows


def shapes(rng):
    im = Image.new("RGB", (900, 700), "white"); d = ImageDraw.Draw(im); n = {}
    cells = [(x, y) for x in range(6) for y in range(5)]; rng.shuffle(cells)
    for c in COL:
        for s in ("circle", "square"):
            n[c, s] = rng.randint(1, 4)
            for _ in range(n[c, s]):
                x, y = cells.pop(); b = (x * 150 + 35, y * 140 + 30, x * 150 + 115, y * 140 + 110)
                (d.ellipse if s == "circle" else d.rectangle)(b, fill=COL[c])
    return im, n


def bars(rng):
    im = Image.new("RGB", (900, 700), "white"); d = ImageDraw.Draw(im)
    names, h = ["Mon", "Tue", "Wed", "Thu", "Fri"], rng.sample(range(80, 560, 60), 5)
    for i, (nm, v) in enumerate(zip(names, h)):
        d.rectangle((70 + i * 165, 620 - v, 170 + i * 165, 620), fill=COL["blue"])
        d.text((80 + i * 165, 635), nm, fill="black", font=f(34))
    return im, dict(zip(names, h))


def ask(im, q, seed):
    b = io.BytesIO(); im.save(b, "PNG")
    body = {"model": MODEL, "temperature": 0.7, "top_p": 0.95, "top_k": 20, "seed": seed, "max_tokens": 6000, **EXTRA,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}},
                {"type": "text", "text": q}]}]}
    r = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))["choices"][0]["message"]["content"] or ""


items = []
for s in (1, 2, 3):
    rng = random.Random(s)
    for size in (44, 18):
        im, rows = table(rng, size); n = rng.choice(list(rows))
        items.append((f"table{size}-{s}", im, f"What quantity and price are listed for {n}? Reply as: quantity, price",
                      lambda a, r=rows[n]: re.findall(r"\d+(?:\.\d+)?", a)[:2] == [str(r[0]), r[1]], rows[n]))
    im, n = shapes(rng)
    for c, k in rng.sample(list(n), 2):
        items.append((f"count-{c}-{k}-{s}", im, f"How many {c} {k}s are in the picture? Reply with the number only.",
                      lambda a, t=n[c, k]: re.findall(r"\d+", a)[:1] == [str(t)], n[c, k]))
    im, h = bars(rng); t = [k for k, _ in sorted(h.items(), key=lambda x: -x[1])]
    items.append((f"bars-{s}", im, "Order the days from the tallest bar to the shortest. Reply with the day names only, comma-separated.",
                  lambda a, t=t: re.findall(r"Mon|Tue|Wed|Thu|Fri", a) == t, t))
out, t0 = [], time.time()
for name, im, q, ok, truth in items:
    a = ask(im, q, 7); good = bool(ok(a)); out.append({"id": name, "correct": good, "answer": a, "truth": truth})
    print(f"{name:24} {'ok  ' if good else 'MISS'} truth={truth} answer={a[:90]!r}", flush=True)
print(f"VISION {sum(r['correct'] for r in out)}/{len(out)} in {time.time() - t0:.0f}s")
try:
    a = ask(Image.open("/home/alara/ComfyUI/input/example.png").convert("RGB"), "Describe this image in two sentences.", 7)
    out.append({"id": "example.png", "answer": a}); print("example.png:", a[:400])
finally:
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
