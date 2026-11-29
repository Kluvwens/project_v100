# SnapRef multi-picture + style-strength test (2026-11-29), through the bot's own graphs.image().
# On the server:
#   mkdir -p ~/snapref-multi && cp graphs.py (new) snapref-multi-test.py ~/snapref-multi/
#   cd ~/snapref-multi && COMFY_URL=http://127.0.0.1:8189 ~/discord-bot/venv/bin/python snapref-multi-test.py
# graphs.py is imported from this folder (the new one), comfy.py / media.py from ~/discord-bot.
# Writes ~/snapref-multi/page/ (index.html + jpgs + results.json).
#  1. style mode: 4 distinct style pictures x strength 0 / +0.7 / +1.2 (fast) and 0 / +0.7 (full), plus full without
#     the bot's quality prefix (masterpiece, best quality, score_8) which may pull toward the model's house style
#  2. two style pictures in the same style (image_2) vs one
#  3. character: one picture vs two of the same character (full body + close-up), two scenes, fast + full
#  4. two different characters stitched side by side (multi_layout stitch) vs separate
import asyncio
import html
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.expanduser("~/discord-bot"))
import graphs  # noqa: E402
from comfy import Comfy  # noqa: E402
from PIL import Image  # noqa: E402

OUT = os.path.join(HERE, "page")
PREFIX = "masterpiece, best quality, score_8, "
os.makedirs(OUT, exist_ok=True)
results = {"sections": []}


def jpg(data, name, maxh=1216):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if im.height > maxh:
        im = im.resize((round(im.width * maxh / im.height), maxh), Image.LANCZOS)
    im.save(os.path.join(OUT, name), quality=90)
    return name


async def gen(c, name, p, prefix=PREFIX):
    base = {"model": "animaika", "shape": "portrait", "quality": "fast", "negative": "", "rating": "safe",
            "seed": 101, "lora": None}
    graph, note = graphs.image({**base, **p}, prefix)
    t0 = time.time()
    files = await c.run(graph, timeout=900)
    dt = round(time.time() - t0, 1)
    data = files[0][1]
    print(f"{name}: {dt}s{' note: ' + note if note else ''}", flush=True)
    return data, dt, jpg(data, name + ".jpg")


async def main():
    c = Comfy(os.environ.get("COMFY_URL", "http://127.0.0.1:8189"))
    try:
        # 0. reference pictures: three made-up styles, plus a close-up of the OC for the two-picture character test
        refs = {"fox": "v100_ref_fox.png", "oc": "v100_ref_oc.png", "boy": "v100_ref_boy.png"}
        made = {
            "wc_a": ("watercolor (medium), traditional media, painting, soft colors, paper texture, 1girl, solo, "
                     "sun hat, white sundress, flower field, summer", {}),
            "wc_b": ("watercolor (medium), traditional media, painting, soft colors, paper texture, no humans, "
                     "seaside town, boats, harbor, summer", {}),
            "ink": ("monochrome, greyscale, ink (medium), sketch, hatching, traditional media, 1boy, solo, knight, "
                    "armor, cape, castle gate", {}),
            "pixel": ("pixel art, 1girl, solo, witch, witch hat, riding broom, night forest, full moon", {}),
            "oc_face": ("1girl, solo, upper body, portrait, smile, looking at viewer, white background, "
                        "simple background", {"character": refs["oc"], "char_adapter": "snapref2"}),
        }
        thumbs = {}
        for k, v in refs.items():
            with open(os.path.expanduser(f"~/ComfyUI/input/{v}"), "rb") as f:
                thumbs[k] = jpg(f.read(), f"ref_{k}.jpg", 500)
        for k, (prompt, extra) in made.items():
            data, _, _ = await gen(c, f"make_{k}", {"prompt": prompt, "quality": "full", "seed": 11, **extra})
            refs[k] = await c.upload(data, f"snapref-multi-{k}.png")
            thumbs[k] = jpg(data, f"ref_{k}.jpg", 500)

        # 1. style strength sweep
        p1 = ("1girl, solo, long silver hair, red eyes, sailor school uniform, sitting by classroom window, golden "
              "sunset, holding open book, gentle smile")
        base = []
        for q in ("fast", "full"):
            _, dt, img = await gen(c, f"style_noref_{q}", {"prompt": p1, "quality": q})
            base.append({"label": f"no style picture · {q}", "dt": dt, "img": img})
        rows = [{"title": "No style picture (baseline)", "refs": [], "items": base}]
        for sref in ("fox", "wc_a", "ink", "pixel"):
            items = []
            for q, s, prefix in (("fast", 0.0, PREFIX), ("fast", 0.7, PREFIX), ("fast", 1.2, PREFIX),
                                 ("full", 0.0, PREFIX), ("full", 0.7, PREFIX), ("full", 0.0, "")):
                tag = f"style_{sref}_{q}_s{s}{'' if prefix else '_noprefix'}"
                _, dt, img = await gen(c, tag, {"prompt": p1, "quality": q, "style": refs[sref], "ref_strength": s},
                                       prefix)
                items.append({"label": f"{q} · strength {s:+.1f}{'' if prefix else ' · no quality prefix'}",
                              "dt": dt, "img": img})
            rows.append({"title": f"Style picture: {sref}", "refs": [thumbs[sref]], "items": items})
        results["sections"].append({"title": "1. Style mode: strength sweep", "prompt": p1, "rows": rows})

        # 2. two pictures in the same style
        items = []
        for q, s in (("fast", 0.0), ("fast", 0.7), ("full", 0.0)):
            _, dt, img = await gen(c, f"style2_wc_{q}_s{s}", {"prompt": p1, "quality": q, "style": refs["wc_a"],
                                                              "picture_2": refs["wc_b"], "ref_strength": s})
            items.append({"label": f"2 pictures · {q} · strength {s:+.1f}", "dt": dt, "img": img})
        results["sections"].append({"title": "2. Two style pictures (watercolor A + B) — compare with row wc_a above",
                                    "prompt": p1, "rows": [{"title": "wc_a + wc_b", "refs": [thumbs["wc_a"],
                                                                                            thumbs["wc_b"]],
                                                            "items": items}]})

        # 3. one vs two pictures of the same character
        rows = []
        for sid, scene in (("cafe", "1girl, solo, sitting in a cafe, holding cup, rain outside window"),
                           ("beach", "1girl, solo, running on a beach, from side, waves, sunny day")):
            items = []
            for q in ("fast", "full"):
                for n in (1, 2):
                    extra = {"picture_2": refs["oc_face"]} if n == 2 else {}
                    _, dt, img = await gen(c, f"char_{sid}_{q}_{n}", {"prompt": scene, "quality": q, "seed": 202,
                                                                     "character": refs["oc"], **extra})
                    items.append({"label": f"{n} picture{'s' if n > 1 else ''} · {q}", "dt": dt, "img": img})
            rows.append({"title": scene, "refs": [thumbs["oc"], thumbs["oc_face"]], "items": items})
        results["sections"].append({"title": "3. Character: one picture vs two (full body + close-up), SnapRef v1a "
                                             "scene", "prompt": "", "rows": rows})

        # 4. two different characters: stitched (the node's documented way) vs separate (wrong: meant for one)
        scene = "1girl, 1boy, standing side by side, park, autumn leaves, smile, the girl on the left"
        items = []
        for q, layout in (("fast", "stitch"), ("full", "stitch"), ("fast", "separate")):
            _, dt, img = await gen(c, f"two_{q}_{layout}", {"prompt": scene, "quality": q, "seed": 303,
                                                            "character": refs["oc"], "picture_2": refs["boy"],
                                                            "ref_layout": layout})
            items.append({"label": f"{layout} · {q}", "dt": dt, "img": img})
        results["sections"].append({"title": "4. Two different characters", "prompt": scene,
                                    "rows": [{"title": "oc + boy", "refs": [thumbs["oc"], thumbs["boy"]],
                                              "items": items}]})
    finally:
        await c.close()
        with open(os.path.join(OUT, "results.json"), "w") as f:
            json.dump(results, f, indent=2)
        write_page()


def write_page():
    blocks = []
    for s in results["sections"]:
        blocks.append(f"<h2>{html.escape(s['title'])}</h2>")
        if s.get("prompt"):
            blocks.append(f'<p class="prompt">Prompt: {html.escape(s["prompt"])}</p>')
        for r in s["rows"]:
            refs = "".join(f'<img src="{t}" class="ref" onclick="zoom(this)">' for t in r["refs"])
            cells = "".join(f'<figure><img src="{it["img"]}" onclick="zoom(this)"><figcaption><b>'
                            f'{html.escape(it["label"])}</b> · {it["dt"]} s</figcaption></figure>'
                            for it in r["items"])
            blocks.append(f'<h3>{html.escape(r["title"])}</h3><div class="refrow">{refs}</div>'
                          f'<div class="row">{cells}</div>')
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SnapRef · multi-picture and style strength · 2026-11-29</title><style>
:root{{--bg:#151514;--fg:#ecece8;--mut:#9a9a94;--card:#1f1f1d;--line:#33332f}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1800px;padding:16px}}
h2{{margin-top:2em;border-top:1px solid var(--line);padding-top:1em}} h3{{margin:1.2em 0 .4em;font-size:15px}}
.prompt{{color:var(--mut);font-size:13px;max-width:100ch}}
.refrow{{display:flex;gap:8px;margin-bottom:8px}} .ref{{height:150px;border-radius:6px;cursor:zoom-in;border:1px solid var(--line)}}
.row{{display:grid;grid-template-columns:repeat(6,1fr);gap:8px}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:6px;overflow:hidden}}
figure img{{width:100%;display:block;cursor:zoom-in}} figcaption{{padding:4px 8px;font-size:13px}}
#z{{position:fixed;inset:0;background:#000e;display:none;align-items:center;justify-content:center;cursor:zoom-out}}
#z img{{max-width:98vw;max-height:98vh}}
</style></head><body><h1>SnapRef · multi-picture and style strength (16 GB V100, bot graphs, animaika)</h1>
<p class="prompt">strength = the node's log-scale strength (0 = as trained, +0.7 ≈ 2x, +1.2 ≈ 3.3x). fast = turbo 14 steps
CFG 1; full = 30 steps CFG 4.5. Click to zoom, arrow keys step.</p>
{"".join(blocks)}<div id="z" onclick="this.style.display='none'"><img></div><script>
const imgs=[...document.querySelectorAll('img')].filter(i=>!i.closest('#z'));let cur=-1;
function zoom(el){{cur=imgs.indexOf(el);show()}}
function show(){{const z=document.getElementById('z');z.querySelector('img').src=imgs[cur].src;z.style.display='flex'}}
document.addEventListener('keydown',e=>{{const z=document.getElementById('z');if(z.style.display!=='flex')return;
if(e.key==='Escape')z.style.display='none';if(e.key==='ArrowRight'&&cur<imgs.length-1){{cur++;show()}}
if(e.key==='ArrowLeft'&&cur>0){{cur--;show()}}}});
</script></body></html>"""
    with open(os.path.join(OUT, "index.html"), "w") as f:
        f.write(page)


asyncio.run(main())
