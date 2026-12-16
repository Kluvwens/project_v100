# SnapRef v3 (HF 0ppxnhximxr/snapref-v3, 2026-12-12) vs what the bot runs now (v1a / v2a / v2s PRE1), 2026-12-16.
# Runs against a separate test ComfyUI (~/snapref-v3-test/start.sh: 32 GB card, :8190, v3 node instead of the live
# ComfyUI-SnapRef; v1a/v2a/v2s run through the v3 node, which the author says keeps them working). Graphs come from
# the bot's own graphs.image(), then the SnapRef node is patched (adapter file, two_characters, Mix).
# On the server:
#   mkdir -p ~/snapref-v3 && cp snapref-v3-test.py ~/snapref-v3/
#   cd ~/snapref-v3 && ~/discord-bot/venv/bin/python snapref-v3-test.py      (writes ~/snapref-v3/page/)
#  0. node check: v1a / v2a through the v3 node vs the live node (same seed) -> are old jobs unchanged?
#  1. one character, Character & Style: v1a (bot default "scene"), v2a ("strict"), v3; 4 characters x 4 scenes, fast + full
#  2. two characters: bot today (v1a / v2a stitched side by side) vs v3 two_characters; + one picture + one described
#  3. style: v2s PRE1 (bot today, default + style_fit strong) vs v3 style (default + strong)
#  4. Mix (new, the bot can't do it today): character picture + style picture, and two characters + style picture
import asyncio
import copy
import html
import io
import json
import os
import sys
import time

sys.path.append(os.path.expanduser("~/discord-bot"))
import graphs  # noqa: E402
from comfy import Comfy  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "page")
PREFIX = "masterpiece, best quality, score_8, "
TEST_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8190")
LIVE_URL = "http://127.0.0.1:8189"
FILES = {"v1a": "snapref_v1a.safetensors", "v2a": "snapref_v2a.safetensors", "v2s": "snapref_v2s_pre1.safetensors",
         "v3": "snapref_v3.safetensors"}
ONLY = set(filter(None, os.environ.get("ONLY", "").split(",")))   # e.g. ONLY=2,4
os.makedirs(OUT, exist_ok=True)
results = {"sections": []}


def jpg(data, name, maxh=1216):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if im.height > maxh:
        im = im.resize((round(im.width * maxh / im.height), maxh), Image.LANCZOS)
    im.save(os.path.join(OUT, name), quality=90)
    return name


def build(p, adapter=None, two=False, prefix=PREFIX):
    base = {"model": "animaika", "shape": "portrait", "quality": "fast", "negative": "", "rating": "safe",
            "seed": 101, "lora": None}
    g, note = graphs.image({**base, **p}, prefix)
    if adapter and "snapref" in g:
        g["snapref"]["inputs"]["adapter"] = FILES[adapter]
    if two:
        g["snapref"]["inputs"]["two_characters"] = True
        g["snapref"]["inputs"]["multi_layout"] = "separate"
    return g, note


async def run(c, name, g, note=""):
    t0 = time.time()
    try:
        files = await c.run(g, timeout=900)
    except Exception as e:  # keep going: one failed cell shouldn't stop the page
        print(f"{name}: FAILED {e}", flush=True)
        return None, 0, None
    dt = round(time.time() - t0, 1)
    data = files[0][1]
    print(f"{name}: {dt}s{' note: ' + note if note else ''}", flush=True)
    return data, dt, jpg(data, name + ".jpg")


async def gen(c, name, p, adapter=None, two=False, prefix=PREFIX):
    g, note = build(p, adapter, two, prefix)
    return await run(c, name, g, note)


def mix(p, character, style, character_2=None, two=False, char_mode="Character"):
    """The bot's graph for a character job, with its SnapRef node swapped for SnapRef (Mix) v3."""
    g, _ = build({**p, "character": character})
    old = g["snapref"]["inputs"]
    g["refstyle"] = {"class_type": "LoadImage", "inputs": {"image": style}}
    inputs = {"model": old["model"], "clip": old["clip"], "vae": old["vae"], "adapter": FILES["v3"],
              "character_mode": char_mode, "character_strength": 1.0, "style_strength": 1.0, "fidelity": 1.0,
              "character": ["refimg", 0], "style": ["refstyle", 0], "two_characters": two}
    if character_2:
        g["refimg2"] = {"class_type": "LoadImage", "inputs": {"image": character_2}}
        inputs["character_2"] = ["refimg2", 0]
    g["snapref"] = {"class_type": "SnapRefMixSockets", "inputs": inputs}
    return g


def cell(label, r):
    return {"label": label, "dt": r[1], "img": r[2]}


def save():
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    write_page()


async def main():
    c = Comfy(TEST_URL)
    try:
        refs = {"oc": "v100_ref_oc.png", "boy": "v100_ref_boy.png", "fox": "v100_ref_fox.png",
                "wolf": "v100_ref_wolf.png"}
        thumbs = {}
        for k, v in refs.items():
            with open(os.path.expanduser(f"~/ComfyUI/input/{v}"), "rb") as f:
                thumbs[k] = jpg(f.read(), f"ref_{k}.jpg", 500)

        # 0. old adapters through the new node: same picture as the live node?
        if not ONLY or "0" in ONLY:
            live = Comfy(LIVE_URL)
            items = []
            try:
                p = {"prompt": "solo, cowboy shot, sitting, cafe, holding cup, smile, indoors, window, day",
                     "character": refs["oc"], "seed": 7}
                for a in ("v1a", "v2a"):
                    g, _ = build(p, a)
                    r_new = await run(c, f"node_{a}_v3node", copy.deepcopy(g))
                    r_old = await run(live, f"node_{a}_livenode", g)
                    diff = "?"
                    if r_new[0] and r_old[0]:
                        from PIL import ImageChops, ImageStat
                        d = ImageChops.difference(Image.open(io.BytesIO(r_new[0])).convert("RGB"),
                                                  Image.open(io.BytesIO(r_old[0])).convert("RGB"))
                        diff = f"mean abs diff {sum(ImageStat.Stat(d).mean) / 3:.2f}/255, max {max(x[1] for x in d.getextrema())}"
                    print(f"node check {a}: {diff}", flush=True)
                    items += [cell(f"{a} · v3 node (test, 32 GB card)", r_new),
                              cell(f"{a} · live node (16 GB card) · {diff}", r_old)]
            finally:
                await live.close()
            results["sections"].append({"title": "0. Old adapters through the v3 node vs the live node (same seed)",
                                        "prompt": p["prompt"], "rows": [{"title": "oc, fast", "refs": [thumbs["oc"]],
                                                                         "items": items}]})
            save()

        # 1. one character
        if not ONLY or "1" in ONLY:
            scenes = [("cafe", "solo, cowboy shot, sitting, cafe, holding cup, smile, looking at viewer, indoors, "
                               "window, day"),
                      ("rain", "solo, full body, walking, city, street, night, rain, holding umbrella, neon lights"),
                      ("fire", "solo, sitting by a campfire, forest, night, dark, firelight, warm lighting, from side, "
                               "looking at fire"),
                      ("jump", "solo, full body, jumping, from below, dynamic pose, blue sky, clouds, motion blur, "
                               "dutch angle")]
            chars = [("oc", "animaika", "1girl"), ("boy", "animaika", "1boy"),
                     ("fox", "novafurry", "1boy, furry male, anthro"), ("wolf", "novafurry", "1girl, furry female, anthro")]
            rows = []
            for ck, model, subject in chars:
                for si, (sk, scene) in enumerate(scenes):
                    items = []
                    for q in ("fast", "full"):
                        for a in ("v1a", "v2a", "v3"):
                            r = await gen(c, f"one_{ck}_{sk}_{q}_{a}", {
                                "prompt": f"{subject}, {scene}", "model": model, "quality": q,
                                "character": refs[ck], "seed": 40 + si}, a)
                            items.append(cell(f"{a} · {q}", r))
                    rows.append({"title": f"{ck} · {sk}: {subject}, {scene}", "refs": [thumbs[ck]], "items": items})
                    results["sections"] = [s for s in results["sections"] if not s["title"].startswith("1.")]
                    results["sections"].append({"title": "1. One character, Character & Style (v1a = bot 'scene', "
                                                         "v2a = bot 'strict')", "prompt": "", "rows": rows})
                    save()

        # 2. two characters
        if not ONLY or "2" in ONLY:
            pairs = [("oc", "boy", "animaika", "1girl, 1boy"),
                     ("wolf", "fox", "novafurry", "1girl, 1boy, furry female, furry male, anthro")]
            scenes = [("park", "cowboy shot, walking, side-by-side, looking at another, smile, park, autumn leaves, "
                               "afternoon light"),
                      ("snow", "upper body, sitting at a table, cafe, talking, winter, snowing outside window, "
                               "warm lighting, depth of field")]
            rows = []
            for a_, b_, model, people in pairs:
                for si, (sk, scene) in enumerate(scenes):
                    items = []
                    for q in ("fast", "full"):
                        p = {"prompt": f"{people}, {scene}", "model": model, "quality": q, "character": refs[a_],
                             "picture_2": refs[b_], "seed": 60 + si}
                        for a in ("v1a", "v2a"):
                            r = await gen(c, f"two_{a_}{b_}_{sk}_{q}_{a}_stitch", {**p, "ref_layout": "stitch"}, a)
                            items.append(cell(f"{a} stitched (bot today) · {q}", r))
                        r = await gen(c, f"two_{a_}{b_}_{sk}_{q}_v3", p, "v3", two=True)
                        items.append(cell(f"v3 two characters · {q}", r))
                    rows.append({"title": f"{a_} + {b_} · {sk}: {people}, {scene}", "refs": [thumbs[a_], thumbs[b_]],
                                 "items": items})
                    results["sections"] = [s for s in results["sections"] if not s["title"].startswith("2.")]
                    results["sections"].append({"title": "2. Two characters", "prompt": "", "rows": rows})
                    save()
            # one picture + one described
            items = []
            for q in ("fast", "full"):
                for si, scene in enumerate(scenes):
                    prompt = ("1girl, 1boy, short black hair, glasses, navy school uniform, necktie, "
                              + scene[1])
                    r = await gen(c, f"desc_{scene[0]}_{q}_v3", {"prompt": prompt, "quality": q,
                                                                 "character": refs["oc"], "seed": 60 + si}, "v3",
                                  two=True)
                    items.append(cell(f"v3 two characters · {scene[0]} · {q}", r))
                r = await gen(c, f"desc_park_{q}_v1a", {"prompt": "1girl, 1boy, short black hair, glasses, navy school "
                                                                  "uniform, necktie, " + scenes[0][1], "quality": q,
                                                        "character": refs["oc"], "seed": 60}, "v1a")
                items.append(cell(f"v1a (bot today) · park · {q}", r))
            rows.append({"title": "oc picture + a boy described in the prompt (short black hair, glasses, navy school "
                                  "uniform, necktie)", "refs": [thumbs["oc"]], "items": items})
            save()

        # style pictures (made with plain animaika, uploaded to the shared input folder)
        styles = {}
        if not ONLY or "3" in ONLY or "4" in ONLY:
            made = {"ink": "monochrome, greyscale, ink (medium), sketch, hatching, traditional media, 1boy, solo, "
                           "knight, armor, cape, castle gate",
                    "wc": "watercolor (medium), traditional media, painting, soft colors, paper texture, no humans, "
                          "seaside town, boats, harbor, summer",
                    "pixel": "pixel art, 1girl, solo, witch, witch hat, riding broom, night forest, full moon"}
            for k, prompt in made.items():
                data, _, _ = await gen(c, f"make_{k}", {"prompt": prompt, "quality": "full", "seed": 11})
                styles[k] = await c.upload(data, f"snapref-v3-{k}.png")
                thumbs[k] = jpg(data, f"ref_{k}.jpg", 500)

        # 3. style
        if not ONLY or "3" in ONLY:
            p1 = ("1girl, solo, long silver hair, red eyes, sailor school uniform, sitting by classroom window, golden "
                  "sunset, holding open book, gentle smile")
            rows = []
            items = [cell(f"no style picture · {q}", await gen(c, f"style_none_{q}", {"prompt": p1, "quality": q}))
                     for q in ("fast", "full")]
            rows.append({"title": "No style picture (baseline)", "refs": [], "items": items})
            for sk in ("ink", "wc", "pixel"):
                items = []
                for q in ("fast", "full"):
                    for a in ("v2s", "v3"):
                        for fit in ("", "strong"):
                            r = await gen(c, f"style_{sk}_{q}_{a}{'_strong' if fit else ''}",
                                          {"prompt": p1, "quality": q, "style": styles[sk], "style_fit": fit or None},
                                          a)
                            items.append(cell(f"{a}{' · stronger' if fit else ''} · {q}", r))
                rows.append({"title": f"style picture: {sk}", "refs": [thumbs[sk]], "items": items})
                results["sections"] = [s for s in results["sections"] if not s["title"].startswith("3.")]
                results["sections"].append({"title": "3. Style (v2s = bot today; stronger = bot style_fit: stronger)",
                                            "prompt": p1, "rows": rows})
                save()

        # 4. Mix
        if not ONLY or "4" in ONLY:
            rows = []
            scene = "1girl, solo, cowboy shot, sitting, cafe, holding cup, smile, looking at viewer, indoors, window, day"
            for sk in ("ink", "wc", "pixel"):
                items = []
                for q in ("fast", "full"):
                    p = {"prompt": scene, "quality": q, "seed": 80}
                    if sk == "ink":   # reference point: the same job without a style picture
                        items.append(cell(f"v3 C&S, no style picture · {q}",
                                          await gen(c, f"mix_none_{q}", {**p, "character": refs["oc"]}, "v3")))
                    for cm in ("Character", "Character & Style"):
                        r = await run(c, f"mix_{sk}_{q}_{'c' if cm == 'Character' else 'cs'}",
                                      mix(p, refs["oc"], styles[sk], char_mode=cm))
                        items.append(cell(f"Mix · character mode {cm} · {q}", r))
                rows.append({"title": f"oc + style picture {sk}", "refs": [thumbs["oc"], thumbs[sk]], "items": items})
            two_scene = ("1girl, 1boy, cowboy shot, walking, side-by-side, looking at another, smile, park, autumn "
                         "leaves, afternoon light")
            items = []
            for q in ("fast", "full"):
                for sk in ("ink", "wc"):
                    r = await run(c, f"mix2_{sk}_{q}", mix({"prompt": two_scene, "quality": q, "seed": 60},
                                                         refs["oc"], styles[sk], character_2=refs["boy"], two=True))
                    items.append(cell(f"Mix two characters + {sk} · {q}", r))
            rows.append({"title": f"oc + boy + style picture: {two_scene}",
                         "refs": [thumbs["oc"], thumbs["boy"], thumbs["ink"], thumbs["wc"]], "items": items})
            results["sections"].append({"title": "4. Mix: character picture + style picture (new; the bot skips the "
                                                 "style picture today)", "prompt": scene, "rows": rows})
            save()
    finally:
        await c.close()
        save()
        print("ALL DONE", flush=True)


def write_page():
    blocks = []
    for s in results["sections"]:
        blocks.append(f"<h2>{html.escape(s['title'])}</h2>")
        if s.get("prompt"):
            blocks.append(f'<p class="prompt">Prompt: {html.escape(s["prompt"])}</p>')
        for r in s["rows"]:
            refs = "".join(f'<img src="{t}" class="ref" onclick="zoom(this)">' for t in r["refs"])
            cells = "".join((f'<figure><img src="{it["img"]}" onclick="zoom(this)"><figcaption><b>'
                             f'{html.escape(it["label"])}</b> · {it["dt"]} s</figcaption></figure>') if it["img"] else
                            f'<figure><figcaption><b>{html.escape(it["label"])}</b> · failed</figcaption></figure>'
                            for it in r["items"])
            blocks.append(f'<h3>{html.escape(r["title"])}</h3><div class="refrow">{refs}</div>'
                          f'<div class="row">{cells}</div>')
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SnapRef v3 vs the bot's SnapRef · 2026-12-16</title><style>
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
</style></head><body><h1>SnapRef v3 vs the bot's SnapRef (v1a / v2a / v2s) · V100, bot graphs</h1>
<p class="prompt">Test ComfyUI on the 32 GB card with the v3 node (old adapters run through it too). fast = turbo 14 steps
CFG 1; full = 30 steps CFG 4.5 er_sde; every adapter at its trained defaults; same seed across a row. Times include
loading on the first job of a kind. Click to zoom, arrow keys step.</p>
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
