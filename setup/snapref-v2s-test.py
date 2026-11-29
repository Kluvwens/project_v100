# A/B test for SnapRef v2s PRE1 (:8189, 16 GB V100):
# 1. Bit-identity check: snapref_v2a vs snapref_v2s_pre1 in mode="cs" (full & turbo) on V100 fp16.
# 2. Style mode A/B: no-ref vs v2s style (strength 0.0 & -0.5) at both full (30 steps CFG 4.5) and
#    turbo (bot fast recipe: turbo LoRA 0.6, 14 steps CFG 1) across 3 Anima finetunes & 3 distinct style refs,
#    using completely different prompted characters to test style transfer vs character leakage.
import hashlib
import html
import importlib.util
import json
import os
import time
import urllib.request

import numpy as np
from PIL import Image

API = os.environ.get("API", "http://127.0.0.1:8189")
OUT = os.path.expanduser("~/snapref-v2s-page")
# ComfyUI :8189 writes to ~/ComfyUI/output/card16
COMFY_OUT = os.path.expanduser("~/ComfyUI/output/card16")
INP = os.path.expanduser("~/ComfyUI/input")
os.makedirs(OUT, exist_ok=True)

spec = importlib.util.spec_from_file_location("mw", os.path.expanduser("~/make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

AK = "animaika_v49_fp16.safetensors"
NO = "novaOrangeAM_v30A_fp16.safetensors"
NF = "novaFurryAM_v30_fp16.safetensors"
V2A = "snapref_v2a.safetensors"
V2S = "snapref_v2s_pre1.safetensors"


def queue_and_wait(graph):
    prompt = {k: {"class_type": n["class_type"], "inputs": dict(n["inputs"])} for k, n in graph.items()}
    req = urllib.request.Request(API + "/prompt", json.dumps({"prompt": prompt}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(1.0)
        with urllib.request.urlopen(f"{API}/history/{pid}") as r:
            h = json.load(r)
        if pid in h:
            st = h[pid]["status"]
            err = [m[1].get("exception_message", "")[:400] for m in st.get("messages", []) if m[0] == "execution_error"]
            files = [(o.get("subfolder", ""), o["filename"])
                     for out in h[pid]["outputs"].values() for o in out.get("images", [])]
            return round(time.time() - t0, 1), err, files


def run_anima(tag, unet, prompt_text, seed, turbo=False, adapter=None, ref=None, mode="style", strength=0.0):
    g = mw.anima(turbo=turbo)
    g["unet"]["inputs"]["unet_name"] = unet
    g["pos"]["inputs"]["text"] = f"masterpiece, best quality, score_7, safe, {prompt_text}"
    g["latent"]["inputs"].update(width=832, height=1216)
    g["sampler"]["inputs"]["seed"] = seed
    if adapter and ref:
        g["refimg"] = {"class_type": "LoadImage", "inputs": {"image": ref}}
        g["ref"] = {
            "class_type": "SnapRef",
            "inputs": {
                "model": g["sampler"]["inputs"]["model"],
                "clip": ["clip", 0],
                "vae": ["vae", 0],
                "image": ["refimg", 0],
                "adapter": adapter,
                "mode": mode,
                "ref_in_uncond": False,
                "ref_megapixels": 1.0,
                "strength": float(strength),
                "ref_caption": "",
                "ref_guidance_on": False,
                "ref_guidance": 4.5,
                "correction": "apg",
                "ref_end": 1.0,
            },
        }
        g["sampler"]["inputs"]["model"] = ["ref", 0]
    g["save"]["inputs"]["filename_prefix"] = f"snapref_v2s/{tag}"
    dt, err, files = queue_and_wait(g)
    path = None
    if not err and files:
        sub, fn = files[0]
        path = os.path.join(COMFY_OUT, sub, fn) if sub else os.path.join(COMFY_OUT, fn)
    return dt, err, path


def jpg(src, name, maxh=1216):
    im = Image.open(src).convert("RGB")
    if im.height > maxh:
        im = im.resize((round(im.width * maxh / im.height), maxh), Image.LANCZOS)
    im.save(os.path.join(OUT, name), quality=92)
    return name


# 1. Parity check: v2a vs v2s in mode="cs"
parity = []
parity_prompt = "1girl, solo, cowboy shot, sitting, cafe, holding cup, smile, looking at viewer, indoors, window, day"
for turbo in (False, True):
    kind = "turbo" if turbo else "full"
    dt_a, err_a, p_a = run_anima(f"parity_v2a_{kind}", AK, parity_prompt, 42, turbo=turbo, adapter=V2A, ref="v100_ref_oc.png", mode="cs")
    dt_s, err_s, p_s = run_anima(f"parity_v2s_{kind}", AK, parity_prompt, 42, turbo=turbo, adapter=V2S, ref="v100_ref_oc.png", mode="cs")
    if p_a and p_s:
        a = np.asarray(Image.open(p_a).convert("RGB"), dtype=np.int16)
        b = np.asarray(Image.open(p_s).convert("RGB"), dtype=np.int16)
        diff = np.abs(a - b)
        mae, mx = float(diff.mean()), int(diff.max())
        same_bytes = hashlib.md5(open(p_a, "rb").read()).hexdigest() == hashlib.md5(open(p_s, "rb").read()).hexdigest()
        rec = {"kind": kind, "v2a_s": dt_a, "v2s_s": dt_s, "mae": round(mae, 5), "max_diff": mx, "exact_png": same_bytes}
        print("PARITY", json.dumps(rec), flush=True)
        parity.append(rec)
    else:
        print("PARITY FAIL", kind, err_a, err_s, flush=True)
        parity.append({"kind": kind, "err": [err_a, err_s]})

# 2. Style mode A/B across distinct references, models, and totally different prompted characters
STYLE_CASES = [
    ("fox_to_schoolgirl", "Painterly fox ref -> silver-haired schoolgirl (animaika)",
     AK, "v100_ref_fox.png",
     "1girl, solo, long silver hair, red eyes, sailor school uniform, sitting by classroom window, golden sunset, holding open book, gentle smile",
     101),
    ("oc_to_mechanic", "Clean anime girl ref -> male steampunk mechanic (novaOrange)",
     NO, "v100_ref_oc.png",
     "1boy, solo, short messy green hair, freckles, goggles on forehead, brown leather apron over white shirt, holding wrench, warm steampunk workshop",
     102),
    ("wolf_to_catgirl", "Yellow-raincoat wolf ref -> kimono catgirl at lantern festival (animaika)",
     AK, "v100_ref_wolf.png",
     "1girl, solo, cat ears, long black hair, red floral kimono, holding paper lantern, summer night festival, glowing lanterns, warm bokeh",
     103),
    ("fox_to_furry", "Painterly fox ref -> blue dragon barista (novaFurry)",
     NF, "v100_ref_fox.png",
     "1boy, solo, furry male, anthro blue dragon, horns, green barista apron, pouring latte art behind wooden counter, cozy coffee shop, morning light",
     104),
]

VARIANTS = [
    ("noref_full", "No ref · full (30s CFG 4.5)", False, None, 0.0),
    ("v2s_full", "v2s style · full (str 0.0)", False, V2S, 0.0),
    ("v2s_full_soft", "v2s style · full (str -0.5)", False, V2S, -0.5),
    ("noref_turbo", "No ref · turbo (14s CFG 1)", True, None, 0.0),
    ("v2s_turbo", "v2s style · turbo (str 0.0)", True, V2S, 0.0),
]

rows = []
for cid, title, unet, ref, prompt_text, seed in STYLE_CASES:
    ref_jpg = jpg(os.path.join(INP, ref), f"ref_{cid}.jpg", 500)
    items = []
    for vid, vlabel, turbo, adapter, strength in VARIANTS:
        tag = f"{cid}_{vid}"
        dt, err, path = run_anima(tag, unet, prompt_text, seed, turbo=turbo, adapter=adapter, ref=ref, mode="style", strength=strength)
        if err or not path:
            print("FAIL", tag, dt, err, flush=True)
            items.append({"label": vlabel, "dt": dt, "err": err})
        else:
            out_jpg = jpg(path, tag + ".jpg")
            print(f"OK {tag}: {dt}s", flush=True)
            items.append({"label": vlabel, "dt": dt, "img": out_jpg})
    rows.append({"id": cid, "title": title, "unet": unet, "ref": ref, "ref_jpg": ref_jpg, "prompt": prompt_text, "items": items})

with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump({"parity": parity, "cases": rows}, f, indent=2)

parity_html = " · ".join(
    f"<b>{p['kind']}</b>: max_diff={p.get('max_diff')}, MAE={p.get('mae')} ({p.get('v2a_s')}s vs {p.get('v2s_s')}s)"
    for p in parity
)

blocks = []
for r in rows:
    cells = []
    for it in r["items"]:
        if it.get("err"):
            cells.append(f'<figure><figcaption><b>{html.escape(it["label"])}</b> ERROR: {html.escape(str(it["err"]))}</figcaption></figure>')
        else:
            cells.append(
                f'<figure><img src="{it["img"]}" onclick="zoom(this)">'
                f'<figcaption><b>{html.escape(it["label"])}</b> · {it["dt"]} s</figcaption></figure>'
            )
    blocks.append(
        f'<h2>{html.escape(r["title"])}</h2>'
        f'<div class="refrow"><img src="{r["ref_jpg"]}" class="ref" onclick="zoom(this)">'
        f'<div><b>Style reference ({html.escape(r["ref"])})</b><p class="prompt">{html.escape(r["prompt"])}</p></div></div>'
        f'<div class="row">{"".join(cells)}</div>'
    )

page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SnapRef v2s PRE1 · Style Mode A/B</title><style>
:root{{--bg:#151514;--fg:#ecece8;--mut:#9a9a94;--card:#1f1f1d;--line:#33332f}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1700px;padding:16px}}
h1{{margin:.2em 0}} h2{{margin-top:2em;border-top:1px solid var(--line);padding-top:1em}}
.prompt{{color:var(--mut);font-size:13px;max-width:85ch;margin:.3em 0 0}}
.refrow{{display:flex;align-items:center;gap:14px;margin-bottom:10px}}
.ref{{height:180px;border-radius:6px;cursor:zoom-in;border:1px solid var(--line)}}
.row{{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:6px;overflow:hidden}}
figure img{{width:100%;display:block;cursor:zoom-in}} figcaption{{padding:4px 8px;font-size:13px}}
#z{{position:fixed;inset:0;background:#000e;display:none;align-items:center;justify-content:center;cursor:zoom-out}}
#z img{{max-width:98vw;max-height:98vh}}
</style></head><body>
<h1>SnapRef v2s PRE1 · Style Transfer A/B (16 GB V100)</h1>
<p class="prompt"><b>v2a vs v2s mode=cs parity check:</b> {parity_html}</p>
<p class="prompt">Each row tests a completely different prompted character than the style reference to check both style transfer and character leakage. Click any image to zoom; arrow keys step.</p>
{"".join(blocks)}
<div id="z" onclick="this.style.display='none'"><img></div>
<script>
const imgs=[...document.querySelectorAll('img')].filter(i=>!i.closest('#z'));let cur=-1;
function zoom(el){{cur=imgs.indexOf(el);show()}}
function show(){{const z=document.getElementById('z');z.querySelector('img').src=imgs[cur].src;z.style.display='flex'}}
document.addEventListener('keydown',e=>{{const z=document.getElementById('z');if(z.style.display!=='flex')return;
if(e.key==='Escape')z.style.display='none';if(e.key==='ArrowRight'&&cur<imgs.length-1){{cur++;show()}}
if(e.key==='ArrowLeft'&&cur>0){{cur--;show()}}}});
</script></body></html>"""
open(os.path.join(OUT, "index.html"), "w").write(page)
print("ALL DONE ->", OUT)
