# A/B test for Alex240z/H3-ImageSigmaFix on MiniMax-H3-Image (:8188, 32 GB V100).
# Compares stock schedule (no node / shift=1.0) vs H3ImageSigmaFix shift=1.6, 1.75, 1.85
# on pure T2I cases (2 MP & 4 MP) plus one edit case, then builds ~/h3-sigmafix-page/index.html
# with full renders and 1:1 center/upper-face detail crops to inspect high-frequency texture.
import html
import importlib.util
import json
import os
import time
import urllib.request

from PIL import Image

API = os.environ.get("API", "http://127.0.0.1:8188")
OUT = os.path.expanduser("~/h3-sigmafix-page")
COMFY_OUT = os.path.expanduser("~/ComfyUI/output")
os.makedirs(OUT, exist_ok=True)

spec = importlib.util.spec_from_file_location("mw", os.path.expanduser("~/make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

SEED = 42
SHIFTS = [None, 1.6, 1.75, 1.85]  # None = stock (no H3ImageSigmaFix node)

CASES = [
    ("portrait_2mp", "T2I Portrait 2 MP (skin & hair texture test)", 0, 2, (832, 1216),
     "Close-up natural light editorial portrait photograph of a young woman with wavy dark brown hair and clear skin, "
     "soft golden afternoon window light, warm neutral background, 85mm f/1.8 lens, crisp focus on eyes, natural skin texture.",
     (0.5, 0.35)),
    ("portrait_4mp", "T2I Portrait 4 MP (template resolution)", 0, 4, (832, 1216),
     "Close-up natural light editorial portrait photograph of a young woman with wavy dark brown hair and clear skin, "
     "soft golden afternoon window light, warm neutral background, 85mm f/1.8 lens, crisp focus on eyes, natural skin texture.",
     (0.5, 0.35)),
    ("bookshop_2mp", "T2I Bookshop 2 MP (sign text & fine detail)", 0, 2, (1024, 1024),
     mw.H3IMAGE_T2I_PROMPT,
     (0.5, 0.32)),
    ("fox_2mp", "T2I Illustration 2 MP (painted fox adventurer)", 0, 2, (1024, 1024),
     "A digital painting of an anthropomorphic red fox adventurer with amber eyes, wearing a weathered green cloak and "
     "leather satchel, standing on a mossy cliff edge at golden hour, painterly brushstrokes, rich lighting.",
     (0.5, 0.38)),
    ("edit_snow_2mp", "Edit 2 MP (bookshop -> snowy night; check if edits should stay stock)", 1, 2, (1024, 1024),
     mw.h3img_prompt(mw.H3IMG_EDIT_PROMPT, task=False),
     (0.5, 0.32)),
]


def queue_and_wait(graph):
    prompt = {k: {"class_type": n["class_type"], "inputs": dict(n["inputs"])} for k, n in graph.items()}
    req = urllib.request.Request(API + "/prompt", json.dumps({"prompt": prompt}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(1.5)
        with urllib.request.urlopen(f"{API}/history/{pid}") as r:
            h = json.load(r)
        if pid in h:
            st = h[pid]["status"]
            err = [m[1].get("exception_message", "")[:400] for m in st.get("messages", []) if m[0] == "execution_error"]
            files = [(o.get("subfolder", ""), o["filename"])
                     for out in h[pid]["outputs"].values() for o in out.get("images", [])]
            return round(time.time() - t0, 1), err, files


def save_outputs(src_path, base_name, crop_center):
    im = Image.open(src_path).convert("RGB")
    w, h = im.size
    # full image preview (capped at 1440px max edge for fast loading)
    prev = im.copy()
    prev.thumbnail((1440, 1440), Image.LANCZOS)
    full_jpg = base_name + ".jpg"
    prev.save(os.path.join(OUT, full_jpg), quality=92)
    # 1:1 native-pixel 512x512 crop around crop_center
    cx, cy = int(w * crop_center[0]), int(h * crop_center[1])
    side = min(512, w, h)
    x0 = max(0, min(w - side, cx - side // 2))
    y0 = max(0, min(h - side, cy - side // 2))
    crop_jpg = base_name + "_crop.jpg"
    im.crop((x0, y0, x0 + side, y0 + side)).save(os.path.join(OUT, crop_jpg), quality=95)
    return full_jpg, crop_jpg, f"{w}×{h}"


results = []
for cid, title, edit, mp, aspect, prompt_text, crop_center in CASES:
    shifts = [None, 1.75] if edit else SHIFTS
    w, h = mw.h3img_size(*aspect, mp * 1024 * 1024)
    row = {"id": cid, "title": title, "prompt": prompt_text, "items": []}
    for sh in shifts:
        label = "stock (1.0)" if sh is None else f"shift {sh:.2f}"
        tag = f"{cid}_{'stock' if sh is None else str(sh).replace('.', '_')}"
        g = mw.h3image(edit=edit, prompt=prompt_text, width=w, height=h, ref_mp=mp)
        if sh is not None:
            g["sigmafix"] = {
                "class_type": "H3ImageSigmaFix",
                "inputs": {"model": ["unet", 0], "shift": float(sh), "lock_pdd_heads": True},
            }
            g["sched"]["inputs"]["model"] = ["sigmafix", 0]
            g["guider"]["inputs"]["model"] = ["sigmafix", 0]
        g["noise"]["inputs"]["noise_seed"] = SEED
        g["save"]["inputs"]["filename_prefix"] = f"h3sigmafix/{tag}"
        dt, err, files = queue_and_wait(g)
        if err or not files:
            print("FAIL", tag, dt, err, flush=True)
            row["items"].append({"label": label, "dt": dt, "err": err})
            continue
        sub, fn = files[0]
        src = os.path.join(COMFY_OUT, sub, fn) if sub else os.path.join(COMFY_OUT, fn)
        full_jpg, crop_jpg, dims = save_outputs(src, tag, crop_center)
        print(f"OK {tag}: {dt}s {dims}", flush=True)
        row["items"].append({"label": label, "dt": dt, "dims": dims, "full": full_jpg, "crop": crop_jpg})
    results.append(row)

with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(results, f, indent=2)

blocks = []
for row in results:
    cols = len(row["items"])
    full_cells, crop_cells = [], []
    for it in row["items"]:
        if it.get("err"):
            full_cells.append(f'<figure><figcaption><b>{html.escape(it["label"])}</b> ERROR: {html.escape(str(it["err"]))}</figcaption></figure>')
            crop_cells.append('<figure></figure>')
        else:
            full_cells.append(
                f'<figure><img src="{it["full"]}" onclick="zoom(this)">'
                f'<figcaption><b>{html.escape(it["label"])}</b> · {it["dims"]} · {it["dt"]} s</figcaption></figure>'
            )
            crop_cells.append(
                f'<figure><img src="{it["crop"]}" onclick="zoom(this)">'
                f'<figcaption>1:1 crop · {html.escape(it["label"])}</figcaption></figure>'
            )
    blocks.append(
        f'<h2>{html.escape(row["title"])}</h2>'
        f'<p class="prompt">{html.escape(row["prompt"])}</p>'
        f'<div class="row" style="grid-template-columns:repeat({cols},1fr)">{"".join(full_cells)}</div>'
        f'<div class="row crop" style="grid-template-columns:repeat({cols},1fr)">{"".join(crop_cells)}</div>'
    )

page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3-ImageSigmaFix A/B (seed {SEED})</title><style>
:root{{--bg:#151514;--fg:#ecece8;--mut:#9a9a94;--card:#1f1f1d;--line:#33332f}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1600px;padding:16px}}
h1{{margin:.2em 0}} h2{{margin-top:2em;border-top:1px solid var(--line);padding-top:1em}}
.prompt{{color:var(--mut);font-size:13px;max-width:95ch}}
.row{{display:grid;gap:8px;margin-bottom:8px}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:6px;overflow:hidden}}
figure img{{width:100%;display:block;cursor:zoom-in}} figcaption{{padding:4px 8px;font-size:13px}}
#z{{position:fixed;inset:0;background:#000e;display:none;align-items:center;justify-content:center;cursor:zoom-out}}
#z img{{max-width:98vw;max-height:98vh}}
</style></head><body>
<h1>MiniMax-H3-Image · H3-ImageSigmaFix A/B (seed {SEED})</h1>
<p class="prompt">Comparing native MiniMax-H3-Image (6 steps euler/simple, lock_pdd_heads=True) across shifts. Second row of each case is a 1:1 native-pixel 512×512 detail crop. Click any image to zoom; arrow keys step.</p>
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
