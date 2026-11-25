# Compare page for SnapRef v1a vs v2a (snapref-v2a.sh, 2026-11-10).
#   ~/ComfyUI/venv/bin/python -I snapref-v2a-page.py  -> ~/snapref-v2a-page/index.html + JPEGs
import html
import json
import os
import re

from PIL import Image

HOME = os.path.expanduser("~")
SRC = os.path.join(HOME, "ComfyUI/output/animaref")
INP = os.path.join(HOME, "ComfyUI/input")
OUT = os.path.join(HOME, "snapref-v2a-page")
os.makedirs(OUT, exist_ok=True)

CHARS = [("oc", "Officer OC on animaika", "v100_ref_oc.png"), ("no", "Officer OC on novaOrange", "v100_ref_oc.png"),
         ("boy", "Boy with glasses on novaOrange", "v100_ref_boy.png"),
         ("wolf", "Anthro wolf on novaFurry", "v100_ref_wolf.png")]
SCENES = ["Cafe, day", "Rainy neon street, night", "Beach at sunset, waving",
          "Campfire at night (lighting test)", "Jumping, from below, dutch angle (pose test)"]
COLS = [("v1a", "v1a full"), ("v2a", "v2a full"), ("v1a_turbo", "v1a turbo"), ("v2a_turbo", "v2a turbo")]

times = {}
for line in open(os.path.join(HOME, "snapref-v2a.log")):
    if line.startswith("RESULT "):
        r = json.loads(line[7:])
        times[r["tag"]] = (r["total_s"], r["error"])


def jpg(src, name, maxh=1216):
    im = Image.open(src).convert("RGB")
    if im.height > maxh:
        im = im.resize((round(im.width * maxh / im.height), maxh), Image.LANCZOS)
    im.save(os.path.join(OUT, name), quality=92)
    return name


def find(tag):
    files = sorted(f for f in os.listdir(SRC) if re.fullmatch(re.escape(tag) + r"_\d+_\.png", f))
    return os.path.join(SRC, files[-1]) if files else None


rows = []
for key, cname, ref in CHARS:
    refimg = jpg(os.path.join(INP, ref), f"ref_{key}.jpg", 600)
    rows.append(f'<h2>{html.escape(cname)}</h2><div class="refrow"><img src="{refimg}" class="ref" '
                f'onclick="zoom(this)"><span>reference</span></div>')
    for i, scene in enumerate(SCENES, 1):
        cells = []
        for suf, label in COLS:
            tag = f"s2_{key}_s{i}_{suf}"
            p = find(tag)
            t, err = times.get(tag, (None, []))
            if p:
                cells.append(f'<figure><img src="{jpg(p, tag + ".jpg")}" loading="lazy" onclick="zoom(this)">'
                             f'<figcaption><b>{label}</b> · {t} s</figcaption></figure>')
            else:
                cells.append(f'<figure class="miss"><figcaption><b>{label}</b> missing {html.escape(str(err))}'
                             f'</figcaption></figure>')
        rows.append(f'<h3>{i}. {html.escape(scene)}</h3><div class="row">{"".join(cells)}</div>')


def med(suffix):
    v = sorted(t for tag, (t, e) in times.items() if tag.endswith(suffix) and not e)
    return v[len(v) // 2] if v else "?"


summary = (f"Median job time: v1a full {med('_v1a')} s, v2a full {med('_v2a')} s, "
           f"v1a turbo {med('_v1a_turbo')} s, v2a turbo {med('_v2a_turbo')} s.")
page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SnapRef v1a vs v2a</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e2e2dc}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--fg:#ecece8;--mut:#9a9a94;--card:#1f1f1d;--line:#33332f}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1500px;padding:16px}}
h1{{margin:.2em 0}} h2{{margin-top:2em;border-top:1px solid var(--line);padding-top:1em}} h3{{margin:1.2em 0 .4em;font-size:1em;color:var(--mut)}}
p{{color:var(--mut);max-width:70ch}}
.row{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}}
@media (max-width:700px){{.row{{grid-template-columns:repeat(2,1fr)}}}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:6px;overflow:hidden}}
figure img{{width:100%;display:block;cursor:zoom-in}} figcaption{{padding:4px 8px;font-size:13px}}
.miss{{min-height:120px}} .refrow{{display:flex;align-items:end;gap:8px}} .ref{{height:220px;border-radius:6px;cursor:zoom-in}}
#z{{position:fixed;inset:0;background:#000d;display:none;align-items:center;justify-content:center;cursor:zoom-out}}
#z img{{max-width:98vw;max-height:98vh}}
</style></head><body>
<h1>SnapRef v1a vs v2a</h1>
<p>Same reference, seed and settings in each row (mode cs, strength 0, no separate reference guidance); only the
adapter weights change. Full = 30 steps er_sde CFG 4.5, turbo = the bot's fast recipe (turbo LoRA 0.6, 14 steps,
CFG 1). Scenes 4 and 5 test how well the character fits a scene with strong lighting or an unusual camera.
{summary} Click a picture to enlarge, arrow keys step through.</p>
{"".join(rows)}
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
print("wrote", OUT, len(times), "results")
