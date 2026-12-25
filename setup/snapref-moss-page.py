# Comparison page for setup/snapref-moss-test.py: python snapref-moss-page.py  (on the server, in ~/snapref-moss)
# writes page/index.html next to the pictures; copied to outputs/snapref-moss-2026-12-24 on the PC.
import html
import json
import os
import shutil

P = os.path.expanduser("~/snapref-moss/page")
R = os.path.expanduser("~/snapref-v3/page")
for r in ("oc", "boy", "fox", "wolf", "ink", "wc"):
    shutil.copy(f"{R}/ref_{r}.jpg", f"{P}/ref_{r}.jpg")
for r in ("knight", "witch"):
    shutil.copy(f"{P}/extra_{r}.jpg", f"{P}/ref_{r}.jpg")
dt = {}
for line in open(f"{P}/results.jsonl"):
    j = json.loads(line)
    dt[j["name"]] = j["dt"]
REC = [("anima", "Anima + SnapRef v3, full (bot default today)"), ("base4", "MOSS Base + 4-step LoRA"),
       ("base28", "MOSS Base, 28 steps (author's recipe)"), ("sft4", "MOSS SFT, 4 steps"),
       ("porn4", "PornMaster, 4 steps"), ("krom8", "Kromoss, 8 steps"), ("base8", "MOSS Base + 8-step LoRA")]


def row(title, refs, stem):
    cells = ""
    for k, label in REC:
        n = f"{stem}_{k}"
        if os.path.exists(f"{P}/{n}.jpg"):
            cells += (f'<figure><img loading="lazy" src="{n}.jpg" onclick="zoom(this)"><figcaption><b>{html.escape(label)}</b>'
                      f' · {dt.get(n, "?")} s</figcaption></figure>')
    refs = "".join(f'<img class="ref" src="ref_{r}.jpg" onclick="zoom(this)">' for r in refs)
    return f'<h3>{html.escape(title)}</h3><div class="refs">{refs}</div><div class="row">{cells}</div>' if cells else ""


NAMES = {"oc": "officer", "boy": "boy with glasses", "fox": "fox", "wolf": "wolf"}
body = "<h2>1. One character</h2>"
for c in NAMES:
    for s, sl in (("cafe", "in a cafe"), ("jump", "jumping, low angle")):
        body += row(f"{NAMES[c]}, {sl}", [c], f"one_{c}_{s}")
body += "<h2>2. Two different characters</h2>"
for k, rs in (("ocboy", ["oc", "boy"]), ("wolffox", ["wolf", "fox"])):
    for seed in (60, 61):
        body += row(f"{' + '.join(NAMES[r] for r in rs)}, seed {seed}", rs, f"two_{k}_{seed}")
body += "<h2>3. Three and four characters</h2>"
for n, rs in ((3, ["oc", "boy", "fox"]), (4, ["oc", "boy", "fox", "wolf"])):
    for seed in (70, 71):
        body += row(f"{n} characters, seed {seed}", rs, f"group{n}_{seed}")
body += "<h2>4. Style, and character + style in one picture</h2>"
body += row("no style picture (baseline)", [], "style_none")
for s, sl in (("ink", "ink drawing"), ("wc", "watercolour")):
    body += row(f"style only: {sl}", [s], f"style_{s}")
    body += row(f"officer + style: {sl}", ["oc", s], f"mix_{s}")
body += row("officer, Character & Style mode (copies the picture's own style too)", ["oc"], "cs_oc")
body += "<h2>5. How many characters? (3 to 6, one picture each)</h2><p>First row: one feature per person. Second row: every outfit named too.</p>"
for k, rs in (("3a", ["oc", "boy", "knight"]), ("3b", ["oc", "fox", "wolf"]), ("4a", ["oc", "boy", "knight", "witch"]),
              ("4b", ["oc", "boy", "fox", "wolf"]), ("5", ["oc", "boy", "fox", "wolf", "knight"]),
              ("6", ["oc", "boy", "fox", "wolf", "knight", "witch"])):
    for part, words in (("count", "one feature each"), ("named", "outfits named")):
        for seed in (90, 91, 92):
            body += row(f"{len(rs)} characters, {words}, seed {seed}", rs, f"{part}_{k}_{seed}")
body += row("4 characters, outfits named, no pictures at all", [], "named_4b_noref")
body += "<h2>6. Style strength, and character / style split</h2>"
for s, sl in (("ink", "ink drawing"), ("wc", "watercolour")):
    for v in ("250", "300", "350"):
        body += row(f"{sl} alone, strength {int(v) / 200:g}", [s], f"mid_{s}_{v}")
    body += row(f"{sl} alone, strength 2", [s], f"strong_{s}_s4")
    for a, b in ((40, 60), (40, 100), (60, 150), (40, 200), (100, 200)):
        body += row(f"officer + {sl}: character {a / 100:g}, style {b / 100:g}", ["oc", s], f"split_{s}_c{a}s{b}")
body += "<h2>7. Style on the 28-step recipe (what the bot uses)</h2>"
for s, sl in (("ink", "ink drawing"), ("wc", "watercolour")):
    body += row(f"{sl} alone, strength 1 (lighter)", [s], f"style_{s}")
    for v in ("150", "200"):
        body += row(f"{sl} alone, strength {int(v) / 100:g}", [s], f"o28_{s}_{v}")
    body += row(f"officer + {sl}: character 1, style 1 (lighter)", ["oc", s], f"mix_{s}")
    for a, b in ((100, 150), (100, 200), (60, 150)):
        body += row(f"officer + {sl}: character {a / 100:g}, style {b / 100:g}", ["oc", s], f"m28_{s}_c{a}s{b}")
body += "<h2>8. The bot's own jobs on the live server</h2><div class='row' style='grid-template-columns:repeat(auto-fill,minmax(420px,1fr))'>"
for n, label in (("live_pier", "officer + ink on a pier: style 1.0 (lighter) / 1.25 / 1.5 (stronger), two seeds"),
                 ("live_both", "same scene at style 2.0: copies the ink picture's courtyard and armor, so not used"),
                 ("live_six_fast", "six characters in a busier scene, 4 steps: the wolf became a wolf-eared girl"),
                 ("live_six_style_full", "six characters + ink picture at 2.0, 28 steps, 78 s"),
                 ("live_up", "two characters from fresh uploads, 11 s")):
    body += f'<figure><img loading="lazy" src="{n}.jpg" onclick="zoom(this)"><figcaption>{html.escape(label)}</figcaption></figure>'
body += "</div>"
open(f"{P}/index.html", "w").write(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SnapRef Moss v4 on the V100</title><style>
:root{{--bg:#151514;--fg:#ecece8;--mut:#a3a39c;--card:#1f1f1d;--line:#33332f}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1900px;padding:16px}}
h2{{margin-top:2em;border-top:1px solid var(--line);padding-top:1em}} h3{{margin:1.4em 0 .4em;font-size:15px}} p{{color:var(--mut);max-width:90ch}}
.refs{{display:flex;gap:8px;margin-bottom:8px}} .ref{{height:150px;border-radius:6px;cursor:zoom-in}}
.row{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:8px}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:6px;overflow:hidden}}
figure img{{width:100%;display:block;cursor:zoom-in}} figcaption{{padding:4px 8px;font-size:13px}}
#z{{position:fixed;inset:0;background:#000e;display:none;align-items:center;justify-content:center;cursor:zoom-out}} #z img{{max-width:98vw;max-height:98vh}}
</style></head><body><h1>SnapRef Moss v4 on the V100</h1>
<p>Same seed across a row. Small pictures on top are the references. The first job of a model includes loading it; parts 3
and 4 ran on the 16 GB card, partly while the 32 GB card was busy too. Click to zoom, arrow keys to step.</p>{body}
<div id="z" onclick="this.style.display='none'"><img alt=""></div><script>
const im=[...document.querySelectorAll('figure img,.ref')],z=document.getElementById('z');let c=0;
function zoom(e){{c=im.indexOf(e);z.firstChild.src=e.src;z.style.display='flex'}}
addEventListener('keydown',e=>{{if(z.style.display!='flex')return;if(e.key=='Escape')z.style.display='none';
const d=e.key=='ArrowRight'?1:e.key=='ArrowLeft'?-1:0;if(d&&im[c+d])zoom(im[c+d])}})</script></body></html>""")
print("page written")
