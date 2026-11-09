# Builds ~/edit-timing-page/compare.html (+ pictures) from edit-timing.py's ~/edit-timing/results.json, with the
# chroma-h3 page as the layout/viewer template:  python3 -I edit-timing-page.py ~/ph3-page/template.html
import html
import json
import os
import re
import shutil
import sys

HOME = os.path.expanduser("~")
RES = os.path.join(HOME, "edit-timing")
OUT = os.path.join(HOME, "edit-timing-page")
SRC = os.path.join(HOME, "ComfyUI/input/qi21test")
code = open(os.path.join(HOME, "h3img-test.py")).read()
ns = {}
exec(code[code.index("EDITS = {"):code.index("def size_for")], ns)
EDITS = ns["EDITS"]

GROUPS = [  # css class, legend, setup (edit-timing.py) or "old:<suffix>" (earlier 2 MP h3img-test.py run), colors
    ("qwen", "Qwen 2.1 base · turbo 8 steps · 1 MP (bot /edit default)", "qwen", "#5b4fc4", "#9a8ff0"),
    ("pc", "H3 chroma · 1 MP (bot model h3chroma)", "chroma", "#1f8f99", "#5cc9d1"),
    ("pc2", "H3 chroma · 2 MP (earlier run)", "old:_pc", "#2d6f8f", "#6aaed1"),
    ("p2sol", "H3 Pruna · 1 MP (Pruna LoRA + encoder, SOL VAE)", "pruna", "#b5562f", "#e08a63"),
    ("p2", "H3 Pruna · 2 MP (earlier run)", "old:_p2sol", "#9a7a1f", "#d9b65c"),
    ("p4", "H3 Pruna · 4 MP (Pruna's edit size)", "pruna4mp", "#2e8b57", "#5cc28a"),
]
OLD = {}  # earlier 2 MP results: label -> (file, "W×H · N s") from h3img-test.py's logs (warm totals, no split)
for log in ("pruna-batch.log", "pruna-batch2.log", "pruna-pc.log"):
    for line in open(os.path.join(HOME, "h3img", log)):
        m = re.match(r"(\S+): ([\d.]+)s (\d+)x(\d+)", line)
        if m:
            OLD[m[1]] = f"{m[3]}×{m[4]} · {float(m[2]):.0f} s"
TITLES = {"outfit": "Outfit", "sign_text": "Sign text", "style_anime": "Anime restyle",
          "two_cat_in_shop": "Two pictures (cat into shop)"}
data = json.load(open(os.path.join(RES, "results.json")))
R = {r["label"]: r for r in data["results"]}
first_case = data["results"][0]["case"]

os.makedirs(OUT, exist_ok=True)
cases = []
for case in TITLES:
    prompt, refs = EDITS[case]
    items = []
    for r in refs:
        shutil.copy(os.path.join(SRC, r + ".png"), os.path.join(OUT, f"src_{r}.png"))
        items.append(["src", f"src_{r}.png", f"source · {r}", ""])
    for g, label, setup, *_ in GROUPS:
        if setup.startswith("old:"):
            name = case + setup[4:]
            if name in OLD:
                shutil.copy(os.path.join(HOME, "h3img", name + ".png"), os.path.join(OUT, name + "_2mp.png"))
                items.append([g, name + "_2mp.png", label.split(" (")[0], OLD[name]])
            continue
        r = R.get(f"{case}_{setup}")
        if not r:
            continue
        shutil.copy(os.path.join(RES, r["label"] + ".png"), os.path.join(OUT, r["label"] + ".png"))
        meta = (f"{r['size'][0]}×{r['size'][1]} · {r['total']:.0f} s"
                + (" incl. loading" if case == first_case else "") + f" · diffusion {r['diffusion']:.0f} s")
        items.append([g, r["label"] + ".png", label.split(" (")[0], meta])
    cases.append({"id": case, "title": TITLES[case], "prompt": prompt, "items": items})


def row(cells, tag="td"):
    return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"


s = lambda x: f"{x:.1f}"
t1 = [row(["", "cold job", "same job warm", "loading", "diffusion", "text encoder", "VAE decode", "RAM→VRAM warm"], "th")]
for g, label, setup, *_ in GROUPS:
    if setup.startswith("old:"):
        continue
    c, w = R.get(f"{first_case}_{setup}"), R.get(f"{first_case}_{setup}_warm")
    if not (c and w):
        continue
    t1.append(row([html.escape(label.split(" (")[0]), s(c["total"]) + " s", s(w["total"]) + " s",
                   s(c["total"] - w["total"]) + " s", f"{s(w['diffusion'])} s ({w['steps']} × {w['per_step']:.2f})",
                   s(w["encode"]) + " s", s(w["decode"]) + " s", f"{w['ram_to_vram_gb']:.0f} GB"]))
t2 = [row([""] + [TITLES[c] for c in TITLES], "th")]
for g, label, setup, *_ in GROUPS:
    cells = []
    for case in TITLES:
        if setup.startswith("old:"):
            old = OLD.get(case + setup[4:])
            cells.append(old.split(" · ")[1] if old else "–")
            continue
        r = R.get(f"{case}_{setup}_warm" if case == first_case else f"{case}_{setup}")
        cells.append(f"{r['total']:.0f} s <small>(diffusion {r['diffusion']:.0f})</small>" if r else "–")
    t2.append(row([html.escape(label.split(" (")[0])] + cells))
tables = (f'<table class="timing">{"".join(t1)}</table>'
          f'<p>Warm job time per case (all models already loaded):</p><table class="timing">{"".join(t2)}</table>')

tpl = open(sys.argv[1]).read()
light = " ".join(f"--{g}: {c};" for g, _, _, c, _ in GROUPS)
dark = " ".join(f"--{g}: {d};" for g, _, _, _, d in GROUPS)
tpl = re.sub(r"--src: #9a948a;[^\n]*", f"--src: #9a948a; {light}", tpl, count=1)
tpl = re.sub(r"--src: #77736c;[^\n]*", f"--src: #77736c; {dark}", tpl, count=1)
tpl = re.sub(r"\.src \{ --c: var\(--src\); \}[^\n]*",
             ".src { --c: var(--src); } " + " ".join(f".{g} {{ --c: var(--{g}); }}" for g, *_ in GROUPS)
             + " table.timing { border-collapse: collapse; margin: 8px 0 14px; font-size: 14px; }"
             + " table.timing th, table.timing td { padding: 4px 10px; border-bottom: 1px solid rgba(128,128,128,.3);"
             + " text-align: left; white-space: nowrap; } .tablewrap { overflow-x: auto; }", tpl, count=1)
tpl = re.sub(r"<title>.*?</title>", "<title>Edit speed test</title>", tpl, count=1)
legend = "\n".join(f'    <span style="--c: var(--{g})">{label}</span>' for g, label, *_ in GROUPS)
header = f"""<header>
  <h1>Edits: Qwen 2.1 base vs H3 chroma vs H3 Pruna</h1>
  <p>4 edit cases at seed 42 on the V100, in the first picture's aspect: Qwen at its ~1 MP, H3 at 1 and 2 MP, and
     Pruna also at 4 MP the way its edit workflow does it (picture 1 scaled to 4 MP with lanczos first; Pruna's
     README says edits work best at 4 or 8 MP). The 2 MP cards come from the earlier run (same prompts and seed; times
     are whole warm jobs, not split). Each model set starts unloaded
     (ComfyUI /free, model files not in the OS cache), so its first job ({TITLES[first_case].lower()}) includes loading
     everything from disk; that job then runs again warm. "Loading" = cold minus warm. "Diffusion" = the sampling
     steps alone, from ComfyUI's per-step progress events. RAM→VRAM is what still moves between system RAM and the GPU
     during a warm job (H3's 21 GB DiT and its text encoder don't both fit in 32 GB of VRAM).
     Click a picture to open the viewer: ← / → flips between versions, Z or click toggles 1:1 pixels.</p>
  <div class="tablewrap">{tables}</div>
  <div class="legend">
{legend}
    <span style="--c: var(--src)">source picture</span>
  </div>
</header>"""
tpl = re.sub(r"<header>.*?</header>", lambda m: header, tpl, count=1, flags=re.S)
tpl = re.sub(r"const CASES = \[.*?\n\];", lambda m: "const CASES = " + json.dumps(cases, indent=1, ensure_ascii=False) + ";",
             tpl, count=1, flags=re.S)
group_js = {"src": "Source", **{g: label.split(" (")[0] for g, label, *_ in GROUPS}}
tpl = re.sub(r"const GROUP = \{.*?\};", lambda m: "const GROUP = " + json.dumps(group_js, ensure_ascii=False) + ";", tpl, count=1)
open(os.path.join(OUT, "compare.html"), "w").write(tpl)
print("wrote", os.path.join(OUT, "compare.html"), sum(len(c["items"]) for c in cases), "pictures")
