# Builds outputs/pdmd-2026-11-07/compare.html from the pdmd-test.py results (run on the server, then copy the
# folder to the PC). Each result goes in as a JPEG q93 (8 MP PNGs are ~15 MB) plus a same-region 1:1 crop strip.
#   ~/ComfyUI/venv/bin/python -I pdmd-compare-page.py   -> ~/pdmd-page/
import html
import json
import os
import shutil

from PIL import Image

HOME = os.path.expanduser("~")
RES = os.path.join(HOME, "pdmd-test")
OUT = os.path.join(HOME, "pdmd-page")
SRC = os.path.join(HOME, "ComfyUI/input/qi21test")

code = open(os.path.join(HOME, "pdmd-test.py")).read()
ns = {}
exec(code[code.index("CASES = {"):code.index("def aspect")], ns)
CASES, CONFIGS = ns["CASES"], ns["CONFIGS"]
LABELS = {
    "chroma_2mp": "Today: H3 · Pika + chroma (bot h3chroma), 2 MP, 6 steps",
    "pdmd_s2_3mp": "pDMD 2 steps · 3 MP", "pdmd_s3_3mp": "pDMD 3 steps · 3 MP", "pdmd_s4_3mp": "pDMD 4 steps · 3 MP",
    "pruna_pdmd_s4_3mp": "Pruna LoRA + pDMD 4 steps · 3 MP",
    "pdmd_s2_8mp": "pDMD 2 steps · 8 MP", "pdmd_s3_8mp": "pDMD 3 steps · 8 MP", "pdmd_s4_8mp": "pDMD 4 steps · 8 MP",
    "detail_s2": "pDMD 2 steps 2 MP draft → Regenerate-2K detail pass · 8 MP (σ0 0.7)",
}
TITLES = {"t2i_poster": "Text to image: travel poster (exact lettering)", "t2i_fox": "Text to image: fox adventurer",
          "outfit": "Edit: outfit", "sign_text": "Edit: sign text", "style_anime": "Edit: anime restyle",
          "two_cat_in_shop": "Edit: two pictures (cat into shop)"}
CROP = {  # relative centre of the 1:1 crop per case (a detail-heavy spot)
    "t2i_poster": (0.5, 0.12), "t2i_fox": (0.5, 0.32), "outfit": (0.5, 0.35), "sign_text": (0.5, 0.2),
    "style_anime": (0.5, 0.3), "two_cat_in_shop": (0.3, 0.6)}

results = {}
for line in open(os.path.join(RES, "results.jsonl")):
    r = json.loads(line)
    results[(r["config"], r["case"])] = r  # last run wins

os.makedirs(OUT, exist_ok=True)
sections = []
for case, (prompt, refs) in CASES.items():
    cells = []
    for r in refs:
        shutil.copy(os.path.join(SRC, r + ".png"), os.path.join(OUT, f"src_{r}.png"))
        cells.append(f'<figure class="src"><a href="src_{r}.png"><img src="src_{r}.png" loading="lazy"></a>'
                     f'<figcaption>source · {r}</figcaption></figure>')
    for cfg in CONFIGS:
        r = results.get((cfg, case))
        if not r:
            continue
        im = Image.open(os.path.join(RES, cfg, case + ".png")).convert("RGB")
        name = f"{case}__{cfg}.jpg"
        im.save(os.path.join(OUT, name), quality=93)
        # 1:1 crop of the same relative spot: 512 px of a ~3 MP-equivalent view (scaled so every size compares)
        cx, cy = CROP[case]
        s = (im.width * im.height / (3 * 2**20)) ** 0.5  # px per "3 MP pixel"
        half = int(256 * s)
        x, y = int(cx * im.width), int(cy * im.height)
        box = (max(0, x - half), max(0, y - half), min(im.width, x + half), min(im.height, y + half))
        im.crop(box).resize((512, 512), Image.LANCZOS).save(os.path.join(OUT, f"crop_{name}"), quality=93)
        native = im.crop((max(0, x - 256), max(0, y - 256), min(im.width, x + 256), min(im.height, y + 256)))
        native.save(os.path.join(OUT, f"px_{name}"), quality=93)
        cap = f'{html.escape(LABELS[cfg])}<br><b>{r["secs"]:.0f} s</b> · {r["size"][0]}×{r["size"][1]}'
        extra = ""
        if os.path.exists(os.path.join(RES, cfg, case + "_draft.png")):
            d = Image.open(os.path.join(RES, cfg, case + "_draft.png")).convert("RGB")
            d.save(os.path.join(OUT, f"draft_{name}"), quality=93)
            extra = f' · <a href="draft_{name}">draft</a>'
        cells.append(f'<figure data-cfg="{cfg}"><a href="{name}"><img src="{name}" loading="lazy"></a>'
                     f'<div class="crops"><a href="crop_{name}"><img src="crop_{name}" loading="lazy" '
                     f'title="same region, scaled to a common size"></a><a href="px_{name}"><img src="px_{name}" '
                     f'loading="lazy" title="512 px at 100%"></a></div><figcaption>{cap}{extra}</figcaption></figure>')
    sections.append(f'<section><h2>{html.escape(TITLES[case])}</h2><p class="prompt">{html.escape(prompt)}</p>'
                    f'<div class="grid">{"".join(cells)}</div></section>')

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>pDMD H3 test</title><style>
:root{{--bg:#f6f5f2;--fg:#1d1d1b;--muted:#6b6a66;--card:#fff;--line:#dedcd6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#ecebe7;--muted:#9c9a94;--card:#21211f;--line:#34332f}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0;padding:16px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:17px;margin:28px 0 4px}}
.prompt{{color:var(--muted);margin:0 0 10px;max-width:1100px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px}}
figure img{{width:100%;display:block;border-radius:4px}}
.crops{{display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-top:4px}}
figcaption{{font-size:13px;color:var(--muted);margin-top:4px}} figcaption b{{color:var(--fg)}}
a{{color:inherit}}
</style></head><body><h1>pDMD 2-step LoRA on H3 stills · 2026-11-07</h1>
<p class="prompt">Seed 42, our graph (fl2va fp8, 32B encoder, SOL VAE, reference node, bot prompt wrapping). Under each
result: left = the same region scaled to a common size, right = 512 px at 100%. Times are ComfyUI execution time; the
first job of each column includes loading/patching models.</p>
{"".join(sections)}<script src="viewer.js"></script></body></html>"""
open(os.path.join(OUT, "compare.html"), "w").write(page)
# click-to-view overlay with arrow keys (setup/pdmd-compare-viewer.js; kept next to this script)
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdmd-compare-viewer.js"),
            os.path.join(OUT, "viewer.js"))
print("wrote", OUT)
