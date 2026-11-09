# Builds ~/fizgig-page/compare.html (+ the pictures) for the Fizgig H3 Still recipe A/B (2026-11-04, fizgig-ab.sh),
# from the h3img-test.py results in ~/h3img and ~/h3img/fizgig-ab.log. Layout and viewer come from the p-h3-image page
# (passed as the template).
#   python3 -I fizgig-compare-page.py ~/fizgig-page/template.html
import json
import os
import re
import shutil
import sys

HOME = os.path.expanduser("~")
RES = os.path.join(HOME, "h3img")
OUT = os.path.join(HOME, "fizgig-page")
SRC = os.path.join(HOME, "ComfyUI/input/qi21test")

code = open(os.path.join(HOME, "h3img-test.py")).read()
ns = {}
exec(code[code.index("T2I_PROMPTS = {"):code.index("def size_for")], ns)
T2I, EDITS = ns["T2I_PROMPTS"], ns["EDITS"]

GROUPS = [  # css class, legend, edit suffix, t2i suffix, color light / dark
    ("pika", "H3 · Pika 6 steps lcm (the bot's h3), 2 MP", "_ab_pika", "_ab_pika2", "#2f6db5", "#6fa3e0"),
    ("fiz", "Fizgig recipe · turbo v4 0.38, er_sde 20 steps, 2 MP", "_ab_fiz", "_ab_fiz2", "#b5562f", "#e08a63"),
    ("pika3", "H3 · Pika 6 steps lcm, 3 MP", None, "_ab_pika3", "#1f8f99", "#5cc9d1"),
    ("fiz3", "Fizgig recipe, 3 MP", None, "_ab_fiz3", "#b0457a", "#e07fb0"),
]
CASES = ["outfit", "sign_text", "style_anime", "relight_snow", "two_cat_in_shop", "fox_tavern",
         "t2i_portrait", "t2i_bookshop", "t2i_poster", "t2i_fox", "t2i_tags_anthro", "t2i_short"]
TITLES = {"t2i_bookshop": "Bookshop (sign text)", "t2i_portrait": "Portrait (photo)", "t2i_fox": "Fox adventurer",
          "t2i_poster": "Travel poster (exact lettering)", "t2i_short": "Short prompt (4 words)",
          "t2i_tags_anthro": "Booru tags (anthro)", "outfit": "Edit: outfit", "sign_text": "Edit: sign text",
          "style_anime": "Edit: anime restyle", "relight_snow": "Edit: snowy night relight",
          "two_cat_in_shop": "Edit: two pictures (cat into shop)", "fox_tavern": "Edit: fox into a tavern"}

# "<name>: 51.1s 1440x1440 ..."; the first job after a setup change includes loading the changed models
times, last_tag = {}, None
for line in open(os.path.join(RES, "fizgig-ab.log")):
    m = re.match(r"(\S+?)(_ab_\w+): ([\d.]+)s (\d+)x(\d+)", line)
    if m:
        times[m[1] + m[2]] = f"{m[4]}×{m[5]} · {float(m[3]):.0f} s" + (" (incl. load)" if m[2] != last_tag else "")
        last_tag = m[2]

os.makedirs(OUT, exist_ok=True)
cases = []
for case in CASES:
    t2i = case.startswith("t2i_")
    prompt, refs = (T2I[case[4:]], []) if t2i else EDITS[case]
    items = []
    for r in refs:
        shutil.copy(os.path.join(SRC, r + ".png"), os.path.join(OUT, f"src_{r}.png"))
        items.append(["src", f"src_{r}.png", f"source · {r}", ""])
    for g, label, esuf, tsuf, *_ in GROUPS:
        suffix = tsuf if t2i else esuf
        if suffix is None or not os.path.exists(os.path.join(RES, case + suffix + ".png")):
            continue
        name = case + suffix
        shutil.copy(os.path.join(RES, name + ".png"), os.path.join(OUT, name + ".png"))
        items.append([g, name + ".png", label, times.get(name, "")])
    if any(i[0] != "src" for i in items):
        cases.append({"id": case, "title": TITLES[case], "prompt": prompt, "items": items})

tpl = open(sys.argv[1]).read()
light = " ".join(f"--{g}: {c};" for g, *_, c, _ in GROUPS)
dark = " ".join(f"--{g}: {d};" for g, *_, d in GROUPS)
tpl = re.sub(r"--src: #9a948a;[^\n]*", f"--src: #9a948a; {light}", tpl, count=1)
tpl = re.sub(r"--src: #77736c;[^\n]*", f"--src: #77736c; {dark}", tpl, count=1)
tpl = re.sub(r"\.src \{ --c: var\(--src\); \}[^\n]*",
             ".src { --c: var(--src); } " + " ".join(f".{g} {{ --c: var(--{g}); }}" for g, *_ in GROUPS), tpl, count=1)
tpl = re.sub(r"<title>.*?</title>", "<title>Fizgig recipe A/B</title>", tpl, count=1)
legend = "\n".join(f'    <span style="--c: var(--{g})">{label}</span>' for g, label, *_ in GROUPS)
header = f"""<header>
  <h1>Fizgig H3 Still recipe vs the bot's H3 Pika</h1>
  <p>Fizgig H3 Still's settings (github.com/shootthesound/ComfyUI-Fizgig-H3-Still): larryvrh turbo LoRA
     <code>minimax_h3_turbo_v4_step600_ema</code> at 0.38, er_sde, 20 steps, simple scheduler, against the bot's H3 Pika
     (Pika Flex LoRA 1.0, lcm on Pika's 6 sigmas). Both run on our fl2va fp8 pruned DiT with the SOL VAE, one frame,
     CFG 1, seed 42. Fizgig's own two nodes aren't used; our ComfyUI already decodes a single frame the same way. Edits
     at 2 MP in the first picture's aspect (the bot's size, and the same as Fizgig's edit workflow) with the bot's
     <code>Task:</code> opener; text to image at 2 MP and 3 MP (Fizgig: best from 3 MP up). Note: the turbo LoRA's
     adaln_proj parts don't fit the pruned DiT and are skipped (Fizgig's own workflow uses the same pruned model).
     Times are whole jobs, warm unless marked.
     Click a picture to open the viewer: ← / → flips between versions, Z or click toggles 1:1 pixels.</p>
  <div class="legend">
{legend}
    <span style="--c: var(--src)">source picture</span>
  </div>
</header>"""
tpl = re.sub(r"<header>.*?</header>", lambda m: header, tpl, count=1, flags=re.S)
tpl = re.sub(r"const CASES = \[.*?\n\];", lambda m: "const CASES = " + json.dumps(cases, indent=1, ensure_ascii=False) + ";",
             tpl, count=1, flags=re.S)
group_js = {"src": "Source", **{g: label for g, label, *_ in GROUPS}}
tpl = re.sub(r"const GROUP = \{.*?\};", lambda m: "const GROUP = " + json.dumps(group_js, ensure_ascii=False) + ";", tpl, count=1)
open(os.path.join(OUT, "compare.html"), "w").write(tpl)
print("wrote", os.path.join(OUT, "compare.html"), sum(len(c["items"]) for c in cases), "pictures")
