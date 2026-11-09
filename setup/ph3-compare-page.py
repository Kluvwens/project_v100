# Builds ~/ph3-page/compare.html (+ the pictures) for the p-h3-image LoRA test (2026-11-03), from the h3img-test.py
# results in ~/h3img and their logs. Layout and viewer come from the chroma-h3 page (passed as the template).
#   python3 -I ph3-compare-page.py ~/ph3-page/template.html
import json
import os
import re
import shutil
import sys

HOME = os.path.expanduser("~")
RES = os.path.join(HOME, "h3img")
OUT = os.path.join(HOME, "ph3-page")
SRC = os.path.join(HOME, "ComfyUI/input/qi21test")
sys.path.insert(0, HOME)

# test prompts, read from h3img-test.py without running it
code = open(os.path.join(HOME, "h3img-test.py")).read()
ns = {}
exec(code[code.index("T2I_PROMPTS = {"):code.index("def size_for")], ns)
T2I, EDITS = ns["T2I_PROMPTS"], ns["EDITS"]

GROUPS = [  # css class, legend, file suffix, color light / dark
    ("pika", "H3 · Pika (the bot today)", None, "#2f6db5", "#6fa3e0"),
    ("pc", "H3 · Pika + chroma 1.0 (bot model h3chroma)", "_pc", "#1f8f99", "#5cc9d1"),
    ("p1", "Pruna LoRA · our encoder + SOL VAE (route 1)", "_p1", "#b5562f", "#e08a63"),
    ("p1c", "Pruna LoRA · our encoder via Pruna's node + SOL VAE", "_p1c", "#8a6d1f", "#d9ad4f"),
    ("p1pv", "Pruna LoRA · our encoder via Pruna's node + Pruna VAE", "_p1pv", "#b0457a", "#e07fb0"),
    ("p2", "Pruna LoRA · Pruna encoder + Pruna VAE (route 2, as shipped)", "_p2", "#2e8b57", "#5cc28a"),
    ("p2sol", "Pruna LoRA · Pruna encoder + SOL VAE", "_p2sol", "#7a4fb5", "#b08ae0"),
]
PIKA_FILE = {"style_anime": "style_anime_refpika", "two_cat_in_shop": "two_cat_in_shop_pika_s42"}
CASES = ["t2i_bookshop", "t2i_portrait", "t2i_fox", "t2i_poster", "t2i_short", "t2i_tags_anthro",
         "outfit", "sign_text", "style_anime", "two_cat_in_shop"]
TITLES = {"t2i_bookshop": "Bookshop (sign text)", "t2i_portrait": "Portrait (photo)", "t2i_fox": "Fox adventurer",
          "t2i_poster": "Travel poster (exact lettering)", "t2i_short": "Short prompt (4 words)",
          "t2i_tags_anthro": "Booru tags (anthro)", "outfit": "Edit: outfit", "sign_text": "Edit: sign text",
          "style_anime": "Edit: anime restyle", "two_cat_in_shop": "Edit: two pictures (cat into shop)"}

# times: "<name>: 51.1s 1440x1440 ..."; the first job of each run includes loading the changed models
times = {}
for log in ("pruna-route1.log", "pruna-batch.log", "pruna-batch2.log", "pruna-pc.log"):
    first = True
    for line in open(os.path.join(RES, log)):
        if line.startswith("##"):
            first = True
            continue
        m = re.match(r"(\S+): ([\d.]+)s (\d+)x(\d+)", line)
        if m:
            times[m[1]] = f"{m[3]}×{m[4]} · {float(m[2]):.0f} s" + (" (incl. load)" if first else "")
            first = False

os.makedirs(OUT, exist_ok=True)
cases = []
for case in CASES:
    t2i = case.startswith("t2i_")
    prompt, refs = (T2I[case[4:]], []) if t2i else EDITS[case]
    items = []
    for r in refs:
        shutil.copy(os.path.join(SRC, r + ".png"), os.path.join(OUT, f"src_{r}.png"))
        items.append(["src", f"src_{r}.png", f"source · {r}", ""])
    for g, _, suffix, *_ in GROUPS:
        name = PIKA_FILE.get(case, case + "_pika") if suffix is None else case + suffix
        path = os.path.join(RES, name + ".png")
        if not os.path.exists(path):
            continue
        shutil.copy(path, os.path.join(OUT, name + ".png"))
        meta = ("6 steps lcm" if suffix is None else "6 steps lcm · " + times.get(name, "") if g == "pc"
                else "8 steps euler · " + times.get(name, ""))
        items.append([g, name + ".png", dict((x[0], x[1]) for x in GROUPS)[g].split(" (")[0], meta])
    cases.append({"id": case, "title": TITLES[case], "prompt": prompt, "items": items})

tpl = open(sys.argv[1]).read()
light = " ".join(f"--{g}: {c};" for g, _, _, c, _ in GROUPS)
dark = " ".join(f"--{g}: {d};" for g, _, _, _, d in GROUPS)
tpl = re.sub(r"--src: #9a948a;[^\n]*", f"--src: #9a948a; {light}", tpl, count=1)
tpl = re.sub(r"--src: #77736c;[^\n]*", f"--src: #77736c; {dark}", tpl, count=1)
tpl = re.sub(r"\.src \{ --c: var\(--src\); \}[^\n]*",
             ".src { --c: var(--src); } " + " ".join(f".{g} {{ --c: var(--{g}); }}" for g, *_ in GROUPS), tpl, count=1)
tpl = re.sub(r"<title>.*?</title>", "<title>p-h3-image LoRA test</title>", tpl, count=1)
legend = "\n".join(f'    <span style="--c: var(--{g})">{label}</span>' for g, label, *_ in GROUPS)
header = f"""<header>
  <h1>PrunaAI p-h3-image LoRA on our H3</h1>
  <p>The 2 GB p-h3-image LoRA (huggingface.co/PrunaAI/P-H3-Image-Comfy) on the bot's fl2va fp8 DiT, with Pruna's
     settings: bypass LoRA loader at 1.0, euler on its 8 sigmas, shifts 1/1, CFG 1, no prompt upsampler. Four ways to
     feed it: our H3 text encoder or Pruna's Qwen3-VL-4B one, and the SOL VAE or Pruna's single-frame VAE (Pruna's
     parts load through the ph3_image custom node, a port of ComfyUI commit 576b642e). Route 1 runs our encoder
     through MiniMaxH3ReferenceToVideo at length 1 like the bot (no extra files or node); the other cards use Pruna's
     p-h3-image Conditioning node (Pruna's VAE only decodes the single latent frame that node makes). 2 MP
     (1440×1440 or the source's aspect), seed 42. The blue card is the bot's H3 Pika result for the same prompt and seed
     (older run), the teal card Pika + chroma 1.0 (bot model h3chroma), rendered now with the same prompts as the
     Pruna cards (no <code>Task:</code> opener).
     Click a picture to open the viewer: ← / → flips between versions, Z or click toggles 1:1 pixels.</p>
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
