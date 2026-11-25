# Builds ~/h3image-page/compare.html (+ the pictures as JPEG q93) for the official MiniMax-H3-Image test (2026-11-10),
# from the h3img-test.py results in ~/h3img: the new model (_h3i) next to the bot's H3 Pika and Pika + chroma stills
# (older runs, same prompts and seed 42). Layout and viewer come from an earlier compare page (the template).
#   python3 -I h3image-compare-page.py template.html
import json
import os
import re
import sys

from PIL import Image

HOME = os.path.expanduser("~")
RES = os.path.join(HOME, "h3img")
OUT = os.path.join(HOME, "h3image-page")
SRC = os.path.join(HOME, "ComfyUI/input/qi21test")

code = open(os.path.join(HOME, "h3img-test.py")).read()
ns = {}
exec(code[code.index("T2I_PROMPTS = {"):code.index("def size_for")], ns)
T2I, EDITS = ns["T2I_PROMPTS"], ns["EDITS"]

GROUPS = [  # css class, legend, candidate file suffixes (first found wins), color light / dark, sampling note
    # *_pikanow / *_pcnow: re-run 2026-11-10 after the ComfyUI update so the times compare; older files as fallback
    ("pika", "H3 · Pika (bot model h3)", ["_pikanow", "_pika", "_refpika", "_pika_s42"], "#2f6db5", "#6fa3e0",
     "6 steps lcm"),
    ("pc", "H3 · Pika + chroma 1.0 (bot model h3chroma)", ["_pcnow", "_pc", "_refpikachroma", "_pikachroma"],
     "#1f8f99", "#5cc9d1", "6 steps lcm"),
    ("h3i2", "MiniMax-H3-Image at 2 MP (the bot's H3 size)", ["_h3i2mp"], "#8a6d1f", "#d9ad4f", "6 steps euler"),
    ("h3i2s7", "MiniMax-H3-Image at 2 MP, seed 7 (retry)", ["_h3i2mp_s7"], "#7a5a14", "#c99a3c", "6 steps euler"),
    ("h3ic", "MiniMax-H3-Image + chroma 1.0 at 2 MP", ["_h3ic"], "#5d7a1f", "#a3c45a", "6 steps euler"),
    ("h3i", "MiniMax-H3-Image at 4 MP (template size)", ["_h3i"], "#b5562f", "#e08a63", "6 steps euler"),
    # 8 cases only (t2i bookshop, portrait, wolf, tags; edits outfit, sign_text, style_anime, fox_tavern);
    # with chroma only t2i_wolf, t2i_tags, style_anime, fox_tavern
    ("h3i8", "MiniMax-H3-Image at 8 MP", ["_h3i8mp"], "#9c3f7a", "#d77fb5", "6 steps euler"),
    ("h3i16", "MiniMax-H3-Image at 16 MP (the card's best size)", ["_h3i16mp"], "#6a4fb0", "#a58ee6",
     "6 steps euler"),
    ("h3ic16", "MiniMax-H3-Image + chroma at 16 MP", ["_h3ic16mp"], "#a1452f", "#e0866e", "6 steps euler"),
]
# (the first batch's 1 MP edits, *_h3i1mp in ~/h3img, are left off: 1 MP is known to be weak for H3)
CASES = ["t2i_bookshop", "t2i_poster", "t2i_portrait", "t2i_fox", "t2i_dragon", "t2i_wolf", "t2i_tags",
         "t2i_tags_anthro", "t2i_short",
         "outfit", "sign_text", "relight_snow", "remove_cat", "style_watercolor", "style_anime", "background",
         "add_object", "label_text", "two_cat_in_shop", "fox_tavern", "wolf_campfire", "two_person_teashop",
         # new follow-up (H3-Image vs Pika + chroma only); the edits use one of those pictures as the source:
         # fisherman = Pika + chroma's, otter = H3-Image's, the same picture for both models
         "t2i_fisherman", "t2i_otter", "fisherman_catch", "otter_customer"]
TITLES = {"t2i_bookshop": "Bookshop (sign text)", "t2i_poster": "Travel poster (exact lettering)",
          "t2i_portrait": "Portrait (photo)", "t2i_fox": "Fox adventurer", "t2i_dragon": "Anthro dragon mechanic",
          "t2i_wolf": "Anthro wolf ranger", "t2i_tags": "Booru tags", "t2i_tags_anthro": "Booru tags (anthro)",
          "t2i_short": "Short prompt (4 words)", "outfit": "Edit: outfit", "sign_text": "Edit: sign text",
          "relight_snow": "Edit: relight to snowy night", "remove_cat": "Edit: remove the cat",
          "style_watercolor": "Edit: watercolor restyle", "style_anime": "Edit: anime restyle",
          "background": "Edit: new background", "add_object": "Edit: add objects", "label_text": "Edit: label text",
          "two_cat_in_shop": "Edit: two pictures (cat into shop)", "fox_tavern": "Edit: character into a new scene",
          "wolf_campfire": "Edit: character into a new scene (wolf)",
          "two_person_teashop": "Edit: two pictures (woman into tea shop)",
          "t2i_fisherman": "New: fisherman (photo)", "t2i_otter": "New: otter baker (illustration)",
          "fisherman_catch": "New edit: fisherman holds up a fish (source: Pika + chroma's picture)",
          "otter_customer": "New edit: add a hedgehog customer (source: H3-Image's picture)"}

# times: "<name>: 27.3s 2048x2048 ..."; the batch ran right after the first two runs, with the models already loaded
# (h3i-batch-1mp.log: the first batch, whose edits came out at 1 MP and were renamed to *_h3i1mp)
times, first = {}, False
for log, rename in (("h3i-batch-1mp.log", "_h3i1mp"), ("h3i-batch-edits.log", None), ("h3i-batch-2mp.log", None),
                   ("h3i-batch-bigmp.log", None), ("h3i-batch-chroma.log", None), ("h3i-batch-pika.log", None),
                   ("h3i-batch-new.log", None)):
    if not os.path.exists(os.path.join(HOME, log)):
        continue
    for line in open(os.path.join(HOME, log)):
        m = re.match(r"(\S+): ([\d.]+)s (\d+)x(\d+)", line)
        if m and float(m[2]) > 0:  # 0.0 s = ComfyUI cache hit (the job had already run for a stopped client)
            name = m[1] if rename is None or m[1].startswith("t2i_") else m[1][:-len("_h3i")] + rename
            times[name] = f"{m[3]}×{m[4]} · {float(m[2]):.0f} s" + (" (incl. load)" if first else "")
            first = False
for name in ("t2i_bookshop_h3i", "t2i_poster_h3i"):  # first two runs, before the batch
    times.setdefault(name, "2048×2048 · " + ("46 s (incl. load)" if "bookshop" in name else "27 s"))


def save_jpg(src, name):
    Image.open(src).convert("RGB").save(os.path.join(OUT, name), quality=93)
    return name


os.makedirs(OUT, exist_ok=True)
cases = []
for case in CASES:
    prompt, refs = (T2I[case[4:]], []) if case.startswith("t2i_") else EDITS[case]
    items = [["src", save_jpg(os.path.join(SRC, r + ".png"), f"src_{r}.jpg"), f"source · {r}", ""] for r in refs]
    for g, label, suffixes, _, _, note in GROUPS:
        name = next((case + s for s in suffixes if os.path.exists(os.path.join(RES, case + s + ".png"))), None)
        if name is None:
            continue
        size = Image.open(os.path.join(RES, name + ".png")).size
        meta = times.get(name, f"{size[0]}×{size[1]}" + ("" if g.startswith("h3i") else " · older run, no time"))
        items.append([g, save_jpg(os.path.join(RES, name + ".png"), name + ".jpg"), label.split(" (")[0],
                      f"{note} · {meta}"])
    cases.append({"id": case, "title": TITLES[case], "prompt": prompt, "items": items})

tpl = open(sys.argv[1]).read()
light = " ".join(f"--{g[0]}: {g[3]};" for g in GROUPS)
dark = " ".join(f"--{g[0]}: {g[4]};" for g in GROUPS)
tpl = re.sub(r"--src: #9a948a;[^\n]*", f"--src: #9a948a; {light}", tpl, count=1)
tpl = re.sub(r"--src: #77736c;[^\n]*", f"--src: #77736c; {dark}", tpl, count=1)
tpl = re.sub(r"\.src \{ --c: var\(--src\); \}[^\n]*",
             ".src { --c: var(--src); } " + " ".join(f".{g[0]} {{ --c: var(--{g[0]}); }}" for g in GROUPS), tpl, count=1)
tpl = re.sub(r"<title>.*?</title>", "<title>MiniMax-H3-Image test</title>", tpl, count=1)
legend = "\n".join(f'    <span style="--c: var(--{g[0]})">{g[1]}</span>' for g in GROUPS)
header = f"""<header>
  <h1>Official MiniMax-H3-Image vs the bot's H3 stills</h1>
  <p>MiniMax-H3-Image (released 2026-11-10; Comfy-Org bf16 file converted to scaled fp8 on the server) is H3 without the
     audio branch, distilled to 6 steps with no CFG, with its own 2D image VAE and the same Qwen3-VL-32B text encoder
     we already run. ComfyUI v0.45 node MiniMaxH3ImageConditioning, euler/simple 6 steps, seed 42, at two sizes:
     4 MP as in the official templates (text to image 2048×2048; edits scale &lt;Picture 1&gt; to 4 MP first, lanczos,
     and output at that size; the card's best range is 4–20 MP) and 2 MP, the size the bot's H3 stills use (1440×1440,
     edits with &lt;Picture 1&gt; scaled to 2 MP). Eight of the cases also ran at 8 MP and at 16 MP (4096×4096,
     the card's best size; edits scale &lt;Picture 1&gt; up to the same size). The chroma-h3 stills LoRA (made for
     H3 video, not this model) was also tried on it at 1.0: all cases at 2 MP, four at 16 MP. No prompt
     enhancer (the official edit template runs a Qwen3.5-9B one by default). The blue and teal cards are the bot's
     current H3 stills (Pika, Pika + chroma) at 2 MP; six cases (bookshop, portrait, dragon, outfit, sign text,
     cat into shop) were re-run the same evening for comparable times, the rest are older runs without a time.
     Times are per picture with the models already loaded. The last four cases are a later head-to-head of
     H3-Image and Pika + chroma on new prompts; each edit starts from the same source picture for both models,
     at 2 MP, so Pika + chroma's edit times there are higher than for the older 1 MP sources. H3-Image's seed-42
     otter edit failed (source returned with a crunchy texture), so seed 7 is shown too; its 27 s had the text
     encoding cached.
     Click a picture to open the viewer: ← / → flips between versions, Z or click toggles 1:1 pixels.</p>
  <div class="legend">
{legend}
    <span style="--c: var(--src)">source picture</span>
  </div>
</header>"""
tpl = re.sub(r"<header>.*?</header>", lambda m: header, tpl, count=1, flags=re.S)
tpl = re.sub(r"const CASES = \[.*?\n\];", lambda m: "const CASES = " + json.dumps(cases, indent=1, ensure_ascii=False) + ";",
             tpl, count=1, flags=re.S)
group_js = {"src": "Source", **{g[0]: g[1].split(" (")[0] for g in GROUPS}}
tpl = re.sub(r"const GROUP = \{.*?\};", lambda m: "const GROUP = " + json.dumps(group_js, ensure_ascii=False) + ";", tpl, count=1)
open(os.path.join(OUT, "compare.html"), "w").write(tpl)
print("wrote", os.path.join(OUT, "compare.html"), sum(len(c["items"]) for c in cases), "pictures")
