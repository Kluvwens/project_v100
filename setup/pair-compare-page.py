# Side-by-side compare pages for two versions of the bot's H3 stills (2026-11-11), pictures as lossless PNG so
# small differences aren't hidden under JPEG artifacts. Layout and viewer come from an earlier compare page.
#   python3 -I pair-compare-page.py vae    template.html   -> ~/vae-page/compare.html
#     SOL VAE vs MiniMax-H3-Image's VAE decoding the SAME latent (same encoder, new single-image decoder)
#   python3 -I pair-compare-page.py frames template.html   -> ~/frames-page/compare.html
#     5 frames (h3_single_frame not reaching the running node) vs 1 frame (fixed node), same seed
import json
import os
import re
import shutil
import sys

HOME = os.path.expanduser("~")
RES = os.path.join(HOME, "h3img")
SRC = os.path.join(HOME, "ComfyUI/input/qi21test")

code = open(os.path.join(HOME, "h3img-test.py")).read()
ns = {}
exec(code[code.index("T2I_PROMPTS = {"):code.index("def size_for")], ns)
T2I, EDITS = ns["T2I_PROMPTS"], ns["EDITS"]
TITLES = {"t2i_bookshop": "Bookshop (text to image)", "t2i_portrait": "Portrait (text to image)",
          "t2i_dragon": "Anthro dragon (text to image)", "outfit": "Edit: outfit", "sign_text": "Edit: sign text",
          "two_cat_in_shop": "Edit: two pictures (cat into shop)", "fox_tavern": "Edit: fox into a tavern"}


def times(*logs):
    out = {}
    for log in logs:
        for line in open(os.path.join(HOME, log)):
            m = re.match(r"(\S+): ([\d.]+)s ", line)
            if m and float(m[2]) > 0:
                out[m[1]] = float(m[2])
    return out


MODES = {
    "vae": dict(
        out="vae-page", title="H3 VAE comparison",
        groups=[("a", "SOL VAE (in use)", "#2f6db5", "#6fa3e0"), ("b", "H3-Image VAE", "#b5562f", "#e08a63")],
        # (case, A file, B file, note). Seed 7: one graph decoded the same latent with both (DUAL=1). Seed 42
        # bookshop: the 2nd run reused the cached sampling, so same latent too; other seed-42 pairs drifted, left out
        pairs=[("t2i_bookshop", "t2i_bookshop_pika_dual_dualsol", "t2i_bookshop_pika_dual", "seed 7"),
               ("t2i_portrait", "t2i_portrait_pika_dual_dualsol", "t2i_portrait_pika_dual", "seed 7"),
               ("outfit", "outfit_pika_dual_dualsol", "outfit_pika_dual", "seed 7"),
               ("sign_text", "sign_text_pika_dual_dualsol", "sign_text_pika_dual", "seed 7"),
               ("t2i_bookshop", "t2i_bookshop_pika_sol", "t2i_bookshop_pika_imgvae", "seed 42")],
        meta=lambda f, note, t: f"H3 Pika 6 steps · 2 MP · {note} · same latent",
        h1="SOL VAE vs the H3-Image VAE on the bot's H3 stills",
        text="""The bot's H3 · Pika recipe (fl2va + Pika LoRA, 6 steps lcm, 2 MP). Each pair is the <b>same latent</b>,
     decoded by the SOL VAE (what the bot uses) and by MiniMax-H3-Image's VAE. The two VAEs share the encoder bit for
     bit and the same latent normalization; only the decoder differs (SOL: the stock H3 encoder + a distilled
     whole-clip decoder; H3-Image: a new single-image decoder, fed the first latent frame). Measured: PSNR 27–32 dB
     between them, the H3-Image decoder a little brighter (+3–4 levels mean)."""),
    "frames": dict(
        out="frames-page", title="H3 one frame vs five",
        groups=[("a", "5 frames (before the fix)", "#77736c", "#a8a39a"), ("b", "1 frame (fixed, live)", "#2f8a5c", "#6cc79a")],
        pairs=[("t2i_bookshop", "t2i_bookshop_pika_sol", "t2i_bookshop_pika_1f", "H3 · Pika"),
               ("t2i_portrait", "t2i_portrait_pika_sol", "t2i_portrait_pika_1f", "H3 · Pika"),
               ("outfit", "outfit_pika_sol", "outfit_pika_1f", "H3 · Pika"),
               ("sign_text", "sign_text_pika_sol", "sign_text_pika_1f", "H3 · Pika"),
               ("t2i_dragon", "t2i_dragon_pcnow", "t2i_dragon_pc_1f", "H3 · Pika + chroma"),
               ("two_cat_in_shop", "two_cat_in_shop_pcnow", "two_cat_in_shop_pc_1f", "H3 · Pika + chroma")],
        times=("h3i-vae-ab.log", "h3i-batch-pika.log", "h3i-1frame.log"),
        # first-run caveats: the 1-frame bookshop reused the cached text encoding of the run before it; the
        # 1-frame dragon was the first chroma job (LoRA load included)
        caveat={"t2i_bookshop_pika_1f": " (text encoding cached)", "t2i_dragon_pc_1f": " (incl. chroma LoRA load)"},
        meta=None,
        h1="H3 stills: 5 frames (before) vs 1 frame (fixed)",
        text="""The bot's H3 stills render one frame of the video model. The <code>h3_single_frame</code> node that makes
     it one frame never reached the running ComfyUI node (it patched a second import copy), so every H3 still so far
     rendered 5 frames (2 latent frames) and kept the first. Fixed and live 2026-11-11. Same prompts, seed 42, 2 MP,
     warm: left the 5-frame runs from the same night, right the 1-frame runs. Text to image changes composition at
     the same seed (the noise has a new shape), like a new seed; edits stay close because they follow the source.
     Times are whole jobs; ~17–19% faster where comparable."""),
    "vae3": dict(
        out="vae3-page", title="H3 VAEs: SOL, H3-Image, Lynn",
        groups=[("a", "SOL VAE (in use)", "#2f6db5", "#6fa3e0"), ("b", "H3-Image VAE", "#b5562f", "#e08a63"),
                ("c", "LynnReal light VAE", "#6a4fb0", "#a58ee6")],
        # DEC_VAE=h3image,lynn DUAL=1, seed 7, on the fixed 1-frame path: one graph, one latent, three decoders
        pairs=[(c, f"{c}{s}_dualsol", f"{c}{s}", f"{c}{s}_lynn", n) for c, s, n in
               [("t2i_bookshop", "_pika_tri", "H3 · Pika · seed 7"), ("t2i_portrait", "_pika_tri", "H3 · Pika · seed 7"),
                ("outfit", "_pika_tri", "H3 · Pika · seed 7"), ("sign_text", "_pika_tri", "H3 · Pika · seed 7"),
                ("t2i_dragon", "_pc_tri", "H3 · Pika + chroma · seed 7"),
                ("fox_tavern", "_pc_tri", "H3 · Pika + chroma · seed 7")]],
        meta=lambda f, note, t: f"{note} · 6 steps · 2 MP · same latent",
        h1="SOL vs H3-Image VAE vs LynnReal light VAE on the bot's H3 stills",
        text="""The bot's H3 stills (one frame of the video model, 2 MP; Pika, and Pika + chroma for the illustrated
     cases), on the fixed one-frame path. Each case is <b>one latent</b> decoded by three VAEs: SOL (what the bot uses:
     stock H3 encoder + a distilled whole-clip decoder), MiniMax-H3-Image's single-image decoder, and LynnReal's light
     VAE (stdstu123/LynnReal-Onmi-light-vae, a distilled 26-block causal video decoder; Kijai's int8_convrot
     ComfyUI file). All three share the H3 encoder and latent normalization. Measured vs SOL: H3-Image PSNR 25–33 dB,
     Lynn 29–35 dB (closer to SOL); both 2–4 levels brighter."""),
}

mode, template = sys.argv[1], sys.argv[2]
cfg = MODES[mode]
OUT = os.path.join(HOME, cfg["out"])
os.makedirs(OUT, exist_ok=True)
t = times(*cfg["times"]) if cfg.get("times") else {}
label = dict((g[0], g[1]) for g in cfg["groups"])
cases = []
for case, *files, note in cfg["pairs"]:  # one file per group, in the groups' order
    prompt, refs = (T2I[case[4:]], []) if case.startswith("t2i_") else EDITS[case]
    items = []
    for r in refs:
        shutil.copy(os.path.join(SRC, r + ".png"), os.path.join(OUT, f"src_{r}.png"))
        items.append(["src", f"src_{r}.png", f"source · {r}", ""])
    for g, f in zip((x[0] for x in cfg["groups"]), files):
        shutil.copy(os.path.join(RES, f + ".png"), os.path.join(OUT, f + ".png"))
        meta = cfg["meta"](f, note, t) if cfg["meta"] else \
            f"{note} · 6 steps · 2 MP · seed 42" + (f" · {t[f]:.0f} s{cfg['caveat'].get(f, '')}" if f in t else "")
        items.append([g, f + ".png", label[g].split(" (")[0], meta])
    seed = f" · {note}" if mode.startswith("vae") else ""
    cases.append({"id": f"{case}{'_' + note.split()[-1] if mode.startswith('vae') else ''}", "title": TITLES[case] + seed,
                  "prompt": prompt, "items": items})

tpl = open(template).read()
light = " ".join(f"--{g[0]}: {g[2]};" for g in cfg["groups"])
dark = " ".join(f"--{g[0]}: {g[3]};" for g in cfg["groups"])
tpl = re.sub(r"--src: #9a948a;[^\n]*", f"--src: #9a948a; {light}", tpl, count=1)
tpl = re.sub(r"--src: #77736c;[^\n]*", f"--src: #77736c; {dark}", tpl, count=1)
tpl = re.sub(r"\.src \{ --c: var\(--src\); \}[^\n]*",
             ".src { --c: var(--src); } " + " ".join(f".{g[0]} {{ --c: var(--{g[0]}); }}" for g in cfg["groups"]),
             tpl, count=1)
tpl = re.sub(r"<title>.*?</title>", f"<title>{cfg['title']}</title>", tpl, count=1)
legend = "\n".join(f'    <span style="--c: var(--{g[0]})">{g[1]}</span>' for g in cfg["groups"])
header = f"""<header>
  <h1>{cfg['h1']}</h1>
  <p>{cfg['text']} Pictures are lossless PNG. Click one to open the viewer: ← / → flips between versions, Z or click
     toggles 1:1 pixels.</p>
  <div class="legend">
{legend}
    <span style="--c: var(--src)">source picture</span>
  </div>
</header>"""
tpl = re.sub(r"<header>.*?</header>", lambda m: header, tpl, count=1, flags=re.S)
tpl = re.sub(r"const CASES = \[.*?\n\];", lambda m: "const CASES = " + json.dumps(cases, indent=1, ensure_ascii=False) + ";",
             tpl, count=1, flags=re.S)
group_js = {"src": "Source", **{g[0]: g[1].split(" (")[0] for g in cfg["groups"]}}
tpl = re.sub(r"const GROUP = \{.*?\};", lambda m: "const GROUP = " + json.dumps(group_js, ensure_ascii=False) + ";", tpl, count=1)
open(os.path.join(OUT, "compare.html"), "w").write(tpl)
print("wrote", os.path.join(OUT, "compare.html"), sum(len(c["items"]) for c in cases), "pictures")
