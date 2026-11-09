# Chained-edit drift test (what pressing Edit this several times does): 3 edits in a row on the bookshop with
# each VAE, then a crop sheet of the window at ~/qi21-edits/chain.jpg. Needs qi21-edit-test.py's inputs.
#   ~/ComfyUI/venv/bin/python qi21-chain-test.py
import importlib.util
import json
import os
import shutil
import time
import urllib.request

from PIL import Image, ImageDraw

HOME = os.path.expanduser("~")
IN = os.path.join(HOME, "ComfyUI/input/qi21test")
spec = importlib.util.spec_from_file_location("mw", os.path.join(HOME, "make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)
TURBO = os.environ.get("FULL") != "1"  # FULL=1: 25-step chains instead of turbo
VAES = {"official": "qwen_image_2.1_vae_bf16.safetensors",
        "texfix": "texture_fix_vae_for_qwen_image_2.1_bf16.safetensors"}
PROMPTS = ["Change the sign above the door to read exactly \"INK & EMBER\". Keep the same lettering style, colors "
           "and everything else.",
           "Add a small potted fern on the window ledge. Keep everything else the same.",
           "Keep everything the same, just make the lamp light slightly warmer."]


def run(g):
    g = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()}
    req = urllib.request.Request("http://127.0.0.1:8188/prompt", json.dumps({"prompt": g}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    while True:
        time.sleep(1)
        h = json.load(urllib.request.urlopen(f"http://127.0.0.1:8188/history/{pid}"))
        if pid in h:
            im = next(iter(h[pid]["outputs"].values()))["images"][0]
            return os.path.join(HOME, "ComfyUI/output", im["subfolder"], im["filename"])


for tag, vae in VAES.items():
    src = "qi21test/bookshop.png"
    for step, prompt in enumerate(PROMPTS, 1):
        g = mw.qwen21(edit=1, prompt=prompt, turbo=TURBO)
        g["vae"]["inputs"]["vae_name"] = vae
        g["img1"]["inputs"]["image"] = src
        for n in g.values():
            for key in ("seed", "noise_seed"):
                if key in n["inputs"]:
                    n["inputs"][key] = 42
        name = f"chain_{tag}{'' if TURBO else '_full'}_{step}"
        shutil.copy(run(g), os.path.join(IN, name + ".png"))
        src = f"qi21test/{name}.png"
        print(tag, step, flush=True)

box = (380, 300, 892, 812)  # the shop window
sheet = Image.new("RGB", (4 * 522, 2 * 560), "white")
d = ImageDraw.Draw(sheet)
for r, tag in enumerate(VAES):
    for c, name in enumerate(["bookshop"] + [f"chain_{tag}{'' if TURBO else '_full'}_{i}" for i in (1, 2, 3)]):
        sheet.paste(Image.open(os.path.join(IN, name + ".png")).convert("RGB").crop(box), (c * 522, r * 560 + 40))
        d.text((c * 522 + 4, r * 560 + 12), f"{tag}: {name}", fill="black")
sheet.save(os.path.join(HOME, f"qi21-edits/chain{'' if TURBO else '_full'}.jpg"), quality=92)
print("sheet done")
