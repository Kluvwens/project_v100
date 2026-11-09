# Few-step LoRA matrix for Qwen-Image 2.1 (2026-10-31, after job #311 came out murky on base + upsampler):
# official turbo 8-step vs Pruna 6-step vs Pruna 6-step upsampled, on base and redqw21, for short and detailed
# text-to-image prompts and for edits. Same seeds everywhere. Reuses qi21-edit-test.py's inputs in
# ~/ComfyUI/input/qi21test/ (run that once first). Results: ~/qi21-matrix/<case>__<model>__<lora>.png + times.json.
#   ~/ComfyUI/venv/bin/python qi21-lora-matrix.py [model ...]     (models: base red; default both)
import importlib.util
import json
import os
import shutil
import sys
import time
import urllib.request

API = "http://127.0.0.1:8188"
HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "qi21-matrix")
spec = importlib.util.spec_from_file_location("mw", os.path.join(HOME, "make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

MODELS = {"base": mw.QI21_BASE, "red": mw.QI21_UNET}
LORAS = ["turbo", "pruna6", "pruna6up"]  # make-workflows fast= presets
SHORT_SEEDS = [42, 7]

# name: (prompt, [inputs from qi21test/], [seeds])
CASES = {
    "short_kill": ("computer kill this man", [], SHORT_SEEDS),
    "short_dragon": ("a dragon", [], SHORT_SEEDS),
    "short_city": ("cyberpunk city at night", [], SHORT_SEEDS),
    "short_oldman": ("old fisherman portrait", [], SHORT_SEEDS),
    "short_catgirl": ("furry anthro catgirl in a witch costume, halloween", [], SHORT_SEEDS),
    "long_bookshop": (mw.QI21_PROMPT, [], [42]),
    "long_poster": ("Vintage travel poster, flat screen-print style in navy, coral and cream. Large cream headline at "
                    "the top reads exactly \"TAKE THE SCENIC ROUTE\". Below it a coral train crosses a stone viaduct "
                    "over a valley. A smaller line at the bottom reads exactly \"SLOW TRAVEL CLUB · EST. 1952\", and "
                    "a tiny footer reads \"Tickets at platform 7\".", [], [42]),
    "long_portrait": ("Photo of a woman in her thirties with short curly red hair and freckles, wearing a grey wool "
                      "sweater, sitting at a cafe table by a window, soft daylight, looking at the camera, slight "
                      "smile.", [], [42]),
    "edit_sign": ("Change the sign above the door to read exactly \"INK & EMBER\". Keep the same lettering style, "
                  "colors and everything else.", ["bookshop"], [42]),
    "edit_label": ("Change the label text: the brand now reads exactly \"SOUTHPEAK ROASTERS\", the middle line "
                   "\"Colombia Huila\" and the bottom line \"Dark Roast · 250 g\". Keep the bag, layout and lighting.",
                   ["coffee"], [42]),
    "edit_outfit": ("Change her sweater to a dark green leather jacket over a white t-shirt. Keep her face, hair, "
                    "pose and the cafe the same.", ["portrait"], [42]),
    "edit_beach": ("Move her to a sunny beach at golden hour, keep her face, hair, sweater and pose the same.",
                   ["portrait"], [42]),
    "edit_hat": ("Give her a jaunty wizard's hat.", ["portrait"], [42]),
    "edit_snow": ("Relight the scene as a clear snowy winter night: snow on the cobblestones and window ledge, "
                  "soft snowflakes falling. Keep the shop, the sign, the cat and the camera angle.", ["bookshop"], [42]),
    "edit_anime": ("Redraw this as a 1990s anime cel illustration, same composition and characters.",
                   ["portrait"], [42]),
    "edit_two_cat": ("Put the cat from the second image in the shop window of the first image, curled up on the "
                     "books instead of the tabby. Keep everything else in the first image.", ["bookshop", "cat"], [42]),
}


def run(graph):
    graph = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in graph.items()}
    req = urllib.request.Request(API + "/prompt", json.dumps({"prompt": graph}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    while True:
        time.sleep(1)
        h = json.load(urllib.request.urlopen(f"{API}/history/{pid}"))
        if pid in h:
            st = h[pid]["status"]
            if st.get("status_str") != "success":
                raise SystemExit(json.dumps(st.get("messages"), indent=1)[:3000])
            img = next(iter(h[pid]["outputs"].values()))["images"][0]
            stamps = {m[0]: m[1].get("timestamp") for m in st.get("messages", [])}  # ComfyUI's own run time
            return (os.path.join(HOME, "ComfyUI/output", img["subfolder"], img["filename"]),
                    (stamps["execution_success"] - stamps["execution_start"]) / 1000)


def main():
    os.makedirs(OUT, exist_ok=True)
    tpath = os.path.join(OUT, "times.json")
    times = json.load(open(tpath)) if os.path.exists(tpath) else {}
    for model in sys.argv[1:] or MODELS:
        for lora in LORAS:
            for case, (prompt, inputs, seeds) in CASES.items():
                for seed in seeds:
                    name = f"{case}__s{seed}__{model}__{lora}"
                    if os.path.exists(os.path.join(OUT, name + ".png")):
                        continue
                    g = mw.qwen21(MODELS[model], edit=len(inputs), prompt=prompt, fast=lora)
                    for i, src in enumerate(inputs, 1):
                        g[f"img{i}"]["inputs"]["image"] = f"qi21test/{src}.png"
                    g["noise"]["inputs"]["noise_seed"] = seed
                    path, secs = run(g)
                    shutil.copy(path, os.path.join(OUT, name + ".png"))
                    times[name] = secs
                    json.dump(times, open(tpath, "w"), indent=0)
                    print(f"{name}: {secs:.1f}s", flush=True)


main()
