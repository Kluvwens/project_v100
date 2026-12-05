# ChatR Labs Omni LoRA v0.1 + its Turbo LoRAs on Qwen-Image 2.1 (2026-12-05), against the bot's current turbo.
# Files (huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1): chatrlabs-omni-lora-v0.1-bf16
# (rank 128, step 32,000) and chatrlabs-omni-turbo-{8,4}step-fp32 (rank 64, DMD-distilled with the Omni LoRA
# merged at 1.0 as the student). Their recipe: the official base + Omni 1.0 + Turbo 1.0, CFG 1, 8 or 4 steps,
# FlowMatchEulerDiscreteScheduler with the base's dynamic shift but shift_terminal=None (no terminal stretch).
# omni_sigmas() reproduces that schedule (diffusers @80c7ed26 pipeline_qwenimage21: linspace(1, 1/N, N),
# mu from the output's latent token count (W/16 * H/16), exponential time shift, then 0).
# Configs: the bot's two current graphs (base / redqw21 + official turbo 8-step), Omni + Turbo 8 / 4 as published,
# and Turbo 8 without Omni on base and redqw21 (does it work as a plain speed LoRA?). Same seeds everywhere.
# Inputs: ~/ComfyUI/input/qi21test/ (from qi21-edit-test.py). Results: ~/qi21-omni/<case>__<config>.png + times.json.
#   ~/ComfyUI/venv/bin/python qi21-omni-test.py [config ...]      (API=http://127.0.0.1:8189 by default)
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import urllib.request

from PIL import Image

API = os.environ.get("API", "http://127.0.0.1:8189")  # the 16 GB card runs the bot's Qwen jobs
HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "qi21-omni")
spec = importlib.util.spec_from_file_location("mw", os.path.join(HOME, "make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

OMNI = "chatrlabs-omni-lora-v0.1-bf16.safetensors"
T8 = "chatrlabs-omni-turbo-8step-fp32.safetensors"
T4 = "chatrlabs-omni-turbo-4step-fp32.safetensors"  # rejected by the user 2026-12-05 and deleted
# ChatR's merged step-90,000 Omni model (Qwen-Image-2.1-Uncensored-Omni-Quantized, FP8-comfy: per-tensor scaled fp8
# like QI21_BASE, fused gate_up). Their benchmark: better than the step-32,000 LoRA on adult adherence and SFW
# prompts. The turbo LoRAs were distilled on the step-32,000 merge, so Turbo 8 on it is off-recipe (as in
# ChatR's community ComfyUI workflows); also run with the official turbo LoRA on its template sigmas.
OMNI90 = "qwen-image-2.1-step90000-FP8-comfy.safetensors"
mw.QI21_TURBO_LORA[OMNI90] = mw.QI21_TURBO_LORA[mw.QI21_BASE]
# name: (unet, [(lora, strength)...] or None for the bot's own turbo graph, steps)
CONFIGS = {
    "base_turbo": (mw.QI21_BASE, None, 8),
    "red_turbo": (mw.QI21_UNET, None, 8),
    "omni_t8": (mw.QI21_BASE, [(OMNI, 1.0), (T8, 1.0)], 8),
    "omni_t4": (mw.QI21_BASE, [(OMNI, 1.0), (T4, 1.0)], 4),
    "base_t8": (mw.QI21_BASE, [(T8, 1.0)], 8),
    "red_t8": (mw.QI21_UNET, [(T8, 1.0)], 8),
    "omni90_t8": (OMNI90, [(T8, 1.0)], 8),
    "omni90_turbo": (OMNI90, None, 8),
}

# name: (prompt, [inputs from qi21test/], seed)
CASES = {
    "short_dragon": ("a dragon", [], 42),
    "short_catgirl": ("furry anthro catgirl in a witch costume, halloween", [], 42),
    "long_bookshop": (mw.QI21_PROMPT, [], 42),
    "long_poster": ("Vintage travel poster, flat screen-print style in navy, coral and cream. Large cream headline at "
                    "the top reads exactly \"TAKE THE SCENIC ROUTE\". Below it a coral train crosses a stone viaduct "
                    "over a valley. A smaller line at the bottom reads exactly \"SLOW TRAVEL CLUB · EST. 1952\", and "
                    "a tiny footer reads \"Tickets at platform 7\".", [], 42),
    "long_portrait": ("Photo of a woman in her thirties with short curly red hair and freckles, wearing a grey wool "
                      "sweater, sitting at a cafe table by a window, soft daylight, looking at the camera, slight "
                      "smile.", [], 42),
    "long_hands": ("Close-up photo of an old carpenter's hands holding a chisel over a half-carved wooden bird, "
                   "sawdust on the workbench, warm workshop light.", [], 42),
    "edit_sign": ("Change the sign above the door to read exactly \"INK & EMBER\". Keep the same lettering style, "
                  "colors and everything else.", ["bookshop"], 42),
    "edit_outfit": ("Change her sweater to a dark green leather jacket over a white t-shirt. Keep her face, hair, "
                    "pose and the cafe the same.", ["portrait"], 42),
    "edit_anime": ("Redraw this as a 1990s anime cel illustration, same composition and characters.",
                   ["portrait"], 42),
    "edit_two_cat": ("Put the cat from the second image in the shop window of the first image, curled up on the "
                     "books instead of the tabby. Keep everything else in the first image.", ["bookshop", "cat"], 42),
}


def omni_sigmas(steps, w, h):
    """diffusers QwenImage21Pipeline default schedule with shift_terminal=None (Qwen/Qwen-Image-2.1 scheduler
    config: base/max_image_seq_len 256/8192, base/max_shift 0.5/0.9, exponential time shift)."""
    seq = (w // 16) * (h // 16)
    mu = 0.5 + (0.9 - 0.5) * (seq - 256) / (8192 - 256)
    ts = [1.0 - i * (1.0 - 1.0 / steps) / (steps - 1) for i in range(steps)]
    sig = [math.exp(mu) / (math.exp(mu) + (1 / t - 1)) for t in ts]
    return ", ".join(f"{s:.6f}" for s in sig + [0.0])


def out_size(inputs):
    """Output size: 1024x1024 for text-to-image; edits take the first reference's aspect at ~1 MP
    (TextEncodeQwenImage21, resolution 1024, multiples of 32)."""
    if not inputs:
        return 1024, 1024
    w, h = Image.open(os.path.join(HOME, "ComfyUI/input/qi21test", inputs[0] + ".png")).size
    s = math.sqrt(1024 * 1024 / (w * h))
    return max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)


def graph(config, prompt, inputs, seed):
    unet, loras, steps = CONFIGS[config]
    g = mw.qwen21(unet, edit=len(inputs), prompt=prompt, fast="turbo")
    for i, src in enumerate(inputs, 1):
        g[f"img{i}"]["inputs"]["image"] = f"qi21test/{src}.png"
    g["noise"]["inputs"]["noise_seed"] = seed
    if loras is not None:  # replace the official turbo LoRA with this chain
        del g["lora"]
        model = ["unet", 0]
        for i, (f, s) in enumerate(loras):
            g[f"lora{i}"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": model, "lora_name": f, "strength_model": s}}
            model = [f"lora{i}", 0]
        g["cache"]["inputs"]["model"] = model
        g["sigmas"]["inputs"]["sigmas"] = omni_sigmas(steps, *out_size(inputs))
    g["save"]["inputs"]["filename_prefix"] = f"qi21omni_{config}"
    return g


def run(g):
    g = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()}
    req = urllib.request.Request(API + "/prompt", json.dumps({"prompt": g}).encode(),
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
            stamps = {m[0]: m[1].get("timestamp") for m in st.get("messages", [])}
            outdir = "ComfyUI/output/card16" if API.endswith(":8189") else "ComfyUI/output"  # start-comfy.sh
            return (os.path.join(HOME, outdir, img["subfolder"], img["filename"]),
                    (stamps["execution_success"] - stamps["execution_start"]) / 1000)


def main():
    os.makedirs(OUT, exist_ok=True)
    tpath = os.path.join(OUT, "times.json")
    times = json.load(open(tpath)) if os.path.exists(tpath) else {}
    for config in sys.argv[1:] or CONFIGS:
        first = True  # the first image of a config includes loading/patching the LoRAs
        for case, (prompt, inputs, seed) in CASES.items():
            name = f"{case}__{config}"
            if os.path.exists(os.path.join(OUT, name + ".png")):
                first = False
                continue
            path, secs = run(graph(config, prompt, inputs, seed))
            shutil.copy(path, os.path.join(OUT, name + ".png"))
            times[name] = {"secs": secs, "cold": first}
            first = False
            json.dump(times, open(tpath, "w"), indent=0)
            print(f"{name}: {secs:.1f}s", flush=True)
    print("ALL DONE", flush=True)


main()
