# Queue a same-seed H3 comparison run, wait, and save a 4-frame contact sheet; pair with frame-grid.py.
#   [PROMPT=…] python h3-compare.py base|ref2va|mysticN t2v|flf|ref [seed]
# base = Pika Flex LoRA on the stock fp8 H3 models (make-workflows pika()); ref2va = same graph with the stock ref2va
# model also driving frame mode (t2v/flf); mysticN = base + the Mystic XXX V5 LoRA at strength N (pika(mystic=N)).
# eros = 10Eros-Max v1.0 (make-workflows eros(), 8 steps, no Pika). MW=path uses another copy of make-workflows.py.
# LENGTH=243 makes 10 s clips. To compare another H3 finetune, add a variant that swaps unet_name.
# (Written for the DaSiWa Hybrid V4 tests, 2026-10-30; DaSiWa was deleted, see OPTIMIZATIONS.md.)
# ref is reference-to-video with v100_ref_fox.png (Pika uses the ref2va LoRA). flf wires ComfyUI/input/v100_flf_first.png and v100_flf_last.png (first/last frame of an earlier base
# Pika beach clip). Prints one RESULT line (JSON) with total time and the sampler's progress-bar timing from comfy.log.
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

spec = importlib.util.spec_from_file_location("mw", os.environ.get("MW", "/home/alara/make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)
LOG = os.path.expanduser("~/comfy.log")

variant, mode = sys.argv[1], sys.argv[2]
tag = variant.replace(":", "x")  # file-name safe (nsfwanime:0.6 -> nsfwanimex0.6)
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
# KEY:N = base + the make-workflows H3_EXTRA_LORAS[KEY] LoRA at strength N, e.g. nsfwanime:0.6 (2026-11-07)
extra = (variant.split(":")[0], float(variant.split(":")[1] or 1.0)) if ":" in variant else None
g = mw.pika(ref=mode == "ref", extra=extra,
            mystic=float(variant[len("mystic"):] or 1.0) if variant.startswith("mystic") and not extra else 0.0)
if variant == "eros":
    g = mw.eros(ref=mode == "ref")
if os.environ.get("LENGTH"):
    g["cond"]["inputs"]["length"] = int(os.environ["LENGTH"])
if variant == "ref2va":
    g["unet"]["inputs"]["unet_name"] = "minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
if os.environ.get("PROMPT"):  # replaces the default scene (ref mode: keep <Picture 1> in it)
    g["cond"]["inputs"]["prompt"] = os.environ["PROMPT"]
if mode == "flf":
    g["first"] = {"class_type": "LoadImage", "inputs": {"image": "v100_flf_first.png"}}
    g["last"] = {"class_type": "LoadImage", "inputs": {"image": "v100_flf_last.png"}}
    g["cond"]["inputs"].update(first_frame=["first", 0], last_frame=["last", 0])
g["noise"]["inputs"]["noise_seed"] = seed
g["save"]["inputs"]["filename_prefix"] = f"video/cmp_{tag}_{mode}_s{seed}"
prompt = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()}

# Unload first: with a LoRA on the fp8 model, ComfyUI's dynamic VRAM caches the patched weights requantized to fp8
# after their first use, so a run on an already-loaded model differs from one after a fresh load (MAE ~8-10, see
# h3-determinism.py). Starting every comparison from a fresh load keeps same-seed runs byte-identical.
urllib.request.urlopen(urllib.request.Request(mw.API + "/free", json.dumps(
    {"unload_models": True, "free_memory": True}).encode(), {"Content-Type": "application/json"}))
time.sleep(3)
log_start = os.path.getsize(LOG)
req = urllib.request.Request(mw.API + "/prompt", json.dumps({"prompt": prompt}).encode(),
                             {"Content-Type": "application/json"})
pid = json.load(urllib.request.urlopen(req))["prompt_id"]
t0 = time.time()
while True:
    time.sleep(5)
    with urllib.request.urlopen(f"{mw.API}/history/{pid}") as r:
        h = json.load(r)
    if pid in h:
        break
total = time.time() - t0
st = h[pid]["status"]
for m in st.get("messages", []):
    if m[0] == "execution_error":
        sys.exit(json.dumps(m[1], indent=1)[:3000])
with open(LOG, errors="replace") as f:
    f.seek(log_start)
    logtext = f.read()
    bars = re.findall(r"100%\|[^|]*\| (\d+)/\d+ \[([\d:]+)<00:00, *([\d.]+)s/it\]", logtext)
    skipped = len(re.findall(r"lora key not loaded", logtext))
steps, sampling, per_step = bars[-1] if bars else (None, None, None)
video = None
for out in h[pid]["outputs"].values():
    for v in out.get("images", []) + out.get("videos", []):
        video = f"/home/alara/ComfyUI/output/{v.get('subfolder', '')}/{v['filename']}"
        subprocess.run([sys.executable, "-I", "/home/alara/grab-frames.py", video,
                        f"/tmp/cmp_{tag}_{mode}_s{seed}.png"], check=True, capture_output=True)
print("RESULT", json.dumps({"variant": variant, "mode": mode, "seed": seed, "status": st.get("status_str"),
                            "total_s": round(total), "steps": steps, "sampling": sampling, "s_per_step": per_step,
                            "lora_keys_skipped": skipped, "video": video}))
