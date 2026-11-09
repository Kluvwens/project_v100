# SPEED sampler A/B (github.com/StanLukuvka/ComfyUI-SPEED-Sampler, tested 2026-11-06) on the bot's own graphs.
#   ~/ComfyUI/venv/bin/python ~/speed-test.py MODEL VARIANT [seed]
# MODEL: h3 (Pika 5 s 864x480 t2v), kroma / wulver (Krea 2, 8 steps er_sde 1024²), anima (animaika 30 steps er_sde CFG 4.5)
# Env: PROMPT replaces the prompt, WIDTH+HEIGHT the canvas, TAG goes into the file name, LENGTH the H3 frame count
#   (124 = 5 s, 243 = 10 s).
# VARIANT: base (stock sampler) | mN[:R][:coupled] = SPEED Manual, first N steps at resolution R (default 0.5), then
#   full resolution to the end; ":coupled" uses the coupled_full_grid noise policy (keeps the stock run's composition).
# H3 runs POST /free first (fresh load, as h3-compare.py). Sampling time = sum of the sampler progress bars in
# comfy.log (SPEED runs one bar per stage). Prints one RESULT line (JSON); outputs go to ComfyUI/output/speed/.
import importlib.util
import json
import os
import re
import sys
import time
import urllib.request

spec = importlib.util.spec_from_file_location("mw", "/home/alara/make-workflows.py")
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)
LOG = os.path.expanduser("~/comfy.log")

model, variant = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42


def speed_widgets(variant):
    parts = variant[1:].split(":")
    steps = int(parts[0])
    res = float(parts[1]) if len(parts) > 1 and parts[1] != "coupled" else 0.5
    return {"noise_policy": "coupled_full_grid" if "coupled" in parts else "direct_coarse",
            "seed_offset": 10000, "ratio_mode": "steps",
            "transition_goal_1": steps, "transition_resolution_1": res,
            "transition_goal_2": 999, "transition_resolution_2": 1.0,
            "transition_goal_3": 0, "transition_resolution_3": 0.0,
            "transition_goal_4": 0, "transition_resolution_4": 0.0}


if model == "h3":
    g = mw.pika()
    g["noise"]["inputs"]["noise_seed"] = seed
    if variant != "base":
        g["sample"] = {"class_type": "SPEEDSamplerManual", "inputs": {**g["sample"]["inputs"], **speed_widgets(variant)}}
else:
    if model == "kroma":
        g = mw.krea("kroma-v0.3.1-turbo-opd_fp8_scaled.safetensors")
    elif model == "wulver":
        g = mw.krea("Wulver_v0.5_fp8_e4m3fn.safetensors")
    elif model == "anima":
        g = mw.anima()
    else:
        sys.exit(f"unknown model {model}")
    g["sampler"]["inputs"]["seed"] = seed
    if variant != "base":
        g["sampler"] = {"class_type": "SPEEDKSamplerManual",
                        "inputs": {**g["sampler"]["inputs"], **speed_widgets(variant)}}
if os.environ.get("PROMPT"):
    g["cond" if model == "h3" else "pos"]["inputs"]["prompt" if model == "h3" else "text"] = os.environ["PROMPT"]
if os.environ.get("WIDTH"):
    g["latent"]["inputs"].update(width=int(os.environ["WIDTH"]), height=int(os.environ["HEIGHT"]))
if os.environ.get("LENGTH"):
    g["cond"]["inputs"]["length"] = int(os.environ["LENGTH"])
tag = os.environ.get("TAG", "")
g["save"]["inputs"]["filename_prefix"] = f"speed/{model}{'_' + tag if tag else ''}_{variant.replace(':', '-')}_s{seed}"
prompt = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()}


def post(path, body):
    req = urllib.request.Request(mw.API + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    body = urllib.request.urlopen(req).read()
    return json.loads(body) if body.strip() else {}  # /free answers with an empty body


if model == "h3":
    post("/free", {"unload_models": True, "free_memory": True})
    time.sleep(3)
log_start = os.path.getsize(LOG)
pid = post("/prompt", {"prompt": prompt})["prompt_id"]
t0 = time.time()
while True:
    time.sleep(2)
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
    text = f.read()
# tqdm bars: "100%|███| 4/4 [01:10<00:00, 17.5s/it]"; the last update of each bar has the full elapsed time
bars = re.findall(r"100%\|[^|]*\| (\d+)/(\d+) \[(?:(\d+):)?(\d+):(\d+)<00:00", text)
bars = [b for i, b in enumerate(bars) if i == 0 or b != bars[i - 1]]  # comfy.log carries every bar twice
sampling = sum(int(hh or 0) * 3600 + int(mm) * 60 + int(ss) for _, _, hh, mm, ss in bars)
files = [f"{o.get('subfolder', '')}/{o['filename']}" for out in h[pid]["outputs"].values()
         for o in out.get("images", []) + out.get("videos", [])]
print("RESULT", json.dumps({"model": model, "tag": tag, "variant": variant, "seed": seed, "total_s": round(total),
                            "sampling_s": sampling, "bars": [f"{a}/{b}" for a, b, *_ in bars], "files": files}))
