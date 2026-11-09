# Same-seed H3 reproducibility check (2026-10-30). Runs the actions in order; after each "h3" run it compares the
# Pika seed-42 clip with REF exactly and stops at the first difference. "nolora" runs the control (no LoRA:
# 42, 43, 42 on a loaded model -> byte-identical). Finding: with the LoRA, reruns on a loaded model differ (see README).
#   ~/ComfyUI/venv/bin/python -I h3-determinism.py REF.mp4 h3 kroma h3 portrait h3s43 h3 anima h3
#   ~/ComfyUI/venv/bin/python -I h3-determinism.py nolora
import hashlib
import importlib.util
import json
import sys
import time
import urllib.request

import av
import numpy as np

spec = importlib.util.spec_from_file_location("mw", "/home/alara/make-workflows.py")
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)
OUT = "/home/alara/ComfyUI/output/"


def frames(path):
    return np.stack([f.to_ndarray(format="rgb24") for f in av.open(path).decode(video=0)]).astype(np.float32)


def queue(graph, prefix):
    prompt = {k: {"class_type": n["class_type"], "inputs": dict(n["inputs"])} for k, n in graph.items()}
    for n in prompt.values():
        if n["class_type"] in ("SaveVideo", "SaveImage"):
            n["inputs"]["filename_prefix"] = prefix
    req = urllib.request.Request(mw.API + "/prompt", json.dumps({"prompt": prompt}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(3)
        with urllib.request.urlopen(f"{mw.API}/history/{pid}") as r:
            h = json.load(r)
        if pid in h:
            break
    for m in h[pid]["status"].get("messages", []):
        if m[0] == "execution_error":
            sys.exit(f"{prefix}: {m[1]['exception_message']}")
    files = [f"{OUT}{v.get('subfolder', '')}/{v['filename']}" for out in h[pid]["outputs"].values()
             for v in out.get("images", []) + out.get("videos", [])]
    return files, time.time() - t0


def pika(seed=42, w=864, h=480, lora=True):
    g = mw.pika()
    g["noise"]["inputs"]["noise_seed"] = seed
    g["cond"]["inputs"].update(width=w, height=h)
    if not lora:
        g["guider"]["inputs"]["model"] = ["unet", 0]
        del g["lora"]
    return g


if sys.argv[1] == "nolora":  # control: same sampling without the LoRA, compared run against run
    first = None
    for i, seed in enumerate([42, 43, 42]):
        files, secs = queue(pika(seed=seed, lora=False), f"det/nolora_{i}_s{seed}")
        f = frames(files[0])
        md5 = hashlib.md5(f.tobytes()).hexdigest()[:10]
        if seed == 42 and first is None:
            first = f
        msg = f"  MAE vs first s42 {float(np.abs(f - first).mean()):.3f}" if seed == 42 else ""
        print(f"{i} no-LoRA seed{seed}: {secs:.0f}s  md5 {md5}{msg}", flush=True)
    sys.exit()

ref = frames(sys.argv[1])
for i, action in enumerate(sys.argv[2:]):
    tag = f"det/{i:02d}_{action}"
    if action == "h3":
        files, secs = queue(pika(), tag)
        f = frames(files[0])
        n = min(len(f), len(ref))
        mae = float(np.abs(f[:n] - ref[:n]).mean())
        same = f.shape == ref.shape and mae == 0.0
        print(f"{i} h3 seed42: {secs:.0f}s  MAE vs ref {mae:.3f}  {'IDENTICAL' if same else 'DIFFERENT'}  "
              f"md5 {hashlib.md5(f.tobytes()).hexdigest()[:10]}", flush=True)
        if not same:
            break
    elif action == "h3s43":
        files, secs = queue(pika(seed=43), tag)
        print(f"{i} h3 seed43 (landscape): {secs:.0f}s", flush=True)
    elif action == "portrait":
        files, secs = queue(pika(seed=4030870659, w=480, h=864), tag)
        print(f"{i} portrait H3: {secs:.0f}s", flush=True)
    elif action == "kroma":
        files, secs = queue(mw.WORKFLOWS["Krea2 Kroma - er_sde 8 steps"], tag)
        print(f"{i} kroma image: {secs:.0f}s", flush=True)
    elif action == "anima":
        files, secs = queue(mw.WORKFLOWS["Anima - turbo 0.6 14 steps"], tag)
        print(f"{i} anima image: {secs:.0f}s", flush=True)
    else:
        sys.exit(f"unknown action {action}")
