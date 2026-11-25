# One Pika video (the bot's /video graph), its latent decoded by the SOL VAE (in use) and by other VAEs in the same
# graph, so they compare on the SAME latent; prints how long each decode node ran and the GPU memory peak around it
# (nvidia-smi every 0.2 s). 2026-11-11, LynnReal light VAE test.
#   [SECONDS=5|10 SHAPE=portrait|landscape SEED=n] venv/bin/python vae-video-test.py lynn [more VAE files...]
#   (a short name = a key of VAES below, or a file name in models/vae)
import asyncio
import os
import subprocess
import sys
import threading
import time

import graphs
from comfy import Comfy

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test-out")
VAES = {"lynn": "minimax_h3_lynnreal_light_vae_int8_convrot.safetensors"}
PROMPT = ("The camera slowly pushes in as the fox adventurer turns and walks along the misty cliff path at golden "
          "hour, cloak blowing in the wind, then stops and looks toward a distant castle. Audio: wind, footsteps on "
          "gravel, distant birds.")

mem = []  # (time, MiB used)


def watch(stop):
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        if out:
            mem.append((time.time(), int(out)))
        time.sleep(0.2)


async def main():
    os.makedirs(OUT, exist_ok=True)
    secs, shape, seed = int(os.environ.get("SECONDS", 5)), os.environ.get("SHAPE", "portrait"), int(os.environ.get("SEED", 42))
    g = graphs.video({"prompt": PROMPT, "seconds": secs, "shape": shape, "seed": seed, "lora": None})
    g["save"]["inputs"]["filename_prefix"] = "vaetest/sol"
    names = {"decode": "sol"}
    for i, v in enumerate(sys.argv[1:]):
        key = f"x{i}"
        g[f"{key}_vae"] = {"class_type": "VAELoader", "inputs": {"vae_name": VAES.get(v, v)}}
        g[f"{key}_decode"] = {"class_type": "VAEDecode", "inputs": {"samples": g["decode"]["inputs"]["samples"],
                                                                    "vae": [f"{key}_vae", 0]}}
        g[f"{key}_video"] = {"class_type": "CreateVideo", "inputs": {**g["video"]["inputs"],
                                                                     "images": [f"{key}_decode", 0]}}
        g[f"{key}_save"] = {"class_type": "SaveVideo", "inputs": {**g["save"]["inputs"], "video": [f"{key}_video", 0],
                                                                  "filename_prefix": f"vaetest/{v}"}}
        names[f"{key}_decode"] = v
    starts = []  # (time, node) as nodes start

    async def progress(node, value, mx):
        if value is None and (not starts or starts[-1][1] != node):
            starts.append((time.time(), node))

    stop = threading.Event()
    threading.Thread(target=watch, args=(stop,), daemon=True).start()
    c = Comfy("http://127.0.0.1:8188")
    t0 = time.time()
    try:
        files = await c.run(g, on_progress=progress, timeout=3600)
    finally:
        stop.set()
        await c.close()
    end = time.time()
    print(f"job {end - t0:.0f} s, {secs} s {shape} clip, seed {seed}")
    for i, (t, node) in enumerate(starts):
        if node in names:
            t1 = starts[i + 1][0] if i + 1 < len(starts) else end
            peak = max((m for tm, m in mem if t <= tm <= t1), default=0)
            print(f"  {names[node]:>6} decode: {t1 - t:6.1f} s   GPU memory peak {peak} MiB")
    for name, data in files:
        path = os.path.join(OUT, f"vae-{seed}-{os.path.basename(name)}")
        with open(path, "wb") as f:
            f.write(data)
        print("  saved", path, f"({len(data) / 2 ** 20:.1f} MB)")


asyncio.run(main())
