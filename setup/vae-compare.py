# One H3 generation (base fl2va + Pika, make-workflows pika()), with the sampled latent decoded by two video VAEs in the
# same graph, so any difference between the two clips is the VAE alone. Times every node from ComfyUI's websocket
# and samples GPU memory (nvidia-smi, includes ComfyUI's cached allocations) during each decode.
#   python vae-compare.py [other_vae] [seed] [t2v|flf]   (default: minimax_h3_sol_vae_fp16.safetensors, 42, t2v)
import asyncio
import importlib.util
import json
import subprocess
import sys
import threading
import time
import uuid

import aiohttp

spec = importlib.util.spec_from_file_location("mw", "/home/alara/make-workflows.py")
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

other = sys.argv[1] if len(sys.argv) > 1 else "minimax_h3_sol_vae_fp16.safetensors"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
mode = sys.argv[3] if len(sys.argv) > 3 else "t2v"
tag = other.replace("minimax_h3_", "").replace(".safetensors", "")

g = mw.pika()
if mode == "flf":
    g["first"] = {"class_type": "LoadImage", "inputs": {"image": "v100_flf_first.png"}}
    g["last"] = {"class_type": "LoadImage", "inputs": {"image": "v100_flf_last.png"}}
    g["cond"]["inputs"].update(first_frame=["first", 0], last_frame=["last", 0])
g["noise"]["inputs"]["noise_seed"] = seed
g["save"]["inputs"]["filename_prefix"] = f"video/vae_stock_{mode}_s{seed}"
g["vae2"] = {"class_type": "VAELoader", "inputs": {"vae_name": other}}
g["decode2"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae2", 0]}}
g["video2"] = {"class_type": "CreateVideo", "inputs": {"images": ["decode2", 0], "audio": ["adecode", 0], "fps": 24.0}}
g["save2"] = {"class_type": "SaveVideo", "inputs": {"video": ["video2", 0], "filename_prefix": f"video/vae_{tag}_{mode}_s{seed}",
                                                     "format": "auto"}}
prompt = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()}

mem, stop = [], False


def poll_mem():
    while not stop:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        mem.append((time.time(), int(out.strip() or 0)))
        time.sleep(0.5)


async def run():
    cid = str(uuid.uuid4())
    events = []
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(f"ws://127.0.0.1:8188/ws?clientId={cid}", max_msg_size=0) as ws:
            async with s.post(mw.API + "/prompt", json={"prompt": prompt, "client_id": cid}) as r:
                pid = (await r.json())["prompt_id"]
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                m = json.loads(msg.data)
                d = m.get("data", {})
                if d.get("prompt_id") != pid:
                    continue
                if m["type"] == "executing":
                    events.append((time.time(), d.get("node")))
                    if d.get("node") is None:
                        break
                elif m["type"] == "execution_error":
                    sys.exit(json.dumps(d, indent=1)[:3000])
        async with s.get(f"{mw.API}/history/{pid}") as r:
            hist = (await r.json())[pid]
    return events, hist


threading.Thread(target=poll_mem, daemon=True).start()
events, hist = asyncio.run(run())
stop = True
timing = {}
for (t, node), (t_next, _) in zip(events, events[1:]):
    peak = max((m for tm, m in mem if t <= tm <= t_next), default=None)
    timing[node] = (t_next - t, peak)
for node in ("sample", "decode", "decode2"):
    if node in timing:
        print(f"{node:8s} {timing[node][0]:6.1f} s   peak GPU memory {timing[node][1]} MiB")
print(f"total    {events[-1][0] - events[0][0]:6.1f} s")
for out in hist["outputs"].values():
    for v in out.get("videos", []) + out.get("images", []):
        print(f"/home/alara/ComfyUI/output/{v.get('subfolder', '')}/{v['filename']}")
