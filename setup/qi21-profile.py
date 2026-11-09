# Per-node timing of Qwen-Image 2.1 jobs from ComfyUI's websocket "executing" events: where a warm job spends its
# time (text encoder vs sampling vs VAE). Runs each case twice with a different prompt, so the second run is warm
# but nothing is cached. Uses make-workflows.qwen21() like the bot.
#   [UNET=file] ~/ComfyUI/venv/bin/python qi21-profile.py [t2i] [edit] [edit2]
import asyncio
import importlib.util
import json
import os
import sys
import time
import uuid

import aiohttp  # in the ComfyUI venv

HOME = os.path.expanduser("~")
spec = importlib.util.spec_from_file_location("mw", os.path.join(HOME, "make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)
CASES = {"t2i": 0, "edit": 1, "edit2": 2}
PICS = ["qi21test/portrait.png", "qi21test/teashop.png"]


async def arun(graph):
    cid = str(uuid.uuid4())
    g = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in graph.items()}
    async with aiohttp.ClientSession() as s, s.ws_connect(f"http://127.0.0.1:8188/ws?clientId={cid}") as ws:
        async with s.post("http://127.0.0.1:8188/prompt", json={"prompt": g, "client_id": cid}) as r:
            pid = (await r.json())["prompt_id"]
        t0 = last = now = None
        node, times = None, {}
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            m = json.loads(msg.data)
            d = m.get("data", {})
            if d.get("prompt_id") not in (None, pid):
                continue
            now = time.time()
            if m["type"] == "execution_start":
                t0 = last = now
            elif m["type"] == "executing":
                if node is not None:
                    times[node] = times.get(node, 0) + now - last
                node, last = d.get("node"), now
                if node is None:
                    break
            elif m["type"] == "execution_error":
                raise SystemExit(json.dumps(d)[:2000])
    return now - t0, times


def run(graph):
    return asyncio.run(arun(graph))


for name in sys.argv[1:] or CASES:
    n = CASES[name]
    for i, prompt in enumerate(["Give her a red knitted scarf. Keep everything else the same.",
                                "Give her round glasses. Keep everything else the same."]):
        if not n:
            prompt = ["A red fox in a snowy forest at dawn, photograph.", "A lighthouse on a cliff at dusk, photograph."][i]
        g = mw.qwen21(os.environ.get("UNET", mw.QI21_UNET), edit=n, prompt=prompt)
        for k in range(n):
            g[f"img{k + 1}"]["inputs"]["image"] = PICS[k]
        g["noise"]["inputs"]["noise_seed"] = 42
        total, times = run(g)
        top = sorted(times.items(), key=lambda kv: -kv[1])
        print(f"{name} run {i + 1}: {total:.1f}s  " + "  ".join(f"{k} {v:.1f}" for k, v in top if v >= 0.05), flush=True)
