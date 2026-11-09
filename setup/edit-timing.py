# Edit speed and quality, 2026-11-03: base Qwen 2.1 (turbo 8 steps, the bot's /edit default graph from
# make-workflows.qwen21) vs H3 Pika + chroma 1.0 (bot model h3chroma) vs H3 + Pruna's p-h3-image LoRA with Pruna's
# encoder and the SOL VAE (h3img-test.py graphs). 4 edit cases at ~1 MP, seed 42.
# Each job is split into model loading and diffusion from ComfyUI's websocket events: per-node times plus the
# sampler's per-step progress events (diffusion = steps x the time per step after the first; "sampler setup" is
# what the sampler node spends before its first step, i.e. moving the model to the GPU).
# Each setup starts after POST /free, so its first job loads every model (from the OS page cache or the disk;
# mincore shows how much of each file was cached). At the end of each setup the first case runs again with a
# trailing space in the prompt (forces a re-encode, same seed), which gives the same job warm.
#   ~/ComfyUI/venv/bin/python edit-timing.py      [SETUPS=qwen,chroma CASES="outfit ..."]
#   -> ~/edit-timing/<case>_<setup>.png, results.json, a table on stdout
import asyncio
import ctypes
import importlib.util
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid

import aiohttp  # in the ComfyUI venv
from PIL import Image

HOME = os.path.expanduser("~")
API = "http://127.0.0.1:8188"
OUT = os.path.join(HOME, "edit-timing")
MODELS = os.path.join(HOME, "ComfyUI/models")
spec = importlib.util.spec_from_file_location("mw", os.path.join(HOME, "make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)
src = open(os.path.join(HOME, "h3img-test.py")).read()
h3 = {"__name__": "h3img"}
exec(compile(src[:src.rindex("\nmain()")], "h3img-test.py", "exec"), h3)  # graph(), size_for(), EDITS

CASES = os.environ.get("CASES", "outfit sign_text style_anime two_cat_in_shop").split()
SETUPS = {  # name: h3img-test.py env (None = Qwen)
    "qwen": None,
    "chroma": {"LORA": "pika+chroma"},
    "pruna": {"LORA": "pruna", "TE": "pruna", "VAE": "sol"},
    # Pruna's README: edits work best at 4 or 8 MP; its edit workflow scales image_1 to 4 MP (ImageScaleToTotalPixels
    # lanczos, steps of 32) and leaves width/height 0 so p-h3-image Conditioning edits at that size
    "pruna4mp": {"LORA": "pruna", "TE": "pruna", "VAE": "sol", "MP": "4"},
}
H3_ENV = ("LORA", "TE", "VAE", "UNET", "COND", "SHIFT", "CFG", "STEPS", "SAMPLER", "SCHED", "BYPASS", "LORA_STR",
          "WRAP", "SEED", "MP")
LOAD = {"UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly", "LoraLoaderBypassModelOnly", "LoadImage",
        "ImageScaleToTotalPixels"}
ENCODE = {"TextEncodeQwenImage21", "MiniMaxH3ReferenceToVideo", "PH3ImageConditioning"}
pcie, stop = [], threading.Event()


def build(setup, case, bust):
    prompt, refs = h3["EDITS"][case]
    if SETUPS[setup] is None:  # Qwen says "the first image" where H3 says <Picture 1>
        p = prompt.replace("<Picture 1>", "the first image").replace("<Picture 2>", "the second image")
        g = mw.qwen21(mw.QI21_BASE, edit=len(refs), prompt=p + (" " if bust else ""), fast="turbo")
        for i, s in enumerate(refs, 1):
            g[f"img{i}"]["inputs"]["image"] = f"qi21test/{s}.png"
        g["noise"]["inputs"]["noise_seed"] = 42
        return g, "sampler"
    for k in H3_ENV:
        os.environ.pop(k, None)
    os.environ.update(SETUPS[setup])
    if "<Picture" not in prompt:
        prompt = "Edit <Picture 1>. " + prompt
    im = Image.open(os.path.join(HOME, "ComfyUI/input/qi21test", refs[0] + ".png"))
    mp = float(SETUPS[setup].get("MP", 1))
    w, h = h3["size_for"](mp, im.width / im.height)
    g = h3["graph"](prompt + (" " if bust else ""), refs, w, h)
    if mp > 1 and g["cond"]["class_type"] == "PH3ImageConditioning":  # as in Pruna's edit workflow
        g["scale1"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {
            "image": ["img0", 0], "upscale_method": "lanczos", "megapixels": mp, "resolution_steps": 32}}
        g["cond"]["inputs"].update({"images.image_1": ["scale1", 0], "width": 0, "height": 0})
    return g, "sample"


async def arun(graph, sampler):
    cid = str(uuid.uuid4())
    g = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in graph.items()}
    async with aiohttp.ClientSession() as s, s.ws_connect(f"{API}/ws?clientId={cid}", max_msg_size=0) as ws:
        async with s.post(f"{API}/prompt", json={"prompt": g, "client_id": cid}) as r:
            res = await r.json()
        if "prompt_id" not in res:
            raise SystemExit(json.dumps(res)[:3000])
        pid = res["prompt_id"]
        t0 = last = now = None
        node, times, starts, steps = None, {}, {}, []
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:  # binary = previews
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
                starts.setdefault(node, now)
            elif m["type"] == "progress" and d.get("node") == sampler:
                steps.append((now, d["value"], d["max"]))
            elif m["type"] == "execution_error":
                raise SystemExit(json.dumps(d)[:3000])
    return pid, now - t0, t0, now, times, starts, steps


def get(path):
    return json.load(urllib.request.urlopen(API + path))


def wait_idle():
    waited = 0
    while True:
        q = get("/queue")
        if not q["queue_running"] and not q["queue_pending"]:
            return waited
        time.sleep(5)
        waited += 5


def free():
    req = urllib.request.Request(API + "/free", json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                 {"Content-Type": "application/json"})
    urllib.request.urlopen(req).read()
    time.sleep(5)


def model_files(graph):
    names = {n["inputs"][k] for n in graph.values() for k in ("unet_name", "clip_name", "vae_name", "lora_name")
             if k in n["inputs"]}
    found = {}
    for root, _, files in os.walk(MODELS, followlinks=True):
        for f in files:
            if f in names and f not in found:
                found[f] = os.path.join(root, f)
    return found


def cached(paths):
    """fraction of each file in the OS page cache, via mincore(2) (no fincore on the server); reads nothing"""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    page = os.sysconf("SC_PAGE_SIZE")
    res = {}
    for name, path in paths.items():
        size = os.path.getsize(path)
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
            vec = (ctypes.c_ubyte * ((size + page - 1) // page))()
            libc.mincore(addr, size, vec)
            libc.munmap(addr, size)
            res[name] = round(sum(bytes(vec)) / len(vec), 2)
        finally:
            os.close(fd)
    return res


def pcie_reader():
    # nvidia-smi dmon -s t: rxpci in MB/s once a second = host RAM -> VRAM traffic
    p = subprocess.Popen(["nvidia-smi", "dmon", "-s", "t", "-d", "1"], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        if stop.is_set():
            break
        f = line.split()
        if f and f[0].isdigit():
            pcie.append((time.time(), float(f[1])))
    p.terminate()


def job(setup, case, bust, label):
    g, sampler = build(setup, case, bust)
    waited = wait_idle()
    pid, total, t0, t1, times, starts, steps = asyncio.run(arun(g, sampler))
    out = get(f"/history/{pid}")[pid]["outputs"]["save"]["images"][0]
    shutil.copy(os.path.join(HOME, "ComfyUI/output", out["subfolder"], out["filename"]), os.path.join(OUT, label + ".png"))
    cls = {k: n["class_type"] for k, n in g.items()}
    by = lambda kinds: sum(v for k, v in times.items() if cls.get(k) in kinds)
    first = next(t for t, v, _ in steps if v == 1)
    last, n = max((t, m) for t, v, m in steps if v == m)
    per_step = (last - first) / (n - 1)
    r = {"label": label, "setup": setup, "case": case, "warm_rerun": bust, "prompt_id": pid, "total": total,
         "loaders": by(LOAD), "encode": by(ENCODE), "sampler_node": times.get(sampler, 0),
         "sampler_setup": first - starts[sampler] - per_step, "steps": n, "per_step": per_step,
         "diffusion": per_step * n, "decode": by({"VAEDecode"}),
         "ram_to_vram_gb": sum(x[1] for x in pcie if t0 <= x[0] <= t1 + 1) / 1024,
         "size": list(Image.open(os.path.join(OUT, label + ".png")).size), "waited_for_queue": waited}
    r["other"] = total - r["loaders"] - r["encode"] - r["sampler_node"] - r["decode"]
    print(f"{label:28s} {total:6.1f}s  loaders {r['loaders']:5.1f}  encode {r['encode']:5.1f}  sampler setup "
          f"{r['sampler_setup']:5.1f}  diffusion {r['diffusion']:5.1f} ({n}x{per_step:.2f})  decode {r['decode']:4.1f}  "
          f"other {r['other']:4.1f}  RAM->VRAM {r['ram_to_vram_gb']:5.1f} GB  {r['size'][0]}x{r['size'][1]}"
          + (f"  (waited {waited}s for the queue)" if waited else ""), flush=True)
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    threading.Thread(target=pcie_reader, daemon=True).start()
    before = set(get("/history?max_items=500"))
    results, cache_state, mine = [], {}, set()
    for setup in os.environ.get("SETUPS", "qwen,chroma").split(","):
        wait_idle()
        free()
        cache_state[setup] = cached(model_files(build(setup, CASES[0], False)[0]))
        print(f"== {setup}: page cache before loading {cache_state[setup]}", flush=True)
        for i, case in enumerate(CASES):
            results.append(job(setup, case, False, f"{case}_{setup}"))
        results.append(job(setup, CASES[0], True, f"{CASES[0]}_{setup}_warm"))
        mine |= {r["prompt_id"] for r in results}
    stop.set()
    foreign = sorted(set(get("/history?max_items=500")) - before - mine)
    if foreign:
        print("WARNING: other jobs ran during the test:", foreign, flush=True)
    path = os.path.join(OUT, "results.json")  # merged with earlier runs (SETUPS= subsets), newer labels win
    old = json.load(open(path)) if os.path.exists(path) else {"results": [], "page_cache": {}, "foreign_jobs": []}
    labels = {r["label"] for r in results}
    json.dump({"results": [r for r in old["results"] if r["label"] not in labels] + results,
               "page_cache": {**old["page_cache"], **cache_state}, "foreign_jobs": old["foreign_jobs"] + foreign},
              open(path, "w"), indent=1)


main()
