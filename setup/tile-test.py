# Seamless tiling test (ComfyUI v0.49.0 Seamless Tiling + Seamless Tiling (VAE) nodes) on the bot's own graphs.
# For each model: one plain render and one tiled render, same seed and prompt. The tiled graph is the bot's graph with
# SeamlessTiling put in front of every model consumer that isn't itself a model patch, and SeamlessTilingVAE on every
# VAE link. Writes <model>-plain.png, <model>-tile.png and <model>-tile-2x2.png (the tile repeated 2x2, so seams
# show) to OUT, and prints a seam score per image: mean |difference| across the wrap edges (right->left column,
# bottom->top row) divided by the mean |difference| between neighbouring pixels inside the image. A seamless tile
# scores about 1; an ordinary picture scores several times that.
#   cd ~/discord-bot && ~/ComfyUI/venv/bin/python ~/tile-test.py [model ...]     (default: one model per family)
import asyncio, io, os, sys, time, json, urllib.request
sys.path.insert(0, os.path.expanduser("~/discord-bot"))
import graphs
from comfy import Comfy
import numpy as np
from PIL import Image

OUT = os.environ.get("TEST_OUT", os.path.expanduser("~/discord-bot/test-out.tile"))
SCENE = "Seamless repeating texture, top-down view of autumn leaves scattered on mossy cobblestones, soft daylight"
ANIMA = "no humans, pattern, autumn leaves, cobblestones, moss, top-down, scenery"
PORT = {"big": "http://127.0.0.1:8188", "small": "http://127.0.0.1:8189"}
_info = {}


def object_info(url):
    if url not in _info:
        with urllib.request.urlopen(url + "/object_info") as r:
            _info[url] = json.load(r)
    return _info[url]


def tile_graph(g, info):
    def out_types(node):
        return info[node["class_type"]]["output"]
    patched = {}
    for key, node in list(g.items()):
        for name, val in node["inputs"].items():
            if not (isinstance(val, list) and len(val) == 2 and val[0] in g):
                continue
            t = out_types(g[val[0]])[val[1]]
            if t == "MODEL" and "MODEL" not in out_types(node):
                cls = "SeamlessTiling"
            elif t == "VAE" and "VAE" not in out_types(node) and name != "audio_vae":
                cls = "SeamlessTilingVAE"
            else:
                continue
            link = (val[0], val[1])
            if link not in patched:
                nid = f"tile{len(patched)}"
                g[nid] = {"class_type": cls, "inputs": {"model" if cls == "SeamlessTiling" else "vae": list(val),
                                                        "tile_x": True, "tile_y": True}}
                patched[link] = nid
            node["inputs"][name] = [patched[link], 0]
    return g, sorted(g[n]["class_type"] for n in patched.values())


def seam(img):
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    inner = (np.abs(np.diff(a, axis=1)).mean() + np.abs(np.diff(a, axis=0)).mean()) / 2
    wrap = (np.abs(a[:, 0] - a[:, -1]).mean() + np.abs(a[0] - a[-1]).mean()) / 2
    return wrap / max(inner, 1e-6)


async def one(model, tiled):
    family = graphs.ALL_MODELS[model][1]
    url = PORT[graphs.lane("image", model)]
    p = {"model": model, "prompt": ANIMA if family == "anima" else SCENE, "shape": "square", "quality": "fast",
         "negative": "", "rating": "safe", "seed": 42, "magic_prompt": False}
    g, note = graphs.image(p, "masterpiece, best quality, score_8, ")
    nodes = []
    if tiled:
        g, nodes = tile_graph(g, object_info(url))
    c = Comfy(url)
    t0 = time.time()
    try:
        files = await c.run(g, timeout=900)
    finally:
        close = getattr(c, "close", None)
        if close:
            await close()
    data = next(d for _, d in files if d)
    img = Image.open(io.BytesIO(data))
    name = f"{model}-{'tile' if tiled else 'plain'}"
    img.save(os.path.join(OUT, name + ".png"))
    if tiled:
        w, h = img.size
        big = Image.new("RGB", (w * 2, h * 2))
        for x in (0, w):
            for y in (0, h):
                big.paste(img, (x, y))
        big.resize((w, h)).save(os.path.join(OUT, name + "-2x2.png"))
    print(f"{name:24s} {time.time() - t0:5.0f}s seam {seam(img):5.2f} {' '.join(nodes)}"
          + (f"  note: {note}" if note else ""), flush=True)


async def main():
    os.makedirs(OUT, exist_ok=True)
    models = sys.argv[1:] or ["qwen21", "qwen21base", "kroma", "wulver", "moss", "ideogram46", "h3image", "h3",
                              "animaika"]
    for m in models:
        for tiled in (False, True):
            try:
                await one(m, tiled)
            except Exception as e:
                print(f"{m}-{'tile' if tiled else 'plain'}: FAILED {type(e).__name__}: {e}", flush=True)


asyncio.run(main())
