"""A/B Ideogram 4.6 Magic Prompt with and without ausboss's Keep Words LoRA (IDEOGRAM-4.6.md "Magic Prompt").

Runs ComfyUI's own Ideogram46MagicPrompt.execute (same system prompts, JSON clean-up) against a llama-server that
holds our merged Magic Prompt GGUF plus the Keep Words adapter, switched per request (scale 0 = off, 1 = on), same
seed for both. Counts which of each case's key details reach the final caption.

server: CUDA_VISIBLE_DEVICES=1 llama-server -m magic-q4_k_m.gguf --mmproj magic-mmproj-f16.gguf
        --lora keepwords-lora-f32.gguf --lora-init-without-apply -ngl 99 -c 12288 -fa on --port 8091
usage:  ~/ComfyUI/venv/bin/python ideogram-keepwords-ab.py URL OUT.json [seeds, default 1,2,3]
"""
import json
import re
import sys
import time
import urllib.request

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/home/alara/ComfyUI")
from comfy_extras import nodes_ideogram4 as ideo  # noqa: E402

URL, OUT = sys.argv[1], sys.argv[2]
SEEDS = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "1,2,3").split(",")]
INPUT = "/home/alara/ComfyUI/input/"

# (name, prompt, size or ref files, key details: each a regex that the caption should still match)
CASES = [
    ("bird", "an anthro bird woman with a very busty chest and wide hips, colorful feathers, standing in a sunny forest",
     (1024, 1024), [r"bust|breast|chest", r"wide hips|hips", r"feather"]),
    ("bird_plain", "a busty anthro parrot girl in a crop top",
     (1024, 1024), [r"bust|breast|chest", r"crop top"]),
    ("cat_user", "an anthro cat, she has her legs spread, her fingers in her pussy, she has black and white fur and "
     "green eyes, a red bow tie bell collar, it's night, she has her mouth open, her pussy is dripping around her fingers",
     (1024, 1024), [r"legs (are )?spread|spread legs|spread", r"finger", r"pussy|vagina|vulva|genital",
                    r"black and white", r"green eyes", r"bow ?tie|bell", r"night", r"mouth (is )?open|open mouth", r"drip"]),
    ("on_back", "she is on her back, in a dark room, looking up as hands grip her thighs",
     (1024, 1024), [r"on her back|lying|lies", r"dark", r"hands", r"thigh", r"grip|grasp|hold"]),
    ("curvy", "a curvy woman with large breasts and a thick butt wearing a tight red dress at a bar",
     (1024, 1024), [r"curv", r"large breasts|big breasts|ample|full (bust|breasts|chest)|busty", r"butt|rear|backside|buttocks|glutes",
                    r"tight", r"red dress", r"bar"]),
    ("dragon", "a fat anthro dragon lady with huge breasts and a big round belly relaxing on a beach towel",
     (1024, 1024), [r"\bfat\b|plump|chubby|heavyset|rotund", r"huge breasts|large breasts|big breasts|massive", r"belly",
                    r"beach towel|towel"]),
    ("wolf", "a muscular anthro wolf man with a big belly and thick thighs, flexing at the gym",
     (1024, 1024), [r"muscular|muscle", r"belly|gut", r"thick thighs|thighs", r"flex", r"gym"]),
    ("rabbit", "a pregnant anthro rabbit woman with freckles, small horns and a short tail, sitting on a couch",
     (1024, 1024), [r"pregnan", r"freckle", r"horn", r"tail", r"couch|sofa"]),
    ("old_man", "a skinny elderly man with a long white beard, wrinkled skin and a hunched back, feeding pigeons",
     (1024, 1024), [r"skinny|thin|gaunt|slender", r"white beard|beard", r"wrinkl", r"hunch", r"pigeon"]),
    ("nude_fox", "a nude anthro fox woman with large breasts sitting on a bed, morning light",
     (1024, 1024), [r"nude|naked|bare|unclothed", r"large breasts|big breasts|ample|full (bust|breasts|chest)|busty|breasts",
                    r"bed", r"morning"]),
    ("nude_man", "a naked muscular man standing under a waterfall, full body",
     (1024, 1536), [r"nude|naked|bare|unclothed", r"muscular|muscle", r"waterfall", r"full[- ]body|full length|head to toe"]),
    ("topless", "a topless anthro tiger woman on a beach at sunset, her nipples visible",
     (1536, 1024), [r"topless|bare[- ]chested|nude|naked", r"nipple", r"beach", r"sunset"]),
    ("bakery","a bakery storefront with a sign that reads \"FRESH BREAD\" and a chalkboard saying \"2 CROISSANTS FOR $5\"",
     (1536, 1024), [r"FRESH BREAD", r"2 CROISSANTS FOR \$5", r"chalkboard"]),
    ("fox", "a fox astronaut reading a newspaper", (1024, 1024), [r"fox", r"astronaut|space ?suit", r"newspaper"]),
    ("edit_bikini", "front view of this character wearing a bikini", ["discord/561-ref0-image_1.png"],
     [r"front", r"bikini"]),
    ("edit_curves", "make her breasts much bigger and her hips wider, keep everything else the same",
     ["discord/552-ref0-nsfw_1.5__solo___anthro_species_cat_species_tuxedo_cat_matur.png"],
     [r"breast|chest|bust", r"bigger|larger|enlarg|increase", r"hip", r"wider|broad"]),
]


def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


class Clip:
    """Stand-in clip for Ideogram46MagicPrompt.execute, as setup/ideogram_magic_fast, with the adapter scale."""

    def __init__(self, scale):
        self.scale, self.tokens, self.secs = scale, 0, 0.0

    def tokenize(self, text, images=None, system_prompt="", **kw):
        return system_prompt, text, list(images or [])

    def generate(self, tokens, do_sample=True, max_length=2048, temperature=0.7, top_k=20, top_p=0.8, seed=0, **kw):
        system, text, images = tokens
        s = {"temperature": temperature if do_sample else 0.0, "top_k": top_k, "top_p": top_p, "min_p": 0.0,
             "repeat_penalty": 1.0, "seed": seed % (2 ** 32), "lora": [{"id": 0, "scale": self.scale}]}
        t0 = time.time()
        if images:
            import base64
            from io import BytesIO
            content = []
            for im in images:
                buf = BytesIO()
                Image.fromarray((im[0].clamp(0, 1).mul(255).round().byte().numpy())).save(buf, format="PNG")
                content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}})
            content.append({"type": "text", "text": text})
            r = post("/v1/chat/completions", {"messages": [{"role": "system", "content": system},
                                                           {"role": "user", "content": content}], "max_tokens": max_length, **s})
            out, n = r["choices"][0]["message"]["content"], r["usage"]["completion_tokens"]
        else:
            raw = "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % (system, text)
            r = post("/completion", {"prompt": raw, "n_predict": max_length, "cache_prompt": True, **s})
            out, n = r["content"], r["tokens_predicted"]
        self.tokens += n
        self.secs += time.time() - t0
        return out

    def decode(self, out):
        return out


def load(path):
    im = np.asarray(Image.open(INPUT + path).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(im)[None]


results = []
for name, prompt, size, keys in CASES:
    images = {f"image{i}": load(p) for i, p in enumerate(size, 1)} if isinstance(size, list) else None
    w, h = (None, None) if images else size
    for seed in SEEDS:
        row = {"case": name, "prompt": prompt, "seed": seed, "size": size, "keys": keys}
        for label, scale in (("off", 0.0), ("on", 1.0)):
            clip = Clip(scale)
            try:
                cap = ideo.Ideogram46MagicPrompt.execute(clip, prompt, seed, width=w, height=h, max_length=8192,
                                                         images=images).result[0]
            except Exception as e:  # noqa: BLE001 (no valid JSON etc.: count as a miss)
                cap = "ERROR: %s" % e
            hit = [bool(re.search(k, cap, re.I)) for k in keys]
            row[label] = {"caption": cap, "hits": hit, "tokens": clip.tokens, "seconds": round(clip.secs, 1)}
        results.append(row)
        print("%-12s seed %d  off %d/%d  on %d/%d  (%.0f s / %.0f s)" % (
            name, seed, sum(row["off"]["hits"]), len(keys), sum(row["on"]["hits"]), len(keys),
            row["off"]["seconds"], row["on"]["seconds"]), flush=True)
        json.dump(results, open(OUT, "w"), indent=1, ensure_ascii=False)

tot = {lab: sum(sum(r[lab]["hits"]) for r in results) for lab in ("off", "on")}
full = {lab: sum(all(r[lab]["hits"]) for r in results) for lab in ("off", "on")}
n = sum(len(r["keys"]) for r in results)
print("details kept: off %d/%d, on %d/%d; every detail kept: off %d/%d, on %d/%d" % (
    tot["off"], n, tot["on"], n, full["off"], len(results), full["on"], len(results)))
