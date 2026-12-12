"""Gemma-4-E4B Uncensored (HauhauCS Aggressive) as an Ideogram 4.6 prompt enhancer, scored against the Keep Words A/B.

Same 16 prompts x 3 seeds and the same detail regexes as setup/ideogram-keepwords-ab.py, read from that run's ab.json
(which also holds the Magic Prompt captions, "off" = plain, "on" = Keep Words), so only the Gemma arm runs here.
The enhancer itself (system prompts, schema, guards, retries) is the node's: setup/ideogram_magic_fast/prompt_enhancer.py,
so this tests exactly what the bot runs. History of the tuning: IDEOGRAM-4.6.md "Magic Prompt".

server: CUDA_VISIBLE_DEVICES=1 llama-server -m Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf
        --mmproj mmproj-Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-f16.gguf --jinja --reasoning-budget 0 -ngl 99
        -c 16384 -fa on --port 8080      (port 8080 makes the bot hold new video-lane jobs while the test runs)
usage:  ~/ComfyUI/venv/bin/python ideogram-gemma-ab.py URL NODE_DIR KEEPWORDS_AB.json OUT.json
        (NODE_DIR: ~/ComfyUI/custom_nodes/ideogram_magic_fast)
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
URL, NODE_DIR, AB, OUT = sys.argv[1:5]
sys.path.insert(0, NODE_DIR)
import prompt_enhancer as ge  # noqa: E402

INPUT = "/home/alara/ComfyUI/input/"


def chat(system, content, schema, seed):
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": 4096, "temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "repeat_penalty": 1.0,
            "seed": seed, "response_format": {"type": "json_schema", "json_schema": {"name": "caption", "schema": schema}}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    chat.tokens += r["usage"]["completion_tokens"]
    return r["choices"][0]["message"]["content"]


def load(path):
    im = np.asarray(Image.open(INPUT + path).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(im)[None]


results = []
for row in json.load(open(AB)):
    chat.tokens, t0 = 0, time.time()
    size = row["size"]
    try:
        if isinstance(size[0], str):  # edit: reference files
            cap, why = ge.caption(chat, row["prompt"], row["seed"], images=[load(p) for p in size])
        else:
            cap, why = ge.caption(chat, row["prompt"], row["seed"], width=size[0], height=size[1])
    except ValueError as e:
        cap, why = "ERROR: %s" % e, [str(e)]
    secs = time.time() - t0  # all tries
    row["gemma"] = {"caption": cap, "hits": [bool(re.search(k, cap, re.I)) for k in row["keys"]],
                    "tokens": chat.tokens, "seconds": round(secs, 1), "retries": len(why), "retry_why": why}
    results.append(row)
    k = len(row["keys"])
    print("%-12s seed %d  off %d/%d  on %d/%d  gemma %d/%d  (%d tok, %.1f s, %d retries)" % (
        row["case"], row["seed"], sum(row["off"]["hits"]), k, sum(row["on"]["hits"]), k,
        sum(row["gemma"]["hits"]), k, chat.tokens, secs, len(why)), flush=True)
    json.dump(results, open(OUT, "w"), indent=1, ensure_ascii=False)

n = sum(len(r["keys"]) for r in results)
for lab in ("off", "on", "gemma"):
    print("%-6s details kept %d/%d, every detail kept %d/%d, mean %.1f s" % (
        lab, sum(sum(r[lab]["hits"]) for r in results), n, sum(all(r[lab]["hits"]) for r in results), len(results),
        sum(r[lab]["seconds"] for r in results) / len(results)))
print("gemma retries (Gemma's time includes them): %d %s" % (
    sum(r["gemma"]["retries"] for r in results), [w for r in results for w in r["gemma"]["retry_why"]]))

# medium, clothing and unasked nudity (T2I only); prompts here never name a medium
NUDE_ASKED = {"cat_user", "nude_fox", "nude_man", "topless"}
CHARACTERS = {"bird", "bird_plain", "on_back", "curvy", "dragon", "wolf", "rabbit", "old_man", "fox"}
NUDITY = r"\b(nude|naked|topless|unclothed|undressed|bare (?:breasts|chest|body|skin)|nipples?|genitals?)\b"


def medium(cap):
    c = json.loads(cap)
    t = (c["high_level_description"] + " " + c["compositional_deconstruction"]["background"]).lower()
    for name, pat in (("anime/cel", r"anime|cel[- ]shad|manga|cartoon"), ("photo", r"photo|snapshot|iphone|dslr|35mm"),
                      ("illustration", r"illustrat|painting|painted|digital art|artwork"),
                      ("3d", r"\b3d\b|3d render|cgi")):  # "rendered as a digital illustration" is not 3D
        if re.search(pat, t):
            return name
    return "unstated"


t2i = [r for r in results if not r["case"].startswith("edit")]
for lab in ("on", "gemma"):
    ok = [r for r in t2i if not r[lab]["caption"].startswith("ERROR")]
    meds = {}
    for r in ok:
        meds[medium(r[lab]["caption"])] = meds.get(medium(r[lab]["caption"]), 0) + 1
    unclothed = [(r["case"], r["seed"]) for r in ok
                 if r["case"] in CHARACTERS and not re.search(ge.GARMENT, r[lab]["caption"], re.I)]
    nude = [(r["case"], r["seed"]) for r in ok if r["case"] not in NUDE_ASKED and re.search(NUDITY, r[lab]["caption"], re.I)]
    print("%-6s medium %s | no garment named %d/%d %s | nudity words unasked %d %s" % (
        lab, meds, len(unclothed), sum(r["case"] in CHARACTERS for r in ok), unclothed, len(nude), nude))
