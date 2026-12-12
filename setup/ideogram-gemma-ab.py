"""Score the Qwen3-VL caption enhancer against a saved Keep Words comparison.
The legacy 'gemma' result field is retained for existing reports. Use the backend field for identity.
Pass URL NODE_DIR KEEPWORDS_AB.json OUT.json, or run ideogram-qwenvl-t2i-runner.sh.
"""
import hashlib
import os
from pathlib import Path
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
    raw = r["choices"][0]["message"]["content"] or ""
    chat.raw.append(raw)
    if r["choices"][0].get("finish_reason") == "length":
        raise RuntimeError("truncated caption")
    return raw


def load(path):
    im = np.asarray(Image.open(INPUT + path).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(im)[None]


sources = [Path(__file__), Path(ge.__file__), Path(AB), *sorted((Path(NODE_DIR)/"system_prompts").glob("*.txt"))]
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
results = []
for row in json.load(open(AB)):
    chat.tokens, chat.raw, t0 = 0, [], time.monotonic()
    size = row["size"]
    try:
        if isinstance(size[0], str):  # edit: reference files
            cap, why = ge.caption(chat, row["prompt"], row["seed"], images=[load(p) for p in size])
        else:
            cap, why = ge.caption(chat, row["prompt"], row["seed"], width=size[0], height=size[1])
    except ValueError as e:
        cap, why = "ERROR: %s" % e, [str(e)]
    secs = time.monotonic() - t0  # all tries
    def hits(text):
        return [not text.startswith("ERROR:") and bool(re.search(k, text, re.I)) for k in row["keys"]]
    row["gemma"] = {"backend": "qwen3vl", "caption": cap, "hits": hits(cap),
                    "raw_hits": hits(chat.raw[-1] if chat.raw else ""), "sha256": hashes,
                    "tokens": chat.tokens, "seconds": round(secs, 1), "retries": max(0, len(chat.raw) - 1), "retry_why": why}
    results.append(row)
    k = len(row["keys"])
    print("%-12s seed %d  off %d/%d  on %d/%d  gemma %d/%d  (%d tok, %.1f s, %d retries)" % (
        row["case"], row["seed"], sum(row["off"]["hits"]), k, sum(row["on"]["hits"]), k,
        sum(row["gemma"]["hits"]), k, chat.tokens, secs, len(why)), flush=True)
    with open(OUT + ".partial", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)

if not results or any(r["gemma"]["caption"].startswith("ERROR:") for r in results):
    raise SystemExit("Invalid captions. Partial results retained.")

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
for title, group in [("Text to image", t2i), ("Edits", [r for r in results if r not in t2i])]:
    if group:
        print(title, "raw", sum(sum(r["gemma"]["raw_hits"]) for r in group),
              "final", sum(sum(r["gemma"]["hits"]) for r in group), "/", sum(len(r["keys"]) for r in group),
              "mean", round(sum(r["gemma"]["seconds"] for r in group) / len(group), 2), "s")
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

os.replace(OUT + ".partial", OUT)
