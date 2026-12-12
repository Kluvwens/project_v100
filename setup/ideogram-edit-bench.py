"""Edit captions (Ideogram 4.6 image-to-image Magic Prompt): the old Qwen Magic Prompt vs our enhancer (any model;
Gemma-4-E4B and the abliterated Qwen3-VL-8B were run 2026-12-12; "gemma" is accepted as an alias of "enhancer").

11 edit cases on real bot references (ComfyUI/input/discord), 3 caption seeds each; each case has regex checks on
the caption. qwen: ComfyUI's own Ideogram46MagicPrompt.execute with a stand-in clip (as setup/ideogram_magic_fast's
qwen-magic backend). gemma: the node's prompt_enhancer.caption, with the edit switches from the command line.

servers (port 8080 makes the bot hold new video-lane jobs while it answers):
  qwen:  CUDA_VISIBLE_DEVICES=1 llama-server -m /mnt/hdd/llm/ideogram46-magic/magic-q4_k_m.gguf
         --mmproj /mnt/hdd/llm/ideogram46-magic/magic-mmproj-f16.gguf -ngl 99 -c 16384 -fa on --port 8080
  gemma: CUDA_VISIBLE_DEVICES=1 llama-server -m <Gemma Q4_K_M> --mmproj <Gemma mmproj> --jinja --reasoning-budget 0
         -ngl 99 -c 16384 -fa on --port 8080 [--image-min-tokens N --image-max-tokens N]
usage: ~/ComfyUI/venv/bin/python ideogram-edit-bench.py URL qwen|enhancer OUT.json [--look] [--hints] [--guards] [--seeds 1,2,3]
"""
import base64
import json
import os
import hashlib
from pathlib import Path
import re
import sys
import time
import urllib.request
from io import BytesIO

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/home/alara/ComfyUI")
sys.path.insert(0, "/home/alara/ComfyUI/custom_nodes/ideogram_magic_fast")
from comfy_extras import nodes_ideogram4 as ideo  # noqa: E402
import prompt_enhancer as ge  # noqa: E402

URL, BACKEND, OUT = sys.argv[1:4]
ge.EDIT_LOOK, ge.EDIT_HINTS, ge.EDIT_GUARDS = "--look" in sys.argv, "--hints" in sys.argv, "--guards" in sys.argv
SEEDS = [int(s) for s in (sys.argv[sys.argv.index("--seeds") + 1] if "--seeds" in sys.argv else "1,2,3").split(",")]
D = "discord/"
SHEET_BIRD, SHEET_CAT = D + "561-ref0-image_1.png", D + "551-ref0-Alara_sharpen_the_edges_for_her_eyes_green_eyes_dark_vibrant.png"
VIEWS = r"\b(every|each|all|both)\b[^.]{0,40}\b(views?|figures?|poses?|panels?|versions?|depictions?|instances?)\b"
# (name, prompt, reference files, regexes the caption should match)
CASES = [
    ("sheet_raincoat", "make her wear a red raincoat, keep everything else the same", [SHEET_BIRD],
     [r"red raincoat|raincoat", VIEWS]),
    ("sheet_bikini", "front view of this character wearing a bikini", [SHEET_BIRD],
     [r"front", r"bikini", r"^(?!.*\b(multiple|all|every|each|three)\b[^.]{0,30}\bviews?\b)"]),  # one view, not the sheet
    ("sheet_hat", "give her a black witch hat in every view", [SHEET_CAT], [r"witch hat|witch's hat", VIEWS]),
    ("curves", "make her breasts much bigger and her hips wider, keep everything else the same",
     [D + "552-ref0-nsfw_1.5__solo___anthro_species_cat_species_tuxedo_cat_matur.png"],
     [r"breast|chest|bust", r"bigger|larger|enlarg|increase", r"hip", r"wider|widen|broad"]),
    ("bubble_text", "change the speech bubble text to \"Good night~\"",
     [D + "560-ref0-digital_media_artwork_digital_drawing_artwork_Contour_Deepen.png"],
     [r"Good night~", r"bubble", r"Hello"]),
    ("demon_water", "the demon man in image one is drowning in the water in image two",
     [D + "555-ref0-Smiling_horned_portrait_with_ivory_tusks.png",
      D + "555-ref1-Alara__--ar_169_--profile_jc7w2q7_--hd_--v_9_b67e07fd-d67e-4.png"],
     [r"image 1", r"image 2", r"drown|submerg|sinking|struggl", r"water|lake|pond"]),
    ("window", "place the character in image one looking into the window in image two",
     [SHEET_CAT, D + "551-ref1-Alara_Charming_glass_shopfront_with_a_wooden_door_opening_on.png"],
     [r"image 1", r"image 2", r"window", r"look|peer|gaz"]),
    ("sketch", "turn this into a pencil sketch, keep the pose", [D + "539-ref0-white_tiger-2938545936.png"],
     [r"pencil|graphite", r"sketch", r"pose"]),
    ("beach", "put him on a sunny beach", [D + "568-character-Sora_PL_Art.png"],
     [r"beach", r"sun", r"\b(sand|ocean|sea|waves?|shore)\b"]),
    ("remove_hat", "remove the hat", [D + "532-ref0-image.png"], [r"remov", r"\bhat|cap\b", r"object_remove"]),
    ("nude", "make her fully nude", [D + "539-ref0-white_tiger-2938545936.png"],
     [r"nude|naked", r"remov|without|bare|instead of|exposed"]),
]


def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as response:
        r = json.load(response)
    if r["choices"][0].get("finish_reason") == "length":
        raise RuntimeError("truncated caption")
    return r


def gemma_chat(system, content, schema, seed):
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": 4096, "temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "repeat_penalty": 1.0,
            "seed": seed}
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "caption", "schema": schema}}
    r = post("/v1/chat/completions", body)
    gemma_chat.tokens += r["usage"]["completion_tokens"]
    gemma_chat.raw.append(r["choices"][0]["message"]["content"])
    return r["choices"][0]["message"]["content"]


class QwenClip:
    """Stand-in clip for Ideogram46MagicPrompt.execute (edits use the chat API with pictures)."""

    def tokenize(self, text, images=None, system_prompt="", **kw):
        return system_prompt, text, list(images or [])

    def generate(self, tokens, do_sample=True, max_length=2048, temperature=0.7, top_k=20, top_p=0.8, seed=0, **kw):
        system, text, images = tokens
        content = [{"type": "image_url", "image_url": {"url": ge.data_url(im)}} for im in images]
        content.append({"type": "text", "text": text})
        r = post("/v1/chat/completions", {"messages": [{"role": "system", "content": system},
                                                       {"role": "user", "content": content}],
                                          "max_tokens": max_length, "temperature": temperature, "top_k": top_k,
                                          "top_p": top_p, "min_p": 0.0, "repeat_penalty": 1.0, "seed": seed % 2 ** 32})
        gemma_chat.tokens += r["usage"]["completion_tokens"]
        return r["choices"][0]["message"]["content"]

    def decode(self, out):
        return out


def load(path):
    im = np.asarray(Image.open("/home/alara/ComfyUI/input/" + path).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(im)[None]


if BACKEND not in ("qwen", "qwen3vl", "gemma") or not SEEDS or len(set(SEEDS)) != len(SEEDS):
    raise ValueError("invalid backend or seeds")
sources = [Path(__file__), Path(ge.__file__), *sorted(Path(ge.PROMPT_DIR).glob("*.txt"))]
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
results = []
for name, prompt, refs, keys in CASES:
    images = [load(p) for p in refs]
    for seed in SEEDS:
        gemma_chat.tokens, gemma_chat.raw, t0, why = 0, [], time.time(), []
        try:
            if BACKEND == "qwen":
                cap = ideo.Ideogram46MagicPrompt.execute(QwenClip(), prompt, seed, max_length=8192,
                                                         images={"image%d" % i: im for i, im in enumerate(images, 1)}).result[0]
            else:
                cap, why = ge.caption(gemma_chat, prompt, seed, images=images)
        except Exception as e:  # noqa: BLE001
            cap = "ERROR: %s" % e
        hits = [not cap.startswith("ERROR:") and bool(re.search(k, cap, re.I)) for k in keys]
        notes = gemma_chat.raw[0] if ge.EDIT_LOOK and BACKEND == "gemma" and gemma_chat.raw else None
        results.append({"backend": BACKEND, "sha256": hashes, "flags": sys.argv[4:], "case": name, "prompt": prompt, "refs": refs, "seed": seed, "keys": keys, "caption": cap,
                        "hits": hits, "notes": notes, "retries": why, "tokens": gemma_chat.tokens,
                        "seconds": round(time.time() - t0, 1)})
        print("%-14s seed %d  %d/%d  %4d tok %5.1f s  %s" % (name, seed, sum(hits), len(keys), gemma_chat.tokens,
                                                             time.time() - t0, why or ""), flush=True)
        with open(OUT + ".partial", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1, ensure_ascii=False)
if len(results) != len(CASES) * len(SEEDS) or any(r["caption"].startswith("ERROR:") for r in results):
    raise SystemExit("Invalid captions. Partial results retained.")

n = sum(len(r["keys"]) for r in results)
print("%s %s: checks %d/%d, all checks %d/%d, mean %.1f s" % (
    BACKEND, " ".join(a for a in sys.argv[4:] if a.startswith("--")), sum(sum(r["hits"]) for r in results), n,
    sum(all(r["hits"]) for r in results), len(results), sum(r["seconds"] for r in results) / len(results)))

os.replace(OUT + ".partial", OUT)
