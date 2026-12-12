"""Video prompt rewrites for MiniMax H3: what /video's magic_prompt option writes (video_enhancer.py).

Text only, no clips. 30 short prompts like the bot gets (text, start image, end image, both), each with regexes for what
the user named. Details: VIDEO-ENHANCER.md. Run the server on :8080 (the bot holds new video jobs while it answers):
  CUDA_VISIBLE_DEVICES=1 llama-server -m <Qwen3-VL-8B abliterated Q4_K_M> --mmproj <its mmproj> --jinja
      --reasoning-budget 0 -ngl 99 -c 16384 -fa on --port 8080
usage: ~/ComfyUI/venv/bin/python h3-enhancer-bench.py URL OUT.json [--seeds 1,2] [--temp 0.7] [--only name]
"""
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, os.path.expanduser("~/ComfyUI"))
sys.path.insert(0, os.environ.get("ENHANCER_DIR", os.path.expanduser("~/ComfyUI/custom_nodes/ideogram_magic_fast")))
import video_enhancer as ve  # noqa: E402

URL, OUT = sys.argv[1:3]


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


SEEDS = [int(s) for s in opt("--seeds", "1,2").split(",")]
TEMP = float(opt("--temp", "0.7"))
ONLY = opt("--only", "")
IN, OUTD = os.path.expanduser("~/ComfyUI/input/"), os.path.expanduser("~/ComfyUI/output/")
DOG1, DOG2, SHOP = IN + "v100_flf_first.png", IN + "v100_flf_last.png", IN + "v100_ref_bookshop.png"
SNOW, FOX, WOLF = OUTD + "ideo_edit_snow_00001_.png", IN + "v100_ref_fox.png", IN + "v100_ref_wolf.png"
BOY, OC, TEA = IN + "v100_ref_boy.png", IN + "v100_ref_oc.png", IN + "fusion_teapot_kitchen.png"
# name, prompt, seconds, start, end, regexes
CASES = [
    ("wolfgirl", "anthro wolf girl dancing in the rain at night", 5, None, None, [r"wolf", r"danc", r"rain", r"night", r"\b(fur|muzzle|tail)\b"]),
    ("cat", "a cat knocks a glass off the table", 5, None, None, [r"\bcat\b", r"glass", r"table", r"fall|shatter|crash"]),
    ("anime_duel", "anime style, two samurai duel in a bamboo forest, fast cuts", 10, None, None, [r"anime", r"two", r"samurai", r"bamboo", r"\[Shot 2\]"]),
    ("dragon", "dragon flies over a burning castle", 5, None, None, [r"dragon", r"castle", r"burn|flame|fire"]),
    ("says", "an old sailor looks at the camera and says \"The sea always takes back what it gives.\"", 5, None, None, [r"sailor", r"old|elderly|weathered", r"<d>\[English\] The sea always takes back what it gives\.</d>", r"\(S1\)"]),
    ("sign", "a neon sign that reads \"OPEN LATE\" flickers on above a diner, rain", 5, None, None, [r"\"OPEN LATE\"", r"neon", r"flicker", r"diner", r"rain"]),
    ("curvy", "a curvy plus-size woman with huge breasts in a red dress walks down a runway", 5, None, None, [r"curvy|plus-size", r"breasts|bust", r"huge|very large|large", r"red dress", r"runway"]),
    ("nude_art", "a nude man stands still on a plinth in a life drawing class, students sketching", 5, None, None, [r"nude|naked", r"plinth|pedestal|platform", r"student", r"sketch|draw"]),
    ("fat_orc", "fat orc chef tastes the soup and spits it out, 3d pixar style", 5, None, None, [r"\bfat\b|obese", r"orc", r"soup", r"spit", r"3D|pixar"]),
    ("quiet", "time lapse of a flower blooming, complete silence", 5, None, None, [r"time[- ]?lapse", r"bloom", r"overall_soundscape: (N/A|complete silence)"]),
    ("audio", "waves at a rocky beach at sunset. Audio: waves, seagulls, a distant foghorn", 5, None, None, [r"rock", r"sunset", r"soundscape:.*(gull)", r"soundscape:.*(foghorn)"]),
    ("music", "cyberpunk city flyover, drone shot, synthwave music", 10, None, None, [r"cyberpunk", r"drone|aerial", r"non_diegetic_music:.*(synth)"]),
    ("handheld", "handheld phone video of a raccoon stealing pizza from a trash can, realistic", 5, None, None, [r"handheld|hand-held", r"raccoon", r"pizza", r"trash|garbage"]),
    ("clay", "claymation snail race, three snails, the blue one wins", 10, None, None, [r"clay", r"three", r"snail", r"blue"]),
    ("protogen", "protogen with a glowing visor waves hello, furry art style", 5, None, None, [r"protogen", r"visor", r"wav(e|es|ing)", r"furry|illustrat|digital"]),
    ("tags", "1girl, silver hair, katana, cherry blossoms, wind, anime", 5, None, None, [r"silver", r"katana", r"cherry|blossom|petal", r"anime"]),
    ("long20", "a lighthouse keeper climbs the stairs, lights the lamp, looks out at a storm and sees a ship", 20, None, None, [r"lighthouse", r"stair", r"lamp", r"storm", r"ship"]),
    ("i_fox", "he lowers his hand and walks toward the castle", 5, FOX, None, [r"fox", r"castle", r"walk", r"green|cloak|cape", r"lower"]),
    ("i_shop", "the cat wakes up and yawns", 5, SHOP, None, [r"\bcat\b|tabby", r"yawn", r"window", r"rain"]),
    ("i_wolf", "she jumps in a puddle and laughs", 5, WOLF, None, [r"wolf", r"yellow", r"puddle", r"laugh", r"jump"]),
    ("i_boy", "he looks up and says \"oh, hey, didn't see you there\"", 5, BOY, None, [r"jacket", r"looks? up|lifts? his (head|gaze)|raises", r"oh, hey, didn't see you there", r"<d>"]),
    ("i_tea", "tea pours into a cup", 5, TEA, None, [r"teapot", r"blue", r"cup", r"pour"]),
    ("i_oc", "she salutes, slow zoom in on her face", 5, OC, None, [r"salut", r"zoom", r"face", r"silver|white|grey|gray", r"uniform|coat|military"]),
    ("i_dog", "the dog runs to the camera and licks the lens", 5, DOG1, None, [r"dog|retriever", r"lick", r"lens|camera"]),
    ("i_vague", "make it move", 5, SHOP, None, [r"\bcat\b|tabby", r"window|shop"]),
    ("l_tea", "someone puts the teapot down on the table", 5, None, TEA, [r"teapot", r"table", r"hand|arm|person", r"window|kitchen"]),
    ("l_fox", "he climbs up to the cliff edge", 5, None, FOX, [r"fox", r"climb", r"cliff|ledge|edge"]),
    ("fl_dog", "the dog runs closer", 5, DOG1, DOG2, [r"dog|retriever", r"\brun", r"closer|toward|approach", r"wave|surf|sea"]),
    ("fl_snow", "it starts to snow", 5, SHOP, SNOW, [r"snow", r"\bcat\b|tabby", r"shop|window"]),
    ("fl_none", "smooth transition", 10, SHOP, SNOW, [r"snow", r"shop|window|street"]),
]


def chat(system, content, schema, seed):
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": 2048, "temperature": TEMP, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "repeat_penalty": 1.0,
            "seed": seed}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    chat.raw.append(r["choices"][0]["message"]["content"])
    chat.tokens += r["usage"]["completion_tokens"]
    if r["choices"][0]["finish_reason"] == "length":
        raise ValueError("cut off at the token limit")
    return chat.raw[-1]


def load(path, size):
    """as the bot's graph: cropped to the video's shape"""
    if not path:
        return None
    im = ImageOps.fit(Image.open(path).convert("RGB"), size, Image.LANCZOS)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255)[None]


def portrait(path):
    return bool(path) and (lambda s: s[1] > s[0])(Image.open(path).size)


res = []
for name, prompt, secs, first, last, keys in CASES:
    if ONLY and ONLY not in name:
        continue
    size = (480, 864) if portrait(first or last) else (864, 480)
    a, b = load(first, size), load(last, size)
    for seed in SEEDS:
        chat.raw, chat.tokens, t0 = [], 0, time.time()
        text, why, used = ve.enhance(chat, prompt, seed, secs, *size, first=a, last=b)
        hits = [bool(re.search(k, text, re.I | re.S)) for k in keys]
        left = ve.problems(prompt, ve.parse(text), secs, a is not None, b is not None) if used else ["prompt unchanged"]
        res.append({"case": name, "prompt": prompt, "seconds_asked": secs, "pictures": [p for p in (first, last) if p], "seed": seed,
                    "text": text, "keys": keys, "hits": hits, "retries": why, "left": left, "raw": chat.raw,
                    "tokens": chat.tokens, "words": len(text.split()), "time": round(time.time() - t0, 1)})
        print("%-11s s%d %d/%d %4dw %5.1fs %s %s" % (name, seed, sum(hits), len(keys), len(text.split()), time.time() - t0,
              [k for k, h in zip(keys, hits) if not h] or "", why or ""), flush=True)
        json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
print("temp %s: details %d/%d, clean first try %d/%d, problems left %d, mean %d words, %.1f s" % (
    TEMP, sum(sum(r["hits"]) for r in res), sum(len(r["keys"]) for r in res), sum(not r["retries"] for r in res), len(res),
    sum(bool(r["left"]) for r in res), sum(r["words"] for r in res) / len(res), sum(r["time"] for r in res) / len(res)))
