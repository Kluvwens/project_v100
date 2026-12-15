"""Video prompt rewrites for MiniMax H3: what /video's magic_prompt option writes (video_enhancer.py).

Text only, no clips. 30 short prompts like the bot gets (text, start image, end image, both), each with regexes for what
the user named. Details: VIDEO-ENHANCER.md. Run the server on :8080 (the bot holds new video jobs while it answers):
  CUDA_VISIBLE_DEVICES=1 llama-server -m <Qwen3-VL-8B abliterated Q4_K_M> --mmproj <its mmproj> --jinja
      --reasoning-budget 0 -ngl 99 -c 16384 -fa on --port 8080
--refs: the /video_ref cases instead (reference pictures, sounds as a number); --refs --places: is the scene where the
prompt says, not in the picture's own background?
usage: ~/ComfyUI/venv/bin/python h3-enhancer-bench.py URL OUT.json [--refs [--places]] [--seeds 1,2] [--temp 0.7] [--only name]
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
# /video_ref: name, prompt, seconds, pictures, sounds, regexes on the whole text
REFS = [
    ("idle", "simple idle animation", 5, [WOLF], 0, [r"wolf", r"yellow", r"red (rubber )?boots"]),
    ("cafe", "she drinks coffee in a cozy cafe, rain outside", 5, [OC], 0, [r"coffee", r"caf[eé]", r"rain", r"silver|white", r"uniform|military|coat"]),
    ("dance", "dances to the music", 10, [WOLF], 1, [r"wolf", r"danc", r"<Audio 1> is directly reused as the music"]),
    ("dance_prompted", "She dances confidently to the beat, hip sways, shoulder rolls, expressive hand gestures. Use audio reference for background music track.", 10, [OC], 1,
     [r"danc", r"sway", r"shoulder", r"hand", r"<Audio 1> is directly reused"]),
    ("voice", "he says \"We ride at dawn.\" with the voice from <Audio 1>", 5, [BOY], 1, [r"<d>\[English\] We ride at dawn\.", r"<Audio 1> is the voice-timbre", r"\(S1\)"]),
    ("duel", "anime battle between <Picture 1> and <Picture 2>, rapid punches, spinning kicks, explosions", 10, [OC, BOY], 0,
     [r"anime", r"punch", r"kick", r"explo", r"<Subject 1>", r"<Subject 2>"]),
    ("duel_place", "they fight in front of the shop in picture 3, the shop window shatters", 5, [WOLF, BOY, SHOP], 1,
     [r"fight", r"window", r"shatter", r"<Subject 3>", r"place|shop|street"]),
    ("hug", "friends hugging", 5, [WOLF, FOX], 0, [r"hug", r"wolf", r"fox"]),
    ("place", "the fox from image 1 walks into the bookshop from image 2 and pets the cat", 10, [FOX, SHOP], 0, [r"fox", r"shop", r"\bcat\b", r"pet|strok"]),
    ("views", "she runs through a field of flowers", 5, [DOG1, DOG2], 0, [r"flower", r"\brun", r"dog|retriever"]),
    ("object", "someone pours tea from this teapot into two cups", 5, [TEA], 0, [r"teapot", r"two cups", r"pour", r"blue"]),
    ("bikini", "she wears a red bikini at the beach and waves", 5, [OC], 0, [r"red bikini", r"beach", r"wav", r"partially_preserved"]),
    ("curvy", "make her fat and curvy with huge hips, she walks toward the viewer", 5, [WOLF], 0, [r"\bfat\b", r"curvy", r"huge hips", r"walk"]),
    ("clay", "claymation, he trips over a banana peel", 5, [BOY], 0, [r"claymation", r"trip", r"banana"]),
    ("sing", "singing on stage, crowd cheering", 10, [OC], 1, [r"sing", r"stage", r"crowd", r"cheer"]),
]
# /video_ref --places: the prompt names a place and the picture shows another one; the last field must NOT appear.
# The keep_* cases name none or the picture's own, so its background has to stay.
HILLS, SEA = r"cliff|castle|valley|\bhills?\b|\bmoss|meadow|mountain|rocky|ledge|grass", r"beach|\bwaves?\b|\bsea\b|ocean|shore|surf|\bsand|seagull"
PLACES = [
    ("fox_beach", "the fox adventurer runs along the beach, waves rolling in", 5, [FOX], 0, [r"\brun", r"beach", r"waves?"], HILLS),
    ("fox_city", "he walks through a neon city at night in the rain", 5, [FOX], 0, [r"walk", r"neon", r"city", r"night", r"rain"], HILLS),
    ("fox_kitchen", "the fox cooks soup in a small kitchen", 5, [FOX], 0, [r"cook|stir", r"soup", r"kitchen"], HILLS),
    ("dog_snow", "the dog plays in the snow in a forest", 5, [DOG1], 0, [r"play", r"snow", r"forest"], SEA),
    ("dog_bed", "he jumps onto a bed in a messy bedroom and falls asleep", 5, [DOG1], 0, [r"jump|leap", r"\bbed\b", r"bedroom", r"asleep|sleep"], SEA),
    ("cat_space", "the cat floats through a space station", 5, [SHOP], 0, [r"\bcat\b", r"float", r"space station"], r"book|\brain|street|cobble|lantern|\bshop"),
    ("tea_park", "a hand pours tea from it on a picnic blanket in the park", 5, [TEA], 0, [r"pour", r"picnic", r"park"], r"kitchen|window|\btable|radiator"),
    ("fox_field", "she runs through a field of flowers", 5, [FOX], 0, [r"\brun", r"field", r"flower"], r"cliff|castle|\bmoss|rocky|ledge"),
    ("cat_boat", "the cat sails a tiny boat on a lake at sunrise", 5, [SHOP], 0, [r"sail", r"boat", r"lake", r"sunrise|dawn"], r"book|\brain|street|cobble|\bshop"),
    ("dog_subway", "the dog rides the subway, other passengers smile at him", 5, [DOG1], 0, [r"subway", r"passenger", r"smil"], SEA),
    ("tea_dragon", "a tiny dragon climbs out of the teapot on a stone altar in a cave", 5, [TEA], 0, [r"tiny|small", r"dragon", r"climb", r"altar", r"cave"], r"kitchen|window|\btable|radiator"),
    ("two_library", "they play chess in a library", 10, [FOX, DOG1], 0, [r"chess", r"library"], HILLS + "|" + SEA),
    ("hug", "friends hugging", 5, [WOLF, FOX], 0, [r"hug", r"wolf", r"fox"], r"cliff|castle|valley|\bmoss"),
    ("place", "the fox from image 1 walks into the bookshop from image 2 and pets the cat", 10, [FOX, SHOP], 0, [r"fox", r"shop", r"\bcat\b", r"pet|strok"], HILLS),
    ("keep_fox", "he looks around and waves", 5, [FOX], 0, [r"wav", r"castle|\bhill|cliff|valley"], None),
    ("keep_castle", "he runs toward the castle", 5, [FOX], 0, [r"\brun", r"castle"], None),
    ("keep_dog", "the dog shakes the water off its fur", 5, [DOG1], 0, [r"shak", r"water", SEA], None),
    ("keep_tea", "steam rises from the teapot", 5, [TEA], 0, [r"steam", r"table|kitchen|window"], None),
]
if "--refs" in sys.argv:
    CASES = PLACES if "--places" in sys.argv else REFS


def chat(system, content, schema, seed):
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": 2048, "temperature": TEMP, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "repeat_penalty": 1.0,
            "seed": seed}
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "caption", "schema": schema}}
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
for name, prompt, secs, first, last, keys, *away in CASES:
    if ONLY and ONLY not in name:
        continue
    refs = "--refs" in sys.argv
    size = (480, 864) if portrait(first[0] if refs else first or last) else (864, 480)
    if refs:
        a = [torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255)[None] for p in first]
    else:
        a, b = load(first, size), load(last, size)
    for seed in SEEDS:
        chat.raw, chat.tokens, t0 = [], 0, time.time()
        if refs:
            text, why, used = ve.enhance_ref(chat, prompt, seed, secs, *size, a, last)
        else:
            text, why, used = ve.enhance(chat, prompt, seed, secs, *size, first=a, last=b)
        hits = [bool(re.search(k, text, re.I | re.S)) for k in keys]
        # the scene only: definitions and looks don't place anything
        scene = text.split("detailed_description:")[-1] + " ".join(re.findall(r"summary:\n.*", text)) if refs else text
        leaks = sorted({m.lower() for m in re.findall(away[0], scene, re.I)}) if away and away[0] else []
        left = ([] if len(why) < ve.TRIES else why) if refs else (
            ve.problems(prompt, ve.parse(text), secs, a is not None, b is not None) if used else ["prompt unchanged"])
        res.append({"case": name, "prompt": prompt, "seconds_asked": secs, "pictures": first if refs else [p for p in (first, last) if p], "seed": seed,
                    "text": text, "keys": keys, "hits": hits, "leaks": leaks, "used": used, "retries": why, "left": left, "raw": chat.raw,
                    "tokens": chat.tokens, "words": len(text.split()), "time": round(time.time() - t0, 1)})
        print("%-11s s%d %d/%d %4dw %5.1fs %s%s %s" % (name, seed, sum(hits), len(keys), len(text.split()), time.time() - t0,
              "LEAK %s " % leaks if leaks else "", [k for k, h in zip(keys, hits) if not h] or "", why or ""), flush=True)
        json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
if "--places" in sys.argv:
    print("other place kept out %d/%d" % (sum(not r["leaks"] for r in res), len(res)))
print("temp %s: details %d/%d, clean first try %d/%d, problems left %d, mean %d words, %.1f s" % (
    TEMP, sum(sum(r["hits"]) for r in res), sum(len(r["keys"]) for r in res), sum(not r["retries"] for r in res), len(res),
    sum(bool(r["left"]) for r in res), sum(r["words"] for r in res) / len(res), sum(r["time"] for r in res) / len(res)))
