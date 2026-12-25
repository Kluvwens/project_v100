# SnapRef Moss v4 Stable (HF 0ppxnhximxr/SnapRef-Moss-v4, 2026-12-22) on the V100, 2026-12-24: which MOSS model and recipe
# to use for /imagine character pictures, next to SnapRef v3 on Anima (the bot's default).
# Runs against the test ComfyUI (~/snapref-moss/start.sh, :8190, 32 GB card). On the server:
#   cd ~/snapref-moss && ~/discord-bot/venv/bin/python snapref-moss-test.py one two       (parts; pictures already made are kept)
# Parts (also strong, split, extra, count, named, mid, s28, o28, m28): smoke, one (one character), two (two characters), group (three and four), style (style, and character + style)
# RECIPES=sft4,base28 limits the recipes. Writes ~/snapref-moss/page/*.jpg and results.jsonl
import asyncio
import io
import json
import os
import sys
import time

sys.path.append(os.path.expanduser("~/discord-bot"))
import graphs  # noqa: E402
from comfy import Comfy  # noqa: E402
from PIL import Image  # noqa: E402

mw = graphs.mw
OUT = os.path.expanduser("~/snapref-moss/page")
os.makedirs(OUT, exist_ok=True)
URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8190")
ADAPTER = os.environ.get("ADAPTER", "snapref_moss_v4.safetensors")
NEG = ("text, logo, watermark, signature, blurry face, bad anatomy, extra limbs, malformed hands, duplicate, "
       "split panels, live action photograph")
REF = {k: f"v100_ref_{k}.png" for k in ("oc", "boy", "fox", "wolf")}
# recipe -> (model, few-step LoRA, steps, cfg, skip-layer guidance)
RECIPES = {
    "base28": ("moss_image_base_fp16.safetensors", None, 28, 4.0, True),       # the author's recipe
    "sft28": ("moss_image_sft_fp16.safetensors", None, 28, 4.0, True),
    "base4": ("moss_image_base_fp16.safetensors", "moss_image_sft_4step_v2.0.safetensors", 4, 1.0, False),
    "base8": ("moss_image_base_fp16.safetensors", "kromoss_8step_dmd2_lora.safetensors", 8, 1.0, False),
    "sft4": ("moss_image_sft_fp16.safetensors", "moss_image_sft_4step_v2.0.safetensors", 4, 1.0, False),
    "porn4": ("pornmaster_moss_mix_v2_fp16.safetensors", "moss_image_sft_4step_v2.0.safetensors", 4, 1.0, False),
    "krom8": ("kromoss_fp16.safetensors", "kromoss_8step_dmd2_lora.safetensors", 8, 1.0, False),
}


def moss(recipe, prompt, refs, seed, mode="Character", roles=None, multi=False, size=(896, 1152), strength=1.0,
         char=1.0, style=1.0, **kw):
    unet, lora, steps, cfg, slg = RECIPES[recipe]
    g = mw.image_graph(unet, *graphs.MOSS, prompt, NEG if cfg > 1 else "", steps, cfg, "euler",
                       lora=(lora, 1.0) if lora else None)
    g["latent"]["inputs"].update(width=size[0], height=size[1])
    model = g["sampler"]["inputs"]["model"]
    if refs:
        inp = {"model": model, "vae": ["vae", 0], "adapter": ADAPTER, "strength": strength, "fidelity": 1.0,
               "mode": mode, "style_share": -1.0, "multi_character": multi, "character_strength": char,
               "style_strength": style, "reference_1": refs[0], **kw}
        for i, r in enumerate(refs[1:], 2):
            inp[f"reference_{i}"] = r
        if roles:
            inp["mix_roles"] = roles
        g["snapref"] = {"class_type": "SnapRefMoss", "inputs": inp}
        model = ["snapref", 0]
    if slg:
        g["slg"] = {"class_type": "SkipLayerGuidanceDiTSimple", "inputs": {
            "model": model, "double_layers": "", "single_layers": "22", "start_percent": 0.0, "end_percent": 1.0}}
        model = ["slg", 0]
    g["sampler"]["inputs"].update(model=model, seed=seed)
    if cfg == 1.0:
        g["neg"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["pos", 0]}}
    return graphs._api(g)


def anima(prompt, refs, seed, model="animaika", quality="full", two=False):
    p = {"model": model, "shape": "portrait", "quality": quality, "negative": "", "rating": "safe", "seed": seed,
         "lora": None, "prompt": prompt, "character": refs[0]}
    if two:
        p.update(picture_2=refs[1], ref_layout="two")
    return graphs.image(p, "masterpiece, best quality, score_8, ")[0]


WHO = {"oc": ("one young woman", "1girl", "animaika"), "boy": ("one young man", "1boy", "animaika"),
       "fox": ("one anthropomorphic fox man", "1boy, furry male, anthro", "novafurry"),
       "wolf": ("one anthropomorphic wolf woman", "1girl, furry female, anthro", "novafurry")}
SCENES = {
    "cafe": ("An anime illustration of {who} alone in a cozy cafe, sitting at a window table and holding a white cup in both "
             "hands, smiling at the viewer. Framed from the thighs up, daylight from the window, plants and shelves behind.",
             "solo, cowboy shot, sitting, cafe, holding cup, smile, looking at viewer, indoors, window, day"),
    "jump": ("An anime illustration of {who} alone, jumping high over a puddle in a city street, seen from a low angle, "
             "full body in frame, one arm raised, laughing, blue sky with big clouds behind, dynamic tilted composition.",
             "solo, full body, jumping, from below, dynamic pose, blue sky, clouds, dutch angle, city street"),
}


def part_smoke():
    for r in ("sft4",):
        yield f"smoke_{r}_noref", moss(r, SCENES["cafe"][0].format(who="one young woman"), [], 40)
        yield f"smoke_{r}_oc", moss(r, SCENES["cafe"][0].format(who="one young woman"), [REF["oc"]], 40)


def part_one(recipes):
    for r in recipes:       # by recipe, so each model loads once
        for ck, (who, tags, amodel) in WHO.items():
            for si, (sk, (text, atags)) in enumerate(SCENES.items()):
                yield f"one_{ck}_{sk}_{r}", moss(r, text.format(who=who), [REF[ck]], 40 + si)
    if not os.environ.get("RECIPES"):
        for ck, (who, tags, amodel) in WHO.items():
            for si, (sk, (text, atags)) in enumerate(SCENES.items()):
                yield f"one_{ck}_{sk}_anima", anima(f"{tags}, {atags}", [REF[ck]], 40 + si, amodel)


TWO = {"ocboy": (["oc", "boy"], "one young woman on the left and one young man on the right", "1girl, 1boy", "animaika"),
       "wolffox": (["wolf", "fox"], "one anthropomorphic wolf woman on the left and one anthropomorphic fox man on the right",
                   "1girl, 1boy, furry female, furry male, anthro", "novafurry")}


def part_two(recipes):
    text = ("An anime illustration of exactly two characters, {who}, walking side by side through a park in autumn, looking at "
            "each other and smiling. Framed from the thighs up, falling orange leaves, warm afternoon light.")
    tags = ("cowboy shot, walking, side-by-side, looking at another, smile, park, autumn leaves, afternoon light")
    for r in recipes:
        for k, (rs, who, _, _) in TWO.items():
            for seed in (60, 61):
                yield f"two_{k}_{seed}_{r}", moss(r, text.format(who=who), [REF[x] for x in rs], seed, multi=True)
    if not os.environ.get("RECIPES"):
        for k, (rs, _, t, m) in TWO.items():
            for seed in (60, 61):
                yield f"two_{k}_{seed}_anima", anima(f"{t}, {tags}", [REF[x] for x in rs], seed, m, two=True)


def part_group(recipes):
    three = ("An anime illustration of exactly three characters sitting around a campfire at night: one young woman on the left "
             "roasting a marshmallow, one young man in the middle holding a mug, and one anthropomorphic fox man on the right "
             "playing a small guitar. Warm firelight, dark pine forest behind.")
    four = ("An anime illustration of exactly four characters posing for a group photo on a beach at sunset: from left to right "
            "one young woman, one young man, one anthropomorphic fox man and one anthropomorphic wolf woman, all smiling at the "
            "viewer, framed from the knees up, calm sea behind.")
    for r in recipes:
        for seed in (70, 71):
            yield f"group3_{seed}_{r}", moss(r, three, [REF[x] for x in ("oc", "boy", "fox")], seed, multi=True,
                                             size=(1152, 896))
            yield f"group4_{seed}_{r}", moss(r, four, [REF[x] for x in ("oc", "boy", "fox", "wolf")], seed, multi=True,
                                             size=(1152, 896))


def part_style(recipes):
    text = ("A young woman with long silver hair and red eyes in a sailor school uniform sits by a classroom window at golden "
            "sunset, holding an open book with a gentle smile.")
    styles = {"ink": "snapref-moss/ink.png", "wc": "snapref-moss/wc.png"}
    for r in recipes:
        yield f"style_none_{r}", moss(r, text, [], 80)
        for sk, f in styles.items():
            yield f"style_{sk}_{r}", moss(r, text, [f], 80, mode="Style")
            yield f"mix_{sk}_{r}", moss(r, SCENES["cafe"][0].format(who="one young woman"), [REF["oc"], f], 40, mode="Mix",
                                        roles="char,style")
        yield f"cs_oc_{r}", moss(r, SCENES["cafe"][0].format(who="one young woman"), [REF["oc"]], 40, mode="Character & Style")


def part_strong(recipes):
    """style stronger than trained: does the few-step recipe pick it up? (Style mode ignores style_strength, found later: so
    s2 = strength 1.0 and s4 = strength 2.0, the maximum)"""
    text = ("A young woman with long silver hair and red eyes in a sailor school uniform sits by a classroom window at golden "
            "sunset, holding an open book with a gentle smile.")
    for r in recipes:
        for sk in ("ink", "wc"):
            for tag, st, ov in (("s2", 2.0, 1.0), ("s4", 2.0, 2.0)):
                yield f"strong_{sk}_{tag}_{r}", moss(r, text, [f"snapref-moss/{sk}.png"], 80, mode="Style", strength=ov, style=st)


def part_split(recipes):
    """Mix with independent strengths (node 4.1.0). c40s60 = the author's Mix figure."""
    text = SCENES["cafe"][0].format(who="one young woman")
    for r in recipes:
        for sk in ("ink", "wc"):
            for c_, s_ in ((0.4, 0.6), (0.4, 1.0), (0.6, 1.5), (0.4, 2.0), (1.0, 2.0)):
                yield f"split_{sk}_c{int(c_ * 100)}s{int(s_ * 100)}_{r}", moss(
                    r, text, [REF["oc"], f"snapref-moss/{sk}.png"], 40, mode="Mix", roles="char,style", char=c_, style=s_)


# two more characters, for groups above four
EXTRA = {"knight": "1girl, solo, full body, standing, white background, long blonde hair, ponytail, blue eyes, silver armor, blue "
                   "cape, gauntlets, armored boots",
         "witch": "1girl, solo, full body, standing, white background, short green hair, purple eyes, black witch hat, purple "
                  "dress, striped stockings, brown boots"}
# one distinctive feature each (the author's advice), without describing the whole outfit
FEATURE = {"oc": "a young woman with silver hair and a gold star hair clip", "boy": "a young man with black hair and round glasses",
           "fox": "an anthropomorphic orange fox man with a fox head and fur",
           "wolf": "an anthropomorphic gray wolf woman with a wolf head and fur", "knight": "a blonde woman knight in silver armor",
           "witch": "a green-haired witch in a black pointed hat"}
DOES = {"oc": "waving", "boy": "holding a map", "fox": "pointing ahead", "wolf": "holding a lantern",
        "knight": "resting a hand on her sword", "witch": "holding a small book"}
GROUPS = {"3a": ["oc", "boy", "knight"], "3b": ["oc", "fox", "wolf"], "4a": ["oc", "boy", "knight", "witch"],
          "4b": ["oc", "boy", "fox", "wolf"], "5": ["oc", "boy", "fox", "wolf", "knight"],
          "6": ["oc", "boy", "fox", "wolf", "knight", "witch"]}
WORDS = {3: "three", 4: "four", 5: "five", 6: "six"}
SPOTS = {3: ["on the left", "in the middle", "on the right"],
         4: ["on the far left", "second from the left", "second from the right", "on the far right"],
         5: ["on the far left", "second from the left", "in the middle", "second from the right", "on the far right"],
         6: ["on the far left", "second from the left", "third from the left", "third from the right", "second from the right",
             "on the far right"]}


def part_extra():
    for k, tags in EXTRA.items():
        p = {"model": "animaika", "shape": "portrait", "quality": "full", "negative": "", "rating": "safe", "seed": 5,
             "lora": None, "prompt": tags}
        yield f"extra_{k}", graphs.image(p, "masterpiece, best quality, score_8, ")[0]


def part_count(recipes):
    for r in recipes:
        for k, who in GROUPS.items():
            n = len(who)
            text = (f"An anime illustration of exactly {WORDS[n]} characters standing side by side on a forest path in the morning, "
                    "full view from the knees up, clearly separated from each other. "
                    + " ".join(f"{sp[0].upper()}{sp[1:]}, {FEATURE[w]}, {DOES[w]}." for sp, w in zip(SPOTS[n], who)))
            refs = [REF.get(w, f"snapref-moss/{w}.png") for w in who]
            for seed in (90, 91, 92)[:3 if n < 5 else 2]:
                yield f"count_{k}_{seed}_{r}", moss(r, text, refs, seed, multi=True, size=(1344, 768) if n > 4 else (1216, 832))


# the same groups with every outfit named: does that stop the clothes from swapping?
OUTFIT = {"oc": "in a navy military coat dress with gold epaulettes and a red scarf", "boy": "in a brown leather jacket, white shirt "
          "and blue jeans", "fox": "in a green tunic and a torn green cape with a leather satchel",
          "wolf": "in a yellow raincoat and red rubber boots", "knight": "with a blue cape",
          "witch": "in a purple dress with a white collar and striped stockings"}


def part_named(recipes):
    for r in recipes:
        for k in ("3b", "4a", "4b", "5", "6"):
            who = GROUPS[k]
            n = len(who)
            text = (f"An anime illustration of exactly {WORDS[n]} characters standing side by side on a forest path in the morning, "
                    "full view from the knees up, clearly separated from each other. "
                    + " ".join(f"{sp[0].upper()}{sp[1:]}, {FEATURE[w]} {OUTFIT[w]}, {DOES[w]}." for sp, w in zip(SPOTS[n], who)))
            refs = [REF.get(w, f"snapref-moss/{w}.png") for w in who]
            for seed in (90, 91, 92)[:3 if n < 5 else 2]:
                yield f"named_{k}_{seed}_{r}", moss(r, text, refs, seed, multi=True, size=(1344, 768) if n > 4 else (1216, 832))
        # and the same words without pictures: what the pictures add
        yield f"named_4b_noref_{r}", moss(r, text4b(), [], 90, size=(1216, 832))


def text4b():
    who = GROUPS["4b"]
    return ("An anime illustration of exactly four characters standing side by side on a forest path in the morning, "
            "full view from the knees up, clearly separated from each other. "
            + " ".join(f"{sp[0].upper()}{sp[1:]}, {FEATURE[w]} {OUTFIT[w]}, {DOES[w]}." for sp, w in zip(SPOTS[4], who)))


def part_mid(recipes):
    """style between 'nothing' (strength 1.0) and 'copies the armor too' (2.0); 250 = 1.25, 300 = 1.5, 350 = 1.75"""
    text = ("A young woman with long silver hair and red eyes in a sailor school uniform sits by a classroom window at golden "
            "sunset, holding an open book with a gentle smile.")
    for r in recipes:
        for sk in ("ink", "wc"):
            for ov in (1.25, 1.5, 1.75):
                yield f"mid_{sk}_{int(ov * 200)}_{r}", moss(r, text, [f"snapref-moss/{sk}.png"], 80, mode="Style", strength=ov, style=2.0)


def part_s28(recipes):
    """stronger style on the author's 28 steps, where style shows at all (no effect: Style mode ignores style_strength)"""
    text = ("A young woman with long silver hair and red eyes in a sailor school uniform sits by a classroom window at golden "
            "sunset, holding an open book with a gentle smile.")
    for r in recipes:
        for sk in ("ink", "wc"):
            for st in (1.5, 2.0):
                yield f"s28_{sk}_{int(st * 100)}_{r}", moss(r, text, [f"snapref-moss/{sk}.png"], 80, mode="Style", style=st)


def part_o28(recipes):
    """style only: overall strength (style_strength alone changed nothing in Style mode)"""
    text = ("A young woman with long silver hair and red eyes in a sailor school uniform sits by a classroom window at golden "
            "sunset, holding an open book with a gentle smile.")
    for r in recipes:
        for sk in ("ink", "wc"):
            for ov in (1.5, 2.0):
                yield f"o28_{sk}_{int(ov * 100)}_{r}", moss(r, text, [f"snapref-moss/{sk}.png"], 80, mode="Style", strength=ov)


def part_m28(recipes):
    text = SCENES["cafe"][0].format(who="one young woman")
    for r in recipes:
        for sk in ("ink", "wc"):
            for c_, s_ in ((1.0, 1.5), (1.0, 2.0), (0.6, 1.5)):
                yield f"m28_{sk}_c{int(c_ * 100)}s{int(s_ * 100)}_{r}", moss(
                    r, text, [REF["oc"], f"snapref-moss/{sk}.png"], 40, mode="Mix", roles="char,style", char=c_, style=s_)


async def main():
    parts = sys.argv[1:] or ["smoke"]
    recipes = list(filter(None, os.environ.get("RECIPES", "").split(","))) or ["base28", "sft4"]
    c = Comfy(URL)
    try:
        for part in parts:
            fn = globals()["part_" + part]
            for name, g in (fn() if part in ("smoke", "extra") else fn(recipes)):
                path = os.path.join(OUT, name + ".jpg")
                if os.path.exists(path):
                    continue
                t0 = time.time()
                try:
                    data = (await c.run(g, timeout=600))[0][1]
                except Exception as e:  # keep going: one failed cell shouldn't stop the rest
                    print(f"{name}: FAILED {str(e)[:300]}", flush=True)
                    continue
                dt = round(time.time() - t0, 1)
                Image.open(io.BytesIO(data)).convert("RGB").save(path, quality=92)
                if part == "extra":  # a reference for the bigger groups
                    Image.open(io.BytesIO(data)).convert("RGB").save(os.path.expanduser(
                        f"~/ComfyUI/input/snapref-moss/{name[6:]}.png"))
                with open(os.path.join(OUT, "results.jsonl"), "a") as f:
                    f.write(json.dumps({"name": name, "dt": dt}) + "\n")
                print(f"{name}: {dt}s", flush=True)
    finally:
        await c.close()
        print("PARTS DONE", *parts, flush=True)


asyncio.run(main())
