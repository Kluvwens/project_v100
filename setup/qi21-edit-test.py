# Edit test set for Qwen-Image 2.1 (redqw21) through make-workflows.qwen21(), the graph the bot and the sidebar use.
# Makes its own source pictures first (portrait, cat, small 512² and wide inputs), then runs the edit cases.
# Inputs go to ~/ComfyUI/input/qi21test/, results to ~/qi21-edits/<case>.png with a timing line each.
#   [UNET=file FAST=preset TAG=x] ~/ComfyUI/venv/bin/python qi21-edit-test.py [case ...]   (no args = all cases;
#   TAG suffixes the result names, e.g. UNET=qwen_image_2.1_fp8_scaled.safetensors TAG=_base for the official base
#   model; FAST=turbo|pruna6|pruna6up picks the few-step preset, default make-workflows.QI21_DEFAULT_FAST;
#   HIRES=1 uses the bot's hi-res sizes: 1536x1536 images, edit resolution 1536)
# Times are ComfyUI's own execution time (not waiting in the queue), so the first case after a model switch
# includes loading.
import importlib.util
import json
import os
import shutil
import sys
import time
import urllib.request

from PIL import Image

API = "http://127.0.0.1:8188"
HOME = os.path.expanduser("~")
IN = os.path.join(HOME, "ComfyUI/input/qi21test")
OUT_DIR = os.path.join(HOME, "ComfyUI/output")
RESULTS = os.path.join(HOME, "qi21-edits")
spec = importlib.util.spec_from_file_location("mw", os.path.join(HOME, "make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

SOURCES = {  # name: (prompt, w, h)
    "portrait": ("Photo of a woman in her thirties with short curly red hair and freckles, wearing a grey wool "
                 "sweater, sitting at a cafe table by a window, soft daylight, looking at the camera, slight smile.",
                 832, 1216),
    "cat": ("Photo of a fluffy orange tabby cat sitting upright on a white background, studio light, full body.",
            1024, 1024),
}
EXISTING = {  # earlier test outputs reused as inputs
    "bookshop": "qi21_turbo8_nvfp4te_fp16_00001_.png",
    "coffee": "let_p3_s42_bf16_00001_.png",
    "poster": "let_p1_s7_bf16_00001_.png",
    "teashop": "let_p2_s42_bf16_00001_.png",
}
# name: (prompt, [inputs], turbo)
CASES = {
    "relight_snow": ("Relight the scene as a clear snowy winter night: snow on the cobblestones and window ledge, "
                     "soft snowflakes falling. Keep the shop, the sign, the cat and the camera angle.", ["bookshop"], True),
    "remove_cat": ("Remove the cat from the shop window. Keep the stacks of books and everything else the same.",
                   ["bookshop"], True),
    "sign_text": ("Change the sign above the door to read exactly \"INK & EMBER\". Keep the same lettering style, "
                  "colors and everything else.", ["bookshop"], True),
    "label_text": ("Change the label text: the brand now reads exactly \"SOUTHPEAK ROASTERS\", the middle line "
                   "\"Colombia Huila\" and the bottom line \"Dark Roast · 250 g\". Keep the bag, layout and lighting.",
                   ["coffee"], True),
    "bag_color": ("Make the coffee bag kraft-paper brown instead of black, with a black label. Keep the text, "
                  "table and lighting.", ["coffee"], True),
    "style_watercolor": ("Turn this photo into a loose watercolor painting on textured paper, same composition.",
                         ["bookshop"], True),
    "style_anime": ("Redraw this as a 1990s anime cel illustration, same composition and characters.",
                    ["portrait"], True),
    "outfit": ("Change her sweater to a dark green leather jacket over a white t-shirt. Keep her face, hair, pose "
               "and the cafe the same.", ["portrait"], True),
    "background": ("Move her to a sunny beach at golden hour, keep her face, hair, sweater and pose the same.",
                   ["portrait"], True),
    "expression": ("Make her laugh with her eyes slightly closed. Keep everything else the same.",
                   ["portrait"], True),
    "add_object": ("Add a steaming cup of coffee and an open notebook on the table in front of her.",
                   ["portrait"], True),
    "poster_text": ("Change the headline to read exactly \"FOLLOW THE RIVER\" and make the train blue. Keep the "
                    "poster style, colors of the sky and the bottom lines.", ["poster"], True),
    "two_cat_in_shop": ("Put the cat from the second image in the shop window of the first image, curled up on "
                        "the books instead of the tabby. Keep everything else in the first image.",
                        ["bookshop", "cat"], True),
    "two_person_teashop": ("The woman from the first image stands in the doorway of the tea shop from the second "
                           "image, holding a cup of tea, dusk light. Keep her face and hair.",
                           ["portrait", "teashop"], True),
    "small_input": ("Make it a bright sunny afternoon with blue sky. Keep everything else.", ["small"], True),
    "wide_input": ("Add heavy fog rolling down the valley. Keep the train and viaduct.", ["wide"], True),
    "full_outfit": ("Change her sweater to a dark green leather jacket over a white t-shirt. Keep her face, hair, "
                    "pose and the cafe the same.", ["portrait"], False),
    # turbo was too timid on these global changes: same prompts at 25 steps
    "full_relight_snow": ("Relight the scene as a clear snowy winter night: snow on the cobblestones and window "
                          "ledge, soft snowflakes falling. Keep the shop, the sign, the cat and the camera angle.",
                          ["bookshop"], False),
    "full_style_watercolor": ("Turn this photo into a loose watercolor painting on textured paper, same "
                              "composition.", ["bookshop"], False),
    "full_style_anime": ("Redraw this as a 1990s anime cel illustration, same composition and characters.",
                         ["portrait"], False),
    "full_background": ("Move her to a sunny beach at golden hour, keep her face, hair, sweater and pose the same.",
                        ["portrait"], False),
    # probes: is it the wording, or the bookshop picture?
    "strong_watercolor": ("Repaint the entire image as a watercolor painting: soft color washes, visible brush "
                          "strokes, white paper showing through, no photographic detail.", ["bookshop"], True),
    "full_strong_watercolor": ("Repaint the entire image as a watercolor painting: soft color washes, visible "
                               "brush strokes, white paper showing through, no photographic detail.",
                               ["bookshop"], False),
    "full_strong_snow": ("Change the weather to heavy snow at night: thick white snow covers the street, the "
                         "window ledge and the rooftops, and big snowflakes fill the air.", ["bookshop"], False),
    "portrait_watercolor": ("Repaint the entire image as a watercolor painting: soft color washes, visible brush "
                            "strokes, white paper showing through, no photographic detail.", ["portrait"], True),
    "full_two_cat_in_shop": ("Put the cat from the second image in the shop window of the first image, curled up on "
                             "the books instead of the tabby. Keep everything else in the first image.",
                             ["bookshop", "cat"], False),
    "full_sign_text": ("Change the sign above the door to read exactly \"INK & EMBER\". Keep the same lettering "
                       "style, colors and everything else.", ["bookshop"], False),
    # text-to-image (no inputs), for the few-step LoRA comparison
    "t2i_bookshop": (mw.QI21_PROMPT, [], True),
    "t2i_poster": ("Vintage travel poster, flat screen-print style in navy, coral and cream. Large cream headline at "
                   "the top reads exactly \"TAKE THE SCENIC ROUTE\". Below it a coral train crosses a stone viaduct "
                   "over a valley. A smaller line at the bottom reads exactly \"SLOW TRAVEL CLUB · EST. 1952\", and a "
                   "tiny footer reads \"Tickets at platform 7\".", [], True),
    "t2i_portrait": (SOURCES["portrait"][0], [], True),
    # short prompts like the bot actually gets, for the prompt-upsampler LoRA
    "short_cat": ("a cat", [], True),
    "short_city": ("cyberpunk city at night", [], True),
    "short_dragon": ("a dragon", [], True),
    "short_pizza": ("pizza on the moon", [], True),
    "short_oldman": ("old fisherman portrait", [], True),
    # native transparency (Qwen 2.1 writes alpha; prompt wording from BennyDaBall's PROMPTING.md)
    "rgba_fox": ("This is an RGBA image with transparency. A charming hand-painted gouache sticker of a small orange "
                 "fox curled around a glowing blue book, round spectacles, moss-green scarf, clean complete silhouette "
                 "and generous empty margin. The image has alpha channel and the background is transparent.", [], True),
    "rgba_logo": ("This is an RGBA image with transparency. A flat vector logo of a coffee cup with steam shaped like "
                  "a heart, the word \"BREW\" below it in bold brown letters. The image has alpha channel and the "
                  "background is transparent.", [], True),
}


def run(graph):
    graph = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in graph.items()}
    req = urllib.request.Request(API + "/prompt", json.dumps({"prompt": graph}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    except urllib.error.HTTPError as e:
        raise SystemExit(e.read().decode()[:3000])
    t0 = time.time()
    while True:
        time.sleep(1)
        h = json.load(urllib.request.urlopen(f"{API}/history/{pid}"))
        if pid in h:
            st = h[pid]["status"]
            if st.get("status_str") != "success":
                raise SystemExit(json.dumps(st.get("messages"), indent=1)[:3000])
            img = next(iter(h[pid]["outputs"].values()))["images"][0]
            # ComfyUI's own start/end stamps (ms): run time without waiting behind other people's jobs
            stamps = {m[0]: m[1].get("timestamp") for m in st.get("messages", [])}
            if stamps.get("execution_start") and stamps.get("execution_success"):
                return (os.path.join(OUT_DIR, img["subfolder"], img["filename"]),
                        (stamps["execution_success"] - stamps["execution_start"]) / 1000)
            return os.path.join(OUT_DIR, img["subfolder"], img["filename"]), time.time() - t0


def make_sources():
    os.makedirs(IN, exist_ok=True)
    for name, (prompt, w, h) in SOURCES.items():
        dst = os.path.join(IN, name + ".png")
        if not os.path.exists(dst):
            g = mw.qwen21(prompt=prompt)
            g["latent"]["inputs"].update(width=w, height=h)
            g["noise"]["inputs"]["noise_seed"] = 11
            path, secs = run(g)
            shutil.copy(path, dst)
            print(f"source {name}: {secs:.0f}s", flush=True)
    for name, f in EXISTING.items():
        shutil.copy(os.path.join(OUT_DIR, f), os.path.join(IN, name + ".png"))
    Image.open(os.path.join(IN, "bookshop.png")).resize((512, 512), Image.LANCZOS).save(os.path.join(IN, "small.png"))
    poster = Image.open(os.path.join(IN, "poster.png"))
    poster.crop((0, 300, 1024, 876)).save(os.path.join(IN, "wide.png"))  # 1024x576, 16:9


def main():
    os.makedirs(RESULTS, exist_ok=True)
    make_sources()
    for name in sys.argv[1:] or CASES:
        prompt, inputs, turbo = CASES[name]
        g = mw.qwen21(os.environ.get("UNET", mw.QI21_UNET), edit=len(inputs), turbo=turbo, prompt=prompt,
                      fast=os.environ.get("FAST") or mw.QI21_DEFAULT_FAST)
        for i, src in enumerate(inputs, 1):
            g[f"img{i}"]["inputs"]["image"] = f"qi21test/{src}.png"
        if os.environ.get("HIRES") == "1":  # the bot's hi-res sizes: 1.5x canvas, or edit resolution 1536
            if inputs:
                g["cond"]["inputs"]["resolution"] = 1536
            else:
                g["latent"]["inputs"].update(width=1536, height=1536)
        for n in g.values():
            for key in ("seed", "noise_seed"):
                if key in n["inputs"]:
                    n["inputs"][key] = 42
        path, secs = run(g)
        name += os.environ.get("TAG", "")
        shutil.copy(path, os.path.join(RESULTS, name + ".png"))
        size = Image.open(path).size
        print(f"{name}: {secs:.1f}s {size[0]}x{size[1]} ({'turbo' if turbo else '25 steps'}, {len(inputs)} ref)",
              flush=True)


main()
