# MiniMax H3 as a still-image generator / editor: renders ONE frame (needs the h3_single_frame custom node, from
# the Civitai "H3 Image: edit + inpaint" zip, github.com/Bambushu/h3image). Recipe from those workflows: fl2va DiT,
# MiniMaxH3ReferenceToVideo with length 1 fed through a PrimitiveInt link (a literal 1 fails the min=5 check),
# euler/simple 20 steps, CFG 1, stock video VAE, first decoded frame.
# Reuses the Qwen edit test pictures in ~/ComfyUI/input/qi21test/ so results compare with ~/qi21-edits/.
# Results go to ~/h3img/<case><TAG>.png with a timing line each.
#   [env knobs] ~/ComfyUI/venv/bin/python h3img-test.py case [case ...]
#   MP=2           output area in megapixels (edits keep the first picture's aspect; t2i uses W/H if given)
#   UNET=fl2va     fl2va | ref2va | h3image (the official MiniMax-H3-Image, 2026-11-10: its own VAE and
#                  MiniMaxH3ImageConditioning, 6 steps; without MP/W the node picks the size: 2048² t2i, edits at
#                  the first picture's aspect with a 1024-2048 short edge). REF_MP=4: <Picture 1> is scaled to
#                  this many MP first, as in the official edit template (0 = off: a 1024² source then gives 1 MP)
#   VAE=sol        sol | image (Mamad8 t1 image VAE) | stock (deleted from the server 2026-10-31; SOL has the same encoder)
#                  | pruna (p-h3-image single-frame VAE, needs the ph3_image custom node)
#   TE=stock       stock (H3's Qwen3-VL-32B nvfp4) | pruna (p-h3-image Qwen3-VL-4B + text connector, ph3_image node)
#   COND=          r2v (MiniMaxH3ReferenceToVideo, length 1) | ph3 (PH3ImageConditioning); default ph3 with TE=pruna
#   STEPS=20 SAMPLER=euler SCHED=simple
#   LORA=          pika (Pika Flex for the UNET, lcm + Pika sigmas)
#                  | chroma (lodestones/chroma-h3 stills finetune; card: ~30 euler steps, CFG ~3, shift 3, ~1 MP)
#                  | pruna (PrunaAI p-h3-image LoRA: bypass loader, euler + its 8 sigmas, shifts 1/1; meant for
#                    TE=pruna VAE=pruna)
#                  | turbo (larryvrh minimax_h3_turbo_v4_step600_ema; default 0.38 = Fizgig H3 Still's recipe with
#                    SAMPLER=er_sde STEPS=20 SCHED=simple; the card itself says 1.0 at 4-8 steps)
#   BYPASS=        1 loads LoRAs with LoraLoaderBypassModelOnly (default for pruna, as in Pruna's workflows)
#                  stack with +, strength per LoRA after a colon: LORA=pika+chroma:0.7
#   LORA_STR=      override the strength of a single LoRA
#   SHIFT=         video flow shift (MiniMaxH3SigmaShift; H3 default 12, chroma-h3 card says 3 for stills)
#   CFG=1          above 1: CFGGuider with an empty-prompt negative
#   SEED=42 TAG=   suffix for the result name
#   PE=1           official prompt enhancer (H3-Image): Qwen3.5-9B rewrites the prompt first; PE_THINK=0 (thinking
#                  off, ~45 s instead of ~17 min), PE_MAX=1024, PE_TE=qwen3.5_9b_fp8_gptq_lmhead.safetensors (add-lm-head.py)
#   DEC_VAE=h3image decode with another VAE (a VAES key) than the encoding one, e.g. H3-Image's decoder on the Pika stills
#   WRAP=1         wrap edit prompts in the "Task: Reference-guided generation." shape from the Bambushu notes
import json
import math
import os
import shutil
import sys
import time
import urllib.request

from PIL import Image

API = "http://127.0.0.1:8188"
HOME = os.path.expanduser("~")
IN = "qi21test"
OUT_DIR = os.path.join(HOME, "ComfyUI/output")
RESULTS = os.path.join(HOME, "h3img")
E = os.environ.get

UNETS = {"fl2va": "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
         "ref2va": "minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
         # official MiniMax-H3-Image (2026-11-10): Comfy-Org bf16 -> to_fp8_scaled.py with the fl2va layer list.
         # 6-step PDD distilled, no CFG; ComfyUI >= v0.45 (MiniMaxH3ImageConditioning + its own 2D image VAE)
         "h3image": "minimax_h3_image_pruned_fp8_scaled.safetensors"}
VAES = {"stock": "minimax_h3_video_vae_fp16.safetensors", "sol": "minimax_h3_sol_vae_fp16.safetensors",
        "image": "minimax_h3_t1_image_vae_step1597.safetensors", "pruna": "p-h3-image_vae_bf16.safetensors",
        "h3image": "minimax_h3_image_vae_fp16.safetensors",
        # LynnReal light VAE (stdstu123/LynnReal-Onmi-light-vae: stock H3 encoder + distilled 26-block causal video
        # decoder), Kijai's int8_convrot ComfyUI conversion (Kijai/MiniMax-H3-experimental), tested 2026-11-11
        "lynn": "minimax_h3_lynnreal_light_vae_int8_convrot.safetensors"}
H3IMAGE = E("UNET") == "h3image"
TES = {"stock": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "pruna": "p-h3-image_text_encoder_bf16.safetensors"}
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
# p-h3-image workflows' 8-step grid (euler, ModelSamplingMiniMaxH3 / MiniMaxH3SigmaShift 1.0 for both streams)
PRUNA_SIGMAS = "1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0"

T2I_PROMPTS = {
    "bookshop": ("A cozy bookshop on a rainy evening, warm lamplight spilling through a fogged front window onto the "
                 "wet cobblestones. A wooden sign above the door reads \"THE QUIET PAGE\" in hand-painted gold "
                 "letters. A tabby cat sleeps on a stack of books in the window."),
    "poster": ("Vintage travel poster, flat screen-print style in navy, coral and cream. Large cream headline at the "
               "top reads exactly \"TAKE THE SCENIC ROUTE\". Below it a coral train crosses a stone viaduct over a "
               "valley. A smaller line at the bottom reads exactly \"SLOW TRAVEL CLUB · EST. 1952\", and a tiny footer "
               "reads \"Tickets at platform 7\"."),
    "portrait": ("Photo of a woman in her thirties with short curly red hair and freckles, wearing a grey wool "
                 "sweater, sitting at a cafe table by a window, soft daylight, looking at the camera, slight smile."),
    "fox": ("A digital painting of an anthropomorphic red fox adventurer with amber eyes, wearing a weathered leather "
            "cloak and a brass compass on a chain, standing on a mossy cliff at golden hour, a distant castle in the "
            "mist."),
    # chroma-h3 was also trained on booru tags and short Midjourney-style captions
    "tags": ("1girl, solo, silver hair, long hair, blue eyes, witch hat, black robe, holding staff, night sky, "
             "full moon, floating lanterns, looking at viewer, upper body, detailed background"),
    "short": "a lighthouse in a storm",
    # female anthro bonus set (2026-11-01 chroma-h3 test)
    "wolf": ("A digital painting of a female anthropomorphic grey wolf ranger with green eyes and a braided mane, "
             "wearing a fitted leather jerkin and a forest-green hooded cloak, a longbow over her shoulder, standing "
             "in an autumn forest with shafts of morning light, falling orange leaves."),
    "tags_anthro": ("anthro, female, cat, calico fur, tail, solo, barista apron, white blouse, holding coffee cup, "
                    "smile, looking at viewer, cozy cafe, warm lighting, bokeh, upper body, detailed fur"),
    "dragon": ("Stylized character art of a female anthro dragon mechanic with teal scales, small curved horns and "
               "safety goggles pushed up on her head, grease-stained overalls, holding a wrench, leaning against a "
               "half-built airship in a sunlit hangar, confident grin."),
    # 2026-11-10 H3-Image vs Pika + chroma follow-up: one photo, one illustration, then an edit of each
    "fisherman": ("Photo of an elderly fisherman with a white beard and a yellow raincoat mending a fishing net on a "
                  "wooden dock at dawn, his small blue wooden boat named \"MARGIT\" moored behind him, mist over the "
                  "harbor, shot on a 50mm lens."),
    "otter": ("Storybook illustration of a plump anthropomorphic otter baker in a flour-dusted apron, pulling a tray "
              "of bread from a stone oven in a cozy bakery, a chalkboard on the wall reads \"FRESH TODAY\", warm "
              "gouache colors."),
}
# same prompts as qi21-edit-test.py; "the first/second image" -> <Picture N> (H3's reference syntax)
EDITS = {
    "outfit": ("Change her sweater to a dark green leather jacket over a white t-shirt. Keep her face, hair, pose "
               "and the cafe the same.", ["portrait"]),
    "sign_text": ("Change the sign above the door to read exactly \"INK & EMBER\". Keep the same lettering style, "
                  "colors and everything else.", ["bookshop"]),
    "relight_snow": ("Relight the scene as a clear snowy winter night: snow on the cobblestones and window ledge, "
                     "soft snowflakes falling. Keep the shop, the sign, the cat and the camera angle.", ["bookshop"]),
    "remove_cat": ("Remove the cat from the shop window. Keep the stacks of books and everything else the same.",
                   ["bookshop"]),
    "style_watercolor": ("Repaint the entire image as a watercolor painting: soft color washes, visible brush "
                         "strokes, white paper showing through, no photographic detail.", ["bookshop"]),
    "style_anime": ("Redraw this as a 1990s anime cel illustration, same composition and characters.", ["portrait"]),
    "background": ("Move her to a sunny beach at golden hour, keep her face, hair, sweater and pose the same.",
                   ["portrait"]),
    "add_object": ("Add a steaming cup of coffee and an open notebook on the table in front of her.", ["portrait"]),
    "label_text": ("Change the label text: the brand now reads exactly \"SOUTHPEAK ROASTERS\", the middle line "
                   "\"Colombia Huila\" and the bottom line \"Dark Roast · 250 g\". Keep the bag, layout and lighting.",
                   ["coffee"]),
    "two_cat_in_shop": ("Put the cat from <Picture 2> in the shop window of <Picture 1>, curled up on the books "
                        "instead of the tabby. Keep everything else in <Picture 1>.", ["bookshop", "cat"]),
    # anthro character in a new scene (2026-11-01 chroma-h3 test; fox = v100_ref_fox.png, wolf = t2i_wolf_pika.png)
    "fox_tavern": ("The fox adventurer from <Picture 1> sits at a wooden table in a busy medieval tavern at night, "
                   "holding a tankard and laughing, candlelight, other patrons in the background. Keep his face, fur "
                   "colors, cloak and compass.", ["fox"]),
    "wolf_campfire": ("The wolf ranger from <Picture 1> sits by a campfire in a snowy forest at night, warming her "
                      "hands, her bow resting beside her. Keep her face, fur, braid, cloak and outfit.", ["wolf"]),
    "two_person_teashop": ("The woman from <Picture 1> stands in the doorway of the tea shop from <Picture 2>, "
                           "holding a cup of tea, dusk light. Keep her face and hair.", ["portrait", "teashop"]),
    # sources = one of the new t2i results above, copied to input/qi21test (same picture for both models)
    "fisherman_catch": ("The fisherman now stands and holds up a large silver fish with both hands, laughing. Keep "
                        "his face, beard, raincoat, the boat and the misty harbor.", ["fisherman"]),
    "otter_customer": ("Add a small young hedgehog customer standing on tiptoe at the counter, pointing at the "
                       "bread, and the otter baker turns to smile at them. Keep the otter, the bakery, the "
                       "chalkboard and the painting style.", ["otter"]),
}


def size_for(mp, aspect):
    """width, height on the 32 px grid with ~mp megapixels (1024² convention) and the given w/h aspect"""
    area = mp * 1024 * 1024
    h = math.sqrt(area / aspect)
    return max(32, round(h * aspect / 32) * 32), max(32, round(h / 32) * 32)


def graph(prompt, refs, width, height):
    unet = E("UNET", "fl2va")
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": UNETS[unet], "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": TES[E("TE", "stock")], "type": "minimax", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VAES[E("VAE", "sol")]}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "len": {"class_type": "PrimitiveInt", "inputs": {"value": 1}},
        "cond": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
            "clip": ["clip", 0], "vae": ["vae", 0], "audio_vae": ["avae", 0], "prompt": prompt,
            "width": width, "height": height, "length": ["len", 0], "ref_image_size": "match"}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(E("SEED", "42"))}},
        "sel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": E("SAMPLER", "euler")}},
        "sched": {"class_type": "BasicScheduler", "inputs": {
            "model": ["unet", 0], "scheduler": E("SCHED", "simple"), "steps": int(E("STEPS", "20")), "denoise": 1.0}},
        "guider": {"class_type": "BasicGuider", "inputs": {"model": ["unet", 0], "conditioning": ["cond", 0]}},
        "sample": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sel", 0], "sigmas": ["sched", 0],
            "latent_image": ["cond", 1]}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        "first": {"class_type": "ImageFromBatch", "inputs": {"image": ["decode", 0], "batch_index": 0, "length": 1}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["first", 0], "filename_prefix": "h3img/h3img"}},
    }
    cond = E("COND", "h3image" if H3IMAGE else "ph3" if E("TE") == "pruna" else "r2v")
    if cond in ("ph3", "h3image"):
        g["cond"] = {"class_type": "PH3ImageConditioning" if cond == "ph3" else "MiniMaxH3ImageConditioning",
                     "inputs": {"clip": ["clip", 0], "vae": ["vae", 0], "prompt": prompt, "width": width,
                                "height": height}}
        del g["avae"], g["len"]
    if H3IMAGE:
        # one decoded image, no frame pick; the model's own sampling maps the simple schedule onto its PDD grid
        g["vae"]["inputs"]["vae_name"] = VAES[E("VAE", "h3image")]
        g["sched"]["inputs"]["steps"] = int(E("STEPS", "6"))
        g["save"]["inputs"]["images"] = ["decode", 0]
        del g["first"]
    if E("DEC_VAE"):
        # decode with other VAEs than the one that encodes the pictures (2026-11-11: H3-Image's VAE and LynnReal's
        # light VAE have the SOL / stock H3 encoder and latent normalization, only new decoders). A comma list
        # decodes the SAME latent with each: the first is the main result, the others are saved as
        # <name>_<vae key>.png
        for n, key in enumerate(E("DEC_VAE").split(",")):
            node, src = ("decode", ["sample", 0]) if n == 0 else (f"decode_{key}", ["sample", 0])
            g[f"dvae_{key}"] = {"class_type": "VAELoader", "inputs": {"vae_name": VAES[key]}}
            if not H3IMAGE and key == "h3image":
                # the video model's latent bundles video + audio (NestedTensor); the image VAE takes the video part
                # only, and only one latent frame (5-frame renders before the h3_single_frame fix had 2; frame 0 is
                # the pixel frame the SOL path keeps)
                g["split"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["sample", 0]}}
                g["cut"] = {"class_type": "LatentCut", "inputs": {"samples": ["split", 0], "dim": "t", "index": 0,
                                                               "amount": 1}}
                src = ["cut", 0]
            if n == 0:
                g["decode"]["inputs"].update(vae=[f"dvae_{key}", 0], samples=src)
                continue
            g[node] = {"class_type": "VAEDecode", "inputs": {"samples": src, "vae": [f"dvae_{key}", 0]}}
            img = [node, 0]
            if "first" in g:
                g[f"first_{key}"] = {"class_type": "ImageFromBatch", "inputs": {"image": img, "batch_index": 0,
                                                                                "length": 1}}
                img = [f"first_{key}", 0]
            g[f"save_{key}"] = {"class_type": "SaveImage", "inputs": {"images": img,
                                                                      "filename_prefix": f"h3img/dec_{key}"}}
        if E("DUAL") == "1" and "first" in g:
            # also decode the SAME latent with the encoding VAE (SOL), so the two decoders compare without the
            # same-seed sampling drift between runs; saved as <name>_dualsol.png
            g["decode_sol"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}}
            g["first_sol"] = {"class_type": "ImageFromBatch", "inputs": {"image": ["decode_sol", 0],
                                                                         "batch_index": 0, "length": 1}}
            g["save_sol"] = {"class_type": "SaveImage", "inputs": {"images": ["first_sol", 0],
                                                                   "filename_prefix": "h3img/dualsol"}}
    if E("ALLFRAMES") == "1" and "first" in g:  # save every decoded frame (to count them)
        g["save"]["inputs"]["images"] = ["decode", 0]
        g["save"]["inputs"]["filename_prefix"] = "h3img/allframes"
    for i, src in enumerate(refs):
        g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": f"{IN}/{src}.png"}}
        slot = (f"images.image_{i + 1}" if g["cond"]["class_type"] != "MiniMaxH3ReferenceToVideo"
                else f"ref_images.ref_image_{i}")
        g["cond"]["inputs"][slot] = [f"img{i}", 0]
        if H3IMAGE and i == 0 and float(E("REF_MP", "4")) > 0:
            # official edit template: <Picture 1> scaled to 4 MP (×32 grid) first, so the reference latent and,
            # with width/height 0, the output are ~4 MP too (the model "doesn't work well in low resolution");
            # the template scales with "area", lanczos here
            g["scale0"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {
                "image": ["img0", 0], "upscale_method": "lanczos", "megapixels": float(E("REF_MP", "4")),
                "resolution_steps": 32}}
            g["cond"]["inputs"][slot] = ["scale0", 0]
    if H3IMAGE and E("PE") == "1":
        # the official templates' prompt enhancer (2026-11-10 test): Qwen3.5-9B writes a long caption from the
        # template's task prompt (saved from image_minimax_h3_image_t2i / _edit to ~/h3image-pe-*.json), thinking
        # on, the template's sampling; the JSON answer's expanded_caption becomes the prompt. The template's
        # w4a8_gptq file needs sm89+, so this uses MOSS's qwen3.5_9b_fp8_gptq (PE_TE= to change). Edits show the
        # enhancer the same scaled <Picture 1> the model gets
        pe = json.load(open(os.path.join(HOME, f"h3image-pe-{'edit' if refs else 't2i'}.json")))
        tg = pe["TextGenerateV2"]
        g["pe_clip"] = {"class_type": "CLIPLoader", "inputs": {
            "clip_name": E("PE_TE", "qwen3.5_9b_fp8_gptq.safetensors"), "type": "minimax", "device": "default"}}
        g["pe"] = {"class_type": "TextGenerateV2", "inputs": {
            "clip": ["pe_clip", 0], "prompt": pe["Text (task_prompt)"][0].replace("{input text}", prompt),
            "max_length": int(E("PE_MAX", tg[1])), "sampling_mode": "on",
            "sampling_mode.temperature": tg[3], "sampling_mode.top_k": tg[4], "sampling_mode.top_p": tg[5],
            "sampling_mode.min_p": tg[6], "sampling_mode.repetition_penalty": tg[7],
            "sampling_mode.presence_penalty": tg[8], "sampling_mode.seed": int(E("SEED", "42")),
            "thinking": E("PE_THINK", "1") == "1", "use_default_template": True, "mtp": tg[12],
            "system_prompt": pe["Text (system_prompt)"][0]}}
        for i in range(len(refs)):
            g["pe"]["inputs"][f"images.image{i + 1}"] = g["cond"]["inputs"][f"images.image_{i + 1}"]
        g["pe_json"] = {"class_type": "JsonExtractString", "inputs": {"json_string": ["pe", 0],
                                                                      "key": "expanded_caption"}}
        g["pe_show"] = {"class_type": "PreviewAny", "inputs": {"source": ["pe", 0]}}
        g["pe_think"] = {"class_type": "PreviewAny", "inputs": {"source": ["pe", 1]}}
        g["cond"]["inputs"]["prompt"] = ["pe_json", 0]
    loras =[s.split(":") for s in E("LORA", "").split("+") if s]
    model = ["unet", 0]
    shift = E("SHIFT")
    for i, (lora, *strength) in enumerate(loras):
        name, default = {"pika": (f"pika_h3_flex_{unet}_comfy_bf16.safetensors", 1.0),
                         "chroma": ("chroma-h3-comfyui.safetensors", 1.0),
                         "pruna": ("p-h3-image_lora_bf16.safetensors", 1.0),
                         "turbo": ("minimax_h3_turbo_v4_step600_ema.safetensors", 0.38)}[lora]
        strength = float(strength[0]) if strength else float(E("LORA_STR", default)) if len(loras) == 1 else default
        bypass = E("BYPASS", "1" if lora == "pruna" else "") == "1"
        g[f"lora{i}"] = {"class_type": "LoraLoaderBypassModelOnly" if bypass else "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": name, "strength_model": strength}}
        model = [f"lora{i}", 0]
        g["guider"]["inputs"]["model"] = model
        if "model" in g["sched"]["inputs"]:  # not on Pika's ManualSigmas
            g["sched"]["inputs"]["model"] = model
        if lora == "pika":
            g["sel"]["inputs"]["sampler_name"] = E("SAMPLER", "lcm")
            g["sched"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": PIKA_SIGMAS}}
        if lora == "pruna":
            g["sel"]["inputs"]["sampler_name"] = E("SAMPLER", "euler")
            g["sched"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": PRUNA_SIGMAS}}
            shift = shift or "1"
    if shift:
        g["shift"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {
            "model": g["guider"]["inputs"]["model"], "shift_video": float(shift),
            "shift_audio": float(shift) if "pruna" in E("LORA", "") else 3.0}}
        g["guider"]["inputs"]["model"] = ["shift", 0]
        if "model" in g["sched"]["inputs"]:
            g["sched"]["inputs"]["model"] = ["shift", 0]
    cfg = float(E("CFG", "1"))
    if cfg > 1:
        g["neg"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": dict(g["cond"]["inputs"], prompt="")}
        g["guider"] = {"class_type": "CFGGuider", "inputs": {
            "model": g["guider"]["inputs"]["model"], "positive": ["cond", 0], "negative": ["neg", 0], "cfg": cfg}}
    return g


def run(g):
    req = urllib.request.Request(API + "/prompt", json.dumps({"prompt": g}).encode(),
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
            img = h[pid]["outputs"]["save"]["images"][0]
            stamps = {m[0]: m[1].get("timestamp") for m in st.get("messages", [])}
            secs = ((stamps["execution_success"] - stamps["execution_start"]) / 1000
                    if stamps.get("execution_start") and stamps.get("execution_success") else time.time() - t0)
            run.texts = {k: "".join(v.get("text", [])) for k, v in h[pid]["outputs"].items() if "text" in v}
            # extra decodes (DUAL's SOL, DEC_VAE's 2nd+ VAEs): output node save_<x> -> copied as <name>_<suffix>
            run.extra = {("dualsol" if k == "save_sol" else k[5:]):
                         os.path.join(OUT_DIR, v["images"][0]["subfolder"], v["images"][0]["filename"])
                         for k, v in h[pid]["outputs"].items() if k.startswith("save_") and v.get("images")}
            return os.path.join(OUT_DIR, img["subfolder"], img["filename"]), secs


def main():
    os.makedirs(RESULTS, exist_ok=True)
    mp = float(E("MP", "2"))
    for name in sys.argv[1:]:
        if name.startswith("t2i_"):
            prompt, refs = T2I_PROMPTS[name[4:]], []
            w, h = (int(E("W")), int(E("H"))) if E("W") else size_for(mp, 1.0)
        else:
            prompt, refs = EDITS[name]
            if "<Picture" not in prompt:
                prompt = "Edit <Picture 1>. " + prompt
            if E("WRAP") == "1":
                prompt = "Task: Reference-guided generation. " + prompt
            src = Image.open(os.path.join(HOME, "ComfyUI/input", IN, refs[0] + ".png"))
            w, h = size_for(mp, src.width / src.height)
        if H3IMAGE and not E("MP") and not E("W"):
            w = h = 0  # the node's own size: 2048x2048 for t2i, image_1 at a 1024-2048 short edge for edits
        path, secs = run(graph(prompt, refs, w, h))
        if not w:
            w, h = Image.open(path).size
        out = name + E("TAG", "")
        shutil.copy(path, os.path.join(RESULTS, out + ".png"))
        for suffix, p in (getattr(run, "extra", None) or {}).items():
            shutil.copy(p, os.path.join(RESULTS, f"{out}_{suffix}.png"))
        if getattr(run, "texts", None):  # PE=1: the enhancer's answer and thinking, next to the picture
            with open(os.path.join(RESULTS, out + ".pe.json"), "w") as f:
                json.dump(run.texts, f, indent=1, ensure_ascii=False)
        sampling = ("6 steps lcm" if "pika" in E("LORA", "") and not E("SAMPLER")
                    else "8 steps euler shift 1" if "pruna" in E("LORA", "") and not E("SAMPLER")
                    else f"{E('STEPS', '6')} steps {E('SAMPLER', 'euler')} {E('SCHED', 'simple')}" if H3IMAGE
                    else f"{E('STEPS', '20')} steps {E('SAMPLER', 'euler')} cfg {E('CFG', '1')} "
                         f"shift {E('SHIFT', '12')}")
        print(f"{out}: {secs:.1f}s {w}x{h} unet={E('UNET', 'fl2va')} te={E('TE', 'stock')} vae={E('VAE', 'h3image' if H3IMAGE else 'sol')} "
              f"lora={E('LORA', '-')} {sampling}", flush=True)


main()
