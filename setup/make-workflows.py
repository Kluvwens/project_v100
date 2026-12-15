# Build the settings tested on this V100 (see OPTIMIZATIONS.md) as ComfyUI UI workflows, saved to
# ~/ComfyUI/user/default/workflows/v100/ so they show up in the ComfyUI sidebar. Each graph is written in
# API form, then converted to the UI format using the running server's /object_info (widget order, outputs).
#   python3 make-workflows.py          (ComfyUI must be running on :8188)
#   python3 make-workflows.py --run "<workflow name>" [seed]    (queue one graph directly, for testing)
import json
import math
import os
import re
import sys
import urllib.request

API = os.environ.get("COMFY_API", "http://127.0.0.1:8188")
OUT = os.path.expanduser("~/ComfyUI/user/default/workflows/v100")
OUT16 = os.path.expanduser("~/comfy16/user/default/workflows/v100")


def object_info():
    with urllib.request.urlopen(API + "/object_info") as r:
        return json.load(r)


def is_widget(spec):
    kind = spec[0]
    return isinstance(kind, list) or kind in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")


def to_ui(api, info):
    """API-format prompt -> UI workflow (nodes, links, simple left-to-right layout by dependency depth)."""
    ids = {k: i + 1 for i, k in enumerate(api)}
    depth = {}

    def d(k):
        if k not in depth:
            ups = [v[0] for v in api[k]["inputs"].values() if isinstance(v, list) and len(v) == 2
                   and isinstance(v[0], str)]
            depth[k] = 1 + max((d(u) for u in ups), default=-1)
        return depth[k]

    for k in api:
        d(k)
    rows, nodes, links, out_links = {}, [], [], {}
    for k, n in api.items():
        spec = info[n["class_type"]]
        order = spec.get("input_order", {})
        names = order.get("required", []) + order.get("optional", [])
        all_inputs = {**spec["input"].get("required", {}), **spec["input"].get("optional", {})}
        inputs, widgets = [], []
        for name in names:
            s = all_inputs[name]
            v = n["inputs"].get(name)
            if isinstance(s[0], str) and s[0].startswith("COMFY_DYNAMICCOMBO"):
                # saved like the frontend does (e.g. the flux3 klein edit template's ResizeImageMaskNode):
                # [option, the option's nested widgets in order], then the node's next widgets. Nested values come
                # from "<name>.<sub>" API keys, else their defaults
                opts = s[1]["options"]
                v = v if v is not None else opts[0]["key"]
                widgets.append(v)
                opt = next((o for o in opts if o["key"] == v), None)
                if opt is None:
                    sys.exit(f"{n['class_type']}.{name}: no option {v!r}")
                for sub, ss in {**opt["inputs"].get("required", {}), **opt["inputs"].get("optional", {})}.items():
                    sv = n["inputs"].get(f"{name}.{sub}")
                    if is_widget(ss):
                        widgets.append(sv if sv is not None else ss[1].get("default") if len(ss) > 1 else None)
                    else:
                        inputs.append({"name": f"{name}.{sub}", "type": ss[0], "link": None})
                        if sv is not None:
                            src, slot = sv
                            links.append([len(links) + 1, ids[src], slot, ids[k], len(inputs) - 1, ss[0]])
                            inputs[-1]["link"] = len(links)
                            out_links.setdefault((src, slot), []).append(len(links))
                continue
            if s[0] == "COMFY_AUTOGROW_V3":
                # growing input lists (e.g. H3 ref_images.ref_image_0..8): one slot per connected API key;
                # the UI adds the next empty slot itself
                tmpl = s[1]["template"]["input"]
                slot_type = next(iter({**tmpl.get("required", {}), **tmpl.get("optional", {})}.values()))[0]
                for key in sorted(x for x in n["inputs"] if x.startswith(name + ".")):
                    src, slot = n["inputs"][key]
                    inputs.append({"name": key, "type": slot_type, "link": len(links) + 1})
                    links.append([len(links) + 1, ids[src], slot, ids[k], len(inputs) - 1, slot_type])
                    out_links.setdefault((src, slot), []).append(len(links))
                continue
            if is_widget(s):
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                    # widget fed by a link (e.g. H3 length=1 from a PrimitiveInt, which skips the widget's min=5):
                    # an input with a "widget" key, and the widget keeps a placeholder value
                    src, slot = v
                    link_id = len(links) + 1
                    t = s[0] if isinstance(s[0], str) else "COMBO"
                    inputs.append({"name": name, "type": t, "widget": {"name": name}, "link": link_id})
                    links.append([link_id, ids[src], slot, ids[k], len(inputs) - 1, t])
                    out_links.setdefault((src, slot), []).append(link_id)
                    v = None
                widgets.append(v if v is not None else s[1].get("default") if len(s) > 1 else None)
                if len(s) > 1 and s[1].get("control_after_generate"):
                    widgets.append("randomize")
            else:
                inputs.append({"name": name, "type": s[0], "link": None})
                if v is not None:
                    link_id = len(links) + 1
                    src, slot = v
                    links.append([link_id, ids[src], slot, ids[k], len(inputs) - 1, s[0]])
                    inputs[-1]["link"] = link_id
                    out_links.setdefault((src, slot), []).append(link_id)
        col = depth[k]
        rows[col] = rows.get(col, 0) + 1
        nodes.append({
            "id": ids[k], "type": n["class_type"], "pos": [40 + 400 * col, 40 + 260 * (rows[col] - 1)],
            "size": [360, 200], "flags": {}, "order": 0, "mode": 0, "inputs": inputs,
            "outputs": [], "properties": {"Node name for S&R": n["class_type"]}, "widgets_values": widgets,
            **({"title": n["title"]} if "title" in n else {}),
            "_key": k, "_spec": spec,
        })
    for node in nodes:
        spec, k = node.pop("_spec"), node.pop("_key")
        node["outputs"] = [{"name": nm, "type": t, "links": out_links.get((k, i), [])}
                           for i, (t, nm) in enumerate(zip(spec["output"], spec["output_name"]))]
    for i, node in enumerate(sorted(nodes, key=lambda x: (x["pos"][0], x["pos"][1]))):
        node["order"] = i
    return {"last_node_id": len(nodes), "last_link_id": len(links), "nodes": nodes, "links": links,
            "groups": [], "config": {}, "extra": {}, "version": 0.4}


def image_graph(unet, clip, clip_type, vae, latent, prompt, negative, steps, cfg, sampler, scheduler="simple",
                lora=None, hires=None, slg=None):
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": clip_type, "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt}, "title": "Prompt"},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": negative},
                "title": "Negative (ignored at CFG 1)" if cfg == 1.0 else "Negative"},
        "latent": {"class_type": latent, "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
    }
    model = ["unet", 0]
    if lora:
        g["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": lora[0], "strength_model": lora[1]}}
        model = ["lora", 0]
    if slg:
        g["slg"] = {"class_type": "SkipLayerGuidanceDiTSimple", "inputs": {
            "model": model, "double_layers": "", "single_layers": slg, "start_percent": 0.0, "end_percent": 0.5}}
        model = ["slg", 0]
    g["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": model, "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": 0, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler, "denoise": 1.0}}
    final = ["sampler", 0]
    if hires:
        # hires = (steps, denoise) upscales the latent; (steps, denoise, "pixel") decodes, upscales the picture
        # (lanczos) and re-encodes. Krea 2 needs "pixel": with latent upscales its 8 light steps left every edge
        # doubled (tested 2026-11-01, krea-hires-test.py); Anima's 18 steps at 0.35 clean the latent upscale fine
        hr_steps, hr_denoise, *mode = hires
        if mode == ["pixel"]:
            g["decode_1x"] = {"class_type": "VAEDecode", "inputs": {"samples": final, "vae": ["vae", 0]}}
            g["upscale_px"] = {"class_type": "ImageScaleBy", "inputs": {
                "image": ["decode_1x", 0], "upscale_method": "lanczos", "scale_by": 1.5}, "title": "Hi-res 1.5x"}
            g["upscale"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["upscale_px", 0], "vae": ["vae", 0]}}
        else:
            g["upscale"] = {"class_type": "LatentUpscaleBy", "inputs": {
                "samples": final, "upscale_method": "nearest-exact", "scale_by": 1.5}, "title": "Hi-res 1.5x"}
        g["sampler_hr"] = {"class_type": "KSampler", "inputs": {
            **g["sampler"]["inputs"], "latent_image": ["upscale", 0], "steps": hr_steps, "denoise": hr_denoise},
            "title": "Hi-res pass"}
        final = ["sampler_hr", 0]
    g["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": final, "vae": ["vae", 0]}}
    g["save"] = {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": "v100"}}
    return g


KREA_PROMPT = ("sfw, A digital painting of an anthropomorphic red fox adventurer with amber eyes, wearing a "
               "weathered green cloak and leather satchel, standing on a mossy cliff edge at golden hour.")
MOSS_PROMPT = ("A cozy bookshop on a rainy evening, warm lamplight spilling through a fogged window onto wet "
               "cobblestones, a hand-painted sign reads \"MOSS & PAGES\". Cinematic photograph.")
ANIMA_PROMPT = ("masterpiece, best quality, score_8, year 2025, safe, 1girl, solo, fox girl, orange hair, fox ears, "
                "green hooded cloak, standing on a cliff, sunset, detailed background")
ANIMA_NEG = ("worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, "
             "chromatic aberration")


def krea(unet, hires=False):
    return image_graph(unet, "qwen3vl_4b_fp8_scaled.safetensors", "krea2", "qwen_image_vae.safetensors",
                       "EmptyLatentImage", KREA_PROMPT, "", 8, 1.0, "er_sde",
                       hires=(8, 0.3, "pixel") if hires else None)


def moss(unet, lora=None, steps=8, template=False):
    if template:
        return image_graph(unet, "qwen3.5_9b_fp8_gptq.safetensors", "moss_image", "flux2-vae_small.safetensors",
                           "EmptyFlux2LatentImage", MOSS_PROMPT, "", 25, 2.5, "er_sde", slg="22")
    return image_graph(unet, "qwen3.5_9b_fp8_gptq.safetensors", "moss_image", "flux2-vae_small.safetensors",
                       "EmptyFlux2LatentImage", MOSS_PROMPT, "", steps, 1.0, "euler", lora=(lora, 1.0))


def anima(turbo=False, hires=False):
    unet = "animaika_v49_fp16.safetensors"
    if turbo:
        return image_graph(unet, "qwen_3_06b_base_fp16.safetensors", "stable_diffusion",
                           "qwen_image_vae.safetensors", "EmptyLatentImage", ANIMA_PROMPT, "", 14, 1.0,
                           "euler", lora=("anima-turbo-lora-v0.2.safetensors", 0.6),
                           hires=(18, 0.35) if hires else None)
    return image_graph(unet, "qwen_3_06b_base_fp16.safetensors", "stable_diffusion", "qwen_image_vae.safetensors",
                       "EmptyLatentImage", ANIMA_PROMPT, ANIMA_NEG, 30, 4.5, "er_sde",
                       hires=(18, 0.35) if hires else None)


def anima_snapref(mode="style", adapter="snapref_v2s_pre1.safetensors", ref="v100_ref_fox.png", turbo=False):
    """Anima + SnapRef v2s sidebar workflow: mode 'style' copies only art style (write character + scene in prompt);
    mode 'char' copies only character (write scene + style tags in prompt); 'cs' copies both."""
    prompt = ("masterpiece, best quality, score_7, safe, 1girl, solo, silver hair, red eyes, school uniform, "
              "sitting by a classroom window, golden sunset, holding a book, gentle smile"
              if mode == "style" else
              "masterpiece, best quality, score_7, safe, 1girl, solo, sitting in a cafe, holding cup, smile, "
              "watercolor painting, soft brushwork" if mode == "char" else ANIMA_PROMPT)
    g = anima(turbo=turbo)
    g["pos"]["inputs"]["text"] = prompt
    g["latent"]["inputs"].update(width=832, height=1216)
    g["refimg"] = {"class_type": "LoadImage", "inputs": {"image": ref},
                   "title": "Style reference" if mode == "style" else "Character reference"}
    g["snapref"] = {"class_type": "SnapRef", "inputs": {
        "model": g["sampler"]["inputs"]["model"], "clip": ["clip", 0], "vae": ["vae", 0],
        "image": ["refimg", 0], "adapter": adapter, "mode": mode, "ref_in_uncond": False,
        "ref_megapixels": 1.0, "strength": 0.0, "ref_caption": "", "ref_guidance_on": False,
        "ref_guidance": 4.5, "correction": "apg", "ref_end": 1.0},
        "title": f"SnapRef ({mode})"}
    g["sampler"]["inputs"]["model"] = ["snapref", 0]
    g["save"]["inputs"]["filename_prefix"] = f"v100_snapref_{mode}"
    return g


def h3():
    """Base H3 text/frames-to-video graph without a LoRA (20 steps res_multistep, the official base-template
    sampling). The sidebar workflows are pika() and h3_r2v() built on it."""
    prompt =("Realistic cinematic look. A golden retriever runs across a sunny beach toward the camera, waves "
              "rolling in behind it. Audio: crashing waves, seagulls, paws on wet sand. No text or watermarks.")
    return {
        "unet": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "minimax_h3_fl2va_pruned_fp8_scaled.safetensors", "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
        # SOL VAE (since 2026-10-30): stock encoder + distilled whole-clip decoder, 3.7x faster decode, same frames
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_sol_vae_fp16.safetensors"}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "cond": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["clip", 0], "vae": ["vae", 0], "prompt": prompt, "width": 864, "height": 480, "length": 124},
            "title": "Prompt + size (length: 124 = 5 s, 243 = 10 s)"},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
        "sel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "sched": {"class_type": "BasicScheduler", "inputs": {
            "model": ["unet", 0], "scheduler": "simple", "steps": 20, "denoise": 1.0}},
        "guider": {"class_type": "BasicGuider", "inputs": {"model": ["unet", 0], "conditioning": ["cond", 0]}},
        "sample": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sel", 0], "sigmas": ["sched", 0],
            "latent_image": ["cond", 1]}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        "adecode": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sample", 0], "vae": ["avae", 0]}},
        "video": {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "audio": ["adecode", 0],
                                                          "fps": 24.0}},
        "save": {"class_type": "SaveVideo", "inputs": {
            "video": ["video", 0], "filename_prefix": "video/v100_h3", "format": "auto"}},
    }


def h3_r2v():
    """Reference-to-video (ref2va model): official template defaults, 20 steps, no CFG. One reference image is
    wired; the node grows more image (up to 9), video and audio slots in the UI."""
    prompt = ("Use <Picture 1> as the main character. The fox adventurer from <Picture 1> walks along a misty "
              "cliff path at golden hour, cloak blowing in the wind, then stops and looks toward a distant castle. "
              "Slow cinematic tracking shot. Audio: wind, footsteps on gravel, distant birds.")
    g = h3()
    g["unet"]["inputs"]["unet_name"] = "minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
    g["img1"] = {"class_type": "LoadImage", "inputs": {"image": "v100_ref_fox.png"}, "title": "Reference <Picture 1>"}
    g["cond"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "clip": ["clip", 0], "vae": ["vae", 0], "audio_vae": ["avae", 0], "ref_images.ref_image_0": ["img1", 0],
        "prompt": prompt, "width": 864, "height": 480, "length": 124, "ref_image_size": "match"},
        "title": "References + prompt (<Picture i>, <Video k>, <Audio j>; length 124 = 5 s)"}
    g["save"]["inputs"]["filename_prefix"] = "video/v100_h3_r2v"
    return g


# Pika H3 Flex template schedule: knots 1000/750/500/250/100/40/0 with video shift 12 baked in.
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


# alcaitiff's Mystic XXX V5 (Civitai, NSFW anatomy for T2V/I2V/FLF; rank 16). The fl2va file trains every layer and
# audio, the ref2va one only MLP blocks 10-49 ("experimental, no audio trained"). Author: strength 0.2-1, no trigger
# words. The file metadata is joke text.
MYSTIC_LORA = {"fl2va": "MysticXXX_MMH3-V5.safetensors", "ref2va": "MysticXXX_MMH3-V5-ref2va.safetensors"}
# Extra H3 LoRAs stacked after Pika (key -> (title, file per task)). The user's own files, added 2026-11-07, all
# single-file (one file serves both tasks): NSFW_ANIME_H3_V16 (musubi, fl2va, trained on 902 stills, rank 16 with
# audio), HMNSFW-Extreme-Realism (rank 32 F32, with audio), furry_lora_epoch31 (rank 64 bf16, no audio layers).
H3_EXTRA_LORAS = {
    "mystic": ("Mystic XXX V5", MYSTIC_LORA),
    "nsfwanime": ("NSFW Anime H3 V16", dict.fromkeys(("fl2va", "ref2va"), "NSFW_ANIME_H3_V16-step00002250.safetensors")),
    "hmrealism": ("HMNSFW Extreme Realism", dict.fromkeys(("fl2va", "ref2va"), "HMNSFW-Extreme-Realism.safetensors")),
    "furry": ("Furry epoch 31", dict.fromkeys(("fl2va", "ref2va"), "furry_lora_epoch31.safetensors")),
    # user's file, live in the bot 2026-12-05 (graphs.VIDEO_LORAS "frieren"): Frieren character/anime-style LoRA,
    # rank 16, trained on fl2va (int8 pruned)
    # with images + video + audio (musubi-tuner, 4,200 steps)
    "frieren": ("Frieren H3 V1", dict.fromkeys(("fl2va", "ref2va"), "FRIEREN_H3_V1-step00004200.safetensors")),
}


def pika(ref=False, mystic=0.0, extra=None):
    """Pika H3 Flex LoRA (strength 1.0) on our fp8 H3 base, official template sampling: lcm + ManualSigmas
    (6 steps), CFG 1. Don't stack turbo LoRAs on it. mystic: strength of the Mystic XXX LoRA chained after Pika
    (the file matching ref). extra: (H3_EXTRA_LORAS key, strength), the general form of mystic. (12-step
    res_multistep/beta is a style-transfer option only: h3_style(mode="pika12").)"""
    if mystic:
        extra = ("mystic", mystic)
    g = h3_r2v() if ref else h3()
    task = "ref2va" if ref else "fl2va"
    g["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": ["unet", 0], "lora_name": f"pika_h3_flex_{task}_comfy_bf16.safetensors", "strength_model": 1.0}}
    model = ["lora", 0]
    if extra and extra[1]:
        title, files = H3_EXTRA_LORAS[extra[0]]
        g["mystic"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": files[task], "strength_model": extra[1]},
            "title": f"{title} LoRA (on top of Pika)"}
        model = ["mystic", 0]
    g["sel"]["inputs"]["sampler_name"] = "lcm"
    g["sched"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": PIKA_SIGMAS}}
    g["guider"]["inputs"]["model"] = model
    g["save"]["inputs"]["filename_prefix"] = f"video/v100_pika_{task}"
    return g


# TenStrip/10Eros-Max v1.0 ref2va_orthfix: NSFW finetune of H3 with an 8-step turbo baked in = stock ref2va with other
# MLPs. Own fp8 of the bf16 file (to_fp8_scaled.py, then eros-restore-islands.py for the stock fp32 tensors); the
# repo's small files are int8/w4a8, unusable on sm_70. Every non-fp8 value still rounds to the author's. One file drives both text/frames and references.
H3_EROS_UNET = "10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_fp8_scaled.safetensors"


def eros(ref=False, steps=8):
    """10Eros-Max: lcm/simple 8 steps, CFG 1, shift 12 video / 3 audio (author's and LokkenJP's settings), no Pika and
    no extra LoRAs (author: normal full-rank H3 LoRAs degrade it). Dense attention: VSA/SLA kernels need sm_80."""
    g = h3_r2v() if ref else h3()
    g["unet"]["inputs"]["unet_name"] = H3_EROS_UNET
    g["shift"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {
        "model": ["unet", 0], "shift_video": 12.0, "shift_audio": 3.0}}
    g["sel"]["inputs"]["sampler_name"] = "lcm"
    g["sched"]["inputs"].update(model=["shift", 0], steps=steps)
    g["guider"]["inputs"]["model"] = ["shift", 0]
    g["save"]["inputs"]["filename_prefix"] = f"video/v100_eros_{'ref2va' if ref else 'fl2va'}"
    return g


# Ashmotv/H3-Style-Transfer-LoRA (tested 2026-12-04, outputs/h3-style-2026-12-04/index.html):
# Style_transfer_merge_latetame2.safetensors (single-file rank-20 lossless merge of DS-1080 + v1.1-1600,
# DS 1.0/v1.1 0.5 in blocks 0-16, DS 0.6/v1.1 0.9 in blocks 17-49). Trained on H3 Ref2VA only.
# 0 skipped keys, 0 NaNs under v100_fp16. On V100 32 GB (5 s 864x480): Pika 6-step ~2m12s, Pika 12-step
# (res_multistep/beta) ~4m03s, Base 28-step (res_multistep/beta, sidebar only) ~8m54s. 1-frame stills (1152x768):
# Pika 6-step ~33 s, Pika 12-step ~45 s, Base 28-step ~81 s.
H3_STYLE_LORA = "Style_transfer_merge_latetame2.safetensors"
H3_STYLE_DEFAULT_PROMPT = (
    "A medium wide shot captures a red lighthouse on a rocky coast at dusk, ocean waves crashing against "
    "the cliff below and warm light beaming from the lantern room. Seagulls circle in the sky. The camera "
    "slowly orbits the lighthouse. Audio: crashing ocean waves, coastal wind, distant seagulls."
)


def h3_style_prompt(prompt, tag="<Picture 1>"):
    """Wrap a plain content prompt in the H3 Style Transfer LoRA trigger & shot caption format unless the
    user already included the trigger word."""
    if "Styl3_transf3r" in prompt:
        return prompt
    return (f"Styl3_transf3r, Use {tag} as the exact style reference.\n"
            f"integrated_multimodal_description: [Shot 1] {prompt.strip()}")


def h3_style(mode="pika6", still=False, prompt=None, width=864, height=480, length=124, extra=None):
    """MiniMax H3 Ref2VA + Ashmotv Style Transfer LoRA (latetame2 merge @ 1.0).
    mode: 'pika6' (Pika Ref2VA + lcm/PIKA_SIGMAS, 6 steps), 'pika12' (Pika Ref2VA + res_multistep/beta, 12 steps),
    or 'base28' (no Pika, res_multistep/beta, 28 steps — ComfyUI sidebar only).
    still=True renders 1 frame via h3_single_frame (PrimitiveInt(1) -> length)."""
    g = h3_r2v()
    g["img1"]["title"] = "Style reference <Picture 1>"
    g["cond"]["inputs"].update(
        prompt=prompt or h3_style_prompt(H3_STYLE_DEFAULT_PROMPT),
        width=width, height=height,
    )
    model = ["unet", 0]
    if mode in ("pika6", "pika12"):
        g["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": "pika_h3_flex_ref2va_comfy_bf16.safetensors", "strength_model": 1.0}}
        model = ["lora", 0]
    g["lora_style"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": model, "lora_name": H3_STYLE_LORA, "strength_model": 1.0},
        "title": "H3 Style Transfer LoRA (latetame2)"}
    model = ["lora_style", 0]
    if extra and extra[1]:
        title, files = H3_EXTRA_LORAS[extra[0]]
        g["mystic"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": files["ref2va"], "strength_model": extra[1]},
            "title": f"{title} LoRA (on top of Style Transfer)"}
        model = ["mystic", 0]
    if mode == "pika6":
        g["sel"]["inputs"]["sampler_name"] = "lcm"
        g["sched"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": PIKA_SIGMAS}}
    else:
        steps = 12 if mode == "pika12" else 28
        g["sel"]["inputs"]["sampler_name"] = "res_multistep"
        g["sched"] = {"class_type": "BasicScheduler", "inputs": {
            "model": model, "scheduler": "beta", "steps": steps, "denoise": 1.0}}
    g["guider"]["inputs"]["model"] = model
    if still:
        for k in ("adecode", "video", "save"):
            del g[k]
        g["len"] = {"class_type": "PrimitiveInt", "inputs": {"value": 1}, "title": "length = 1 frame (keep at 1)"}
        g["cond"]["inputs"]["length"] = ["len", 0]
        g["frame"] = {"class_type": "ImageFromBatch", "inputs": {"image": ["decode", 0], "batch_index": 0, "length": 1}}
        g["save"] = {"class_type": "SaveImage", "inputs": {
            "images": ["frame", 0], "filename_prefix": f"v100_h3_style_{mode}"}}
    else:
        g["cond"]["inputs"]["length"] = length
        g["save"]["inputs"]["filename_prefix"] = f"video/v100_h3_style_{mode}"
    return g


H3IMG_EDIT_PROMPT = ("Relight the scene as a clear snowy winter night: snow on the cobblestones and window ledge, soft "
                     "snowflakes falling. Keep the shop, the sign, the cat and the camera angle.")
H3IMG_PIXELS = 2 * 1024 * 1024  # edits render at ~2 MP in the first picture's aspect (tested 2026-10-31)
H3IMG_HIRES_PIXELS = 3 * 1024 * 1024
_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6}


def h3img_size(w, h, pixels=H3IMG_PIXELS):
    """Canvas for an H3 still: the picture's aspect at ~pixels, sides on the 32 px grid."""
    s = (pixels / (w * h)) ** 0.5
    return max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)


def h3img_prompt(prompt, task=True):
    """H3 knows pictures as <Picture N>: "the first image" (the Qwen wording the bot teaches) becomes <Picture 1>,
    a prompt that names no picture is about <Picture 1>, and the "Task:" opener keeps the scene's framing (without it
    a 20-step sign-text edit re-imagined the whole shop). task=False leaves the opener out (MiniMax-H3-Image was
    tested without it)."""
    prompt = re.sub(rf"\bthe ({'|'.join(_ORDINAL)}) (image|picture|photo)\b",
                    lambda m: f"<Picture {_ORDINAL[m[1].lower()]}>", prompt, flags=re.I)
    # "image 2" / "picture 2" (bot job #353 wrote it that way), but not the inside of a <Picture 2> tag
    prompt = re.sub(r"(?<!<)\b(?:image|picture|photo|pic) ([1-9])\b", r"<Picture \1>", prompt, flags=re.I)
    if "<Picture" not in prompt:
        prompt = "Edit <Picture 1>. " + prompt
    if task and not prompt.startswith("Task:"):
        prompt = "Task: Reference-guided generation. " + prompt
    return prompt


H3IMG_CHROMA_LORA = "chroma-h3-comfyui.safetensors"


def h3img(edit=1, fast=True, prompt=None, width=1440, height=1440, chroma=0.0):
    """MiniMax H3 as a picture editor, tested 2026-10-31 (OPTIMIZATIONS.md): ONE frame of reference-to-video on the
    fl2va model. Needs the h3_single_frame custom node (Civitai "H3 Image: edit + inpaint" zip): without it ComfyUI
    snaps length 1 back to 5 frames. length comes from a PrimitiveInt link because a literal 1 fails the node's
    min=5 check. fast: Pika fl2va LoRA, lcm + Pika's 6 sigmas (~67 s at 2 MP); else 20 steps euler/simple without a
    LoRA (~135 s). CFG 1. edit=N wires N pictures (img1..imgN = <Picture 1>..). SOL VAE (the Mamad8 t1 image VAE was
    rejected 2026-10-31 for a checkerboard; H3-Image's and LynnReal's decoders were compared 2026-11-11 and not kept).
    Times above are from the 5-frame era; one frame is ~17-19% faster.
    width/height: the canvas, h3img_size() of the first picture. chroma: strength of lodestones'
    chroma-h3 stills LoRA, chained after Pika (tested 2026-11-01 at 1.0: anthro/illustrated look, reads prompts
    better, no extra time; with references it barely changes the picture). Only tested on top of Pika."""
    g = h3()
    for k in ("adecode", "video", "cond", "save"):
        del g[k]
    g["len"] = {"class_type": "PrimitiveInt", "inputs": {"value": 1}, "title": "length = 1 frame (keep at 1)"}
    g["cond"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "clip": ["clip", 0], "vae": ["vae", 0], "audio_vae": ["avae", 0], "prompt": prompt or H3IMG_EDIT_PROMPT,
        "width": width, "height": height, "length": ["len", 0], "ref_image_size": "match"},
        "title": "Edit prompt (<Picture N>) + canvas (~2 MP in the first picture's aspect)"}
    for i in range(1, edit + 1):
        g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": "v100_ref_bookshop.png"},
                        "title": f"<Picture {i}>"}
        g["cond"]["inputs"][f"ref_images.ref_image_{i - 1}"] = [f"img{i}", 0]
    if fast:
        g["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["unet", 0], "lora_name": "pika_h3_flex_fl2va_comfy_bf16.safetensors", "strength_model": 1.0}}
        g["sel"]["inputs"]["sampler_name"] = "lcm"
        g["sched"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": PIKA_SIGMAS}}
        g["guider"]["inputs"]["model"] = ["lora", 0]
        if chroma:
            g["chroma"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": ["lora", 0], "lora_name": H3IMG_CHROMA_LORA, "strength_model": chroma},
                "title": "chroma-h3 stills LoRA (on top of Pika)"}
            g["guider"]["inputs"]["model"] = ["chroma", 0]
    else:
        g["sel"]["inputs"]["sampler_name"] = "euler"
    # SOL decodes (user's call 2026-11-11: the H3-Image VAE decoder was live 02:49-03:09 UTC, then everything but the
    # H3 · Image model went back to SOL; see OPTIMIZATIONS.md). One frame since the h3_single_frame fix
    g["frame"] = {"class_type": "ImageFromBatch", "inputs": {"image": ["decode", 0], "batch_index": 0, "length": 1}}
    g["save"] = {"class_type": "SaveImage", "inputs": {"images": ["frame", 0], "filename_prefix": "v100_h3img_edit"}}
    return g


# Official MiniMax-H3-Image (2026-11-10; ComfyUI >= v0.45): H3 without audio, PDD-distilled to 6 steps, no CFG, own 2D
# image VAE, same Qwen3-VL-32B text encoder. Comfy-Org's bf16 file converted with to_fp8_scaled.py (fl2va layer list,
# the int8 attention tags dropped so v100_fp16's FlashAttention-V100 runs). Tested (outputs/h3image-2026-11-10): text
# to image 2 MP 15 s, 4 MP 26 s, 8 MP 54 s, 16 MP 125 s; edits 2 MP ~40 s, 4 MP ~70 s, 8 MP ~110 s, 16 MP ~200 s.
H3IMAGE_UNET = "minimax_h3_image_pruned_fp8_scaled.safetensors"
H3IMAGE_VAE = "minimax_h3_image_vae_fp16.safetensors"
H3IMAGE_T2I_PROMPT = ("A cozy bookshop on a rainy evening, warm lamplight spilling through a fogged front window onto "
                      "the wet cobblestones. A wooden sign above the door reads \"THE QUIET PAGE\" in hand-painted gold "
                      "letters. A tabby cat sleeps on a stack of books in the window.")


H3IMAGE_SIGMA_SHIFT = 1.75


def h3image(edit=0, prompt=None, width=1440, height=1440, ref_mp=2.0, sigma_shift=H3IMAGE_SIGMA_SHIFT):
    """MiniMax-H3-Image: text to image (edit=0) or an edit of edit=N pictures (img1..imgN = <Picture 1>..). The
    official templates' sampling: euler/simple 6 steps (the model maps them onto its PDD sigma grid), CFG 1, no
    negative. For pure T2I (edit=0), H3ImageSigmaFix (Alex240z/H3-ImageSigmaFix, shift=1.75, lock_pdd_heads=True) is
    applied by default since 2026-11-29 to remove late-step high-frequency crustiness (pass sigma_shift=None for stock).
    width/height: the canvas (h3img_size() of the shape, or of <Picture 1> for edits). As in the official
    edit template, <Picture 1> is first scaled to ref_mp megapixels (lanczos, 32 px grid; the model "doesn't work well
    in low resolution": 1 MP sources gave weak edits). No prompt enhancer (the edit template's Qwen3.5-9B one)."""
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": H3IMAGE_UNET, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": H3IMAGE_VAE}},
        "cond": {"class_type": "MiniMaxH3ImageConditioning", "inputs": {
            "clip": ["clip", 0], "vae": ["vae", 0], "prompt": prompt or ("Edit <Picture 1>. " + H3IMG_EDIT_PROMPT
                                                                         if edit else H3IMAGE_T2I_PROMPT),
            "width": width, "height": height},
            "title": "Prompt (<Picture N> for edits) + canvas (2 MP; 4-16 MP for more detail)"},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
        "sel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "sched": {"class_type": "BasicScheduler", "inputs": {
            "model": ["unet", 0], "scheduler": "simple", "steps": 6, "denoise": 1.0}},
        "guider": {"class_type": "BasicGuider", "inputs": {"model": ["unet", 0], "conditioning": ["cond", 0]}},
        "sample": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sel", 0], "sigmas": ["sched", 0],
            "latent_image": ["cond", 1]}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0],
                                                        "filename_prefix": "v100_h3image_edit" if edit else "v100_h3image"}},
    }
    if not edit and sigma_shift is not None:
        g["sigmafix"] = {"class_type": "H3ImageSigmaFix", "inputs": {
            "model": ["unet", 0], "shift": float(sigma_shift), "lock_pdd_heads": True},
            "title": "H3-Image Sigma Fix (T2I de-crusting, shift 1.75)"}
        g["sched"]["inputs"]["model"] = ["sigmafix", 0]
        g["guider"]["inputs"]["model"] = ["sigmafix", 0]
    for i in range(1, edit + 1):
        g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": "v100_ref_bookshop.png"},
                        "title": f"<Picture {i}>"}
        g["cond"]["inputs"][f"images.image_{i}"] = [f"img{i}", 0]
    if edit:
        g["img1_scale"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {
            "image": ["img1", 0], "upscale_method": "lanczos", "megapixels": float(ref_mp), "resolution_steps": 32},
            "title": "<Picture 1> to the output's megapixels (official edit template)"}
        g["cond"]["inputs"]["images.image_1"] = ["img1_scale", 0]
    return g


# Ideogram 4.6 (2026-12-09; ComfyUI >= 56af7a596): 9.3B single-stream DiT on Qwen3-VL-8B features + the full Flux.2
# VAE. Official bf16 converted with to_fp8_scaled.py (Comfy-Org ideogram4_fp8_scaled layer list), encoder fp8 with
# Comfy-Org's qwen3vl_8b_fp8_scaled layout (setup/get-ideogram46.sh, IDEOGRAM-4.6.md). fp16 compute matches fp32
# (42.4 dB). Tested on the 16 GB card (DiT and encoder swap in and out): 1 MP 21 s, 2 MP 41 s, 4 MP 108 s; edit 1 MP
# ~28 s (attention on the D256 FlashAttention-V100 build since 2026-12-09; SDPA: 25 / 51 / 157 / 32 s). Magic Prompt
# (LoRA on the encoder writes Ideogram's JSON caption; text to image = two generations) ran at ~5.7 tokens/s in
# ComfyUI (~3 min); since 2026-12-09 it runs on llama.cpp (Ideogram46MagicPromptFast, ~97 tokens/s, ~15 s).
IDEO_UNET = "ideogram_4.6_fp8_scaled.safetensors"
# nvfp4 since 2026-12-11 (user's call): the same stock Qwen3-VL-8B as fp8_scaled, same speed, exact text, seed-level
# drift (IDEOGRAM-4.6.md); shared with Qwen-Image 2.1. The fp8_scaled copy is archived in /mnt/hdd/models/text_encoders.
IDEO_TE = "qwen3vl_8b_nvfp4.safetensors"
IDEO_VAE = "flux2-vae.safetensors"
IDEO_MAGIC_LORA = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
IDEO_EDIT_PROMPT = "Turn the scene into a snowy winter evening, keep the shop, its sign and the cat."


def ideogram46(edit=0, magic=False, prompt=None, width=1024, height=1536, steps=12):
    """Ideogram 4.6, as the official templates (ComfyUI PR #18322, workflow_templates PR #1562): euler, BasicGuider
    (no CFG), Ideogram4Scheduler 12 steps mu 1.25 std 2.25 alpha 0.25 (its resolution term follows the output size).
    edit=N: pictures img1..imgN, each "stretch to multiple" 32 (lanczos) at their own size -> ReferenceMultiLatent
    (keep resolution); the output takes the first picture's size, and Ideogram46Snapback copies back what didn't
    change. magic: the Magic Prompt LoRA (on the encoder only) rewrites the prompt / instruction (seeing the pictures
    in edits), and the encoder without the LoRA encodes the result."""
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": IDEO_UNET, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": IDEO_TE, "type": "ideogram4", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": IDEO_VAE}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt or (
            IDEO_EDIT_PROMPT if edit else H3IMAGE_T2I_PROMPT)}, "title": "Prompt (edits: say what to change)"},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
        "sel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "sched": {"class_type": "Ideogram4Scheduler", "inputs": {
            "steps": steps, "width": width, "height": height, "mu": 1.25, "std": 2.25, "alpha": 0.25}},
        "guider": {"class_type": "BasicGuider", "inputs": {"model": ["unet", 0], "conditioning": ["pos", 0]}},
        "sample": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sel", 0], "sigmas": ["sched", 0],
            "latent_image": ["latent", 0]}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {
            "images": ["decode", 0], "filename_prefix": "v100_ideogram46_edit" if edit else "v100_ideogram46"}},
    }
    if magic:
        # custom node setup/ideogram_magic_fast on a per-job llama-server. Since 2026-12-12 its default backend
        # "qwen3vl" is our enhancer on an abliterated Qwen3-VL-8B (prompt_enhancer.py; Gemma-4-E4B on 2026-12-11):
        # illustration unless the prompt names a medium, explicit words kept, clothed unless nudity is asked;
        # ~10.5 s per text-to-image caption. Input backend "qwen-magic" = the official LoRA merged into a
        # Q4_K_M GGUF (2026-12-09, ~15 s, now on the HDD); ComfyUI's Ideogram46MagicPrompt + LoraLoader
        # (IDEO_MAGIC_LORA) did that at ~5.7 tokens/s
        g["magic"] = {"class_type": "Ideogram46MagicPromptFast", "inputs": {
            "prompt": g["pos"]["inputs"]["text"], "seed": 0, "max_length": 8192,
            "temperature": 0.7, "top_k": 20, "top_p": 0.8}, "title": "Magic Prompt (Qwen3-VL)"}
        g["pos"]["inputs"]["text"] = ["magic", 0]
        g["pos"].pop("title")
    if not edit:
        g["latent"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height,
                                                                           "batch_size": 1}, "title": "Size (1-4 MP)"}
        if magic:
            g["magic"]["inputs"].update(width=width, height=height)
        return g
    for i in range(1, edit + 1):
        g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": "v100_ref_bookshop.png"},
                        "title": f"Picture {i}" + (" (the one edited; output takes its size)" if i == 1 else "")}
        g[f"img{i}_fit"] = {"class_type": "ResizeImageMaskNode", "inputs": {
            "input": [f"img{i}", 0], "resize_type": "stretch to multiple", "resize_type.multiple": 32,
            "scale_method": "lanczos"}}
    g["ref"] = {"class_type": "ReferenceMultiLatent", "inputs": {
        "positive": ["pos", 0], "resolution": "keep resolution", "vae": ["vae", 0],
        **{f"images.image{i}": [f"img{i}_fit", 0] for i in range(1, edit + 1)}}}
    if magic:
        g["magic"]["inputs"].update({f"images.image{i}": [f"img{i}_fit", 0] for i in range(1, edit + 1)})
    g["size"] = {"class_type": "GetImageSize", "inputs": {"image": ["img1_fit", 0]}}
    g["sched"]["inputs"].update(width=["size", 0], height=["size", 1])
    g["guider"]["inputs"]["conditioning"] = ["ref", 0]
    g["sample"]["inputs"]["latent_image"] = ["ref", 2]
    g["snap"] = {"class_type": "Ideogram46Snapback", "inputs": {
        "image": ["decode", 0], "reference": ["img1_fit", 0], "change_threshold": 15.0, "blur": 8.0, "feather": 60.0,
        "shade_match": True}, "title": "Snapback: keep unedited areas from Picture 1"}
    g["save"]["inputs"]["images"] = ["snap", 0]
    return g


# Qwen-Image 2.1 Turbo template schedule (image_qwen_image_2_1_turbo_t2i / _turbo_image_edit), euler, CFG 1
QI21_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"
QI21_UNET = "redqw21_unlocked_v2_fp8.safetensors"
QI21_BASE = "qwen_image_2.1_fp8_scaled.safetensors"  # official base, setup/to_fp8_scaled.py + comfy_quant_template.py
# NoctQ Uncensored Realism v4.0 (Civitai finetune of the base, user's file, 2026-11-01): plain fp8 cast (no scales,
# upcast at load), fused gate_up MLP like the base. Author's workflow: 25 steps, CFG 3, euler/simple + a negative
QI21_NOCTQ = "noctQUncensoredRealismBuiltOn_v40Base_fp8.safetensors"
QI21_NOCTQ_NEG = ("artifacts, gpt-image, washed-out colors, low quality, low resolution, AI slop, deviantart, sloppy "
                  "lines, rough sketch, blurry, indistinct, missing fingers, badly drawn hands, wrong number of fingers")
# the turbo LoRA addresses the fused MLP (gate_up): fine on the base, but redqw21 stores it unfused, so it needs the
# split copy from split_gate_up_lora.py
QI21_TURBO_LORA = {QI21_UNET: "qwen_image_2.1_turbo_lora_split_bf16.safetensors",
                   QI21_BASE: "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors",
                   QI21_NOCTQ: "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"}
# ChatR Labs Omni (user's call 2026-12-05, tested in setup/qi21-omni-test.py, outputs/loras-2026-12-05): their merged
# step-90,000 model (huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized, FP8-comfy = per-tensor scaled
# fp8 like QI21_BASE, fused gate_up) with their own 8-step Turbo LoRA (Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1,
# rank 64, DMD on the Omni merge). The official turbo breaks on it ("a dragon" became a person), so qwen21() always
# uses the ChatR turbo on ChatR's schedule there, with no upsampler and no 25-step mode. The step-32,000 Omni LoRA
# (chatrlabs-omni-lora-v0.1-bf16) is kept on the server but not used by the bot.
QI21_OMNI = "qwen-image-2.1-step90000-FP8-comfy.safetensors"
QI21_OWN_TURBO = {QI21_OMNI: "chatrlabs-omni-turbo-8step-fp32.safetensors"}


def qi21_chatr_sigmas(w=1024, h=1024, steps=8):
    """ChatR's turbo schedule: diffusers QwenImage21Pipeline's default (@80c7ed26: linspace(1, 1/N, N), mu from the
    output's latent token count W/16 * H/16, Qwen/Qwen-Image-2.1 scheduler config: base/max_image_seq_len 256/8192,
    base/max_shift 0.5/0.9, exponential time shift) with shift_terminal=None, then 0. 1 MP: 1.0, 0.933, 0.857, ..."""
    seq = (w // 16) * (h // 16)
    mu = 0.5 + (0.9 - 0.5) * (seq - 256) / (8192 - 256)
    ts = [1.0 - i * (1.0 - 1.0 / steps) / (steps - 1) for i in range(steps)]
    return ", ".join(f"{math.exp(mu) / (math.exp(mu) + (1 / t - 1)):.6f}" for t in ts) + ", 0.0"
# Extra style LoRAs chained after the few-step LoRAs (key -> (title, file per unet)); fused-MLP files need the split
# copy on redqw21, like the turbo LoRA. Furry Enhancer Qwen2.1 V1.5: the user's file (2026-11-07), a merge of
# anime2real + FurryEnhancerQwen2.1V1 + anime2rV3 (rank 272 fp16, fused gate_up).
QI21_EXTRA_LORAS = {
    "furry": ("Furry Enhancer V1.5", {QI21_UNET: "qwen21_furry_enhancer_v1.5_split.safetensors",
                                      QI21_BASE: "qwen21_furry_enhancer_v1.5.safetensors",
                                      QI21_NOCTQ: "qwen21_furry_enhancer_v1.5.safetensors"}),
}
# few-step presets besides "turbo": (LoRA, ManualSigmas). Pruna stores the MLP split, so it fits either model; its
# sigmas are from the file's metadata (don't mix with its v0.1 schedules). lightx2v Lightning 4-step was tested and
# deleted 2026-10-31 (garbled text, faces drifted); its post-shift sigmas were 1.0, 0.857, 0.667, 0.4, 0. Plain
# Pruna 6-step ("pruna6", same sigmas) was deleted 2026-11-01 with its sidebar workflows (user prefers turbo).
QI21_FAST = {
    # Pruna 6-step with Qwen's prompt enhancer distilled in (meant for short text-to-image prompts); the bot only
    # uses it stacked on turbo ("turbo+upN", below)
    "pruna6up": ("p_q_image_2.1_6_steps_upsampled_v0.2_comfyui_bf16.safetensors",
                 "1.0, 0.961054, 0.918949, 0.769302, 0.545554, 0.222292, 0"),
}
# default (bot, all sizes): official turbo 8-step again since 2026-11-01. Pruna 6-step was the default 2026-10-31
# (12-21% faster), but in the LoRA matrix (setup/qi21-lora-matrix.py) the user preferred turbo on every image:
# both Pruna LoRAs look noisier.
QI21_DEFAULT_FAST = "turbo"
# "turbo+upN": turbo plus the Pruna upsampled LoRA stacked at strength N (e.g. "turbo+up0.4"), on turbo's sigmas,
# to borrow the upsampler's prompt enhancement for short prompts
QI21_UP_LORA = QI21_FAST["pruna6up"][0]
# Prompt routing (bot and tests), tested 2026-10-31. Short text-to-image prompts get QI21_SHORT_FAST: the
# prompt-upsampler fixed "a dragon" coming out as an eagle and enriched 6-15 word prompts, but drifted on a detailed
# poster prompt. The default preset is kept for: edits (it preserves the input picture), quotes or lettering words
# (the upsampler invented fake text on a logo), and transparency requests (it made a "cartoon sticker" photoreal).
# Asking for transparency adds the wording that makes Qwen 2.1 write alpha (the VAE is RGBA). Words are counted on
# the user's own prompt.
# Since 2026-11-01 (user's call after qi21-stack-test.py): turbo + the upsampler at 0.5, only for prompts under
# 6 words (was "pruna6up" at 15 words or fewer)
QI21_SHORT_FAST = "turbo+up0.5"
QI21_SHORT_WORDS = 5
QI21_LITERAL = re.compile(r"[\"“”]|\b(logo|text|says|reads|written|lettering|label|sign|poster|title|caption)\b", re.I)
QI21_RGBA_ASK = re.compile(r"\b(transparent|transparency|no background|without (a )?background|sticker|cut[- ]?out|"
                           r"png)\b", re.I)
# edits: also "remove / delete / erase / get rid of the background" (Comfy's background-removal template)
QI21_RGBA_EDIT = re.compile(r"\b(transparent|transparency|no background|without (a )?background|cut[- ]?out|png)\b|"
                            r"\b(remove|delete|erase|get rid of|drop|lose)\b.{0,30}\bbackground\b", re.I)


def qwen21_route(prompt, edit=False):
    """-> (prompt for the model, few-step preset, [notes for the user])"""
    notes, fast = [], QI21_DEFAULT_FAST
    if edit:
        if QI21_RGBA_EDIT.search(prompt):
            prompt = prompt.rstrip(". ") + ". Output a PNG image with a transparent background."
            notes.append("made with a transparent background")
        return prompt, fast, notes
    rgba = bool(QI21_RGBA_ASK.search(prompt))
    if (len(prompt.split()) <= QI21_SHORT_WORDS and not rgba and not QI21_LITERAL.search(prompt)
            and QI21_SHORT_FAST != fast):
        fast = QI21_SHORT_FAST
        notes.append("short prompt, so it was auto-enhanced (a more detailed prompt gives you full control)")
    if rgba:
        prompt = ("This is an RGBA image with transparency. " + prompt.rstrip(". ") +
                  ". The image has alpha channel and the background is transparent.")
        notes.append("made with a transparent background")
    return prompt, fast, notes


QI21_PROMPT = ("A cozy bookshop on a rainy evening, warm lamplight spilling through a fogged front window onto the "
               "wet cobblestone street. A tabby cat sleeps on a stack of old books in the display, and a hand-painted "
               "sign above the door reads \"MOSS & PAGES\". Cinematic photograph, shallow depth of field.")
QI21_EDIT_PROMPT = ("Relight the scene as a clear snowy winter night: snow on the cobblestones and window ledge, "
                    "soft snowflakes falling. Keep the shop, the sign, the cat and the camera angle.")


def qwen21(unet=QI21_UNET, edit=0, turbo=True, prompt=None, fast=QI21_DEFAULT_FAST, cfg=1.0, negative="",
           extra=None):
    """Qwen-Image 2.1 (redqw21 finetune or base), tested 2026-10-31: fp16 via v100_fp16, NVFP4 text encoder,
    texture-fix VAE. turbo: a few-step LoRA + its ManualSigmas, picked by fast: "turbo" (default, official 8-step;
    redqw21 needs the split copy, see QI21_TURBO_LORA), "turbo+upN" (turbo + the upsampled LoRA at strength N),
    or "pruna6up"; else the 25-step template
    (KSampler euler/simple). CFG 1 either way, so the negative prompt does nothing (cfg/negative only change the
    25-step graph: NoctQ's author runs it at CFG 3 with QI21_NOCTQ_NEG). edit=N wires N reference
    images (img1..imgN, "the first image", "the second image"... in the prompt); the output takes the first
    reference's aspect at ~1 MP, from TextEncodeQwenImage21's latent. Models in QI21_OWN_TURBO (ChatR Omni) always
    take their own turbo LoRA on qi21_chatr_sigmas() for 1 MP, whatever fast/turbo say (callers that render another
    size reset g["sigmas"] with qi21_chatr_sigmas(w, h))."""
    if unet in QI21_OWN_TURBO:
        turbo, fast = True, "turbo"
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen3vl_8b_nvfp4.safetensors", "type": "qwen_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "texture_fix_vae_for_qwen_image_2.1_bf16.safetensors"}},
        "cond": {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": ["clip", 0], "prompt": prompt or (QI21_EDIT_PROMPT if edit else QI21_PROMPT),
            "negative_prompt": "" if turbo else negative, "resolution": 1024},
            "title": "Prompt (+ reference images; resolution = their size)" if edit else "Prompt"},
    }
    model = ["unet", 0]
    up = float(fast[len("turbo+up"):]) if fast.startswith("turbo+up") else 0
    lora, sigmas = (QI21_TURBO_LORA.get(unet, QI21_TURBO_LORA[QI21_UNET]), QI21_SIGMAS) \
        if fast == "turbo" or up else QI21_FAST[fast]
    if unet in QI21_OWN_TURBO:
        lora, sigmas = QI21_OWN_TURBO[unet], qi21_chatr_sigmas()
    if turbo:
        g["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": lora, "strength_model": 1.0}}
        model = ["lora", 0]
        if up:
            g["lora_up"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
                "model": model, "lora_name": QI21_UP_LORA, "strength_model": up}}
            model = ["lora_up", 0]
    if extra and extra[1]:  # (QI21_EXTRA_LORAS key, strength)
        title, files = QI21_EXTRA_LORAS[extra[0]]
        g["lora_x"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": files.get(unet, files[QI21_BASE]), "strength_model": extra[1]},
            "title": f"{title} LoRA"}
        model = ["lora_x", 0]
    g["cache"] = {"class_type": "QwenImage21Cache", "inputs": {"model": model, "device": "auto", "dtype": "default"}}
    if edit:
        g["cond"]["inputs"]["vae"] = ["vae", 0]
        for i in range(1, edit + 1):
            g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": "v100_ref_bookshop.png"},
                            "title": f"Reference {i}"}
            g["cond"]["inputs"][f"images.image_{i}"] = [f"img{i}", 0]
        latent = ["cond", 2]
    else:
        g["latent"] = {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}}
        latent = ["latent", 0]
    if turbo:
        g["sigmas"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": sigmas}}
        g["sel"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        g["noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}}
        g["guider"] = {"class_type": "CFGGuider", "inputs": {
            "model": ["cache", 0], "positive": ["cond", 0], "negative": ["cond", 1], "cfg": 1.0}}
        g["sampler"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sel", 0], "sigmas": ["sigmas", 0],
            "latent_image": latent}}
    else:
        g["sampler"] = {"class_type": "KSampler", "inputs": {
            "model": ["cache", 0], "positive": ["cond", 0], "negative": ["cond", 1], "latent_image": latent,
            "seed": 0, "steps": 25, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    g["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["vae", 0]}}
    g["save"] = {"class_type": "SaveImage", "inputs": {"images": ["decode", 0],
                                                        "filename_prefix": "v100_qi21_edit" if edit else "v100_qi21"}}
    return g


YUE2_CKPT = "yue2_3b_fp16.safetensors"
YUE2_SHEETSAGE = "sheetsage2_fp16.safetensors"
YUE2_STYLE = (
    "English, upbeat indie pop, warm female vocal, bright electric guitars, "
    "punchy drums, melodic bass, 118 BPM, clear diction, polished modern production"
)
YUE2_COVER_STYLE = (
    "English, acoustic folk ballad, warm male vocal, fingerpicked acoustic guitar, "
    "soft cello, intimate studio sound"
)
YUE2_LYRICS = (
    "[Verse]\nMorning light across the window\nCity waking down below\n"
    "I can hear the streets are calling\nFeels like somewhere we should go\n\n"
    "[Chorus]\nRun with me into the sunlight\nLeave the shadows far behind\n"
    "We don't need to know tomorrow\nTonight the whole world feels alive"
)


# YuE2 sampling since 2026-12-10 (user's call after an A/B): the YuE2-RS-FTW-4.6B card's preset (INTEGRATION.md 5),
# run on the 3B. ComfyUI has one guidance for style + lyrics (card: 2.4 music / 1.6 lyrics -> 2.0), and no
# Adams-Bashforth 2 (-> dpmpp_2m, also one model call a step). Was m-a-p's: ABC 0.7/0.9/30 max 8192, music 1.0/rep
# 1.2, no guidance (1.01 direct), 32 steps dpm_2 (two calls a step). setup/yue2-test.py --card = these numbers.
YUE2_ABC = {"max_abc_tokens": 6144, "temperature": 0.98, "top_p": 0.95, "top_k": 50,
            "repetition_penalty": 1.005, "penalty_window": 100}
YUE2_MUSIC = {"temperature": 0.92, "top_p": 0.95, "top_k": 100, "repetition_penalty": 1.3, "cfg_scale": 2.0}
YUE2_STEPS, YUE2_SAMPLER = 48, "dpmpp_2m"


def yue2(style=None, lyrics=None, plan="full", max_duration=120.0, cover=None, audio_format="flac"):
    """YuE2-3B full-song music generation (fp16 via v100_fp16, 16 GB V100, ~8.4-9.6 GB VRAM; card preset, 45 s song
    ~59 s direct / ~77-94 s full ABC, tested 2026-12-10). plan: 'full' (melody+chords ABC), 'melody' (melody-only
    ABC, best for covers), or 'off' (direct, skips ABC). cover: ComfyUI input audio name for SheetSage2 transcription."""
    style = YUE2_COVER_STYLE if (style is None and cover) else (YUE2_STYLE if style is None else style)
    lyrics = YUE2_LYRICS if lyrics is None else lyrics
    g = {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": YUE2_CKPT}},
    }
    if cover:
        mode = "full" if plan == "full" else "melody"
        g["ae"] = {"class_type": "AudioEncoderLoader", "inputs": {"audio_encoder_name": YUE2_SHEETSAGE}}
        g["ref_audio"] = {"class_type": "LoadAudio", "inputs": {"audio": cover}, "title": "Reference song"}
        g["abc"] = {"class_type": "SheetSage2AudioToABC", "inputs": {
            "audio_encoder": ["ae", 0], "audio": ["ref_audio", 0], "mode": mode},
            "title": "Transcribe song to ABC"}
        abc_in, music_mode = ["abc", 0], mode
    elif plan != "off":
        g["abc"] = {"class_type": "YuE2GenerateABC", "inputs": {
            "clip": ["ckpt", 1], "style": style, "lyrics": lyrics, "seed": 0, "mode": plan, **YUE2_ABC},
            "title": "Plan ABC score"}
        abc_in, music_mode = ["abc", 0], plan
    else:
        abc_in, music_mode = "", "full"
    g["music"] = {"class_type": "YuE2GenerateMusic", "inputs": {
        "clip": ["ckpt", 1], "style": style, "lyrics": lyrics, "abc": abc_in, "seed": 0, "mode": music_mode,
        "max_duration": float(max_duration), **YUE2_MUSIC},
        "title": "Generate music conditioning"}
    g["neg"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["music", 0]}}
    g["latent"] = {"class_type": "EmptyYuE2LatentAudio", "inputs": {"seconds": ["music", 1], "batch_size": 1}}
    g["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": ["ckpt", 0], "positive": ["music", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": 0, "steps": YUE2_STEPS, "cfg": 1.0, "sampler_name": YUE2_SAMPLER, "scheduler": "sgm_uniform",
        "denoise": 1.0}}
    g["decode"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sampler", 0], "vae": ["ckpt", 2]}}
    prefix = "audio/v100_yue2_cover" if cover else "audio/v100_yue2"
    if audio_format == "mp3":
        g["save"] = {"class_type": "SaveAudioAdvanced", "inputs": {
            "audio": ["decode", 0], "filename_prefix": prefix, "format": "mp3", "format.quality": "V0"}}
    else:
        g["save"] = {"class_type": "SaveAudioAdvanced", "inputs": {
            "audio": ["decode", 0], "filename_prefix": prefix, "format": audio_format}}
    return g


WORKFLOWS = {
    "Krea2 Wulver - er_sde 8 steps": krea("Wulver_v0.5_fp8_e4m3fn.safetensors"),
    "Krea2 Wulver - hires 1.5x": krea("Wulver_v0.5_fp8_e4m3fn.safetensors", hires=True),
    "Krea2 Kroma - er_sde 8 steps": krea("kroma-v0.3.1-turbo-opd_fp8_scaled.safetensors"),
    "Krea2 Kroma - hires 1.5x": krea("kroma-v0.3.1-turbo-opd_fp8_scaled.safetensors", hires=True),
    "MOSS SFT - 4-step LoRA": moss("moss_image_sft_fp16.safetensors", "moss_image_sft_4step_v2.0.safetensors", 4),
    "MOSS SFT - 25-step template": moss("moss_image_sft_fp16.safetensors", template=True),
    "Kromoss - DMD2 8-step LoRA": moss("kromoss_fp16.safetensors", "kromoss_8step_dmd2_lora.safetensors", 8),
    "MOSS PornMaster - 4-step LoRA": moss("pornmaster_moss_mix_v2_fp16.safetensors",
                                          "moss_image_sft_4step_v2.0.safetensors", 4),
    "Anima - 30 steps": anima(),
    "Anima - 30 steps + hires 1.5x": anima(hires=True),
    "Anima - turbo 0.6 14 steps": anima(turbo=True),
    "Anima - turbo 0.6 14 steps + hires 1.5x": anima(turbo=True, hires=True),
    "Anima - SnapRef v2s style (30 steps)": anima_snapref("style"),
    "Anima - SnapRef v2s character only (30 steps)": anima_snapref("char", ref="v100_ref_oc.png"),
    "Qwen 2.1 redqw21 - turbo 8 steps": qwen21(fast="turbo"),
    "Qwen 2.1 redqw21 - 25 steps": qwen21(turbo=False),
    "Qwen 2.1 redqw21 - edit 2 images turbo 8 steps": qwen21(
        edit=2, prompt="The person from the first image stands in the doorway of the shop from the second image, "
                       "holding a cup of tea. Keep their face and hair.", fast="turbo"),  # tested pattern; animal swaps failed
    "Qwen 2.1 redqw21 - edit turbo 8 steps": qwen21(edit=1, fast="turbo"),
    "Qwen 2.1 redqw21 - edit 25 steps": qwen21(edit=1, turbo=False),
    "Qwen 2.1 base - turbo 8 steps": qwen21(QI21_BASE, fast="turbo"),
    "Qwen 2.1 base - edit turbo 8 steps": qwen21(QI21_BASE, edit=1, fast="turbo"),
    "Qwen 2.1 NoctQ - turbo 8 steps": qwen21(QI21_NOCTQ, fast="turbo"),
    "Qwen 2.1 NoctQ - 25 steps CFG 3": qwen21(QI21_NOCTQ, turbo=False, cfg=3.0, negative=QI21_NOCTQ_NEG),
    "Qwen 2.1 NoctQ - edit turbo 8 steps": qwen21(QI21_NOCTQ, edit=1, fast="turbo"),
    "Qwen 2.1 Omni (ChatR step 90k) - ChatR turbo 8 steps": qwen21(QI21_OMNI),
    "Qwen 2.1 Omni (ChatR step 90k) - edit ChatR turbo 8 steps": qwen21(QI21_OMNI, edit=1),
    "H3 - reference to video 20 steps": h3_r2v(),
    "H3 Pika Flex - text to video+audio 6-step": pika(),
    "H3 Pika Flex - reference to video 6-step": pika(ref=True),
    "H3 Pika Flex + Mystic XXX - text to video": pika(mystic=1.0),
    "H3 Pika Flex + Mystic XXX - reference to video": pika(ref=True, mystic=1.0),
    "H3 10Eros-Max - text to video 8-step": eros(),
    "H3 10Eros-Max - reference to video 8-step": eros(ref=True),
    "H3 Style Transfer - video Pika 6-step": h3_style(mode="pika6"),
    "H3 Style Transfer - video Pika 12-step": h3_style(mode="pika12"),
    "H3 Style Transfer - video 28 steps": h3_style(mode="base28"),
    "H3 Style Transfer - image Pika 12-step": h3_style(mode="pika12", still=True, width=1152, height=768),
    "H3 image edit - Pika 6-step": h3img(),
    "H3 image edit - 20 steps": h3img(fast=False),
    "H3 image edit - Pika + chroma": h3img(chroma=1.0),
    "H3-Image (official) - text to image 2 MP": h3image(),
    "H3-Image (official) - edit 2 MP": h3image(edit=1),
    "archive/H3-Image (official) - text to image 2 MP (stock, no sigma fix)": h3image(sigma_shift=None),
    "Ideogram 4.6 - text to image 1.5 MP": ideogram46(),
    "Ideogram 4.6 - text to image + Magic Prompt": ideogram46(magic=True, prompt="a fox astronaut reading a newspaper"),
    "Ideogram 4.6 - edit": ideogram46(edit=1),
    "Ideogram 4.6 - edit + Magic Prompt": ideogram46(edit=1, magic=True),
    "YuE2 - Text to Music": yue2(),
    "YuE2 - Text to Music (direct, no ABC)": yue2(plan="off"),
    "YuE2 - Music Cover (SheetSage2)": yue2(cover="v100_ref_song.mp3", plan="melody"),
}

def run(name, seed):
    """Queue one workflow's API graph directly (for testing) and wait for it."""
    import time
    prompt = {k: {"class_type": n["class_type"], "inputs": dict(n["inputs"])} for k, n in WORKFLOWS[name].items()}
    for n in prompt.values():
        for key in ("seed", "noise_seed"):
            if key in n["inputs"]:
                n["inputs"][key] = seed
    req = urllib.request.Request(API + "/prompt", json.dumps({"prompt": prompt}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(5)
        with urllib.request.urlopen(f"{API}/history/{pid}") as r:
            h = json.load(r)
        if pid in h:
            st = h[pid]["status"]
            print(name, "->", st.get("status_str"), "%.0fs" % (time.time() - t0))
            for m in st.get("messages", []):
                if m[0] == "execution_error":
                    print(json.dumps(m[1], indent=1)[:3000])
            return


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--run":
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 42)
        sys.exit()
    info = object_info()
    out_dirs = [OUT]
    if os.path.isdir(os.path.dirname(OUT16)) and os.path.realpath(OUT16) != os.path.realpath(OUT):
        out_dirs.append(OUT16)
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
    for name, api in WORKFLOWS.items():
        missing = [n["class_type"] for n in api.values() if n["class_type"] not in info]
        if missing:
            print(f"SKIP {name}: unknown nodes {missing}")
            continue
        ui = to_ui(api, info)  # before opening: a conversion error mustn't leave an empty file
        for d in out_dirs:
            path = os.path.join(d, name + ".json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(ui, f, indent=1)
            print("wrote", path)
