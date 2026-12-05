# MOSS 4-step LoRA A/B (2026-12-05): the bot's moss_image_sft_4step_v2.0 against the user's
# moss_sft_4step_chk60000_rank_64_lora_comfyui (eDMD + LADD, checkpoint 60,000 of 3 Dec 2026, rank 64; its
# metadata: load at strength 1.0, sigmas 1.0, 0.91, 0.717, 0.024, 0). The new file is run twice: as a drop-in
# (the bot's graph: euler/simple, 4 steps, MOSS's default shift 5) and with its own sigmas via ManualSigmas.
# On MOSS SFT and PornMaster Mix V2, 1024x1024, CFG 1, same seeds. Results: ~/moss-4step/<case>__<config>.png
# + times.json.   ~/ComfyUI/venv/bin/python moss-4step-test.py [config ...]   (API=http://127.0.0.1:8189)
import json
import os
import shutil
import sys
import time
import urllib.request

API = os.environ.get("API", "http://127.0.0.1:8189")
OUTDIR = os.path.expanduser("~/ComfyUI/output/card16" if API.endswith(":8189") else "~/ComfyUI/output")
OUT = os.path.expanduser("~/moss-4step")
SFT, PM = "moss_image_sft_fp16.safetensors", "pornmaster_moss_mix_v2_fp16.safetensors"
V2, C60 = "moss_image_sft_4step_v2.0.safetensors", "moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors"
C60_SIGMAS = "1.0, 0.91, 0.717, 0.024, 0.0"
# name: (unet, lora, manual sigmas or None for KSampler euler/simple 4 steps)
CONFIGS = {
    "sft_v2": (SFT, V2, None),
    "sft_c60": (SFT, C60, None),
    "sft_c60m": (SFT, C60, C60_SIGMAS),
    "pm_v2": (PM, V2, None),
    "pm_c60": (PM, C60, None),
    "pm_c60m": (PM, C60, C60_SIGMAS),
}
CASES = {
    "short_dragon": "a dragon",
    "short_catgirl": "furry anthro catgirl in a witch costume, halloween",
    "long_bookshop": ("A cozy bookshop on a rainy evening, warm lamplight spilling through a fogged front window onto "
                      "the wet cobblestone street. A tabby cat sleeps on a stack of old books in the display, and a "
                      "hand-painted sign above the door reads \"MOSS & PAGES\". Cinematic photograph, shallow depth "
                      "of field."),
    "long_poster": ("Vintage travel poster, flat screen-print style in navy, coral and cream. Large cream headline at "
                    "the top reads exactly \"TAKE THE SCENIC ROUTE\". Below it a coral train crosses a stone viaduct "
                    "over a valley. A smaller line at the bottom reads exactly \"SLOW TRAVEL CLUB · EST. 1952\", and "
                    "a tiny footer reads \"Tickets at platform 7\"."),
    "long_portrait": ("Photo of a woman in her thirties with short curly red hair and freckles, wearing a grey wool "
                      "sweater, sitting at a cafe table by a window, soft daylight, looking at the camera, slight "
                      "smile."),
    "long_hands": ("Close-up photo of an old carpenter's hands holding a chisel over a half-carved wooden bird, "
                   "sawdust on the workbench, warm workshop light."),
}


def graph(config, prompt, seed=42):
    unet, lora, sigmas = CONFIGS[config]
    g = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen3.5_9b_fp8_gptq.safetensors", "type": "moss_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae_small.safetensors"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": ""}},
        "latent": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "lora": {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["unet", 0], "lora_name": lora, "strength_model": 1.0}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": f"moss4_{config}"}},
    }
    if sigmas is None:
        g["sampler"] = {"class_type": "KSampler", "inputs": {
            "model": ["lora", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
            "seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    else:
        g["sigmas"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": sigmas}}
        g["sel"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        g["noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
        g["guider"] = {"class_type": "CFGGuider", "inputs": {
            "model": ["lora", 0], "positive": ["pos", 0], "negative": ["neg", 0], "cfg": 1.0}}
        g["sampler"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sel", 0], "sigmas": ["sigmas", 0],
            "latent_image": ["latent", 0]}}
    return g


def run(g):
    req = urllib.request.Request(API + "/prompt", json.dumps({"prompt": g}).encode(),
                                 {"Content-Type": "application/json"})
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    while True:
        time.sleep(1)
        h = json.load(urllib.request.urlopen(f"{API}/history/{pid}"))
        if pid in h:
            st = h[pid]["status"]
            if st.get("status_str") != "success":
                raise SystemExit(json.dumps(st.get("messages"), indent=1)[:3000])
            img = next(iter(h[pid]["outputs"].values()))["images"][0]
            stamps = {m[0]: m[1].get("timestamp") for m in st.get("messages", [])}
            return (os.path.join(OUTDIR, img["subfolder"], img["filename"]),
                    (stamps["execution_success"] - stamps["execution_start"]) / 1000)


def main():
    os.makedirs(OUT, exist_ok=True)
    tpath = os.path.join(OUT, "times.json")
    times = json.load(open(tpath)) if os.path.exists(tpath) else {}
    for config in sys.argv[1:] or CONFIGS:
        first = True
        for case, prompt in CASES.items():
            name = f"{case}__{config}"
            if os.path.exists(os.path.join(OUT, name + ".png")):
                first = False
                continue
            path, secs = run(graph(config, prompt))
            shutil.copy(path, os.path.join(OUT, name + ".png"))
            times[name] = {"secs": secs, "cold": first}
            first = False
            json.dump(times, open(tpath, "w"), indent=0)
            print(f"{name}: {secs:.1f}s", flush=True)
    print("ALL DONE", flush=True)


main()
