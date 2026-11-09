# Run one Anima (Cosmos-Predict2 2B) text-to-image job through the local ComfyUI API and report timing.
# Defaults follow circlestone-labs' README for non-turbo models: 30 steps, CFG 4.5, er_sde/simple, 1024x1024,
# recommended negative. --turbo uses CFG 1 and 10 steps with euler (for turbo-distilled models); add
# --lora anima-turbo-lora-v0.2.safetensors to turbo-ize a regular finetune.
# --hires adds a second pass: 1.5x latent upscale, 18 steps at denoise 0.35, same sampler and CFG.
#   python3 anima-test.py --model F [--turbo] [--lora F [--lora-strength S]] [--steps N] [--sampler S]
#                         [--scheduler S] [--hires] [--size W H] [--seed N] [--vae F]
import argparse
import json
import sys
import time
import urllib.request

API = "http://127.0.0.1:8188"
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--turbo", action="store_true")
ap.add_argument("--size", nargs=2, type=int, default=[1024, 1024])
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--vae", default="qwen_image_vae.safetensors")
ap.add_argument("--lora")
ap.add_argument("--lora-strength", type=float, default=1.0)
ap.add_argument("--steps", type=int)
ap.add_argument("--sampler")
ap.add_argument("--scheduler", default="simple")
ap.add_argument("--hires", action="store_true")
args = ap.parse_args()
W, H = args.size
steps, cfg, sampler = (10, 1.0, "euler") if args.turbo else (30, 4.5, "er_sde")
steps, sampler = args.steps or steps, args.sampler or sampler

PROMPT = (
    "masterpiece, best quality, score_8, year 2025, safe, 1girl, solo, fox girl, orange hair, fox ears, "
    "green hooded cloak, leather satchel, standing on a cliff, wind, looking at viewer, smile, "
    "castle in the distance, sunset, golden hour, clouds, detailed background"
)
NEGATIVE = ("worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, "
            "chromatic aberration")

wf = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": args.model, "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": "qwen_3_06b_base_fp16.safetensors", "type": "stable_diffusion", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": args.vae}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": PROMPT}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": NEGATIVE}},
    "6": {"class_type": "EmptyLatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
    "7": {"class_type": "KSampler", "inputs": {
        "model": ["10", 0] if args.lora else ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
        "latent_image": ["6", 0], "seed": args.seed, "steps": steps, "cfg": cfg, "sampler_name": sampler,
        "scheduler": args.scheduler, "denoise": 1.0}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "anima_test"}},
}
if args.lora:
    wf["10"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": ["1", 0], "lora_name": args.lora, "strength_model": args.lora_strength}}
if args.hires:
    wf["11"] = {"class_type": "LatentUpscaleBy", "inputs": {
        "samples": ["7", 0], "upscale_method": "nearest-exact", "scale_by": 1.5}}
    wf["12"] = {"class_type": "KSampler", "inputs": {
        **wf["7"]["inputs"], "latent_image": ["11", 0], "steps": 18, "denoise": 0.35}}
    wf["8"]["inputs"]["samples"] = ["12", 0]


def call(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:3000])
        sys.exit(1)


print(f"Anima test: {args.model}" + (f" + {args.lora} @ {args.lora_strength}" if args.lora else "")
      + f", {W}x{H}, seed {args.seed}, {steps} steps, CFG {cfg}, {sampler}/{args.scheduler}, VAE {args.vae}"
      + (", hires 1.5x" if args.hires else ""))
pid = call("/prompt", {"prompt": wf})["prompt_id"]
t0 = time.time()
while True:
    time.sleep(2)
    h = call(f"/history/{pid}")
    if pid in h:
        st = h[pid]["status"]
        print("status:", st.get("status_str"), "elapsed: %.0fs" % (time.time() - t0))
        for m in st.get("messages", []):
            if m[0] in ("execution_error", "execution_interrupted"):
                print(json.dumps(m[1], indent=1)[:4000])
        for node, out in h[pid].get("outputs", {}).items():
            print("output", node, json.dumps(out)[:300])
        break
