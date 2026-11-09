# Run one Qwen-Image 2.1 (or finetune) text-to-image job through the local ComfyUI API and report timing.
# Mirrors Comfy-Org's image_qwen_image_2_1_t2i template: TextEncodeQwenImage21 (its empty 64-ch latent),
# QwenImage21Cache auto/default, 25 steps, CFG 1, euler/simple. Prompt enhancer (TextGenerate) left out.
#   python3 qi21-test.py [--model F] [--steps N] [--cfg X] [--sampler S] [--size W H] [--seed N] [--te F] [--prefix P]
import argparse
import json
import sys
import time
import urllib.request

API = "http://127.0.0.1:8188"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="redqw21_unlocked_v2_fp8.safetensors")
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--cfg", type=float, default=1.0)
ap.add_argument("--sampler", default="euler")
ap.add_argument("--size", nargs=2, type=int, default=[1024, 1024])
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--te", default="qwen3vl_8b_nvfp4.safetensors", help="text encoder file")
ap.add_argument("--vae", default="texture_fix_vae_for_qwen_image_2.1_bf16.safetensors")
ap.add_argument("--lora", nargs="?", const="qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors",
                help="LoRA at --lora-strength (bare --lora: Qwen turbo LoRA, use 8 steps CFG 1)")
ap.add_argument("--lora-strength", type=float, default=1.0)
ap.add_argument("--sigmas", nargs="?", const="1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0",
                help="ManualSigmas + SamplerCustomAdvanced instead of KSampler (bare --sigmas: official Turbo 8-step "
                     "schedule from Comfy's image_qwen_image_2_1_turbo_t2i template)")
ap.add_argument("--prompt", help="prompt text (default: the MOSS & PAGES bookshop)")
ap.add_argument("--negative", default="")
ap.add_argument("--prefix", default="qi21_test")
args = ap.parse_args()
W, H = args.size

PROMPT = (
    "A cozy bookshop on a rainy evening, warm lamplight spilling through a fogged front window onto the wet "
    "cobblestone street. A tabby cat sleeps on a stack of old books in the display, and a hand-painted sign "
    "above the door reads \"MOSS & PAGES\". Cinematic photograph, shallow depth of field."
)
PROMPT = args.prompt or PROMPT

wf = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": args.model, "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": args.te, "type": "qwen_image", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": args.vae}},
    "4": {"class_type": "TextEncodeQwenImage21", "inputs": {
        "clip": ["2", 0], "prompt": PROMPT, "negative_prompt": args.negative, "resolution": max(W, H)}},
    "5": {"class_type": "EmptyLatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
    "6": {"class_type": "QwenImage21Cache", "inputs": {"model": ["1", 0], "device": "auto", "dtype": "default"}},
    "7": {"class_type": "KSampler", "inputs": {
        "model": ["6", 0], "positive": ["4", 0], "negative": ["4", 1], "latent_image": ["5", 0],
        "seed": args.seed, "steps": args.steps, "cfg": args.cfg, "sampler_name": args.sampler,
        "scheduler": "simple", "denoise": 1.0}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": args.prefix}},
}
if args.lora:
    wf["10"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": ["1", 0], "lora_name": args.lora, "strength_model": args.lora_strength}}
    wf["6"]["inputs"]["model"] = ["10", 0]
if args.sigmas:
    wf["11"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": args.sigmas}}
    wf["12"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": args.sampler}}
    wf["13"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": args.seed}}
    wf["14"] = {"class_type": "CFGGuider", "inputs": {
        "model": ["6", 0], "positive": ["4", 0], "negative": ["4", 1], "cfg": args.cfg}}
    wf["7"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["13", 0], "guider": ["14", 0], "sampler": ["12", 0], "sigmas": ["11", 0],
        "latent_image": ["5", 0]}}
    args.steps = len(args.sigmas.split(",")) - 1


def call(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:3000])
        sys.exit(1)


print(f"Qwen-Image 2.1 test: {args.model}{' + ' + args.lora if args.lora else ''}, TE {args.te}, VAE {args.vae}, "
      f"{W}x{H}, seed {args.seed}, "
      f"{args.steps} steps, CFG {args.cfg}, {args.sampler}")
pid = call("/prompt", {"prompt": wf})["prompt_id"]
t0 = time.time()
while True:
    time.sleep(3)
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
