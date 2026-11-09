# Run one MOSS-Image (SFT or Kromoss) text-to-image job through the local ComfyUI API and report timing.
# Default mirrors Comfy-Org's image_moss_image_t2i template: 25 steps, CFG 2.5, er_sde/simple, skip-layer
# guidance on layer 22 for the first half. --lora switches to a distilled-LoRA recipe: CFG 1, euler/simple,
# no SLG (there is no negative branch at CFG 1). Bare --lora is the Kromoss 8-step DMD2 LoRA; pass a file
# and --steps for others (akhaliq moss_image_sft_4step_v2.0: 4 steps, moss_image_sft_3step_v1.0: 3 steps).
#   python3 moss-test.py [--model F] [--lora [F]] [--steps N] [--size W H] [--seed N] [--te F]
#                        [--prompt T] [--neg T] [--cfg X] [--sampler S] [--no-slg] [--prefix P]
#                        [--extra-lora F[:S]]...
# MOSS-Image-heal card recipe (2026-11-07): --model moss_image_heal_fp16.safetensors --steps 16 --cfg 3
#   --sampler euler --no-slg --neg "<card negative>" (shift 5 is ComfyUI's MOSS default already).
import argparse
import json
import sys
import time
import urllib.request

API = "http://127.0.0.1:8188"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="moss_image_sft_fp16.safetensors")
ap.add_argument("--lora", nargs="?", const="kromoss_8step_dmd2_lora.safetensors",
                help="distilled LoRA at strength 1 (default: kromoss_8step_dmd2_lora)")
ap.add_argument("--steps", type=int)
ap.add_argument("--size", nargs=2, type=int, default=[1024, 1024])
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--te", default="qwen3.5_9b_fp8_gptq.safetensors", help="text encoder file")
ap.add_argument("--prompt", help="replaces the bookshop prompt")
ap.add_argument("--neg", default="", help="negative prompt (only used when CFG > 1)")
ap.add_argument("--cfg", type=float)
ap.add_argument("--sampler")
ap.add_argument("--no-slg", action="store_true", help="drop skip-layer guidance in the non-LoRA recipe")
ap.add_argument("--prefix", default="moss_test", help="output filename prefix")
ap.add_argument("--extra-lora", action="append", default=[], metavar="F[:S]",
                help="style LoRA applied before the speed LoRA (repeatable), strength defaults to 1.0")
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
    "2": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": args.te, "type": "moss_image", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae_small.safetensors"}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": PROMPT}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": args.neg}},
    "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": args.prefix}},
}
src = "1"
for i, spec in enumerate(args.extra_lora):
    name, _, s = spec.partition(":")
    wf[str(20 + i)] = {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": [src, 0], "lora_name": name, "strength_model": float(s or 1.0)}}
    src = str(20 + i)
if args.lora:
    wf["10"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": [src, 0], "lora_name": args.lora, "strength_model": 1.0}}
    steps, cfg, sampler = 8, 1.0, "euler"
elif args.no_slg:
    pass   # sample straight from the UNET (MOSS shift 5 is the model default)
    steps, cfg, sampler = 25, 2.5, "er_sde"
else:
    wf["10"] = {"class_type": "SkipLayerGuidanceDiTSimple", "inputs": {
        "model": [src, 0], "double_layers": "", "single_layers": "22", "start_percent": 0.0, "end_percent": 0.5}}
    steps, cfg, sampler = 25, 2.5, "er_sde"
steps = args.steps or steps
cfg = args.cfg if args.cfg is not None else cfg
sampler = args.sampler or sampler
wf["7"] = {"class_type": "KSampler", "inputs": {
    "model": ["10" if "10" in wf else src, 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
    "seed": args.seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": "simple", "denoise": 1.0}}


def call(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:3000])
        sys.exit(1)


print(f"MOSS test: {args.model}, TE {args.te}{' + ' + args.lora if args.lora else ''}{"".join(" + " + e for e in args.extra_lora)}, {W}x{H}, seed {args.seed}, "
      f"{steps} steps, CFG {cfg}, {sampler}")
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
