# One Ideogram 4.6 job through the local ComfyUI API (32 GB card, :8188), mirroring the official templates
# (ComfyUI PR #18322 / workflow_templates PR #1562): UNETLoader default dtype, CLIPLoader type ideogram4, full Flux.2
# VAE, euler + BasicGuider (no CFG) + Ideogram4Scheduler (12 steps, mu 1.25, std 2.25, alpha 0.25).
# Edits: picture resized ("stretch to multiple" 32, lanczos) -> ReferenceMultiLatent (keep resolution), sampled on
# its empty latent, decoded, then Ideogram46Snapback against the picture.
#   python3 ideogram46-test.py t2i  "prompt" [W H]           text to image (default 1024x1536, 2:3 ~1.5 MP)
#   python3 ideogram46-test.py edit "instruction" input.png  edit (picture name relative to ComfyUI/input)
# Env: SEED (42), STEPS (12), UNET (ideogram_4.6_fp8_scaled.safetensors), TE (qwen3vl_8b_nvfp4.safetensors),
#      TE_DEVICE (default; cpu keeps the encoder off the GPU), MAGIC=1 (Magic Prompt LoRA rewrites the prompt first), PREFIX (output name), API (http://127.0.0.1:8188)
#      DIT_LORA (a LoRA file on the image model only), DIT_LORA_STRENGTH (1.0)
import json
import os
import sys
import time
import urllib.request

API = os.environ.get("API", "http://127.0.0.1:8188")
MODE, PROMPT = sys.argv[1], sys.argv[2]
SEED = int(os.environ.get("SEED", "42"))
STEPS = int(os.environ.get("STEPS", "12"))
UNET = os.environ.get("UNET", "ideogram_4.6_fp8_scaled.safetensors")
TE = os.environ.get("TE", "qwen3vl_8b_nvfp4.safetensors")
MAGIC = os.environ.get("MAGIC") == "1"
LORA = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
PREFIX = os.environ.get("PREFIX", f"ideogram46_{MODE}")

g = {
    "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
    "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": TE, "type": "ideogram4",
                                                       "device": os.environ.get("TE_DEVICE", "default")}},
    "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
}
MODEL = ["unet", 0]
if os.environ.get("DIT_LORA"):
    g["dit_lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": MODEL, "lora_name": os.environ["DIT_LORA"],
        "strength_model": float(os.environ.get("DIT_LORA_STRENGTH", "1.0"))}}
    MODEL = ["dit_lora", 0]
text = PROMPT
if MAGIC:
    # LoRA on the CLIP only; the caption is then encoded by the CLIP without it
    g["lora"] = {"class_type": "LoraLoader", "inputs": {"model": ["unet", 0], "clip": ["clip", 0], "lora_name": LORA,
                                                        "strength_model": 0.0, "strength_clip": 1.0}}
    g["magic"] = {"class_type": "Ideogram46MagicPrompt", "inputs": {"clip": ["lora", 1], "prompt": PROMPT, "seed": SEED,
                                                    "max_length": 2048, "temperature": 0.7, "top_k": 20, "top_p": 0.8}}
    text = ["magic", 0]
g["enc"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": text}}

if MODE == "t2i":
    W, H = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1024, 1536)
    if MAGIC:
        g["magic"]["inputs"].update(width=W, height=H)
    g["latent"] = {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}}
    cond, latent = ["enc", 0], ["latent", 0]
elif MODE == "edit":
    g["pic"] = {"class_type": "LoadImage", "inputs": {"image": sys.argv[3]}}
    g["resize"] = {"class_type": "ResizeImageMaskNode", "inputs": {
        "input": ["pic", 0], "resize_type": "stretch to multiple", "resize_type.multiple": 32,
        "scale_method": "lanczos"}}
    if MAGIC:
        g["magic"]["inputs"]["images.image1"] = ["resize", 0]
    g["ref"] = {"class_type": "ReferenceMultiLatent", "inputs": {
        "positive": ["enc", 0], "resolution": "keep resolution", "vae": ["vae", 0], "images.image1": ["resize", 0]}}
    cond, latent = ["ref", 0], ["ref", 2]
else:
    sys.exit("mode: t2i or edit")

g["sched"] = {"class_type": "Ideogram4Scheduler", "inputs": {
    "steps": STEPS, "mu": 1.25, "std": 2.25, "alpha": 0.25,
    "width": W if MODE == "t2i" else 1024, "height": H if MODE == "t2i" else 1024}}
if MODE == "edit":
    # the schedule's resolution term follows the output size, which is the resized picture's
    g["size"] = {"class_type": "GetImageSize", "inputs": {"image": ["resize", 0]}}
    g["sched"]["inputs"].update(width=["size", 0], height=["size", 1])
g["guider"] = {"class_type": "BasicGuider", "inputs": {"model": MODEL, "conditioning": cond}}
g["sampler"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
g["noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}}
g["sample"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
    "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0], "sigmas": ["sched", 0],
    "latent_image": latent}}
g["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}}
out = ["decode", 0]
if MODE == "edit":
    g["snap"] = {"class_type": "Ideogram46Snapback", "inputs": {
        "image": ["decode", 0], "reference": ["resize", 0], "change_threshold": 15.0, "blur": 8.0, "feather": 60.0,
        "shade_match": True}}
    g["save_raw"] = {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": PREFIX + "_raw"}}
    out = ["snap", 0]
g["save"] = {"class_type": "SaveImage", "inputs": {"images": out, "filename_prefix": PREFIX}}
if MAGIC:
    g["show"] = {"class_type": "PreviewAny", "inputs": {"source": ["magic", 0]}}


def call(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:3000])
        sys.exit(1)


print(f"Ideogram 4.6 {MODE}: {UNET}, TE {TE}, seed {SEED}, {STEPS} steps, magic {MAGIC}")
pid = call("/prompt", {"prompt": g})["prompt_id"]
t0 = time.time()
while True:
    time.sleep(1)
    h = call(f"/history/{pid}")
    if pid in h:
        st = h[pid]["status"]
        print("status:", st.get("status_str"), "elapsed: %.1fs" % (time.time() - t0))
        for m in st.get("messages", []):
            if m[0] in ("execution_error", "execution_interrupted"):
                print(json.dumps(m[1], indent=1)[:4000])
            if m[0] == "execution_cached" and m[1].get("nodes"):
                print("cached:", m[1]["nodes"])
        for node, o in h[pid].get("outputs", {}).items():
            if "images" in o:
                print("output", node, [i["filename"] for i in o["images"]])
            elif "text" in o:
                print("magic prompt:", "".join(o["text"])[:3000])
        break
