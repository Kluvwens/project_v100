# Run one Krea 2 (Wulver v0.5 turbo fp8) text-to-image job through the local ComfyUI API and report timing.
# Mirrors the author's Wulver_workflow.json: 8 steps, CFG 1, euler/simple, 1024x1024.
#   python3 krea2-test.py [width height [seed [model.safetensors [text_encoder.safetensors [sampler]]]]]
# KREA_HIRES=<denoise> adds a second pass: 1.5x latent upscale, 8 steps at that denoise (community: 0.2-0.35).
import json
import os
import sys
import time
import urllib.request

API = "http://127.0.0.1:8188"
W, H = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (1024, 1024)
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 42
MODEL = sys.argv[4] if len(sys.argv) > 4 else "Wulver_v0.5_fp8_e4m3fn.safetensors"
TE = sys.argv[5] if len(sys.argv) > 5 else "qwen3vl_4b_fp8_scaled.safetensors"
SAMPLER = sys.argv[6] if len(sys.argv) > 6 else "euler"

PROMPT = (
    "sfw, A digital painting of an anthropomorphic red fox adventurer with amber eyes and a scarred ear, "
    "wearing a weathered green cloak and leather satchel. She stands on a mossy cliff edge, one paw shading "
    "her eyes as she looks toward a distant castle. The background features rolling misty hills at golden "
    "hour, warm rim lighting and soft atmospheric haze."
)

wf = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": MODEL, "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": TE, "type": "krea2", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": PROMPT}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
    "6": {"class_type": "EmptyLatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
    "7": {"class_type": "KSampler", "inputs": {
        "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
        "seed": SEED, "steps": 8, "cfg": 1.0, "sampler_name": SAMPLER, "scheduler": "simple", "denoise": 1.0}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "krea2_test"}},
}
HIRES = os.environ.get("KREA_HIRES")
if HIRES:
    wf["10"] = {"class_type": "LatentUpscaleBy", "inputs": {
        "samples": ["7", 0], "upscale_method": "nearest-exact", "scale_by": 1.5}}
    wf["11"] = {"class_type": "KSampler", "inputs": {
        **wf["7"]["inputs"], "latent_image": ["10", 0], "denoise": float(HIRES)}}
    wf["8"]["inputs"]["samples"] = ["11", 0]


def call(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:3000])
        sys.exit(1)


print(f"Krea 2 test: {MODEL}, TE {TE}, {W}x{H}, seed {SEED}, 8 steps, {SAMPLER}"
      + (f", hires 1.5x @ {HIRES}" if HIRES else ""))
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
