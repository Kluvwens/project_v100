# Run one MiniMax H3 text-to-video job through the local ComfyUI API and report timing.
# Uses the V100-friendly file set (fp8 model, nvfp4 text encoder, fp16 VAE) + Pika H3 Flex FL2VA LoRA with its
# 6-step schedule (lcm + ManualSigmas). Giving a step count switches to BasicScheduler/simple with that many steps.
#   python3 h3-test.py [width height seconds [steps]]
# Env overrides: H3_SEED, H3_LORA (file), H3_LORA_STRENGTH, H3_SAMPLER, H3_EASYCACHE (reuse threshold, adds the
# EasyCache node), H3_CTX (context windows, see below), H3_PROMPT, H3_PREFIX (output filename prefix),
# e.g. another distill LoRA at 4 steps:
#   H3_LORA=<file>.safetensors H3_LORA_STRENGTH=0.75 H3_SAMPLER=er_sde python3 h3-test.py 864 480 5 4
import json
import os
import sys
import time
import urllib.request

API = "http://127.0.0.1:8188"
W, H, SECS = (int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (864, 480, 5)
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else None  # None: Pika's 6-step sigmas
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
LORA = os.environ.get("H3_LORA", "pika_h3_flex_fl2va_comfy_bf16.safetensors")
LORA_STRENGTH = float(os.environ.get("H3_LORA_STRENGTH", "1.0"))
SAMPLER = os.environ.get("H3_SAMPLER", "lcm" if STEPS is None else "res_multistep")
EASYCACHE = os.environ.get("H3_EASYCACHE")
SEED = int(os.environ.get("H3_SEED", "42"))
# H3_CTX="length,overlap[,sequential_steps[,carry_frames[,fuse]]]" (real frames, 17n+5) adds MiniMaxH3ContextWindows
# for clips longer than one window; sequential_steps/carry_frames need ComfyUI after 2026-12-05 (4fecde519)
CTX = os.environ.get("H3_CTX")
MODEL = ["17", 0] if CTX else ["16", 0] if EASYCACHE else ["2", 0]
PROMPT_OVERRIDE = os.environ.get("H3_PROMPT")
PREFIX = os.environ.get("H3_PREFIX", "video/h3_test")

# Snap to H3's 17k+5 frame grid at 24 fps (same formula as the official template).
frames = max(5, round(SECS * 24))
length = frames + (5 - frames % 17) % 17

PROMPT = (
    "Realistic cinematic look. A golden retriever runs across a sunny beach toward the camera, "
    "waves rolling in behind it, sand kicking up under its paws, handheld tracking shot, warm "
    "afternoon light. Audio: crashing waves, seagulls, the dog's paws thudding on wet sand, "
    "a light upbeat acoustic guitar underneath. No text, subtitles or watermarks."
) if not PROMPT_OVERRIDE else PROMPT_OVERRIDE

wf = {
    "1": {"class_type": "UNETLoader", "inputs": {
        "unet_name": "minimax_h3_fl2va_pruned_fp8_scaled.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": ["1", 0], "lora_name": LORA, "strength_model": LORA_STRENGTH}},
    "3": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
    "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_sol_vae_fp16.safetensors"}},
    "5": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["3", 0], "vae": ["4", 0], "prompt": PROMPT, "width": W, "height": H, "length": length}},
    "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}},
    "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": SAMPLER}},
    "9": {"class_type": "ManualSigmas", "inputs": {"sigmas": PIKA_SIGMAS}} if STEPS is None else
         {"class_type": "BasicScheduler", "inputs": {
             "model": MODEL, "scheduler": "simple", "steps": STEPS, "denoise": 1.0}},
    "10": {"class_type": "BasicGuider", "inputs": {"model": MODEL, "conditioning": ["6", 0]}},
    "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["7", 0], "guider": ["10", 0], "sampler": ["8", 0], "sigmas": ["9", 0],
        "latent_image": ["6", 1]}},
    "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
    "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}},
    "14": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "audio": ["13", 0], "fps": 24.0}},
    "15": {"class_type": "SaveVideo", "inputs": {
        "video": ["14", 0], "filename_prefix": PREFIX, "format": "auto", "format.codec": "auto"}},
}
if EASYCACHE:
    wf["16"] = {"class_type": "EasyCache", "inputs": {
        "model": ["2", 0], "reuse_threshold": float(EASYCACHE), "start_percent": 0.15, "end_percent": 0.95,
        "verbose": True}}
if CTX:
    c = CTX.split(",")
    wf["17"] = {"class_type": "MiniMaxH3ContextWindows", "inputs": {
        "model": ["16", 0] if EASYCACHE else ["2", 0], "context_length": int(c[0]), "context_overlap": int(c[1]),
        "fuse_method": c[4] if len(c) > 4 else "pyramid", "freenoise": True, "split_conds_to_windows": False,
        "sequential_steps": int(c[2]) if len(c) > 2 else 0, "carry_frames": int(c[3]) if len(c) > 3 else 5}}


def call(path, data=None):
    req = urllib.request.Request(API + path, data=json.dumps(data).encode() if data else None,
                                 headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:3000])
        sys.exit(1)


print(f"H3 test: {W}x{H}, {SECS}s -> {length} frames, {STEPS or 'Pika 6'} steps, {SAMPLER}, {LORA} @ {LORA_STRENGTH}"
      + (f", EasyCache {EASYCACHE}" if EASYCACHE else "") + (f", context windows {CTX}" if CTX else ""))
pid = call("/prompt", {"prompt": wf})["prompt_id"]
t0 = time.time()
while True:
    time.sleep(5)
    h = call(f"/history/{pid}")
    if pid in h:
        st = h[pid]["status"]
        print("status:", st.get("status_str"), "elapsed: %.0fs" % (time.time() - t0))
        for m in st.get("messages", []):
            if m[0] in ("execution_error", "execution_interrupted"):
                print(json.dumps(m[1], indent=1)[:4000])
        for node, out in h[pid].get("outputs", {}).items():
            print("output", node, json.dumps(out)[:500])
        break
