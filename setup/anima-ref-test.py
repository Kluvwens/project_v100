# Anima Ref Adapter test (github.com/ArcAnima/ComfyUI-Anima-Ref-Adapter, v2 r64 adapter, tested 2026-11-06) on our
# Anima finetunes, built on make-workflows.anima() (30 steps er_sde CFG 4.5, or turbo 0.6/14 CFG 1).
#   ~/ComfyUI/venv/bin/python ~/anima-ref-test.py TAG UNET REF "SCENE TAGS" [seed] [turbo] [speed|speed=N] [rg=N]
# REF: an image in ComfyUI/input, or "none" for the no-adapter control. SCENE TAGS replace everything after the
# quality/rating/subject prefix. turbo: anima-turbo-lora 0.6, 14 steps, CFG 1, ref_guidance 1 (README's fast recipe
# uses ref_guidance 1). speed: SPEED Manual, first half of the steps at half resolution (speed=N: first N steps).
# rg=N: ref_guidance (4.5). WIDTH/HEIGHT env: canvas (832x1216).
# Prints one RESULT line; images go to ComfyUI/output/animaref/TAG_*.png.
import importlib.util
import json
import os
import sys
import time
import urllib.request

spec = importlib.util.spec_from_file_location("mw", "/home/alara/make-workflows.py")
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

tag, unet, ref, scene = sys.argv[1:5]
extra = sys.argv[5:]
seed = int(extra[0]) if extra and extra[0].isdigit() else 42
turbo = "turbo" in extra
# speed: first half of the steps at half size; speed=N: the first N steps
speed = next((int(a[6:]) if a.startswith("speed=") else -1 for a in extra if a.startswith("speed")), 0)
rg = next((float(a[3:]) for a in extra if a.startswith("rg=")), 1.0 if turbo else 4.5)

g = mw.anima(turbo=turbo)
g["unet"]["inputs"]["unet_name"] = unet
g["pos"]["inputs"]["text"] = scene if scene.startswith("masterpiece") else f"masterpiece, best quality, score_7, safe, {scene}"
g["latent"]["inputs"].update(width=int(os.environ.get("WIDTH", 832)), height=int(os.environ.get("HEIGHT", 1216)))
g["sampler"]["inputs"]["seed"] = seed
snap = os.environ.get("ADAPTER", "") == "snapref"
if ref != "none" and snap:
    # SnapRef v1a (HF 0ppxnhximxr/snapref-v1a, node pack comfyui/snapref, 2026-11-07): cached reference K/V.
    # Trained defaults: mode cs, strength 0, no separate reference guidance; rg=N turns that guidance on at N.
    # SNAP_STRENGTH env: detail strength (card: try 1-2). SNAP_FILE env: adapter file (v1a default; v2a tested 2026-11-10).
    rg_on = any(a.startswith("rg=") for a in extra)
    g["refimg"] = {"class_type": "LoadImage", "inputs": {"image": ref}}
    g["ref"] = {"class_type": "SnapRef", "inputs": {
        "model": g["sampler"]["inputs"]["model"], "clip": ["clip", 0], "vae": ["vae", 0], "image": ["refimg", 0],
        "adapter": os.environ.get("SNAP_FILE", "snapref_v1a.safetensors"), "mode": "cs", "ref_in_uncond": False, "ref_megapixels": 1.0,
        "strength": float(os.environ.get("SNAP_STRENGTH", 0)), "ref_caption": "", "ref_guidance_on": rg_on,
        "ref_guidance": rg, "correction": "apg", "ref_end": 1.0}}
    g["sampler"]["inputs"]["model"] = ["ref", 0]
elif ref != "none":
    g["refimg"] = {"class_type": "LoadImage", "inputs": {"image": ref}}
    g["ref"] = {"class_type": "AnimaRefAdapter", "inputs": {
        "model": g["sampler"]["inputs"]["model"], "vae": ["vae", 0], "image": ["refimg", 0],
        "lora_name": "anima_ref_adapter_v2_r64.safetensors", "ref_guidance": rg, "correction": "apg"}}
    g["sampler"]["inputs"]["model"] = ["ref", 0]
if speed:
    steps = g["sampler"]["inputs"]["steps"]
    g["sampler"] = {"class_type": "SPEEDKSamplerManual", "inputs": {
        **g["sampler"]["inputs"], "noise_policy": "direct_coarse", "seed_offset": 10000, "ratio_mode": "steps",
        "transition_goal_1": speed if speed > 0 else steps // 2, "transition_resolution_1": 0.5, "transition_goal_2": 999,
        "transition_resolution_2": 1.0, "transition_goal_3": 0, "transition_resolution_3": 0.0,
        "transition_goal_4": 0, "transition_resolution_4": 0.0}}
g["save"]["inputs"]["filename_prefix"] = f"animaref/{tag}"
prompt = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()}
req = urllib.request.Request(mw.API + "/prompt", json.dumps({"prompt": prompt}).encode(),
                             {"Content-Type": "application/json"})
pid = json.load(urllib.request.urlopen(req))["prompt_id"]
t0 = time.time()
while True:
    time.sleep(2)
    with urllib.request.urlopen(f"{mw.API}/history/{pid}") as r:
        h = json.load(r)
    if pid in h:
        break
st = h[pid]["status"]
err = [m[1].get("exception_message", "")[:500] for m in st.get("messages", []) if m[0] == "execution_error"]
files = [o["filename"] for out in h[pid]["outputs"].values() for o in out.get("images", [])]
print("RESULT", json.dumps({"tag": tag, "adapter": os.environ.get("SNAP_FILE", "snapref_v1a") if snap and ref != "none" else "arc" if ref != "none" else "",
                            "unet": unet, "ref": ref, "scene": scene, "seed": seed, "turbo": turbo,
                            "speed": speed, "rg": rg, "total_s": round(time.time() - t0), "error": err, "files": files}))
