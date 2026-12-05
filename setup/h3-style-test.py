# Benchmark Ashmotv/H3-Style-Transfer-LoRA on MiniMax H3 Ref2VA (V100 32 GB):
#   python3 h3-style-test.py --check          # 1-frame smoke test: key loading, NaNs, timing
#   python3 h3-style-test.py --stills         # Part 1: 1-frame Ref2VA still matrix (ink + fox)
#   python3 h3-style-test.py --videos [ARGS]  # Part 2: 5 s 864x480 Ref2VA video matrix
#
# Saves outputs + results.json in ~/h3-style-test/ (copied back to outputs/h3-style-2026-12-04/ to build the HTML).
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

spec = importlib.util.spec_from_file_location("mw", "/home/alara/make-workflows.py")
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

API = mw.API
LOG = os.path.expanduser("~/comfy.log")
OUT_DIR = os.path.expanduser("~/h3-style-test")
COMFY_OUT = os.path.expanduser("~/ComfyUI/output")

LORA_DS = "Style_transfer_DS_step1080.safetensors"
LORA_V11 = "Style_transfer_v1.1_AIToolkit_step1600.safetensors"
LORA_BAL = "Style_transfer_merge_balanced.safetensors"
LORA_LATE = "Style_transfer_merge_latetame2.safetensors"
LORA_PIKA = "pika_h3_flex_ref2va_comfy_bf16.safetensors"

# LoRA stacks: name -> list of (filename, strength)
LORA_VARIANTS = {
    "none": [],
    "ds": [(LORA_DS, 1.0)],
    "v11": [(LORA_V11, 1.4)],
    "combo": [(LORA_DS, 1.0), (LORA_V11, 0.75)],
    "balanced": [(LORA_BAL, 1.0)],
    "latetame2": [(LORA_LATE, 1.0)],
}

# Sampler presets: name -> dict
SAMPLERS = {
    "base28": {"pika": False, "sampler": "res_multistep", "scheduler": "beta", "steps": 28},
    "pika12": {"pika": True, "sampler": "res_multistep", "scheduler": "beta", "steps": 12},
    "pika10_lcm": {"pika": True, "sampler": "lcm", "scheduler": "beta", "steps": 10},
    "pika6": {"pika": True, "sampler": "lcm", "manual_sigmas": mw.PIKA_SIGMAS, "steps": 6},
}

REFS = {
    "ink": {
        "file": "diag-ink.png",
        "plain": (
            "Styl3_transf3r, Use <Picture 1> as the exact style reference.\n"
            "integrated_multimodal_description: [Shot 1] A wide shot captures a single horse galloping across "
            "an open grassy field toward a line of trees, its mane and tail streaming behind it. The horse moves "
            "from right to left across the frame. The camera pans to follow the horse."
        ),
        "hint": (
            "Styl3_transf3r, Use <Picture 1> as the exact style reference. "
            "Black and white ink illustration, bold black linework, crosshatching, comic book shading.\n"
            "integrated_multimodal_description: [Shot 1] A wide shot captures a single horse galloping across "
            "an open grassy field toward a line of trees, its mane and tail streaming behind it. The horse moves "
            "from right to left across the frame. The camera pans to follow the horse."
        ),
        "audio": " Audio: hooves thundering on grass, wind rustling through trees.",
    },
    "fox": {
        "file": "v100_ref_fox.png",
        "plain": (
            "Styl3_transf3r, Use <Picture 1> as the exact style reference.\n"
            "integrated_multimodal_description: [Shot 1] A medium wide shot captures a red lighthouse on a rocky "
            "coast at dusk, ocean waves crashing against the cliff below and warm light beaming from the lantern "
            "room. Seagulls circle in the sky. The camera slowly orbits the lighthouse."
        ),
        "hint": (
            "Styl3_transf3r, Use <Picture 1> as the exact style reference. "
            "Warm painterly fantasy digital illustration, soft atmospheric brushwork, golden dusk glow.\n"
            "integrated_multimodal_description: [Shot 1] A medium wide shot captures a red lighthouse on a rocky "
            "coast at dusk, ocean waves crashing against the cliff below and warm light beaming from the lantern "
            "room. Seagulls circle in the sky. The camera slowly orbits the lighthouse."
        ),
        "audio": " Audio: crashing ocean waves, coastal wind, distant seagulls.",
    },
}


def build_graph(ref_image, prompt, lora_key, sampler_key, seed=42, still=True, width=1152, height=768,
                frames=124, prefix="styletest/out"):
    s = SAMPLERS[sampler_key]
    g = mw.h3_r2v()
    g["img1"]["inputs"]["image"] = ref_image
    g["cond"]["inputs"].update(prompt=prompt, width=width, height=height)

    model = ["unet", 0]
    if s["pika"]:
        g["lora_pika"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": LORA_PIKA, "strength_model": 1.0}}
        model = ["lora_pika", 0]
    for i, (fname, strength) in enumerate(LORA_VARIANTS[lora_key]):
        node_id = f"lora_st_{i}"
        g[node_id] = {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": model, "lora_name": fname, "strength_model": strength}}
        model = [node_id, 0]

    g["sel"]["inputs"]["sampler_name"] = s["sampler"]
    if "manual_sigmas" in s:
        g["sched"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": s["manual_sigmas"]}}
    else:
        g["sched"] = {"class_type": "BasicScheduler", "inputs": {
            "model": model, "scheduler": s["scheduler"], "steps": s["steps"], "denoise": 1.0}}
    g["guider"]["inputs"]["model"] = model
    g["noise"]["inputs"]["noise_seed"] = seed

    if still:
        for k in ("adecode", "video", "save"):
            del g[k]
        g["len"] = {"class_type": "PrimitiveInt", "inputs": {"value": 1}}
        g["cond"]["inputs"]["length"] = ["len", 0]
        g["frame"] = {"class_type": "ImageFromBatch", "inputs": {
            "image": ["decode", 0], "batch_index": 0, "length": 1}}
        g["save"] = {"class_type": "SaveImage", "inputs": {
            "images": ["frame", 0], "filename_prefix": prefix}}
    else:
        g["cond"]["inputs"]["length"] = frames
        g["save"]["inputs"]["filename_prefix"] = prefix

    return {k: {"class_type": n["class_type"], "inputs": dict(n["inputs"])} for k, n in g.items()}


def free_comfy():
    req = urllib.request.Request(
        API + "/free",
        json.dumps({"unload_models": True, "free_memory": True}).encode(),
        {"Content-Type": "application/json"},
    )
    urllib.request.urlopen(req).read()
    time.sleep(2)


def run_job(tag, graph, still=True, unload=True):
    if unload:
        free_comfy()
    log_start = os.path.getsize(LOG) if os.path.exists(LOG) else 0
    req = urllib.request.Request(
        API + "/prompt",
        json.dumps({"prompt": graph}).encode(),
        {"Content-Type": "application/json"},
    )
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    t0 = time.time()
    while True:
        time.sleep(3)
        with urllib.request.urlopen(f"{API}/history/{pid}") as r:
            h = json.load(r)
        if pid in h:
            break
    total = time.time() - t0
    st = h[pid]["status"]
    for m in st.get("messages", []):
        if m[0] == "execution_error":
            raise RuntimeError(f"{tag} failed: {json.dumps(m[1], indent=1)[:2000]}")

    logtext = ""
    if os.path.exists(LOG):
        with open(LOG, errors="replace") as f:
            f.seek(log_start)
            logtext = f.read()
    bars = re.findall(r"100%\|[^|]*\| (\d+)/\d+ \[([\d:]+)<00:00, *([\d.]+)s/it\]", logtext)
    skipped = len(re.findall(r"lora key not loaded", logtext))
    nan_warn = len(re.findall(r"non-finite|NaN|nan detected", logtext, re.I))
    steps, sampling, per_step = bars[-1] if bars else (None, None, None)

    out_path = None
    for out in h[pid]["outputs"].values():
        for v in out.get("images", []) + out.get("videos", []):
            sub = v.get("subfolder", "")
            out_path = os.path.join(COMFY_OUT, sub, v["filename"]) if sub else os.path.join(COMFY_OUT, v["filename"])

    os.makedirs(OUT_DIR, exist_ok=True)
    saved = None
    sheet = None
    mean_luma = None
    if out_path and os.path.exists(out_path):
        ext = os.path.splitext(out_path)[1]
        saved = os.path.join(OUT_DIR, f"{tag}{ext}")
        shutil.copy2(out_path, saved)
        if still:
            try:
                from PIL import Image, ImageStat
                im = Image.open(saved).convert("RGB")
                mean_luma = round(sum(ImageStat.Stat(im).mean) / 3.0, 1)
                jpg = os.path.join(OUT_DIR, f"{tag}.jpg")
                im.save(jpg, quality=92)
            except Exception as e:
                print(f"  PIL warn: {e}", flush=True)
        else:
            sheet = os.path.join(OUT_DIR, f"{tag}_sheet.png")
            r = subprocess.run([sys.executable, "-I", "/home/alara/grab-frames.py", saved, sheet],
                               capture_output=True, text=True)
            if r.stdout.strip():
                print(" ", r.stdout.strip(), flush=True)

    rec = {
        "tag": tag,
        "still": still,
        "status": st.get("status_str"),
        "total_s": round(total, 1),
        "steps": int(steps) if steps else None,
        "sampling": sampling,
        "s_per_step": float(per_step) if per_step else None,
        "lora_keys_skipped": skipped,
        "nan_warnings": nan_warn,
        "mean_luma": mean_luma,
        "file": os.path.basename(saved) if saved else None,
        "sheet": os.path.basename(sheet) if sheet else None,
    }
    print("RESULT", json.dumps(rec), flush=True)
    return rec


def append_result(rec):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "results.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def already_done():
    path = os.path.join(OUT_DIR, "results.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["tag"])
                except Exception:
                    pass
    return done


def do_check():
    # Smoke test all 4 LoRA files via combo + balanced + latetame2 at 6 steps (fast) to verify 0 skipped keys & 0 NaNs
    for key in ("combo", "balanced", "latetame2"):
        tag = f"check_{key}"
        g = build_graph(REFS["ink"]["file"], REFS["ink"]["plain"], key, "pika6", seed=42, still=True,
                        width=1024, height=768, prefix=f"styletest/{tag}")
        rec = run_job(tag, g, still=True, unload=True)
        rec.update(phase="check", ref="ink", lora=key, sampler="pika6", prompt_mode="plain")
        append_result(rec)


def do_stills(seed=42):
    done = already_done()
    jobs = []
    # Ref 1: ink (dramatic monochrome ink knight -> horse galloping)
    for lora in ("none", "ds", "v11", "combo", "balanced", "latetame2"):
        jobs.append(("ink", lora, "base28", "plain"))
    for lora in ("none", "ds", "combo", "balanced", "latetame2"):
        jobs.append(("ink", lora, "pika12", "plain"))
    for lora in ("none", "combo", "balanced"):
        jobs.append(("ink", lora, "pika6", "plain"))
    jobs.append(("ink", "combo", "pika10_lcm", "plain"))
    # Author's tip: add a few style keywords
    for sampler in ("base28", "pika12", "pika6"):
        jobs.append(("ink", "combo", sampler, "hint"))

    # Ref 2: fox (painterly digital illustration -> red lighthouse on rocky coast)
    for lora in ("none", "ds", "v11", "combo", "balanced", "latetame2"):
        jobs.append(("fox", lora, "base28", "plain"))
    for lora in ("none", "ds", "combo", "balanced", "latetame2"):
        jobs.append(("fox", lora, "pika12", "plain"))
    for lora in ("none", "combo"):
        jobs.append(("fox", lora, "pika6", "plain"))
    jobs.append(("fox", "combo", "pika10_lcm", "plain"))
    for sampler in ("base28", "pika12"):
        jobs.append(("fox", "combo", sampler, "hint"))

    for ref, lora, sampler, pmode in jobs:
        tag = f"still_{ref}_{lora}_{sampler}_{pmode}_s{seed}"
        if tag in done:
            print(f"SKIP {tag} (already done)", flush=True)
            continue
        print(f"=== {tag} ===", flush=True)
        g = build_graph(REFS[ref]["file"], REFS[ref][pmode], lora, sampler, seed=seed, still=True,
                        width=1152, height=768, prefix=f"styletest/{tag}")
        rec = run_job(tag, g, still=True, unload=True)
        rec.update(phase="still", ref=ref, lora=lora, sampler=sampler, prompt_mode=pmode, seed=seed)
        append_result(rec)


def do_videos(specs, seed=42):
    """specs: list of 'ref:lora:sampler:pmode' strings, 5 s 864x480."""
    done = already_done()
    for sp in specs:
        ref, lora, sampler, pmode = sp.split(":")
        tag = f"vid_{ref}_{lora}_{sampler}_{pmode}_s{seed}"
        if tag in done:
            print(f"SKIP {tag} (already done)", flush=True)
            continue
        print(f"=== {tag} ===", flush=True)
        prompt = REFS[ref][pmode] + REFS[ref]["audio"]
        g = build_graph(REFS[ref]["file"], prompt, lora, sampler, seed=seed, still=False,
                        width=864, height=480, frames=124, prefix=f"styletest/{tag}")
        rec = run_job(tag, g, still=False, unload=True)
        rec.update(phase="video", ref=ref, lora=lora, sampler=sampler, prompt_mode=pmode, seed=seed)
        append_result(rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.check:
        do_check()
    if args.stills:
        do_stills(args.seed)
    if args.videos:
        do_videos(args.videos, args.seed)
