# pDMD 2-step LoRA (huggingface.co/akhaliq/p-h3-image-pdmd-2step) on our H3 still-image graph, 2026-11-07.
# Our nodes, not Pruna's: fl2va fp8 DiT, H3's own Qwen3-VL-32B encoder, SOL VAE, MiniMaxH3ReferenceToVideo length 1
# (h3_single_frame), prompts wrapped like the bot (mw.h3img_prompt). The card's recipe on top: pDMD LoRA 1.0 in
# bypass mode, MiniMaxH3SigmaShift 12 / 1, euler + BasicScheduler simple at 2-4 steps, BasicGuider (no CFG).
# The ComfyUI file is pDMD alone (metadata: trained on the base MiniMax-H3 transformer), which is what their ComfyUI
# graph runs; "pruna" adds Pruna's p-h3-image LoRA under it (closer to the diffusers merge into P-H3-Image).
# Detail pass (card): 2 MP draft at 2 steps -> 2x per side -> Regenerate-2K refiner at 8 MP (its Sharp curve
# branches are all-zero, left out; setup/convert-regen-lora.py),
# 3 euler steps from sigma0 0.7 on the refiner's own grid scaled to start there, init = sigma0*noise +
# (1-sigma0)*draft; same conditioning as the draft (the ~1 MP pictures are not downscaled at either size).
# Baseline: the bot's own graph for h3chroma (Pika 6-step + chroma 1.0, 2 MP) via discord-bot/graphs.image().
#   ~/ComfyUI/venv/bin/python pdmd-test.py [config ...]   (default: all, in CONFIGS order; CASES=a,b to limit)
# Results: ~/pdmd-test/<config>/<case>.png (+ <case>_draft.png for detail), ~/pdmd-test/results.jsonl
import importlib.util
import json
import math
import os
import sys
import time
import urllib.request

from PIL import Image

HOME = os.path.expanduser("~")
API = "http://127.0.0.1:8188"
OUT = os.path.join(HOME, "pdmd-test")
INPUT = os.path.join(HOME, "ComfyUI/input")

_spec = importlib.util.spec_from_file_location("graphs", os.path.join(HOME, "discord-bot/graphs.py"))
graphs = importlib.util.module_from_spec(_spec)
sys.path.insert(0, os.path.join(HOME, "discord-bot"))
_spec.loader.exec_module(graphs)
mw = graphs.mw

PDMD = "minimax_h3_pdmd_2nfe_comfyui.safetensors"
PRUNA = "p-h3-image_lora_bf16.safetensors"
REGEN = "open_h3_regenerate_2k_comfy_bf16.safetensors"
REGEN_GRID = [0.909375, 0.857143, 0.666667, 0.0]  # refiner's trained 3-step grid (its README)
SEED = 42

CASES = {
    "t2i_poster": ("Vintage travel poster, flat screen-print style in navy, coral and cream. Large cream headline at "
                   "the top reads exactly \"TAKE THE SCENIC ROUTE\". Below it a coral train crosses a stone viaduct "
                   "over a valley. A smaller line at the bottom reads exactly \"SLOW TRAVEL CLUB · EST. 1952\", and a "
                   "tiny footer reads \"Tickets at platform 7\".", []),
    "t2i_fox": ("A digital painting of an anthropomorphic red fox adventurer with amber eyes, wearing a weathered "
                "leather cloak and a brass compass on a chain, standing on a mossy cliff at golden hour, a distant "
                "castle in the mist.", []),
    "outfit": ("Change her sweater to a dark green leather jacket over a white t-shirt. Keep her face, hair, pose "
               "and the cafe the same.", ["portrait"]),
    "sign_text": ("Change the sign above the door to read exactly \"INK & EMBER\". Keep the same lettering style, "
                  "colors and everything else.", ["bookshop"]),
    "style_anime": ("Redraw this as a 1990s anime cel illustration, same composition and characters.", ["portrait"]),
    "two_cat_in_shop": ("Put the cat from the second image in the shop window of the first image, curled up on the "
                        "books instead of the tabby. Keep everything else in the first image.", ["bookshop", "cat"]),
}

CONFIGS = {
    "chroma_2mp": {"kind": "bot", "model": "h3chroma"},
    "pdmd_s2_3mp": {"kind": "pdmd", "steps": 2, "mp": 3},
    "pdmd_s3_3mp": {"kind": "pdmd", "steps": 3, "mp": 3},
    "pdmd_s4_3mp": {"kind": "pdmd", "steps": 4, "mp": 3},
    "pruna_pdmd_s4_3mp": {"kind": "pdmd", "steps": 4, "mp": 3, "pruna": True},
    "pdmd_s2_8mp": {"kind": "pdmd", "steps": 2, "mp": 8},
    "pdmd_s3_8mp": {"kind": "pdmd", "steps": 3, "mp": 8},
    "pdmd_s4_8mp": {"kind": "pdmd", "steps": 4, "mp": 8},
    "detail_s2": {"kind": "detail", "steps": 2, "mp": 2, "sigma0": 0.7},
}


def aspect(refs):
    if not refs:
        return 1.0
    im = Image.open(os.path.join(INPUT, "qi21test", refs[0] + ".png"))
    return im.width / im.height


def size_for(mp, a):
    return mw.h3img_size(a * 1024, 1024, mp * 1024 * 1024)


def pdmd_graph(prompt, refs, w, h, steps, pruna=False):
    g = mw.h3img(edit=len(refs), fast=False, prompt=mw.h3img_prompt(prompt) if refs else prompt, width=w, height=h)
    for i, r in enumerate(refs, 1):
        g[f"img{i}"]["inputs"]["image"] = f"qi21test/{r}.png"
    model = ["unet", 0]
    if pruna:
        g["pruna"] = {"class_type": "LoraLoaderBypassModelOnly", "inputs": {
            "model": model, "lora_name": PRUNA, "strength_model": 1.0}}
        model = ["pruna", 0]
    g["pdmd"] = {"class_type": "LoraLoaderBypassModelOnly", "inputs": {
        "model": model, "lora_name": PDMD, "strength_model": 1.0}}
    g["shift"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {
        "model": ["pdmd", 0], "shift_video": 12.0, "shift_audio": 1.0}}
    g["sel"]["inputs"]["sampler_name"] = "euler"
    g["sched"] = {"class_type": "BasicScheduler", "inputs": {
        "model": ["shift", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}}
    g["guider"]["inputs"]["model"] = ["shift", 0]
    g["noise"]["inputs"]["noise_seed"] = SEED
    g["save"]["inputs"]["filename_prefix"] = "pdmdtest/img"
    return g


def detail_graph(prompt, refs, w, h, steps, sigma0):
    g = pdmd_graph(prompt, refs, w, h, steps)
    g["save_draft"] = {"class_type": "SaveImage", "inputs": {"images": ["frame", 0], "filename_prefix": "pdmdtest/draft"}}
    scale = sigma0 / REGEN_GRID[0]
    g["regen"] = {"class_type": "H3SplitQKVLoraLoader", "inputs": {
        "model": ["unet", 0], "lora_name": REGEN, "strength_model": 1.0}}
    g["rlat"] = {"class_type": "H3StillLatentFromImage", "inputs": {
        "vae": ["vae", 0], "image": ["frame", 0], "width": 2 * w, "height": 2 * h}}
    g["rsig"] = {"class_type": "ManualSigmas", "inputs": {
        "sigmas": ", ".join(f"{s * scale:.6f}" for s in REGEN_GRID[:-1]) + ", 0"}}
    g["rguider"] = {"class_type": "BasicGuider", "inputs": {"model": ["regen", 0], "conditioning": ["cond", 0]}}
    g["rsample"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["noise", 0], "guider": ["rguider", 0], "sampler": ["sel", 0], "sigmas": ["rsig", 0],
        "latent_image": ["rlat", 0]}}
    g["rdecode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["rsample", 0], "vae": ["vae", 0]}}
    g["rframe"] = {"class_type": "ImageFromBatch", "inputs": {"image": ["rdecode", 0], "batch_index": 0, "length": 1}}
    g["save"]["inputs"]["images"] = ["rframe", 0]
    return g


def bot_graph(model, prompt, refs):
    p = {"model": model, "prompt": prompt, "negative": "", "quality": "fast", "seed": SEED,
         "shape": None if refs else "square",
         "refs": [{"file": f"qi21test/{r}.png", "size": Image.open(os.path.join(INPUT, "qi21test", r + ".png")).size}
                  for r in refs]}
    g, _ = graphs.image(p)
    return g


def run(g):
    g = {k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()}
    req = urllib.request.Request(API + "/prompt", json.dumps({"prompt": g}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req))["prompt_id"]
    except urllib.error.HTTPError as e:
        raise SystemExit(e.read().decode()[:3000])
    while True:
        time.sleep(1)
        hist = json.load(urllib.request.urlopen(f"{API}/history/{pid}"))
        if pid in hist:
            st = hist[pid]["status"]
            if st.get("status_str") != "success":
                raise SystemExit(json.dumps(st.get("messages"), indent=1)[:3000])
            stamps = {m[0]: m[1].get("timestamp") for m in st.get("messages", [])}
            secs = (stamps["execution_success"] - stamps["execution_start"]) / 1000
            outs = {k: os.path.join(HOME, "ComfyUI/output", v["images"][0]["subfolder"], v["images"][0]["filename"])
                    for k, v in hist[pid]["outputs"].items() if v.get("images")}
            return outs, secs


def main():
    names = sys.argv[1:] or list(CONFIGS)
    cases = os.environ.get("CASES", ",".join(CASES)).split(",")
    for name in names:
        c = CONFIGS[name]
        os.makedirs(os.path.join(OUT, name), exist_ok=True)
        for case in cases:
            prompt, refs = CASES[case]
            if c["kind"] == "bot":
                g = bot_graph(c["model"], prompt, refs)
                w, h = g["cond"]["inputs"]["width"], g["cond"]["inputs"]["height"]
            else:
                w, h = size_for(c["mp"], aspect(refs))
                g = (detail_graph(prompt, refs, w, h, c["steps"], c["sigma0"]) if c["kind"] == "detail"
                     else pdmd_graph(prompt, refs, w, h, c["steps"], c.get("pruna", False)))
            outs, secs = run(g)
            final = os.path.join(OUT, name, case + ".png")
            os.replace(outs["save"], final)
            if "save_draft" in outs:
                os.replace(outs["save_draft"], os.path.join(OUT, name, case + "_draft.png"))
            fw, fh = Image.open(final).size
            rec = {"config": name, "case": case, "secs": round(secs, 1), "size": [fw, fh], "time": time.strftime("%T")}
            print(json.dumps(rec), flush=True)
            with open(os.path.join(OUT, "results.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")


main()
