#!/usr/bin/env python3
"""Test & benchmark YuE2-3B (and SheetSage2 cover mode) through ComfyUI's API.

Usage:
  ~/ComfyUI/venv/bin/python ~/yue2-test.py [--port 8189] [--mode full|melody|off] [--max-duration 45]
                                           [--seed 42] [--ckpt yue2_3b_fp16.safetensors] [--cover file.wav]
                                           [--format mp3|flac] [--out ~/yue2-out]
"""
import argparse
import json
import math
import os
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid

DEFAULT_STYLE = (
    "English, upbeat indie pop, warm female vocal, bright electric guitars, "
    "punchy drums, melodic bass, 118 BPM, clear diction, polished modern production"
)
DEFAULT_LYRICS = """[Verse]
Morning light across the window
City waking down below
I can hear the streets are calling
Feels like somewhere we should go

[Chorus]
Run with me into the sunlight
Leave the shadows far behind
We don't need to know tomorrow
Tonight the whole world feels alive"""


def build_graph(ckpt, style, lyrics, mode, max_duration, seed, fmt, cover=None, sheetsage="sheetsage2_fp16.safetensors",
                s=None):
    # s: sampling settings (argparse namespace); defaults = the m-a-p / bot settings
    g = {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
    }
    if cover:
        g["ae"] = {"class_type": "AudioEncoderLoader", "inputs": {"audio_encoder_name": sheetsage}}
        g["ref_audio"] = {"class_type": "LoadAudio", "inputs": {"audio": cover}}
        g["abc"] = {"class_type": "SheetSage2AudioToABC", "inputs": {
            "audio_encoder": ["ae", 0], "audio": ["ref_audio", 0], "mode": mode if mode != "off" else "melody",
        }}
        abc_in = ["abc", 0]
        music_mode = mode if mode != "off" else "melody"
    elif mode != "off":
        g["abc"] = {"class_type": "YuE2GenerateABC", "inputs": {
            "clip": ["ckpt", 1], "style": style, "lyrics": lyrics, "seed": seed, "mode": mode,
            "max_abc_tokens": s.abc_max, "temperature": s.abc_temp, "top_p": s.abc_top_p, "top_k": s.abc_top_k,
            "repetition_penalty": 1.005, "penalty_window": 100,
        }}
        abc_in = ["abc", 0]
        music_mode = mode
    else:
        abc_in = ""
        music_mode = "full"

    g["music"] = {"class_type": "YuE2GenerateMusic", "inputs": {
        "clip": ["ckpt", 1], "style": style, "lyrics": lyrics, "abc": abc_in,
        "seed": seed, "mode": music_mode, "max_duration": float(max_duration),
        "temperature": s.music_temp, "top_p": 0.95, "top_k": 100, "repetition_penalty": s.music_rep,
    }}
    if s.cfg is not None:
        g["music"]["inputs"]["cfg_scale"] = s.cfg
    g["neg"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["music", 0]}}
    g["latent"] = {"class_type": "EmptyYuE2LatentAudio", "inputs": {"seconds": ["music", 1], "batch_size": 1}}
    g["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": ["ckpt", 0], "positive": ["music", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": seed, "steps": s.steps, "cfg": 1.0, "sampler_name": s.sampler, "scheduler": "sgm_uniform", "denoise": 1.0,
    }}
    g["decode"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sampler", 0], "vae": ["ckpt", 2]}}
    if fmt == "mp3":
        g["save"] = {"class_type": "SaveAudioMP3", "inputs": {
            "audio": ["decode", 0], "filename_prefix": "yue2_test/song", "quality": "V0",
        }}
    else:
        g["save"] = {"class_type": "SaveAudioAdvanced", "inputs": {
            "audio": ["decode", 0], "filename_prefix": "yue2_test/song", "format": fmt,
        }}
    return g


def vram_monitor(gpu_idx, stop_ev, peak):
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"], text=True, timeout=3
            ).strip()
            mem, util, temp, pwr = [float(x.strip()) for x in out.split(",")]
            if mem > peak["mem"]:
                peak["mem"] = mem
            if temp > peak["temp"]:
                peak["temp"] = temp
            if pwr > peak["pwr"]:
                peak["pwr"] = pwr
        except Exception:
            pass
        stop_ev.wait(0.5)


def analyze_audio(path):
    import av
    import numpy as np
    with av.open(path) as c:
        s = c.streams.audio[0]
        chunks = []
        for frame in c.decode(s):
            arr = frame.to_ndarray()
            if arr.dtype.kind in ("i", "u"):
                info = np.iinfo(arr.dtype)
                arr = arr.astype(np.float32) / max(abs(info.min), info.max)
            else:
                arr = arr.astype(np.float32)
            chunks.append(arr)
        sr = s.rate
        ch = s.channels
    data = np.concatenate(chunks, axis=-1) if chunks else np.zeros((1, 0), dtype=np.float32)
    flat = data.reshape(-1)
    n_bad = int((~np.isfinite(flat)).sum())
    finite = flat[np.isfinite(flat)]
    rms = float(np.sqrt(np.mean(finite ** 2))) if finite.size else 0.0
    peak = float(np.max(np.abs(finite))) if finite.size else 0.0
    clipped = int((np.abs(finite) >= 0.999).sum()) if finite.size else 0
    dur = (data.shape[-1] / sr) if data.ndim > 1 else (data.size / sr / max(1, ch))
    return {
        "duration_s": round(dur, 2),
        "sample_rate": sr,
        "channels": ch,
        "rms_dbfs": round(20 * math.log10(max(rms, 1e-12)), 1),
        "peak_dbfs": round(20 * math.log10(max(peak, 1e-12)), 1),
        "non_finite": n_bad,
        "clipped_samples": clipped,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8189)
    ap.add_argument("--ckpt", default="yue2_3b_fp16.safetensors")
    ap.add_argument("--mode", default="full", choices=["full", "melody", "off"])
    ap.add_argument("--max-duration", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--format", default="mp3", choices=["mp3", "flac", "opus"])
    ap.add_argument("--style", default=DEFAULT_STYLE)
    ap.add_argument("--lyrics", default=DEFAULT_LYRICS)
    ap.add_argument("--cover", default=None)
    ap.add_argument("--out", default=os.path.expanduser("~/yue2-test-out"))
    ap.add_argument("--tag", default="")
    # sampling; --card = the YuE2-RS-FTW-4.6B card's preset (INTEGRATION.md 5) with one guidance for style + lyrics
    ap.add_argument("--card", action="store_true")
    ap.add_argument("--cfg", type=float, default=None, help="music-token CFG (node default: 1.0 = off)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--sampler", default=None)
    ap.add_argument("--music-temp", type=float, default=None)
    ap.add_argument("--music-rep", type=float, default=None)
    ap.add_argument("--abc-temp", type=float, default=None)
    ap.add_argument("--abc-top-p", type=float, default=None)
    ap.add_argument("--abc-top-k", type=int, default=None)
    ap.add_argument("--abc-max", type=int, default=None)
    args = ap.parse_args()
    base = dict(cfg=None, steps=32, sampler="dpm_2", music_temp=1.0, music_rep=1.2,
                abc_temp=0.7, abc_top_p=0.9, abc_top_k=30, abc_max=8192)
    if args.card:  # 48 steps of a 2nd-order multistep solver (theirs: Adams-Bashforth 2), guidance 2.4/1.6 -> 2.0
        base.update(cfg=2.0, steps=48, sampler="dpmpp_2m", music_temp=0.92, music_rep=1.3,
                    abc_temp=0.98, abc_top_p=0.95, abc_top_k=50, abc_max=6144)
    for k, v in base.items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    api = f"http://127.0.0.1:{args.port}"
    gpu_idx = 0 if args.port == 8189 else 1  # GPU 0 = 16 GB, GPU 1 = 32 GB
    graph = build_graph(args.ckpt, args.style, args.lyrics, args.mode, args.max_duration, args.seed, args.format, args.cover, s=args)

    import asyncio
    import aiohttp

    async def run():
        cid = uuid.uuid4().hex
        peak = {"mem": 0.0, "temp": 0.0, "pwr": 0.0}
        stop_ev = threading.Event()
        mon = threading.Thread(target=vram_monitor, args=(gpu_idx, stop_ev, peak), daemon=True)
        mon.start()
        t0 = time.monotonic()
        node_times = {}
        cur_node = None
        cur_t = None
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
            async with s.ws_connect(f"{api}/ws?clientId={cid}", max_msg_size=0) as ws:
                async with s.post(f"{api}/prompt", json={"prompt": graph, "client_id": cid}) as r:
                    j = await r.json()
                    if r.status != 200:
                        raise RuntimeError(f"Prompt rejected: {json.dumps(j, indent=2)}")
                    pid = j["prompt_id"]
                print(f"Queued {pid} on :{args.port} (ckpt={args.ckpt}, mode={args.mode}, max_dur={args.max_duration}s, seed={args.seed})", flush=True)
                last_prog = 0.0
                while True:
                    msg = await ws.receive()
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    m = json.loads(msg.data)
                    t, d = m.get("type"), m.get("data", {})
                    if d.get("prompt_id") != pid:
                        continue
                    now = time.monotonic()
                    if t == "executing":
                        if cur_node is not None:
                            node_times[cur_node] = round(node_times.get(cur_node, 0.0) + now - cur_t, 2)
                        cur_node, cur_t = d.get("node"), now
                        print(f"  [{now - t0:6.1f}s] node: {cur_node}", flush=True)
                        if cur_node is None:
                            break
                    elif t == "progress":
                        if now - last_prog >= 5.0 or d.get("value") == d.get("max"):
                            print(f"  [{now - t0:6.1f}s]   {d.get('node')} {d.get('value')}/{d.get('max')}", flush=True)
                            last_prog = now
                    elif t == "execution_error":
                        raise RuntimeError(f"Error in {d.get('node_type')}: {d.get('exception_message')}\n{''.join(d.get('traceback', []))}")
                    elif t == "execution_success":
                        if cur_node is not None:
                            node_times[cur_node] = round(node_times.get(cur_node, 0.0) + now - cur_t, 2)
                        break

            total = time.monotonic() - t0
            stop_ev.set()
            mon.join(timeout=2)
            async with s.get(f"{api}/history/{pid}") as r:
                hist = (await r.json())[pid]
            os.makedirs(args.out, exist_ok=True)
            saved = []
            for out in hist.get("outputs", {}).values():
                for items in out.values():
                    for f in items if isinstance(items, list) else []:
                        if isinstance(f, dict) and f.get("filename") and f.get("type") == "output":
                            params = {"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": "output"}
                            async with s.get(f"{api}/view", params=params) as r:
                                data = await r.read()
                            ext = os.path.splitext(f["filename"])[1]
                            tag = f"-{args.tag}" if args.tag else ""
                            dst = os.path.join(args.out, f"yue2-{args.mode}-s{args.seed}{tag}{ext}")
                            with open(dst, "wb") as fp:
                                fp.write(data)
                            saved.append((dst, len(data)))

        print(f"\nDONE in {total:.1f}s | peak VRAM {peak['mem']:.0f} MiB | peak temp {peak['temp']:.0f} C | peak power {peak['pwr']:.0f} W")
        print("Node times:", json.dumps(node_times))
        for dst, nbytes in saved:
            stats = analyze_audio(dst)
            print(f"Saved: {dst} ({nbytes / 1024:.0f} KB) | {json.dumps(stats)}")

    asyncio.run(run())


if __name__ == "__main__":
    main()
