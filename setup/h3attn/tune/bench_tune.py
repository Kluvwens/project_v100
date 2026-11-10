# A/B the H3 attention kernel builds against each other at the real H3 shapes (56 heads, D128, fp16).
#   ~/ComfyUI/venv/bin/python bench_tune.py [--s 15475,30300] [--reps 5] [--rounds 3] label=path.so[:ktile:qtile] ...
# Variants run interleaved, round after round, so heat and the power cap hit them equally. Prints ms per layer,
# TFLOPS, speed relative to the first variant, and the largest output difference from the first variant.
# With --ref it also checks every variant against an fp32 reference on a few heads.
import argparse
import importlib.util
import os
import statistics
import time

import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("variants", nargs="+")
p.add_argument("--s", default="15475,30300")
p.add_argument("--reps", type=int, default=5)
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--heads", type=int, default=56)
p.add_argument("--ref", action="store_true")
p.add_argument("--gemm", action="store_true", help="also time a plain fp16 matmul for the card's ceiling")
a = p.parse_args()

H, D = a.heads, 128
scale = D ** -0.5
mods = {}


def load(path):
    path = os.path.expanduser(path)
    if path not in mods:
        name = os.path.basename(path).split(".")[0]
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mods[path] = m
    return mods[path]


variants = []
for v in a.variants:
    label, rest = v.split("=", 1)
    parts = rest.split(":")
    mod = load(parts[0])
    kt = int(parts[1]) if len(parts) > 1 else 0
    qt = int(parts[2]) if len(parts) > 2 else 128
    variants.append((label, lambda q, k, v_, mod=mod, kt=kt, qt=qt: mod.forward(q, k, v_, scale, kt, qt)))


def timed(fn, reps):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def temp():
    return os.popen("nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv,noheader,nounits").read().strip()


torch.manual_seed(0)
for s in (int(x) for x in a.s.split(",")):
    # H3-like statistics: q/k after RMS norm (unit-ish rows scaled by a learned weight), v wider
    q = torch.randn(1, s, H, D, device="cuda", dtype=torch.float16) * 2.0
    k = torch.randn(1, s, H, D, device="cuda", dtype=torch.float16) * 2.0
    v = torch.randn(1, s, H, D, device="cuda", dtype=torch.float16)
    flops = 4 * s * s * D * H
    print(f"\nS={s} heads={H}   ({flops / 1e12:.1f} TFLOP per layer)   start: {temp()}")
    outs = {}
    for label, fn in variants:  # warm up + keep outputs for the accuracy check (on the CPU: ComfyUI holds most VRAM)
        outs[label] = fn(q, k, v).cpu()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = outs[variants[0][0]].float()
    times = {label: [] for label, _ in variants}
    for _ in range(a.rounds):
        for label, fn in variants:
            times[label].append(timed(lambda: fn(q, k, v), a.reps))
    ref = None
    if a.ref:
        hs = slice(0, 4)
        ref = F.scaled_dot_product_attention(
            *(t[:, :, hs].transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2).cpu()
    t0 = statistics.median(times[variants[0][0]])
    for label, _ in variants:
        t = statistics.median(times[label])
        o = outs[label].float()
        line = (f"  {label:22s} {t * 1000:8.1f} ms  {flops / t / 1e12:5.1f} TFLOPS  x{t0 / t:5.3f}"
                f"  spread {100 * (max(times[label]) - min(times[label])) / t:4.1f}%"
                f"  maxdiff vs first {(o - base).abs().max().item():.2e}  finite {bool(torch.isfinite(o).all())}")
        if ref is not None:
            e = (o[:, :, :4] - ref).abs()
            line += f"  vs fp32: max {e.max().item():.2e} mean {e.mean().item():.2e}"
        print(line)
    print(f"  end: {temp()}")
    del q, k, v, outs, base
    torch.cuda.empty_cache()

if a.gemm:
    x = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
    y = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
    x @ y
    t = timed(lambda: x @ y, 20)
    print(f"\nplain fp16 matmul 8192^3: {2 * 8192 ** 3 / t / 1e12:.1f} TFLOPS   {temp()}")
