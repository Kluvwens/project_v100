# A/B the H3 attention kernel builds against each other at the real H3 shapes (56 heads, D128, fp16).
#   ~/ComfyUI/venv/bin/python bench_tune.py [--s 15475,30300 | --dumps 'dumps/*.pt'] [--reps 5] [--rounds 3]
#       label=path.so[:ktile:qtile] ...
# Variants run interleaved, round after round, so heat and the power cap hit them equally. Prints ms per layer,
# TFLOPS, speed relative to the first variant, and the largest output difference from the first variant.
# --ref also checks every variant against an fp32 reference on 4 heads: max and mean absolute error, and the RMS
# error relative to the RMS of the reference (the number to compare between variants).
# --s uses random tensors; --dumps uses real q/k/v saved by v100_fp16 (V100_ATTN_DUMP), where the softmax is peaky.
import argparse
import glob
import importlib.util
import os
import statistics
import subprocess
import time

GPU32 = "GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3"
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    if GPU32 in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout:
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU32

import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("variants", nargs="+")
p.add_argument("--s", default="15475")
p.add_argument("--dumps", help="glob of attn_NNNN.pt files; replaces --s")
p.add_argument("--reps", type=int, default=5)
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--heads", type=int, default=56)
p.add_argument("--ref", action="store_true")
p.add_argument("--gemm", action="store_true", help="also time a plain fp16 matmul for the card's ceiling")
a = p.parse_args()

D = 128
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
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    sel = f"-i {vis} " if vis else ""
    return os.popen(f"nvidia-smi {sel}--query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv,noheader,nounits").read().strip()


def cases():
    if a.dumps:
        for path in sorted(glob.glob(os.path.expanduser(a.dumps))):
            d = torch.load(path)
            yield os.path.basename(path), tuple(d[x].to("cuda").unsqueeze(0).contiguous() for x in "qkv")
    else:
        torch.manual_seed(0)
        for s in (int(x) for x in a.s.split(",")):
            # H3-like statistics: q/k after RMS norm (unit-ish rows scaled by a learned weight), v wider
            yield f"random S={s}", (torch.randn(1, s, a.heads, D, device="cuda", dtype=torch.float16) * 2.0,
                                    torch.randn(1, s, a.heads, D, device="cuda", dtype=torch.float16) * 2.0,
                                    torch.randn(1, s, a.heads, D, device="cuda", dtype=torch.float16))


summary = {label: [] for label, _ in variants}
for name, (q, k, v) in cases():
    s, heads = q.shape[1], q.shape[2]
    flops = 4 * s * s * D * heads
    print(f"\n{name}  S={s} heads={heads}  ({flops / 1e12:.1f} TFLOP)  start: {temp()}")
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
        ref_rms = ref.pow(2).mean().sqrt().item()
    t0 = statistics.median(times[variants[0][0]])
    for label, _ in variants:
        t = statistics.median(times[label])
        o = outs[label].float()
        line = (f"  {label:14s} {t * 1000:7.1f} ms  {flops / t / 1e12:5.1f} TFLOPS  x{t0 / t:5.3f}"
                f"  spread {100 * (max(times[label]) - min(times[label])) / t:4.1f}%"
                f"  maxdiff vs first {(o - base).abs().max().item():.2e}  finite {bool(torch.isfinite(o).all())}")
        rel = float("nan")
        if ref is not None:
            e = o[:, :, :4] - ref
            rel = e.pow(2).mean().sqrt().item() / ref_rms
            line += f"  vs fp32: max {e.abs().max().item():.2e} mean {e.abs().mean().item():.2e} relRMS {rel:.2e}"
        summary[label].append((t0 / t, rel))
        print(line)
    del q, k, v, outs, base
    torch.cuda.empty_cache()

if len(next(iter(summary.values()))) > 1:
    print("\nover all cases: speed vs first (min / median / max), relRMS error vs fp32 (median / max)")
    for label, rows in summary.items():
        sp, er = [r[0] for r in rows], [r[1] for r in rows]
        print(f"  {label:14s} x{min(sp):.3f} / x{statistics.median(sp):.3f} / x{max(sp):.3f}"
              f"    {statistics.median(er):.2e} / {max(er):.2e}")

if a.gemm:
    x = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
    y = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
    x @ y
    t = timed(lambda: x @ y, 20)
    print(f"\nplain fp16 matmul 8192^3: {2 * 8192 ** 3 / t / 1e12:.1f} TFLOPS   {temp()}")
