# D256 feasibility probe (tune/NOTES-d256.md): the D256 build of the FlashAttention-V100 kernel against an fp32
# reference and against PyTorch SDPA at Ideogram 4.6's attention shape (B=1, 18 heads, D256, fp16, no mask).
#   ~/ComfyUI/venv/bin/python bench_d256.py build-d256/d256.so [--check] [--speed] [--s 4300,8400,16600] [--qt 64]
# --check: relative RMS / max error vs fp32 on random data at many lengths incl. odd tails (and vs SDPA).
# --speed: interleaved timing, kernel vs SDPA (alternating every few calls; for job-level numbers use --sustain).
# --sustain SECS: each of SDPA / kernel alone for SECS seconds per length, A B A B, with watts, clock, temperature.
import argparse
import importlib.util
import os
import statistics
import subprocess
import threading
import time

GPU32 = "GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3"
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU32

import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("so")
p.add_argument("--check", action="store_true")
p.add_argument("--speed", action="store_true")
p.add_argument("--sustain", type=float, default=0)
p.add_argument("--s", default="4300,8400,16600")
p.add_argument("--qt", default="64", help="query tiles to test, comma-separated (32, 64)")
p.add_argument("--heads", type=int, default=18)
p.add_argument("--dim", type=int, default=256)
a = p.parse_args()

path = os.path.expanduser(a.so)
spec = importlib.util.spec_from_file_location(os.path.basename(path).split(".")[0], path)
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)
H, D = a.heads, a.dim
scale = D ** -0.5
qtiles = [int(x) for x in a.qt.split(",")]

for info in fa.info():
    print("kernel", info)


def sdpa(q, k, v):  # BSND in/out, like ComfyUI's optimized_attention after its own transposes
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def rand(s, mag=1.0, heads=H):
    return torch.randn(1, s, heads, D, device="cuda", dtype=torch.float16) * mag


if a.check:
    print("correctness vs fp32 reference (4 heads) and vs SDPA (all heads)")
    worst = 0.0
    for s in (1, 63, 64, 65, 127, 129, 777, 1024, 4099, 4300, 8400):
        for mag in (1.0, 2.0, 4.0):
            q, k, v = rand(s, mag), rand(s, mag), rand(s)
            ref = F.scaled_dot_product_attention(
                *(t[:, :, :4].transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
            ref_rms = ref.pow(2).mean().sqrt().item()
            sd = sdpa(q, k, v).float()
            sd_rel = (sd[:, :, :4] - ref).pow(2).mean().sqrt().item() / ref_rms
            for qt in qtiles:
                out = fa.forward(q, k, v, scale, 0, qt).float()
                e = out[:, :, :4] - ref
                rel = e.pow(2).mean().sqrt().item() / ref_rms
                worst = max(worst, rel)
                ok = bool(torch.isfinite(out).all()) and rel < 2e-3
                print(f"  S={s:5d} |qk|x{mag:.0f} q{qt}: relRMS vs fp32 {rel:.2e} (SDPA {sd_rel:.2e})"
                      f"  max {e.abs().max().item():.2e}  maxdiff vs SDPA {(out - sd).abs().max().item():.2e}"
                      f"  finite {ok}")
                assert ok, (s, mag, qt, rel)
    # strided q/k/v views split from one packed projection, as some models produce
    s = 777
    packed = torch.randn(1, s, 3 * H * D, device="cuda", dtype=torch.float16)
    qs, ks, vs = (t.view(1, s, H, D) for t in packed.split(H * D, dim=-1))
    out = fa.forward(qs, ks, vs, scale, 0, qtiles[0]).float()
    err = (out - sdpa(qs, ks, vs).float()).abs().max().item()
    print(f"  strided views S={s}: max diff vs SDPA {err:.2e}")
    assert err < 2e-2
    for broadcast in (False, True):
        q = torch.randn(2, 193, H, D, device="cuda", dtype=torch.float16)
        k, v = (torch.randn(1 if broadcast else 2, 317, H, D, device="cuda",
                            dtype=torch.float16).expand(2, -1, -1, -1) for _ in range(2))
        ref = sdpa(q, k, v).float()
        for qt in qtiles:
            out = fa.forward(q, k, v, scale, 0, qt).float()
            err = (out - ref).abs().max().item()
            print(f"  batch=2 Q=193 KV=317 broadcast={broadcast} q{qt}: max diff vs SDPA {err:.2e}")
            assert err < 2e-2
    print(f"worst relRMS vs fp32: {worst:.2e}")


def timed(fn, reps):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def gpu_state():
    out = subprocess.run(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0],
                          "--query-gpu=power.draw,clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [float(x) for x in out.strip().split(",")]


lengths = [int(x) for x in a.s.split(",")]
if a.speed:
    print("interleaved speed (median of 5 rounds)")
    for s in lengths:
        torch.manual_seed(0)
        q, k, v = rand(s, 2.0), rand(s, 2.0), rand(s)
        flops = 4 * s * s * D * H
        reps = max(3, int(2e12 / flops))
        fns = [("SDPA", lambda: sdpa(q, k, v))] + [
            (f"FA-D256 q{qt}", lambda qt=qt: fa.forward(q, k, v, scale, 0, qt)) for qt in qtiles]
        for _, fn in fns:
            fn()
        times = {n: [] for n, _ in fns}
        for _ in range(5):
            for n, fn in fns:
                times[n].append(timed(fn, reps))
        t0 = statistics.median(times["SDPA"])
        for n, _ in fns:
            t = statistics.median(times[n])
            print(f"  S={s:5d} {n:12s} {t * 1000:7.2f} ms  {flops / t / 1e12:5.1f} TFLOPS  x{t0 / t:.2f} vs SDPA")

if a.sustain:
    print(f"sustained: each alone for {a.sustain:.0f} s after a 6 s warm-in, A B A B")

    def sample(stop, rows):
        while not stop.is_set():
            try:
                rows.append(gpu_state())
            except ValueError:
                pass
            stop.wait(1.0)

    for s in lengths:
        torch.manual_seed(0)
        q, k, v = rand(s, 2.0), rand(s, 2.0), rand(s)
        flops = 4 * s * s * D * H
        fns = [("SDPA", lambda: sdpa(q, k, v))] + [
            (f"FA-D256 q{qt}", lambda qt=qt: fa.forward(q, k, v, scale, 0, qt)) for qt in qtiles]
        res = {n: [] for n, _ in fns}
        for rnd in range(2):
            for n, fn in fns:
                t_end = time.perf_counter() + 6
                while time.perf_counter() < t_end:
                    fn()
                    torch.cuda.synchronize()
                stop, rows = threading.Event(), []
                th = threading.Thread(target=sample, args=(stop, rows))
                th.start()
                cnt, t0 = 0, time.perf_counter()
                while time.perf_counter() - t0 < a.sustain:
                    for _ in range(4):
                        fn()
                    torch.cuda.synchronize()
                    cnt += 4
                dt = (time.perf_counter() - t0) / cnt
                stop.set()
                th.join()
                w, mhz, c = (sum(r[i] for r in rows) / len(rows) for i in range(3))
                res[n].append(dt)
                print(f"  S={s:5d} round {rnd + 1} {n:12s} {dt * 1000:7.2f} ms  {flops / dt / 1e12:5.1f} TFLOPS"
                      f"   {w:5.1f} W {mhz:5.0f} MHz {c:4.1f} C", flush=True)
        t0 = statistics.mean(res["SDPA"])
        for n, _ in fns:
            t = statistics.mean(res[n])
            print(f"  S={s:5d} mean {n:12s} {t * 1000:7.2f} ms  {flops / t / 1e12:5.1f} TFLOPS  x{t0 / t:.2f} vs SDPA")
