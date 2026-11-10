# Speed of attention kernel builds under sustained load, one build at a time. bench_tune.py interleaves the builds
# every fraction of a second, so they all run at the same clock; in a real job the GPU sits on its power limit and
# the clock follows the power the one running kernel draws. This runs each build alone for SECS seconds (after a
# warm-in), A B A B, and reports ms per layer with the average watts, SM clock and temperature while it ran.
#   ~/ComfyUI/venv/bin/python sustain.py dumps/attn_0025.pt 40 live=~/h3attn/build/h3_flash_v100.so new=build-s4/s4.so
import importlib.util
import os
import subprocess
import sys
import threading
import time

import torch

dump, secs, specs = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
d = torch.load(os.path.expanduser(dump))
q, k, v = (d[x].to("cuda").unsqueeze(0).contiguous() for x in "qkv")
scale = 128 ** -0.5
variants = []
for sp in specs:
    label, path = sp.split("=", 1)
    path = os.path.expanduser(path)
    spec = importlib.util.spec_from_file_location(os.path.basename(path).split(".")[0], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    variants.append((label, m))


def sample(stop, rows):
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        try:
            rows.append([float(x) for x in out.strip().split(",")])
        except ValueError:
            pass
        stop.wait(1.0)


results = {label: [] for label, _ in variants}
for rnd in range(2):
    for label, m in variants:
        fn = lambda: m.forward(q, k, v, scale, 0, 128)
        t_end = time.perf_counter() + 6  # warm-in: let the power limiter settle on this build
        while time.perf_counter() < t_end:
            fn()
            torch.cuda.synchronize()
        stop, rows = threading.Event(), []
        th = threading.Thread(target=sample, args=(stop, rows))
        th.start()
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < secs:
            for _ in range(4):
                fn()
            torch.cuda.synchronize()
            n += 4
        dt = (time.perf_counter() - t0) / n
        stop.set()
        th.join()
        w, mhz, c = (sum(r[i] for r in rows) / len(rows) for i in range(3))
        results[label].append(dt)
        print(f"round {rnd + 1} {label:10s} {dt * 1000:7.1f} ms/layer   {w:5.1f} W  {mhz:5.0f} MHz  {c:4.1f} C", flush=True)
base = sum(results[variants[0][0]]) / 2
for label, _ in variants:
    t = sum(results[label]) / 2
    print(f"{label:10s} mean {t * 1000:7.1f} ms/layer   x{base / t:.3f} vs {variants[0][0]}")
