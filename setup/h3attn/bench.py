# Check h3_flash_v100 against PyTorch SDPA, then time both at H3 shapes (56 heads, D128, fp16).
#   ~/ComfyUI/venv/bin/python ~/h3attn/bench.py
import glob
import importlib.util
import os
import time

import torch
import torch.nn.functional as F

path = glob.glob(os.path.expanduser("~/h3attn/build/h3_flash_v100*.so"))[0]
spec = importlib.util.spec_from_file_location("h3_flash_v100", path)
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)

H, D = 56, 128
scale = D ** -0.5


def sdpa(q, k, v):  # BSND in/out
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def rand(s, mag=1.0):
    return torch.randn(1, s, H, D, device="cuda", dtype=torch.float16) * mag


print("correctness (vs fp32 reference on 4 heads, then vs SDPA on all heads)")
for s in (63, 777, 1024, 4099, 12345):
    for mag in (1.0, 4.0):
        q, k, v = rand(s, mag), rand(s, mag), rand(s)
        out = fa.forward(q, k, v, scale)
        ref32 = F.scaled_dot_product_attention(*(t[:, :, :4].transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
        err32 = (out[:, :, :4].float() - ref32).abs().max().item()
        errsd = (out.float() - sdpa(q, k, v).float()).abs().max().item()
        print(f"  S={s:6d} |qk|x{mag}: max err vs fp32 {err32:.2e}, vs SDPA {errsd:.2e}, finite {torch.isfinite(out).all().item()}")


def bench(fn, n=3):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


print("speed")
for s in (15300, 31000):
    q, k, v = rand(s), rand(s), rand(s)
    fl = 4 * s * s * D * H
    for name, fn in (("SDPA", lambda: sdpa(q, k, v)),
                     ("FA-V100 q64", lambda: fa.forward(q, k, v, scale)),
                     ("FA-V100 q128", lambda: fa.forward(q, k, v, scale, 0, 128))):
        dt = bench(fn)
        print(f"  S={s} {name:13s}: {dt*1000:7.0f} ms/layer  {fl/dt/1e12:5.1f} TFLOPS  x50 = {dt*50:5.1f} s/step")
