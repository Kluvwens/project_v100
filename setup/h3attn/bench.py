# Check h3_flash_v100 against PyTorch SDPA, then time both at H3 shapes (56 heads, D128, fp16).
#   ~/ComfyUI/venv/bin/python ~/h3attn/bench.py
import glob
import importlib.util
import os
import subprocess
import time

GPU32 = "GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3"
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    if GPU32 in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout:
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU32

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


print("correctness (vs fp32 reference on 4 heads, then vs SDPA on all heads; q64 and production q128)")
for s in (63, 777, 1024, 4099, 12345):
    for mag in (1.0, 4.0):
        q, k, v = rand(s, mag), rand(s, mag), rand(s)
        ref32 = F.scaled_dot_product_attention(*(t[:, :, :4].transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
        refsd = sdpa(q, k, v).float()
        for qt in (64, 128):
            out = fa.forward(q, k, v, scale, 0, qt)
            err32 = (out[:, :, :4].float() - ref32).abs().max().item()
            errsd = (out.float() - refsd).abs().max().item()
            ok = torch.isfinite(out).all().item() and err32 < 2e-2
            print(f"  S={s:6d} |qk|x{mag} q{qt:<3d}: max err vs fp32 {err32:.2e}, vs SDPA {errsd:.2e}, finite {ok}")
            assert ok, f"failed correctness for S={s} mag={mag} q{qt}: err32={err32}"

# Strided QKV views (production layout from qkv_proj.split) and B>1 (contiguous + broadcast stride(0)==0)
print("layout & batch checks (strided QKV views, B=2 contiguous, B=2 broadcast stride(0)==0)")
for s in (777, 4099):
    packed = torch.randn(1, s, 3 * H * D, device="cuda", dtype=torch.float16)
    qs, ks, vs = (t.view(1, s, H, D) for t in packed.split(H * D, dim=-1))
    assert qs.stride(1) == 3 * H * D and not qs.is_contiguous()
    ref = sdpa(qs, ks, vs).float()
    for qt in (64, 128):
        out = fa.forward(qs, ks, vs, scale, 0, qt)
        err = (out.float() - ref).abs().max().item()
        print(f"  strided S={s:4d} q{qt:<3d}: max err vs SDPA {err:.2e}")
        assert torch.isfinite(out).all() and err < 2e-2
for label, make_b in (
    ("B=2 contiguous", lambda: (torch.randn(2, 513, 8, D, device="cuda", dtype=torch.float16),
                                torch.randn(2, 513, 8, D, device="cuda", dtype=torch.float16),
                                torch.randn(2, 513, 8, D, device="cuda", dtype=torch.float16))),
    ("B=2 broadcast k/v (stride0==0)", lambda: (torch.randn(2, 513, 8, D, device="cuda", dtype=torch.float16),
                                                torch.randn(1, 513, 8, D, device="cuda", dtype=torch.float16).expand(2, -1, -1, -1),
                                                torch.randn(1, 513, 8, D, device="cuda", dtype=torch.float16).expand(2, -1, -1, -1))),
):
    qb, kb, vb = make_b()
    ref = sdpa(qb, kb, vb).float()
    for qt in (64, 128):
        out = fa.forward(qb, kb, vb, scale, 0, qt)
        err = (out.float() - ref).abs().max().item()
        print(f"  {label:30s} q{qt:<3d}: max err vs SDPA {err:.2e}")
        assert torch.isfinite(out).all() and err < 2e-2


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
