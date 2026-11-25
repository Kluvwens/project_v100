# Decode-only benchmark for H3 video VAEs, outside the ComfyUI server (ask it to /free first so the GPU is empty):
# loads the VAE with ComfyUI's own code, decodes a random 5 s portrait latent (24 x 37 x 54 x 30) twice, prints the
# warm time and the top CUDA ops of a profiled run. 2026-11-11, LynnReal light VAE speed hunt.
#   cd ~/ComfyUI && venv/bin/python -I ~/vae-bench.py models/vae/<file> [frames=124] [w=480] [h=864]
import os
import sys
import time

sys.path.insert(0, os.path.expanduser("~/ComfyUI"))
sys.argv = [sys.argv[0]] + sys.argv[1:]
import torch  # noqa: E402

import comfy.model_management as mm  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402

path = sys.argv[1]
frames, w, h = (int(x) for x in (sys.argv[2:5] + ["124", "480", "864"][len(sys.argv[2:5]):]))
t = (frames - 5) // 17 * 5 + 2 if frames > 1 else 1
sd, meta = comfy.utils.load_torch_file(path, return_metadata=True)
vae = comfy.sd.VAE(sd=sd, metadata=meta)
lat = torch.randn(1, 24, t, h // 16, w // 16)
print(f"{os.path.basename(path)}: latent {list(lat.shape)}, vae dtype {vae.vae_dtype}")
for i in range(2):
    torch.cuda.synchronize()
    t0 = time.time()
    img = vae.decode(lat)
    torch.cuda.synchronize()
    print(f"  decode {i + 1}: {time.time() - t0:.2f} s -> {list(img.shape)}, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
if os.environ.get("PROFILE", "1") == "1":
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        vae.decode(lat)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=60))
