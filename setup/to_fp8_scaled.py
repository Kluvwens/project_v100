# Convert an fp16/bf16 .safetensors DiT to ComfyUI's per-tensor scaled fp8 (float8_e4m3fn), copying the
# layer list and "_quantization_metadata" from an official fp8_scaled header of the same architecture (e.g.
# Comfy-Org krea2_turbo_fp8_scaled for Krea 2 finetunes like Kroma). Quantized layers get an fp8 weight plus an
# fp32 scalar weight_scale (dequant = fp8 * scale, scale = amax / 448); everything else is copied unchanged.
# Streams one tensor at a time, so a 26 GB file converts in 32 GB of RAM.
#   python3 to_fp8_scaled.py in.safetensors out.safetensors template_header.json
import json
import struct
import sys

import torch
from safetensors import safe_open

DTYPES = {torch.float16: "F16", torch.bfloat16: "BF16", torch.float32: "F32", torch.float8_e4m3fn: "F8_E4M3",
          torch.int8: "I8", torch.uint8: "U8", torch.int64: "I64", torch.int32: "I32"}
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448

src, dst, template = sys.argv[1], sys.argv[2], sys.argv[3]
tmeta = json.load(open(template))["__metadata__"]
qlayers = json.loads(tmeta["_quantization_metadata"])["layers"]

# per-block attention-kernel picks (e.g. MiniMax-H3-Image's bf16 file: [{"attention": "comfy_kitchen_int8"}]) need
# sm75+ kernels; without them ComfyUI's default attention runs (v100_fp16's FlashAttention-V100 for H3)
DROP_SUFFIX = ".comfy_attention.config"

with safe_open(src, framework="pt", device="cpu") as f:
    keys = [k for k in f.keys() if not k.endswith(DROP_SUFFIX)]
    if len(keys) < len(f.keys()):
        print(f"dropping {len(f.keys()) - len(keys)} *{DROP_SUFFIX} tensors")
    metadata = dict(f.metadata() or {})
    plan, scales, used = [], {}, {}
    for k in keys:
        layer = k[:-len(".weight")] if k.endswith(".weight") else None
        if layer in qlayers:
            t = f.get_tensor(k)
            scales[k] = (t.float().abs().max() / FP8_MAX).clamp(min=1e-12).item()
            plan.append((k, torch.float8_e4m3fn, list(t.shape)))
            plan.append((layer + ".weight_scale", torch.float32, []))
            used[layer] = qlayers[layer]
            del t
        else:
            sl = f.get_slice(k)
            dt = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}.get(sl.get_dtype())
            plan.append((k, dt, list(sl.get_shape())))
    missing = sorted(set(qlayers) - set(used))
    if missing:
        sys.exit(f"template layers not found in source ({len(missing)}), e.g. {missing[:3]}")

    header, offset = {}, 0
    for k, dt, shape in plan:
        n = 1
        for s in shape:
            n *= s
        nbytes = n * torch.empty((), dtype=dt).element_size()
        header[k] = {"dtype": DTYPES[dt], "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    metadata["_quantization_metadata"] = json.dumps({**json.loads(tmeta["_quantization_metadata"]),
                                                     "layers": used})
    header["__metadata__"] = metadata
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)

    worst = 0.0
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(blob)))
        o.write(blob)
        for k, dt, shape in plan:
            if k.endswith(".weight_scale"):
                t = torch.tensor(scales[k[:-len("_scale")]], dtype=torch.float32)
            elif k in scales:
                w = f.get_tensor(k).float()
                t = (w / scales[k]).to(torch.float8_e4m3fn)
                err = ((t.float() * scales[k] - w).norm() / w.norm().clamp(min=1e-12)).item()
                worst = max(worst, err)
                del w
            else:
                t = f.get_tensor(k)
            o.write(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
            del t

print(f"{src} -> {dst}: {len(used)} layers -> scaled fp8, {len(keys) - len(used)} tensors copied; "
      f"worst per-layer relative error {worst:.4f}")
