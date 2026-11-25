# Turn a ComfyUI int8_convrot file (Kijai's quants: int8 weights with a per-row weight_scale, Hadamard-rotated in
# groups, a .comfy_quant tag per layer) back into plain fp16 weights, with comfy-kitchen's own eager dequantizer
# (dequantize_int8_convrot_weight: int8 x scale, then the rotation undone). Every other tensor is copied as is.
# On the V100 (sm_70) ComfyUI runs int8 layers through comfy-kitchen's eager backend; plain fp16 avoids that.
# Made 2026-11-11 for minimax_h3_lynnreal_light_vae_int8_convrot (LynnReal light VAE).
#   ~/ComfyUI/venv/bin/python -I int8-convrot-to-fp16.py in.safetensors out.safetensors
import json
import sys

import torch
from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight, dequantize_int8_simple
from safetensors import safe_open
from safetensors.torch import save_file

src, dst = sys.argv[1], sys.argv[2]
out, n_q = {}, 0
with safe_open(src, "pt") as f:
    keys = list(f.keys())
    meta = {k: v for k, v in (f.metadata() or {}).items() if "quant" not in k}
    layers = {k[:-len(".comfy_quant")] for k in keys if k.endswith(".comfy_quant")}
    for k in keys:
        layer = k.rsplit(".", 1)[0]
        if layer in layers and k.rsplit(".", 1)[1] in ("comfy_quant", "weight_scale"):
            continue  # folded into the weight below
        t = f.get_tensor(k)
        if layer in layers and k.endswith(".weight"):
            q = json.loads(bytes(f.get_tensor(layer + ".comfy_quant").tolist()).decode())
            scale = f.get_tensor(layer + ".weight_scale")
            if q.get("format") != "int8_tensorwise":
                sys.exit(f"{layer}: unsupported format {q}")
            w = (dequantize_int8_convrot_weight(t, scale, q["convrot_groupsize"]) if q.get("convrot")
                 else dequantize_int8_simple(t, scale))
            t = w.float().clamp(-65504, 65504).half()
            n_q += 1
        out[k] = t.contiguous()
save_file(out, dst, metadata=meta)
print(f"{src} -> {dst}: {n_q} int8 layers -> fp16, {len(out)} tensors")
