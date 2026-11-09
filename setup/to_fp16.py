# Convert a bf16 .safetensors checkpoint to fp16 for the V100 (no native bf16), one tensor at a time so a
# 26 GB file converts inside 32 GB of RAM. F32/int tensors are copied unchanged; metadata is kept.
# A bf16 tensor with values beyond fp16's range (|x| > 65504) stays bf16 and is reported, so nothing is
# silently clipped; values that underflow to zero in fp16 are counted.
#   ~/ComfyUI/venv/bin/python to_fp16.py in.safetensors out.safetensors
import json
import struct
import sys

import torch
from safetensors import safe_open

DTYPES = {torch.float16: "F16", torch.bfloat16: "BF16", torch.float32: "F32", torch.float64: "F64",
          torch.int8: "I8", torch.uint8: "U8", torch.int16: "I16", torch.int32: "I32", torch.int64: "I64",
          torch.bool: "BOOL", torch.float8_e4m3fn: "F8_E4M3", torch.float8_e5m2: "F8_E5M2"}
FP16_MAX = torch.finfo(torch.float16).max

src, dst = sys.argv[1], sys.argv[2]
with safe_open(src, framework="pt", device="cpu") as f:
    keys = list(f.keys())
    metadata = f.metadata() or {}

    # pass 1: decide each tensor's output dtype (needs the values for the overflow check)
    plan, overflow, underflow, converted = {}, [], 0, 0
    for k in keys:
        t = f.get_tensor(k)
        out = t.dtype
        if t.dtype == torch.bfloat16:
            amax = t.abs().max().item() if t.numel() else 0.0
            if amax > FP16_MAX:
                overflow.append((k, amax))
            else:
                out = torch.float16
                converted += 1
                underflow += int(((t != 0) & (t.to(torch.float16) == 0)).sum())
        plan[k] = (out, list(t.shape), t.numel() * torch.empty((), dtype=out).element_size())
        del t

    header, offset = {}, 0
    for k in keys:
        out, shape, nbytes = plan[k]
        header[k] = {"dtype": DTYPES[out], "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    if metadata:
        header["__metadata__"] = metadata
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)

    # pass 2: stream the tensors out in header order
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(blob)))
        o.write(blob)
        for k in keys:
            t = f.get_tensor(k).to(plan[k][0]).contiguous()
            o.write(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
            del t

print(f"{src} -> {dst}")
print(f"  tensors: {len(keys)}, bf16->fp16: {converted}, kept bf16 (would overflow fp16): {len(overflow)}")
for k, amax in overflow:
    print(f"    {k}: max |x| = {amax:.4g}")
print(f"  nonzero values that become 0 in fp16 (below ~6e-8): {underflow}")
