# bf16 -> fp16 .safetensors, streamed tensor by tensor; reports values outside fp16's range (clamped) and the
# largest relative change, so a model that doesn't fit fp16 shows up before it's used.
#   python -I bf16_to_fp16.py in.safetensors out.safetensors
import json, struct, sys
import torch
from safetensors import safe_open
src, dst = sys.argv[1], sys.argv[2]
F16MAX = torch.finfo(torch.float16).max
NAMES = {torch.float16: "F16", torch.float32: "F32", torch.uint8: "U8", torch.int64: "I64", torch.int32: "I32"}
with safe_open(src, framework="pt", device="cpu") as f:
    keys = list(f.keys())
    plan, off = {}, 0
    for k in keys:
        sl = f.get_slice(k)
        dt = sl.get_dtype()
        out = torch.float16 if dt == "BF16" else {"F16": torch.float16, "F32": torch.float32, "U8": torch.uint8,
                                                  "I64": torch.int64, "I32": torch.int32}[dt]
        n = 1
        for s in sl.get_shape():
            n *= s
        nb = n * torch.empty((), dtype=out).element_size()
        plan[k] = {"dtype": NAMES[out], "shape": list(sl.get_shape()), "data_offsets": [off, off + nb]}
        off += nb
    meta = dict(f.metadata() or {})
    meta["converted_by"] = "bf16_to_fp16.py"
    plan["__metadata__"] = meta
    blob = json.dumps(plan, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    clamped, worst = 0, 0.0
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(blob)))
        o.write(blob)
        for k in keys:
            t = f.get_tensor(k)
            if t.dtype == torch.bfloat16:
                x = t.float()
                over = (x.abs() > F16MAX).sum().item()
                if over:
                    clamped += over
                    print(f"{k}: {over} values beyond fp16 range (absmax {x.abs().max().item():.3g}), clamped")
                t = x.clamp(-F16MAX, F16MAX).to(torch.float16)
                big = x.abs() > 1e-4  # relative error only where fp16 isn't subnormal
                if big.any():
                    worst = max(worst, ((t.float()[big] - x[big]).abs() / x[big].abs()).max().item())
            o.write(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
print(f"{len(keys)} tensors -> {dst}; {clamped} values clamped; worst relative change (|x|>1e-4) {worst:.2e}")
