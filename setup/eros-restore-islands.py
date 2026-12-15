# 10Eros-Max v1.0 ref2va_orthfix is stock ref2va with other MLPs, but every tensor was saved as bf16, including the
# ones stock keeps in fp32/fp16 (patch projections, output heads, adaln curve table + projections, rope inv_freq).
# Run after to_fp8_scaled.py: for those tensors, every VALUE that is exactly the stock value rounded to bf16 gets the
# unrounded stock value; every other value stays the finetune's own. So nothing the finetune changed is undone: the
# script checks that the result still rounds to the finetune's bf16 bits everywhere. Mixed tensors are stored as fp32
# (the adaln weights, where ~7% of the values aren't rounded stock); the rest is copied byte for byte.
#   python3 eros-restore-islands.py eros_fp8.safetensors stock_fp8.safetensors out.safetensors
import json
import struct
import sys

import torch

DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
src, stock, dst = sys.argv[1:4]


def head(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    return f, json.loads(f.read(n)), 8 + n


def raw(f, base, t):
    f.seek(base + t["data_offsets"][0])
    return f.read(t["data_offsets"][1] - t["data_offsets"][0])


fa, ha, oa = head(src)
fb, hb, ob = head(stock)
meta = ha.pop("__metadata__", None)
use, full, mixed, own, total = {}, 0, 0, 0, 0
for k, t in ha.items():
    s = hb.get(k)
    if t["dtype"] != "BF16" or s is None or s["dtype"] not in ("F32", "F16"):
        continue
    if s["shape"] != t["shape"]:
        sys.exit(f"{k}: shape {t['shape']} vs stock {s['shape']}")
    b = raw(fb, ob, s)
    x = torch.frombuffer(bytearray(raw(fa, oa, t)), dtype=torch.bfloat16)
    y = torch.frombuffer(bytearray(b), dtype=DT[s["dtype"]]).float()
    same = y.to(torch.bfloat16) == x
    total += same.numel()
    if bool(same.all()):
        use[k], full = (s["dtype"], b), full + 1
        continue
    z = torch.where(same, y, x.float())
    if not torch.equal(z.to(torch.bfloat16), x):
        sys.exit(f"{k}: result doesn't round to the finetune's values")
    use[k], mixed, own = ("F32", z.numpy().tobytes()), mixed + 1, own + int((~same).sum())
out, off = {}, 0
for k, t in ha.items():
    n = len(use[k][1]) if k in use else t["data_offsets"][1] - t["data_offsets"][0]
    out[k] = {"dtype": use[k][0] if k in use else t["dtype"], "shape": t["shape"], "data_offsets": [off, off + n]}
    off += n
if meta:
    out["__metadata__"] = meta
blob = json.dumps(out, separators=(",", ":")).encode()
blob += b" " * (-len(blob) % 8)
with open(dst, "wb") as o:
    o.write(struct.pack("<Q", len(blob)) + blob)
    for k, t in ha.items():
        o.write(use[k][1] if k in use else raw(fa, oa, t))
print(f"{full} tensors are exactly rounded stock and got the stock values; {mixed} are mixed "
      f"({own} of {total} values kept from the finetune)")
