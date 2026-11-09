# Decode an int8_tensorwise (optionally ConvRot) checkpoint, e.g. a MOSS-Image mix released only as int8_convrot,
# into a plain fp16 file with the exact tensor list and dtypes of an existing fp16 file of the same architecture
# (for MOSS: moss_image_sft_fp16), so sm_70 can run it (no torch._int_mm). int8 weights are decoded with
# comfy_kitchen's eager math (row scale, then the Hadamard rotation is undone) in fp32, then rounded to the
# template's dtype; a value beyond fp16's range aborts the run instead of being clipped. Also prints how far each
# weight is from the template's weight, as a check that the file really is a different model.
# Streams one tensor at a time.
#   python -I int8_to_fp16.py in_int8.safetensors out_fp16.safetensors template_fp16.safetensors
import json
import statistics
import struct
import sys

import torch
from safetensors import safe_open
from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight, dequantize_int8_simple

DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64, "I32": torch.int32}
FP16_MAX = torch.finfo(torch.float16).max

src, dst, template = sys.argv[1], sys.argv[2], sys.argv[3]


def header(path):
    with open(path, "rb") as fh:
        return json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))


th = header(template)
tmeta = th.pop("__metadata__", None) or {}
keys = list(th)

with safe_open(src, framework="pt", device="cpu") as f, safe_open(template, framework="pt", device="cpu") as t:
    smeta = dict(f.metadata() or {})
    qlayers = json.loads(smeta.pop("_quantization_metadata", '{"layers": {}}'))["layers"]
    skeys = set(f.keys())
    # source keys may carry a prefix the template lacks (or the other way round)
    prefix = ""
    if keys[0] not in skeys:
        for p in ("model.diffusion_model.", "diffusion_model.", "model."):
            if p + keys[0] in skeys:
                prefix = p
                break
    print(f"source prefix: {prefix!r}; {len(qlayers)} int8 layers; formats "
          f"{sorted({c['format'] for c in qlayers.values()})}")

    def qconf(k):
        """Quantization config of template key k's layer, or None. The metadata may name layers with or without
        the tensors' prefix (Star Ultimate Model Converter leaves it off)."""
        if not k.endswith(".weight"):
            return None
        layer = k[:-len(".weight")]
        return qlayers.get(prefix + layer) or qlayers.get(layer)

    def logical(k):
        """Source tensor for template key k in fp32, decoding int8 layers."""
        sk = prefix + k
        conf = qconf(k)
        if conf is None:
            if f.get_slice(sk).get_dtype() in ("I8", "U8"):
                sys.exit(f"{sk}: int8 tensor without a quantization config")
            return f.get_tensor(sk).float()
        if conf["format"] != "int8_tensorwise":
            sys.exit(f"{sk}: unsupported format {conf['format']}")
        q, scale = f.get_tensor(sk), f.get_tensor(sk + "_scale").float()
        if conf.get("convrot"):
            return dequantize_int8_convrot_weight(q, scale, int(conf.get("convrot_groupsize", 256)))
        return dequantize_int8_simple(q, scale)

    # fixed buffers (e.g. MOSS rope.bands) may be left out of a release; take those from the template
    FIXED = ("rope.bands",)
    missing = [k for k in keys if prefix + k not in skeys]
    from_template = [k for k in missing if k.endswith(FIXED)]
    if from_template:
        print(f"copied from template (fixed buffers): {from_template}")
    missing = [k for k in missing if k not in from_template]
    if missing:
        sys.exit(f"{len(missing)} template tensors missing from source, e.g. {missing[:5]}")
    bookkeeping = {p + l + s for l in qlayers for p in ("", prefix)
                   for s in (".weight_scale", ".comfy_quant", ".input_scale")}
    extra = sorted(skeys - {prefix + k for k in keys} - bookkeeping)
    if extra:
        print(f"note: {len(extra)} source tensors not in template are dropped, e.g. {extra[:5]}")

    out, offset = {}, 0
    for k in keys:
        n = 1
        for s in th[k]["shape"]:
            n *= s
        nbytes = n * torch.empty((), dtype=DTYPES[th[k]["dtype"]]).element_size()
        out[k] = {"dtype": th[k]["dtype"], "shape": th[k]["shape"], "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    meta = {k: v for k, v in smeta.items() if k != "_quantization_metadata"}
    meta["converted_by"] = "int8_to_fp16.py (layout from " + template.rsplit("/", 1)[-1] + ")"
    out["__metadata__"] = meta
    blob = json.dumps(out, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)

    moved, decoded = {}, 0
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(blob)))
        o.write(blob)
        for i, k in enumerate(keys):
            dt = DTYPES[th[k]["dtype"]]
            w = t.get_tensor(k).float() if k in from_template else logical(k)
            if list(w.shape) != th[k]["shape"]:
                sys.exit(f"{k}: shape {list(w.shape)} != template {th[k]['shape']}")
            if k not in from_template and qconf(k):
                decoded += 1
            if dt == torch.float16 and w.numel() and w.abs().max().item() > FP16_MAX:
                sys.exit(f"{k}: max |x| {w.abs().max().item():.4g} overflows fp16")
            if dt.is_floating_point and w.numel() > 1:
                base = t.get_tensor(k).float()
                kind = k.split(".")[-2] if k.endswith((".weight", ".bias")) else k.split(".")[-1]
                moved.setdefault(kind, []).append(((w - base).norm() / base.norm().clamp(min=1e-12)).item())
                del base
            x = w.to(dt).contiguous()
            o.write(x.reshape(-1).view(torch.uint8).numpy().tobytes() if x.numel() else b"")
            if i % 100 == 0:
                print(f"  {i}/{len(keys)}", flush=True)
            del w, x

print(f"{src} -> {dst}: {len(keys)} tensors, {decoded} decoded from int8")
print("relative distance from template weights, median / max per layer kind "
      "(int8 rounding alone is ~0.005-0.01):")
for kind, v in sorted(moved.items()):
    print(f"  {kind:16s} n={len(v):4d} {statistics.median(v):.4f} / {max(v):.4f}")
