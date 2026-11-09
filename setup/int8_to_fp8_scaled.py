# Requantize an int8_tensorwise (optionally ConvRot) DiT, e.g. the DaSiWa H3 finetunes made with dasiwa-quant-station,
# to ComfyUI's per-tensor scaled fp8 so it runs on sm_70 (no torch._int_mm). The output copies the exact tensor list,
# dtypes, comfy_quant configs and input_scales of an existing fp8_scaled file of the same architecture (for H3:
# minimax_h3_ref2va_pruned_fp8_scaled). int8 weights are decoded with comfy_kitchen's eager math (row scale, then the
# Hadamard rotation is undone), then rounded to fp8 with scale = amax / 448. Also prints how far each weight moved
# from the template's (base model) weight, as a sanity check that the file really is a finetune.
# Streams one tensor at a time.
#   python -I int8_to_fp8_scaled.py in_int8.safetensors out_fp8_scaled.safetensors template_fp8_scaled.safetensors
import json
import statistics
import struct
import sys

import torch
from safetensors import safe_open
from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight, dequantize_int8_simple

DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn,
          "U8": torch.uint8, "I8": torch.int8}
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448

src, dst, template = sys.argv[1], sys.argv[2], sys.argv[3]


def header(path):
    with open(path, "rb") as fh:
        return json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))


th = header(template)
th.pop("__metadata__", None)
keys = sorted(th)  # alphabetical puts X.weight before X.weight_scale, which needs the weight's amax

with safe_open(src, framework="pt", device="cpu") as f, safe_open(template, framework="pt", device="cpu") as t:
    smeta = dict(f.metadata() or {})
    qlayers = json.loads(smeta.pop("_quantization_metadata", '{"layers": {}}'))["layers"]
    skeys = set(f.keys())

    def logical(k):
        """Source tensor k in full precision, decoding int8 layers."""
        layer = k[:-len(".weight")]
        conf = qlayers.get(layer)
        if conf is None:
            return f.get_tensor(k)
        if conf["format"] != "int8_tensorwise":
            sys.exit(f"{layer}: unsupported format {conf['format']}")
        q, scale = f.get_tensor(k), f.get_tensor(layer + ".weight_scale")
        if conf.get("convrot"):
            return dequantize_int8_convrot_weight(q, scale.float(), int(conf.get("convrot_groupsize", 256)))
        return dequantize_int8_simple(q, scale.float())

    # every template tensor must come from the source, except the fp8 bookkeeping copied from the template
    copied = {k for k in keys if k.endswith((".comfy_quant", ".input_scale"))}
    missing = [k for k in keys if k not in copied and not k.endswith(".weight_scale") and k not in skeys]
    if missing:
        sys.exit(f"{len(missing)} template tensors missing from source, e.g. {missing[:3]}")
    fp8 = [k for k in keys if th[k]["dtype"] == "F8_E4M3"]
    for k in fp8:
        conf = json.loads(bytes(t.get_tensor(k[:-len(".weight")] + ".comfy_quant").tolist()))
        if conf["format"] != "float8_e4m3fn":
            sys.exit(f"{k}: template format {conf['format']} not handled")
    extra = sorted(skeys - set(keys) - {l + s for l in qlayers for s in (".weight_scale", ".comfy_quant")})
    if extra:
        print(f"note: {len(extra)} source tensors not in template are dropped, e.g. {extra[:3]}")

    out, offset = {}, 0
    for k in keys:
        n = 1
        for s in th[k]["shape"]:
            n *= s
        nbytes = n * torch.empty((), dtype=DTYPES[th[k]["dtype"]]).element_size()
        out[k] = {"dtype": th[k]["dtype"], "shape": th[k]["shape"], "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    smeta["converted_by"] = "int8_to_fp8_scaled.py (layout from " + template.rsplit("/", 1)[-1] + ")"
    out["__metadata__"] = smeta
    blob = json.dumps(out, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)

    worst, moved, pending_scale = 0.0, {}, {}
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(blob)))
        o.write(blob)
        for i, k in enumerate(keys):
            dt = DTYPES[th[k]["dtype"]]
            if k in copied:
                x = t.get_tensor(k)
            elif k.endswith(".weight_scale"):
                x = pending_scale.pop(k)
            elif dt == torch.float8_e4m3fn:
                w = logical(k).float()
                scale = (w.abs().max() / FP8_MAX).clamp(min=1e-12)
                x = (w / scale).to(torch.float8_e4m3fn)
                pending_scale[k + "_scale"] = scale.reshape(th[k + "_scale"]["shape"])
                worst = max(worst, ((x.float() * scale - w).norm() / w.norm().clamp(min=1e-12)).item())
                base = t.get_tensor(k).float() * t.get_tensor(k + "_scale").float()
                kind = k.split(".")[-2]
                moved.setdefault(kind, []).append(((w - base).norm() / base.norm().clamp(min=1e-12)).item())
                del w, base
            else:
                x = logical(k).to(dt)
            if list(x.shape) != th[k]["shape"]:
                sys.exit(f"{k}: shape {list(x.shape)} != template {th[k]['shape']}")
            o.write(x.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if x.numel() else b"")
            if i % 100 == 0:
                print(f"  {i}/{len(keys)}", flush=True)
            del x

print(f"{src} -> {dst}: {len(fp8)} layers -> scaled fp8, {len(keys) - len(fp8)} other tensors; "
      f"worst per-layer fp8 rounding error {worst:.4f}")
print("relative distance from template (base) weights, median / max per layer kind "
      "(includes the template's own fp8 rounding, ~0.02-0.03):")
for kind, v in sorted(moved.items()):
    print(f"  {kind:10s} {statistics.median(v):.4f} / {max(v):.4f}")
