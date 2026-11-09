# Make a to_fp8_scaled.py template header from a newer ComfyUI fp8 file that marks its quantized layers with
# per-layer "<layer>.comfy_quant" U8 tensors (JSON like {"format":"float8_e4m3fn"}) instead of the
# "_quantization_metadata" header (e.g. the redqw21 Qwen-Image 2.1 finetune). Same layers, same formats.
#   python3 comfy_quant_template.py quantized.safetensors template.json
import json
import struct
import sys

src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    base = 8 + n
    layers = {}
    for k, v in header.items():
        if k.endswith(".comfy_quant"):
            a, b = v["data_offsets"]
            f.seek(base + a)
            layers[k[:-len(".comfy_quant")]] = json.loads(f.read(b - a))
json.dump({"__metadata__": {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers})}},
          open(dst, "w"))
print(f"{len(layers)} quantized layers -> {dst}")
