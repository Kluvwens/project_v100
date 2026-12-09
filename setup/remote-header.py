# Read a remote .safetensors header (and its small U8 comfy_quant tensors) with HTTP range requests and write a
# to_fp8_scaled.py template, without downloading the weights.
#   python3 -I remote-header.py <resolve URL> template.json   (also writes template.json.fullheader.json)
import json, struct, sys, urllib.request
url, dst = sys.argv[1], sys.argv[2]
import time
def rng(a, b):
    for i in range(8):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b-1}"})
            return urllib.request.urlopen(req, timeout=60).read()
        except OSError:
            time.sleep(2 + 2 * i)
    raise SystemExit("range fetch failed")
n = struct.unpack("<Q", rng(0, 8))[0]
h = json.loads(rng(8, 8 + n)); base = 8 + n
meta = h.pop("__metadata__", {})
print("metadata keys:", list(meta))
from collections import Counter
print(Counter(v["dtype"] for v in h.values()))
layers = {}
if "_quantization_metadata" in meta:
    layers = json.loads(meta["_quantization_metadata"])["layers"]
else:
    for k, v in h.items():
        if k.endswith(".comfy_quant"):
            a, b = v["data_offsets"]; layers[k[:-12]] = json.loads(rng(base + a, base + b))
print(len(layers), "quantized layers; formats", Counter(c["format"] for c in layers.values()))
unq = sorted(k for k, v in h.items() if v["dtype"] not in ("F8_E4M3",) and not k.endswith((".comfy_quant", "_scale")))
print("non-quantized tensors:", len(unq), unq[:12], "dtypes", Counter(h[k]["dtype"] for k in unq))
print("input_scale tensors:", sum(k.endswith(".input_scale") for k in h))
json.dump({"__metadata__": {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers})}}, open(dst, "w"))
json.dump(h, open(dst + ".fullheader.json", "w"))
