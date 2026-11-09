# Rewrite only the header of a .safetensors file, adding a prefix to tensor names that lack it; tensor bytes
# are copied unchanged. Used to make sorryhyun's MOSS Qwen3.5-9B fp8 encoder (language_model.*, visual.*)
# match the Comfy-Org layout (model.language_model.*, model.visual.*) that ComfyUI's detection expects.
#   python3 rename_keys.py in.safetensors out.safetensors model.
import json
import shutil
import struct
import sys

src, dst, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
with open(src, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    renamed = {(k if k == "__metadata__" or k.startswith(prefix) else prefix + k): v for k, v in header.items()}
    blob = json.dumps(renamed, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(blob)))
        o.write(blob)
        shutil.copyfileobj(f, o, 64 << 20)
print(f"{src} -> {dst}: {sum(1 for k in header if k != '__metadata__' and not k.startswith(prefix))} names prefixed")
