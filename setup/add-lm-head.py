# Make a text-generation-capable copy of MOSS's Qwen3.5-9B text encoder (qwen3.5_9b_fp8_gptq has no lm_head:
# encoders don't need one, ComfyUI's TextGenerateV2 does; Qwen3.5-9B has tie_word_embeddings false). Fetches only
# lm_head.weight (bf16, 248320 x 4096, 2 GB) from Qwen/Qwen3.5-9B with HTTP range requests and appends it.
# For the MiniMax-H3-Image prompt-enhancer test (2026-11-10).
#   python3 add-lm-head.py in.safetensors out.safetensors
import json
import struct
import sys
import urllib.request

REPO = "https://huggingface.co/Qwen/Qwen3.5-9B/resolve/main/"
KEYS = ["lm_head.weight"]


def remote_header(url):
    r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-7"}))
    n = struct.unpack("<Q", r.read())[0]
    return 8 + n, json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes=8-{7 + n}"})).read())


src, dst = sys.argv[1], sys.argv[2]
index = json.load(urllib.request.urlopen(REPO + "model.safetensors.index.json"))["weight_map"]
fetch = []  # (key, url, start, end, dtype, shape)
for k in KEYS:
    url = REPO + index[k]
    base, h = remote_header(url)
    a, b = h[k]["data_offsets"]
    fetch.append((k, url, base + a, base + b, h[k]["dtype"], h[k]["shape"]))

with open(src, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    meta = header.pop("__metadata__", {})
    end = orig_end = max(v["data_offsets"][1] for v in header.values())
    for k, _, a, b, dt, shape in fetch:
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [end, end + (b - a)]}
        end += b - a
    header["__metadata__"] = {**meta, "lm_head": "added from Qwen/Qwen3.5-9B (bf16) by add-lm-head.py"}
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(blob)))
        o.write(blob)
        left = orig_end  # exactly the tensor data, so the appended offsets line up even with trailing bytes
        while left and (chunk := f.read(min(left, 64 << 20))):
            o.write(chunk)
            left -= len(chunk)
        assert left == 0, left
        for k, url, a, b, _, _ in fetch:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"}))
            got = 0
            while chunk := r.read(16 << 20):
                o.write(chunk)
                got += len(chunk)
            assert got == b - a, (k, got, b - a)
            print(f"{k}: {got / 2 ** 30:.2f} GiB", flush=True)
print("wrote", dst)
