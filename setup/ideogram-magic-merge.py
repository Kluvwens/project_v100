"""Merge the Ideogram 4.6 Magic Prompt LoRA into our Qwen3-VL-8B encoder and write a Hugging Face folder that
llama.cpp's convert_hf_to_gguf.py reads (then Q8_0 GGUF + mmproj, see IDEOGRAM-4.6.md "Magic Prompt").

Base = the encoder ComfyUI's Magic Prompt uses today (qwen3vl_8b_fp8_scaled: per-tensor fp8 weights * weight_scale,
the rest fp16), so the result matches what the LoRA runs on now. LoRA: W += alpha / rank * B @ A, strength 1, the way
ComfyUI's LoraLoader applies it. config/tokenizer files come from Qwen/Qwen3-VL-8B-Instruct (put them in OUT first).

usage: ~/ComfyUI/venv/bin/python ideogram-magic-merge.py ENCODER LORA OUT
"""
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

enc_path, lora_path, out = sys.argv[1:4]
enc = safe_open(enc_path, "pt")
lora = safe_open(lora_path, "pt")

# LoRA keys: text_encoders.transformer.model.layers.N.x / text_encoders.transformer.visual.x -> base key prefix
deltas = {}
for k in lora.keys():
    if not k.endswith(".alpha"):
        continue
    stem = k[:-len(".alpha")]
    base = stem.replace("text_encoders.transformer.", "", 1)
    base = base if base.startswith("model.") else "model." + base
    deltas[base + ".weight"] = stem
print(len(deltas), "LoRA targets")


def hf_name(k):
    # transformers' Qwen3VLForConditionalGeneration checkpoint names
    if k.startswith("model.visual.") or k == "lm_head.weight":
        return k
    return "model.language_model." + k[len("model."):]


keys = [k for k in enc.keys() if not k.endswith(".weight_scale")]
shards, cur, cur_bytes, n, used = [], {}, 0, 0, set()
weight_map = {}
for k in sorted(keys):
    t = enc.get_tensor(k)
    if t.dtype == torch.float8_e4m3fn:
        t = t.float() * enc.get_tensor(k + "_scale").float()
    if k in deltas:
        stem = deltas[k]
        a = lora.get_tensor(stem + ".lora_A.weight").float()
        b = lora.get_tensor(stem + ".lora_B.weight").float()
        scale = lora.get_tensor(stem + ".alpha").item() / a.shape[0]
        t = t.float() + scale * (b @ a)
        used.add(k)
    t = t.to(torch.float16).contiguous()
    if t.float().abs().max() > 65000:
        sys.exit("fp16 overflow in " + k)
    cur[hf_name(k)] = t
    cur_bytes += t.numel() * 2
    if cur_bytes > 4e9:
        shards.append(cur)
        cur, cur_bytes = {}, 0
shards.append(cur)
missing = set(deltas) - used
if missing:
    sys.exit("LoRA targets not in the encoder: %s" % sorted(missing)[:5])

total = 0
for i, s in enumerate(shards, 1):
    name = "model-%05d-of-%05d.safetensors" % (i, len(shards))
    save_file(s, os.path.join(out, name), metadata={"format": "pt"})
    for k, t in s.items():
        weight_map[k] = name
        total += t.numel() * 2
    print("wrote", name, len(s))
json.dump({"metadata": {"total_size": total}, "weight_map": weight_map},
          open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
cfg = json.load(open(os.path.join(out, "config.json")))
cfg["text_config"]["dtype"] = "float16"
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
print("done,", len(used), "weights merged")
