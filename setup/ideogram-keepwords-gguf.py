"""Write ausboss's Magic Prompt Keep Words LoRA (ComfyUI format, rank 1 on o_proj + down_proj of all 36 LLM layers)
as a llama.cpp LoRA adapter GGUF, to load at runtime on top of our merged Magic Prompt GGUF (llama-server --lora,
switchable per request). Equivalent to ComfyUI's stack: Magic Prompt LoRA, then Keep Words at CLIP strength 1.
See IDEOGRAM-4.6.md "Magic Prompt".

usage: PYTHONPATH=~/llm/llama-volta/gguf-py ~/ComfyUI/venv/bin/python ideogram-keepwords-gguf.py LORA OUT.gguf
"""
import re
import sys

import gguf
import numpy as np
from safetensors import safe_open

src, out = sys.argv[1:3]
f = safe_open(src, "pt")
NAMES = {"self_attn.o_proj": "attn_output", "mlp.down_proj": "ffn_down"}

w = gguf.GGUFWriter(out, "qwen3vl")
w.add_string("general.type", "adapter")
w.add_string("adapter.type", "lora")
alphas = {f.get_tensor(k).item() for k in f.keys() if k.endswith(".alpha")}
ranks = set()
n = 0
for k in sorted(f.keys()):
    m = re.fullmatch(r"text_encoders\.transformer\.model\.layers\.(\d+)\.(self_attn\.o_proj|mlp\.down_proj)\.lora_A\.weight", k)
    if not m:
        if not k.endswith((".alpha", ".lora_B.weight")):
            sys.exit("unexpected key " + k)
        continue
    stem = k[:-len(".lora_A.weight")]
    a = f.get_tensor(k).float().numpy()                       # [rank, in]
    b = f.get_tensor(stem + ".lora_B.weight").float().numpy()  # [out, rank]
    ranks.add(a.shape[0])
    name = "blk.%s.%s.weight" % (m.group(1), NAMES[m.group(2)])
    w.add_tensor(name + ".lora_a", np.ascontiguousarray(a, dtype=np.float32))
    w.add_tensor(name + ".lora_b", np.ascontiguousarray(b, dtype=np.float32))
    n += 1
if len(alphas) != 1 or len(ranks) != 1:
    sys.exit("mixed alpha/rank %s %s: llama.cpp takes one alpha per adapter" % (alphas, ranks))
# llama.cpp scales by alpha / rank, as ComfyUI does
w.add_float32("adapter.lora.alpha", alphas.pop())
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out, n, "LoRA targets, rank", ranks.pop())
