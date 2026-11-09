# Split a Qwen-Image 2.1 LoRA's fused img_mlp.gate_up keys into gate_layer + proj keys, for checkpoints that
# store the MLP unfused (e.g. the redqw21 fp8 finetune). ComfyUI only maps the other way (split LoRA -> fused
# model), so on an unfused model the gate_up keys are skipped ("lora key not loaded"). Exact: both halves keep
# lora_down and alpha; lora_up rows [0:half] go to gate_layer and [half:] to proj (comfy/lora.py's order).
#   python split_gate_up_lora.py IN.safetensors OUT.safetensors
import sys

from safetensors import safe_open
from safetensors.torch import save_file

src, dst = sys.argv[1], sys.argv[2]
out, split = {}, 0
with safe_open(src, "pt") as f:
    meta = f.metadata()
    for k in f.keys():
        t = f.get_tensor(k)
        if ".img_mlp.gate_up." not in k:
            out[k] = t
            continue
        g, p = k.replace(".gate_up.", ".gate_layer."), k.replace(".gate_up.", ".proj.")
        if k.endswith(("lora_up.weight", "lora_B.weight")):  # lora_B: PEFT naming (Furry Enhancer, 2026-11-07)
            half = t.shape[0] // 2
            out[g], out[p] = t[:half].contiguous(), t[half:].contiguous()
            split += 1
        else:  # lora_down / lora_A / alpha are shared by both halves
            out[g], out[p] = t, t.clone()
save_file(out, dst, metadata=meta)
print(f"split {split} gate_up LoRA pairs; {len(out)} tensors -> {dst}")
