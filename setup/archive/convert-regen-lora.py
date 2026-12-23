# Open-H3-Regenerate-2K refiner (huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K, lora/) -> one bf16 LoRA
# in ComfyUI's H3 naming, for setup/h3_pdmd_test's H3SplitQKVLoraLoader (2026-11-07 pDMD detail-pass test).
#   open_h3_regenerate_2k_lora.safetensors: fp32, diffusers names, rank 576 on 312 linears, alpha = rank (scale 1)
#   sharp_curve_branches.safetensors: LMS Sharp's 50 adaln "curve" branches (curve_A [64, 8], curve_B [96768, 64]).
#     ComfyUI's pruned (curve-form) H3 has adaln_proj.linear as [96768, 8] on the curve coordinates, so these are a
#     plain LoRA there (same shapes as Alissonerdx's minimax_h3_lms_v1.0_r64 ComfyUI LoRA)
# q/k/v stay split (to_q/to_k/to_v); the loader patches thirds of qkv_proj ([q; k; v], checked against the pDMD
# pair), so no 3x block-diagonal file. fc1 lora_B halves are swapped (SwiGLU order differs, see below).
# Streams tensor by tensor (RAM is tight while ComfyUI runs).
#   ~/ComfyUI/venv/bin/python -I convert-regen-lora.py REGEN.safetensors OUT.safetensors [SHARP.safetensors]
# 2026-11-07: every curve_B in sharp_curve_branches is exactly 0 (untrained zero-init LoRA B; the ComfyUI LMS Sharp
# file's adaln_proj lora_B is 0 too), so the branches change nothing and were left out of the converted file.
import json
import struct
import sys

import torch
from safetensors import safe_open


def rename(k):
    assert k.startswith("transformer."), k
    k = k[len("transformer."):]
    for a, b in (("token_refiner.refiner_blocks.", "token_refiner.blocks."), ("transformer_blocks.", "blocks."),
                 ("attn.to_out.0.", "attn.out_proj."), ("ff.net.0.proj.", "mlp.fc1."), ("ff.net.2.", "mlp.fc2."),
                 ("norm_out.linear.", "final_layer.adaln_proj.linear."),
                 (".curve_A.", ".lora_A."), (".curve_B.", ".lora_B.")):
        k = k.replace(a, b)
    return k


def main(regen, out, sharp=None):
    plan = []  # (src file, src key, new key, shape)
    srcs = [p for p in (regen, sharp) if p]
    for path in srcs:
        with safe_open(path, "pt") as f:
            for k in f.keys():
                plan.append((path, k, rename(k), list(f.get_slice(k).get_shape())))
    names = [p[2] for p in plan]
    assert len(set(names)) == len(names), "name clash after renaming"
    header, off = {}, 0
    for _, _, name, shape in plan:
        n = 2 * (torch.Size(shape).numel())
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + n]}
        off += n
    header["__metadata__"] = {"format": "pt", "source": "Efficient-Large-Model/Open-H3-Regenerate-2K lora/ (refiner"
                              + (" + LMS Sharp curve branches" if sharp else "") + "), bf16, ComfyUI H3 names, q/k/v split",
                              "scale": "alpha == rank (1.0)"}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    mods = sorted({n.rsplit(".lora_", 1)[0] for n in names})
    print(f"{len(plan)} tensors, {len(mods)} modules, {off / 2**30:.2f} GiB bf16", flush=True)
    with open(out, "wb") as o:
        o.write(struct.pack("<Q", len(hb)) + hb)
        handles = {p: safe_open(p, "pt") for p in srcs}
        for path, k, name, _ in plan:
            t = handles[path].get_tensor(k)
            if name.endswith("mlp.fc1.lora_B.weight"):
                # SwiGLU fc1: diffusers rows are [value; gate], ComfyUI's [gate; value] (the pDMD ComfyUI file's
                # metadata says so, and its fc1 lora_B = the diffusers one with halves swapped, checked 2026-11-07)
                h = t.shape[0] // 2
                t = torch.cat([t[h:], t[:h]])
            t = t.to(torch.bfloat16).contiguous()
            o.write(t.view(torch.int16).numpy().tobytes())
    kinds = sorted({m.split(".", 2)[-1] if m.startswith("blocks.") else m for m in mods})
    print("module kinds:", ", ".join(sorted({k.split(".", 1)[-1] if k[0].isdigit() else k for k in kinds})))


if __name__ == "__main__":
    main(*sys.argv[1:])
