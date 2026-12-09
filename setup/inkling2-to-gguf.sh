#!/bin/bash
# Inkling-2-Mini safetensors (the NVFP4 checkpoint) -> GGUF in the layout of Unsloth's UD-Q8_K_XL: experts of
# layers 0-19 kept as native NVFP4 blocks with a per-expert scale, layers 20-23's MXFP8 experts widened to BF16
# (exact), everything else BF16/F32 as stored. That GGUF is what ninfer's inkling2_gguf recipe repacks exactly.
# Uses Unsloth's converter (unslothai/llama.cpp 8aa2f23f, cloned to ~/llm/llamacpp-unsloth, Python only) with
# the ComfyUI venv's torch/safetensors/transformers, read-only (nothing is installed into it).
#   bash inkling2-to-gguf.sh <hf-checkpoint-dir> <out.gguf>
set -euo pipefail
cd ~/llm/llamacpp-unsloth
INKLING2_NVFP4_NATIVE=1 PYTHONPATH=$PWD/gguf-py ~/ComfyUI/venv/bin/python convert_hf_to_gguf.py "$1" \
    --outtype bf16 --outfile "$2"
