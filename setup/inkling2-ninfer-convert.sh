#!/bin/bash
# GGUF (UD-Q8_K_XL layout) + Unsloth DSpark drafter + mmproj -> .ninfer with ninfer 0.25.0 inkling2_gguf (exact repack)
# usage: inkling2-ninfer-convert.sh <in.gguf> <hf-dir for tokenizer files> <out.ninfer> [name]
# The sources below were deleted after the 2026-12-09 build; to rebuild, re-download from unsloth/Inkling-2-Mini-GGUF:
#   dspark-Inkling-2-Mini-Q8_0_Old.gguf (sha256 2ec78510..., the drafter ninfer pins) -> .../unsloth/dspark-Inkling-2-Mini-Q8_0.gguf
#   mmproj-BF16.gguf (sha256 2c165c78...) -> .../unsloth/mmproj-BF16.gguf
# and the checkpoint (nokeepai/Inkling-2-Mini-Unbound, model-00001-of-00001.safetensors sha256 2618268a... + configs).
set -euo pipefail
cd ~/llm/ninfer-src
~/ComfyUI/venv/bin/python -m tools.convert --model "$1" --recipe inkling2_gguf   --mtp-gguf /home/alara/models/llm/inkling2-hf/unsloth/dspark-Inkling-2-Mini-Q8_0.gguf --mmproj /home/alara/models/llm/inkling2-hf/unsloth/mmproj-BF16.gguf   --resource tokenizer.json="$2/tokenizer.json" --resource tokenizer_config.json="$2/tokenizer_config.json"   --device cpu --name "${4:-Inkling-2-Mini}" --out "$3"
