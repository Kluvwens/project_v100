# Build 1Cat-vLLM's H3 FlashAttention-V100 kernel (src/, see UPSTREAM.md) as a torch extension.
# Needs CUTLASS v4.4.2 source at ~/h3attn/cutlass and nvcc at /usr/local/cuda.
#   ~/ComfyUI/venv/bin/python ~/h3attn/build.py          D128 (MiniMax H3): src/ -> ~/h3attn/build/h3_flash_v100*.so
#   ~/ComfyUI/venv/bin/python ~/h3attn/build.py d256     D256 (Ideogram 4.6): src-d256/ -> ~/h3attn/build-d256/
#                                                        h3_flash_v100_d256*.so (tune/NOTES-d256.md)
# v100_fp16 loads both from there.
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
os.environ.setdefault("MAX_JOBS", "4")

from torch.utils.cpp_extension import load  # noqa: E402

here = Path(__file__).resolve().parent
cutlass = Path(os.environ.get("CUTLASS_DIR", here / "cutlass"))
d256 = sys.argv[1:] == ["d256"]
src = here / ("src-d256" if d256 else "src")
build = here / ("build-d256" if d256 else "build")
build.mkdir(exist_ok=True)

module = load(
    name="h3_flash_v100_d256" if d256 else "h3_flash_v100",
    sources=[str(src / "forward.cu")],
    extra_include_paths=[str(cutlass / "include"), str(cutlass / "examples/41_fused_multi_head_attention")],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_70,code=sm_70"] + (["-DH3_HEAD_DIM=256"] if d256 else []),
    build_directory=str(build),
    verbose=True,
)
print("built:", module.__file__)
