# Build 1Cat-vLLM's H3 FlashAttention-V100 kernel (src/, see UPSTREAM.md) as a torch extension.
# Needs CUTLASS v4.4.2 source at ~/h3attn/cutlass and nvcc at /usr/local/cuda.
#   ~/ComfyUI/venv/bin/python ~/h3attn/build.py
# Writes ~/h3attn/build/h3_flash_v100*.so; v100_fp16 loads it from there.
import os
from pathlib import Path

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
os.environ.setdefault("MAX_JOBS", "4")

from torch.utils.cpp_extension import load  # noqa: E402

here = Path(__file__).resolve().parent
cutlass = Path(os.environ.get("CUTLASS_DIR", here / "cutlass"))
build = here / "build"
build.mkdir(exist_ok=True)

module = load(
    name="h3_flash_v100",
    sources=[str(here / "src" / "forward.cu")],
    extra_include_paths=[str(cutlass / "include"), str(cutlass / "examples/41_fused_multi_head_attention")],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_70,code=sm_70"],
    build_directory=str(build),
    verbose=True,
)
print("built:", module.__file__)
