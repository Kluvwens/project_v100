# Build an experimental copy of the attention kernel WITHOUT touching the live one in ~/h3attn/build
# (ComfyUI has that .so mapped). Source dir and module name are arguments, so several variants can sit side by side:
#   ~/ComfyUI/venv/bin/python build_dev.py <src dir> <name> [-DFLAG ...]
# -> ~/h3attn-dev/build-<name>/<name>.so   (the PYBIND module name comes from TORCH_EXTENSION_NAME, so any name works)
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
os.environ.setdefault("MAX_JOBS", "4")

from torch.utils.cpp_extension import load  # noqa: E402

src, name, flags = Path(sys.argv[1]).expanduser().resolve(), sys.argv[2], sys.argv[3:]
cutlass = Path(os.environ.get("CUTLASS_DIR", Path.home() / "h3attn" / "cutlass"))
build = Path.home() / "h3attn-dev" / f"build-{name}"
build.mkdir(parents=True, exist_ok=True)
module = load(
    name=name,
    sources=[str(src / "forward.cu")],
    extra_include_paths=[str(src), str(cutlass / "include"), str(cutlass / "examples/41_fused_multi_head_attention")],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_70,code=sm_70", *flags],
    build_directory=str(build),
    verbose=False,
)
print("built:", module.__file__)
