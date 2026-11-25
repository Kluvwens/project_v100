# Compare same-named PNGs in two or more result folders (e.g. test-graphs.py runs before/after a ComfyUI update).
# Prints mean and 99.9th-percentile absolute pixel difference (0-255) and PSNR per image against the first folder.
#   python3 img-diff.py DIR_A DIR_B [DIR_C ...]
import os
import sys

import numpy as np
from PIL import Image

dirs = sys.argv[1:]
names = sorted(f for f in os.listdir(dirs[0]) if f.endswith(".png"))
print(f"{'image':22}" + "".join(f"{os.path.basename(d.rstrip('/')):>30}" for d in dirs[1:]))
for name in names:
    a = np.asarray(Image.open(os.path.join(dirs[0], name)).convert("RGB"), dtype=np.float32)
    cells = []
    for d in dirs[1:]:
        path = os.path.join(d, name)
        if not os.path.exists(path):
            cells.append("missing")
            continue
        b = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
        if a.shape != b.shape:
            cells.append(f"size {b.shape[1]}x{b.shape[0]}")
            continue
        diff = np.abs(a - b)
        mse = float((diff ** 2).mean())
        psnr = "inf" if mse == 0 else f"{10 * np.log10(255 ** 2 / mse):.1f}"
        cells.append(f"mean {diff.mean():5.2f} p999 {np.percentile(diff, 99.9):5.0f} {psnr:>5}dB")
    print(f"{name:22}" + "".join(f"{c:>30}" for c in cells))
