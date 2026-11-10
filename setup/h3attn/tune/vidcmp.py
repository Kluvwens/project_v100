# How different are two clips of the same job? Frame-by-frame PSNR and mean absolute difference (0-255), plus the
# audio tracks' difference. For kernel A/B runs: compare the new kernel's clip against the installed kernel's, and
# against a second run of the installed kernel (the noise floor) or a different seed (the "it's a new clip" level).
#   ~/ComfyUI/venv/bin/python vidcmp.py reference.mp4 other.mp4 [more.mp4 ...]
import sys

import av
import numpy as np


def load(path):
    frames, audio = [], []
    with av.open(path) as c:
        for f in c.decode(c.streams.video[0]):
            frames.append(f.to_ndarray(format="rgb24").astype(np.int16))
    with av.open(path) as c:
        if c.streams.audio:
            for f in c.decode(c.streams.audio[0]):
                audio.append(f.to_ndarray().astype(np.float32).ravel())
    return np.stack(frames), (np.concatenate(audio) if audio else np.zeros(1, np.float32))


ref_v, ref_a = load(sys.argv[1])
print(f"reference {sys.argv[1]}: {len(ref_v)} frames {ref_v.shape[2]}x{ref_v.shape[1]}")
for path in sys.argv[2:]:
    v, a = load(path)
    n = min(len(v), len(ref_v))
    d = (v[:n] - ref_v[:n]).astype(np.float32)
    mse = (d ** 2).reshape(n, -1).mean(1)
    psnr = 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-9))
    m = min(len(a), len(ref_a))
    arms = float(np.sqrt(np.mean(ref_a[:m] ** 2))) or 1.0
    adiff = float(np.sqrt(np.mean((a[:m] - ref_a[:m]) ** 2))) / arms
    same = "IDENTICAL frames" if not d.any() else ""
    print(f"{path}: frames {len(v)}  mean abs diff {np.abs(d).mean():.2f}/255  PSNR mean {psnr.mean():.1f} dB "
          f"min {psnr.min():.1f} dB  audio rel diff {adiff:.3f}  {same}")
