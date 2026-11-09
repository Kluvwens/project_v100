# Side-by-side frame grid of several clips (one labeled row each, N evenly spaced frames), plus per-clip numbers:
# sharpness (variance of the Laplacian, higher = crisper), jitter (mean abs change between consecutive frames, 0-255)
# and, with --targets, how far the first/last frames are from the target images (mean abs error, 0-255, lower = closer).
#   python frame-grid.py out.png [--frames 8] [--targets first.png last.png] "label=clip.mp4" ...
import argparse

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("clips", nargs="+")
ap.add_argument("--frames", type=int, default=8)
ap.add_argument("--targets", nargs=2)
a = ap.parse_args()

TW, TH, LABEL = 432, 240, 34
font = ImageFont.load_default(size=22)


def sharpness(f):
    g = f.astype(np.float32).mean(axis=2)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return lap.var()


targets = [np.asarray(Image.open(t).convert("RGB"), dtype=np.float32) for t in a.targets] if a.targets else None
rows = []
for spec in a.clips:
    label, path = spec.split("=", 1)
    frames = [f.to_ndarray(format="rgb24") for f in av.open(path).decode(video=0)]
    idx = np.linspace(0, len(frames) - 1, a.frames).astype(int)
    jitter = np.mean([np.abs(frames[i + 1].astype(np.int16) - frames[i]).mean() for i in range(len(frames) - 1)])
    stats = f"sharpness {np.mean([sharpness(frames[i]) for i in idx]):.0f}   jitter {jitter:.2f}"
    if targets:
        first = np.abs(frames[0].astype(np.float32) - targets[0]).mean()
        last = np.abs(frames[-1].astype(np.float32) - targets[1]).mean()
        stats += f"   first-frame error {first:.1f}   last-frame error {last:.1f}"
    print(f"{label}: {stats}")
    rows.append((f"{label}   ({stats})", [Image.fromarray(frames[i]).resize((TW, TH), Image.LANCZOS) for i in idx],
                 idx))

sheet = Image.new("RGB", (TW * a.frames, len(rows) * (TH + LABEL)), "white")
d = ImageDraw.Draw(sheet)
for r, (text, thumbs, idx) in enumerate(rows):
    y = r * (TH + LABEL)
    d.text((8, y + 6), text, fill="black", font=font)
    for c, (t, i) in enumerate(zip(thumbs, idx)):
        sheet.paste(t, (c * TW, y + LABEL))
        d.text((c * TW + 6, y + LABEL + 4), f"{i / 24:.1f}s", fill="white", font=font, stroke_width=2,
               stroke_fill="black")
sheet.save(a.out)
print(a.out)
