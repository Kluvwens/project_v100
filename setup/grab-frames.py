# Save a few frames from a video as one contact-sheet PNG, and print basic pixel stats
# (catches all-black / NaN output).  python grab-frames.py in.mp4 out.png
import sys

import av
import numpy as np
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
frames = [f.to_ndarray(format="rgb24") for f in av.open(src).decode(video=0)]
picks = [frames[i] for i in np.linspace(0, len(frames) - 1, 4).astype(int)]
for i, f in zip(np.linspace(0, len(frames) - 1, 4).astype(int), picks):
    print(f"frame {i}: mean={f.mean():.1f} std={f.std():.1f}")
Image.fromarray(np.concatenate(picks, axis=1)).save(dst)
print("frames:", len(frames))
