# Burn a label bar into H3 clips and stack them into one comparison video.
#   python label-clips.py OUTDIR "label=clip.mp4" ...
# Writes OUTDIR/<n>_labeled.mp4 for each clip (its own sound kept) and OUTDIR/stacked.mp4 (all clips stacked top to
# bottom, frame-synced, silent: three soundtracks at once would be noise). Written 2026-11-06 for the SPEED H3 clips.
import os
import sys

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BAR = 40
font = ImageFont.load_default(size=26)
outdir, items = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
os.makedirs(outdir, exist_ok=True)


def frames(path):
    with av.open(path) as c:
        for f in c.decode(video=0):
            yield f.to_ndarray(format="rgb24")


def bar(img, label):
    h, w, _ = img.shape
    canvas = Image.new("RGB", (w, h + BAR), (20, 20, 20))
    canvas.paste(Image.fromarray(img), (0, BAR))
    ImageDraw.Draw(canvas).text((12, 6), label, fill=(240, 240, 240), font=font)
    return np.asarray(canvas)


def open_out(path, w, h, rate, audio_from=None):
    out = av.open(path, "w")
    v = out.add_stream("libx264", rate=rate)
    v.width, v.height, v.pix_fmt = w, h, "yuv420p"
    v.options = {"crf": "18", "preset": "medium"}
    a = None
    if audio_from:
        with av.open(audio_from) as src:
            if src.streams.audio:
                s = src.streams.audio[0]
                a = out.add_stream("aac", rate=s.rate)
                a.layout = s.layout.name
    return out, v, a


rate = None
with av.open(items[0][1]) as c:
    rate = c.streams.video[0].average_rate

# 1. each clip with its label and its own sound
for i, (label, path) in enumerate(items, 1):
    first = next(frames(path))
    h, w, _ = first.shape
    name = os.path.join(outdir, f"{i}_{os.path.splitext(os.path.basename(path))[0]}_labeled.mp4")
    out, v, a = open_out(name, w, h + BAR, rate, audio_from=path)
    for img in frames(path):
        for p in v.encode(av.VideoFrame.from_ndarray(bar(img, label), format="rgb24")):
            out.mux(p)
    for p in v.encode():
        out.mux(p)
    if a:
        with av.open(path) as src:
            for f in src.decode(audio=0):
                f.pts = None
                for p in a.encode(f):
                    out.mux(p)
        for p in a.encode():
            out.mux(p)
    out.close()
    print("wrote", name)

# 2. all clips stacked, frame by frame
gens = [frames(p) for _, p in items]
first = None
out = v = None
while True:
    try:
        imgs = [bar(next(g), label) for g, (label, _) in zip(gens, items)]
    except StopIteration:
        break
    stacked = np.concatenate(imgs, axis=0)
    if out is None:
        out, v, _ = open_out(os.path.join(outdir, "stacked.mp4"), stacked.shape[1], stacked.shape[0], rate)
    for p in v.encode(av.VideoFrame.from_ndarray(stacked, format="rgb24")):
        out.mux(p)
for p in v.encode():
    out.mux(p)
out.close()
print("wrote", os.path.join(outdir, "stacked.mp4"))
