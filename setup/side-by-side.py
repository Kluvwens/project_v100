# Two videos -> one side-by-side H.264 video with a label on each half and the first video's audio (PyAV; the
# server has no ffmpeg binary). For comparing VAEs/decoders on the same clip (2026-11-11).
#   ~/ComfyUI/venv/bin/python -I side-by-side.py left.mp4 right.mp4 out.mp4 "LEFT LABEL" "RIGHT LABEL"
import sys

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

left, right, out, la, lb = sys.argv[1:6]


def frames(path):
    with av.open(path) as c:
        for f in c.decode(video=0):
            yield f.to_ndarray(format="rgb24")


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    box = d.textbbox((12, 10), text, font=font)
    d.rectangle((box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4), fill=(0, 0, 0))
    d.text((12, 10), text, font=font, fill=(255, 255, 255))
    return np.asarray(im)


with av.open(left) as c:
    rate = c.streams.video[0].average_rate
    a_rate = c.streams.audio[0].rate if c.streams.audio else None
    w, h = c.streams.video[0].width, c.streams.video[0].height
dst = av.open(out, "w")
vs = dst.add_stream("libx264", rate=rate)
vs.pix_fmt = "yuv420p"
vs.options = {"crf": "14", "preset": "slow"}
vs.width, vs.height = (2 * w) - (2 * w) % 2, h - h % 2
a_out = dst.add_stream("aac", rate=a_rate) if a_rate else None  # every stream before the first mux
for a, b in zip(frames(left), frames(right)):
    img = np.hstack([label(a, la), label(b, lb)])
    frame = av.VideoFrame.from_ndarray(img[:vs.height, :vs.width], format="rgb24")
    for p in vs.encode(frame):
        dst.mux(p)
for p in vs.encode():
    dst.mux(p)
if a_out:  # re-encode the first video's audio as AAC
    with av.open(left) as c:
        a_in = c.streams.audio[0]
        for f in c.decode(a_in):
            f.pts = None
            for p in a_out.encode(f):
                dst.mux(p)
        for p in a_out.encode():
            dst.mux(p)
dst.close()
print("wrote", out)
