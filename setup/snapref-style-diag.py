# SnapRef v2s style mode diagnosis (2026-11-29): in snapref-multi-test.py style mode moved almost nothing toward the
# style picture, even a monochrome ink sketch at strength +1.2. Controls here, ink picture, same prompt and seed:
#   cs mode (character + style: does the picture's style come through at all?), the README's style recipe (euler /
#   simple 28 steps CFG 4.5, no quality tags), strength +2, and reference guidance 9.
# Run like snapref-multi-test.py, from ~/snapref-multi after it (uses its uploaded snapref-multi-ink.png).
import asyncio
import io
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.expanduser("~/discord-bot"))
import graphs  # noqa: E402
from comfy import Comfy  # noqa: E402
from PIL import Image  # noqa: E402

OUT = os.path.join(HERE, "page")
P1 = ("1girl, solo, long silver hair, red eyes, sailor school uniform, sitting by classroom window, golden sunset, "
      "holding open book, gentle smile")
INK = sys.argv[1] if len(sys.argv) > 1 else "snapref-multi-ink.png"


async def run(c, name, mutate, p):
    base = {"model": "animaika", "shape": "portrait", "quality": "full", "negative": "", "rating": "safe",
            "seed": 101, "prompt": P1, "lora": None}
    g, _ = graphs.image({**base, **p}, "")
    mutate(g)
    t0 = time.time()
    files = await c.run(g, timeout=900)
    im = Image.open(io.BytesIO(files[0][1])).convert("RGB")
    im.save(os.path.join(OUT, f"diag_{name}.jpg"), quality=90)
    print(f"diag_{name}: {time.time() - t0:.1f}s", flush=True)


def readme(g):
    g["sampler"]["inputs"].update(sampler_name="euler", scheduler="simple", steps=28)


def refguid(g):
    readme(g)
    g["snapref"]["inputs"].update(ref_guidance_on=True, ref_guidance=9.0)


async def main():
    c = Comfy(os.environ.get("COMFY_URL", "http://127.0.0.1:8189"))
    try:
        await run(c, "cs_ink", readme, {"character": INK, "char_adapter": "snapref2s", "char_mode": "cs"})
        await run(c, "noref_readme", readme, {})
        await run(c, "style_readme_s0", readme, {"style": INK})
        await run(c, "style_readme_s2", readme, {"style": INK, "ref_strength": 2.0})
        await run(c, "style_refguid9", refguid, {"style": INK})
    finally:
        await c.close()


asyncio.run(main())
