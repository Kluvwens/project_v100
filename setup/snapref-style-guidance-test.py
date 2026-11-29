# SnapRef style mode + reference guidance through the bot's own graphs (2026-11-29). snapref-style-diag.py showed
# ref_guidance 9 at full (README recipe) is the strongest style that keeps the prompt's character. Here: the bot's
# real settings (fast = turbo CFG 1, where the node pushes cond away from "no reference": pos + (rg-1)(pos - base);
# full = er_sde 30 steps CFG 4.5; hi-res; quality prefix on), three style pictures.
# Run from ~/snapref-multi (graphs.py copy there must have params["style_guidance"]):
#   COMFY_URL=http://127.0.0.1:8189 ~/discord-bot/venv/bin/python snapref-style-guidance-test.py
import asyncio
import io
import json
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
REFS = {"ink": "make_ink.jpg", "fox": None, "pixel": "make_pixel.jpg"}
VARIANTS = [("fast", None), ("fast", 3.0), ("fast", 5.0), ("fast", 9.0),
            ("full", None), ("full", 6.0), ("full", 9.0), ("hires", 5.0)]


async def main():
    c = Comfy(os.environ.get("COMFY_URL", "http://127.0.0.1:8189"))
    rows = []
    try:
        for name, jpg in REFS.items():
            if jpg:  # the earlier test's uploads were cleaned out of ComfyUI's input folder: upload again
                buf = io.BytesIO()
                Image.open(os.path.join(OUT, jpg)).save(buf, "PNG")
                ref = await c.upload(buf.getvalue(), f"guid-{name}.png")
            else:
                ref = "v100_ref_fox.png"
            items = []
            for q, rg in VARIANTS:
                p = {"model": "animaika", "shape": "portrait", "quality": q, "negative": "", "rating": "safe",
                     "seed": 101, "prompt": P1, "lora": None, "style": ref, "style_guidance": rg}
                g, _ = graphs.image(p, "masterpiece, best quality, score_8, ")
                t0 = time.time()
                files = await c.run(g, timeout=900)
                dt = round(time.time() - t0, 1)
                fn = f"guid_{name}_{q}_{rg or 'off'}.jpg"
                im = Image.open(io.BytesIO(files[0][1])).convert("RGB")
                if im.height > 1216:
                    im = im.resize((round(im.width * 1216 / im.height), 1216), Image.LANCZOS)
                im.save(os.path.join(OUT, fn), quality=90)
                print(f"{fn}: {dt}s", flush=True)
                items.append({"label": f"{q} · ref_guidance {rg or 'off'}", "dt": dt, "img": fn})
            rows.append({"ref": name, "items": items})
    finally:
        await c.close()
        with open(os.path.join(OUT, "guidance.json"), "w") as f:
            json.dump(rows, f, indent=2)


asyncio.run(main())
