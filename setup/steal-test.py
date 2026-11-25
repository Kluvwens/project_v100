# Cost of letting the 32 GB card take 16 GB-card pictures: run video -> video -> Qwen edit x2 -> video -> Anima
# -> video on :8188 and record each job's wall time, ComfyUI Timing, VRAM and RAM. Run from ~/discord-bot (graphs,
# comfy importable): ~/discord-bot/venv/bin/python /tmp/steal-test.py
import asyncio, json, subprocess, sys, time
sys.path.insert(0, "/home/alara/discord-bot")
import graphs
from comfy import Comfy, Timing

URL = "http://127.0.0.1:8188"
PIC = "gable_scene-s77.png"  # in ComfyUI/input
W, H = 1024, 1024


def mem():
    g = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    big = [l for l in g.splitlines() if int(l.split(",")[0]) > 24000][0]
    avail = [l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]
    return {"vram_gb": round(int(big.split(",")[1]) / 1024, 1), "ram_avail_gb": round(int(avail) / 2 ** 20, 1)}


def video(prompt, seed):
    return graphs.video({"prompt": prompt, "seconds": 5, "shape": "landscape", "lora": None, "seed": seed})


def qwen_edit(prompt, seed):
    g, _ = graphs.image({"prompt": prompt, "model": "qwen21base", "quality": "fast", "shape": None, "negative": "",
                         "seed": seed, "lora": None,
                         "refs": [{"kind": "image", "slot": 1, "size": [W, H], "file": PIC}]})
    return g


def anima(prompt, seed):
    g, _ = graphs.image({"prompt": prompt, "model": "novafurry", "shape": "square", "quality": "fast",
                         "negative": "", "rating": "safe", "seed": seed, "lora": None})
    return g


STEPS = [
    ("V1 video (warm-up)", video, "A red fox trots through fresh snow in a pine forest at dawn. Audio: soft wind, crunching snow."),
    ("V2 video after video", video, "A sailboat glides across a calm bay at sunset, gulls overhead. Audio: gentle waves, distant gulls."),
    ("I1 Qwen edit on 32 GB (cold)", qwen_edit, "Make it night time with warm lights in the windows."),
    ("I2 Qwen edit on 32 GB (warm)", qwen_edit, "Make it winter with snow on the roof."),
    ("V3 video after Qwen edits", video, "An old steam train crosses a stone bridge over a misty valley. Audio: chugging engine, whistle."),
    ("I3 Anima on 32 GB", anima, "1girl, fox ears, reading a book in a cozy library, warm light"),
    ("V4 video after Anima", video, "A hummingbird hovers at a red flower in slow motion. Audio: buzzing wings, birdsong."),
]


async def main():
    c = Comfy(URL)
    out = []
    print("start", mem(), flush=True)
    for i, (name, make, prompt) in enumerate(STEPS):
        t = Timing()
        t0 = time.monotonic()
        files = await c.run(make(prompt, 1000 + i), timeout=1800, timing=t)
        rec = {"step": name, "wall": round(time.monotonic() - t0, 1), **mem(), "timing": t.as_dict(),
               "files": [n for n, _ in files]}
        out.append(rec)
        print(json.dumps(rec), flush=True)
    await c.close()
    with open("/home/alara/steal-test.json", "w") as f:
        json.dump(out, f, indent=1)


asyncio.run(main())
