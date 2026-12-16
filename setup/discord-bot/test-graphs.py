# Run the bot's graphs straight through ComfyUI, without Discord, and save the results to test-out/.
#   venv/bin/python test-graphs.py              every image model at fast quality, plus hi-res and full
#   [SECONDS=5|10|20 SHAPE=…] [PROMPT=…] [MAGIC=1 for magic_prompt] [LORA=mystic|nsfwanime|…] venv/bin/python test-graphs.py video [start] [end]  one 5 s portrait Pika clip, from
#                                               start/end images (LORA: a graphs.VIDEO_LORAS key, also for ref)
#   [REF_PIXELS=n SEED=n TAG=x PROMPT=… MAGIC=1] venv/bin/python test-graphs.py ref FILE...  one 5 s Pika reference clip (pictures, videos, sounds
#                                               by extension, shrunk with media.py like the bot does)
#   (imagine and edit also take LORA=a graphs.IMAGE_LORAS key, e.g. LORA=furry)
#   (imagine: CHARACTER=picture.png for an Anima character job, CHAR_ADAPTER=snapref3|snapref|snapref2|snapref2s|refadapter,
#    CHAR_MODE=cs|char; or STYLE=picture.png [STYLE_FIT=strong] for SnapRef v2s style mode; PICTURE_2= / PICTURE_3= more pictures of
#    the same character or style)
#   [QUALITY=fast|full|hires SEED=n NEGATIVE=…] venv/bin/python test-graphs.py imagine MODEL "PROMPT" [shape]   one /imagine
#   [QUALITY=fast|full|hires|8mp|16mp MODEL=h3|h3full|h3chroma|h3image|qwen21base|qwen21 SHAPE=wide…] venv/bin/python test-graphs.py edit "PROMPT" PICTURE [PICTURE2…]
#                                               one /edit
#   [PLAN=full|melody|off SECONDS=45 COVER=file.mp3 STYLE=… LYRICS=… SEED=n] venv/bin/python test-graphs.py song   one /song
#   TEST_OUT=dir saves there instead of test-out/. COMFY_URL=http://127.0.0.1:8189 runs on the 16 GB card's ComfyUI (default :8188, the 32 GB card); LANE=small|big
#   limits the every-model run to that card's models (graphs.lane)
import asyncio
import os
import sys
import time

import graphs
import media
from comfy import Comfy, ComfyError

OUT = os.environ.get("TEST_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "test-out")
ANIMA = "1girl, solo, fox girl, orange hair, fox ears, green hooded cloak, standing on a cliff, sunset"
SCENE = "A red fox adventurer in a green cloak stands on a mossy cliff at golden hour, painterly fantasy art."
TEXT = 'A cozy bookshop on a rainy evening, a hand-painted sign reads "MOSS & PAGES". Cinematic photograph.'


def image_cases():
    shapes = list(graphs.SHAPES)
    for i, (key, (_, family, _)) in enumerate(graphs.IMAGINE_MODELS.items()):
        if os.environ.get("LANE") and graphs.lane("image", key) != os.environ["LANE"]:
            continue
        prompt = ANIMA if family == "anima" else TEXT if family in ("moss", "kromoss") else SCENE
        yield key, {"model": key, "prompt": prompt, "shape": shapes[i % len(shapes)], "quality": "fast",
                    "negative": "", "rating": "safe", "seed": 42}
    if sys.argv[1:2] == ["anima"]:
        return
    yield "animaika-full", {"model": "animaika", "prompt": ANIMA, "shape": "portrait", "quality": "full",
                            "negative": "hat", "seed": 42}
    yield "animaika-hires", {"model": "animaika", "prompt": ANIMA, "shape": "square", "quality": "hires",
                             "negative": "", "seed": 42}
    yield "wulver-hires", {"model": "wulver", "prompt": SCENE, "shape": "landscape", "quality": "hires",
                           "negative": "", "seed": 42}


async def run(c, name, graph, timeout):
    t0 = time.time()
    last = [None]

    async def progress(node, value, mx):
        if node != last[0]:
            print(f"  {time.time() - t0:5.0f}s {node}", flush=True)
            last[0] = node

    files = await c.run(graph, on_progress=progress, timeout=timeout)
    missing = []
    for i, (fname, data) in enumerate(files, 1):
        if data is None:
            missing.append(fname)
            continue
        suffix = f"-{i}" if len(files) > 1 else ""
        path = os.path.join(OUT, f"{name}{suffix}{os.path.splitext(fname)[1]}")
        with open(path, "wb") as f:
            f.write(data)
        print(f"{name}: {time.time() - t0:.0f}s -> {path} ({len(data) / 2 ** 20:.1f} MB)", flush=True)
    if missing:
        raise ComfyError(f"{name} could not download: {', '.join(missing)}")


async def main():
    os.makedirs(OUT, exist_ok=True)
    c = Comfy(os.environ.get("COMFY_URL", "http://127.0.0.1:8188"))
    try:
        if sys.argv[1:2] == ["video"]:
            args = sys.argv[2:]
            p = {"prompt": os.environ.get("PROMPT") or
                 "The camera slowly pushes in as the fox adventurer turns and walks along the cliff "
                 "path, cloak blowing in the wind. Audio: wind, footsteps on gravel, distant birds.",
                 "magic_prompt": bool(os.environ.get("MAGIC")),
                 "seconds": int(os.environ.get("SECONDS", 5)), "shape": os.environ.get("SHAPE", "portrait"), "quality": os.environ.get("QUALITY", "normal"),
                 "seed": int(os.environ.get("SEED", 42)), "lora": os.environ.get("LORA")}
            if os.environ.get("STYLE"):
                with open(os.environ["STYLE"], "rb") as f:
                    png, _ = media.image(f.read())
                p["refs"] = [{"kind": "image", "slot": 0, "file": await c.upload(png, "test-style.png")}]
                p["style"] = True
                p["shape"] = os.environ.get("SHAPE", "landscape")
                p["prompt"] = os.environ.get("PROMPT", "A wide shot captures a horse galloping across a grassy field. Audio: hooves on grass, wind.")
            for key, path in zip(("first_frame", "last_frame"), args):
                with open(path, "rb") as f:
                    png, _ = media.image(f.read())
                p[key] = await c.upload(png, "test-" + os.path.basename(path) + ".png")
            name = "pika-" + p["shape"] + (f"-{p['seconds']}s" if p["seconds"] != 5 else "") + ("-style" if p.get("style") else "") + \
                (f"-{p['quality']}" if p["quality"] != "normal" else "") + \
                "".join(f"-{k[:-6]}" for k in ("first_frame", "last_frame") if k in p) + \
                (f"-{p['lora']}" if p["lora"] else "") + ("-magic" if p["magic_prompt"] else "")
            await run(c, name, graphs.video(p), 3600)
        elif sys.argv[1:2] == ["imagine"]:
            p = {"prompt": sys.argv[3], "model": sys.argv[2], "shape": sys.argv[4] if len(sys.argv) > 4 else "square",
                 "quality": os.environ.get("QUALITY", "fast"), "negative": os.environ.get("NEGATIVE", ""),
                 "rating": "safe", "seed": int(os.environ.get("SEED", 42)), "lora": os.environ.get("LORA")}
            if os.environ.get("CHARACTER"):  # a character picture for the Anima Ref Adapter (Anima models)
                with open(os.environ["CHARACTER"], "rb") as f:
                    png, _ = media.image(f.read())
                p["character"] = await c.upload(png, "test-character.png")
                p["char_adapter"] = os.environ.get("CHAR_ADAPTER")  # snapref3 (v3, default), snapref (v1a), snapref2 (v2a), snapref2s, refadapter
                p["char_mode"] = os.environ.get("CHAR_MODE", "cs")  # cs or char
            if os.environ.get("STYLE"):  # a style picture for SnapRef v2s (Anima models)
                with open(os.environ["STYLE"], "rb") as f:
                    png, _ = media.image(f.read())
                p["style"] = await c.upload(png, "test-style.png")
                p["style_fit"] = os.environ.get("STYLE_FIT")  # strong = reference guidance (graphs.STYLE_GUIDANCE)
            for key in graphs.EXTRA_PICTURES:  # PICTURE_2 / PICTURE_3: more of the same character or style
                if os.environ.get(key.upper()):
                    with open(os.environ[key.upper()], "rb") as f:
                        png, _ = media.image(f.read())
                    p[key] = await c.upload(png, f"test-{key}.png")
            graph, note = graphs.image(p, "masterpiece, best quality, score_8, ")
            if note:
                print("note:", note, flush=True)
            tag = "-char" if p.get("character") else "-style" if p.get("style") else ""
            await run(c, f"imagine-{p['model']}-{p['quality']}-{p['shape']}{tag}", graph, 900)
        elif sys.argv[1:2] == ["edit"]:
            p = {"prompt": sys.argv[2], "model": os.environ.get("MODEL", graphs.EDIT_MODEL),
                 "quality": os.environ.get("QUALITY", "fast"),
                 "shape": os.environ.get("SHAPE"), "negative": "", "seed": int(os.environ.get("SEED", 42)), "refs": [],
                 "lora": os.environ.get("LORA")}
            max_px = graphs.edit_input_pixels(p["model"], p["quality"])
            for i, path in enumerate(sys.argv[3:]):
                with open(path, "rb") as f:
                    png, size = media.image(f.read(), max_px)
                p["refs"].append({"kind": "image", "file": await c.upload(png, f"test-edit-{i}.png"),
                                  "size": list(size)})
            graph, note = graphs.image(p)
            if note:
                print("note:", note, flush=True)
            await run(c, f"edit-{p['model']}-{p['quality']}-{len(p['refs'])}{'-' + p['shape'] if p['shape'] else ''}",
                      graph, 900)
        elif sys.argv[1:2] == ["song"]:
            p = {"prompt": os.environ.get("STYLE", graphs.mw.YUE2_STYLE),
                 "lyrics": os.environ.get("LYRICS", graphs.mw.YUE2_LYRICS),
                 "seconds": int(os.environ.get("SECONDS", 45)),
                 "plan": os.environ.get("PLAN") or None,
                 "seed": int(os.environ.get("SEED", 42))}
            if os.environ.get("COVER"):
                with open(os.environ["COVER"], "rb") as f:
                    wav, secs = media.audio(f.read(), min(p["seconds"], 240))
                p["cover"] = await c.upload(wav, "test-cover.wav")
                print(f"uploaded cover ({secs:.1f}s) -> {p['cover']}", flush=True)
            graph, note = graphs.song(p)
            if note:
                print("note:", note, flush=True)
            tag = (p.get("plan") or ("melody" if p.get("cover") else "full")) + ("-cover" if p.get("cover") else "")
            await run(c, f"song-{tag}-{p['seconds']}s", graph, 1500)
        elif sys.argv[1:2] == ["ref"]:
            p = {"prompt": os.environ.get("PROMPT") or
                 "<Picture 1> the fox adventurer runs along the beach from <Video 1>, waves rolling in. "
                 "Audio: the sound of <Audio 1>, plus the music from <Audio 2>.", "magic_prompt": bool(os.environ.get("MAGIC")),
                 "seconds": 5, "shape": "landscape", "seed": int(os.environ.get("SEED", 42)), "refs": [],
                 "lora": os.environ.get("LORA")}
            for i, path in enumerate(sys.argv[2:]):
                with open(path, "rb") as f:
                    data = f.read()
                ext, t0 = os.path.splitext(path)[1].lower(), time.time()
                base = f"test-{i}-" + os.path.splitext(os.path.basename(path))[0]
                if ext in (".png", ".jpg", ".jpeg", ".webp"):
                    png, size = media.image(data)
                    r = {"kind": "image", "file": await c.upload(png, base + ".png")}
                elif ext in (".mp4", ".webm", ".mov", ".mkv"):
                    mp4, sound, secs, size = media.video(data, graphs.VIDEO_FRAMES[5], int(os.environ.get("REF_PIXELS", media.VIDEO_PIXELS)))
                    r = {"kind": "video", "file": await c.upload(mp4, base + ".mp4")}
                    if sound:
                        r["sound"] = await c.upload(sound[0], base + ".wav")
                    size = (*size, f"{secs:.2f}s", f"sound {sound[1]:.2f}s" if sound else "silent")
                else:
                    wav, secs = media.audio(data, 15)
                    r = {"kind": "audio", "file": await c.upload(wav, base + ".wav")}
                    size = f"{secs:.2f}s"
                print(f"{path} -> {r} {size} ({time.time() - t0:.1f}s)", flush=True)
                p["refs"].append({**r, "slot": i + 1})
            print("labels:", graphs.ref_labels(p["refs"]), flush=True)
            await run(c, "pika-ref-" + "-".join(r["kind"] for r in p["refs"]) + os.environ.get("TAG", ""), graphs.video(p), 3600)
        else:
            for name, p in image_cases():
                graph, note = graphs.image(p, "masterpiece, best quality, score_8, ")
                if note:
                    print(f"{name}: note: {note}")
                await run(c, name, graph, 900)
    finally:
        await c.close()


if __name__ == "__main__":
    asyncio.run(main())
