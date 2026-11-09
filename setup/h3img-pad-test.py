# H3 edits in a different shape than the picture (a shape option for /edit). The H3 reference node keeps each
# picture's aspect (it scales, never stretches), so the canvas can already differ from <Picture 1>. Compares:
#   free  the bot's graph and prompt, canvas in the new shape, picture as is
#   hint  same, plus a sentence asking for a wider/taller view instead of a crop
#   pad   <Picture 1> padded with grey to the new shape, plus a sentence asking to fill the grey with the scene
#         (2026-11-01, Pika: the grey bars stay grey; H3 copies the reference as it is)
#   blur  same, but the padding is a stretched and heavily blurred copy of the picture (also stays as is)
# Verdict 2026-11-01: free and hint redraw the scene in the new shape; hint keeps the subject placed like the source.
# Pika 6-step at ~2 MP (the bot's default H3 edit), seed 42. Uses the bot's graph code (make-workflows.h3img).
# Results go to ~/h3img-pad/<case>_<method><TAG>.png with a timing line each.
#   ~/ComfyUI/venv/bin/python h3img-pad-test.py [case ...] [METHODS=free,hint,blur SEED=42 FULL=1 (20 steps) TAG=]
import importlib.util
import os
import shutil
import sys

from PIL import Image, ImageFilter

sys.argv, cases = sys.argv[:1], sys.argv[1:]
spec = importlib.util.spec_from_file_location("mw", os.path.expanduser("~/make-workflows.py"))
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)
spec = importlib.util.spec_from_file_location("t", os.path.expanduser("~/h3img-test.py"))
src = open(spec.origin).read().replace("\nmain()\n", "\n")  # reuse run() without running its main
t = type(sys)("t")
exec(compile(src, spec.origin, "exec"), t.__dict__)

HOME = os.path.expanduser("~")
IN = os.path.join(HOME, "ComfyUI/input/qi21test")
RESULTS = os.path.join(HOME, "h3img-pad")
SHAPES = {"square": (1024, 1024), "portrait": (832, 1216), "landscape": (1216, 832),
          "tall": (768, 1344), "wide": (1344, 768)}
GREY = (128, 128, 128)
CASES = {  # name: (picture, new shape, edit prompt as a user would type it)
    "portrait_wide": ("portrait", "wide", "Change her sweater to a dark green leather jacket over a white t-shirt. "
                      "Keep her face, hair, pose and the cafe the same."),
    "portrait_square": ("portrait", "square", "Make it golden hour, warm sunlight through the window."),
    "bookshop_wide": ("bookshop", "wide", "Relight the scene as a clear snowy winter night: snow on the cobblestones "
                      "and window ledge, soft snowflakes falling. Keep the shop, the sign, the cat and the camera angle."),
    "bookshop_tall": ("bookshop", "tall", "Make it a sunny summer morning, keep the shop, the sign and the cat."),
    "wide_portrait": ("wide", "portrait", "Make it look like a watercolor painting."),
}
HINT = {True: " Show more of the scene to the left and right, keep everything at the same size, don't crop it.",
        False: " Show more of the scene above and below, keep everything at the same size, don't crop it."}
PAD = {"pad": " The grey area around <Picture 1> is empty: fill it by continuing the scene naturally, no borders or "
               "grey left.",
       "blur": " The blurry area around <Picture 1> is unfinished: continue the scene there in sharp detail, matching "
               "the middle, so it reads as one photo with no frame or blur."}


def pad(name, w, h, blur=False):
    """<Picture 1> centred on grey (or a blurred stretched copy of itself) at the canvas aspect, at the picture's own
    scale; -> ComfyUI input name"""
    im = Image.open(os.path.join(IN, name + ".png")).convert("RGB")
    if w / h > im.width / im.height:
        size = (round(im.height * w / h), im.height)
    else:
        size = (im.width, round(im.width * h / w))
    out = im.resize(size).filter(ImageFilter.GaussianBlur(40)) if blur else Image.new("RGB", size, GREY)
    out.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    file = f"{'blur' if blur else 'pad'}_{name}_{w}x{h}.png"
    out.save(os.path.join(IN, file))
    return f"qi21test/{file}"


def main():
    os.makedirs(RESULTS, exist_ok=True)
    methods = os.environ.get("METHODS", "free,hint,blur").split(",")
    full, tag = os.environ.get("FULL") == "1", os.environ.get("TAG", "")
    for case in cases or CASES:
        picture, shape, prompt = CASES[case]
        w, h = mw.h3img_size(*SHAPES[shape])
        src = Image.open(os.path.join(IN, picture + ".png"))
        wider = w / h > src.width / src.height
        for m in methods:
            image = pad(picture, w, h, m == "blur") if m in PAD else f"qi21test/{picture}.png"
            text = prompt + (HINT[wider] if m == "hint" else PAD.get(m, ""))
            g = mw.h3img(edit=1, fast=not full, prompt=mw.h3img_prompt(text), width=w, height=h)
            g["img1"]["inputs"]["image"] = image
            g["noise"]["inputs"]["noise_seed"] = int(os.environ.get("SEED", "42"))
            g["save"]["inputs"]["filename_prefix"] = "h3img-pad/h3img"
            path, secs = t.run({k: {"class_type": n["class_type"], "inputs": n["inputs"]} for k, n in g.items()})
            shutil.copy(path, os.path.join(RESULTS, f"{case}_{m}{tag}.png"))
            print(f"{case}_{m}{tag}: {secs:.1f}s {w}x{h} from {picture} {src.width}x{src.height} "
                  f"{'20 steps' if full else 'Pika'}", flush=True)


main()
