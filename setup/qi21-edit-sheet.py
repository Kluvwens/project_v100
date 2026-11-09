# Before/after sheets for qi21-edit-test.py: one row per case (inputs, then result), 3 rows per sheet.
#   [TAGS=,_base CASES=a,b OUT=x] ~/ComfyUI/venv/bin/python qi21-edit-sheet.py   -> ~/qi21-edits/<OUT>N.jpg
#   TAGS: result-name suffixes shown side by side after the inputs (default: just the untagged results)
import importlib.util
import os

from PIL import Image, ImageDraw

HOME = os.path.expanduser("~")
spec = importlib.util.spec_from_file_location("t", os.path.join(HOME, "qi21-edit-test.py"))
src = open(spec.origin).read().replace("\nmain()\n", "\n")  # reuse CASES without running the test
t = {}
exec(compile(src, spec.origin, "exec"), t)
R, IN, H = os.path.join(HOME, "qi21-edits"), os.path.join(HOME, "ComfyUI/input/qi21test"), 420

TAGS = os.environ.get("TAGS", "").split(",")
ONLY = [c for c in os.environ.get("CASES", "").split(",") if c]
rows = []
for name, (prompt, inputs, turbo) in t["CASES"].items():
    outs = [os.path.join(R, name + tag + ".png") for tag in TAGS]
    if (ONLY and name not in ONLY) or not all(os.path.exists(o) for o in outs):
        continue
    ims = [Image.open(os.path.join(IN, s + ".png")).convert("RGB") for s in inputs] + \
          [Image.open(o).convert("RGB") for o in outs]
    ims = [im.resize((round(im.width * H / im.height), H)) for im in ims]
    row = Image.new("RGB", (sum(i.width for i in ims) + 10 * len(ims), H + 34), "white")
    x = 0
    for k, im in enumerate(ims):
        row.paste(im, (x, 34))
        x += im.width + (30 if k == len(inputs) - 1 else 10)
    label = f"{name} ({'turbo' if turbo else '25 steps'}; results: {' | '.join(tag or 'redqw21' for tag in TAGS)}): "
    ImageDraw.Draw(row).text((4, 4), label + prompt[:130], fill="black")
    rows.append(row)
for n in range(0, len(rows), 3):
    chunk = rows[n:n + 3]
    sheet = Image.new("RGB", (max(r.width for r in chunk), sum(r.height + 8 for r in chunk)), "white")
    y = 0
    for r in chunk:
        sheet.paste(r, (0, y))
        y += r.height + 8
    sheet.save(os.path.join(R, f"{os.environ.get('OUT', 'sheet_')}{n // 3 + 1}.jpg"), quality=90)
    print("sheet", n // 3 + 1, [r.width for r in chunk])
