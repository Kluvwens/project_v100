# Collect the 2026-11-06 comparison batch (matrix-2026-11-06.sh) into ~/matrix-out/ for the local page
# outputs/matrix-2026-11-06.html: full PNGs in img/, JPEG thumbnails in thumb/, and data.js (RESULTS: run key ->
# {file, t = whole job seconds, s = sampling seconds when known}).
#   ~/ComfyUI/venv/bin/python -I ~/matrix-page-data.py
import json
import os
import shutil

from PIL import Image

OUT = os.path.expanduser("~/matrix-out")
OUTPUT = os.path.expanduser("~/ComfyUI/output")
os.makedirs(f"{OUT}/img", exist_ok=True)
os.makedirs(f"{OUT}/thumb", exist_ok=True)

results = {}
refs = {"oc": "animaref/ref_oc_00001_.png", "boy": "animaref/ref_boy_00001_.png",
        "wolf": "animaref/ref_wolf_00001_.png"}
for line in open(os.path.expanduser("~/matrix.log"), errors="replace"):
    if not line.startswith("RESULT "):
        continue
    r = json.loads(line[7:])
    if not r.get("files"):
        continue
    if "unet" in r:  # anima-ref-test.py
        key, src = r["tag"], f"animaref/{r['files'][0]}"
    else:  # speed-test.py
        key, src = f"k_{r['model']}_{r['tag']}_{r['variant']}", r["files"][0]
    results[key] = {"src": src, "t": r["total_s"], "s": r.get("sampling_s"), "err": r.get("error") or None}
for k, src in refs.items():
    results[f"ref_{k}"] = {"src": src, "t": None, "s": None}

for key, r in results.items():
    name = key + ".png"
    shutil.copyfile(f"{OUTPUT}/{r.pop('src')}", f"{OUT}/img/{name}")
    im = Image.open(f"{OUT}/img/{name}").convert("RGB")
    im.thumbnail((480, 480), Image.LANCZOS)
    im.save(f"{OUT}/thumb/{key}.jpg", quality=85)
    r["file"] = name
with open(f"{OUT}/data.js", "w") as f:
    f.write("const RESULTS = " + json.dumps(results, indent=0) + ";\n")
print(len(results), "runs collected into", OUT)
