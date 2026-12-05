# Generic same-seed comparison page: rows = cases, columns = configs, from files named <case>__<config>.png|.mp4
# in one folder (qi21-omni-test.py, moss-4step-test.py, h3-frieren.sh after renaming). PNGs become JPEG q92 +
# 480 px thumbnails, videos are copied. times.json ({name: {"secs", "cold"}}) adds per-image times and a median
# per column (warm runs only). Writes <src>/page/index.html.
#   python3 grid-page.py SRC "Title" "intro html" key="Label|sub text" key2="Label 2|sub" ...
import html
import json
import os
import shutil
import statistics
import sys

from PIL import Image

src, title, intro = sys.argv[1], sys.argv[2], sys.argv[3]
cols = [(k, *v.split("|", 1)) for k, v in (a.split("=", 1) for a in sys.argv[4:])]
page = os.path.join(src, "page")
os.makedirs(os.path.join(page, "full"), exist_ok=True)
os.makedirs(os.path.join(page, "thumb"), exist_ok=True)
times = json.load(open(os.path.join(src, "times.json"))) if os.path.exists(os.path.join(src, "times.json")) else {}
files = {f.rsplit(".", 1)[0]: f for f in os.listdir(src) if "__" in f and f.endswith((".png", ".mp4"))}
# case order: as the test script ran them (times.json), then any others by name
cases = list(dict.fromkeys([n.split("__")[0] for n in times] + sorted(n.split("__")[0] for n in files)))
cases = [c for c in cases if any(n.startswith(c + "__") for n in files)]


def cell(case, key):
    name = f"{case}__{key}"
    f = files.get(name)
    if not f:
        return "<td class=miss>not run</td>"
    t = times.get(name)
    tt = f"<div class=t>{t['secs']:.1f} s{' (incl. load)' if t.get('cold') else ''}</div>" if t else ""
    if f.endswith(".mp4"):
        shutil.copy(os.path.join(src, f), os.path.join(page, "full", f))
        return f"<td><video src='full/{f}' controls loop muted preload=metadata></video>{tt}</td>"
    full, thumb = f"full/{name}.jpg", f"thumb/{name}.jpg"
    if not os.path.exists(os.path.join(page, thumb)):
        im = Image.open(os.path.join(src, f)).convert("RGB")
        im.save(os.path.join(page, full), quality=92)
        im.thumbnail((480, 480))
        im.save(os.path.join(page, thumb), quality=85)
    return f"<td><a href='{full}' target=_blank><img src='{thumb}' loading=lazy></a>{tt}</td>"


head = "".join(f"<th>{html.escape(l)}<div class=sub>{html.escape(s)}</div></th>" for _, l, s in cols)
med = ""
if times:
    m = []
    for k, _, _ in cols:
        w = [v["secs"] for n, v in times.items() if n.endswith("__" + k) and not v.get("cold") and v["secs"] > 0.5]
        m.append(f"<td>{statistics.median(w):.1f} s</td>" if w else "<td>–</td>")
    med = f"<tr class=med><th>median (warm)</th>{''.join(m)}</tr>"
rows = "".join(f"<tr><th class=case>{html.escape(c)}</th>{''.join(cell(c, k) for k, _, _ in cols)}</tr>"
               for c in cases)
open(os.path.join(page, "index.html"), "w").write(f"""<!DOCTYPE html><html><head><meta charset=utf-8>
<title>{html.escape(title)}</title><style>
body{{font:14px system-ui,sans-serif;background:#16161a;color:#ddd;margin:20px}}h1{{font-size:20px}}
.intro{{max-width:1100px;line-height:1.5}}table{{border-collapse:collapse}}
th,td{{padding:4px;vertical-align:top;text-align:center}}thead th{{position:sticky;top:0;background:#16161a;z-index:1}}
th.case{{text-align:right;max-width:110px;font-weight:600;word-break:break-word}}.sub{{font-weight:400;color:#999;font-size:12px}}
img,video{{width:260px;display:block;border-radius:4px}}.t{{color:#999;font-size:12px}}.miss{{color:#666}}
tr.med td,tr.med th{{color:#9cf}}code{{color:#fc9}}</style></head><body>
<h1>{html.escape(title)}</h1><div class=intro>{intro}</div><p>Click a picture for the full-size image.</p>
<table><thead><tr><th></th>{head}</tr></thead><tbody>{med}{rows}</tbody></table></body></html>""")
print("wrote", os.path.join(page, "index.html"), len(cases), "rows")
