# Builds the compare page for qi21-lora-matrix.py: ~/qi21-matrix/page/index.html + JPEGs (full size and thumbnails).
#   ~/ComfyUI/venv/bin/python qi21-lora-matrix-page.py
import html
import json
import os
import statistics

from PIL import Image

HOME = os.path.expanduser("~")
SRC = os.path.join(HOME, "qi21-matrix")
PAGE = os.path.join(SRC, "page")
src =open(os.path.join(HOME, "qi21-lora-matrix.py")).read().replace("\nmain()\n", "\n")
mx = {}
exec(compile(src, "qi21-lora-matrix.py", "exec"), mx)
CASES, LORAS = mx["CASES"], mx["LORAS"]

MODEL_LABEL = {"base": "Qwen 2.1 base (official)", "red": "redqw21 (finetune)"}
LORA_LABEL = {"turbo": ("Official turbo", "8 steps"), "pruna6": ("Pruna", "6 steps"),
              "pruna6up": ("Pruna upsampled", "6 steps, prompt enhancer built in")}
SECTIONS = [("short", "Short text-to-image prompts",
             "The bot sends prompts of 15 words or fewer to Pruna upsampled today. Two seeds each."),
            ("long", "Detailed text-to-image prompts", "The bot uses plain Pruna for these today."),
            ("edit", "Edits", "The bot uses plain Pruna for edits today, on base unless redqw21 is picked. "
                              "redqw21 is known to shift edits about 50-80 px left.")]


def bot_pick(case):
    return "pruna6up" if case.startswith("short") else "pruna6"


def jpg(png, name, thumb=640):
    full, small = f"img/{name}.jpg", f"img/{name}_t.jpg"
    im = Image.open(png).convert("RGB")
    if not os.path.exists(os.path.join(PAGE, full)):
        im.save(os.path.join(PAGE, full), quality=90)
        t = im.copy()
        t.thumbnail((thumb, thumb), Image.LANCZOS)
        t.save(os.path.join(PAGE, small), quality=85)
    return full, small, im.size


def main():
    os.makedirs(os.path.join(PAGE, "img"), exist_ok=True)
    times = json.load(open(os.path.join(SRC, "times.json")))
    body = []
    for key, title, note in SECTIONS:
        body.append(f'<section><h2>{title}</h2><p class="note">{html.escape(note)}</p>')
        for case, (prompt, inputs, seeds) in CASES.items():
            if not case.startswith(key):
                continue
            body.append(f'<article class="case" id="{case}"><h3>{case.split("_", 1)[1]}</h3>'
                        f'<p class="prompt">{html.escape(prompt)}</p>')
            if inputs:
                body.append('<div class="inputs"><span class="lab">Input' + ("s" if len(inputs) > 1 else "") + '</span>')
                for n in inputs:
                    full, small, _ = jpg(os.path.join(HOME, "ComfyUI/input/qi21test", n + ".png"), "in_" + n)
                    body.append(f'<a href="{full}" class="zoom"><img src="{small}" alt="input {n}"></a>')
                body.append("</div>")
            for seed in seeds:
                if len(seeds) > 1:
                    body.append(f'<p class="seed">Seed {seed}</p>')
                body.append('<div class="grid"><div></div>' + "".join(
                    f'<div class="colhead"><b>{LORA_LABEL[l][0]}</b><span>{LORA_LABEL[l][1]}</span>'
                    + ('<em class="badge">bot uses this</em>' if l == bot_pick(case) else "") + "</div>"
                    for l in LORAS))
                for model in ("base", "red"):
                    body.append(f'<div class="rowhead">{MODEL_LABEL[model]}</div>')
                    for lora in LORAS:
                        name = f"{case}__s{seed}__{model}__{lora}"
                        png = os.path.join(SRC, name + ".png")
                        if not os.path.exists(png):
                            body.append('<div class="cell missing">not run</div>')
                            continue
                        full, small, (w, h) = jpg(png, name)
                        cap = f"{MODEL_LABEL[model]} · {LORA_LABEL[lora][0]} {LORA_LABEL[lora][1].split(',')[0]} · seed {seed}"
                        body.append(f'<figure class="cell"><a href="{full}" class="zoom" data-cap="{html.escape(cap)}">'
                                    f'<img src="{small}" loading="lazy" alt="{html.escape(cap)}"></a>'
                                    f'<figcaption>{"base" if model == "base" else "redqw21"} · '
                                    f'{LORA_LABEL[lora][0]} · {times.get(name, 0):.1f} s</figcaption></figure>')
                body.append("</div>")
            body.append("</article>")
        body.append("</section>")

    # median run time per model x LoRA (ComfyUI execution time; skip the first job after each switch = loading)
    rows = []
    for model in ("base", "red"):
        for lora in LORAS:
            names = [f"{c}__s{s}__{model}__{lora}" for c, (_, inp, ss) in CASES.items() for s in ss]
            t2i = [times[n] for n in names[1:] if n in times and "edit_" not in n]
            ed = [times[n] for n in names[1:] if n in times and "edit_" in n]
            md = lambda v: f"{statistics.median(v):.1f} s" if v else "-"
            rows.append(f"<tr><td>{MODEL_LABEL[model]}</td><td>{LORA_LABEL[lora][0]} ({LORA_LABEL[lora][1].split(',')[0]})"
                        f"</td><td>{md(t2i)}</td><td>{md(ed)}</td></tr>")
    table = ('<table><thead><tr><th>Model</th><th>LoRA</th><th>Text-to-image</th><th>Edit</th></tr></thead><tbody>'
             + "".join(rows) + "</tbody></table>")
    toc = " · ".join(f'<a href="#{c}">{c}</a>' for c in CASES)
    page = TEMPLATE.replace("{TABLE}", table).replace("{TOC}", toc).replace("{BODY}", "\n".join(body))
    open(os.path.join(PAGE, "index.html"), "w").write(page)
    print("wrote", os.path.join(PAGE, "index.html"))


TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Qwen 2.1 LoRA Matrix</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1c1a;--muted:#6b6862;--line:#e2dfd8;--accent:#b4532a;--badge:#e9f3ea;--badgeink:#22672f}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#161615;--card:#201f1d;--ink:#ecebe7;--muted:#a19d95;--line:#34322e;--accent:#e08a5f;--badge:#1f3424;--badgeink:#8fd19c}}
:root[data-theme="dark"]{--bg:#161615;--card:#201f1d;--ink:#ecebe7;--muted:#a19d95;--line:#34322e;--accent:#e08a5f;--badge:#1f3424;--badgeink:#8fd19c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1500px;margin:0 auto;padding:24px 16px 80px}h1{font-size:26px;margin:0 0 4px}h2{font-size:21px;margin:48px 0 4px;border-bottom:2px solid var(--accent);padding-bottom:4px}
h3{font-size:17px;margin:0 0 4px;text-transform:capitalize}.note,.lede{color:var(--muted);margin:4px 0 16px}.toc{font-size:13px;color:var(--muted)}.toc a{color:var(--accent)}
table{border-collapse:collapse;margin:12px 0;font-size:14px}td,th{border:1px solid var(--line);padding:4px 10px;text-align:left}th{background:var(--card)}
.case{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:16px 0}
.prompt{font-style:italic;color:var(--muted);margin:0 0 12px;max-width:110ch}.seed{font-weight:600;margin:14px 0 6px}
.inputs{display:flex;gap:8px;align-items:center;margin-bottom:12px}.inputs img{height:120px;border-radius:6px;border:1px solid var(--line)}.lab{font-size:13px;color:var(--muted);margin-right:4px}
.grid{display:grid;grid-template-columns:110px repeat(3,minmax(0,1fr));gap:8px;align-items:start}
.colhead{display:flex;flex-direction:column;font-size:14px;padding:2px 0}.colhead span{color:var(--muted);font-size:12px}
.badge{align-self:flex-start;font-style:normal;font-size:11px;background:var(--badge);color:var(--badgeink);border-radius:99px;padding:1px 8px;margin-top:3px}
.rowhead{font-weight:600;font-size:13px;padding-top:6px}.cell{margin:0}.cell img{width:100%;display:block;border-radius:6px;cursor:zoom-in}
figcaption{font-size:12px;color:var(--muted);margin-top:2px}.missing{color:var(--muted);font-size:13px;padding:30px 0;text-align:center;border:1px dashed var(--line);border-radius:6px}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.92);display:none;flex-direction:column;align-items:center;justify-content:center;z-index:9;cursor:zoom-out}
#lb img{max-width:96vw;max-height:88vh}#lb p{color:#ddd;margin:8px 0 0;font-size:14px;text-align:center;padding:0 16px}
@media (max-width:700px){.grid{grid-template-columns:repeat(3,minmax(0,1fr))}.grid>div:first-child{display:none}.rowhead{grid-column:1/-1}}
</style></head><body><main>
<h1>Qwen-Image 2.1: turbo vs Pruna LoRAs</h1>
<p class="lede">Same seeds and prompts everywhere. Rows are the two models, columns are the three few-step LoRAs, all at CFG 1
with euler and their own sigmas (turbo: official 8 ManualSigmas; Pruna: the 6 from its metadata), NVFP4 text encoder,
texture-fix VAE, 1024 px. Times are ComfyUI's own run time. Click any picture to see it full size (arrow keys step through the case).</p>
{TABLE}
<p class="toc">{TOC}</p>
{BODY}
</main><div id="lb"><img alt=""><p></p></div>
<script>
const lb=document.getElementById('lb'),li=lb.querySelector('img'),lp=lb.querySelector('p');let list=[],ix=0;
function show(){const a=list[ix];li.src=a.getAttribute('href');lp.textContent=a.dataset.cap||'Input';lb.style.display='flex'}
document.querySelectorAll('a.zoom').forEach(a=>a.addEventListener('click',e=>{e.preventDefault();list=[...a.closest('.case').querySelectorAll('a.zoom')];ix=list.indexOf(a);show()}));
lb.addEventListener('click',()=>lb.style.display='none');
document.addEventListener('keydown',e=>{if(lb.style.display!=='flex')return;if(e.key==='Escape')lb.style.display='none';
if(e.key==='ArrowRight'){ix=(ix+1)%list.length;show()}if(e.key==='ArrowLeft'){ix=(ix-1+list.length)%list.length;show()}});
</script></body></html>"""

main()
