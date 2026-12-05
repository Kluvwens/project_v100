# Build outputs/h3-style-2026-12-04/index.html from results.jsonl, stills (.jpg) and 5 s videos (.mp4 + _sheet.png).
import html
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "outputs", "h3-style-2026-12-04")
SNAPREF_DIR = os.path.join(ROOT, "outputs", "snapref-multi-2026-11-29")

LORA_LABELS = {
    "none": "No style LoRA (baseline)",
    "ds": "DS-1080 (1.0)",
    "v11": "v1.1-1600 (1.4)",
    "combo": "DS 1.0 + v1.1 0.75 (combo)",
    "balanced": "merge: balanced (1.0)",
    "latetame2": "merge: latetame2 (1.0)",
}

SAMPLER_LABELS = {
    "base28": "Base 28-step (res_multistep / beta)",
    "pika12": "Pika Ref2VA 12-step (res_multistep / beta)",
    "pika10_lcm": "Pika Ref2VA 10-step (lcm / beta)",
    "pika6": "Pika Ref2VA 6-step (lcm / PIKA_SIGMAS)",
}


def load_results():
    recs = {}
    path = os.path.join(OUT, "results.jsonl")
    if not os.path.exists(path):
        return recs
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            recs[r["tag"]] = r
    return recs


def fmt_meta(r):
    parts = []
    if r.get("sampling"):
        parts.append(f"sample {r['sampling']}")
    if r.get("total_s") is not None:
        parts.append(f"total {r['total_s']:.0f}s")
    if r.get("s_per_step") is not None:
        parts.append(f"{r['s_per_step']:.2f}s/it")
    return " · ".join(parts)


def fig_still(recs, tag, title):
    r = recs.get(tag)
    jpg = f"{tag}.jpg"
    if not r or not os.path.exists(os.path.join(OUT, jpg)):
        return ""
    meta = html.escape(fmt_meta(r))
    return (
        f'<figure><img src="{jpg}" onclick="zoom(this)">'
        f'<figcaption><b>{html.escape(title)}</b><br><span class="meta">{meta}</span></figcaption></figure>'
    )


def fig_video(recs, tag, title):
    r = recs.get(tag)
    mp4 = f"{tag}.mp4"
    sheet = f"{tag}_sheet.png"
    if not r or not os.path.exists(os.path.join(OUT, mp4)):
        return ""
    meta = html.escape(fmt_meta(r))
    sheet_html = (
        f'<img class="sheet" src="{sheet}" onclick="zoom(this)" title="4-frame contact sheet (click to zoom)">'
        if os.path.exists(os.path.join(OUT, sheet)) else ""
    )
    return (
        f'<figure class="vcard">'
        f'<video src="{mp4}" controls loop playsinline preload="metadata"></video>'
        f'{sheet_html}'
        f'<figcaption><b>{html.escape(title)}</b><br><span class="meta">{meta}</span></figcaption></figure>'
    )


def build():
    os.makedirs(OUT, exist_ok=True)
    for name in ("ref_ink.jpg", "ref_fox.jpg"):
        src = os.path.join(SNAPREF_DIR, name)
        dst = os.path.join(OUT, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

    recs = load_results()
    parts = []
    parts.append("""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 Style Transfer LoRA · Comparison · 2026-12-04</title><style>
:root{--bg:#151514;--fg:#ecece8;--mut:#9a9a94;--card:#1f1f1d;--line:#33332f}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1900px;padding:16px}
h1{margin:.2em 0} h2{margin-top:2em;border-top:1px solid var(--line);padding-top:1em} h3{margin:1.2em 0 .4em;font-size:15px}
.prompt{color:var(--mut);font-size:13px;max-width:110ch}
.meta{color:var(--mut);font-size:12px}
.refrow{display:flex;gap:10px;align-items:center;margin-bottom:10px}
.ref{height:150px;border-radius:6px;cursor:zoom-in;border:1px solid var(--line)}
.row{display:grid;grid-template-columns:repeat(6,1fr);gap:8px}
.row4{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.vrow{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:6px;overflow:hidden}
figure img{width:100%;display:block;cursor:zoom-in}
figure video{width:100%;display:block;background:#000}
figure img.sheet{border-top:1px solid var(--line)}
figcaption{padding:6px 8px;font-size:13px}
#z{position:fixed;inset:0;background:#000e;display:none;align-items:center;justify-content:center;cursor:zoom-out;z-index:99}
#z img{max-width:98vw;max-height:98vh}
</style></head><body>
<h1>Ashmotv/H3-Style-Transfer-LoRA · V100 32 GB Comparison (seed 42)</h1>
<p class="prompt">Model: <code>minimax_h3_ref2va_pruned_fp8_scaled</code> + SOL VAE + FlashAttention-V100 + <code>v100_fp16</code>.
Every run unloaded models first for same-seed consistency (0 skipped LoRA keys, 0 NaN warnings across all runs).
Click any image or 4-frame sheet to zoom (arrow keys step, Esc closes).</p>
""")

    # Section 1: Videos (if any are present)
    vid_sections = [
        ("ink", "ref_ink.jpg", "Ink knight reference → galloping horse (5 s, 864×480, plain prompt + audio)", [
            ("vid_ink_none_pika12_plain_s42", "Baseline (no style LoRA) · Pika 12-step"),
            ("vid_ink_combo_pika6_plain_s42", "Combo (DS 1.0 + v1.1 0.75) · Pika 6-step"),
            ("vid_ink_combo_pika12_plain_s42", "Combo (DS 1.0 + v1.1 0.75) · Pika 12-step"),
            ("vid_ink_balanced_pika12_plain_s42", "Merge: balanced · Pika 12-step"),
            ("vid_ink_latetame2_pika12_plain_s42", "Merge: latetame2 · Pika 12-step"),
            ("vid_ink_combo_base28_plain_s42", "Combo (DS 1.0 + v1.1 0.75) · Base 28-step"),
        ]),
        ("fox", "ref_fox.jpg", "Painterly fox reference → red lighthouse at dusk (5 s, 864×480, plain prompt + audio)", [
            ("vid_fox_none_pika12_plain_s42", "Baseline (no style LoRA) · Pika 12-step"),
            ("vid_fox_combo_pika12_plain_s42", "Combo (DS 1.0 + v1.1 0.75) · Pika 12-step"),
            ("vid_fox_latetame2_pika12_plain_s42", "Merge: latetame2 · Pika 12-step"),
            ("vid_fox_combo_base28_plain_s42", "Combo (DS 1.0 + v1.1 0.75) · Base 28-step"),
        ]),
    ]
    any_vids = any(os.path.exists(os.path.join(OUT, f"{t}.mp4")) for _, _, _, items in vid_sections for t, _ in items)
    if any_vids:
        parts.append("<h2>1. 5-second Video Comparison (864×480, 124 frames, with audio)</h2>")
        for ref_key, ref_img, heading, items in vid_sections:
            cards = [fig_video(recs, t, lbl) for t, lbl in items]
            cards = [c for c in cards if c]
            if not cards:
                continue
            parts.append(f'<h3>{html.escape(heading)}</h3>')
            parts.append(f'<div class="refrow"><img src="{ref_img}" class="ref" onclick="zoom(this)"></div>')
            parts.append('<div class="vrow">' + "".join(cards) + '</div>')

    # Section 2: 1-frame Stills — LoRA comparison
    sec_num = 2 if any_vids else 1
    parts.append(f"<h2>{sec_num}. 1-Frame Ref2VA Stills (1152×768) — LoRA Variants</h2>")
    parts.append('<p class="prompt">Uses <code>h3_single_frame</code> (<code>length=1</code>) on <code>ref2va</code>. Plain content prompt only (no style words in prompt).</p>')

    for ref_key, ref_img, desc in [
        ("ink", "ref_ink.jpg", "Ink knight reference → horse galloping across grassy field"),
        ("fox", "ref_fox.jpg", "Painterly fox reference → red lighthouse on rocky coast at dusk"),
    ]:
        parts.append(f'<h3>{html.escape(desc)} — Base 28-step (res_multistep / beta)</h3>')
        parts.append(f'<div class="refrow"><img src="{ref_img}" class="ref" onclick="zoom(this)"></div>')
        cards = [fig_still(recs, f"still_{ref_key}_{k}_base28_plain_s42", LORA_LABELS[k])
                 for k in ("none", "ds", "v11", "combo", "balanced", "latetame2")]
        parts.append('<div class="row">' + "".join(cards) + '</div>')

        parts.append(f'<h3>{html.escape(desc)} — Pika Ref2VA 12-step (res_multistep / beta)</h3>')
        cards = [fig_still(recs, f"still_{ref_key}_{k}_pika12_plain_s42", LORA_LABELS[k])
                 for k in ("none", "ds", "combo", "balanced", "latetame2")]
        parts.append('<div class="row">' + "".join(cards) + '</div>')

    # Section 3: Sampler & Step Comparison + Style Keywords Hint
    sec_num += 1
    parts.append(f"<h2>{sec_num}. Sampler / Step Sweep &amp; Style-Keyword Tip (Combo: DS 1.0 + v1.1 0.75)</h2>")
    parts.append('<p class="prompt">Comparing Base 28-step vs Pika 12-step (res_multistep/beta) vs Pika 10-step (lcm/beta) vs Pika 6-step (lcm/PIKA_SIGMAS), plus adding a short style description to the prompt per the README tip.</p>')

    for ref_key, ref_img, desc in [
        ("ink", "ref_ink.jpg", "Ink knight reference"),
        ("fox", "ref_fox.jpg", "Painterly fox reference"),
    ]:
        parts.append(f'<h3>{html.escape(desc)} — Samplers (plain prompt)</h3>')
        parts.append(f'<div class="refrow"><img src="{ref_img}" class="ref" onclick="zoom(this)"></div>')
        cards = [fig_still(recs, f"still_{ref_key}_combo_{s}_plain_s42", SAMPLER_LABELS[s])
                 for s in ("base28", "pika12", "pika10_lcm", "pika6")]
        parts.append('<div class="row4">' + "".join(cards) + '</div>')

        hint_cards = [
            fig_still(recs, f"still_{ref_key}_combo_base28_plain_s42", "Base 28-step · plain prompt"),
            fig_still(recs, f"still_{ref_key}_combo_base28_hint_s42", "Base 28-step · + style keywords"),
            fig_still(recs, f"still_{ref_key}_combo_pika12_plain_s42", "Pika 12-step · plain prompt"),
            fig_still(recs, f"still_{ref_key}_combo_pika12_hint_s42", "Pika 12-step · + style keywords"),
            fig_still(recs, f"still_{ref_key}_combo_pika6_plain_s42", "Pika 6-step · plain prompt"),
            fig_still(recs, f"still_{ref_key}_combo_pika6_hint_s42", "Pika 6-step · + style keywords"),
        ]
        hint_cards = [c for c in hint_cards if c]
        if hint_cards:
            parts.append(f'<h3>{html.escape(desc)} — Plain prompt vs. adding style keywords</h3>')
            parts.append('<div class="row">' + "".join(hint_cards) + '</div>')

    parts.append("""<div id="z" onclick="this.style.display='none'"><img></div><script>
const imgs=[...document.querySelectorAll('img')].filter(i=>!i.closest('#z'));let cur=-1;
function zoom(el){cur=imgs.indexOf(el);show()}
function show(){const z=document.getElementById('z');z.querySelector('img').src=imgs[cur].src;z.style.display='flex'}
document.addEventListener('keydown',e=>{const z=document.getElementById('z');if(z.style.display!=='flex')return;
if(e.key==='Escape')z.style.display='none';if(e.key==='ArrowRight'&&cur<imgs.length-1){cur++;show()}
if(e.key==='ArrowLeft'&&cur>0){cur--;show()}});
</script></body></html>
""")
    out_html = os.path.join(OUT, "index.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    print("Wrote", out_html)


if __name__ == "__main__":
    build()
