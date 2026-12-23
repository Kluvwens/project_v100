// Viewer for the pdmd compare page (copied next to compare.html as viewer.js by pdmd-compare-page.py).
// Click any picture: it opens over the page instead of navigating away.
//   ← →  previous / next result in the same test     ↑ ↓  same setup in the previous / next test
//   1 2 3  full picture / same region scaled / 512 px at 100%     D  draft (detail pass)
//   click the picture  zoom to 100% at that spot (zoom and position stay while you step)     Esc  close
// Ctrl/middle-click still opens the file in a new tab.
(() => {
  const st = document.createElement("style");
  st.textContent = `
#lb{position:fixed;inset:0;z-index:10;background:#0b0b0b;display:none;flex-direction:column}
#lb.open{display:flex}
#lb .sc{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;overflow:hidden}
#lb .sc img{max-width:100%;max-height:100%;object-fit:contain;cursor:zoom-in;display:block}
#lb.zoom .sc{display:block;overflow:auto}
#lb.zoom .sc img{max-width:none;max-height:none;cursor:zoom-out}
#lb .cap{color:#d8d6d0;font:13px/1.45 system-ui,sans-serif;text-align:center;padding:8px 56px 10px}
#lb .cap b{color:#fff} #lb .cap a{color:#9cc4ff}
#lb .hint{color:#8a8883;font-size:12px;margin-top:3px}
#lb button{position:absolute;top:50%;transform:translateY(-50%);width:44px;height:72px;border:0;border-radius:8px;
  background:rgba(255,255,255,.08);color:#fff;font-size:30px;cursor:pointer}
#lb button:hover{background:rgba(255,255,255,.18)}
#lb .prev{left:6px} #lb .next{right:6px}
#lb .x{top:28px;right:6px;width:44px;height:44px;font-size:22px}
@media (max-width:600px){#lb .cap{padding:8px 12px} #lb .prev,#lb .next{display:none}}`;
  document.head.appendChild(st);

  const secs = [...document.querySelectorAll("section")].map((sec) => ({
    title: sec.querySelector("h2").textContent,
    figs: [...sec.querySelectorAll("figure")].map((f) => ({
      cfg: f.dataset.cfg || null,
      views: [f.querySelector(":scope > a"), ...f.querySelectorAll(".crops a")].filter(Boolean)
        .map((a) => a.getAttribute("href")),
      draft: f.querySelector("figcaption a")?.getAttribute("href") || null,
      cap: f.querySelector("figcaption").innerHTML,
    })),
  }));
  const VIEW = ["full picture", "same region, scaled", "512 px at 100%"];

  const ov = document.createElement("div");
  ov.id = "lb";
  ov.innerHTML = `<div class="sc"><img alt=""></div><div class="cap"></div>
<button class="prev" title="previous result (←)">‹</button><button class="next" title="next result (→)">›</button>
<button class="x" title="close (Esc)">×</button>`;
  document.body.appendChild(ov);
  const sc = ov.querySelector(".sc"), img = sc.querySelector("img"), cap = ov.querySelector(".cap");
  let s = 0, i = 0, v = 0, pending = null;

  const fig = () => secs[s].figs[i];
  const hrefOf = (f, view) => (view === "d" && f.draft) || f.views[Math.min(view === "d" ? 0 : view, f.views.length - 1)];
  const center = () => ({ x: (sc.scrollLeft + sc.clientWidth / 2) / sc.scrollWidth,
                          y: (sc.scrollTop + sc.clientHeight / 2) / sc.scrollHeight });
  const setCenter = (c) => { sc.scrollLeft = c.x * sc.scrollWidth - sc.clientWidth / 2;
                             sc.scrollTop = c.y * sc.scrollHeight - sc.clientHeight / 2; };
  img.addEventListener("load", () => { if (pending && ov.classList.contains("zoom")) setCenter(pending); pending = null; });

  function show() {
    const f = fig(), n = secs[s].figs.length;
    if (v === "d" && !f.draft) v = 0;
    const href = hrefOf(f, v);
    if (img.getAttribute("src") !== href) {
      pending = ov.classList.contains("zoom") ? center() : null;
      img.src = href;
    }
    const view = v === "d" ? "draft" : f.views.length > 1 ? VIEW[Math.min(v, f.views.length - 1)] : "";
    cap.innerHTML = `<b>${secs[s].title}</b> · ${i + 1}/${n}${view ? " · " + view : ""}<br>${f.cap}` +
      `<div class="hint">← → result · ↑ ↓ test · 1 2 3 picture / crop / 100% · D draft · click picture to zoom · Esc close</div>`;
    for (const d of [-1, 1]) {  // warm the neighbours
      const g = secs[s].figs[(i + d + n) % n];
      new Image().src = hrefOf(g, v);
    }
  }
  function open() { ov.classList.add("open"); document.body.style.overflow = "hidden"; show(); }
  function close() { ov.classList.remove("open", "zoom"); document.body.style.overflow = ""; }
  function step(d) { const n = secs[s].figs.length; i = (i + d + n) % n; show(); }
  function test(d) {
    const cfg = fig().cfg, src = !cfg;
    s = (s + d + secs.length) % secs.length;
    const figs = secs[s].figs;
    const j = cfg ? figs.findIndex((f) => f.cfg === cfg) : figs.findIndex((f) => !f.cfg);
    i = j >= 0 ? j : src ? 0 : Math.min(i, figs.length - 1);
    show();
  }

  document.addEventListener("click", (e) => {
    const a = e.target.closest("figure a");
    if (!a || ov.contains(a) || e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey) return;
    e.preventDefault();
    const href = a.getAttribute("href");
    for (const [si, sec] of secs.entries()) {
      const fi = sec.figs.findIndex((f) => f.views.includes(href) || f.draft === href);
      if (fi >= 0) {
        s = si; i = fi;
        const vi = sec.figs[fi].views.indexOf(href);
        v = vi >= 0 ? vi : "d";
        return open();
      }
    }
  });
  cap.addEventListener("click", (e) => { if (e.target.closest("a")) { e.preventDefault(); v = "d"; show(); } });
  ov.querySelector(".prev").onclick = () => step(-1);
  ov.querySelector(".next").onclick = () => step(1);
  ov.querySelector(".x").onclick = close;
  sc.addEventListener("click", (e) => {
    if (e.target !== img) return close();
    if (ov.classList.contains("zoom")) return ov.classList.remove("zoom");
    const r = img.getBoundingClientRect(), c = { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
    ov.classList.add("zoom");
    setCenter(c);
  });
  document.addEventListener("keydown", (e) => {
    if (!ov.classList.contains("open") || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    if (k === "Escape") close();
    else if (k === "ArrowRight") step(1);
    else if (k === "ArrowLeft") step(-1);
    else if (k === "ArrowDown") test(1);
    else if (k === "ArrowUp") test(-1);
    else if ("123".includes(k) && k.length === 1) { v = +k - 1; show(); }
    else if (k === "d" || k === "D") { v = "d"; show(); }
    else if (k === "z" || k === "Z") ov.classList.toggle("zoom");
    else return;
    e.preventDefault();
  });
})();
