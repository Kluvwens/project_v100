"""Score the saved answers again with the checks as they are now: rescore.py DIR [-v]
Prints one table (models x sizes) and, with -v, the answers whose result changed."""
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proj_questions as P
import rp_story as S

checks = {"rp": {i: (m, b) for i, _, _, m, b, _ in S.QUESTIONS}, "proj": {q[0]: (q[2], q[3]) for q in P.QUESTIONS}}
sizes = ["short", "130k", "240k", "480k", "900k"]
table = {}
for f in glob.glob(os.path.join(sys.argv[1], "*-*-*.json")):
    model, part, size = os.path.basename(f)[:-5].split("-")
    miss, n = {}, 0
    rows = json.load(open(f))
    for r in rows:
        must, bad = checks[part][r["id"]]
        a = r["answer"]
        good = bool(a) and not a.startswith("ERR") and all(re.search(p, a, re.S | re.I) for p in must) and not any(re.search(p, a, re.I) for p in bad)
        n += good
        if not good:
            miss[r["id"]] = miss.get(r["id"], 0) + 1
        if good != r["correct"] and "-v" in sys.argv:
            print(f"{model} {part} {size} {r['id']} {r['rep']}: {r['correct']} -> {good} | {a[:200]!r}")
    table[part, size, model] = (n, len(rows), rows[0]["prompt"], miss)
for part in ("rp", "proj"):
    for size in sizes:
        for (p, s, m), (n, of, prompt, miss) in sorted(table.items()):
            if (p, s) == (part, size):
                print(f"{part:4} {size:5} {m:8} {n:2}/{of} | {prompt} tokens | {miss}")
