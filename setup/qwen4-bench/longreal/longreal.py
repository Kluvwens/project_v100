#!/usr/bin/env python3
"""Realistic long-context test: a long RP chat, or a dump of this repository, read once and then asked ~22-24 separate questions.

    python3 longreal.py rp|proj short|130k|240k|480k|900k OUT.json [EXTRA_REQUEST_JSON]     REPS=2: seeds per question; ONLY=id,id
    python3 longreal.py rp|proj SIZE --stats                                            size of the document only

short holds only the passages the answers come from, so a question missed there isn't a long-context miss. 130k is part of 240k, in the same
order, with every fact in both. Needs rp.json (rp_build.py) and repo/ (git archive HEAD) beside this file. Checks are regexes: read the misses.
"""
import json, os, re, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import proj_questions as P
import rp_story as S

URL = "http://127.0.0.1:8080"
PART, SIZE = sys.argv[1], sys.argv[2]
CHARS_900K = int(os.environ.get("CHARS_900K", 2_850_000))


def rp_messages():
    scenes = json.load(open(f"{HERE}/rp.json"))
    turns, k = [], 0
    extra = {s["i"] - 1000: s for s in scenes if s["i"] >= 1000}
    scenes = [s for s in scenes if s["i"] < 1000]
    if SIZE == "480k":
        scenes = [x for s in scenes for x in (s, extra.get(s["i"])) if x]
    for s in scenes:
        t = s["turns"]
        if SIZE == "short":
            if not s["id"]:
                continue
            key = re.sub(r"\s+", " ", s["passage"])[:60]
            j = next(j for j in range(1, len(t), 2) if key in re.sub(r"\s+", " ", t[j][1]))
            t = t[j - 1:j + 1]
        elif SIZE == "130k" and not s["id"]:
            k += 1
            if k % 5 not in (0, 2):
                continue
        turns += t
    return [{"role": "system", "content": S.SYSTEM}] + [{"role": "user" if a == "PLAYER" else "assistant", "content": x} for a, x in turns]


def repo_files():
    """{path: text} of the repository with the bugs planted."""
    files = {}
    for root, _, names in os.walk(f"{HERE}/repo"):
        for n in names:
            path = os.path.relpath(os.path.join(root, n), f"{HERE}/repo")
            if path.startswith(P.SKIP) or n.endswith((".png", ".jpg", ".webp", ".lock")):
                continue
            try:
                files[path] = open(os.path.join(root, n), encoding="utf-8").read().replace("\r\n", "\n")
            except UnicodeDecodeError:
                pass
    for path, old, new in P.BUGS:
        assert files[path].count(old) == 1, (path, old)
        files[path] = files[path].replace(old, new)
    return files


def proj_doc():
    files = repo_files()
    if SIZE == "short":
        out = []
        for path, start, n in P.EXCERPTS:
            lines = files[path].split("\n")
            at = [i for i, l in enumerate(lines) if l.startswith(start)]
            assert at, (path, start)
            out.append(f"===== {path} (from line {at[0] + 1}) =====\n" + "\n".join(lines[at[0]:at[0] + n]))
        return "\n\n".join(out)
    names = list(P.CORE)
    if SIZE in ("240k", "480k", "900k"):
        names += P.MID
    if SIZE in ("480k", "900k"):
        budget = 1_500_000 - sum(len(files[f]) for f in names)
        for f in sorted(set(files) - set(names)):
            if len(files[f]) <= min(80_000, budget) and not f.startswith("setup/server-versions"):
                names.append(f)
                budget -= len(files[f])
    if SIZE == "900k":  # the rest of the repository, then ComfyUI's own source (comfyui/ beside this file)
        budget = CHARS_900K - sum(len(files[f]) for f in names)
        more = sorted(f for f in set(files) - set(names) if not f.startswith("setup/server-versions"))
        for root, _, ns in os.walk(f"{HERE}/comfyui"):
            for n in ns:
                f = os.path.join("ComfyUI", os.path.relpath(os.path.join(root, n), f"{HERE}/comfyui"))
                files[f] = open(os.path.join(root, n), encoding="utf-8", errors="replace").read()
                more.append(f)
        for f in more:
            if len(files[f]) <= min(150_000, budget):
                names.append(f)
                budget -= len(files[f])
    return "\n\n".join(f"===== {f} =====\n{files[f].rstrip()}" for f in sorted(names))


if PART == "rp":
    base = rp_messages()
    questions = [(i, (S.OOC if style == "ooc" else S.IC).format(q=q), must, bad) for i, style, q, must, bad, _ in S.QUESTIONS]
    messages = lambda q: base + [{"role": "user", "content": q}]
    chars = sum(len(m["content"]) for m in base)
else:
    doc = proj_doc()
    questions = P.QUESTIONS
    # the question is a message of its own: ninfer only picks a saved chat up again at a message boundary
    base = [{"role": "user", "content": "These are files from my home server project (a Discord bot, ComfyUI nodes, fan control and notes). "
             "Read them, then answer my questions from them.\n\n" + doc + "\n\n===== end of files =====\n\nReply OK when you have read them."},
            {"role": "assistant", "content": "OK"}]
    messages = lambda q: base + [{"role": "user", "content": q + " Answer from the files, briefly: the answer first, then one or two sentences of reasoning."}]
    chars = len(doc)
if sys.argv[3] == "--stats":
    print(PART, SIZE, f"{chars} characters, {len(questions)} questions"); sys.exit()

OUT = sys.argv[3]
EXTRA = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {"reasoning_effort": "low"}
MODEL = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=10))["data"][0]["id"]
if os.environ.get("ONLY"):
    questions = [q for q in questions if q[0] in os.environ["ONLY"].split(",")]


def ask(q, seed):
    body = {"model": MODEL, "messages": messages(q), "temperature": 0.7, "top_p": 0.95, "top_k": 20, "seed": seed, "max_tokens": 8000, **EXTRA}
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"}), timeout=14400))
    except Exception as e:
        return f"ERR {e} {getattr(e, 'read', lambda: b'')()[:300]}", "", {}, time.time() - t
    m = r["choices"][0]["message"]
    return (m.get("content") or "").strip(), m.get("reasoning_content") or m.get("reasoning") or "", r.get("usage", {}), time.time() - t


rows, t0 = [], time.time()
for rep in range(int(os.environ.get("REPS", 2))):
    for qid, q, must, bad in questions:
        a, think, use, sec = ask(q, 11 + rep)
        if len(rows) == 2 and rows[1]["sec"] > 300 and rows[1]["sec"] > rows[0]["sec"] / 3:
            print("the text is re-read for every question: stopped"); sys.exit(1)
        good = bool(a) and not a.startswith("ERR") and all(re.search(p, a, re.S | re.I) for p in must) and not any(re.search(p, a, re.I) for p in bad)
        rows.append(dict(id=qid, rep=rep, correct=good, answer=a, reasoning=think[-1500:], prompt=use.get("prompt_tokens"),
                         out=use.get("completion_tokens"), sec=round(sec, 1)))
        json.dump(rows, open(OUT, "w"), indent=1, ensure_ascii=False)
miss = sorted({r["id"] for r in rows if not r["correct"]})
later = sorted(r["sec"] for r in rows[1:])
print(f"LONGREAL {PART} {SIZE}: {sum(r['correct'] for r in rows)}/{len(rows)} | prompt {rows[0]['prompt']} | first answer {rows[0]['sec']}s, then median "
      f"{later[len(later) // 2] if later else 0}s | misses {[(m, sum(not r['correct'] for r in rows if r['id'] == m)) for m in miss]} | {time.time() - t0:.0f}s", flush=True)
