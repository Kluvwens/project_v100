#!/usr/bin/env python3
"""Write the long RP chat for longreal.py with a model that isn't being tested (Qwen3.8-27B, llama-server on :8080, 16 slots).

    python3 rp_build.py OUT.json [SCENES=205] [EXTRA=0]     resumable: finished scenes are kept in OUT.json.parts/
                                                            EXTRA: filler scenes (number 1000 up) for the 480k size

Every scene is 3 exchanges (player line, narrator reply). The facts from rp_story.py go in word for word; filler scenes, and the
text around a fact, may not touch the other facts: such a scene is rewritten once, then the offending sentences are cut.
"""
import json, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rp_story as S

URL = "http://127.0.0.1:8080/v1/chat/completions"
OUT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 205
EXTRA = int(sys.argv[3]) if len(sys.argv) > 3 else 0
PARTS = OUT + ".parts"
os.makedirs(PARTS, exist_ok=True)

slots = {}
for b in S.BEATS:
    i = round(b[0] * (N - 1))
    while i in slots:
        i += 1
    slots[i] = b
rng = random.Random(4)
ideas = [(p, e) for p in S.PLACES for e in S.EVENTS]
rng.shuffle(ideas)
fill = iter(ideas)
scenes = []
for i in [*range(N), *range(1000, 1000 + EXTRA)]:
    if i in slots:
        _, bid, where, passage = slots[i]
        scenes.append(dict(i=i, id=bid, where=where, passage=passage))
    else:
        p, e = next(fill)
        scenes.append(dict(i=i, id=None, where=p, event=e, mood=rng.choice(S.MOODS),
                           cast=rng.sample(["Ysolde", "Pim", "Brother Anselm", "Captain Renwick"], rng.choice([1, 2, 2, 3]))))

FORMAT = ("Write it as a roleplay log of exactly 3 exchanges in this layout, keeping the tags:\n\n[PLAYER] ...\n\n[NARRATOR] ...\n\n[PLAYER] ...\n\n"
          "[NARRATOR] ...\n\n[PLAYER] ...\n\n[NARRATOR] ...\n\n[PLAYER] is Teo in first person, one to three casual sentences, actions and speech. "
          "[NARRATOR] is 230 to 300 words of vivid, specific prose in past tense that calls Teo \"you\" and lets the other characters talk and act. "
          "No headings, no summary, no comments. Your reply starts with [PLAYER].")


def ask(messages, seed):
    body = dict(messages=messages, temperature=0.85, top_p=0.95, seed=seed, max_tokens=2600, chat_template_kwargs={"enable_thinking": False})
    r = urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900)
    return json.load(r)["choices"][0]["message"]["content"]


def parse(text):
    turns = re.findall(r"\[(PLAYER|NARRATOR)\][:*]*\s*(.*?)(?=\n*\**\[(?:PLAYER|NARRATOR)\]|\Z)", text, re.S)
    turns = [(a, b.strip()) for a, b in turns if b.strip()]
    if turns and turns[0][0] == "NARRATOR":
        turns.insert(0, ("PLAYER", "I look around and wait to see what happens."))
    if turns and turns[-1][0] == "PLAYER":
        turns.pop()
    ok = len(turns) in (4, 6, 8) and all(a == ("PLAYER", "NARRATOR")[k % 2] for k, (a, _) in enumerate(turns))
    return turns if ok else None


def norm(t):
    return re.sub(r"\s+", " ", t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'"))


def hits(text, s):
    """Words of other facts in this text, outside the scene's own passage and brief."""
    own = norm((s.get("passage") or "") + " " + s["where"]).lower() if s["id"] else ""
    text = norm(text)
    if s["id"]:
        text = text.replace(norm(s["passage"]), " ")
    return [m.group(0) for m in re.finditer(S.BANNED, text, re.I) if m.group(0).lower() not in own]


def scrub(text, s):
    """Cut the sentences that touch other facts."""
    passage = norm(s.get("passage") or "")
    text = "\n".join(norm(p) for p in text.split("\n"))
    keep = "\u0001"
    if passage:
        text = text.replace(passage, keep)
    out = []
    for para in text.split("\n"):
        sents = re.split(r"(?<=[.!?])(?=\s)|(?<=[.!?]\")(?=\s)", para)
        out.append("".join(x for x in sents if keep in x or not hits(x, dict(s, passage=s.get("passage") or ""))).strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).replace(keep, passage).strip()


def build(s):
    path = f"{PARTS}/{s['i']:03d}.json"
    if os.path.exists(path):
        return json.load(open(path))
    sysmsg = S.SYSTEM + " Avoid stock phrases. Never invent facts about money, dates, promises, injuries, family or anybody's secrets."
    if s["id"]:
        brief = (f"Scene: {s['where']}.\n\nThis paragraph must appear word for word, unchanged, inside the second [NARRATOR] turn, with your own "
                 f"text before and after it so that it reads as one flowing scene:\n\n{s['passage']}\n\nOutside that paragraph don't add any further "
                 "amount, date, name or detail about what it tells, don't repeat or explain it, and don't say who else knows. Let the talk move on to small things.")
    else:
        brief = (f"Scene: {s['where']}. With {', '.join(s['cast'])}. What happens: {s['event']}. Mood: {s['mood']}. It's a small episode; nothing changes for "
                 "the larger story, nobody is hurt, nobody gives or lends anybody anything, and nobody talks about their past.")
    msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": brief + "\n\n" + FORMAT}]
    best = None
    for k in range(5):
        text = ask(msgs, 1000 * k + s["i"])
        turns = parse(text)
        if not turns or (s["id"] and norm(s["passage"]) not in norm(" ".join(t for a, t in turns if a == "NARRATOR"))):
            print(f"scene {s['i']} {s['id']} try {k}: {'no passage' if turns else 'format'} {re.findall(chr(92)+"[[A-Z]+", text)}", flush=True); continue
        h = hits(" ".join(t for _, t in turns), s)
        kept = len(scrub(" ".join(t for _, t in turns), s).split()) / len(" ".join(t for _, t in turns).split())
        if best is None or len(h) < len(best[1]):
            best = (turns, h)
        if kept > 0.85:  # the rest is cut below
            break
    if best is None and s["id"]:  # the writer kept changing the passage: put it in ourselves
        turns = parse(ask(msgs, 77)) or []
        if len(turns) >= 4:
            a, t = turns[3]; paras = t.split("\n\n"); paras.insert(max(1, len(paras) // 2), s["passage"]); turns[3] = (a, "\n\n".join(paras)); best = (turns, ["inserted"])
    if best is None:
        print(f"scene {s['i']} {s['id']} FAILED", flush=True); return None
    rec = dict(s, turns=[(a, scrub(t, s)) for a, t in best[0]], hits=best[1])
    rec["left"] = hits(" ".join(t for _, t in rec["turns"]), s)
    if s["id"]:
        assert norm(s["passage"]) in norm(" ".join(t for _, t in rec["turns"])), s["id"]
    json.dump(rec, open(path, "w"), ensure_ascii=False)
    return rec


t0 = time.time()
with ThreadPoolExecutor(16) as ex:
    done = []
    for k, r in enumerate(ex.map(build, scenes)):
        done.append(r)
        if k % 20 == 19:
            print(f"{k + 1}/{N + EXTRA} scenes, {time.time() - t0:.0f}s", flush=True)
missing = [s["i"] for s, r in zip(scenes, done) if r is None]
ok = [r for r in done if r and all(t.strip() for _, t in r["turns"])]
json.dump(ok, open(OUT, "w"), ensure_ascii=False)
facts = [r["id"] for r in ok if r["id"]]
print(f"RPBUILD {len(ok)} scenes, {sum(len(t.split()) for r in ok for _, t in r['turns'])} words, facts {len(facts)}/{len(S.BEATS)}, missing {missing}, "
      f"rewritten sentences in {sum(bool(r['hits']) for r in ok)} scenes, left over {[(r['i'], r['left']) for r in ok if r['left']]}, {time.time() - t0:.0f}s", flush=True)
