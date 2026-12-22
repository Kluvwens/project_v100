#!/usr/bin/env python3
"""Long-context check that reads one harbour log once, then asks about it in follow-up turns (the log stays cached).

    python3 ctx_ask.py PROMPT_TOKENS OUT.json [EXTRA_REQUEST_JSON]
Same PROMPT_TOKENS = same log and questions as ctx_lookup.py. Asks: 3 unique hidden facts, 40 days one at a time, then the 60 days in one request.
"""
import json, os, random, re, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_bench as q
target, out = int(sys.argv[1]), sys.argv[2]
extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {"reasoning_effort": "low"}
model = json.load(urllib.request.urlopen(q.URL + "/v1/models", timeout=10))["data"][0]["id"]
hay, _ = q.haystack(int(target / 44.6), seed=target)
truth = {int(d): int(c) for d, c in re.findall(r"^Day (\d+)\. .*? with (\d+) crates", hay, re.M)}
sixty = random.Random(target + 1).sample(sorted(truth), 60)
single = random.Random(target + 2).sample(sorted(truth), 40)
base = [{"role": "user", "content": "Below is a harbour log. Read it, then answer my questions using only the log.\n\n<log>\n" + hay + "\n</log>\n\nReply OK when you have read it."},
        {"role": "assistant", "content": "OK"}]
def ask(question, seed, cap=6000):
    body = {"model": model, "messages": base + [{"role": "user", "content": question}], "temperature": 0.7, "top_p": 0.95, "top_k": 20,
            "seed": seed, "max_tokens": cap, **extra}
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(q.URL + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"}), timeout=3000))
        return r["choices"][0]["message"]["content"] or "", r["usage"]["prompt_tokens"], time.time() - t
    except Exception as e:
        return f"ERR {e} {getattr(e, 'read', lambda: b'')()[:200]}", 0, time.time() - t
rows, t0 = [], time.time()
for name, text, check in q.LONG_QS:
    a, pt, s = ask(text, 7); rows.append(dict(kind="fact", id=name, correct=bool(check(a)), answer=a[-120:], prompt=pt, sec=round(s, 1)))
for i, d in enumerate(single):
    if i == 0 and rows[1]["sec"] > max(20, rows[0]["sec"] / 3):  # the log is not being kept between questions
        print("follow-ups re-read the whole log, skipping the one-at-a-time questions", flush=True); break
    a, pt, s = ask(f"How many crates were brought in on Day {d}? Reply with the number only.", 100 + i)
    n = re.findall(r"\d[\d,]*", a); got = int(n[-1].replace(",", "")) if n else None
    rows.append(dict(kind="single", id=d, truth=truth[d], got=got, correct=got == truth[d], pos=round(d / len(truth), 2), prompt=pt, sec=round(s, 1), **({"answer": a[:200]} if a.startswith("ERR") else {})))
a, pt, s = ask("How many crates were brought in on each of these days: " + ", ".join(map(str, sixty)) + "? Reply with one line per day, in the form 'Day N: crates', and nothing else.", 7)
got = {int(d): int(c.replace(",", "")) for d, c in re.findall(r"Day (\d+)\W+([\d,]+)", a)}
for d in sixty:
    rows.append(dict(kind="sixty", id=d, truth=truth[d], got=got.get(d), correct=got.get(d) == truth[d], pos=round(d / len(truth), 2), prompt=pt, sec=round(s, 1)))
json.dump(rows, open(out, "w"), indent=1)
def score(k): x = [r for r in rows if r["kind"] == k]; return f"{sum(r['correct'] for r in x)}/{len(x)}"
quarters = [f"{sum(r['correct'] for r in g)}/{len(g)}" for g in ([r for r in rows if "pos" in r and min(3, int(r["pos"] * 4)) == i] for i in range(4))]
print(f"ASK facts {score('fact')} | one at a time {score('single')} | sixty at once {score('sixty')} | prompt {rows[0]['prompt']} | first read {rows[0]['sec']}s, then "
      f"{rows[1]["sec"]}s for the next question | by quarter of the log {quarters} | total {time.time() - t0:.0f}s")
