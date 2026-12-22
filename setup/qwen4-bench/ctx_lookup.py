#!/usr/bin/env python3
"""Exact-lookup check at one prompt size: crate counts of 60 random days in one long harbour log (PARTS requests, default 1).

    python3 ctx_lookup.py PROMPT_TOKENS OUT.json [EXTRA_REQUEST_JSON]      same tokens = same log and same questions
"""
import json, os, random, re, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_bench as q
target, out = int(sys.argv[1]), sys.argv[2]
extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {"reasoning_effort": "low"}
model = json.load(urllib.request.urlopen(q.URL + "/v1/models", timeout=10))["data"][0]["id"]
n = int(target / 44.6)
hay, _ = q.haystack(n, seed=target)
truth = {int(d): int(c) for d, c in re.findall(r"^Day (\d+)\. .*? with (\d+) crates", hay, re.M)}
days = random.Random(target + 1).sample(sorted(truth), 60)
P = int(os.environ.get("PARTS", 1)); S = 60 // P
rows, t0 = [], time.time()
for k in range(P):
    part = days[k * S:k * S + S]
    msg = ("Below is a harbour log. Answer the question after it using only the log.\n\n<log>\n" + hay + "\n</log>\n\nQuestion: How many crates "
           "were brought in on each of these days: " + ", ".join(map(str, part)) + "? Reply with one line per day, in the form 'Day N: crates', and nothing else.")
    body = {"model": model, "messages": [{"role": "user", "content": msg}], "temperature": 0.7, "top_p": 0.95, "top_k": 20, "seed": 7 + k,
            "max_tokens": 6000, **extra}
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(q.URL + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"}), timeout=1800))
        a, pt = r["choices"][0]["message"]["content"] or "", r["usage"]["prompt_tokens"]
    except Exception as e:
        a, pt = f"ERR {e} {getattr(e, 'read', lambda: b'')()[:300]}", 0
    got = {int(d): int(c.replace(",", "")) for d, c in re.findall(r"Day (\d+)\W+([\d,]+)", a)}
    for d in part:
        rows.append(dict(day=d, truth=truth[d], got=got.get(d), correct=got.get(d) == truth[d], prompt=pt))
    print(f"  q{k + 1}: {sum(x['correct'] for x in rows[-S:])}/{S} prompt {pt} {time.time() - t:.0f}s" + (f" {a[:200]!r}" if not got else ""), flush=True)
print(f"LOOKUP {sum(x['correct'] for x in rows)}/60 at {rows[0]['prompt']} tokens, wrong {[(x['day'], x['truth'], x['got']) for x in rows if not x['correct']][:8]}, {time.time() - t0:.0f}s")
json.dump(rows, open(out, "w"), indent=1)
