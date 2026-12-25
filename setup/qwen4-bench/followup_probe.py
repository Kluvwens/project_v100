#!/usr/bin/env python3
"""How long a follow-up waits after a ~20k-token document: a different question about it, and a normal next chat turn
(earlier thinking left out, as most frontends do). About 40 s.     python3 followup_probe.py LABEL"""
import json, random, sys, urllib.request
r = random.Random(); W = "harbor lantern copper violet engine meadow signal orchard granite ribbon falcon winter".split()
doc = "\n".join(f"Entry {i}: the {r.choice(W)} {r.choice(W)} moved {r.randint(10, 9999)} crates past the {r.choice(W)} gate." for i in range(1000))
def ask(m):
    b = {"messages": m, "max_tokens": 1500, "seed": 1, "reasoning_effort": "low"}
    j = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300))
    return j["choices"][0]["message"]["content"] or "", j["timings"]
q = lambda s: {"role": "user", "content": s}
base = [q(f"<log>\n{doc}\n</log>\nReply OK."), {"role": "assistant", "content": "OK"}]
a1, t1 = ask(base + [q("How many crates in entry 500? Number only.")])
a2, t2 = ask(base + [q("How many crates in entry 700? Number only.")])
a3, t3 = ask(base + [q("How many crates in entry 700? Number only."), {"role": "assistant", "content": a2}, q("And entry 900? Number only.")])
a4, t4 = ask(base + [q("How many crates in entry 700? Number only."), {"role": "assistant", "content": a2}, q("And entry 900? Number only."), {"role": "assistant", "content": a3}, q("And entry 100? Number only.")])
truth = [doc.split(f"Entry {n}: ")[1].split(" moved ")[1].split()[0] for n in (500, 700, 900, 100)]
f = lambda t: f"{t['prompt_n']} tok {t['prompt_ms'] / 1000:.1f}s"
print(f"{sys.argv[1]}: first {f(t1)} | other question {f(t2)} | next turn {f(t3)} | turn after {f(t4)} | writes {t4['predicted_per_second']:.0f} t/s | right {sum(x in a.replace(',', '') for x, a in zip(truth, (a1, a2, a3, a4)))}/4", flush=True)
