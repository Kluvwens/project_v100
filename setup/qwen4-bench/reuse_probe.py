#!/usr/bin/env python3
"""What gets re-read after a ~20k-token document: other questions, the same prompt again (regenerate), a chat turn, and regenerating a chat turn."""
import json, random, urllib.request
r = random.Random(); W = "harbor lantern copper violet engine meadow signal orchard granite ribbon falcon winter".split()
doc = "\n".join(f"Entry {i}: the {r.choice(W)} {r.choice(W)} moved {r.randint(10, 9999)} crates past the {r.choice(W)} gate." for i in range(1000))
def ask(name, m, seed=1):
    b = {"messages": m, "max_tokens": 900, "seed": seed, "reasoning_effort": "low"}
    j = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300))
    t = j["timings"]; print(f"{name}: read {t['prompt_n']} tok in {t['prompt_ms'] / 1000:.1f}s", flush=True); return j["choices"][0]["message"]["content"] or ""
q = lambda s: {"role": "user", "content": s}
base = [q(f"<log>\n{doc}\n</log>\nReply OK."), {"role": "assistant", "content": "OK"}]
n = lambda k: q(f"How many crates in entry {k}? Number only.")
ask("first question", base + [n(500)])
for i, k in enumerate((700, 300, 200)): ask(f"other question {i + 1}", base + [n(k)])
c = base + [n(200)]; a = ask("regenerate", c, 2); ask("regenerate again", c, 3)
c += [{"role": "assistant", "content": a}, q("Write a 150-word scene in that harbor.")]
ask("next turn", c); ask("regenerate that turn", c, 2); ask("regenerate again", c, 3)
