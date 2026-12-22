#!/usr/bin/env python3
"""About one minute: reading speed at ~8k and ~24k tokens, writing speed on code / prose / edit (3 fixed seeds each, sampled).

    python3 speed_ab.py LABEL [MAX_TOKENS] [EXTRA_REQUEST_JSON]     appends one JSON line to ~/llm/bench/out/speed-ab.jsonl
"""
import json, os, random, statistics as st, subprocess, sys, time, urllib.request
URL = "http://127.0.0.1:8080"
label, maxtok = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 500
extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
SEEDS = range(1, 1 + int(os.environ.get("SEEDS", 3)))  # same prompts and seeds every run, so setups are comparable
model = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=10))["data"][0]["id"]
W = "harbor lantern copper violet engine meadow signal orchard granite ribbon falcon winter ledger compass velvet timber".split()

def text(n, seed):  # unique text, so nothing is served from the chat cache
    r = random.Random(seed)
    return "\n".join(f"Entry {i}: the {r.choice(W)} {r.choice(W)} moved {r.randint(10, 9999)} crates past the {r.choice(W)} gate at {r.randint(0,23)}:{r.randint(10,59)}." for i in range(n))

CODE = "\n".join(f"def handler_{i}(request, store):\n    key = request.get('{a}_{b}')\n    if key is None:\n        return error(400, 'missing {a}')\n    return store.fetch(key, limit={i * 7 + 3})\n"
                 for i, (a, b) in enumerate((a, b) for a in W[:6] for b in W[6:9]))
GEN = {"code": "Write a self-contained Python 3 module implementing an LRU cache with TTL expiration, thread safety and unit tests.",
       "prose": "Write a long, vivid short story, at least 900 words, about a lighthouse keeper who finds a door in the cliff.",
       "edit": "Return this whole file unchanged except: rename the parameter `store` to `db` everywhere. Output only the code.\n\n" + CODE}

def ask(content, n, seed):
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": n, "seed": seed, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": content}], **extra}
    t0, first, usage, out = time.time(), None, None, []
    with urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: {"): continue
            j = json.loads(line[6:]); usage = j.get("usage") or usage
            d = (j.get("choices") or [{}])[0].get("delta", {})
            t = d.get("content") or d.get("reasoning_content") or d.get("reasoning")
            if t:
                first = first or time.time(); out.append(t)
    return usage["prompt_tokens"], usage["completion_tokens"], first - t0, time.time() - first, "".join(out)

ask("Say hello.", 40, 0); ask(text(30, 1), 40, 0)  # warm-up
res = {"label": label, "model": model, "time": time.strftime("%F %T")}
base = random.randrange(10**9)
for name, n, reps in (("read8k", 280, 2), ("read24k", 850, 1)):
    v = [ask(text(n, base + n + k) + "\n\nReply with OK.", 4, k) for k in range(reps)]
    res[name] = round(st.median(p / t for p, _, t, _, _ in v)); res[name + "_tok"] = v[0][0]
for name, prompt in GEN.items():
    v = [ask(f"[{s}]\n" + prompt, maxtok, s) for s in SEEDS]
    res[name] = round(sum(c - 1 for _, c, _, _, _ in v) / sum(d for _, _, _, d, _ in v), 1); res[name + "_runs"] = [round((c - 1) / d) for _, c, _, d, _ in v]
q = subprocess.run("nvidia-smi -i 1 --query-gpu=memory.used,temperature.gpu --format=csv,noheader,nounits; free -g | awk '/Mem/{print $7}'", shell=True, capture_output=True, text=True).stdout.split("\n")
res["vram_temp"], res["ram_free_gb"] = q[0], q[1]
open(os.path.expanduser("~/llm/bench/out/speed-ab.jsonl"), "a").write(json.dumps(res) + "\n")
print(json.dumps(res))
