#!/usr/bin/env python3
"""Normal-length speed: three different ~8k-token prompts, 600-token answers. Prints reading and writing speed as seen by the client.

    python3 speed_probe.py [EXTRA_REQUEST_JSON]
"""
import json, os, statistics as st, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_bench as q
extra = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"reasoning_effort": "low"}
model = json.load(urllib.request.urlopen(q.URL + "/v1/models", timeout=10))["data"][0]["id"]
rd, wr = [], []
for s in range(4):  # the first one only warms up
    hay, _ = q.haystack(180, seed=9000 + s)
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 600, "seed": s, "temperature": 0.7, "top_p": 0.95, "top_k": 20, **extra,
            "messages": [{"role": "user", "content": hay + "\n\nWrite a long short story, at least 900 words, about the busiest captain in this log."}]}
    t0, first, usage = time.time(), None, None
    with urllib.request.urlopen(urllib.request.Request(q.URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: {"): continue
            j = json.loads(line[6:]); usage = j.get("usage") or usage
            d = (j.get("choices") or [{}])[0].get("delta", {})
            if first is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")): first = time.time()
    if s: rd.append(usage["prompt_tokens"] / (first - t0)); wr.append((usage["completion_tokens"] - 1) / (time.time() - first))
print(f"SPEED at ~{usage['prompt_tokens']} tokens: reads {st.median(rd):.0f} t/s, writes {st.median(wr):.0f} t/s (three runs {[round(x) for x in wr]})")
