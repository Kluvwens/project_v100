#!/usr/bin/env bash
# Glimmer: ms per draft-and-check step and draft acceptance, which do not depend on the sampled text the way tokens/s does.
# bash step_ab.sh LABEL [LAUNCHER ENV...]   (SEEDS=8 per prompt, 200 tokens each)
set -uo pipefail
L=$1; shift
tmux kill-session -t =llm 2>/dev/null
for _ in $(seq 1 60); do [ "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] && break; sleep 1; done
env "$@" bash ~/start-glimmer.sh > /tmp/ab-start.log 2>&1 || { echo "$L: FAILED TO START"; tail -5 /tmp/ab-start.log; exit 1; }
python3 - "$L" "${SEEDS:-8}" <<'P'
import json, sys, statistics as st, urllib.request
P = {"code": "Write a Python class for an LRU cache with a time limit per entry, with comments and tests.",
     "prose": "Write a short story about a lighthouse keeper who finds a letter in a bottle."}
def go(q, s):
    b = {"model": "glimmer", "max_tokens": 200, "seed": s, "messages": [{"role": "user", "content": q}]}
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})))["timings"]
go(P["code"], 99)
for n, q in P.items():
    R = [go(q, s) for s in range(1, int(sys.argv[2]) + 1)]
    steps = [r["predicted_n"] - r["draft_n_accepted"] for r in R]; ms = [r["predicted_ms"] / k for r, k in zip(R, steps)]
    print(f"{sys.argv[1]:10} {n:5} {st.mean(ms):6.2f} ms/step (sd {st.stdev(ms):.2f})  accepted/step {sum(r['draft_n_accepted'] for r in R)/sum(steps):.3f}  "
          f"{sum(r['predicted_n'] for r in R)/sum(r['predicted_ms'] for r in R)*1e3:5.1f} tok/s  runs {[round(r['predicted_per_second']) for r in R]}", flush=True)
P
tmux kill-session -t =llm 2>/dev/null
