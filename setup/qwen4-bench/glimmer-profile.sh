#!/usr/bin/env bash
# Profile Glimmer (llama.cpp) with nsys. BIN picks the build, PENV="A=1 B=2" sets engine variables.   bash glimmer-profile.sh NAME read|write [LAUNCHER ENV...]
set -uo pipefail
N=$1; MODE=$2; shift 2
O=$HOME/llm/bench/out/prof; mkdir -p "$O"; rm -f "$O/$N".*
REAL=${BIN:-$HOME/llm/llama-volta/build-fp32/bin/llama-server}
tmux kill-session -t =llm 2>/dev/null
for _ in $(seq 1 60); do [ "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] && break; sleep 1; done
env "$@" BIN="env LLM_PROFILE_RUN=1 ${PENV:-} nsys profile -y ${DELAY:-45} -d 20 --kill none --trace cuda --cuda-graph-trace=node -o $O/$N $REAL" bash ~/start-glimmer.sh | tail -1
python3 - "$MODE" "${DELAY:-45}" <<'P'
import json, random, sys, time, urllib.request
W = "harbor lantern copper violet engine meadow signal orchard granite ribbon falcon winter".split()
def text(n, s):
    r = random.Random(s); return "\n".join(f"Entry {i}: the {r.choice(W)} {r.choice(W)} moved {r.randint(10, 9999)} crates past the {r.choice(W)} gate at {r.randint(0,23)}:{r.randint(10,59)}." for i in range(n))
read = sys.argv[1] == "read"; end = time.time() + int(sys.argv[2]) + 15
while time.time() < end:
    t = time.time()
    q = text(300, t) if read else "Write a Python class for an LRU cache with a time limit per entry, with comments and tests."
    b = {"model": "glimmer", "max_tokens": 1 if read else 400, "seed": 1, "messages": [{"role": "user", "content": q}]}
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})))
    x = r.get("timings", {}); print({k: round(v, 1) for k, v in x.items() if k in ("prompt_n", "prompt_per_second", "predicted_per_second", "draft_n", "draft_n_accepted", "predicted_n")}, flush=True)
P
for _ in $(seq 1 40); do [ -f "$O/$N.nsys-rep" ] && break; sleep 1; done; sleep 3
nsys export --type sqlite -o "$O/$N.sqlite" "$O/$N.nsys-rep" >/dev/null 2>&1
python3 ~/llm/bench/prof_report.py "$O/$N.sqlite" 150
tmux kill-session -t =llm 2>/dev/null
# nsys --kill none leaves the server running outside tmux: stop only the one this script started
for p in $(pgrep -x llama-server); do grep -qz "^LLM_PROFILE_RUN=1" "/proc/$p/environ" 2>/dev/null && kill "$p"; done
echo PROFILE-DONE
