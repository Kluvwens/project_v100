#!/usr/bin/env bash
# Profile Qwen4 prompt reading with nsys: where do the GPU and the host spend a 24k-token read?   bash prefill-profile.sh NAME [ENV...]
set -uo pipefail
N=$1; shift
O=$HOME/llm/bench/out/prof; mkdir -p "$O"; rm -f "$O/$N".*
REAL=${BIN:-$HOME/llm/ninfer-v100/ninfer-v100-linux-x64-0.27.0-rtx3090/ninfer-serve}
tmux kill-session -t =llm 2>/dev/null
for _ in $(seq 1 60); do [ "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ] && break; sleep 1; done
env "$@" NINFER_PREFILL_TRACE=1 BIN="env NINFER_PREFILL_TRACE=1 $* nsys profile -y 38 -d 26 --kill none --trace cuda -o $O/$N $REAL" bash ~/start-ninfer.sh | tail -1
python3 - <<P
import json, random, sys, time, urllib.request
sys.argv = ["x", "prof"]; W = "harbor lantern copper violet engine meadow signal orchard granite ribbon falcon winter".split()
def text(n, s):
    r = random.Random(s); return "\n".join(f"Entry {i}: the {r.choice(W)} {r.choice(W)} moved {r.randint(10, 9999)} crates past the {r.choice(W)} gate at {r.randint(0,23)}:{r.randint(10,59)}." for i in range(n))
end = time.time() + 45
while time.time() < end:
    t = time.time(); b = {"model": "qwen", "max_tokens": 1, "messages": [{"role": "user", "content": text(850, time.time())}]}
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})).read()
    print("24k read", round(time.time() - t, 2), "s", flush=True)
P
for _ in $(seq 1 40); do [ -f "$O/$N.nsys-rep" ] && break; sleep 1; done; sleep 3
nsys export --type sqlite -o "$O/$N.sqlite" "$O/$N.nsys-rep" >/dev/null 2>&1
python3 ~/llm/bench/prof_report.py "$O/$N.sqlite"
grep prefill-trace ~/llm/ninfer-server.log | tail -4
tmux kill-session -t =llm 2>/dev/null
# nsys --kill none leaves the server running outside tmux: stop the one this script started (it carries the trace variable)
for p in $(pgrep -x ninfer-serve); do grep -qz "^NINFER_PREFILL_TRACE=1" "/proc/$p/environ" 2>/dev/null && kill "$p"; done
echo PROFILE-DONE
