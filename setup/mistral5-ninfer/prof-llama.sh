#!/bin/bash
# prof-llama.sh NAME [engine-env] [launcher-env] [extra args]
# Never use --cuda-graph-trace=node with this engine: nsys 2025.1.3 on driver 580 crashes it (Xid 13). CUDA graphs are switched off
# instead, so every kernel is recorded; writing is a bit slower that way.
T=~/llm/mistral-tune; O=~/llm/bench/out/prof; mkdir -p $O; N=$1; rm -f $O/$N.*
printf '#!/bin/bash\nexport %s\nexec nsys profile -y 58 -d 8 --kill none --trace cuda --cuda-graph-trace=graph -o %s %s "$@"\n' "GGML_CUDA_DISABLE_GRAPHS=1 ${2:-X=1}" "$O/$N" "$T/llama/build-fp32/bin/llama-server" > $T/run-llama.sh
env $3 BIN=$T/run-llama.sh DIR=$T/gguf VISION=0 EXTRA_ARGS="$4" timeout 200 bash ~/start-mistral5.sh </dev/null | tail -1 | cut -c1-100
python3 - <<'P'
import json,time,urllib.request
end=time.time()+42
while time.time()<end:
    b={"max_tokens":300,"seed":1,"reasoning_effort":"low","messages":[{"role":"user","content":"Write a long, vivid short story, at least 900 words, about a lighthouse keeper who finds a door in the cliff."}]}
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})))["timings"]
    print(round(r["predicted_per_second"],1),end=" ",flush=True)
P
echo; for _ in $(seq 40); do [ -f $O/$N.nsys-rep ] && break; sleep 1; done; sleep 2
nsys export --type sqlite -o $O/$N.sqlite $O/$N.nsys-rep >/dev/null 2>&1
python3 ~/llm/bench/prof_report.py $O/$N.sqlite 130 | head -30
sqlite3 -version >/dev/null 2>&1; python3 - $O/$N.sqlite <<'P'
import sqlite3,sys
c=sqlite3.connect(sys.argv[1])
for r in c.execute("select copyKind,count(*),sum(bytes)/1e6,sum(end-start)/1e6 from CUPTI_ACTIVITY_KIND_MEMCPY group by copyKind"): print("copy",r)
P
tmux kill-session -t =llm; pkill -x llama-server; sleep 3
