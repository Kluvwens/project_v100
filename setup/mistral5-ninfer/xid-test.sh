#!/bin/bash
# xid.sh NAME old|new nsys|plain "engine env" [seconds]: does this engine survive writing for N s, with or without nsys tracing?
T=~/llm/mistral-tune; N=$1; S=${5:-40}; declare -A B=([old]=$HOME/llm/llama-dev/build-fp32/bin/llama-server [new]=$T/llama/build-fp32/bin/llama-server)
O=~/llm/bench/out/prof/xid-$N; rm -f $O.*; x0=$(journalctl -k -b --no-pager | grep -c "Xid (PCI")
W=""; [ $3 = nsys ] && W="nsys profile --capture-range=none -y 60 -d 8 --kill none --trace cuda --cuda-graph-trace=node -o $O"
printf '#!/bin/bash\nexport %s\nexec %s %s "$@"\n' "${4:-X=1}" "$W" "${B[$2]}" > $T/run-llama.sh
BIN=$T/run-llama.sh DIR=$T/gguf VISION=0 timeout 200 bash ~/start-mistral5.sh </dev/null >/tmp/xid.log 2>&1 || { echo "$N start failed"; tail -3 /tmp/xid.log | cut -c1-200; }
python3 - $S <<'P2'
import json,sys,time,urllib.request
end=time.time()+int(sys.argv[1])
try:
    while time.time()<end:
        b={"max_tokens":200,"seed":1,"temperature":0,"reasoning_effort":"low","messages":[{"role":"user","content":"Write a long, vivid short story, at least 900 words, about a lighthouse keeper who finds a door in the cliff."}]}
        r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})))
        print(round(r["timings"]["predicted_per_second"],1),end=" ",flush=True)
except Exception as e: print("DIED",type(e).__name__,end=" ")
P2
echo "| $N: new Xid lines $(( $(journalctl -k -b --no-pager | grep -c "Xid (PCI") - x0 )), server $(pgrep -x llama-server >/dev/null && echo alive || echo GONE)"
tmux kill-session -t =llm 2>/dev/null; pkill -x llama-server; sleep 3
