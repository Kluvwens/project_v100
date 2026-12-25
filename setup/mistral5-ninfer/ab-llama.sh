#!/bin/bash
# ab2.sh: label|binary dir (old|new)|engine env|launcher env|extra args   one per line on stdin; llama.cpp engine
cd ~/llm/bench; F="read8k read24k code prose edit code_runs prose_runs edit_runs vram_temp ram_free_gb"; T=~/llm/mistral-tune
declare -A B=([old]=$HOME/llm/llama-dev/build-fp32/bin/llama-server [new]=$T/llama/build-fp32/bin/llama-server)
while IFS='|' read -r l b ev e x; do
  printf '#!/bin/bash\nexport %s\nexec %s "$@"\n' "${ev:-X=1}" "${B[$b]}" > $T/run-llama.sh; chmod +x $T/run-llama.sh
  env $e BIN=$T/run-llama.sh DIR=$T/gguf EXTRA_ARGS="$x" timeout 300 bash ~/start-mistral5.sh </dev/null >/tmp/st2.log 2>&1 || { echo "$l FAILED"; tail -6 /tmp/st2.log | cut -c1-250; continue; }
  SEEDS=${SEEDS:-2} python3 speed_ab.py "lc-$l" 300 ${REQ:+"$REQ"} </dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['label'],{k:d[k] for k in '$F'.split()})"
  grep -oE "moe-cache-mib +: [0-9]+ \(.*margin" ~/llm/mistral5-server.log | cut -c1-140
done; cat $T/ramguard.log
