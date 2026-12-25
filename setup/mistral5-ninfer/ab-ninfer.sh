#!/bin/bash
# ab.sh: label|ENV assignments|extra args   one per line on stdin; new engine
cd ~/llm/bench; F="read8k read24k code prose edit code_runs prose_runs edit_runs vram_temp ram_free_gb"
while IFS='|' read -r l e x; do
  env $e EXTRA_ARGS="$x" timeout 170 bash ~/start-mistral5-ninfer.sh </dev/null >/tmp/st.log 2>&1 || { echo "$l FAILED"; tail -4 /tmp/st.log | cut -c1-250; continue; }
  SEEDS=${SEEDS:-2} python3 speed_ab.py "nall-$l" 300 </dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['label'],{k:d[k] for k in '$F'.split()})"
  free -m | awk "NR==2{print \"   used \"\$3\" MB, available \"\$7\" MB\"}"; grep -E "engine ready" ~/llm/mistral5-ninfer.log | cut -c1-140
done; cat ~/llm/mistral-tune/ramguard.log
