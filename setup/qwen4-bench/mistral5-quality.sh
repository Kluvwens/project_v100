#!/usr/bin/env bash
# Short quality set for Mistral 5 Nano on the running server (~30 min). Same tests as Qwen 4 and Glimmer, at the card's sampler.
#   bash mistral5-quality.sh [LABEL] [tools vision ctx rp hard]
cd ~/llm/bench || exit 1
L=${1:-mistral5}; shift || true
O=~/llm/bench/out/$L; mkdir -p "$O"
LOW='{"reasoning_effort":"low","temperature":1.0,"top_p":1.0,"top_k":0,"min_p":0.005}'
HIGH='{"reasoning_effort":"high","temperature":1.0,"top_p":1.0,"top_k":0,"min_p":0.005}'
for t in ${@:-tools vision ctx rp hard}; do
    s=$(date +%s)
    case $t in
        tools)  timeout 600  python3 tool_check.py "$O/tools-low.json" --repeat 1 --temp 1.0 --top-k 0 --extra "$LOW" ;;
        vision) timeout 600  ~/ComfyUI/venv/bin/python vision_check.py "$O/vision.json" "$LOW" ;;
        ctx)    timeout 1200 python3 ctx_ask.py 110000 "$O/ctx110k.json" "$LOW" ;;
        rp)     timeout 1200 python3 ~/llm-rp-test.py --label "$L" --out "$O/rp-low.json" --seeds 4 --temp 1.0 --top-p 1.0 --extra "$LOW" ;;
        hard)   timeout 1500 python3 ~/llm-qual-eval.py --label "$L-hard" --json-out "$O/hard.json" --suite hard --temp 1.0 --top-p 1.0 --extra "$HIGH" ;;
    esac > "$O/$t.log" 2>&1
    echo "=== $t: exit $?, $(( $(date +%s) - s )) s"
    case $t in vision) grep -E "MISS|^VISION" "$O/$t.log" ;; hard) grep -E "^hard_|TOTAL" "$O/$t.log" ;; tools) grep -iE "miss|fail" "$O/$t.log" | cut -c1-250; tail -1 "$O/$t.log" ;; *) tail -2 "$O/$t.log" ;; esac
done | tee "$O/quality.log"
echo ALL DONE | tee -a "$O/quality.log"
