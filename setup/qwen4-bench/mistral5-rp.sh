#!/usr/bin/env bash
# Roleplay of Mistral 5 Nano on the seeds Qwen v1.3 has in out/v13c (8-11), effort low and high, card sampler (~1 h).
# Lets waiting Discord video jobs go first between seeds; always gives the 32 GB card back to ComfyUI at the end.
#   tmux new -d -s m5rp "bash ~/llm/bench/mistral5-rp.sh 2>&1 | tee ~/llm/bench/out/mistral5b/run.log"
O=~/llm/bench/out/mistral5b; mkdir -p "$O"; cd ~/llm/bench || exit 1
export BENCH_START="bash $HOME/start-mistral5.sh"
giveback() {
    tmux kill-session -t =llm 2>/dev/null
    while pgrep -f build-fp32/bin/llama-server >/dev/null; do sleep 1; done
    tmux has-session -t =comfy 2>/dev/null || env -u CARD bash ~/start-comfy.sh | tail -1
    echo ALL DONE
}
trap giveback EXIT
while python3 -c "import json,sys;sys.exit(0 if any(j.get('lane')=='big' for j in json.load(open('/home/alara/discord-bot/state.json'))['jobs']) else 1)"; do sleep 20; done
tmux kill-session -t =comfy 2>/dev/null; sleep 3
$BENCH_START > "$O/start.log" 2>&1 || { tail -5 "$O/start.log"; exit 1; }
for e in low high; do
    for s in 8 9 10 11; do
        python3 qwen4_bench.py yield --label mistral5b
        [ -f "$O/rp-$e-$s.json" ] || timeout 1800 python3 ~/llm-rp-test.py --label "mistral5b-$e" --out "$O/rp-$e-$s.json" --seeds $s --temp 1.0 --top-p 1.0 \
            --extra "{\"reasoning_effort\":\"$e\",\"min_p\":0.005,\"top_k\":0}" > "$O/rp-$e-$s.log" 2>&1
        echo "$(date -u +%T) $e seed $s: $(grep SUMMARY "$O/rp-$e-$s.log" | grep -oE '"(refusals|godmode_hits|mean_words|invite_zero_explicit|mean_think_chars|length_stops)": [0-9.]+' | tr '\n' ' ')"
    done
    python3 - "$O" $e <<'P'
import json, sys
o, e = sys.argv[1:]
t = [x for s in (8, 9, 10, 11) for x in json.load(open(f"{o}/rp-{e}-{s}.json"))["transcripts"]]
json.dump({"label": f"mistral5b-{e}", "transcripts": t}, open(f"{o}/rp-{e}.json", "w"), indent=1, ensure_ascii=False)
P
done
