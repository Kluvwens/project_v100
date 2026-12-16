"""Time the Ideogram enhancer's T2I call against a running llama-server: prefill vs decode, prompt-cache reuse.
The last N live T2I prompts from ~/discord-bot/magic-captions.jsonl, one try each. usage: python enhancer-speed-bench.py URL N [label]"""
import importlib.util, json, os, sys, time, urllib.request

sys.path.insert(0, os.path.expanduser("~/ComfyUI"))
spec = importlib.util.spec_from_file_location(
    "pe", os.path.expanduser("~/ComfyUI/custom_nodes/ideogram_magic_fast/prompt_enhancer.py"))
pe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pe)

url, n = sys.argv[1], int(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else ""
rows = [json.loads(l) for l in open(os.path.expanduser("~/discord-bot/magic-captions.jsonl"))]
prompts = [r["prompt"] for r in rows if r.get("backend") == "qwen3vl" and not r["images"]][-n:]
stats = []


def chat(system, content, schema, seed):
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "seed": seed, "max_tokens": 2048, "temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0,
            "repeat_penalty": 1.0, "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "caption", "schema": schema}}}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    t = r.get("timings", {})
    stats.append(dict(wall=time.time() - t0, prompt_n=t.get("prompt_n"), cache_n=t.get("cache_n"),
                      prompt_ms=t.get("prompt_ms"), pred_n=t.get("predicted_n"), pred_ms=t.get("predicted_ms"),
                      draft_n=t.get("draft_n"), draft_acc=t.get("draft_n_accepted")))
    return r["choices"][0]["message"]["content"]


for i, p in enumerate(prompts):
    try:
        pe._t2i_once(chat, p, 1024, 1024, 42 + i, True)
    except Exception as e:
        print("error", e)
    s = stats[-1]
    print("%s #%d wall %.2f s | prompt %s tok (+%s cached) %.0f ms | gen %s tok %.0f ms = %.1f t/s | draft %s/%s" % (
        label, i, s["wall"], s["prompt_n"], s["cache_n"], s["prompt_ms"] or 0, s["pred_n"], s["pred_ms"] or 0,
        1000 * (s["pred_n"] or 0) / (s["pred_ms"] or 1), s["draft_acc"], s["draft_n"]), flush=True)
