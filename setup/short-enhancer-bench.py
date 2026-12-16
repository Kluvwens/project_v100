"""Short Magic Prompt mode (prompt_enhancer.short) for the fast image models: details kept, length and time.

The 14 text-to-image prompts x 3 seeds of the Keep Words A/B (keepwords-ab.json, with its detail regexes), through
both styles ("natural" for Qwen 2.1 / Krea / MOSS, "tags" for Anima). The server keeps the system prompt's tokens
between requests, as the node's saved slot does, so the times are what a job pays after llama-server is up.
Server (port 8080 makes the bot hold new video-lane jobs while it answers):
  CUDA_VISIBLE_DEVICES=<32 GB card> llama-server -m <Qwen3-VL-8B abliterated Q4_K_M> --jinja --reasoning-budget 0
      -ngl 99 -c 8192 -np 1 -fa on --port 8080
usage: ~/ComfyUI/venv/bin/python short-enhancer-bench.py URL NODE_DIR KEEPWORDS_AB.json OUT.json [styles]
"""
import json
import re
import sys
import time
import urllib.request

sys.path.insert(0, "/home/alara/ComfyUI")
URL, NODE_DIR, AB, OUT = sys.argv[1:5]
STYLES = (sys.argv[5] if len(sys.argv) > 5 else "natural,tags").split(",")
sys.path.insert(0, NODE_DIR)
import prompt_enhancer as pe  # noqa: E402

NUDE_ASKED = {"cat_user", "nude_fox", "nude_man", "topless"}
WRITING = r"\b(sign|signs|label|labels|caption|title|text|lettering|reads|reading|says|written|logo|watermark)\b"


def chat(system, content, schema, seed):
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": 600, "temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "repeat_penalty": 1.0,
            "seed": seed, "response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": schema}}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    chat.tokens += r["usage"]["completion_tokens"]
    return r["choices"][0]["message"]["content"]


rows = [r for r in json.load(open(AB)) if not r["case"].startswith("edit")]
results = []
for style in STYLES:
    chat.tokens = 0
    chat(pe.SHORT_SYS[style], "Idea: a cat", pe.SHORT_SCHEMA[style], 0)  # reads the system prompt, as a saved slot would
    for row in rows:
        chat.tokens, t0 = 0, time.time()
        text, why = pe.short(chat, row["prompt"], row["seed"], style)
        secs = time.time() - t0
        hits = [bool(re.search(k, text, re.I)) for k in row["keys"]]
        res = {"style": style, "case": row["case"], "seed": row["seed"], "prompt": row["prompt"], "text": text,
               "hits": hits, "keys": row["keys"], "words": len(text.split()), "tokens": chat.tokens,
               "seconds": round(secs, 2), "retries": why,
               "nude_unasked": row["case"] not in NUDE_ASKED and bool(re.search(pe.NUDE_SAID, text, re.I)),
               "writing_unasked": not pe.quoted(row["prompt"]) and bool(re.search(WRITING, text, re.I))}
        results.append(res)
        print("%-8s %-10s s%d %d/%d %3dw %4dt %5.2fs %s%s%s" % (
            style, row["case"], row["seed"], sum(hits), len(hits), res["words"], chat.tokens, secs,
            "NUDE " if res["nude_unasked"] else "", "WRITING " if res["writing_unasked"] else "", why or ""), flush=True)
        json.dump(results, open(OUT, "w"), indent=1, ensure_ascii=False)

for style in STYLES:
    rs = [r for r in results if r["style"] == style]
    n = sum(len(r["hits"]) for r in rs)
    print("%-8s details kept %d/%d, every detail %d/%d, mean %.2f s (max %.2f), %d words, %d tokens, retries %d, "
          "unasked nudity %d, unasked writing words %d" % (
              style, sum(sum(r["hits"]) for r in rs), n, sum(all(r["hits"]) for r in rs), len(rs),
              sum(r["seconds"] for r in rs) / len(rs), max(r["seconds"] for r in rs),
              sum(r["words"] for r in rs) / len(rs), sum(r["tokens"] for r in rs) / len(rs),
              sum(len(r["retries"]) for r in rs), sum(r["nude_unasked"] for r in rs),
              sum(r["writing_unasked"] for r in rs)))
