# Smoke-test llama-server on :8080: one short chat, one ~16k-token prompt; prints speeds from the server's timings.
#   python3 llm-test.py
import json
import time
import urllib.request


def ask(content, max_tokens):
    body = {"model": "qwen", "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0.6}
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req))
    tm = r.get("timings", {})
    print(f"prompt {tm.get('prompt_n')} tok @ {tm.get('prompt_per_second', 0):.0f} t/s | "
          f"gen {tm.get('predicted_n')} tok @ {tm.get('predicted_per_second', 0):.1f} t/s | wall {time.time() - t0:.1f}s")
    return r["choices"][0]["message"]


m = ask("In two sentences, what is a Tesla V100 good for today?", 400)
print("reasoning chars:", len(m.get("reasoning_content") or ""), "| answer:", (m.get("content") or "")[:400])
filler = " ".join(f"Line {i}: the quick brown fox jumps over the lazy dog near the river bank." for i in range(1100))
m = ask(filler + "\n\nWhat is the number of the last line above? Answer with just the number.", 300)
print("answer:", (m.get("content") or "")[:200])
