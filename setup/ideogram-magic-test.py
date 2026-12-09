"""Time / check the llama.cpp Magic Prompt (merged GGUF on llama-server) against the ComfyUI node's flow.
usage: ~/ComfyUI/venv/bin/python ideogram-magic-test.py URL "prompt" [temperature] [seed] [WxH]
Prints each generation's token counts and speeds and the final caption.
"""
import json
import sys
import time
import urllib.request

sys.path.insert(0, "/home/alara/ComfyUI")
from comfy_extras.nodes_ideogram4 import MAGIC_PROMPT_T2I_BRIEF, MAGIC_PROMPT_T2I_CAPTION, magic_prompt_aspect_ratio  # noqa: E402

url, prompt = sys.argv[1], sys.argv[2]
temp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ratio = magic_prompt_aspect_ratio(*map(int, sys.argv[5].split("x"))) if len(sys.argv) > 5 else "auto"


def generate(system, text):
    raw = "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % (system, text)
    body = {"prompt": raw, "n_predict": 2048, "temperature": temp, "top_k": 20, "top_p": 0.8, "min_p": 0.0,
            "repeat_penalty": 1.0, "seed": seed, "cache_prompt": True}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/completion", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"})))
    t = r["timings"]
    print("  prompt %d tok %.0f t/s, gen %d tok %.1f t/s, wall %.1f s" % (
        t["prompt_n"], t["prompt_per_second"], t["predicted_n"], t["predicted_per_second"], time.time() - t0))
    return json.loads(r["content"].strip())


t0 = time.time()
brief = generate(MAGIC_PROMPT_T2I_BRIEF, "Aspect ratio: {}\nPrompt: {}".format(ratio, prompt))["prompt"]
caption = generate(MAGIC_PROMPT_T2I_CAPTION, "Aspect ratio: {}\nPrompt: {}".format(ratio, brief))
print("total %.1f s" % (time.time() - t0))
print("BRIEF:", brief)
print("CAPTION:", json.dumps(caption, ensure_ascii=False))
