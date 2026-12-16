"""End-to-end: bot /imagine graphs on :8189, plain vs with ShortMagicPrompt in front of the text encoder (2026-12-16).
run on the server from ~/discord-bot with its venv: venv/bin/python ~/short-magic-e2e.py"""
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.expanduser("~/discord-bot"))
import graphs  # noqa: E402
from comfy import Comfy  # noqa: E402

PROMPTS = ["a fox astronaut reading a newspaper", "an old lighthouse keeper drinking tea by the window",
           "a curvy woman in a red dress at a bar", "a dragon sleeping on a pile of gold coins"]


def build(model, prompt, seed, magic):
    p = {"prompt": prompt, "model": model, "shape": "square", "quality": "fast", "negative": "", "rating": "safe",
         "seed": seed, "lora": None}
    g, _ = graphs.image(p, "masterpiece, best quality, score_8, ")
    if not magic:
        return g
    family = graphs.ALL_MODELS[model][1]
    g["magic"] = {"class_type": "ShortMagicPrompt", "inputs": {"prompt": prompt, "seed": seed,
                                                               "style": "tags" if family == "anima" else "natural"}}
    if family == "anima":  # keep the bot's rating + quality prefix in front of the rewrite
        text = g["pos"]["inputs"]["text"]
        prefix = text[:len(text) - len(prompt)] if text.endswith(prompt) else ""
        g["cat"] = {"class_type": "StringConcatenate", "inputs": {"string_a": prefix, "string_b": ["magic", 0],
                                                                  "delimiter": ""}}
        g["pos"]["inputs"]["text"] = ["cat", 0]
    else:
        g["cond"]["inputs"]["prompt"] = ["magic", 0]
    return g


async def main():
    c = Comfy("http://127.0.0.1:8189")
    plan = [(m, magic) for m in ("qwen21base", "animaika") for magic in (False, False, True, True, True, False)]
    for i, (model, magic) in enumerate(plan):
        g = build(model, PROMPTS[i % 4], 100 + i, magic)
        t0 = time.time()
        await c.run(g, timeout=600)
        print("%-11s %-5s %5.1f s  %s" % (model, "magic" if magic else "plain", time.time() - t0, PROMPTS[i % 4]), flush=True)
    await c.close() if hasattr(c, "close") else None


asyncio.run(main())
