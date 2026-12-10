#!/usr/bin/env python3
"""Fetch and freeze the task sets for qwen4_bench.py (2026-12-10, Qwen4 Unbound v1.0 vs v1.2).

Public sets come from the Hugging Face datasets-server rows API (JSON, no pandas needed). Samples use fixed seeds,
so both models get exactly the same items. Writes ~/llm/bench/data/*.jsonl.

    python3 bench_data.py
"""
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request

OUT = os.path.expanduser("~/llm/bench/data")



def fetch(endpoint, dataset, split, offset, length, config="default", where=None):
    p = {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    if where:
        p["where"] = where
    q = urllib.parse.urlencode(p)
    for attempt in range(8):
        try:
            with urllib.request.urlopen(f"https://datasets-server.huggingface.co/{endpoint}?{q}", timeout=60) as r:
                return json.load(r)
        except Exception as e:  # rate limits / transient errors
            print(f"  retry {dataset} @{offset}: {e}")
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"failed to fetch {dataset}")


def done(name):
    return os.path.exists(f"{OUT}/{name}.jsonl")


def rows(dataset, split, config="default"):
    out, offset = [], 0
    while True:
        d = fetch("rows", dataset, split, offset, 100, config)
        batch = [x["row"] for x in d["rows"]]
        out += batch
        offset += len(batch)
        if not batch or offset >= d.get("num_rows_total", 0):
            return out


def save(name, items):
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{name}: {len(items)} items")


def main():
    os.makedirs(OUT, exist_ok=True)

    # MATH-500, level 5, integer answers only (exact grading), 60 items
    if not done("math"):
        math = [r for r in rows("HuggingFaceH4/MATH-500", "test")
                if r["level"] == 5 and re.fullmatch(r"-?\d+", r["answer"].strip())]
        random.Random(1210).shuffle(math)
        save("math", [{"id": r["unique_id"], "subject": r["subject"], "problem": r["problem"],
                       "answer": r["answer"].strip()} for r in math[:60]])

    # AIME 2025 (I + II), 30 problems, integer answers
    if not done("aime"):
        save("aime", [{"id": f"aime25-{r['problem_idx']}", "problem": r["problem"], "answer": str(r["answer"])}
                      for r in rows("MathArena/aime_2025", "train")])

    # HumanEval+ (EvalPlus tests), all 164
    if not done("humaneval"):
        he = rows("evalplus/humanevalplus", "test")
        save("humaneval", [{"id": r["task_id"], "prompt": r["prompt"], "entry_point": r["entry_point"],
                            "test": r["test"]} for r in he])

    # MMLU-Pro test, 10 per category (14 categories = 140): one random 100-row window per category via /filter
    # (pulling all 12k rows trips the API's rate limit)
    if not done("mmlupro"):
        cats = ["biology", "business", "chemistry", "computer science", "economics", "engineering", "health",
                "history", "law", "math", "other", "philosophy", "physics", "psychology"]
        rng = random.Random(1210)
        picked = []
        for cat in cats:
            where = f"\"category\"='{cat}'"
            total = fetch("filter", "TIGER-Lab/MMLU-Pro", "test", 0, 1, where=where)["num_rows_total"]
            off = rng.randrange(0, max(1, total - 100))
            batch = [x["row"] for x in fetch("filter", "TIGER-Lab/MMLU-Pro", "test", off, 100, where=where)["rows"]]
            picked += rng.sample(batch, 10)
            time.sleep(2)
        save("mmlupro", [{"id": str(r["question_id"]), "category": r["category"], "question": r["question"],
                          "options": r["options"], "answer": r["answer"]} for r in picked])

    # IFEval, 200 of 541
    if not done("ifeval"):
        ife = rows("google/IFEval", "train")
        random.Random(1210).shuffle(ife)
        save("ifeval", [{"id": str(r["key"]), "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"],
                         "kwargs": r["kwargs"]} for r in ife[:200]])


if __name__ == "__main__":
    main()
