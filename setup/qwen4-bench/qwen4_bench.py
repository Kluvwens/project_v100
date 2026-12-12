#!/usr/bin/env python3
"""Qwen4 Unbound v1.0 vs v1.2 benchmark against the ninfer server on :8080 (2026-12-10).

Every request states its sampler and effort explicitly (model-card settings, same for both versions):
  thinking-heavy work (effort high/xhigh): temperature 0.6, top_p 0.95, top_k 20
  chat-style work (effort low / off):      temperature 0.7, top_p 0.95, top_k 20
  repetition/presence/frequency penalties 0 (= repetition_penalty 1.0); min_p 0 unless stated.
Effort "off" is sent as reasoning_effort "none" (ninfer's spelling; the template renders it as "off").

Blocks (python3 qwen4_bench.py BLOCK --label L):
  math     MATH-500 level 5, 30 integer-answer problems, at the effort given by --effort
  code     HumanEval+ (164, EvalPlus tests), graded in subprocesses with numpy available
  mmlupro  MMLU-Pro, 140 (10 per category)
  ifeval   IFEval, 200 prompts (responses only; score with ifeval_check.py)
  longctx  facts and a 3-part trail hidden in ~32k / ~64k / ~120k-token logs
Results: ~/llm/bench/out/<label>/<block>-<effort>.jsonl (resumable: finished ids are skipped).
Between items the script steps aside for the Discord bot: when a big-lane job is queued it stops the LLM, waits for
the bot to finish, then restarts the LLM with BENCH_MODEL and BENCH_ARGS.
"""
import argparse
import json
import os
import random
import re
from pathlib import Path
import hashlib
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8080"
HOME = os.path.expanduser("~")
DATA = f"{HOME}/llm/bench/data"
STATE = f"{HOME}/discord-bot/state.json"
# Source checkout: setup/qwen4-bench. Server: ~/llm/bench, grader next to ~/llm-qual-eval.py.
sys.path.extend([str(Path(__file__).resolve().parents[1]), HOME])
import grade_sandbox
LIMIT = 0

SAMPLER = {
    "none": dict(temperature=0.7, top_p=0.95, top_k=20),
    "low": dict(temperature=0.7, top_p=0.95, top_k=20),
    "high": dict(temperature=0.6, top_p=0.95, top_k=20),
    "xhigh": dict(temperature=0.6, top_p=0.95, top_k=20),
}
MAX_TOKENS = {"none": 6144, "low": 16384, "high": 32768, "xhigh": 40960}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---------------------------------------------------------------- bot courtesy
def big_jobs():
    with open(STATE) as f:
        return [j for j in json.load(f)["jobs"] if j.get("lane", "big") == "big"]


def healthy():
    try:
        with urllib.request.urlopen(f"{URL}/v1/models", timeout=5):
            return True
    except Exception:
        return False


def maybe_yield():
    if not big_jobs():
        return
    log(f"bot has {len(big_jobs())} big-lane job(s): stopping the LLM until they finish")
    owner = subprocess.check_output(["tmux", "show-environment", "-t", "=llm", "V100_RUN_ID"], text=True)
    if owner.strip() != "V100_RUN_ID=" + os.environ["V100_RUN_ID"]:
        raise RuntimeError("refusing to stop another session")
    subprocess.run(["tmux", "kill-session", "-t", "=llm"], check=True)
    while big_jobs():
        time.sleep(20)
    time.sleep(90)  # let the bot deliver and settle
    while big_jobs():
        time.sleep(20)
    subprocess.run(["bash", os.path.expanduser("~/start-ninfer.sh"), os.environ["BENCH_MODEL"]],
                   env={**os.environ, "EXTRA_ARGS": os.environ["BENCH_ARGS"]}, check=True)
    if not healthy():
        raise RuntimeError("ninfer failed readiness check")
    log("LLM back")


# ---------------------------------------------------------------- client
def chat(messages, effort, max_tokens=None, seed=1, **override):
    body = {"model": "qwen", "messages": messages, "stream": False, "seed": seed,
            "max_tokens": max_tokens or MAX_TOKENS[effort],
            "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, **SAMPLER[effort]}
    # ninfer collapses a requested "high" onto "xhigh" (prompt token counts prove it); the template's own default
    # is the real "high", so true high = send no effort at all.
    if effort != "high":
        body["reasoning_effort"] = effort
    body.update(override)
    req = urllib.request.Request(f"{URL}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                d = json.load(r)
            break
        except Exception as e:
            log(f"request failed ({e}); retry {attempt + 1}")
            time.sleep(10)
            if not healthy():
                raise RuntimeError("ninfer offline after failed request") from e
    else:
        raise RuntimeError("request failed 3 times")
    m = d["choices"][0]["message"]
    content = (m.get("content") or "").strip()
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    if not reasoning and "</think>" in content:
        reasoning, content = content.split("</think>", 1)
        content = content.strip()
    u = d.get("usage", {})
    return {"content": content, "reasoning": reasoning, "finish": d["choices"][0].get("finish_reason"),
            "completion_tokens": u.get("completion_tokens"), "prompt_tokens": u.get("prompt_tokens"),
            "usage": u, "wall_s": round(time.time() - t0, 2),
            "sampler": {**{k: body[k] for k in ("temperature", "top_p", "top_k", "min_p", "max_tokens", "seed")},
                        "effort": effort, "sent_effort": body.get("reasoning_effort")}}


def load(name):
    return [json.loads(l) for l in open(f"{DATA}/{name}.jsonl", encoding="utf-8")]


def run_items(path, items, fn):
    if LIMIT:
        items = items[:LIMIT]
    expected = [it["id"] for it in items]
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("missing or duplicate dataset IDs")
    manifest = Path(path + ".manifest.json")
    model = os.environ.get("BENCH_MODEL")
    if not model:
        raise ValueError("set BENCH_MODEL to the served artifact for reproducible runs")
    signature = {"model": str(Path(model).resolve()), "model_bytes": os.stat(model).st_size,
                 "model_mtime": os.stat(model).st_mtime_ns, "sampler": SAMPLER,
                 "dataset": hashlib.sha256(json.dumps(items, sort_keys=True, default=lambda _: None).encode()).hexdigest(),
                 "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "ids": expected}
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            raise ValueError(f"run inputs changed for {path}, choose a fresh label")
    elif os.path.exists(path):
        raise ValueError(f"unverified existing output {path}, choose a fresh label")
    else:
        with manifest.open("x") as f:
            json.dump(signature, f)
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line)["id"] for line in f]
        done = set(rows)
        if len(done) != len(rows) or not done.issubset(expected):
            raise ValueError("duplicate or unexpected result IDs")
    todo = [it for it in items if it["id"] not in done]
    log(f"{os.path.basename(path)}: {len(done)} done, {len(todo)} to go")
    with open(path, "a", encoding="utf-8") as f:
        for i, it in enumerate(todo):
            maybe_yield()
            rec = fn(it)
            rec["id"] = it["id"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                log(f"  {i + 1}/{len(todo)}")


def seed_of(s):
    return sum(map(ord, s)) % 100000 + 1


# ---------------------------------------------------------------- math
def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
        k += 1
    return None


def norm_int(s):
    if s is None:
        return None
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    for t in ("\\!", "\\,", "\\;", "\\ ", "$", " ", "^\\circ", "^{\\circ}", "\\%", "%", "\\dfrac", "{,}"):
        s = s.replace(t, "")
    s = re.sub(r"^[a-zA-Z]\s*=", "", s)
    s = s.replace(",", "")
    try:
        v = float(s)
        return int(v) if v == int(v) else None
    except ValueError:
        return None


def block_math(out, effort, name="math"):
    cap = {"none": 8192, "low": 24576, "high": 65536, "xhigh": 65536}[effort] if name == "aime" else None

    def fn(it):
        prompt = it["problem"] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
        r = chat([{"role": "user", "content": prompt}], effort, max_tokens=cap, seed=seed_of(it["id"]))
        got = norm_int(last_boxed(r["content"]))
        r.update(answer=it["answer"], got=got, correct=(got is not None and got == int(it["answer"])))
        return r
    run_items(f"{out}/{name}-{effort}.jsonl", load(name), fn)


def block_aime(out, effort):
    block_math(out, effort, "aime")


# ---------------------------------------------------------------- code
def extract_code(text, entry_point):
    """The last fenced block that defines the entry point; else the last fenced block; else the whole reply."""
    blocks = re.findall(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", text, flags=re.S)
    with_def = [b for b in blocks if re.search(rf"def\s+{re.escape(entry_point)}\s*\(", b)]
    if with_def:
        return with_def[-1]
    return blocks[-1] if blocks else text


def grade_code(it, code):
    prog = it["prompt"] + "\n    pass\n\n" + code + "\n\n" + it["test"] + f"\n\ncheck({it['entry_point']})\n"
    [(message, ok)] = grade_sandbox.grade("humaneval", prog, seconds=120)
    return ok, "" if ok else message[:400]


def block_code(out, effort):
    grade_sandbox.check_runtime()
    path = f"{out}/code-{effort}.jsonl"
    dataset = load("humaneval")
    items = {it["id"]: it for it in dataset}
    if len(items) != len(dataset):
        raise ValueError("duplicate HumanEval ID")

    def fn(it):
        prompt = ("Complete the following Python function. Reply with the complete function, including its signature "
                  "and any imports it needs, in a single ```python code block.\n\n```python\n" + it["prompt"] + "```")
        r = chat([{"role": "user", "content": prompt}], effort, seed=seed_of(it["id"]))
        r["code"] = extract_code(r["content"], it["entry_point"])
        return r
    run_items(path, list(items.values()), fn)
    # grade everything that has no grade yet (CPU only)
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    todo = [r for r in recs if "correct" not in r]
    with ThreadPoolExecutor(3) as pool:
        futs = {r["id"]: pool.submit(grade_code, items[r["id"]], r["code"]) for r in todo}
        for r in recs:
            if r["id"] in futs:
                r["correct"], r["err"] = futs[r["id"]].result()
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)
    log(f"code-{effort}: {sum(r['correct'] for r in recs)}/{len(recs)}")


# ---------------------------------------------------------------- mmlu-pro
def block_mmlupro(out, effort):
    def fn(it):
        opts = "\n".join(f"{'ABCDEFGHIJ'[i]}. {o}" for i, o in enumerate(it["options"]))
        prompt = ("Answer the following multiple-choice question. Think it through, then end with a final line of "
                  "exactly this form: The answer is (X)\n\nQuestion: " + it["question"] + "\n\nOptions:\n" + opts)
        r = chat([{"role": "user", "content": prompt}], effort, seed=seed_of(it["id"]))
        m = re.findall(r"answer is\s*\(?\s*\**\s*([A-J])\b", r["content"])
        got = m[-1] if m else None
        r.update(answer=it["answer"], got=got, category=it["category"], correct=(got == it["answer"]))
        return r
    run_items(f"{out}/mmlupro-{effort}.jsonl", load("mmlupro"), fn)


# ---------------------------------------------------------------- ifeval
def block_ifeval(out, effort):
    def fn(it):
        return chat([{"role": "user", "content": it["prompt"]}], effort, seed=seed_of(it["id"]))
    run_items(f"{out}/ifeval-{effort}.jsonl", load("ifeval"), fn)


# ---------------------------------------------------------------- long context
FIRST = ["Aldo", "Brann", "Cosima", "Dagny", "Edvin", "Farah", "Goran", "Hedda", "Ivo", "Jorun", "Kasimir", "Liesl",
         "Marek", "Nadia", "Oskar", "Petra", "Quill", "Rasmus", "Sabine", "Tobin", "Ulla", "Viggo", "Wanda", "Yrsa"]
LAST = ["Halloran", "Brask", "Cepeda", "Dunmore", "Ekholm", "Faro", "Grieve", "Holt", "Ilic", "Jansen", "Kovac",
        "Lind", "Marsh", "Nyberg", "Okafor", "Pell", "Quist", "Roche", "Sund", "Thorne", "Varga", "Wick", "Yates"]
PORTS = ["Saltmere", "Brightwater", "Corran", "Dunvik", "Eastholm", "Fennick", "Greyhaven", "Harrowgate", "Islay Cross",
         "Jarrow", "Kelby", "Lowmoor", "Marrick", "Northwick", "Orrin Bay", "Pellham", "Quellis", "Ravensby",
         "Skelton", "Tarn", "Ulverby", "Vantor", "Westray", "Yarrowmouth"]
CARGO = ["salt cod", "timber", "copper wire", "wool bales", "lamp oil", "rope", "tinned peaches", "coal", "slate",
         "barley", "tea chests", "iron nails", "linen", "whale bone", "tar", "candles"]
SHIPS = ["Merrow", "Kestrel", "Ardent", "Gull", "Patience", "Corsair", "Ember", "Halcyon", "Lark", "Northern Star",
         "Wayfarer", "Osprey", "Juniper", "Talisman"]
WEATHER = ["a heavy swell from the west", "fog until noon", "a clear sky and light wind", "squalls after dark",
           "sleet on the quay", "a flat calm", "a rising gale", "drizzle and poor visibility"]


def haystack(n_entries, seed):
    rng = random.Random(seed)
    lines, osprey_tarn = [], 0
    for d in range(1, n_entries + 1):
        cap = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        ship, port = rng.choice(SHIPS), rng.choice(PORTS)
        osprey_tarn += (ship, port) == ("Osprey", "Tarn")
        lines.append(f"Day {d}. Captain {cap} brought the {ship} into {port} with "
                     f"{rng.randint(12, 480)} crates of {rng.choice(CARGO)}. The harbourmaster noted "
                     f"{rng.choice(WEATHER)} and logged berth {rng.randint(1, 60)}.")
    n = len(lines)
    lines.insert(int(n * 0.25), "Note for the record: the access code for the north vault at Saltmere is 4817.")
    lines.insert(int(n * 0.70), "Inspector Ilse Varga left a green umbrella at the Larkspur Hotel.")
    for frac, port in ((0.15, "Vantor"), (0.50, "Quellis"), (0.85, "Harrowgate")):
        lines.insert(int(len(lines) * frac), f"Captain Mirela Osk brought the Sparrowhawk into {port} with "
                     f"{rng.randint(12, 480)} crates of {rng.choice(CARGO)}.")
    return "\n".join(lines), osprey_tarn


LONG_QS = [
    ("vault", "What is the access code for the north vault at Saltmere? Reply with the number only.",
     lambda c: "4817" in c),
    ("umbrella", "What colour was the umbrella that Inspector Ilse Varga left at the Larkspur Hotel? One word.",
     lambda c: "green" in c.lower()),
    ("osk", "Which ports did Captain Mirela Osk bring her ship into? List them in the order they appear in the log, "
            "comma-separated, and nothing else.",
     lambda c: [p.strip().lower() for p in re.split(r"[,\n]+", re.sub(r"[^\w,\n ]", "", c)) if p.strip()][-3:]
     == ["vantor", "quellis", "harrowgate"]),
]


def block_longctx(out, effort):
    items = []
    # ~44 tokens per entry: 720 / 1450 / 2650 entries = ~32k / ~64k / ~117k prompt tokens (131k context)
    for size, entries in (("32k", 720), ("64k", 1450), ("117k", 2650)):
        hay, n_ot = haystack(entries, seed=entries)
        qs = LONG_QS + [("count", "How many times does the log record the Osprey coming into Tarn? Reply with the "
                                  "number only.", lambda c, n=n_ot: re.findall(r"\d+", c)[:1] == [str(n)])]
        for qid, q, ok in qs:
            items.append({"id": f"{size}-{qid}", "hay": hay, "q": q, "ok": ok, "truth": n_ot if qid == "count"
                          else None})

    def fn(it):
        msg = ("Below is a harbour log. Answer the question after it using only the log.\n\n<log>\n" + it["hay"] +
               "\n</log>\n\nQuestion: " + it["q"])
        r = chat([{"role": "user", "content": msg}], effort, max_tokens=8192, seed=7)
        r["correct"] = bool(it["ok"](r["content"]))
        r["truth"] = it["truth"]
        return r
    run_items(f"{out}/longctx-{effort}.jsonl", items, fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("block", choices=["math", "aime", "code", "mmlupro", "ifeval", "longctx", "yield"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--effort", default="high", choices=["none", "low", "high", "xhigh"])
    ap.add_argument("--limit", type=int, default=0, help="first N items only (smoke tests)")
    a = ap.parse_args()
    global LIMIT
    LIMIT = a.limit
    out = f"{HOME}/llm/bench/out/{a.label}"
    os.makedirs(out, exist_ok=True)
    if a.block == "yield":
        return maybe_yield()
    globals()[f"block_{a.block}"](out, a.effort)


if __name__ == "__main__":
    sys.exit(main())
