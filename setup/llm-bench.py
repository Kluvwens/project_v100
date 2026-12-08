#!/usr/bin/env python3
"""Repeatable A/B benchmark for OpenAI-compatible llama-server / PXA on :8080.

Runs 4 deterministic workloads (temperature=0, seed=42) plus a sampled chat run
(matching setup/llm-test.py) and prints prompt processing, generation speed,
token counts, and wall time.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request


PROMPTS = [
    (
        "chat_short",
        "In two sentences, what is a Tesla V100 good for today?",
        400,
        0.0,
    ),
    (
        "prose_greedy",
        "Write a concise 250-word technical explanation of how HBM2 memory bandwidth affects autoregressive LLM decoding on Volta GPUs.",
        500,
        0.0,
    ),
    (
        "code_greedy",
        "Write a clean, self-contained Python 3 module implementing an LRU cache with TTL expiration, thread safety, and unit tests using unittest.",
        700,
        0.0,
    ),
    (
        "long_22k",
        " ".join(
            f"Line {i}: the quick brown fox jumps over the lazy dog near the river bank."
            for i in range(1100)
        )
        + "\n\nWhat is the number of the last line above? Answer with just the number.",
        300,
        0.0,
    ),
    (
        "chat_sampled",
        "In two sentences, what is a Tesla V100 good for today?",
        400,
        0.6,
    ),
]


def query_vram_mib(gpu_uuid=None):
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,memory.used,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if gpu_uuid is None or parts[0] == gpu_uuid:
                return f"{parts[1]} MiB | {parts[2]}C | {parts[3]}W"
    except Exception:
        pass
    return "n/a"


def run_case(base_url, model, name, content, max_tokens, temp, stream=False):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": 42,
    }
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.time()
    if not stream:
        with urllib.request.urlopen(req, timeout=600) as resp:
            r = json.load(resp)
        wall = time.time() - t0
        tm = r.get("timings", {})
        usage = r.get("usage", {})
        msg = r["choices"][0]["message"]
        ans = (msg.get("content") or "").strip().replace("\n", " ")
        rc = len(msg.get("reasoning_content") or "")
        prompt_n = tm.get("prompt_n", usage.get("prompt_tokens"))
        gen_n = tm.get("predicted_n", usage.get("completion_tokens"))
        pp_ts = tm.get("prompt_per_second", 0.0)
        tg_ts = tm.get("predicted_per_second", 0.0)
    else:
        t_first = None
        ans_parts = []
        rc_chars = 0
        usage = {}
        chunks = 0
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    c = delta.get("content") or ""
                    r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if c or r_txt:
                        if t_first is None:
                            t_first = time.time()
                        chunks += 1
                        if c:
                            ans_parts.append(c)
                        rc_chars += len(r_txt)
        t_end = time.time()
        wall = t_end - t0
        prompt_n = usage.get("prompt_tokens", 0)
        gen_n = usage.get("completion_tokens", chunks)
        ttft = (t_first - t0) if t_first else wall
        gen_s = (t_end - t_first) if (t_first and t_end > t_first) else wall
        pp_ts = (prompt_n / ttft) if (prompt_n and ttft > 0) else 0.0
        tg_ts = (max(gen_n - 1, 1) / gen_s) if (gen_n and gen_s > 0) else 0.0
        ans = "".join(ans_parts).strip().replace("\n", " ")
        rc = rc_chars

    row = {
        "case": name,
        "prompt_n": prompt_n,
        "pp_ts": round(pp_ts, 1),
        "gen_n": gen_n,
        "tg_ts": round(tg_ts, 2),
        "wall_s": round(wall, 2),
        "reasoning_chars": rc,
        "answer_preview": ans[:120],
    }
    print(
        f"{name:14s} | pp {str(row['prompt_n']):>5s} @ {row['pp_ts']:7.1f} t/s | "
        f"tg {str(row['gen_n']):>4s} @ {row['tg_ts']:6.2f} t/s | "
        f"wall {row['wall_s']:5.1f}s | r={rc} | {ans[:60]}",
        flush=True,
    )
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--label", default="run")
    ap.add_argument("--gpu-uuid", default="GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--stream", action="store_true", help="Measure TTFT & decode via SSE streaming (for vLLM)")
    args = ap.parse_args()

    print(f"=== {args.label} === VRAM before: {query_vram_mib(args.gpu_uuid)}", flush=True)
    # Warmup (short, discarded)
    try:
        run_case(args.url, args.model, "warmup", "Reply with OK.", 16, 0.0, stream=args.stream)
    except Exception as e:
        print(f"Warmup failed: {e}", file=sys.stderr)
        sys.exit(1)

    results = []
    for name, prompt, max_tok, temp in PROMPTS:
        results.append(run_case(args.url, args.model, name, prompt, max_tok, temp, stream=args.stream))

    vram_after = query_vram_mib(args.gpu_uuid)
    print(f"=== {args.label} done === VRAM after: {vram_after}", flush=True)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"label": args.label, "vram_after": vram_after, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
