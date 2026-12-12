#!/usr/bin/env python3
"""Compare two qwen4_bench.py runs (2026-12-10).   python3 analyze.py v10 v12 > report.md

Per block and effort: accuracy, paired wins (items only one model got right) with an exact two-sided McNemar
p-value, mean output tokens, mean thinking characters, mean seconds per item, and replies cut off by max_tokens.
Also the IFEval scores (ifeval_check.py), the hard suite (llm-qual-eval.py) and the RP auto-metrics
(llm-rp-test.py SUMMARY lines).
"""
import json
import math
import os
import re
import subprocess
import sys

B = os.path.expanduser("~/llm/bench")
A, Bm = sys.argv[1], sys.argv[2]
EFFORTS = ["none", "low", "high", "xhigh"]
EF = {"none": "off", "low": "low", "high": "high", "xhigh": "xhigh"}


def load(label, name, graded=True):
    p = f"{B}/out/{label}/{name}.jsonl"
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        rows = list(map(json.loads, f))
    data = {r["id"]: r for r in rows}
    if not rows or len(data) != len(rows) or graded and any(type(r.get("correct")) is not bool for r in rows):
        raise ValueError(f"{p}: empty, duplicate IDs or incomplete grading")
    manifest = p + ".manifest.json"
    if os.path.exists(manifest) and set(data) != set(json.load(open(manifest))["ids"]):
        raise ValueError(f"{p}: incomplete result set")
    return data


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def row(block, effort):
    a, b = load(A, f"{block}-{effort}"), load(Bm, f"{block}-{effort}")
    if a is None and b is None:
        return None
    if a is None or b is None:
        print(f"Unpaired block skipped: {block} {effort}", file=sys.stderr)
        return None
    if a.keys() != b.keys():
        raise ValueError(f"{block} {effort}: mismatched ID sets")
    ids = sorted(a)
    ca = sum(bool(a[i].get("correct")) for i in ids)
    cb = sum(bool(b[i].get("correct")) for i in ids)
    only_a = sum(bool(a[i].get("correct")) and not b[i].get("correct") for i in ids)
    only_b = sum(bool(b[i].get("correct")) and not a[i].get("correct") for i in ids)

    def stats(d):
        return (mean(d[i]["completion_tokens"] for i in ids), mean(len(d[i]["reasoning"]) for i in ids),
                mean(d[i]["wall_s"] for i in ids), sum(d[i]["finish"] == "length" for i in ids))
    sa, sb = stats(a), stats(b)
    return (f"| {block} | {EF[effort]} | {len(ids)} | **{ca}** ({100 * ca / len(ids):.0f}%) | **{cb}** "
            f"({100 * cb / len(ids):.0f}%) | {only_a} / {only_b} (p={mcnemar(only_a, only_b):.2f}) | "
            f"{sa[0]:.0f} / {sb[0]:.0f} | {sa[1]:.0f} / {sb[1]:.0f} | {sa[2]:.1f} / {sb[2]:.1f} | {sa[3]} / {sb[3]} |")


def main():
    for label in (A, Bm):
        root = f"{B}/out/{label}"
        if not os.path.isdir(root):
            raise ValueError(f"missing run {label}")
        if os.path.exists(f"{root}/run.json") and not os.path.isfile(f"{root}/DONE"):
            raise ValueError(f"unfinished run {label}")
    print(f"# Qwen4 Unbound {A} vs {Bm}\n")
    print(f"Pairs read A / B ({A} / {Bm}). \"Only A / only B\" = items exactly one model got right; p = exact "
          "two-sided McNemar test on those.\n")
    print("| block | effort | n | A correct | B correct | only A / only B | out tokens | think chars | s/item | "
          "cut off |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for block in ("aime", "math", "code", "mmlupro", "longctx"):
        for e in EFFORTS:
            r = row(block, e)
            if r:
                print(r)

    print("\n## IFEval (own checker; language prompts skipped)\n")
    for e in EFFORTS:
        paths = [f"{B}/out/{l}/ifeval-{e}.jsonl" for l in (A, Bm)]
        if all(os.path.exists(p) for p in paths):
            a, b = (load(l, f"ifeval-{e}", graded=False) for l in (A, Bm))
            if a.keys() != b.keys():
                raise ValueError(f"ifeval {e}: mismatched ID sets")
            out = subprocess.run([sys.executable, f"{B}/ifeval_check.py", f"{B}/data/ifeval.jsonl", *paths],
                                 capture_output=True, text=True, check=True).stdout
            print(f"effort {EF[e]}:\n```\n{out.strip()}\n```")

    print("\n## Hard suite x3 (effort high)\n```")
    for l in (A, Bm):
        p = f"{B}/out/{l}/hard3.log"
        if os.path.exists(p):
            print(l, *[x.strip() for x in open(p) if "fail=[" in x and "fail=[]" not in x or "TOTAL" in x], sep="\n  ")
    print("```\n\n## RP auto-metrics\n```")
    for kind in ("low", "off"):
        for l in (A, Bm):
            p = f"{B}/out/{l}/rp-{kind}.log"
            if os.path.exists(p):
                s = [x for x in open(p) if x.startswith("SUMMARY")]
                print(f"{l} rp-{kind}: {s[-1].strip() if s else 'n/a'}")
    print("```")

    print("\n## Long context detail\n")
    a, b = load(A, "longctx-high"), load(Bm, "longctx-high")
    if a and b:
        print("| item | prompt tokens | truth | A | B |\n|---|---|---|---|---|")
        for i in a:
            if i in b:
                ans = lambda r: re.sub(r"\s+", " ", r["content"])[:40].replace("|", "/")
                print(f"| {i} | {a[i]['prompt_tokens']} | {a[i].get('truth') or ''} | "
                      f"{'✓' if a[i]['correct'] else '✗'} {ans(a[i])} | {'✓' if b[i]['correct'] else '✗'} {ans(b[i])} |")

    print("\n## MMLU-Pro by category (A / B correct of 10)\n")
    for e in EFFORTS:
        a, b = load(A, f"mmlupro-{e}"), load(Bm, f"mmlupro-{e}")
        if a and b:
            cats = sorted({r["category"] for r in a.values()})
            cell = lambda d, c: sum(bool(r["correct"]) for r in d.values() if r["category"] == c)
            print(f"effort {EF[e]}: " + ", ".join(f"{c} {cell(a, c)}/{cell(b, c)}" for c in cats))


if __name__ == "__main__":
    main()
