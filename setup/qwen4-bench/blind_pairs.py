#!/usr/bin/env python3
"""Blind RP pairs for two bench runs with a fresh random shuffle, sides balanced per setting (key written, not printed).

    python3 blind_pairs.py v10 v12 low,off 4,5 OUT_DIR     (turn indexes are 0-based; 4,5 = turns 5 and 6)
    python3 blind_pairs.py score OUT_DIR picks.json
"""
import json
import os
import random
import sys


def make(a_label, b_label, kinds, turns, out):
    rng = random.Random(int.from_bytes(os.urandom(8), "big"))
    key, lines = {}, []
    for kind in kinds:
        a = json.load(open(f"{a_label}/rp-{kind}.json"))
        b = json.load(open(f"{b_label}/rp-{kind}.json"))
        tb = {(t["scene"], t["seed"]): t for t in b["transcripts"]}
        order = list(a["transcripts"])
        rng.shuffle(order)
        # balanced sides: each model is X in half the pairs of this setting (odd count: one extra, random)
        a_first = [i < len(order) // 2 for i in range(len(order))]
        if len(order) % 2:
            a_first[-1] = rng.random() < 0.5
        rng.shuffle(a_first)
        for ta, af in zip(order, a_first):
            pid = f"{kind}-{ta['scene']}-{ta['seed']}"
            sides = [(a_label, ta), (b_label, tb[(ta["scene"], ta["seed"])])]
            if not af:
                sides.reverse()
            key[pid] = {"X": sides[0][0], "Y": sides[1][0]}
            lines.append(f"\n## {pid}\n")
            for i in turns:
                lines.append(f"\n### Turn {i + 1}\n\n**User:** {ta['turns'][i]['user']}\n")
                for side, (_, tr) in zip("XY", sides):
                    lines.append(f"\n**{side}:**\n\n{tr['turns'][i]['content']}\n")
    os.makedirs(out, exist_ok=True)
    open(f"{out}/blind.md", "w", encoding="utf-8").write("\n".join(lines))
    json.dump(key, open(f"{out}/key.json", "w"), indent=1)
    print(len(key), "pairs,", len(" ".join(lines).split()), "words")


def score(out, picks_path):
    key, picks = json.load(open(f"{out}/key.json")), json.load(open(picks_path))
    tally = {}
    for pid, p in picks.items():
        kind = pid.split("-")[0]
        for crit, side in p.items():
            who = key[pid].get(side, "tie")
            tally.setdefault(f"{kind} {crit}", {}).setdefault(who, 0)
            tally[f"{kind} {crit}"][who] += 1
            print(f"{pid:22} {crit:11} {side:4} -> {who}")
    print(json.dumps(tally, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(sys.argv[2], sys.argv[3])
    else:
        make(sys.argv[1], sys.argv[2], sys.argv[3].split(","), [int(x) for x in sys.argv[4].split(",")], sys.argv[5])
