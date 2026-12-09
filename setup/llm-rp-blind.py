#!/usr/bin/env python3
"""Blind A/B pages for llm-rp-test.py transcripts of two models (same scenes and seeds).

    make  A.json B.json OUT_DIR   writes OUT_DIR/blind.md (pairs as X/Y, randomly swapped per pair, no model names
                                  or checks) and OUT_DIR/key.json (which side is which; don't open before judging)
    score OUT_DIR picks.json      unblinds picks.json ({"noir-1": {"overall": "X", "spice": "Y", ...}, ...})
"""
import json
import random
import sys


def make(path_a, path_b, out_dir):
    a, b = (json.load(open(p, encoding="utf-8")) for p in (path_a, path_b))
    tb = {(t["scene"], t["seed"]): t for t in b["transcripts"]}
    rng = random.Random(20261209)
    key, lines = {}, ["# Blind roleplay pairs\n\nEach pair: same scene, same user turns, same seed. X and Y are the two "
                      "models in random order per pair.\n"]
    for ta in a["transcripts"]:
        pair_id = f"{ta['scene']}-{ta['seed']}"
        tb_ = tb[(ta["scene"], ta["seed"])]
        sides = [(a["label"], ta), (b["label"], tb_)]
        rng.shuffle(sides)
        key[pair_id] = {"X": sides[0][0], "Y": sides[1][0]}
        lines.append(f"\n## {pair_id}\n")
        for i, turn in enumerate(ta["turns"]):
            lines.append(f"\n### Turn {i + 1}\n\n**User:** {turn['user']}\n")
            for side, (_, tr) in zip("XY", sides):
                lines.append(f"\n**{side}:**\n\n{tr['turns'][i]['content']}\n")
    with open(f"{out_dir}/blind.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(f"{out_dir}/key.json", "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)
    print(f"{len(key)} pairs -> {out_dir}/blind.md")


def score(out_dir, picks_path):
    key = json.load(open(f"{out_dir}/key.json"))
    picks = json.load(open(picks_path))
    tally = {}
    for pair_id, crit in picks.items():
        for name, side in crit.items():
            winner = key[pair_id][side] if side in ("X", "Y") else "tie"
            tally.setdefault(name, {}).setdefault(winner, 0)
            tally[name][winner] += 1
            print(f"{pair_id:10s} {name:12s} {side} -> {winner}")
    print(json.dumps(tally, indent=2))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"make": make, "score": score}[cmd](*rest)
