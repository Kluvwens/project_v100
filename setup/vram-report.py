#!/usr/bin/env python3
# VRAM leeway per card and job type, from the "vram" field the bot logs since 2026-12-14 (custom node vram_probe).
#   python3 vram-report.py [days]        (default 30; reads ~/discord-bot/jobs.jsonl)
# Per job, each node needs about  work (PyTorch peak) + full size of the models in use. The job's need is its biggest
# node; leeway = card - need. Negative = weights stream from RAM during that node (slower, but it still runs).
import collections
import datetime
import json
import os
import sys

days = int(sys.argv[1]) if len(sys.argv) > 1 else 30
since = (datetime.datetime.now() - datetime.timedelta(days=days)).isoformat()
CARD = {"big": "32 GB", "small": "16 GB"}


def job_type(r):
    p = r.get("params") or {}
    if r["kind"] == "image":
        t = p.get("model") or "?"
        if p.get("refs"):
            t += f" edit {len(p['refs'])} pic"
        q = p.get("quality")
        return t + (f" {q}" if q and q != "fast" else "")
    if r["kind"] == "video":
        return f"video {p.get('seconds')} s" + (" ref" if p.get("refs") else "") + (
            f" {p['quality']}" if p.get("quality") not in (None, "normal") else "")
    return r["kind"]


groups = collections.defaultdict(list)
for line in open(os.path.expanduser("~/discord-bot/jobs.jsonl"), encoding="utf-8"):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    v = r.get("vram")
    if not v or r["time"] < since or not v.get("nodes"):
        continue
    node, (work, models, *_ ) = max(v["nodes"].items(), key=lambda kv: kv[1][0] + kv[1][1])
    groups[(r["lane"], job_type(r))].append((v["card"], work + models, node, work, v.get("free_min")))

if not groups:
    sys.exit(f"no jobs with a vram record in the last {days} days")
print(f"{'card':6} {'job type':34} {'jobs':>4}  {'need max':>8}  {'leeway min':>10}  {'peak node (work GB)':22} lowest free")
for (lane, kind), rows in sorted(groups.items()):
    card, need, node, work, free = max(rows, key=lambda x: x[1])
    lowest = min(x[4] for x in rows if x[4] is not None) if any(x[4] is not None for x in rows) else None
    print(f"{CARD.get(lane, lane):6} {kind[:34]:34} {len(rows):>4}  {need:>6.1f} GB  {card - need:>+7.1f} GB  "
          f"{f'{node} ({work:.1f})':22} {'' if lowest is None else f'{lowest:.1f} GB'}")
print("need = biggest node's PyTorch peak + full size of the models it had in use; leeway = card - need "
      "(negative: part of the weights streams from RAM). lowest free = least free VRAM seen at a node boundary.")
