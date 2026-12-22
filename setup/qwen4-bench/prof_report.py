#!/usr/bin/env python3
"""Kernel time by name, GPU busy share and the longest gaps from an nsys sqlite export."""
import sqlite3, sys, re, collections
c = sqlite3.connect(sys.argv[1]); S = dict(c.execute("select id, value from StringIds"))
k = c.execute("select start, end, shortName, demangledName, gridX*gridY*gridZ from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
span = (k[-1][1] - k[0][0]) / 1e9
busy, gaps, cur = 0, [], k[0][0]
for s, e, *_ in k:
    if s > cur: gaps.append((s - cur) / 1e6)
    busy += max(0, e - max(s, cur)); cur = max(cur, e)
print(f"span {span:.2f} s, GPU kernels busy {busy / 1e7 / span:.1f} %, gaps > 0.2 ms: {sum(g > .2 for g in gaps)} totalling {sum(g for g in gaps if g > .2):.0f} ms, tiny gaps {sum(g for g in gaps if g <= .2):.0f} ms, launches {len(k)}")
t = collections.defaultdict(lambda: [0, 0])
for s, e, n, d, _ in k:
    x = t[re.sub(r"ninfer::ops::(detail::|ggml::)*|\(anonymous namespace\)::", "", S[d])[:int(sys.argv[2]) if len(sys.argv) > 2 else 110]]; x[0] += e - s; x[1] += 1
for n, (d, m) in sorted(t.items(), key=lambda x: -x[1][0])[:32]: print(f"{d / 1e7 / span:5.1f} % {d / 1e6:8.0f} ms {m:6d}x {d / m / 1e3:8.0f} us  {n}")
try:
    for b, n, d in c.execute("select copyKind, count(*), sum(end-start) from CUPTI_ACTIVITY_KIND_MEMCPY group by copyKind"): print("memcpy kind", b, n, f"{d / 1e6:.0f} ms")
except Exception: pass
