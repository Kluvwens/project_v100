#!/usr/bin/env python3
"""Checks for the Inkling-2-Mini-Unbound -> NInfer conversion (2026-12-09).

  gguf-diff A.gguf B.gguf   compare two GGUFs: metadata, tensor names, types, shapes, and every tensor's bytes
  st-diff A.safetensors B.safetensors
                            which tensors of two safetensors checkpoints are byte-identical and which differ
                            (grouped by tensor kind), e.g. Unbound v3.1 against the original Inkling-2-Mini

Run with a Python that has numpy, plus PYTHONPATH pointing at a llama.cpp gguf-py for gguf-diff, e.g.
  PYTHONPATH=~/llm/llamacpp-unsloth/gguf-py ~/ComfyUI/venv/bin/python inkling2-compare.py gguf-diff a.gguf b.gguf
"""
import collections
import hashlib
import json
import re
import struct
import sys

import numpy as np


def _digest(buf) -> str:
    return hashlib.sha256(memoryview(buf).cast("B")).hexdigest()[:16]


def gguf_diff(path_a, path_b):
    from gguf import GGUFReader

    readers = [GGUFReader(path_a), GGUFReader(path_b)]

    def fields(r):
        out = {}
        for name, field in r.fields.items():
            if name.startswith("GGUF."):
                continue
            parts = [bytes(field.parts[i]) for i in field.data]
            out[name] = (field.types, hashlib.sha256(b"".join(parts)).hexdigest()[:16], len(field.data))
        return out

    fa, fb = (fields(r) for r in readers)
    meta_diff = sorted(k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k))
    print(f"metadata: {len(fa)} vs {len(fb)} keys, {len(meta_diff)} differ")
    for k in meta_diff:
        def show(r, f):
            if k not in f:
                return "(missing)"
            field = r.fields[k]
            try:
                v = field.contents()
            except Exception:
                v = f[k]
            s = repr(v)
            return s if len(s) < 120 else s[:117] + "..."
        print(f"  {k}: {show(readers[0], fa)}  |  {show(readers[1], fb)}")

    ta = {t.name: t for t in readers[0].tensors}
    tb = {t.name: t for t in readers[1].tensors}
    only_a, only_b = sorted(ta.keys() - tb.keys()), sorted(tb.keys() - ta.keys())
    print(f"tensors: {len(ta)} vs {len(tb)}; only in A: {only_a[:5]}{'...' if len(only_a) > 5 else ''}; "
          f"only in B: {only_b[:5]}{'...' if len(only_b) > 5 else ''}")
    same = differ = 0
    kinds = collections.Counter()
    for name in sorted(ta.keys() & tb.keys()):
        a, b = ta[name], tb[name]
        if a.tensor_type != b.tensor_type or list(a.shape) != list(b.shape):
            print(f"  {name}: type/shape {a.tensor_type.name} {list(a.shape)} vs {b.tensor_type.name} {list(b.shape)}")
            differ += 1
            continue
        if np.array_equal(np.asarray(a.data).view(np.uint8), np.asarray(b.data).view(np.uint8)):
            same += 1
        else:
            differ += 1
            kinds[re.sub(r"\.\d+\.", ".N.", name)] += 1
    print(f"tensor data: {same} byte-identical, {differ} differ")
    for k, v in sorted(kinds.items()):
        print(f"  differ: {v:3d} x {k}")
    return 0 if not meta_diff and not only_a and not only_b and differ == 0 else 1


def _st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def st_diff(path_a, path_b):
    (ha, oa), (hb, ob) = _st_header(path_a), _st_header(path_b)
    ha.pop("__metadata__", None)
    hb.pop("__metadata__", None)
    print(f"tensors: {len(ha)} vs {len(hb)}; only in A: {sorted(ha.keys() - hb.keys())[:5]}; "
          f"only in B: {sorted(hb.keys() - ha.keys())[:5]}")
    fa, fb = open(path_a, "rb"), open(path_b, "rb")
    groups = collections.defaultdict(lambda: [0, 0])
    for name in sorted(ha.keys() & hb.keys()):
        a, b = ha[name], hb[name]
        key = re.sub(r"\.\d+\.", ".N.", name)
        if a["dtype"] != b["dtype"] or a["shape"] != b["shape"]:
            print(f"  {name}: {a['dtype']} {a['shape']} vs {b['dtype']} {b['shape']}")
            groups[key][1] += 1
            continue
        (sa, ea), (sb, eb) = a["data_offsets"], b["data_offsets"]
        fa.seek(oa + sa)
        fb.seek(ob + sb)
        equal = True
        left = ea - sa
        while left:
            n = min(left, 1 << 26)
            if fa.read(n) != fb.read(n):
                equal = False
                break
            left -= n
        groups[key][0 if equal else 1] += 1
    for key, (s, d) in sorted(groups.items()):
        print(f"  {'SAME ' if not d else 'DIFF ' if not s else 'MIXED'} {s:3d} same {d:3d} differ  {key}")
    return 0


def ninfer_verify(gguf_path, artifact_path, ninfer_src="~/llm/ninfer-src"):
    """Decode every weight of the GGUF and of the converted .ninfer with ninfer's own readers
    (tools/inkling2/gguf_weights.py and artifact_weights.py) and require exact equality: all dense tensors, the
    whole embedding, the loop controllers, and every expert of every layer (NVFP4 records and BF16 banks)."""
    import os
    sys.path.insert(0, os.path.expanduser(ninfer_src))
    from tools.inkling2 import artifact_weights, gguf_weights

    (wg, cg), (wa, ca) = gguf_weights.load(gguf_path), artifact_weights.load(artifact_path)
    bad = []

    def same(label, x, y):
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape or not np.array_equal(x, y):
            bad.append(label)
            print(f"  MISMATCH {label}: {x.shape} vs {y.shape}", flush=True)
        return 1

    n = 0
    if cg != ca:
        bad.append("config")
        print("  MISMATCH config:", {k: (cg[k], ca.get(k)) for k in cg if cg[k] != ca.get(k)})
    n += same("embedding", wg["embed"].gguf.array("token_embd.weight"), wa["embed"].gguf.array("text/embedding"))
    for key in ("embed_norm", "head", "output_norm", "output_query", "loop_query", "loop_kv_query"):
        n += same(key, wg[key], wa[key])
    for p, (lg, la) in enumerate(zip(wg["layers"], wa["layers"])):
        roles = sorted(set(lg.names) | set(la.names))
        for role in roles:
            if role not in lg.names or role not in la.names:
                bad.append(f"layer {p} {role} missing on one side")
                continue
            if role == "loop":
                for m in lg["loop"]:
                    for i, (x, y) in enumerate(zip(lg["loop"][m], la["loop"][m])):
                        n += same(f"layer {p} loop {m}[{i}]", x, y)
            elif role in ("gate_up", "down"):
                bg, ba = lg[role], la[role]
                for e in range(len(bg)):
                    n += same(f"layer {p} {role} expert {e}", bg[e], ba[e])
            else:
                n += same(f"layer {p} {role}", lg[role], la[role])
        print(f"layer {p}: {len(roles)} roles checked, {len(bad)} mismatches so far", flush=True)
    print(f"{n} arrays compared, {len(bad)} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    sys.exit({"gguf-diff": gguf_diff, "st-diff": st_diff, "ninfer-verify": ninfer_verify}[cmd](*rest))
