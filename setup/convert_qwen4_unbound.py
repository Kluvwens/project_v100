#!/usr/bin/env python3
"""Convert nokeepai/Qwen4-35B-A3B-Unbound (Q4_K_M shard 1 + engram-Q8_0 + mmproj-Q8_0)
into a native NInfer v3 artifact (.ninfer + .ninfer.ngram) without modifying any source GGUFs.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

NINFER_SRC = Path.home() / "llm" / "ninfer-src"
sys.path.insert(0, str(NINFER_SRC))

from tools.artifact.codecs.ggml_blocks import decode_blocks as _orig_decode_blocks
from tools.artifact.codecs.ggml_blocks import pack_expert_records
from tools.artifact.formats import GGML_BLOCK_FORMATS, GGML_RECORD_FORMATS, ggml_record_format
from tools.artifact.layouts import GGML_EXPERT_RECORD_V1, ggml_expert_record_geometry
from tools.convert import qwen4_exp
from tools.convert.methods import PrepareRequest, PreparedMethod
from tools.convert.model import Model, Parameter
from tools.convert.official_recipes import qwen4_exp_gguf
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.requant_experts import Ggml
from tools.convert.sources import gguf as gguf_mod
from tools.convert.sources.gguf import GgufError, GgufFile, GgufModel, GgmlType, tensor_source
from tools.convert.sources.logical import array_source


def q4_0_to_q8_0(raw_rows) -> np.ndarray:
    """Bit-exact Q4_0 -> Q8_0 conversion (verified max_abs_diff = 0.0 against ggml)."""
    if isinstance(raw_rows, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(raw_rows, dtype=np.uint8)
        n_rows = 1
    else:
        arr = np.asarray(raw_rows, dtype=np.uint8)
        n_rows = arr.shape[0] if arr.ndim >= 2 else 1
    blocks = arr.reshape(n_rows, -1, 18)
    out = np.empty(blocks.shape[:2] + (34,), dtype=np.uint8)
    out[..., :2] = blocks[..., :2]
    codes = blocks[..., 2:]
    lo = (codes & 0x0F).astype(np.int8) - np.int8(8)
    hi = (codes >> 4).astype(np.int8) - np.int8(8)
    out[..., 2:18] = lo.view(np.uint8)
    out[..., 18:34] = hi.view(np.uint8)
    return out.reshape(-1) if isinstance(raw_rows, (bytes, bytearray, memoryview)) else out.reshape(n_rows, -1)


def _patched_decode_blocks(format_name: str, raw: np.ndarray) -> np.ndarray:
    if format_name == "ggml_q4_0":
        return _orig_decode_blocks("ggml_q8_0", q4_0_to_q8_0(raw))
    return _orig_decode_blocks(format_name, raw)


gguf_mod.GGML_TYPES[2] = GgmlType(2, "Q4_0", 32, 18, "ggml_q4_0")
gguf_mod.decode_blocks = _patched_decode_blocks


class CombinedGgufModel(GgufModel):
    """Combines shard 1 (Q4_K_M) + standalone engram-Q8_0.gguf read-only without split checks."""

    def __init__(self, q4_path: Path, ple_path: Path) -> None:
        self.files = (GgufFile(q4_path), GgufFile(ple_path))
        self.path = self.files[0].path
        self.metadata = dict(self.files[0].metadata)
        self.tensors = dict(self.files[0].tensors)
        for name, tensor in self.files[1].tensors.items():
            if name in self.tensors:
                raise GgufError(f"duplicate tensor {name!r}")
            self.tensors[name] = tensor
        self._fds = {}
        self._remotes = {}
        self.bytes_read = 0


_GGML_LIB: Ggml | None = None
_THREADS = 14


def _target_record_format(gate_fmt: str, up_fmt: str, down_fmt: str) -> tuple[str, str, str]:
    if gate_fmt == "ggml_q4_0" and up_fmt == "ggml_q4_0" and down_fmt == "ggml_q4_0":
        # blk.40 MTP drafter (separate resident bank): bit-exact Q4_0 -> Q8_0
        return "ggml_q8_0", "ggml_q8_0", ggml_record_format("ggml_q8_0", "ggml_q8_0").name
    if gate_fmt == up_fmt:
        return gate_fmt, down_fmt, ggml_record_format(gate_fmt, down_fmt).name
    # Cap mismatched text layers at ggml_rec_q5_k_q6_k (2.195 MiB/expert -> 21.95 GiB for all 10,240
    # experts -> 100.0% VRAM residency on 32 GB V100 with zero PCIe expert evictions!)
    if {gate_fmt, up_fmt} == {"ggml_q4_k", "ggml_q6_k"}:
        return "ggml_q5_k", "ggml_q6_k", ggml_record_format("ggml_q5_k", "ggml_q6_k").name
    if {gate_fmt, up_fmt} == {"ggml_q6_k", "ggml_q8_0"} and down_fmt == "ggml_q8_0":
        return "ggml_q5_k", "ggml_q6_k", ggml_record_format("ggml_q5_k", "ggml_q6_k").name
    raise GgufError(f"Unhandled expert combo: gate={gate_fmt}, up={up_fmt}, down={down_fmt}")


def _patched_record_format(gguf: GgufModel, layer: int) -> str:
    p = f"blk.{layer}."
    gate, up, down = (
        gguf.tensor(p + s).type.format
        for s in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
    )
    _, _, rec = _target_record_format(gate, up, down)
    return rec


def _promote_part_rows(raw_block: np.ndarray, src_fmt: str, dst_fmt: str, k_elems: int) -> np.ndarray:
    if src_fmt == dst_fmt:
        return raw_block
    count, rows_per_exp, src_rb = raw_block.shape
    flat = np.ascontiguousarray(raw_block.reshape(count * rows_per_exp, src_rb))
    if src_fmt == "ggml_q4_0" and dst_fmt == "ggml_q8_0":
        out = q4_0_to_q8_0(flat)
        return out.reshape(count, rows_per_exp, -1)
    assert _GGML_LIB is not None
    spec = GGML_BLOCK_FORMATS[dst_fmt]
    dst_rb = k_elems // spec.block_elems * spec.block_bytes

    def _one_expert(e: int) -> np.ndarray:
        e_raw = np.ascontiguousarray(raw_block[e])
        fp32 = _patched_decode_blocks(src_fmt, e_raw).reshape(rows_per_exp, k_elems)
        return _GGML_LIB.quantize(dst_fmt, fp32, None)

    out = np.empty((count, rows_per_exp, dst_rb), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=min(_THREADS, count)) as pool:
        for e, encoded in enumerate(pool.map(_one_expert, range(count))):
            out[e] = encoded
    return out


def import_expert_records_promoted(request: PrepareRequest) -> PreparedMethod:
    target = request.target
    if target.layout != GGML_EXPERT_RECORD_V1.name:
        raise ValueError("import_expert_records_promoted writes ggml_expert_record_v1")
    source = request.inputs[0].source
    assert isinstance(source, qwen4_exp.ExpertRecordSource)
    g = ggml_expert_record_geometry(target.format, target.shape)
    rec_spec = GGML_RECORD_FORMATS[target.format]
    dst_fmts = (rec_spec.gate_up.name, rec_spec.gate_up.name, rec_spec.down.name)
    parts_meta = []
    for name, dst_fmt, (_, _, rows, dst_row_bytes) in zip(source.tensors, dst_fmts, g.parts()):
        t = source.gguf.tensor(name)
        if t.rows != g.experts * rows:
            raise ValueError(f"{t.name}: rows {t.rows} != {g.experts * rows}")
        parts_meta.append((t, t.type.format, dst_fmt, rows, t.row_elems, dst_row_bytes))

    any_promote = any(src_f != dst_f for _, src_f, dst_f, _, _, _ in parts_meta)

    def read_part(index: int, first: int, count: int) -> np.ndarray:
        t, src_fmt, dst_fmt, rows, k_elems, _ = parts_meta[index]
        raw = source.gguf.read_rows(t, first * rows, (first + count) * rows)
        raw = raw.reshape(count, rows, t.row_bytes)
        return _promote_part_rows(raw, src_fmt, dst_fmt, k_elems)

    def produce(output):
        t0 = time.time()
        chunk = 16
        for first in range(0, g.experts, chunk):
            count = min(chunk, g.experts - first)
            gate = np.ascontiguousarray(read_part(0, first, count))
            up = np.ascontiguousarray(read_part(1, first, count))
            down = np.ascontiguousarray(read_part(2, first, count))
            records = pack_expert_records(target.format, target.shape, gate, up, down)
            output.write_bytes(first * g.record_stride, records.reshape(-1).data)
        if any_promote:
            desc = "/".join(f"{s.removeprefix('ggml_')}->{d.removeprefix('ggml_')}" for _, s, d, _, _, _ in parts_meta)
            print(f"    promoted {source.label} ({desc}) in {time.time()-t0:.1f}s", flush=True)

    return request.job(produce=produce)


def add_vision_quantized(model: Model, mmproj: GgufModel) -> None:
    text = model.config
    config = qwen4_exp.vision_config(mmproj, text)
    expected = qwen4_exp._vision_shapes(config, text["hidden_size"])
    if set(mmproj.tensors) != set(expected):
        missing, extra = set(expected) - set(mmproj.tensors), set(mmproj.tensors) - set(expected)
        raise GgufError(f"mmproj tensors differ: missing {sorted(missing)}, unknown {sorted(extra)}")
    for name, shape in expected.items():
        tensor = mmproj.tensor(name)
        if tensor.shape != shape:
            raise GgufError(f"{name}: shape {tensor.shape}, expected {shape}")
    h, merger = config["hidden_size"], config["spatial_merge_size"] ** 2 * config["hidden_size"]
    resources = {
        "preprocessor_config.json": qwen4_exp._json_bytes(qwen4_exp.PREPROCESSOR_CONFIG),
        "video_preprocessor_config.json": qwen4_exp._json_bytes(qwen4_exp.VIDEO_PREPROCESSOR_CONFIG),
    }
    references = {role: f"resource/vision/{role}" for role in resources}
    model.components["vision"] = {"config": config, "target": "text", "resources": references}
    for role, data in resources.items():
        model.resources[references[role]] = data

    def words(name: str) -> torch.Tensor:
        tensor = mmproj.tensor(name)
        values = tensor_source(mmproj, name, shape=tensor.shape).values().reshape(tensor.shape)
        return qwen4_exp.narrow_exactly(name, values, "words")

    def mat_bf16(name: str, rows: tuple[int, int] | None = None) -> torch.Tensor:
        tensor = mmproj.tensor(name)
        src = tensor_source(mmproj, name, rows=rows) if rows is not None else tensor_source(mmproj, name, shape=tensor.shape)
        vals = src.values().reshape(src.shape)
        return vals.to(torch.float32).to(torch.bfloat16).contiguous()

    def add(name: str, source, inputs=()) -> None:
        model.add(Parameter(name, tuple(source.shape), source, inputs=inputs, residency="vision"))

    slices = [words("v.patch_embd.weight" + (f".{t}" if t else "")) for t in range(config["temporal_patch_size"])]
    patch = torch.stack(slices, dim=2).reshape(h, -1).contiguous()
    add("vision/patch_embedding", array_source(patch, "v.patch_embd.weight[t]"), ("vision/patch_input",))
    add("vision/patch_embedding_bias", array_source(words("v.patch_embd.bias"), "v.patch_embd.bias"))
    add("vision/position_embedding", array_source(words("v.position_embd.weight"), "v.position_embd.weight"))
    for layer in range(config["depth"]):
        p, g = f"vision/layers/{layer}/", f"v.blk.{layer}."
        for role, source_n in (("norm1", "ln1"), ("norm2", "ln2")):
            for kind in ("weight", "bias"):
                add(p + role + "_" + kind, array_source(words(g + source_n + "." + kind), g + source_n + "." + kind))
        bias = words(g + "attn_qkv.bias")
        for number, role in enumerate(("query", "key", "value")):
            rows = (number * h, (number + 1) * h)
            add(p + "attention/" + role, array_source(mat_bf16(g + "attn_qkv.weight", rows=rows), f"{g}attn_qkv.weight[{rows[0]}:{rows[1]}]"),
                (p + "attention_input",))
            add(p + "attention/" + role + "_bias",
                array_source(bias[rows[0]:rows[1]].clone(), f"{g}attn_qkv.bias[{rows[0]}:{rows[1]}]"))
        model.packing_groups.append(tuple(p + "attention/" + r for r in ("query", "key", "value")))
        model.packing_groups.append(tuple(p + "attention/" + r + "_bias" for r in ("query", "key", "value")))
        add(p + "attention/output", array_source(mat_bf16(g + "attn_out.weight"), g + "attn_out.weight"), (p + "attention_output",))
        add(p + "attention/output_bias", array_source(words(g + "attn_out.bias"), g + "attn_out.bias"))
        add(p + "mlp/fc1", array_source(mat_bf16(g + "ffn_up.weight"), g + "ffn_up.weight"), (p + "mlp_input",))
        add(p + "mlp/fc1_bias", array_source(words(g + "ffn_up.bias"), g + "ffn_up.bias"))
        add(p + "mlp/fc2", array_source(mat_bf16(g + "ffn_down.weight"), g + "ffn_down.weight"), (p + "mlp_activation",))
        add(p + "mlp/fc2_bias", array_source(words(g + "ffn_down.bias"), g + "ffn_down.bias"))
    add("vision/merger/norm_weight", array_source(words("v.post_ln.weight"), "v.post_ln.weight"))
    add("vision/merger/norm_bias", array_source(words("v.post_ln.bias"), "v.post_ln.bias"))
    add("vision/merger/fc1", array_source(mat_bf16("mm.0.weight"), "mm.0.weight"), ("vision/merger/input",))
    add("vision/merger/fc1_bias", array_source(words("mm.0.bias"), "mm.0.bias"))
    add("vision/merger/fc2", array_source(mat_bf16("mm.2.weight"), "mm.2.weight"), ("vision/merger/activation",))
    add("vision/merger/fc2_bias", array_source(words("mm.2.bias"), "mm.2.bias"))
    if model.parameters["vision/merger/fc1"].shape != (merger, merger):
        raise GgufError("mmproj merger fc1 does not span the 2x2 merged patch")
    print("vision: decoded 110 Q8_0/F16 matrices to BF16 (F32 norms/biases exact)", flush=True)


qwen4_exp._record_format = _patched_record_format
qwen4_exp.import_expert_records = import_expert_records_promoted
qwen4_exp.add_vision = add_vision_quantized

import tools.convert.official_recipes as _or_mod
_or_mod.import_expert_records = import_expert_records_promoted


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4", type=Path, required=True)
    ap.add_argument("--ple", type=Path, default=Path.home() / "models/llm/qwen4-unbound/Qwen4-35B-A3B-Unbound-engram-Q8_0.gguf")
    ap.add_argument("--mmproj", type=Path, default=Path.home() / "models/llm/qwen4-unbound/mmproj-Q8_0.gguf")
    ap.add_argument("--ggml-base", type=Path, default=Path.home() / "llm/llama-volta/build/bin/libggml-base.so")
    ap.add_argument("--out", type=Path, required=True, help="new build path outside the active install")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--name", required=True,
                    help="artifact name (v1.1 was built 2026-12-09 as Qwen4-35B-A3B-Unbound-v1.1-Q4_K_M)")
    args = ap.parse_args()
    active = Path.home() / "models/llm/qwen4-unbound-ninfer"
    if args.out.resolve().is_relative_to(active.resolve()):
        ap.error("choose a new version directory outside the active install")
    if any(os.path.lexists(str(args.out) + ext) for ext in ("", ".conversion.json", ".expert-state")):
        ap.error("refusing to overwrite an existing build")
    if not args.no_vision and not args.mmproj.is_file():
        ap.error("vision projector missing (use --no-vision for a text-only build)")
    if not args.q4.is_file() or not args.ple.is_file():
        ap.error("missing GGUF input")
    source = args.q4.resolve().parent.name
    if source.startswith("qwen4-unbound-v") and source.removeprefix("qwen4-unbound-") + "-" not in args.name:
        ap.error("build name must include the source version")

    global _GGML_LIB, _THREADS
    _THREADS = args.threads
    _GGML_LIB = Ggml(args.ggml_base)

    t0 = time.time()
    print(f"Opening {args.q4.name} + {args.ple.name}...", flush=True)
    with CombinedGgufModel(args.q4, args.ple) as base:
        mmproj = None
        if not args.no_vision:
            mmproj = GgufModel(args.mmproj)
        try:
            model = qwen4_exp.build_model(base, vision=mmproj)
            ngram_out = Path(str(args.out) + ".ngram")
            reuse_ngram = ngram_out.exists()
            if reuse_ngram:
                volume_id = qwen4_exp.read_ngram_volume_id(base, model, ngram_out)
                print(f"Reusing existing n-gram volume {ngram_out.name} (id={volume_id.hex()})", flush=True)
            else:
                volume_id = os.urandom(16)
            qwen4_exp.bind_ngram_volume(model, volume_id)
            recipe = Recipe(model)
            qwen4_exp_gguf(model, recipe, None)

            from collections import Counter
            exp_fmts = Counter()
            for name, param in model.parameters.items():
                if name.endswith("/moe/experts"):
                    exp_fmts[(name.split("/")[0], param.direct_format)] += 1
            print(f"Model built in {time.time()-t0:.1f}s: {len(model.parameters)} parameters, components={list(model.components.keys())}", flush=True)
            print("Expert record formats:", dict(exp_fmts), flush=True)

            if args.dry_run:
                print("DRY RUN PASSED! Ready to convert.", flush=True)
                return 0

            args.out.parent.mkdir(parents=True, exist_ok=True)

            def progress(index, total, job):
                label = job.parameters[0]
                if len(job.parameters) > 1:
                    label += f" (+{len(job.parameters)-1})"
                if index < 5 or (index + 1) % 25 == 0 or index + 1 == total or "moe/experts" in label:
                    print(f"[{index+1}/{total}] {label}: {job.spec.format} {job.spec.shape}", flush=True)

            provenance = {
                "converter": "ninfer-v3-custom-q4km-unbound",
                "recipe": "qwen4_exp_gguf",
                "sources": {
                    "base": {"paths": [str(args.q4), str(args.ple)]},
                    **({"vision": {"paths": [str(args.mmproj)]}} if mmproj is not None else {}),
                },
            }
            # Only publish the model after its metadata and bound volume are complete.
            # Hard links are same-filesystem and fail atomically if a destination appeared meanwhile.
            with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".build-") as stage:
                staged = Path(stage) / args.out.name
                report = convert(model, recipe, staged, name=args.name, provenance=provenance,
                                 device="cpu", progress=progress)
                if len(report["files"]) != 1 or staged.stat().st_size == 0:
                    raise ValueError("expected a single nonempty NInfer artifact")
                volume = ngram_out if reuse_ngram else Path(str(staged) + ".ngram")
                if not reuse_ngram:
                    qwen4_exp.write_ngram_volume(base, model, volume)
                if qwen4_exp.read_ngram_volume_id(base, model, volume) != volume_id:
                    raise ValueError("n-gram volume ID mismatch")
                meta = Path(str(staged) + ".conversion.json")
                data = json.loads(meta.read_bytes())
                data["output"] = data["files"][0]["path"] = str(args.out)
                meta.write_text(json.dumps(data, indent=2), encoding="utf-8")
                published = []
                try:
                    for source_file in ([meta] if reuse_ngram else [volume, meta]) + [staged]:
                        target = args.out.parent / source_file.name
                        os.link(source_file, target)
                        published.append(target)
                except BaseException:
                    for target in reversed(published):
                        target.unlink()
                    raise
                print(f"Wrote {args.out}: {report['objects']} objects, bound to {ngram_out}", flush=True)
            print(f"ALL DONE in {time.time()-t0:.1f}s total!", flush=True)
        finally:
            if mmproj is not None:
                mmproj.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
