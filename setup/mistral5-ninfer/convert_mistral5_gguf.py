#!/usr/bin/env python3
"""Mistral 5 Nano: our llama.cpp GGUFs -> one NInfer artifact, offline (no safetensors needed).

Feeds the GGUFs to ninfer-all's own converter (tools/convert/mistral5.py, unchanged) through a store
that looks like the release's checkpoint. What changes on the way:
  experts      MXFP4 blocks, byte for byte (the engine reads ggml's block order)
  MQA, dense and shared FFNs, indexer query, MTP linear
               Q8_0 -> MXFP8: the E4M3 rounding the release's own inference applies at load
  GDP projections, head, latent projections
               Q8_0 -> BF16 (12-bit form where the converter uses it)
  norms, biases, convolutions, stream weights
               llama.cpp's sigmoid/exp/reorder undone

usage: convert_mistral5_gguf.py --engine NINFER_ALL_SRC --gguf-py LLAMA/gguf-py --model DIR --out FILE
"""
import argparse, base64, json, re, sys, time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--engine", required=True)
ap.add_argument("--gguf-py", required=True)
ap.add_argument("--model", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--name", default="mistral5-nano-unbound")
ap.add_argument("--threads", type=int, default=10)
ap.add_argument("--check", action="store_true", help="build and check the store, write nothing")
a = ap.parse_args()
sys.path[:0] = [a.engine, a.gguf_py]
from gguf import GGUFReader
from tools.convert import mistral5
from tools.convert.gguf_blocks import dequantize_mxfp4, dequantize_q8_0
from tools.convert.pipeline import convert, describe
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import EncodedRows, LogicalSource

torch.set_num_threads(a.threads)
PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
BLOCKS = re.findall(r"[M*][-E]?", PATTERN)
STARTS = np.cumsum([0] + [len(b) for b in BLOCKS]).tolist()  # block -> its mixer's sublayer
HEADS, UPDATES, FORGET = 24, 3, 0.1
MTP = len(BLOCKS)


def one(pattern):
    found = sorted(a.model.glob(pattern))
    if not found:
        sys.exit(f"no {pattern} in {a.model}")
    return found


main_readers = [GGUFReader(p) for p in one("MXFP4_MOE/*.gguf")]
text = {t.name: t for r in main_readers for t in r.tensors}
mtp = {t.name: t for t in GGUFReader(one("MTP/*.gguf")[0]).tensors}
vis = {t.name: t for t in GGUFReader(one("mmproj*.gguf")[0]).tensors}
fields = main_readers[0].fields


def dims(t) -> list[int]:
    """A GGUF tensor's C-order shape without the trailing ones a split file pads it with."""
    d = [int(x) for x in t.shape]
    while len(d) > 1 and d[-1] == 1:
        d.pop()
    return d[::-1]


def dense(t) -> torch.Tensor:
    """A GGUF tensor's values, FP32, in C order."""
    shape = dims(t)
    kind = t.tensor_type.name
    raw = np.asarray(t.data)
    if kind == "F32":
        out = torch.from_numpy(np.array(raw, dtype=np.float32))
    elif kind == "BF16":
        out = torch.from_numpy(np.array(raw).reshape(-1).view(np.int16).copy()).view(torch.bfloat16).float()
    elif kind == "Q8_0":
        rows = raw.reshape(int(np.prod(shape[:-1])), -1)
        out = torch.empty(rows.shape[0], shape[-1])
        for i in range(0, len(rows), 16384):
            out[i:i + 16384] = torch.from_numpy(dequantize_q8_0(rows[i:i + 16384]))
    else:
        raise ValueError(f"{t.name}: {kind}")
    return out.reshape(shape)


def logit(x):
    x = x.double()
    return (torch.log(x) - torch.log1p(-x)).float()


def ungroup(w):
    """Inverse of llama.cpp's _reorder_updates: [update, head, ...] rows -> [head, update, ...]."""
    return w.reshape(UPDATES, HEADS, -1, w.shape[1]).transpose(0, 1).reshape(w.shape)


def retention(mix):
    d = torch.diagonal(mix.reshape(3, 3)).double()
    return -logit(((1 - d) / FORGET).clamp(0.0025, 0.9975))


def snug(w):
    """BF16 whose blocks of 256 fit the 12-bit form. A block's tail holds 7 values more than 2^14
    below its largest; any further ones (Q8_0's zeros) become the smallest value in range."""
    words = w.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16).copy()
    for i in range(0, len(words), 8192):
        b = words[i:i + 8192].reshape(-1, 256)
        high = (b >> 8 & 0x7F).astype(np.int16)
        base = np.maximum(high.max(1) - 7, 0)[:, None]
        below = high < base
        excess = below & (below.cumsum(1) > 7)
        b[excess] = ((base << 8).astype(np.uint16) | (b & 0x8000))[excess]
        words[i:i + 8192] = b.reshape(-1, words.shape[1])
    return torch.from_numpy(words.view(np.int16)).view(torch.bfloat16)


def scales(w):
    """The power of two per 32 values that puts the largest in (224, 448], the top of E4M3."""
    top = w.reshape(w.shape[0], -1, 32).abs().amax(-1)
    e = torch.ceil(torch.log2(torch.where(top > 0, top, torch.ones(())) / 448))
    return torch.ldexp(torch.ones_like(e), e.clamp(-120, 100).to(torch.int32))


entries = {}  # name -> (shape, dtype, loader)


def put(name, t, dtype="BF16", undo=None, shape=None):
    shape = tuple(shape or dims(t))
    entries[name] = (shape, dtype, lambda: undo(dense(t)) if undo else dense(t))


def put_coded(name, t, undo=None):
    put(name, t, undo=(lambda w: snug(undo(w) if undo else w)))


def put_fp8(name, t):
    shape = tuple(dims(t))
    entries[name] = (shape, "BF16", lambda: dense(t))
    q = name.removesuffix("weight") + "qscale_weight"
    # The scale of the BF16 words, the values the converter divides by it.
    entries[q] = ((shape[0], shape[1] // 32), "F32", lambda: scales(dense(t).bfloat16().float()))


banks = {}


def layer(src, b, p, kind, moe):
    g = lambda n: src[f"blk.{b}.{n}"]
    put(p + "attention_norm.weight", g("attn_norm.weight"))
    if src is text:
        put(p + "attention_connection.reader.read_logit", g("hc_attn_read.weight"), undo=logit)
        put(p + "attention_connection.writer.write_logit", g("hc_attn_write.weight"), undo=lambda x: logit(x / 2))
        put(p + "attention_connection.writer.discount.retention_logit", g("hc_attn_mix.weight"), undo=retention, shape=(3,))
    A = p + "attention."
    if kind == "M":
        put_coded(A + "wq.weight", g("attn_q.weight"))
        put_coded(A + "wk.weight", g("attn_k.weight"), ungroup)
        put_coded(A + "wv.weight", g("attn_v.weight"), ungroup)
        put_coded(A + "w_decay.weight", g("ssm_alpha.weight"))
        put_coded(A + "w_beta.weight", g("ssm_beta.weight"), ungroup)
        put_coded(A + "wo_gate.weight", g("attn_gate.weight"))
        put_coded(A + "wo.weight", g("attn_output.weight"))
        put(A + "o_norm.weight", g("ssm_norm.weight"))
        put(A + "decay.A_log", g("ssm_a.weight"), undo=lambda x: torch.log(-x.double()).float())
        put(A + "decay.dt_bias", g("ssm_dt.bias"))
        conv, q, k = g("ssm_conv1d.weight"), HEADS * 128, UPDATES * HEADS * 128
        rows = dims(conv)[0]
        put(A + "q_conv1d.weight", conv, undo=lambda w: w[:q], shape=(q, 4))
        put(A + "k_conv1d.weight", conv, undo=lambda w: ungroup(w[q:q + k]), shape=(k, 4))
        put(A + "v_conv1d.weight", conv, undo=lambda w: ungroup(w[q + k:]), shape=(rows - q - k, 4))
    else:
        for ours, theirs in (("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v"), ("wo", "attn_output")):
            put_fp8(A + ours + ".weight", g(theirs + ".weight"))
        put_fp8(A + "indexer.wq_b.weight", g("indexer.attn_q_b.weight"))
        put_coded(A + "indexer.wk.weight", g("indexer.attn_k.weight"))
        put(A + "indexer.weights_proj.weight", g("indexer.proj.weight"))
        for part in ("weight", "bias"):
            put(A + "indexer.q_input_norm." + part, g("indexer.q_norm." + part))
            put(A + "indexer.k_norm." + part, g("indexer.k_norm." + part))
    if not moe:
        return
    put(p + "ffn_norm.weight", g("ffn_norm.weight"))
    if src is text:
        connection_ffn(b, p)
        put(p + "shortcut_moe_reader.read_logit", g("hc_moe_read.weight"), undo=logit)
    put(p + "shortcut_moe_pre_norm.weight", g("ffn_pre_exp_norm.weight"))
    put(p + "gate.weight", g("ffn_gate_inp.weight"))
    put(p + "router_biases", g("exp_probs_b.bias"), "F32")
    put(p + "routed_expert_down_proj.weight", g("ffn_latent_down.weight"))
    put(p + "routed_expert_norm.weight", g("ffn_routed_norm.weight"))
    put(p + "routed_expert_up_proj.weight", g("ffn_latent_up.weight"))
    put_fp8(p + "shared_experts.w1.weight", g("ffn_up_shexp.weight"))
    put_fp8(p + "shared_experts.w2.weight", g("ffn_down_shexp.weight"))
    banks[p.removesuffix(".")] = {"w1": g("ffn_up_exps.weight"), "w2": g("ffn_down_exps.weight")}


def connection_ffn(b, p):
    g = lambda n: text[f"blk.{b}.{n}"]
    put(p + "ffn_connection.reader.read_logit", g("hc_ffn_read.weight"), undo=logit)
    put(p + "ffn_connection.writer.write_logit", g("hc_ffn_write.weight"), undo=lambda x: logit(x / 2))
    put(p + "ffn_connection.writer.discount.retention_logit", g("hc_ffn_mix.weight"), undo=retention, shape=(3,))


put("tok_embeddings.weight", text["token_embd.weight"])
put_coded("output.weight", text["output.weight"])
put("norm.weight", text["output_norm.weight"])
put("wide_residual_readout.read_logit", text["hc_head_read.weight"], undo=logit)
for b, block in enumerate(BLOCKS):
    layer(text, b, f"layers.{STARTS[b]}.", block[0], "E" in block)
    if "-" in block:
        p = f"layers.{STARTS[b] + 1}."
        connection_ffn(b, p)
        put(p + "ffn_norm.weight", text[f"blk.{b}.ffn_norm.weight"])
        put_fp8(p + "ffn.ffn.w1.weight", text[f"blk.{b}.ffn_up.weight"])
        put_fp8(p + "ffn.ffn.w2.weight", text[f"blk.{b}.ffn_down.weight"])
layer(mtp, MTP, "mtp_layers.0.", "*", True)
n = f"blk.{MTP}.nextn."
put_fp8("mtp_linear.weight", mtp[n + "eh_proj.weight"])
for ours, theirs in (("mtp_norm_e", "enorm"), ("mtp_norm_h", "hnorm"), ("mtp_norm", "shared_head_norm")):
    put(ours + ".weight", mtp[n + theirs + ".weight"])
put("vision_encoder.patch_conv.weight", vis["v.patch_embd.weight"])
put("vision_encoder.ln_pre.weight", vis["v.pre_ln.weight"])
put("pre_mm_projector_norm.weight", vis["mm.input_norm.weight"])
put("patch_merger.merging_layer.weight", vis["mm.patch_merger.weight"])
put("vision_language_adapter.w_in.weight", vis["mm.1.weight"])
put("vision_language_adapter.w_out.weight", vis["mm.2.weight"])
for b in range(30):
    p, s = f"vision_encoder.transformer.layers.{b}.", f"v.blk.{b}."
    for ours, theirs in (("attention_norm", "ln1"), ("ffn_norm", "ln2"), ("attention.wq", "attn_q"),
                         ("attention.wk", "attn_k"), ("attention.wv", "attn_v"), ("attention.wo", "attn_out"),
                         ("feed_forward.w1", "ffn_gate"), ("feed_forward.w2", "ffn_down"),
                         ("feed_forward.w3", "ffn_up")):
        put(p + ours + ".weight", vis[s + theirs + ".weight"])


class Store:
    path = a.model

    def __init__(self, root):
        self.root = root
        self.weight_map = {k: None for k in entries}
        self.cache = OrderedDict()

    def describe(self, name):
        shape, dtype, _ = entries[name]
        return SimpleNamespace(shape=shape, dtype=dtype)

    def has(self, name):
        return name in entries

    def read_flat(self, name, begin=0, end=None):
        if name not in self.cache:
            shape, dtype, load = entries[name]
            w = load().reshape(shape)
            self.cache[name] = (w.to(torch.bfloat16) if dtype == "BF16" else w.float()).reshape(-1)
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        return self.cache[name][begin:end]


def bank(store, prefix, projection, count, rows, cols, consumed):
    t = banks[prefix][projection]
    if t.tensor_type.name != "MXFP4" or [int(x) for x in t.shape][:3] != [cols, rows, count]:
        raise ValueError(f"{t.name}: {t.tensor_type.name} {t.shape}")
    data = np.asarray(t.data).reshape(count * rows, cols // 32 * 17)

    def encoded(begin, end):
        return EncodedRows("gguf_mxfp4", torch.from_numpy(np.array(data[begin:end])),
                           torch.empty(0, dtype=torch.float16))

    def values(begin, end):
        x, y = begin // cols, -(-end // cols)
        return torch.from_numpy(dequantize_mxfp4(np.array(data[x:y])).reshape(-1)[begin - x * cols:end - x * cols])

    return LogicalSource((count * rows, cols), t.name, values, encoded)


mistral5.expert_bank = bank


def write_config(root):
    dsa = dict(n_heads=4, head_dim=128, topk=2048, rope_head_dim=0, norm_eps=1e-6)
    config = dict(
        dim=3072, n_layers=len(PATTERN), hidden_dim=12288, n_heads=16, head_dim=256, n_kv_heads=1,
        vocab_size=262144, norm_eps=1e-5, nope="nope", ffn_type="squared_relu",
        squared_relu_tanh_clamp_scale=16, hybrid_layer_pattern=PATTERN,
        max_position_embeddings=int(fields["nemochonk.context_length"].contents()),
        gdp=dict(num_householder=UPDATES, n_qk_heads=HEADS, n_v_heads=HEADS, qk_head_dim=128, v_head_dim=64,
                 conv_kernel_size=4, output_gate="mamba2", decay=dict(activation="softplus", lower_bound=None)),
        dsa=dsa,
        moe=dict(expert_latent_dim=768, expert_hidden_dim=4096, num_experts=512, num_experts_per_tok=10,
                 routed_scale=3.16, num_shared_experts=1, router_bias_space="score",
                 renorm_strategy="NORMALIZED_SIGMOID", expert_latent_rms_norm=True, shortcut_moe_pos1=True),
        residual=dict(wide_residual=dict(num_residuals=3, retention=dict(max_forget=FORGET))),
        quantization=dict(qformat_weight="fp8_e4m3", qscheme_weight="BLOCK", block_size_out=1,
                          block_size_in=32, use_ue8m0_for_qscales=True),
        converted=dict(PackMxfp4RoutedExperts=True),
        mtp=dict(n_layers=1, depth=3, norm_strategy="megatron", is_moe=True, nope="nope", dsa=dsa, shortcut_moe=True),
        vision_encoder=dict(num_hidden_layers=30, num_attention_heads=16, patch_size=14, spatial_merge_size=2,
                            hidden_size=2048, intermediate_size=6144, max_image_size=1540, image_token_id=10,
                            image_break_token_id=12, image_end_token_id=13, rope_theta=10000,
                            projector_gelu_tanh_approximate=True))
    # What the GGUF says must agree with the constants above.
    expect = {"embedding_length": 3072, "expert_count": 512, "expert_used_count": 10, "moe_latent_size": 768,
              "attention.head_count": 16, "ssm.group_count": HEADS, "ssm.state_size": 128, "vocab_size": 262144,
              "attention.indexer.top_k": 2048, "hyper_connection.count": 3, "router_bias_space": "score"}
    for key, want in expect.items():
        have = fields["nemochonk." + key].contents()
        if have != want:
            sys.exit(f"nemochonk.{key} is {have}, expected {want}")
    kv = fields["nemochonk.attention.head_count_kv"].contents()
    if [int(b[0] == "*") for b in BLOCKS] != list(kv):
        sys.exit("the GGUF's layer order differs from the pattern")
    (root / "params.json").write_text(json.dumps(config))

    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    escape = iter(range(256, 512))
    back = {chr(b if b in visible else next(escape)): b for b in range(256)}
    tokens = fields["tokenizer.ggml.tokens"].contents()
    source = (Path(a.engine) / "src/models/qwen3_5/frontend/tokenizer.cpp").read_text()
    split = re.search(r'kTekkenSplitPattern =\s*R"o200k\((.*?)\)o200k"', source, re.S).group(1)
    (root / "tekken.json").write_text(json.dumps(dict(
        config=dict(version="v15", default_vocab_size=262144, default_num_special_tokens=1000, pattern=split),
        vocab=[dict(rank=i, token_bytes=base64.b64encode(bytes(back[c] for c in t)).decode())
               for i, t in enumerate(tokens[1000:])],
        special_tokens=[dict(rank=i, token_str=t) for i, t in enumerate(tokens[:1000])])))


start = time.time()
used = len({id(t) for b in banks.values() for t in b.values()})
root = a.out.parent / (a.out.stem + ".meta")
root.mkdir(parents=True, exist_ok=True)
write_config(root)
store = Store(root)
if a.check:
    for name in ("layers.0.attention.wk.weight", "layers.5.attention.wq.weight", "layers.5.attention.wq.qscale_weight",
                 "layers.5.shared_experts.w1.weight", "layers.5.attention_connection.writer.discount.retention_logit"):
        w = store.read_flat(name)
        print(name, entries[name][:2], "finite", bool(torch.isfinite(w.float()).all()), w[:4].tolist())
    s = mistral5.mxfp8_source(store, "layers.5.shared_experts.w1.weight", (4096, 3072))
    x, y = s.values(0, 3072 * 256), store.read_flat("layers.5.shared_experts.w1.weight", 0, 3072 * 256).float()
    print(f"MXFP8 rounding, relative RMS {((x - y).square().sum() / y.square().sum()).sqrt():.4f}")
    from tools.convert.coded_bf16 import coded_bf16_source
    from tools.convert.sources.safetensors import tensor_source
    for name in ("layers.0.attention.wk.weight", "layers.0.attention.wo.weight", "layers.5.attention.indexer.wk.weight"):
        print(name, "12-bit:", coded_bf16_source(tensor_source(store, name, entries[name][0])) is not None)
print(f"{len(entries)} dense tensors, {used} expert banks, {time.time() - start:.0f} s", flush=True)
model = mistral5.build_model(store)
print(f"model built, {len(model.parameters)} parameters, {time.time() - start:.0f} s", flush=True)
if a.check:
    sys.exit()
recipe = Recipe(model)
mistral5.configure(model, recipe)
print(f"recipe ready, {time.time() - start:.0f} s", flush=True)
report = convert(model, recipe, a.out, name=a.name, device="cpu", rows_per_chunk=8192, artifact_version=4,
                 provenance={"converter": "convert_mistral5_gguf.py", "recipe": "mistral5_mxfp4", "source": "GGUF"},
                 progress=lambda i, total, job: print(f"[{i + 1}/{total}] {job.parameters[0]} {job.spec.format}", flush=True))
print(describe(report), flush=True)
