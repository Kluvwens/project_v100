"""Fast Volta (sm_70) FP16 inference paths for YuE2 (AR LM + acoustic DiT).

Why YuE2 is slow out of the box on V100:
  1. comfy_kitchen.flash_attention_decode_is_available() requires SM80+, so YuE2TEModel
     falls back to non-FixedKV tuples, disables CUDA graphs, and passes attention masks
     into SDPA on every CFG decode step (~21-24 tok/s instead of ~175-200 tok/s).
  2. comfy_kitchen disables its cuda (<cu130) and triton backends, so apply_rope_split_half
     runs in eager PyTorch (~280 tiny kernel launches per token).
  3. lm_head projects all 184,704 vocab rows (756 MB) every token even though music mode
     only allows the contiguous 32,769-row slice [151852:184621] (134 MB) and ABC only
     needs [:151849].
  4. distribution() allocates 184k tensors and sorts all 184,704 logits every token even
     after top_k (50/100).
  5. YuE2 DiT re-permutes prefix KV and runs eager RoPE/SwiGLU + PyTorch SDPA on every
     step instead of our FlashAttention-V100 D128 kernel.

Env switches:
  V100_YUE2_FAST=0      disable all fast paths here (keep plain v100_fp16 YuE2 patch)
  V100_YUE2_DIT_FAST=0  disable only the YuE2 DiT fast path
"""

import contextlib
import logging
import math
import warnings
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import comfy.model_management
import comfy.ops
import comfy.utils
from comfy.quant_ops import QuantizedTensor
from tqdm import tqdm

F16, F32 = torch.float16, torch.float32

EOD = 151643
ABC_END = 151848
MUSIC_END = 151852
CODEC_OFFSET = 151853
CODEC_SIZE = 32768
MUSIC_SLICE_START = MUSIC_END  # 151852 (MUSIC_END immediately precedes CODEC_OFFSET)
MUSIC_SLICE_END = CODEC_OFFSET + CODEC_SIZE  # 184621
ABC_SLICE_END = ABC_END + 1  # 151849


# ---------------------------------------------------------------------------
# Triton kernels (sm_70 FP16 compute with FP32 accumulation)
# ---------------------------------------------------------------------------

@triton.jit
def _flash_decode_stage1(
    Q, K, V, Seqlens, Mid_O, Mid_LSE,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_ks, stride_kh, stride_kd,
    stride_vb, stride_vs, stride_vh, stride_vd,
    stride_mob, stride_moh, stride_mos, stride_mod,
    stride_mlb, stride_mlh, stride_mls,
    sm_scale,
    NUM_Q_HEADS: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    bh = tl.program_id(0)
    split_id = tl.program_id(1)
    b = bh // NUM_Q_HEADS
    qh = bh % NUM_Q_HEADS
    kvh = qh // GQA_GROUP

    seqlen = tl.load(Seqlens + b)
    chunk = (seqlen + NUM_SPLITS - 1) // NUM_SPLITS
    chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    start_n = split_id * chunk
    end_n = tl.minimum(start_n + chunk, seqlen)

    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + b * stride_qb + qh * stride_qh + offs_d * stride_qd).to(tl.float32) * sm_scale

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    if start_n < end_n:
        for cur_n in range(start_n, end_n, BLOCK_N):
            offs_n = cur_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end_n
            k_ptrs = K + b * stride_kb + offs_n[:, None] * stride_ks + kvh * stride_kh + offs_d[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1)
            qk = tl.where(mask_n, qk, -float("inf"))
            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v_ptrs = V + b * stride_vb + offs_n[:, None] * stride_vs + kvh * stride_vh + offs_d[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
        acc = acc / l_i
        lse = m_i + tl.log(l_i)
    else:
        lse = -float("inf")

    tl.store(Mid_O + b * stride_mob + qh * stride_moh + split_id * stride_mos + offs_d * stride_mod, acc)
    tl.store(Mid_LSE + b * stride_mlb + qh * stride_mlh + split_id * stride_mls, lse)


@triton.jit
def _flash_decode_stage2(
    Mid_O, Mid_LSE, Out,
    stride_mob, stride_moh, stride_mos, stride_mod,
    stride_mlb, stride_mlh, stride_mls,
    stride_ob, stride_oh, stride_od,
    NUM_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // NUM_Q_HEADS
    qh = bh % NUM_Q_HEADS
    offs_s = tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, HEAD_DIM)
    lse = tl.load(Mid_LSE + b * stride_mlb + qh * stride_mlh + offs_s * stride_mls)
    m_max = tl.max(lse, axis=0)
    w = tl.exp(lse - m_max)
    w = w / tl.sum(w, axis=0)
    o = tl.load(Mid_O + b * stride_mob + qh * stride_moh + offs_s[:, None] * stride_mos + offs_d[None, :] * stride_mod)
    out = tl.sum(o * w[:, None], axis=0)
    tl.store(Out + b * stride_ob + qh * stride_oh + offs_d * stride_od, out.to(Out.dtype.element_ty))


@triton.jit
def _qknorm_rope_kvwrite_decode(
    QKV, QN, KN, COS_TBL, SIN_TBL, Q_OUT, K_CACHE, V_CACHE, POS,
    stride_qkv_b, stride_qo_b, stride_qo_h,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    stride_cs_p,
    EPS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
):
    # grid = (B, NUM_Q_HEADS + NUM_KV_HEADS)
    b = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(POS + b)
    offs_half = tl.arange(0, HALF_D)
    cos = tl.load(COS_TBL + pos * stride_cs_p + offs_half).to(tl.float32)
    sin = tl.load(SIN_TBL + pos * stride_cs_p + offs_half).to(tl.float32)

    if h < NUM_Q_HEADS:
        base = QKV + b * stride_qkv_b + h * HEAD_DIM
        x1 = tl.load(base + offs_half).to(tl.float32)
        x2 = tl.load(base + HALF_D + offs_half).to(tl.float32)
        var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / HEAD_DIM
        inv = tl.rsqrt(var + EPS)
        w1 = tl.load(QN + offs_half).to(tl.float32)
        w2 = tl.load(QN + HALF_D + offs_half).to(tl.float32)
        x1 = x1 * inv * w1
        x2 = x2 * inv * w2
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin
        out_base = Q_OUT + b * stride_qo_b + h * stride_qo_h
        tl.store(out_base + offs_half, r1.to(tl.float16))
        tl.store(out_base + HALF_D + offs_half, r2.to(tl.float16))
    else:
        kvh = h - NUM_Q_HEADS
        k_base = QKV + b * stride_qkv_b + (NUM_Q_HEADS + kvh) * HEAD_DIM
        x1 = tl.load(k_base + offs_half).to(tl.float32)
        x2 = tl.load(k_base + HALF_D + offs_half).to(tl.float32)
        var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / HEAD_DIM
        inv = tl.rsqrt(var + EPS)
        w1 = tl.load(KN + offs_half).to(tl.float32)
        w2 = tl.load(KN + HALF_D + offs_half).to(tl.float32)
        x1 = x1 * inv * w1
        x2 = x2 * inv * w2
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin
        kc_base = K_CACHE + b * stride_kb + pos * stride_ks + kvh * stride_kh
        tl.store(kc_base + offs_half, r1.to(tl.float16))
        tl.store(kc_base + HALF_D + offs_half, r2.to(tl.float16))
        v_base = QKV + b * stride_qkv_b + (NUM_Q_HEADS + NUM_KV_HEADS + kvh) * HEAD_DIM
        vc_base = V_CACHE + b * stride_vb + pos * stride_vs + kvh * stride_vh
        tl.store(vc_base + offs_half, tl.load(v_base + offs_half))
        tl.store(vc_base + HALF_D + offs_half, tl.load(v_base + HALF_D + offs_half))


@triton.jit
def _qknorm_rope_seq_kernel(
    QKV, QN, KN, COS, SIN, Q_OUT, K_OUT, V_OUT,
    stride_qkv_b, stride_qkv_s,
    stride_qo_b, stride_qo_s, stride_qo_h,
    stride_ko_b, stride_ko_s, stride_ko_h,
    stride_vo_b, stride_vo_s, stride_vo_h,
    stride_cs_s,
    S_LEN,
    EPS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_EXPAND: tl.constexpr,  # 1 = write Hkv heads; 2 = expand 8->16 MHA heads directly
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
):
    # grid = (B * S, NUM_Q_HEADS + NUM_KV_HEADS)
    bs = tl.program_id(0)
    h = tl.program_id(1)
    b = bs // S_LEN
    s_idx = bs % S_LEN
    offs_half = tl.arange(0, HALF_D)
    cos = tl.load(COS + s_idx * stride_cs_s + offs_half).to(tl.float32)
    sin = tl.load(SIN + s_idx * stride_cs_s + offs_half).to(tl.float32)

    qkv_row = QKV + b * stride_qkv_b + s_idx * stride_qkv_s
    if h < NUM_Q_HEADS:
        base = qkv_row + h * HEAD_DIM
        x1 = tl.load(base + offs_half).to(tl.float32)
        x2 = tl.load(base + HALF_D + offs_half).to(tl.float32)
        var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / HEAD_DIM
        inv = tl.rsqrt(var + EPS)
        w1 = tl.load(QN + offs_half).to(tl.float32)
        w2 = tl.load(QN + HALF_D + offs_half).to(tl.float32)
        x1 = x1 * inv * w1
        x2 = x2 * inv * w2
        r1 = (x1 * cos - x2 * sin).to(tl.float16)
        r2 = (x2 * cos + x1 * sin).to(tl.float16)
        out_base = Q_OUT + b * stride_qo_b + s_idx * stride_qo_s + h * stride_qo_h
        tl.store(out_base + offs_half, r1)
        tl.store(out_base + HALF_D + offs_half, r2)
    else:
        kvh = h - NUM_Q_HEADS
        k_base = qkv_row + (NUM_Q_HEADS + kvh) * HEAD_DIM
        x1 = tl.load(k_base + offs_half).to(tl.float32)
        x2 = tl.load(k_base + HALF_D + offs_half).to(tl.float32)
        var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / HEAD_DIM
        inv = tl.rsqrt(var + EPS)
        w1 = tl.load(KN + offs_half).to(tl.float32)
        w2 = tl.load(KN + HALF_D + offs_half).to(tl.float32)
        x1 = x1 * inv * w1
        x2 = x2 * inv * w2
        r1 = (x1 * cos - x2 * sin).to(tl.float16)
        r2 = (x2 * cos + x1 * sin).to(tl.float16)
        v_base = qkv_row + (NUM_Q_HEADS + NUM_KV_HEADS + kvh) * HEAD_DIM
        v1 = tl.load(v_base + offs_half)
        v2 = tl.load(v_base + HALF_D + offs_half)
        k_row = K_OUT + b * stride_ko_b + s_idx * stride_ko_s
        v_row = V_OUT + b * stride_vo_b + s_idx * stride_vo_s
        if GQA_EXPAND == 1:
            kb = k_row + kvh * stride_ko_h
            vb = v_row + kvh * stride_vo_h
            tl.store(kb + offs_half, r1)
            tl.store(kb + HALF_D + offs_half, r2)
            tl.store(vb + offs_half, v1)
            tl.store(vb + HALF_D + offs_half, v2)
        else:
            for g in tl.static_range(0, GQA_EXPAND):
                oh = kvh * GQA_EXPAND + g
                kb = k_row + oh * stride_ko_h
                vb = v_row + oh * stride_vo_h
                tl.store(kb + offs_half, r1)
                tl.store(kb + HALF_D + offs_half, r2)
                tl.store(vb + offs_half, v1)
                tl.store(vb + HALF_D + offs_half, v2)


@triton.jit
def _swiglu_kernel(GU, OUT, stride_gu_row, stride_out_row, N_COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    pid = tl.program_id(1)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_COLS
    base = GU + row * stride_gu_row
    g = tl.load(base + offs, mask=mask).to(tl.float32)
    u = tl.load(base + N_COLS + offs, mask=mask).to(tl.float32)
    y = g * tl.sigmoid(g) * u
    tl.store(OUT + row * stride_out_row + offs, y.to(tl.float16), mask=mask)


@triton.jit
def _rmsnorm_kernel(X, W, OUT, stride_x_row, stride_out_row, EPS: tl.constexpr, H: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, H)
    x = tl.load(X + row * stride_x_row + offs).to(tl.float32)
    w = tl.load(W + offs).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / H + EPS)
    tl.store(OUT + row * stride_out_row + offs, (x * inv * w).to(tl.float16))


def _rmsnorm_fp16(x, w, out, eps):
    h = x.shape[-1]
    rows = x.numel() // h
    x2d = x.reshape(rows, h)
    o2d = out.reshape(rows, h)
    _rmsnorm_kernel[(rows,)](x2d, w, o2d, x2d.stride(0), o2d.stride(0), EPS=eps, H=h, num_warps=4)
    return out


def _rope_cos_sin(positions_1d, head_dim, theta, device):
    """Exact fp32 cos/sin tables matching comfy.text_encoders.llama.precompute_freqs_cis."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=F32) / head_dim))
    freqs = positions_1d.float()[:, None] * inv_freq[None, :]
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def _swiglu_fp16(gate_up, out=None):
    rows = gate_up.numel() // gate_up.shape[-1]
    n_cols = gate_up.shape[-1] // 2
    gu2d = gate_up.reshape(rows, n_cols * 2)
    if out is None:
        out2d = torch.empty((rows, n_cols), device=gate_up.device, dtype=F16)
    else:
        out2d = out.reshape(rows, n_cols)
    _swiglu_kernel[(rows, (n_cols + 255) // 256)](
        gu2d, out2d, gu2d.stride(0), out2d.stride(0), N_COLS=n_cols, BLOCK=256, num_warps=4,
    )
    return out if out is not None else out2d.view(*gate_up.shape[:-1], n_cols)


def _pin_module_weight(stack, mod, device, dtype):
    """Pin one ComfyUI Linear/Embedding weight on GPU via CastBiasWeightContext.

    Returns the GPU fp16 weight tensor, or None if the weight couldn't be pinned
    (e.g. quantized or evicted to a shared cast buffer).
    """
    if not getattr(mod, "comfy_cast_weights", False) and not hasattr(mod, "_v"):
        w = comfy.model_management.cast_to(mod.weight, dtype=dtype, device=device)
        return w if (w.is_cuda and w.dtype == dtype and not isinstance(w, QuantizedTensor)) else None

    ctx = comfy.ops.CastBiasWeightContext(mod, dtype=dtype, device=device, offloadable=True)
    # If this module is VBAR-backed and couldn't fault/pin (signature is None),
    # state[2] will be None and the returned weight lives in a transient cast buffer
    # that the next unpinned module would overwrite — refuse pinning so we fall back safely.
    vbar_backed = hasattr(mod, "_v") and mod.weight.device != device
    w, _ = stack.enter_context(ctx)
    if vbar_backed and ctx.state is None:
        return None
    if w is None or not w.is_cuda or w.dtype != dtype or isinstance(w, QuantizedTensor):
        return None
    return w


def _pin_transformer_layers(stack, layers, device, dtype):
    pinned = []
    for layer in layers:
        sa = layer.self_attn
        mlp = layer.mlp
        w_qkv = _pin_module_weight(stack, sa.qkv_proj, device, dtype)
        w_o = _pin_module_weight(stack, sa.o_proj, device, dtype)
        w_gu = _pin_module_weight(stack, mlp.gate_up_proj, device, dtype)
        w_d = _pin_module_weight(stack, mlp.down_proj, device, dtype)
        if None in (w_qkv, w_o, w_gu, w_d):
            return None
        in_n = comfy.model_management.cast_to(layer.input_layernorm.weight, dtype=dtype, device=device)
        post_n = comfy.model_management.cast_to(layer.post_attention_layernorm.weight, dtype=dtype, device=device)
        qn = comfy.model_management.cast_to(sa.q_norm.weight, dtype=dtype, device=device)
        kn = comfy.model_management.cast_to(sa.k_norm.weight, dtype=dtype, device=device)
        pinned.append((in_n, w_qkv, qn, kn, w_o, post_n, w_gu, w_d))
    return pinned


def _config_compatible(cfg):
    return (
        cfg.head_dim == 128
        and getattr(cfg, "merged_qkv", False)
        and getattr(cfg, "merged_mlp", False)
        and cfg.mlp_activation == "silu"
        and cfg.q_norm == "gemma3"
        and cfg.k_norm == "gemma3"
        and not cfg.qkv_bias
        and cfg.num_attention_heads % cfg.num_key_value_heads == 0
    )


# ---------------------------------------------------------------------------
# Fast AR LM path (YuE2TEModel._generate + _acoustic_conditioning)
# ---------------------------------------------------------------------------

def _prefill_branch(ids_list, pinned_layers, w_embed, final_norm, w_lm_slice,
                    k_caches, v_caches, branch_idx, cos_tbl, sin_tbl, cfg, device):
    """Exact unmasked causal prefill of a single sequence directly into k_caches[i][branch_idx, :S]."""
    S = len(ids_list)
    H = cfg.hidden_size
    Hq = cfg.num_attention_heads
    Hkv = cfg.num_key_value_heads
    D = cfg.head_dim
    eps = cfg.rms_norm_eps

    ids = torch.tensor(ids_list, device=device, dtype=torch.long)
    x = F.embedding(ids, w_embed).unsqueeze(0)  # [1, S, H]
    cos = cos_tbl[:S]
    sin = sin_tbl[:S]

    q_buf = torch.empty((1, S, Hq, D), device=device, dtype=F16)
    for i, (in_n, w_qkv, qn, kn, w_o, post_n, w_gu, w_d) in enumerate(pinned_layers):
        h = F.rms_norm(x, (H,), in_n, eps)
        qkv = F.linear(h, w_qkv)
        k_dst = k_caches[i][branch_idx:branch_idx + 1, :S]
        v_dst = v_caches[i][branch_idx:branch_idx + 1, :S]
        _qknorm_rope_seq_kernel[(S, Hq + Hkv)](
            qkv, qn, kn, cos, sin, q_buf, k_dst, v_dst,
            qkv.stride(0), qkv.stride(1),
            q_buf.stride(0), q_buf.stride(1), q_buf.stride(2),
            k_dst.stride(0), k_dst.stride(1), k_dst.stride(2),
            v_dst.stride(0), v_dst.stride(1), v_dst.stride(2),
            cos.stride(0),
            S,
            EPS=eps, NUM_Q_HEADS=Hq, NUM_KV_HEADS=Hkv, GQA_EXPAND=1,
            HEAD_DIM=D, HALF_D=D // 2, num_warps=4,
        )
        attn_out = F.scaled_dot_product_attention(
            q_buf.transpose(1, 2), k_dst.transpose(1, 2), v_dst.transpose(1, 2),
            is_causal=True, enable_gqa=(Hq != Hkv),
        ).transpose(1, 2).reshape(1, S, H)
        x = x + F.linear(attn_out, w_o)
        h = F.rms_norm(x, (H,), post_n, eps)
        gu = F.linear(h, w_gu)
        act = _swiglu_fp16(gu)
        x = x + F.linear(act, w_d)

    last_h = F.rms_norm(x[:, -1:, :], (H,), final_norm, eps)
    return F.linear(last_h[:, 0], w_lm_slice)  # [1, V_slice]


def _run_one_decode_step(token_id, pinned_layers, w_embed, k_caches, v_caches,
                         pos_scalar, seqlen_scalar, cos_tbl, sin_tbl, cfg, device):
    """Run one single-token B=1 decode step on branch 0 (used to append MUSIC_END if truncated)."""
    H = cfg.hidden_size
    Hq = cfg.num_attention_heads
    Hkv = cfg.num_key_value_heads
    D = cfg.head_dim
    gqa = Hq // Hkv
    eps = cfg.rms_norm_eps

    x = F.embedding(torch.tensor([[token_id]], device=device, dtype=torch.long), w_embed)
    pos = torch.tensor([pos_scalar], device=device, dtype=torch.int64)
    seqlens = torch.tensor([seqlen_scalar], device=device, dtype=torch.int32)
    q_buf = torch.empty((1, 1, Hq, D), device=device, dtype=F16)
    attn_out = torch.empty((1, 1, Hq, D), device=device, dtype=F16)
    mid_o = torch.empty((1, Hq, 16, D), device=device, dtype=F32)
    mid_lse = torch.empty((1, Hq, 16), device=device, dtype=F32)
    act_buf = torch.empty((1, 1, cfg.intermediate_size), device=device, dtype=F16)
    sm_scale = D ** -0.5

    for i, (in_n, w_qkv, qn, kn, w_o, post_n, w_gu, w_d) in enumerate(pinned_layers):
        h = F.rms_norm(x, (H,), in_n, eps)
        qkv = F.linear(h, w_qkv)
        kc = k_caches[i][:1]
        vc = v_caches[i][:1]
        _qknorm_rope_kvwrite_decode[(1, Hq + Hkv)](
            qkv, qn, kn, cos_tbl, sin_tbl, q_buf, kc, vc, pos,
            qkv.stride(0), q_buf.stride(0), q_buf.stride(2),
            kc.stride(0), kc.stride(1), kc.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            cos_tbl.stride(0),
            EPS=eps, NUM_Q_HEADS=Hq, NUM_KV_HEADS=Hkv,
            HEAD_DIM=D, HALF_D=D // 2, num_warps=4,
        )
        _flash_decode_stage1[(Hq, 16)](
            q_buf, kc, vc, seqlens, mid_o, mid_lse,
            q_buf.stride(0), q_buf.stride(2), q_buf.stride(3),
            kc.stride(0), kc.stride(1), kc.stride(2), kc.stride(3),
            vc.stride(0), vc.stride(1), vc.stride(2), vc.stride(3),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
            mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
            sm_scale, NUM_Q_HEADS=Hq, GQA_GROUP=gqa, NUM_SPLITS=16,
            BLOCK_N=64, HEAD_DIM=D, num_warps=4,
        )
        _flash_decode_stage2[(Hq,)](
            mid_o, mid_lse, attn_out,
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
            mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
            attn_out.stride(0), attn_out.stride(2), attn_out.stride(3),
            NUM_Q_HEADS=Hq, NUM_SPLITS=16, HEAD_DIM=D, num_warps=4,
        )
        x = x + F.linear(attn_out.view(1, 1, H), w_o)
        h = F.rms_norm(x, (H,), post_n, eps)
        gu = F.linear(h, w_gu)
        _swiglu_fp16(gu, act_buf)
        x = x + F.linear(act_buf, w_d)


def _export_branch0_kv(k_caches, v_caches, total_len, dtype):
    """Pack branch-0 KV [L][B, cap, Hkv, D] into ComfyUI's [1, total_len, L*2*Hkv*D] conditioning tensor."""
    L = len(k_caches)
    Hkv, D = k_caches[0].shape[2], k_caches[0].shape[3]
    out = torch.empty(
        (1, total_len, L, 2, Hkv, D),
        device=comfy.model_management.intermediate_device(),
        dtype=dtype,
    )
    for i in range(L):
        out[:, :, i, 0].copy_(k_caches[i][:1, :total_len], non_blocking=True)
        out[:, :, i, 1].copy_(v_caches[i][:1, :total_len], non_blocking=True)
    return out.flatten(2)


def _generate_fast(self, orig_gen, prefix, seed, max_tokens, phase, dtype,
                   negative=None, cfg_scale=1.0, legacy_off=False, check_fn=None, **sampling):
    cfg = self.config
    device = torch.device(self.execution_device)
    if (
        dtype != F16
        or device.type != "cuda"
        or comfy.model_management.in_training
        or not _config_compatible(cfg)
        or not cfg.final_norm
        or not cfg.lm_head
        or max_tokens < 1
        or (cfg_scale != 1.0 and negative is None)
    ):
        return orig_gen(self, prefix, seed, max_tokens, phase, dtype,
                        negative=negative, cfg_scale=cfg_scale, legacy_off=legacy_off, **sampling)

    if max(len(prefix), len(negative or [])) + max_tokens > cfg.max_position_embeddings:
        raise ValueError("YuE2 prompt plus generation budget exceeds the model context; reduce the token budget or prompt length.")

    prefixes = [prefix] if cfg_scale == 1.0 else [prefix, negative]
    B = len(prefixes)
    prefix_len = max(map(len, prefixes))
    # +1 reserves a slot for MUSIC_END when semantic hits max_tokens (for acoustic KV reuse)
    capacity = min(cfg.max_position_embeddings, prefix_len + max_tokens + 1)

    with contextlib.ExitStack() as stack:
        w_embed = _pin_module_weight(stack, self.model.embed_tokens, device, F16)
        w_lm = _pin_module_weight(stack, self.model.lm_head, device, F16)
        pinned_layers = _pin_transformer_layers(stack, self.model.layers, device, F16)
        if w_embed is None or w_lm is None or pinned_layers is None:
            logging.info("[v100_fp16] YuE2 fast LM: weights not fully pinnable in VRAM, falling back to stock _generate")
            return orig_gen(self, prefix, seed, max_tokens, phase, dtype,
                            negative=negative, cfg_scale=cfg_scale, legacy_off=legacy_off, **sampling)

        final_norm = comfy.model_management.cast_to(self.model.norm.weight, dtype=F16, device=device)

        # Slice lm_head to only the allowed vocab span for this phase (exact, zero-copy view).
        if phase == "abc":
            slice_offset = 0
            w_lm_slice = w_lm[:ABC_SLICE_END]
            end_local = ABC_END
            disallowed_slice = (EOD, ABC_END)  # [151643..151847]
        else:
            slice_offset = MUSIC_SLICE_START
            w_lm_slice = w_lm[MUSIC_SLICE_START:MUSIC_SLICE_END]
            end_local = 0  # MUSIC_END - MUSIC_SLICE_START
            disallowed_slice = None
        slice_len = w_lm_slice.shape[0]
        pad_idx = slice_len  # sentinel bucket for repetition_penalty

        H = cfg.hidden_size
        FFN = cfg.intermediate_size
        Hq = cfg.num_attention_heads
        Hkv = cfg.num_key_value_heads
        D = cfg.head_dim
        gqa = Hq // Hkv
        eps = cfg.rms_norm_eps
        L = len(pinned_layers)
        sm_scale = D ** -0.5
        num_splits = 16

        # Precompute exact fp32 RoPE cos/sin table for [0, capacity)
        cos_tbl, sin_tbl = _rope_cos_sin(torch.arange(capacity, device=device), D, cfg.rope_theta, device)

        # Allocate FixedKV caches [B, capacity, Hkv, D] per layer
        k_caches = [torch.empty((B, capacity, Hkv, D), device=device, dtype=F16) for _ in range(L)]
        v_caches = [torch.empty((B, capacity, Hkv, D), device=device, dtype=F16) for _ in range(L)]

        # Prefill each branch cleanly (unmasked causal SDPA, no padding waste)
        branch_logits = []
        for bi, p in enumerate(prefixes):
            comfy.model_management.throw_exception_if_processing_interrupted()
            branch_logits.append(_prefill_branch(
                p, pinned_layers, w_embed, final_norm, w_lm_slice,
                k_caches, v_caches, bi, cos_tbl, sin_tbl, cfg, device,
            ))
        logits = torch.cat(branch_logits, dim=0).contiguous()  # [B, slice_len]
        del branch_logits

        if check_fn is not None:
            check_fn("YuE2 prefill logits", logits)

        # Sampling parameters
        temperature = float(sampling["temperature"])
        top_p = float(sampling["top_p"])
        top_k = int(sampling["top_k"])
        rep_pen = float(sampling["repetition_penalty"])
        penalty_window = int(sampling["penalty_window"])
        min_tokens = int(sampling["min_tokens"])
        min_keep = 3 if legacy_off else 1
        k_top = min(top_k, slice_len)

        generator = torch.Generator(device=device).manual_seed(seed)

        # Static GPU buffers for CUDA-graphed decode step
        init_pos = torch.tensor([len(p) for p in prefixes], device=device, dtype=torch.int64)
        init_seqlens = (init_pos + 1).to(torch.int32)
        pos = init_pos.clone()
        seqlens = init_seqlens.clone()
        step_index = torch.zeros((), device=device, dtype=torch.int64)
        tokens_local = torch.empty((max_tokens,), device=device, dtype=torch.int64)
        recent_local = torch.full((1, penalty_window), pad_idx, device=device, dtype=torch.int64)
        counts = torch.zeros((1, slice_len + 1), device=device, dtype=F32) if rep_pen != 1.0 else None
        ones_recent = torch.ones((1, penalty_window), device=device, dtype=F32) if rep_pen != 1.0 else None
        scores_buf = torch.empty((1, slice_len + 1), device=device, dtype=F32)
        neg_inf = torch.tensor(-float("inf"), device=device, dtype=F32)
        end_slice_buf = torch.empty((1, 1), device=device, dtype=F32)

        q_buf = torch.empty((B, 1, Hq, D), device=device, dtype=F16)
        qkv_buf = torch.empty((B, 1, (Hq + 2 * Hkv) * D), device=device, dtype=F16)
        attn_out = torch.empty((B, 1, Hq, D), device=device, dtype=F16)
        mid_o = torch.empty((B, Hq, num_splits, D), device=device, dtype=F32)
        mid_lse = torch.empty((B, Hq, num_splits), device=device, dtype=F32)
        gu_buf = torch.empty((B, 1, 2 * FFN), device=device, dtype=F16)
        act_buf = torch.empty((B, 1, FFN), device=device, dtype=F16)
        h_buf = torch.empty((B, 1, H), device=device, dtype=F16)
        proj_buf = torch.empty((B, 1, H), device=device, dtype=F16)
        x_buf = torch.empty((B, 1, H), device=device, dtype=F16)
        tok_global_buf = torch.empty((B, 1), device=device, dtype=torch.int64)
        # Pre-transposed weight views (zero-copy) for out= matmuls inside CUDA graph
        layer_mats = [
            (in_n, w_qkv.t(), qn, kn, w_o.t(), post_n, w_gu.t(), w_d.t())
            for (in_n, w_qkv, qn, kn, w_o, post_n, w_gu, w_d) in pinned_layers
        ]
        w_lm_slice_t = w_lm_slice.t()

        def decode_step():
            # 1. CFG + fp32 scores (with sentinel column at slice_len = -inf)
            if B == 1:
                scores_buf[:, :slice_len].copy_(logits.float())
            else:
                # guided = uncond + cfg_scale * (cond - uncond)
                scores_buf[:, :slice_len].copy_(logits[1:].float() + cfg_scale * (logits[:1].float() - logits[1:].float()))
            scores_buf[:, slice_len] = -float("inf")

            if disallowed_slice is not None:
                scores_buf[:, disallowed_slice[0]:disallowed_slice[1]] = -float("inf")

            # Block end token while step_index < min_tokens (branchless, CUDA-graphable)
            if min_tokens > 0:
                cur_end = scores_buf[:, end_local:end_local + 1]
                end_slice_buf.copy_(torch.where(step_index < min_tokens, neg_inf, cur_end))
                scores_buf[:, end_local:end_local + 1].copy_(end_slice_buf)

            # Sliding-window exponential repetition penalty (counts over recent_local)
            if rep_pen != 1.0:
                counts.zero_()
                counts.scatter_add_(1, recent_local, ones_recent)
                r_vals = scores_buf.gather(1, recent_local)
                r_cnt = counts.gather(1, recent_local)
                pen = rep_pen ** r_cnt
                r_pen = torch.where(r_vals < 0, r_vals * pen, r_vals / pen)
                scores_buf.scatter_(1, recent_local, r_pen)
                scores_buf[:, slice_len] = -float("inf")

            # Sample next token (top_k -> top_p -> multinomial on only k_top elements!)
            if temperature == 0.0:
                next_local = scores_buf[:, :slice_len].argmax(-1, keepdim=True)
            else:
                vals, idx = scores_buf[:, :slice_len].topk(k_top, dim=-1, sorted=True)
                vals = vals / temperature
                if top_p < 1.0:
                    probs = vals.softmax(-1)
                    removed = probs.cumsum(-1) - probs > top_p
                    removed[:, :min_keep] = False
                    vals = vals.masked_fill(removed, -float("inf"))
                probs = vals.softmax(-1)
                pick = torch.multinomial(probs, 1, generator=generator)
                next_local = idx.gather(-1, pick)

            tokens_local.index_copy_(0, step_index.view(1), next_local.view(1))
            recent_local.scatter_(1, (step_index % penalty_window).view(1, 1), next_local)
            step_index.add_(1)

            # Embed next token (zero-alloc into x_buf)
            if slice_offset:
                tok_global_buf.copy_((next_local + slice_offset).expand(B, 1))
            else:
                tok_global_buf.copy_(next_local.expand(B, 1))
            torch.index_select(w_embed, 0, tok_global_buf.view(B), out=x_buf.view(B, H))

            # 2. Transformer decode (zero-alloc into static buffers so cudaMallocAsync never hands
            #    captured virtual pointers to Triton kernels)
            for i in range(L):
                in_n, w_qkv_t, qn, kn, w_o_t, post_n, w_gu_t, w_d_t = layer_mats[i]
                _rmsnorm_fp16(x_buf, in_n, h_buf, eps)
                torch.matmul(h_buf, w_qkv_t, out=qkv_buf)
                kc = k_caches[i]
                vc = v_caches[i]
                _qknorm_rope_kvwrite_decode[(B, Hq + Hkv)](
                    qkv_buf, qn, kn, cos_tbl, sin_tbl, q_buf, kc, vc, pos,
                    qkv_buf.stride(0), q_buf.stride(0), q_buf.stride(2),
                    kc.stride(0), kc.stride(1), kc.stride(2),
                    vc.stride(0), vc.stride(1), vc.stride(2),
                    cos_tbl.stride(0),
                    EPS=eps, NUM_Q_HEADS=Hq, NUM_KV_HEADS=Hkv,
                    HEAD_DIM=D, HALF_D=D // 2, num_warps=4,
                )
                _flash_decode_stage1[(B * Hq, num_splits)](
                    q_buf, kc, vc, seqlens, mid_o, mid_lse,
                    q_buf.stride(0), q_buf.stride(2), q_buf.stride(3),
                    kc.stride(0), kc.stride(1), kc.stride(2), kc.stride(3),
                    vc.stride(0), vc.stride(1), vc.stride(2), vc.stride(3),
                    mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                    mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                    sm_scale, NUM_Q_HEADS=Hq, GQA_GROUP=gqa, NUM_SPLITS=num_splits,
                    BLOCK_N=64, HEAD_DIM=D, num_warps=4,
                )
                _flash_decode_stage2[(B * Hq,)](
                    mid_o, mid_lse, attn_out,
                    mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                    mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                    attn_out.stride(0), attn_out.stride(2), attn_out.stride(3),
                    NUM_Q_HEADS=Hq, NUM_SPLITS=num_splits, HEAD_DIM=D, num_warps=4,
                )
                torch.matmul(attn_out.view(B, 1, H), w_o_t, out=proj_buf)
                x_buf.add_(proj_buf)
                _rmsnorm_fp16(x_buf, post_n, h_buf, eps)
                torch.matmul(h_buf, w_gu_t, out=gu_buf)
                _swiglu_fp16(gu_buf, act_buf)
                torch.matmul(act_buf, w_d_t, out=proj_buf)
                x_buf.add_(proj_buf)

            # 3. Final norm + sliced lm_head + advance positions
            _rmsnorm_fp16(x_buf, final_norm, h_buf, eps)
            torch.matmul(h_buf[:, 0], w_lm_slice_t, out=logits)
            pos.add_(1)
            seqlens.add_(1)

        # Capture whole-step CUDA graph (skip if max_tokens <= 4)
        graph = None
        use_graph = max_tokens > 4 and not comfy.model_management.args.disable_cuda_graphs
        if use_graph:
            saved_logits = logits.clone()
            saved_rng = generator.get_state()
            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream):
                # Warm up Triton compilation + cuBLAS handles (only overwrites slot init_pos / init_pos+1)
                decode_step()
                decode_step()
            torch.cuda.current_stream(device).wait_stream(cap_stream)
            # Restore exact pre-step-0 state before capture
            logits.copy_(saved_logits)
            pos.copy_(init_pos)
            seqlens.copy_(init_seqlens)
            step_index.zero_()
            recent_local.fill_(pad_idx)
            generator.set_state(saved_rng)
            del saved_logits

            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize(device)
            with torch.cuda.graph(graph, stream=cap_stream, capture_error_mode="thread_local"):
                decode_step()
            torch.cuda.current_stream(device).wait_stream(cap_stream)

        history = []
        truncated = True
        progress = comfy.utils.ProgressBar(max_tokens)
        desc = "YuE2 ABC sampling" if phase == "abc" else "YuE2 music sampling"
        pbar = tqdm(total=max_tokens, desc=desc, unit="token")
        try:
            for step in range(max_tokens):
                if (step & 15) == 0:
                    comfy.model_management.throw_exception_if_processing_interrupted()
                if graph is not None:
                    graph.replay()
                else:
                    decode_step()
                if (step + 1) % 16 == 0 or step + 1 == max_tokens:
                    new_local = tokens_local[len(history):step + 1].tolist()
                    progress.update_absolute(step + 1)
                    pbar.update(len(new_local))
                    done = False
                    for loc in new_local:
                        if loc == end_local:
                            truncated = False
                            done = True
                            break
                        history.append(loc + slice_offset)
                    if done:
                        break
        finally:
            pbar.close()
            if graph is not None:
                torch.cuda.synchronize(device)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    graph.reset()
                del graph

        if check_fn is not None:
            check_fn("YuE2 final logits", logits)

        if truncated:
            logging.warning("YuE2 %s reached its token budget before the end token.", phase)

        # Reuse branch-0 KV cache for _acoustic_conditioning when single-chunk (saves full re-prefill).
        if phase == "semantic" and len(history) > 0:
            from comfy.text_encoders.yue2 import chunk_ranges
            ranges = chunk_ranges(len(history), len(prefix), cfg.max_position_embeddings)
            if len(ranges) == 1:
                total_len = len(prefix) + len(history) + 1
                if total_len <= capacity:
                    if truncated:
                        # Append MUSIC_END's KV onto branch 0 with a single 1-token decode step
                        _run_one_decode_step(
                            MUSIC_END, pinned_layers, w_embed, k_caches, v_caches,
                            len(prefix) + len(history), total_len, cos_tbl, sin_tbl, cfg, device,
                        )
                    cond = _export_branch0_kv(k_caches, v_caches, total_len, F16)
                    torch.cuda.current_stream(device).synchronize()
                    self._v100_cached_acoustic = (
                        tuple(prefix), tuple(history), F16,
                        cond, ((0, len(history), 0, total_len),),
                    )

        return history, truncated


# ---------------------------------------------------------------------------
# Fast YuE2 DiT path (h3attn FlashAttention-V100 D128 + fused RoPE/SwiGLU + prefix cache)
# ---------------------------------------------------------------------------

def _dit_forward_fast(self, orig_fwd, flash_d128, x, timestep, context, yue2_chunks,
                      transformer_options={}, check_fn=None, **kwargs):
    cfg = self.config
    device = x.device
    if (
        x.dtype != F16
        or not x.is_cuda
        or comfy.model_management.in_training
        or not _config_compatible(cfg)
        or "optimized_attention_override" in transformer_options
    ):
        return orig_fwd(self, x, timestep, context, yue2_chunks,
                        transformer_options=transformer_options, **kwargs)

    batch, channels, frames = x.shape
    if frames != yue2_chunks[-1][1]:
        raise ValueError("YuE2 latent duration must match the seconds output of YuE2 Text Encode.")
    kv_size = 2 * cfg.num_key_value_heads * cfg.head_dim
    if context.shape[-1] != cfg.num_hidden_layers * kv_size:
        raise ValueError(
            f"YuE2 conditioning holds {context.shape[-1] // kv_size} layers, the diffusion model {cfg.num_hidden_layers}: "
            "load the text encoder and the diffusion model from the same checkpoint."
        )

    H = cfg.hidden_size
    Hq = cfg.num_attention_heads
    Hkv = cfg.num_key_value_heads
    D = cfg.head_dim
    gqa = Hq // Hkv
    eps = cfg.rms_norm_eps
    L = cfg.num_hidden_layers
    use_flash = flash_d128 is not None and D == 128

    with contextlib.ExitStack() as stack:
        pinned_layers = _pin_transformer_layers(stack, self.model.layers, device, F16)
        if pinned_layers is None:
            return orig_fwd(self, x, timestep, context, yue2_chunks,
                            transformer_options=transformer_options, **kwargs)

        time = self.time_embedder(timestep.to(F16), F16)[:, None]
        output = torch.empty_like(x)
        scale = D ** -0.5

        # Cache per-chunk contiguous BSND prefix K/V (already expanded to Hq if using h3attn)
        # across the 48 sampling steps, keyed by id(context) with a weakref.finalize cleanup
        # so it is freed from VRAM immediately when KSampler drops `context`.
        prefix_cache = getattr(self, "_v100_dit_prefix_cache", None)
        if prefix_cache is None:
            prefix_cache = {}
            self._v100_dit_prefix_cache = prefix_cache
        cid = id(context)
        ctx_key = (context.data_ptr(), tuple(context.shape), batch, yue2_chunks, use_flash, device)
        cached_entry = prefix_cache.get(cid)
        if cached_entry is not None and cached_entry[0] == ctx_key and cached_entry[1]() is context:
            chunk_cache = cached_entry[2]
        else:
            chunk_cache = []
            ctx_b = context if context.shape[0] == batch else context.expand(batch, -1, -1)
            for start, end, kv_start, kv_end in yue2_chunks:
                ar_len = kv_end - kv_start
                length = end - start + 2
                # [B, ar_len, L, 2, Hkv, D] -> [L, 2, B, ar_len, Hkv, D] contiguous BSND
                pref = ctx_b[:, kv_start:kv_end].to(device=device, dtype=F16).reshape(
                    batch, ar_len, L, 2, Hkv, D
                ).permute(2, 3, 0, 1, 4, 5).contiguous()
                if use_flash and gqa > 1:
                    # Expand 8 -> 16 heads once across all 48 steps (~350 MB at 45s)
                    pref = pref.repeat_interleave(gqa, dim=4).contiguous()
                cos, sin = _rope_cos_sin(torch.arange(ar_len, ar_len + length, device=device), D, cfg.rope_theta, device)
                chunk_cache.append((pref, cos, sin))
            prefix_cache[cid] = (ctx_key, weakref.ref(context), chunk_cache)
            weakref.finalize(context, prefix_cache.pop, cid, None)

        for (start, end, kv_start, kv_end), (pref, cos, sin) in zip(yue2_chunks, chunk_cache):
            comfy.model_management.throw_exception_if_processing_interrupted()
            ar_len = kv_end - kv_start
            length = end - start + 2
            total_kv = ar_len + length

            state = F.pad(x[..., start:end].transpose(1, 2), (0, 0, 1, 1))
            state = self.vae2llm(state) + time + self.latent_pos_embed(length, x)[None]

            out_heads = Hq if use_flash else Hkv
            q_buf = torch.empty((batch, length, Hq, D), device=device, dtype=F16)
            k_full = torch.empty((batch, total_kv, out_heads, D), device=device, dtype=F16)
            v_full = torch.empty((batch, total_kv, out_heads, D), device=device, dtype=F16)
            k_tail = k_full[:, ar_len:]
            v_tail = v_full[:, ar_len:]
            act_buf = torch.empty((batch, length, cfg.intermediate_size), device=device, dtype=F16)

            for i in range(L):
                in_n, w_qkv, qn, kn, w_o, post_n, w_gu, w_d = pinned_layers[i]
                h = F.rms_norm(state, (H,), in_n, eps)
                qkv = F.linear(h, w_qkv)
                k_full[:, :ar_len].copy_(pref[i, 0])
                v_full[:, :ar_len].copy_(pref[i, 1])
                _qknorm_rope_seq_kernel[(batch * length, Hq + Hkv)](
                    qkv, qn, kn, cos, sin, q_buf, k_tail, v_tail,
                    qkv.stride(0), qkv.stride(1),
                    q_buf.stride(0), q_buf.stride(1), q_buf.stride(2),
                    k_tail.stride(0), k_tail.stride(1), k_tail.stride(2),
                    v_tail.stride(0), v_tail.stride(1), v_tail.stride(2),
                    cos.stride(0),
                    length,
                    EPS=eps, NUM_Q_HEADS=Hq, NUM_KV_HEADS=Hkv,
                    GQA_EXPAND=(gqa if use_flash else 1),
                    HEAD_DIM=D, HALF_D=D // 2, num_warps=4,
                )
                if use_flash:
                    attn_out = flash_d128.forward(q_buf, k_full, v_full, scale, 0, 128)
                else:
                    attn_out = F.scaled_dot_product_attention(
                        q_buf.transpose(1, 2), k_full.transpose(1, 2), v_full.transpose(1, 2),
                        enable_gqa=(Hq != Hkv),
                    ).transpose(1, 2)
                state = state + F.linear(attn_out.reshape(batch, length, H), w_o)
                h = F.rms_norm(state, (H,), post_n, eps)
                gu = F.linear(h, w_gu)
                _swiglu_fp16(gu, act_buf)
                state = state + F.linear(act_buf, w_d)

            output[..., start:end] = self.llm2vae(self.model.norm(state))[:, 1:-1].transpose(1, 2)

        if check_fn is not None:
            check_fn("YuE2 DiT", output)
        return output


# ---------------------------------------------------------------------------
# Entrypoint called by v100_fp16._patch_yue2()
# ---------------------------------------------------------------------------

def install(flash_d128=None, check_fn=None, enable_dit=True):
    import comfy.text_encoders.yue2 as YUE2_TE

    orig_gen = YUE2_TE.YuE2TEModel._generate
    orig_cond = YUE2_TE.YuE2TEModel._acoustic_conditioning

    def _fast_gen_wrapper(self, prefix, seed, max_tokens, phase, dtype,
                          negative=None, cfg_scale=1.0, legacy_off=False, **sampling):
        if dtype == F32:
            dtype = F16
        return _generate_fast(
            self, orig_gen, prefix, seed, max_tokens, phase, dtype,
            negative=negative, cfg_scale=cfg_scale, legacy_off=legacy_off,
            check_fn=check_fn, **sampling,
        )

    def _fast_cond_wrapper(self, prefix, tokens, dtype):
        if dtype == F32:
            dtype = F16
        cached = getattr(self, "_v100_cached_acoustic", None)
        if cached is not None:
            self._v100_cached_acoustic = None
            c_pref, c_toks, c_dtype, cond, chunks = cached
            if c_dtype == dtype and c_pref == tuple(prefix) and c_toks == tuple(tokens):
                if check_fn is not None:
                    check_fn("YuE2 acoustic_conditioning (reused KV)", cond)
                return cond, chunks
        out, chunks = orig_cond(self, prefix, tokens, dtype)
        if check_fn is not None:
            check_fn("YuE2 acoustic_conditioning", out)
        return out, chunks

    YUE2_TE.YuE2TEModel._generate = _fast_gen_wrapper
    YUE2_TE.YuE2TEModel._acoustic_conditioning = _fast_cond_wrapper

    dit_msg = "stock DiT"
    if enable_dit:
        import comfy.ldm.yue2.model as YUE2_M
        orig_dit_fwd = YUE2_M.YuE2.forward

        def _fast_dit_wrapper(self, x, timestep, context, yue2_chunks, transformer_options={}, **kwargs):
            return _dit_forward_fast(
                self, orig_dit_fwd, flash_d128, x, timestep, context, yue2_chunks,
                transformer_options=transformer_options, check_fn=check_fn, **kwargs,
            )

        YUE2_M.YuE2.forward = _fast_dit_wrapper
        dit_msg = ("fast DiT (FlashAttention-V100 D128 + fused RoPE/SwiGLU + prefix cache)"
                   if flash_d128 is not None else "fast DiT (SDPA + fused RoPE/SwiGLU + prefix cache)")

    logging.info(f"[v100_fp16] YuE2 fast path enabled: CUDA-graphed fp16 AR LM (Triton Flash-Decode + sliced lm_head + KV reuse) + {dit_msg}")
