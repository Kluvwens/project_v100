"""Fast Volta (sm_70) FP16 inference paths for FP8 dequantization and Ideogram 4 / 4.6 DiT.

1. Single-pass Triton bit-math FP8 E4M3FN -> FP16/FP32 dequantization (`V100_FP8_TRITON=0` disables):
   comfy_kitchen disables its CUDA backend on PyTorch <cu130, and its built-in Triton kernel uses
   `tl.float8e4nv`, which fails to compile on sm_70. Decoding the raw `uint8` bytes via IEEE E4M3FN
   bit arithmetic + per-tensor scale in one Triton pass runs at ~782 GB/s (~3.6x faster than eager
   fp8->fp16*scale, ~6.6x faster than fp8->fp32*scale->fp16), bit-exact across all 256 byte values
   (including subnormals and NaN) to `(x.float() * scale.float()).to(out_dtype)` (matching NVIDIA's
   official CUDA/Triton comfy_kitchen kernels). Applies to every `fp8_scaled` model in ComfyUI.

2. Fused Ideogram 4 / 4.6 DiT path (`V100_IDEOGRAM_FAST=0` disables):
   - In-place fused QK-RMSNorm + split-half RoPE directly on packed `qkv` (using cached fp32 cos/sin
     tables instead of 4x larger 2x2 rotation matrices; zero q/k copy allocations).
   - Fused `attention_norm1(x) * scale_msa`.
   - Fused `x = x + gate_msa * attention_norm2(attn_out)` + `h_mlp = ffn_norm1(x) * scale_mlp`.
   - In-place fused `clamp_fp16(silu(x1) * x3)` SwiGLU.
   - In-place fused `x = x + gate_mlp * ffn_norm2(ff_out)`.
   - In-place 2-row slice adds for image/reference indicators (avoids 300 MB temp tensors at 4 MP).
   - Cross-step caching of `llm_cond_proj(llm_cond_norm(context))`, `ref_latent_proj(ref_tokens)`,
     and `(cos, sin)` across sampling steps (cleaned up via `weakref.finalize` when conditioning drops).
   - Respects `V100_IDEOGRAM_FLASH=0`, DynamicVRAM offloading, LoRAs, and EasyCache / model wrappers.
"""

import logging
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import comfy.model_management
import comfy.model_prefetch
import comfy.ops

F16, F32 = torch.float16, torch.float32


# ---------------------------------------------------------------------------
# 1. Single-pass sm_70 Triton FP8 E4M3FN dequantization (global for fp8_scaled)
# ---------------------------------------------------------------------------

@triton.jit
def _dequant_fp8_e4m3fn_kernel(
    X_u8,
    SCALE,
    OUT,
    N,
    OUT_F16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    b = tl.load(X_u8 + offs, mask=mask, other=0).to(tl.uint32)
    sign = (b >> 7) << 31
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    # IEEE E4M3FN: bias 7 -> FP32 bias 127 (+120); 3 mantissa bits -> 23 (+20)
    f32_bits_norm = sign | ((exp + 120) << 23) | (mant << 20)
    val_norm = f32_bits_norm.to(tl.float32, bitcast=True)
    # Subnormals (exp == 0): (-1)^s * mant * 2^-9
    sign_f = tl.where((b & 0x80) != 0, -1.0, 1.0)
    val_sub = sign_f * mant.to(tl.float32) * (1.0 / 512.0)
    is_nan = (exp == 15) & (mant == 7)
    val = tl.where(exp == 0, val_sub, val_norm)
    val = tl.where(is_nan, float("nan"), val)
    s = tl.load(SCALE).to(tl.float32)
    res = val * s
    if OUT_F16:
        tl.store(OUT + offs, res.to(tl.float16), mask=mask)
    else:
        tl.store(OUT + offs, res, mask=mask)


def install_fp8_triton():
    """Patch TensorCoreFP8Layout.dequantize to use our single-pass sm_70 Triton kernel."""
    import comfy_kitchen.tensor.fp8 as ck_fp8

    orig_dequant = ck_fp8.TensorCoreFP8Layout.dequantize.__func__

    @classmethod
    def _triton_dequantize(cls, qdata, params):
        out_dtype = params.orig_dtype
        scale = params.scale
        if (
            qdata.dtype == torch.float8_e4m3fn
            and out_dtype in (F16, F32)
            and qdata.is_cuda
            and qdata.is_contiguous()
            and qdata.numel() > 0
            and isinstance(scale, torch.Tensor)
            and scale.is_cuda
            and scale.numel() == 1
        ):
            n = qdata.numel()
            out = torch.empty(qdata.shape, dtype=out_dtype, device=qdata.device)
            _dequant_fp8_e4m3fn_kernel[(triton.cdiv(n, 2048),)](
                qdata.view(torch.uint8).reshape(-1),
                scale.reshape(1),
                out.reshape(-1),
                n,
                OUT_F16=(out_dtype == F16),
                BLOCK=2048,
                num_warps=8,
            )
            return out
        return orig_dequant(cls, qdata, params)

    ck_fp8.TensorCoreFP8Layout.dequantize = _triton_dequantize
    logging.info("[v100_fp16] FP8 dequant: sm_70 single-pass Triton bit-math kernel (V100_FP8_TRITON=0 for eager)")


# ---------------------------------------------------------------------------
# 2. Fused Triton kernels for Ideogram 4 / 4.6 DiT
# ---------------------------------------------------------------------------

@triton.jit
def _qk_rms_rope_inplace_kernel(
    QKV, QN, KN, COS, SIN,
    stride_b, stride_s, stride_3, stride_h,
    stride_cs_s,
    S_LEN,
    EPS_Q: tl.constexpr,
    EPS_K: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
):
    bs = tl.program_id(0)
    idx = tl.program_id(1)  # 0 .. 2*NUM_HEADS - 1
    b = bs // S_LEN
    s = bs % S_LEN
    is_k = idx >= NUM_HEADS
    h = tl.where(is_k, idx - NUM_HEADS, idx)
    q_or_k = tl.where(is_k, 1, 0)

    offs = tl.arange(0, HALF_D)
    base = QKV + b * stride_b + s * stride_s + q_or_k * stride_3 + h * stride_h
    x1 = tl.load(base + offs).to(tl.float32)
    x2 = tl.load(base + HALF_D + offs).to(tl.float32)
    var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / HEAD_DIM
    eps = tl.where(is_k, EPS_K, EPS_Q)
    inv = tl.rsqrt(var + eps)
    w_ptr = tl.where(is_k, KN, QN)
    w1 = tl.load(w_ptr + offs).to(tl.float32)
    w2 = tl.load(w_ptr + HALF_D + offs).to(tl.float32)
    # Match upstream RMSNorm fp16 materialization before RoPE
    n1 = (x1 * inv * w1).to(tl.float16).to(tl.float32)
    n2 = (x2 * inv * w2).to(tl.float16).to(tl.float32)
    cos = tl.load(COS + s * stride_cs_s + offs).to(tl.float32)
    sin = tl.load(SIN + s * stride_cs_s + offs).to(tl.float32)
    r1 = (n1 * cos - n2 * sin).to(tl.float16)
    r2 = (n2 * cos + n1 * sin).to(tl.float16)
    tl.store(base + offs, r1)
    tl.store(base + HALF_D + offs, r2)


@triton.jit
def _rms_norm_scale_kernel(
    X, W, SCALE, OUT,
    stride_x_row, stride_out_row,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = X + row * stride_x_row
    o_row = OUT + row * stride_out_row
    ss = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, H, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        m = cols < H
        v = tl.load(x_row + cols, mask=m, other=0.0).to(tl.float32)
        ss += v * v
    inv = tl.rsqrt(tl.sum(ss, axis=0) / H + EPS)
    for off in range(0, H, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        m = cols < H
        v = tl.load(x_row + cols, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
        sc = tl.load(SCALE + cols, mask=m, other=0.0).to(tl.float32)
        y = (v * inv * w).to(tl.float16).to(tl.float32) * sc
        tl.store(o_row + cols, y.to(tl.float16), mask=m)


@triton.jit
def _rms_gated_res_and_norm_scale_kernel(
    X, Y, W2, GATE, W1, SCALE, X_OUT, H_OUT,
    stride_x, stride_y, stride_xo, stride_ho,
    H: tl.constexpr,
    EPS2: tl.constexpr,
    EPS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    xr = X + row * stride_x
    yr = Y + row * stride_y
    xor_ = X_OUT + row * stride_xo
    hor = H_OUT + row * stride_ho
    # Pass 1: RMS of y (attention_norm2)
    ss_y = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, H, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        m = cols < H
        yv = tl.load(yr + cols, mask=m, other=0.0).to(tl.float32)
        ss_y += yv * yv
    inv_y = tl.rsqrt(tl.sum(ss_y, axis=0) / H + EPS2)
    # Pass 2: x_new = x + gate * norm2(y), store x_new, accumulate RMS of x_new (ffn_norm1)
    ss_x = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, H, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        m = cols < H
        xv = tl.load(xr + cols, mask=m, other=0.0).to(tl.float32)
        yv = tl.load(yr + cols, mask=m, other=0.0).to(tl.float32)
        w2 = tl.load(W2 + cols, mask=m, other=0.0).to(tl.float32)
        g = tl.load(GATE + cols, mask=m, other=0.0).to(tl.float32)
        ny = (yv * inv_y * w2).to(tl.float16).to(tl.float32)
        xn = (xv + (g * ny).to(tl.float16).to(tl.float32)).to(tl.float16)
        tl.store(xor_ + cols, xn, mask=m)
        xnf = xn.to(tl.float32)
        ss_x += xnf * xnf
    inv_x = tl.rsqrt(tl.sum(ss_x, axis=0) / H + EPS1)
    # Pass 3: h_mlp = norm1(x_new) * scale_mlp
    for off in range(0, H, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        m = cols < H
        xnf = tl.load(xor_ + cols, mask=m, other=0.0).to(tl.float32)
        w1 = tl.load(W1 + cols, mask=m, other=0.0).to(tl.float32)
        sc = tl.load(SCALE + cols, mask=m, other=0.0).to(tl.float32)
        h = (xnf * inv_x * w1).to(tl.float16).to(tl.float32) * sc
        tl.store(hor + cols, h.to(tl.float16), mask=m)


@triton.jit
def _rms_gated_res_kernel(
    X, Y, W2, GATE, X_OUT,
    stride_x, stride_y, stride_xo,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    xr = X + row * stride_x
    yr = Y + row * stride_y
    xor_ = X_OUT + row * stride_xo
    ss_y = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, H, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        m = cols < H
        yv = tl.load(yr + cols, mask=m, other=0.0).to(tl.float32)
        ss_y += yv * yv
    inv_y = tl.rsqrt(tl.sum(ss_y, axis=0) / H + EPS)
    for off in range(0, H, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        m = cols < H
        xv = tl.load(xr + cols, mask=m, other=0.0).to(tl.float32)
        yv = tl.load(yr + cols, mask=m, other=0.0).to(tl.float32)
        w2 = tl.load(W2 + cols, mask=m, other=0.0).to(tl.float32)
        g = tl.load(GATE + cols, mask=m, other=0.0).to(tl.float32)
        ny = (yv * inv_y * w2).to(tl.float16).to(tl.float32)
        xn = (xv + (g * ny).to(tl.float16).to(tl.float32)).to(tl.float16)
        tl.store(xor_ + cols, xn, mask=m)


@triton.jit
def _swiglu_clamp_kernel(X1, X3, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    g = tl.load(X1 + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(X3 + offs, mask=mask, other=0.0).to(tl.float32)
    y = g * tl.sigmoid(g) * u
    y = tl.maximum(tl.minimum(y, 65504.0), -65504.0)
    tl.store(OUT + offs, y.to(tl.float16), mask=mask)


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


def _module_weight_key(mod):
    w = getattr(mod, "weight", None)
    wf = getattr(mod, "weight_function", ())
    return (w.data_ptr() if w is not None else 0, len(wf) if wf else 0)


def install_ideogram_fast(flash_d256=None, check_fn=None):
    """Install fused Triton block kernels + cross-step conditioning/RoPE cache on Ideogram 4 / 4.6."""
    import comfy.ldm.ideogram4.model as IDEO

    orig_block_fwd = IDEO.Ideogram4TransformerBlock.forward
    orig_model_fwd = IDEO.Ideogram4Transformer2DModel._forward

    def fast_block_forward(self, x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
        # Fast path only when called from our _forward with tuple (cos, sin), B=1, fp16, CUDA, no mask
        if (
            not isinstance(freqs_cis, tuple)
            or len(freqs_cis) != 2
            or x.dtype != F16
            or not x.is_cuda
            or x.shape[0] != 1
            or attn_mask is not None
            or comfy.model_management.in_training
            or not _is_pow2(self.attention.head_dim)
        ):
            return orig_block_fwd(self, x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)

        B, S, H = x.shape
        rows = B * S
        mod = self.adaln_modulation(adaln_input)
        scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
        gate_msa = torch.tanh(gate_msa).reshape(-1).contiguous()
        gate_mlp = torch.tanh(gate_mlp).reshape(-1).contiguous()
        scale_msa = (1.0 + scale_msa).reshape(-1).contiguous()
        scale_mlp = (1.0 + scale_mlp).reshape(-1).contiguous()

        # 1. h = attention_norm1(x) * scale_msa
        w_an1, _, st_an1 = comfy.ops.cast_bias_weight(self.attention_norm1, x, offloadable=True)
        h = torch.empty_like(x)
        _rms_norm_scale_kernel[(rows,)](
            x.reshape(rows, H), w_an1, scale_msa, h.reshape(rows, H),
            H, H, H=H, EPS=self.attention_norm1.eps, BLOCK=1024, num_warps=4,
        )
        comfy.ops.uncast_bias_weight(self.attention_norm1, w_an1, None, st_an1)

        # 2. Attention: qkv -> in-place QK RMSNorm + split-half RoPE -> FlashV100 D256 (or SDPA) -> o
        attn = self.attention
        qkv = attn.qkv(h).view(B, S, 3, attn.num_heads, attn.head_dim)
        del h
        cos, sin = freqs_cis
        qw, _, st_q = comfy.ops.cast_bias_weight(attn.norm_q, qkv, offloadable=True)
        kw, _, st_k = comfy.ops.cast_bias_weight(attn.norm_k, qkv, offloadable=True)
        _qk_rms_rope_inplace_kernel[(rows, 2 * attn.num_heads)](
            qkv, qw, kw, cos, sin,
            qkv.stride(0), qkv.stride(1), qkv.stride(2), qkv.stride(3),
            cos.stride(0), S,
            EPS_Q=attn.norm_q.eps, EPS_K=attn.norm_k.eps,
            NUM_HEADS=attn.num_heads, HEAD_DIM=attn.head_dim, HALF_D=attn.head_dim // 2,
            num_warps=4,
        )
        comfy.ops.uncast_bias_weight(attn.norm_q, qw, None, st_q)
        comfy.ops.uncast_bias_weight(attn.norm_k, kw, None, st_k)
        q, k, v = qkv.unbind(dim=2)

        use_flash = (
            flash_d256 is not None
            and attn.head_dim == 256
            and "optimized_attention_override" not in (transformer_options or {})
            and not (transformer_options or {}).get("torus")  # seamless tiling needs ComfyUI's attention wrapper
            and getattr(attn.comfy_attention, "function", None) is None
        )
        if use_flash:
            attn_out = flash_d256.forward(q, k, v, 256 ** -0.5, 0, 64).view(B, S, H)
        else:
            qc = IDEO.AttentionTensorContainer(q.transpose(1, 2))
            kc = IDEO.AttentionTensorContainer(k.transpose(1, 2))
            vc = IDEO.AttentionTensorContainer(v.transpose(1, 2))
            attn_out = IDEO.optimized_attention_masked(
                qc, kc, vc, attn.num_heads, None, skip_reshape=True,
                preferred_attention=attn.comfy_attention, transformer_options=transformer_options,
            )
        del qkv, q, k, v
        attn_out = attn.o(attn_out)

        # 3. Fused: x = x + gate_msa * attention_norm2(attn_out) AND h_mlp = ffn_norm1(x) * scale_mlp
        w_an2, _, st_an2 = comfy.ops.cast_bias_weight(self.attention_norm2, x, offloadable=True)
        w_fn1, _, st_fn1 = comfy.ops.cast_bias_weight(self.ffn_norm1, x, offloadable=True)
        h_mlp = torch.empty_like(x)
        _rms_gated_res_and_norm_scale_kernel[(rows,)](
            x.reshape(rows, H), attn_out.reshape(rows, H), w_an2, gate_msa, w_fn1, scale_mlp,
            x.reshape(rows, H), h_mlp.reshape(rows, H),
            H, H, H, H, H=H, EPS2=self.attention_norm2.eps, EPS1=self.ffn_norm1.eps,
            BLOCK=1024, num_warps=4,
        )
        comfy.ops.uncast_bias_weight(self.attention_norm2, w_an2, None, st_an2)
        comfy.ops.uncast_bias_weight(self.ffn_norm1, w_fn1, None, st_fn1)
        del attn_out

        # 4. FeedForward: w1(h_mlp), w3(h_mlp), in-place fused swiglu_clamp, w2
        ff = self.feed_forward
        x1 = ff.w1(h_mlp)
        x3 = ff.w3(h_mlp)
        del h_mlp
        n_ff = x1.numel()
        _swiglu_clamp_kernel[(triton.cdiv(n_ff, 1024),)](
            x1.reshape(-1), x3.reshape(-1), x1.reshape(-1), n_ff, BLOCK=1024, num_warps=4,
        )
        del x3
        ff_out = ff.w2(x1)
        del x1

        # 5. In-place fused: x = x + gate_mlp * ffn_norm2(ff_out)
        w_fn2, _, st_fn2 = comfy.ops.cast_bias_weight(self.ffn_norm2, x, offloadable=True)
        _rms_gated_res_kernel[(rows,)](
            x.reshape(rows, H), ff_out.reshape(rows, H), w_fn2, gate_mlp, x.reshape(rows, H),
            H, H, H, H=H, EPS=self.ffn_norm2.eps, BLOCK=1024, num_warps=4,
        )
        comfy.ops.uncast_bias_weight(self.ffn_norm2, w_fn2, None, st_fn2)
        if check_fn is not None:
            check_fn(f"Ideogram4 block {transformer_options.get('block_index', id(self) % 100000)}", x)
        return x

    def fast_model_forward(self, x, timesteps, context=None, attention_mask=None, transformer_options={},
                           ref_latents=None, **kwargs):
        if (
            x.dtype != F16
            or not x.is_cuda
            or x.shape[0] != 1
            or attention_mask is not None
            or comfy.model_management.in_training
            or not _is_pow2(self.head_dim)
            or (transformer_options or {}).get("seamless_tiling")  # stock forward builds the torus layout
        ):
            return orig_model_fwd(
                self, x, timesteps, context=context, attention_mask=attention_mask,
                transformer_options=transformer_options, ref_latents=ref_latents, **kwargs,
            )

        gh, gw = x.shape[-2:]
        device = x.device
        timesteps = 1.0 - timesteps
        if not ref_latents or self.ref_latent_proj is None:
            ref_latents = None

        # Cross-step cache for conditioning projections (llm_cond_proj + ref_latent_proj) and RoPE (cos, sin).
        # Keyed on raw context + ref_latents tensors (same objects across all 12 steps, including edits),
        # plus module weight pointers/patch counts so a LoRA or reload never reads stale projections.
        ctx_key = (id(context), context.data_ptr(), tuple(context.shape)) if context is not None else None
        refs_key = tuple((id(r), r.data_ptr(), tuple(r.shape)) for r in ref_latents) if ref_latents is not None else None
        w_key = (
            _module_weight_key(self.llm_cond_proj),
            _module_weight_key(self.llm_cond_norm),
            _module_weight_key(self.ref_latent_proj) if self.ref_latent_proj is not None else (0, 0),
        )
        # Skip caching cond_part if any conditioning projection has active LoRA weight_function patches
        can_cache_cond = all(k[1] == 0 for k in w_key)
        cache_key = (ctx_key, refs_key, w_key, gh, gw, device, x.dtype)

        cache_box = getattr(self, "_v100_ideo_cache", None)
        hit = False
        if can_cache_cond and cache_box is not None and cache_box["key"] == cache_key:
            ctx_ok = (context is None) or (cache_box["ctx_ref"]() is context)
            refs_ok = (ref_latents is None) or all(wr() is r for wr, r in zip(cache_box["ref_refs"], ref_latents))
            if ctx_ok and refs_ok:
                cond_part, L_text, L_cond, cos, sin = cache_box["val"]
                hit = True

        if not hit:
            positions = []
            parts = []
            L_text = 0
            if context is not None:
                ctx_in = context[:, :-IDEO.ASSISTANT_PROMPT_TOKENS] if ref_latents is not None else context
                L_text = ctx_in.shape[1]
                positions.append(torch.arange(L_text, device=device).view(-1, 1).expand(L_text, 3))
                parts.append(self.llm_cond_proj(self.llm_cond_norm(ctx_in)))

            if ref_latents is not None:
                ref_tok_list = []
                start = L_text
                for ref in ref_latents:
                    tokens, rh, rw = self._ref_to_tokens(ref)
                    ref_tok_list.append(tokens)
                    positions.append(self._grid_position_ids(rh, rw, start, device))
                    start += max(rh, rw) + 1
                ref_tokens = torch.cat(ref_tok_list, dim=1)
                parts.append(self.ref_latent_proj(ref_tokens))
                del ref_tok_list, ref_tokens

            cond_part = torch.cat(parts, dim=1) if parts else None
            del parts
            L_cond = cond_part.shape[1] if cond_part is not None else 0
            positions.append(self._grid_position_ids(gh, gw, IDEO.IMAGE_POSITION_OFFSET, device))
            position_ids = torch.cat(positions)
            del positions

            cos_full, sin_half, _ = IDEO.precompute_freqs_cis(
                self.head_dim, position_ids.transpose(0, 1), self.rope_theta,
                rope_dims=self.mrope_section, interleaved_mrope=True, device=device,
            )
            half_dim = sin_half.shape[-1]
            cos = cos_full[0, :, :half_dim].contiguous()
            sin = sin_half[0].contiguous()
            del position_ids, cos_full, sin_half

            if can_cache_cond:
                entry = {
                    "key": cache_key,
                    "generation": object(),
                    "ctx_ref": weakref.ref(context) if context is not None else None,
                    "ref_refs": [weakref.ref(r) for r in ref_latents] if ref_latents is not None else [],
                    "val": (cond_part, L_text, L_cond, cos, sin),
                }
                self._v100_ideo_cache = entry
                anchor = context if context is not None else (ref_latents[0] if ref_latents is not None else None)
                if anchor is not None:
                    self_ref = weakref.ref(self)

                    def _clear_cache(sr=self_ref, expected=entry["generation"]):
                        m = sr()
                        # The finalizer must not keep an evicted entry's tensors alive.
                        current = getattr(m, "_v100_ideo_cache", None)
                        if current is not None and current["generation"] is expected:
                            m._v100_ideo_cache = None

                    weakref.finalize(anchor, _clear_cache)

        img_tokens = self._img_to_tokens(x)
        t_cond = self.t_embedding(timesteps, dtype=img_tokens.dtype)
        if timesteps.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond))

        img_h = self.input_proj(img_tokens)
        del img_tokens
        h = torch.cat([cond_part, img_h], dim=1) if cond_part is not None else img_h
        del img_h

        # In-place 2-row slice adds for image/reference indicators (saves ~300 MB temp VRAM at 4 MP)
        idx01 = torch.tensor([0, 1], dtype=torch.long, device=device)
        w_img = self.embed_image_indicator(idx01, out_dtype=h.dtype)
        if L_cond > 0:
            h[:, :L_cond].add_(w_img[0])
        h[:, L_cond:].add_(w_img[1])

        if self.reference_latent_indicator is not None:
            w_ref = self.reference_latent_indicator(idx01, out_dtype=h.dtype)
            if L_text > 0:
                h[:, :L_text].add_(w_ref[0])
            if L_cond > L_text:
                h[:, L_text:L_cond].add_(w_ref[1])
            h[:, L_cond:].add_(w_ref[0])

        transformer_options = transformer_options if transformer_options is not None else {}
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.layers), device, transformer_options)
        freqs_cs = (cos, sin)
        for i, layer in enumerate(self.layers):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, layer, h.dtype)
            transformer_options["block_index"] = i
            h = layer(h, None, freqs_cs, adaln_input, transformer_options=transformer_options)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None)

        out = self.final_layer(h[:, L_cond:], adaln_input)
        del h
        return -self._tokens_to_img(out, gh, gw)

    IDEO.Ideogram4TransformerBlock.forward = fast_block_forward
    IDEO.Ideogram4Transformer2DModel._forward = fast_model_forward
    attn_desc = "FlashAttention-V100 D256" if flash_d256 is not None else "SDPA"
    logging.info(f"[v100_fp16] Ideogram 4/4.6 fast path enabled: {attn_desc} + fused RoPE/norms/SwiGLU + step cache "
                 "(V100_IDEOGRAM_FAST=0 for stock blocks)")
