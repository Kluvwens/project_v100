# ComfyUI startup patch for Volta (V100, sm_70).
#
# Some models (e.g. MiniMax H3) declare supported_inference_dtypes = [bf16, fp32]. A V100 has no
# native bf16, so ComfyUI falls back to fp32 compute, which skips the tensor cores (~14 vs ~90+
# TFLOPS). This adds fp16 to those models' lists so quantized checkpoints compute in fp16.
# Only applied when the GPU is older than Ampere; remove this folder to undo.
#
# Plain fp16 makes H3 produce NaNs: its residual stream, text projection and SwiGLU products
# exceed fp16's range. The H3 patch below follows 1Cat-vLLM's SM70 recipe
# (vllm/model_executor/models/minimax_h3): only the attention/MLP GEMMs run in fp16, on inputs
# scaled per row by a power of two; residuals, AdaLN, text conditioning and SwiGLU stay fp32.
#   V100_H3_FP32_ISLANDS=0  skip the H3 patch (plain fp16, NaNs)
#   V100_FP16_DEBUG=1       log the first H3 block whose output goes non-finite (syncs per block)
#   V100_PROFILE=N          torch-profile the Nth H3 forward, table to ~/h3-profile.txt
#   V100_H3_FLASH=0         use PyTorch SDPA instead of 1Cat's FlashAttention-V100 kernel
#                           (built by setup/h3attn/build.py into ~/h3attn/build)
#   V100_COMPILE=0          eager PyTorch for the GEMM input scaling, fp32 restore + overflow check and
#                           SwiGLU instead of torch.compile-fused kernels
#   V100_H3_FLASH_SO=path   load this build of the attention kernel instead of ~/h3attn/build (for A/B tests of
#                           setup/h3attn/tune builds without touching the installed one)
#   V100_IDEOGRAM_FLASH=0   Ideogram 4/4.6 attention on PyTorch SDPA instead of the D256 FlashAttention-V100 build
#                           (setup/h3attn/build.py d256 -> ~/h3attn/build-d256); V100_IDEOGRAM_FLASH_SO=path loads
#                           another build of it
#   V100_IDEOGRAM_FAST=0    disable Ideogram 4/4.6 fused Triton block kernels + cross-step cache (keeps D256 FlashAttn)
#   V100_FP8_TRITON=0       disable sm_70 single-pass Triton FP8 E4M3FN dequantization (falls back to eager)
#   V100_ATTN_DUMP=dir      save q/k/v of a few H3 self-attention calls to dir/attn_NNNN.pt (real tensors for
#                           setup/h3attn/tune/bench_tune.py). V100_ATTN_DUMP_CALLS=0,12,... picks which calls,
#                           counted over the kernel's calls since startup (50 per sampling step)
#   V100_YUE2_FP16=0        disable all YuE2 fp16 patches (falls back to upstream fp32)
#   V100_YUE2_FAST=0        disable YuE2 fast CUDA-graph AR LM + DiT path (keeps plain fp16 patch)
#   V100_YUE2_DIT_FAST=0    disable only the YuE2 DiT fast path (h3attn + fused RoPE/SwiGLU + prefix cache)
# Ideogram 4/4.6 need no fp32 islands: plain fp16 matched a true fp32 run at 42.4 dB PSNR (2026-12-09)
import contextlib
import glob
import importlib.util
import logging
import os
import time

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.quant_ops
import comfy.supported_models as supported_models

# MiniMaxH3Image (ComfyUI >= v0.45) subclasses MiniMaxH3 and its model reuses the same blocks, so the H3 patch
# covers it; listed so it keeps fp16 if it ever gets its own dtype list
YUE2_FP16 = os.environ.get("V100_YUE2_FP16", "1") != "0"
# Ideogram46 subclasses Ideogram4 (both [bf16, fp32] upstream); listed separately in case it gets its own list
PATCH_MODELS = (["MiniMaxH3", "MiniMaxH3Image", "MOSSImage", "QwenImage21", "Ideogram4", "Ideogram46"]
                + (["YuE2"] if YUE2_FP16 else []))
F16, F32 = torch.float16, torch.float32
MLP_CHUNK_ROWS = 8192  # bounds the fp32 SwiGLU temporaries (~0.5 GB per half at H3's ffn width)
DEBUG = os.environ.get("V100_FP16_DEBUG") == "1"
PROFILE_CALL = int(os.environ.get("V100_PROFILE", "0"))
COMPILE = os.environ.get("V100_COMPILE", "1") != "0"
# start-comfy.sh sets TORCHINDUCTOR_COMPILE_THREADS=1 so compiling doesn't leave a resident 12-worker pool;
# ComfyUI has imported inductor's config before this node loads, so it can't be set from here


def _rf(name):
    return torch.profiler.record_function(name) if PROFILE_CALL else contextlib.nullcontext()


def _load_flash_v100(switch="V100_H3_FLASH", override_env="V100_H3_FLASH_SO",
                     pattern="~/h3attn/build/h3_flash_v100*.so", user="H3"):
    # non-causal MHA, fp16 BSND tensors, fp32 softmax/accumulation; D128 build ~2x SDPA at H3's 30k tokens,
    # D256 build (~/h3attn/build-d256, for Ideogram 4.6) 2.1-2.2x SDPA
    if os.environ.get(switch, "1") == "0":
        return None
    override = os.environ.get(override_env)
    paths = [os.path.expanduser(override)] if override else glob.glob(os.path.expanduser(pattern))
    if not paths or not os.path.exists(paths[0]):
        logging.info(f"[v100_fp16] FlashAttention-V100 extension not built ({pattern}); {user} uses SDPA")
        return None
    try:
        # the module name has to match the file's PyInit_<name> symbol
        spec = importlib.util.spec_from_file_location(os.path.basename(paths[0]).split(".")[0], paths[0])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if override:
            logging.info(f"[v100_fp16] {user} attention kernel override: {paths[0]}")
        return module
    except (ImportError, OSError) as e:
        logging.warning(f"[v100_fp16] FlashAttention-V100 extension failed to load ({e}); {user} uses SDPA")
        return None


DUMP_DIR = os.environ.get("V100_ATTN_DUMP")
# default: five depths of the 50-block stack at the 1st and the 5th sampling step
DUMP_CALLS = {int(i) for i in os.environ.get("V100_ATTN_DUMP_CALLS", "0,12,25,37,49,200,212,225,237,249").split(",")}
_dump_count = [0]


def _dump_attention(q, k, v):
    i = _dump_count[0]
    _dump_count[0] += 1
    if i in DUMP_CALLS:
        path = os.path.join(os.path.expanduser(DUMP_DIR), f"attn_{i:04d}.pt")
        torch.save({"q": q.cpu(), "k": k.cpu(), "v": v.cpu()}, path)
        logging.info(f"[v100_fp16] saved attention call {i}: {tuple(q.shape)} -> {path}")


def _pow2_row_scale(x):
    # per-row power-of-two divisor leaving each row's max in [2**10, 2**11): exact to apply and undo,
    # with headroom for the GEMM output; rows that are already small or non-finite keep scale 1
    amax = torch.nan_to_num(x.detach().abs().amax(dim=-1, keepdim=True).float(), nan=0.0, posinf=0.0)
    return torch.exp2((torch.frexp(amax)[1] - 11).clamp(min=0).float())


def _scale_in(x):
    s = _pow2_row_scale(x)
    return s, x.div(s).to(F16)


def _restore_f32(y, s):
    # also flags the rows that overflowed, in the same pass over y
    y = y.float() * s
    return y, ~torch.isfinite(y).all(dim=-1)


def _swiglu(gate, up, s):
    # gate/up come straight from the fc1 GEMM on the scaled input; fc1's row scale s is put back here in fp32,
    # so a gate/up value above 65504 can't overflow to inf in an fp16 restore (s is a power of two, so this is
    # the same arithmetic as restoring in fp16 whenever that didn't overflow). Inductor's SiLU can differ from
    # eager's in the last fp32 bit (1 ulp, a few hundred of 142M fp16 values after scaling): far below a seed change
    return F.silu(gate.float() * s) * (up.float() * s)


def _fused(fn):
    """torch.compile(fn) (Triton works on sm_70): one kernel instead of 3-6, and no full-size fp32 temporaries.
    Falls back to eager for good on the first error."""
    if not COMPILE:
        return fn
    compiled = torch.compile(fn, dynamic=True)
    state = {"ok": True}

    def run(*args):
        if state["ok"]:
            try:
                return compiled(*args)
            except torch.OutOfMemoryError:
                raise  # not the compiler's fault; eager would run out too
            except Exception as e:
                state["ok"] = False
                logging.warning(f"[v100_fp16] torch.compile of {fn.__name__} failed, using eager: {e}")
        return fn(*args)
    return run


scale_in, restore_f32, swiglu = _fused(_scale_in), _fused(_restore_f32), _fused(_swiglu)


_debug_seen = set()


def _check(tag, t):
    if DEBUG and tag not in _debug_seen and not torch.isfinite(t).all():
        _debug_seen.add(tag)
        finite = t[torch.isfinite(t)]
        logging.warning(f"[v100_fp16] non-finite {tag}: shape {tuple(t.shape)} {t.dtype}, "
                        f"{(~torch.isfinite(t)).sum().item()} bad, finite absmax "
                        f"{finite.abs().max().item() if finite.numel() else 'n/a'}")


def _lin(linear, x, out_dtype, tag="linear"):
    """fp16 Tensor Core GEMM on a wide-range input, scale restored afterwards.

    For fp32 outputs (residual contributions), rows whose true result exceeds fp16 even from the
    scaled input (H3's last fc2) are recomputed with the input divided by a further 2**8 at a time.
    """
    with _rf("scale_in"):
        s, xs = scale_in(x)
    with _rf("linear " + tag):
        y = linear(xs)
    del xs
    if out_dtype == "raw":  # caller restores the scale itself (fc1: inside the fp32 SwiGLU)
        return y, s
    if out_dtype == F16:
        y = y.mul_(s.to(F16))
        _check(tag, y)
        return y
    with _rf("restore + overflow check"):
        y, bad = restore_f32(y, s)
        rows = bad.nonzero().squeeze(1)
    extra = 1.0
    while rows.numel() and extra < 2.0 ** 24:
        extra *= 256.0
        rs = s[rows] * extra
        y[rows] = linear(x[rows].div(rs).to(F16)).float().mul_(rs)
        rows = rows[~torch.isfinite(y[rows]).all(dim=-1)]
    _check(tag, y)
    return y


def _patch_minimax_h3():
    import comfy.ldm.minimax.model as H3

    flash = _load_flash_v100()

    def attention_forward(self, x, rope_freqs=None, transformer_options={}):
        # upstream Attention.forward with the two projections routed through _lin
        s = x.shape[0]
        q, k, v = _lin(self.qkv_proj, x, F16, "qkv").split(self.heads * self.head_dim, dim=-1)
        v = v.view(s, self.heads, self.head_dim)
        if rope_freqs is not None:
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            # norm weights are stored bf16; matching q/k's fp16 keeps rms_norm on its fused kernel (a mixed-dtype
            # call takes the slow path: 5.8 vs 1.4 ms per call at 5 s 864x480, +1 GB temporaries). The H3 q/k
            # norm weights (0.53..37) convert to fp16 exactly.
            qw = comfy.model_management.cast_to(self.q_norm.weight, dtype=q.dtype, device=x.device)
            kw = comfy.model_management.cast_to(self.k_norm.weight, dtype=k.dtype, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            if comfy.model_management.in_training:
                q, k = comfy.quant_ops.ck.rms_rope_split_half(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
            else:
                comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
            q = q[0]
            k = k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))

        if (flash is not None and self.head_dim == 128 and q.dtype == F16 and self.comfy_attention.function is None
                and not comfy.model_management.in_training
                and "optimized_attention_override" not in transformer_options
                and not transformer_options.get("torus")):  # seamless tiling wraps attention in ComfyUI's own path
            if DUMP_DIR and s >= 1024:
                _dump_attention(q, k, v)
            with _rf("flash_v100"):
                out = flash.forward(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), self.head_dim ** -0.5, 0, 128)
            _check("attention", out)
            return _lin(self.out_proj, out.view(s, -1), F32, "out_proj")

        q = H3.AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
        k = H3.AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
        v = H3.AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
        with _rf("sdpa"):
            out = H3.optimized_attention(q, k, v, self.heads, preferred_attention=self.comfy_attention, mask=None,
                                         skip_reshape=True, transformer_options=transformer_options)
        _check("attention", out)
        return _lin(self.out_proj, out.squeeze(0), F32, "out_proj")

    def mlp_forward(self, x):
        # fc1 in fp16 with its row scale left on; SiLU(gate) * up in fp32 with the scale restored there (the
        # product overflows fp16); fc2 on the rescaled product
        out = torch.empty(x.shape[0], self.fc2.out_features, dtype=F32, device=x.device)
        for i in range(0, x.shape[0], MLP_CHUNK_ROWS):
            y, s = _lin(self.fc1, x[i:i + MLP_CHUNK_ROWS], "raw", "fc1")
            gate, up = y.chunk(2, dim=-1)
            with _rf("swiglu"):
                act = swiglu(gate, up, s)
            del y, gate, up, s
            _check("swiglu", act)
            out[i:i + MLP_CHUNK_ROWS] = _lin(self.fc2, act, F32, "fc2")
        return out

    def refiner_block_forward(self, x, transformer_options={}):
        x = x.float()
        x = x + self.attn(self.norm1(x), transformer_options=transformer_options)
        return x + self.mlp(self.norm2(x))

    def dit_block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        # x is the fp32 residual stream; norms and modulation run in fp32, _lin casts at the GEMMs
        attention = self.attn if attention is None else attention
        with _rf("adaln"):
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb.float())
        with _rf("norm+mod"):
            h = H3._mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
        _check("adaln msa", torch.cat([shift_msa, scale_msa, gate_msa]))
        _check("attn input", h)
        with _rf("attention block"):
            a = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
        with _rf("norm+mod"):
            x = H3._mod_gate(x, gate_msa, a, mod_segments)
            h = H3._mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
        with _rf("mlp block"):
            a = self.mlp(h)
        with _rf("norm+mod"):
            x = H3._mod_gate(x, gate_mlp, a, mod_segments)
        if DEBUG and not torch.isfinite(x).all():
            logging.warning(f"[v100_fp16] H3 block {transformer_options.get('block_index')} output is non-finite")
        return x

    orig_embed_and_pack = H3.MiniMaxH3Model._embed_and_pack
    orig_preprocess_text = H3.MiniMaxH3Model.preprocess_text_embeds
    orig_final_forward = H3.FinalLayer.forward

    def embed_and_pack(self, video_x, audio_x, context, *args, **kwargs):
        # an fp32 context makes the packed stream, patch embeds and condition_proj fp32
        if DEBUG and not torch.isfinite(context).all():
            logging.warning("[v100_fp16] H3 text context is already non-finite on entry")
        return orig_embed_and_pack(self, video_x, audio_x, context.float(), *args, **kwargs)

    def preprocess_text_embeds(self, text_states):
        return orig_preprocess_text(self, text_states.float()).to(text_states.dtype)

    def final_layer_forward(self, x, t_emb, *args, **kwargs):
        return orig_final_forward(self, x, t_emb.float(), *args, **kwargs)

    orig_forward = H3.MiniMaxH3Model.forward
    forward_calls = [0]

    def profiled_forward(self, *args, **kwargs):
        forward_calls[0] += 1
        if forward_calls[0] != PROFILE_CALL:
            return orig_forward(self, *args, **kwargs)
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        t0 = time.time()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            out = orig_forward(self, *args, **kwargs)
            torch.cuda.synchronize()
        wall = time.time() - t0
        events = prof.key_averages()
        gpu_busy = sum(e.self_device_time_total for e in events) / 1e6
        path = os.path.expanduser("~/h3-profile.txt")
        with open(path, "w") as f:
            f.write(f"forward call {PROFILE_CALL}: wall {wall:.2f} s, GPU kernel time {gpu_busy:.2f} s\n\n")
            f.write(events.table(sort_by="device_time_total", row_limit=45, max_name_column_width=60))
            f.write("\n\n")
            f.write(events.table(sort_by="self_device_time_total", row_limit=30, max_name_column_width=60))
        logging.info(f"[v100_fp16] profiled H3 forward {PROFILE_CALL}: wall {wall:.2f} s -> {path}")
        return out

    if PROFILE_CALL:
        H3.MiniMaxH3Model.forward = profiled_forward
    H3.Attention.forward = attention_forward
    H3.MLP.forward = mlp_forward
    H3.RefinerBlock.forward = refiner_block_forward
    H3.DiTBlock.forward = dit_block_forward
    H3.MiniMaxH3Model._embed_and_pack = embed_and_pack
    H3.MiniMaxH3Model.preprocess_text_embeds = preprocess_text_embeds
    H3.FinalLayer.forward = final_layer_forward
    logging.info("[v100_fp16] MiniMax H3: fp32 residual/SwiGLU/text islands around fp16 GEMMs, "
                 + ("FlashAttention-V100 attention" if flash is not None else "SDPA attention"))


def _patch_yue2():
    # YuE2TEModel hardcodes bf16-or-fp32 for ABC/semantic generation and acoustic KV prefill; on V100 (no native
    # bf16) that falls back to fp32 (slow, 2x KV cache). Switch those fp32 paths to fp16 alongside the YuE2 DiT,
    # keeping sampling logits in fp32 so off-mode repetition penalties / softmax never overflow fp16.
    import comfy.text_encoders.yue2 as YUE2_TE

    orig_gen = YUE2_TE.YuE2TEModel._generate
    orig_cond = YUE2_TE.YuE2TEModel._acoustic_conditioning
    orig_mem = YUE2_TE.YuE2TEModel.memory_estimation_function
    orig_dist = YUE2_TE.distribution

    def _generate_fp16(self, prefix, seed, max_tokens, phase, dtype, *args, **kwargs):
        if dtype == F32:
            dtype = F16
        return orig_gen(self, prefix, seed, max_tokens, phase, dtype, *args, **kwargs)

    def _acoustic_conditioning_fp16(self, prefix, tokens, dtype):
        if dtype == F32:
            dtype = F16
        out, chunks = orig_cond(self, prefix, tokens, dtype)
        _check("YuE2 acoustic_conditioning", out)
        return out, chunks

    def _memory_estimation_fp16(self, tokens, device=None):
        return orig_mem(self, tokens, device=device) // 2

    def _distribution_f32(logits, *args, **kwargs):
        _check("YuE2 logits", logits)
        return orig_dist(logits.float(), *args, **kwargs)

    YUE2_TE.YuE2TEModel._generate = _generate_fp16
    YUE2_TE.YuE2TEModel._acoustic_conditioning = _acoustic_conditioning_fp16
    YUE2_TE.YuE2TEModel.memory_estimation_function = _memory_estimation_fp16
    YUE2_TE.distribution = _distribution_f32

    if DEBUG:
        import comfy.ldm.yue2.model as YUE2_M
        orig_fwd = YUE2_M.YuE2.forward

        def _yue2_fwd(self, *args, **kwargs):
            out = orig_fwd(self, *args, **kwargs)
            _check("YuE2 DiT", out)
            return out

        YUE2_M.YuE2.forward = _yue2_fwd

    logging.info("[v100_fp16] YuE2: fp16 AR LM + acoustic conditioning + DiT (fp32 sampling logits)")

    if os.environ.get("V100_YUE2_FAST", "1") != "0":
        try:
            from . import yue2_fast
            enable_dit = os.environ.get("V100_YUE2_DIT_FAST", "1") != "0"
            flash_d128 = _load_flash_v100("V100_YUE2_FLASH", "V100_H3_FLASH_SO",
                                          "~/h3attn/build/h3_flash_v100*.so", "YuE2 DiT") if enable_dit else None
            yue2_fast.install(flash_d128=flash_d128, check_fn=_check if DEBUG else None, enable_dit=enable_dit)
        except Exception as e:
            logging.warning(f"[v100_fp16] YuE2 fast path not applied: {e}")


def _patch_moss_debug():
    # MOSS-Image: situ soft-caps the MLP activation, so plain fp16 may hold; this only reports overflow
    import comfy.ldm.moss_image.model as MOSS

    orig_block = MOSS.Block.forward
    orig_text_block = MOSS.TextBlock.forward

    def block_forward(self, x, *args, **kwargs):
        out = orig_block(self, x, *args, **kwargs)
        _check(f"MOSS block {id(self) % 100000}", out)
        return out

    def text_block_forward(self, x, *args, **kwargs):
        out = orig_text_block(self, x, *args, **kwargs)
        _check(f"MOSS text block {id(self) % 100000}", out)
        return out

    MOSS.Block.forward = block_forward
    MOSS.TextBlock.forward = text_block_forward


def _patch_ideogram4_attention():
    # Ideogram 4/4.6 self-attention (18 heads x 256) through the D256 FlashAttention-V100 build: 2.1-2.2x SDPA,
    # fp16-level error (setup/h3attn/tune/NOTES-d256.md). Ideogram4Attention.forward hands q/k/v over as
    # (B, heads, L, 256) transposes of (B, L, heads, 256) views of its packed qkv; the kernel takes the untransposed
    # views without a copy and returns (B, L, heads, 256), i.e. the (B, L, heads*256) that skip_reshape=True SDPA
    # would. Anything else (a padding mask, another dtype or head dim, training, an attention override or a model
    # option picking another backend) goes to the original call.
    import comfy.ldm.ideogram4.model as IDEO

    flash = _load_flash_v100("V100_IDEOGRAM_FLASH", "V100_IDEOGRAM_FLASH_SO",
                             "~/h3attn/build-d256/h3_flash_v100_d256*.so", "Ideogram 4")
    if flash is None:
        return
    orig = IDEO.optimized_attention_masked
    logged = set()

    def attention(q, k, v, heads, mask=None, *args, **kwargs):
        why = None
        if mask is not None or args:
            why = "attention mask"
        elif not kwargs.get("skip_reshape") or kwargs.get("skip_output_reshape"):
            why = "reshape flags"
        elif "optimized_attention_override" in (kwargs.get("transformer_options") or {}):
            why = "attention override"
        elif (kwargs.get("transformer_options") or {}).get("torus"):
            why = "seamless tiling"
        elif getattr(kwargs.get("preferred_attention"), "function", None) is not None:
            why = "preferred attention backend"
        elif comfy.model_management.in_training:
            why = "training"
        elif not all(isinstance(t, IDEO.AttentionTensorContainer) for t in (q, k, v)):
            why = "tensor containers"
        else:
            t = q.peek()
            if not (t.dim() == 4 and t.shape[1] == heads and t.shape[3] == 256 and t.dtype == F16
                    and k.peek().shape == t.shape and v.peek().shape == t.shape
                    and k.peek().dtype == F16 and v.peek().dtype == F16):
                why = f"shape/dtype {tuple(t.shape)} {t.dtype}"
        if why is not None:
            if why not in logged:
                logged.add(why)
                logging.info(f"[v100_fp16] Ideogram 4 attention: SDPA for this call ({why}); logged once per reason")
            return orig(q, k, v, heads, mask, *args, **kwargs)
        qt, kt, vt = (x.take().transpose(1, 2) for x in (q, k, v))
        b, s = qt.shape[0], qt.shape[1]
        with _rf("flash_v100_d256"):
            out = flash.forward(qt, kt, vt, 256 ** -0.5, 0, 64)
        return out.view(b, s, heads * 256)

    IDEO.optimized_attention_masked = attention
    logging.info("[v100_fp16] Ideogram 4: FlashAttention-V100 D256 attention (V100_IDEOGRAM_FLASH=0 for SDPA)")
    return flash


def _patch_ideogram4_debug():
    # Ideogram 4/4.6: sandwich norms (attention_norm2/ffn_norm2) bound each branch before the residual add, so plain
    # fp16 may hold; this reports the first block whose SwiGLU product, branch outputs or residual goes non-finite
    import comfy.ldm.ideogram4.model as IDEO
    import comfy.ldm.lumina.model as LUMINA

    orig_block = IDEO.Ideogram4TransformerBlock.forward
    orig_ff = LUMINA.FeedForward.forward

    def block_forward(self, x, *args, **kwargs):
        out = orig_block(self, x, *args, **kwargs)
        if not torch.isfinite(out).all():
            idx = kwargs.get("transformer_options", {}).get("block_index", id(self) % 100000)
            _check(f"Ideogram4 block {idx}", out)
        return out

    def ff_forward(self, x):
        _check("Ideogram4/Lumina FeedForward input", x)
        out = orig_ff(self, x)
        _check("Ideogram4/Lumina FeedForward output", out)
        return out

    IDEO.Ideogram4TransformerBlock.forward = block_forward
    LUMINA.FeedForward.forward = ff_forward


# comfy_kitchen's Triton backend (ComfyUI --enable-triton-backend) on sm_70: only these ops were checked on the V100
# (2026-12-10, 3.6-5.4x for RoPE, 1.6-3.6x for adaLN vs eager, fp16-ulp differences). Its fp8 kernels fail to compile
# here (tl.float8e4nv) and the registry doesn't fall back on errors, so every other Triton op stays on eager.
CK_TRITON_SM70_OPS = {"adaln", "rms_adaln"} | {
    f"{base}{suffix}" for base in ("apply_rope", "apply_rope1", "apply_rope_split_half", "apply_rope_split_half1",
                                   "rms_rope", "rms_rope1", "rms_rope_split_half", "rms_rope_split_half1")
    for suffix in ("", "_")}


def _guard_ck_triton():
    import comfy_kitchen
    reg = comfy_kitchen.registry
    if "triton" not in reg._backends or "triton" in reg._disabled:
        return
    caps = reg._capabilities["triton"]
    dropped = sorted(caps - CK_TRITON_SM70_OPS)
    reg._capabilities["triton"] = caps & CK_TRITON_SM70_OPS
    logging.info(f"[v100_fp16] comfy_kitchen Triton on sm_70: RoPE/adaLN only "
                 f"({len(reg._capabilities['triton'])} ops kept, {len(dropped)} left to eager incl. fp8/int8/nvfp4)")


if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
    for name in PATCH_MODELS:
        cls = getattr(supported_models, name, None)
        if cls is None:
            continue
        dtypes = list(cls.supported_inference_dtypes)
        if torch.float16 not in dtypes:
            cls.supported_inference_dtypes = [torch.float16] + dtypes
            logging.info(f"[v100_fp16] {name}: inference dtypes -> {cls.supported_inference_dtypes}")

    if os.environ.get("V100_H3_FP32_ISLANDS", "1") != "0":
        try:
            _patch_minimax_h3()
        except (ImportError, AttributeError) as e:
            logging.warning(f"[v100_fp16] MiniMax H3 precision patch not applied: {e}")

    try:
        _guard_ck_triton()
    except Exception as e:
        logging.warning(f"[v100_fp16] comfy_kitchen Triton guard failed ({e}); disabling its Triton backend")
        try:
            import comfy_kitchen
            comfy_kitchen.registry.disable("triton")
        except Exception:
            pass

    if os.environ.get("V100_FP8_TRITON", "1") != "0":
        try:
            from . import ideogram_fast
            ideogram_fast.install_fp8_triton()
        except Exception as e:
            logging.warning(f"[v100_fp16] Triton FP8 dequant not applied: {e}")

    flash_d256 = None
    try:
        flash_d256 = _patch_ideogram4_attention()
    except (ImportError, AttributeError) as e:
        logging.warning(f"[v100_fp16] Ideogram 4 attention kernel not applied: {e}")

    if os.environ.get("V100_IDEOGRAM_FAST", "1") != "0":
        try:
            from . import ideogram_fast
            ideogram_fast.install_ideogram_fast(flash_d256=flash_d256, check_fn=_check if DEBUG else None)
        except Exception as e:
            logging.warning(f"[v100_fp16] Ideogram 4 fast path not applied: {e}")

    if YUE2_FP16:
        try:
            _patch_yue2()
        except (ImportError, AttributeError) as e:
            logging.warning(f"[v100_fp16] YuE2 fp16 patch not applied: {e}")

    if DEBUG:
        try:
            _patch_moss_debug()
        except (ImportError, AttributeError) as e:
            logging.warning(f"[v100_fp16] MOSS-Image debug hooks not applied: {e}")
        try:
            _patch_ideogram4_debug()
        except (ImportError, AttributeError) as e:
            logging.warning(f"[v100_fp16] Ideogram 4 debug hooks not applied: {e}")

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
