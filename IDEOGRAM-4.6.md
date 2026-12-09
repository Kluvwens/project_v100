# Ideogram 4.6 (`ideogram-ai/Ideogram-4.6-dev`) on the V100s

**Last updated:** 2026-12-09
**Status:** live in the bot since 2026-12-09 19:18 UTC on the **16 GB card** (user's call): `/imagine` + `/edit` models
`ideogram46` and `ideogram46magic`; sidebar workflows "Ideogram 4.6 - …". Started by Neon (research), finished by Claude.

## What changed on the server

- **ComfyUI** 43fe2cb06 → **56af7a596** (master 2026-12-09, has `7f20a415b` "Support Ideogram 4.6"); pip: templates
  0.11.128, embedded-docs 0.5.19, comfy-kitchen 0.2.43. Regression (`~/comfy-regress.sh v047-56af` vs `v047-a`): all
  27 images and the Pika clip **byte-identical**, same times. Upstream's H3 MLP chunking doesn't touch us (v100_fp16
  replaces `DiTBlock.forward`).
- **Rollback:** `~/comfyui-rollback.sh` now defaults to 43fe2cb06 (v0.45 989d93d0d moved to "Older points"; it can't
  load Ideogram 4.6).
- **v100_fp16:** `Ideogram4` / `Ideogram46` added to `PATCH_MODELS` (upstream lists only bf16/fp32, which is fp32 on a
  V100). `V100_FP16_DEBUG=1` also checks every Ideogram block and the Lumina SwiGLU for non-finite values.

## Files (`~/ComfyUI/models`)

| File | Size | Source |
|---|---:|---|
| `diffusion_models/ideogram_4.6_fp8_scaled.safetensors` | 9.29 GB | official bf16 (gated `ideogram-ai/Ideogram-4.6-dev-Comfy`) → `to_fp8_scaled.py` with the layer list of Comfy-Org's `ideogram4_fp8_scaled` (211 fp8 layers, read with `remote-header.py`); worst layer error 2.7 % |
| `text_encoders/qwen3vl_8b_fp8_scaled.safetensors` | 10.59 GB | official bf16 encoder → fp16 → fp8 with Comfy-Org's `qwen3vl_8b_fp8_scaled` layout (252 layers; lm_head stays 16-bit) |
| `text_encoders/qwen3vl_8b_fp16.safetensors` | 16.3 GB | official bf16 encoder → `bf16_to_fp16.py` (exact, nothing clamped). Unused; deleted 2026-12-09 |
| `text_encoders/qwen3vl_8b_nvfp4.safetensors` | 7.55 GB | was already installed |
| `loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` | 0.84 GB | official (gated repo) |
| `vae/flux2-vae.safetensors` | 336 MB | Comfy-Org/Ideogram-4 (SHA-256 checked); `flux2-vae_small` is a reduced decoder and doesn't fit |

Sources kept for now in `~/ideogram46/dl/`: bf16 DiT (18.6 GB, symlinked as `ideogram_4.6_bf16.safetensors`) and the
bf16 encoder (17.5 GB). Both can be re-downloaded (`setup/get-ideogram46.sh`; the server is logged in to Hugging Face).
The official `int8_convrot` files can't run on sm_70 (`torch._int_mm`).

## Test results (2026-12-09, `outputs/ideogram46-2026-12-09/`)

Settings as the official templates: euler, BasicGuider (no CFG), `Ideogram4Scheduler` 12 steps, mu 1.25, std 2.25,
alpha 0.25; edits: picture "stretch to multiple" 32 → `ReferenceMultiLatent` (keep resolution) → `Ideogram46Snapback`.

- **fp16 compute is safe:** same fp8 weights, fp16 vs a true fp32 run (custom nodes off): **42.4 dB PSNR**, mean pixel
  difference 0.39, no non-finite values under `V100_FP16_DEBUG`. fp32 is 3.6x slower (11.1 vs 3.0 s/step). No fp32
  islands needed (sandwich norms keep the residual stream small).
- **fp8 vs bf16 weights:** same composition and text, seed-level detail drift (20.5 dB). bf16 is 4 % faster per step
  but needs 17.7 GB instead of 8.9 GB.
- **Encoders:** fp16 / fp8 / nvfp4 give the same picture with seed-level drift (~20 dB from fp16); text correct in all.
- **Text:** "PORT ELARA" / "Sail the Emerald Coast" poster spelled perfectly at seed 42 and 7.
- **Edit** (bookshop → snowy evening, 1 MP): snow on street, sills and roof; shop, sign, cat untouched (Snapback).

| Job (warm, fp8 DiT) | 32 GB card, SDPA | 16 GB card, SDPA | 16 GB card, **D256 FlashAttention-V100** (live) |
|---|---:|---:|---:|
| text to image 1 MP | 25 s (1.8 s/step) | 24.5 s (1.80 s/step) | **20.9 s (1.57 s/step)** |
| text to image 2 MP (1152x1728) | 53 s (4.2 s/step) | 51.2 s (4.12 s/step) | **40.6 s (3.23 s/step)** |
| text to image 4 MP (1664x2496) | 160 s (13 s/step) | 156.5 s (12.75 s/step), peak 15.6 GB | **107.8 s (8.68 s/step)** |
| edit 1 MP + Snapback | 37 s (2.4 s/step) | 32.1 s (2.37 s/step) | **27.5 s (1.99 s/step)** |

The 16 GB card can't hold the DiT and the fp8 encoder together; ComfyUI's dynamic VRAM swaps them between encoding
and sampling at no visible cost (the card matches the 32 GB one). The 16 GB columns are one same-seed before/after
pair (seed 42, PORT ELARA poster prompt, fp8 encoder, `~/ideo-ab.sh`, `outputs/ideogram46-d256-2026-12-09/`).

**Attention (since 2026-12-09 20:02 UTC):** at 4 MP PyTorch's memory-efficient SDPA (~21–23 TFLOPS at head_dim 256)
took ~7.5 of the 13 s per step. `v100_fp16` now sends `Ideogram4Attention`'s calls (no mask, fp16, D256, not
training, no override) to a head_dim-256 build of our FlashAttention-V100 kernel (`setup/h3attn/src-d256`, installed
at `~/h3attn/build-d256/` by `build.py d256`; 2.1–2.2x SDPA, `setup/h3attn/tune/NOTES-d256.md`). `V100_IDEOGRAM_FLASH=0`
goes back to SDPA, and any other call (a padding mask, say) falls through to it with one log line per reason; none
appeared in the tests. Jobs are 15–31 % faster; same pictures, text exact in all of them. PSNR before vs after:
1 MP 36.0 dB, 2 MP 33.7 dB, 4 MP 20.1 dB (same layout, boats and both text lines; the headline letters lost their
dark outline and the water texture shifted), edit 68 dB. Bot graph check (`test-graphs.py imagine ideogram46`,
portrait, "OPEN LATE" neon sign): 21 s, text exact.

**Magic Prompt** (LoRA on the encoder; T2I runs two generations, a brief then the JSON caption, ~1000+ tokens):

| Encoder | tokens/s | T2I magic prompt |
|---|---:|---|
| nvfp4 | 3.1 | ~5 min (fox astronaut test: 357 s) |
| fp8_scaled | 5.7 | ~3 min (estimate) |
| fp16 | 8.9 | ~2 min (estimate) |

The LoRA itself costs nothing; the slowness is ComfyUI's decode loop (fp8 dequantized for every token, Python
overhead per step; it already keeps a KV cache).

**Since 2026-12-09 23:13 UTC Magic Prompt runs on llama.cpp** (custom node `setup/ideogram_magic_fast`,
`Ideogram46MagicPromptFast`): fox astronaut T2I job 46 s (was 248 s), edit 39 s.
- `setup/ideogram-magic-merge.py` merges the LoRA (alpha 32 / rank 128, all 36 LLM layers + vision blocks and mergers)
  into the fp8 encoder dequantized to fp16, as an HF folder (config/tokenizer from `Qwen/Qwen3-VL-8B-Instruct`); then
  llama-volta's `convert_hf_to_gguf.py` (F16 + `--mmproj`) and `llama-quantize` (built on 2026-12-09) Q4_K_M.
  In `~/models/llm/ideogram46-magic/`: `magic-q4_k_m.gguf` 5.0 GB, `magic-mmproj-f16.gguf` 1.2 GB.
- The node unloads ComfyUI's models, starts `llama-server` on a free port on the card that ComfyUI uses (inherits
  `CUDA_VISIBLE_DEVICES`; up in ~2.5 s), runs ComfyUI's own `Ideogram46MagicPrompt.execute` with a stand-in clip
  (same system prompts, raw Qwen template for T2I, chat API with pictures for edits), then stops the server.
  The fp8 encoder without the LoRA still encodes the caption; the LoRA file and the old node stay unused.
- Speeds on the 32 GB card (two-step T2I, greedy): Q8_0 74 t/s (~16-20 s), Q6_K 75 t/s, **Q4_K_M 97 t/s (~13-15 s)**.
  All three kept the quoted text exactly ("GRAND OPENING", "SATURDAY", "2 CROISSANTS FOR $5").
- Check vs ComfyUI (greedy, fox astronaut): the same scene and wording at the start (orange-red fox, white suit,
  observation deck of a small research station, distant planet), later details differ (fp8 vs Q8 rounding).
- Test tools: `setup/ideogram-magic-test.py` (timings against a running llama-server). Leftovers in
  `~/ideogram46/magic/` (hf 17 GB, F16 / Q8_0 / Q6_K GGUFs ~31 GB) can go once Q4 has run a while.

## In the bot

- `ideogram46` "Ideogram 4.6 (posters, text, ~20 s)": text to image fast 1 MP ~21 s, full 2 MP ~42 s, hi-res 4 MP
  ~1.9 min (shape's aspect); edits: pictures up to 1 MP (fast) or 2 MP (full/hi-res), output = picture 1's size,
  Snapback; measured through the bot graphs before the D256 kernel: edit 1 MP 32 s, 2 pictures 39 s, 1792x1024 64 s
  (edit hint now ~30 s / ~55 s).
- `ideogram46magic` "Ideogram 4.6 + Magic Prompt (~45 s)": the same plus Magic Prompt (fox astronaut 1 MP: 46 s on
  llama.cpp since 2026-12-09; was 248 s).
  In `NO_AUTO_MODELS`, and `bot.can_steal` never moves it to the 32 GB card.
- fp8 DiT + fp8 encoder (`make-workflows.ideogram46()`, `IDEO_*`); `make-workflows.to_ui()` now writes V3 dynamic
  combos (ResizeImageMaskNode, ReferenceMultiLatent) like the frontend, which also filled in SaveVideo/SaveAudioAdvanced
  format defaults in the H3 and YuE2 sidebar workflows.

## Open

- Delete the bf16 sources in `~/ideogram46/dl/` (36 GB) and, if unused, the fp16 encoder (16.3 GB; only faster Magic Prompt on the 32 GB card).
- ~~FlashAttention-V100 for head_dim 256~~ done 2026-12-09 (see Attention above). The 32 GB card's ComfyUI has the
  same patch, so Ideogram jobs it takes over get it too (not timed there).
