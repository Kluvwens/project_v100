# V100 local-AI server: status as of 2026-11-25

## Hardware and base stack

- **Box:** headless `v100`, user `alara`, SSH key auth from this PC, reachable as `v100.local` (avahi). Since 2026-10-29 it's in another room on Wi-Fi (DHCP; moved to `192.168.1.x` on 2026-11-07) and stays up continuously.
- **Wi-Fi:** TP-Link Archer T3U (RTL8812BU, in-kernel `rtw_8822bu` driver) on 5 GHz, config in `/etc/netplan/60-wifi.yaml`, supervised by `wifi-watchdog.service`. Ethernet is preferred when plugged in (route metric 100 vs 600).
- **Running without monitor, keyboard and Ethernet:** `setup/headless.sh` (run once with sudo) sets Wi-Fi power saving off at boot, sets the 200 W GPU power limit with persistence mode on (applies to both V100s), and installs avahi (`v100.local`). The idle Radeon R7 370 was removed on 2026-11-10. Wake-on-LAN only works over Ethernet, so power it on with the button or BIOS AC-return + smart plug.
- **Parts:**
  - **Tesla V100 PCIe 32 GB** (`sm_70`, GPU 1, UUID `GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3`): video + H3 models, and LLM when ComfyUI on :8188 is stopped
  - **Tesla V100 PCIe 16 GB** (`sm_70`, GPU 0, UUID `GPU-17b166e3-ccc3-8371-2f2b-2e9185a98bee`, added 2026-11-24): all other image models
  - Shroud fans on an **ARCTIC USB fan controller**, driven per card from `max(GPU, HBM)` by `fancurve.service` (`setup/fancurve/`, since 2026-11-25)
  - **Intel Xeon E5-2680 v4** (14 cores / 28 threads, 40 PCIe 3.0 lanes — both V100s run at full PCIe Gen3 x16), ASRock X99 Extreme4, **64 GB RAM** (upgraded 2026-11-24)
- **OS and drivers:** Ubuntu Server 24.04.5. NVIDIA 580-server driver, the last branch that supports Volta. CUDA 12.9 toolkit at `/usr/local/cuda`.
- **Hard limits for these cards:** no CUDA 13, no `-open` driver, no cu128+ PyTorch (all dropped `sm_70`). PyTorch must come from the **cu126** index (2.14.1).
- **Disks and swap:** boot SATA SSD (`/` and `/srv/comfyui-input`, symlinked from `~/ComfyUI/input` since 2026-11-25 to avoid HDD spin-up on uploads), NVMe at `/home` (models, ComfyUI, bot since 2026-11-10), 1 TB WD HDD at `/mnt/hdd` (`~/ComfyUI/output` and old test folders symlinked there since 2026-11-11; mounted `nofail`), `/mnt/nvme/swap.img` at 48 GB (unused under normal load with 64 GB RAM).
- **Other software:** Ollama was removed 2026-11-09 (unused; the LLM runs on the llama.cpp fork below); unused Docker/containerd can be disabled with `setup/host-polish.sh`.
- **Upgrades:** automatic upgrades are off since 2026-11-09 (`/etc/apt/apt.conf.d/99-v100-no-auto-upgrades`); upgrade by hand and reboot (see `COMMANDS.md`). pip in the ComfyUI venv is pinned to the cu126 torch builds (`setup/v100-constraints.txt`).

## ComfyUI

- **Location:** ComfyUI `v0.49.0` (commit `81ede5430`) at `~/ComfyUI` (venv), updated 2026-10-30 for the SOL VAE, 2026-11-10 for MiniMax-H3-Image, 2026-12-07 for dynamic-VRAM fixes and H3 sequential context windows (regression check: all 26 bot test outputs and the Pika clip byte-identical to v0.45, same times), 2026-12-09 for Ideogram 4.6 (all 27 outputs and the clip byte-identical to 43fe2cb06; see `IDEOGRAM-4.6.md`) and 2026-12-20 to v0.49.0 for Seamless Tiling (all 28 outputs and the clip byte-identical to v0.48.0; see `RESEARCH-2026-12-20.md`). Roll back with `~/comfyui-rollback.sh` (see `COMMANDS.md`).
- **Start:** `bash ~/start-comfy.sh` runs it in tmux session `comfy` on :8188 on the 32 GB card, with `--fp16-unet` by default. The log is at `~/comfy.log`. Since 2026-11-24, `bash ~/start-comfy16.sh` runs a second one on the 16 GB card (tmux `comfy16`, :8189, `~/comfy16.log`, own output/temp/user folders). The bot sends video and H3 jobs to the first one and all other image models to the second (see `setup/discord-bot/README.md`).
- **comfy_kitchen:** the `cuda` backend is off (ComfyUI wants cu130, and its prebuilt kernels start at sm_75). The
  `triton` backend is off too (tried 2026-12-10: −1.5 to −5 % per job on the 16 GB card, nothing on H3; see
  `OPTIMIZATIONS.md`). If `--enable-triton-backend` is ever passed, `v100_fp16` limits it to the RoPE / rms+RoPE / adaLN
  ops, since its fp8/int8/nvfp4 kernels don't compile on sm_70. The eager backend does everything else; fp8 per-tensor
  dequant uses `v100_fp16`'s own sm_70 Triton kernel (`ideogram_fast.py`).

## MiniMax H3 (text to video+audio)

### Models in use (~42 GB total)

| Part | File | Size |
|---|---|---:|
| DiT | `minimax_h3_fl2va_pruned_fp8_scaled` | 20.0 GB |
| Text encoder (Qwen3-VL 32B) | `qwen3vl_32b_minimax_h3_nvfp4_awq` | 15.0 GB |
| Video VAE | `minimax_h3_sol_vae_fp16` (SOL: stock encoder + distilled decoder, 3.7x faster decode, default since 2026-10-30); a rollback to the stock VAE requires a fresh download | 3.6 GB |
| Pika H3 Flex LoRA (6 step; replaced the 8-step turbo LoRA, deleted 2026-10-29) | `pika_h3_flex_fl2va_comfy_bf16` (+ `pika_h3_flex_ref2va_comfy_bf16` for reference-to-video, with `minimax_h3_ref2va_pruned_fp8_scaled`, 21 GB) | 2.0 GB each |
| 10Eros-Max v1.0 (NSFW H3 finetune, 8 steps, instead of Pika; bot `lora` entry "10Eros-Max (model)", 2026-12-12) | `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_fp8_scaled` (own conversion, see `OPTIMIZATIONS.md`) | 21 GB |
| Audio VAE | `minimax_h3_audio_vae_fp32` | 0.6 GB |

The test workflow is `setup/h3-test.py`: Pika LoRA, 6 steps, `lcm` sampler with the Pika `ManualSigmas`, no CFG (pass a step count for `res_multistep`/`simple`). The speed table below was measured with the old 8-step LoRA.

### Speed (864x480, 8 steps)

| Stage | 5 s clip | 10 s clip |
|---|---|---|
| Stock ComfyUI (falls back to fp32 compute) | 15m36, ~108 s/step | n/a |
| fp16 with fp32 islands, PyTorch SDPA | 5m08, 22.6 s/step | 11m46, 78.6 s/step |
| **plus FlashAttention-V100 (current)** | **3m23, 17.7 s/step** | **8m48, 47.0 s/step** |
| plus LightX2V **4-step** LoRA (0.75, er_sde) | sampling 70 s | not run. Too soft and grainy; deleted 2026-10-29. |
| plus Taomate **3-step** LoRA (1.0, res_multistep) | sampling 53 s | not run. Worse than the 4-step; LoRA deleted. |
| 8-step + EasyCache 0.5 | sampling 107 s (skips 2 of 8 steps) | — |

- **Reference outputs:** `outputs/reference_5s_864x480.mp4` and `outputs/reference_10s_864x480.mp4`.
- **Memory:** VRAM shows ~32 GB because ComfyUI fills free VRAM as a cache; that isn't a hard requirement. Since the 64 GB RAM + NVMe upgrades (2026-11-11 / 11-24), ~52 GB of model files stay in the OS page cache and swap stays at 0.

### The `v100_fp16` custom node

The source is `setup/v100_fp16/__init__.py`, deployed to `~/ComfyUI/custom_nodes/v100_fp16`. It does two things.

**1. fp16 compute with fp32 islands.** H3 only declares bf16/fp32, so ComfyUI ran it in fp32. Plain fp16 produced NaNs (black video, audio encode error). The node follows 1Cat-vLLM's SM70 recipe, plus local optimizations:
- Only the attention/MLP GEMMs run in fp16, on inputs scaled per row by a power of two (row max in `[2^10, 2^11)`). `fc1`'s row scale is put back in fp32 inside the compiled SwiGLU, so a gate/up value past fp16's range can't become inf (same-seed clip byte-identical to restoring in fp16, 2026-11-25).
- The residual stream, AdaLN, text projection, token refiner and SwiGLU product stay fp32.
- **Extra fix not in 1Cat:** block 49's fc2 output exceeds fp16 even from the scaled input. Rows of `out_proj` and `fc2` that come back non-finite are recomputed with the input divided by a further 2^8.

**2. FlashAttention-V100 attention.**
- **Source:** 1Cat-vLLM's H3 kernel (non-causal D128, CUTLASS sm70 TensorOp, fp32 softmax/accumulation) with local persistent-Q, lazy-softmax, and zero-copy strided-QKV patches, built as a torch extension.
- **vs PyTorch SDPA:** ~54 TFLOPS against 25–32. Error is at fp16 rounding level, and output is visually identical.
- **Fallback:** if the extension isn't built, the node uses SDPA.

**Environment switches** (set when starting ComfyUI):
- `V100_H3_FLASH=0`: use SDPA instead of the kernel.
- `V100_IDEOGRAM_FLASH=0`: Ideogram 4/4.6 attention on SDPA instead of the head_dim-256 build of the kernel.
- `V100_IDEOGRAM_FAST=0`: disable Ideogram 4/4.6 fused Triton block kernels + cross-step conditioning/RoPE cache (keeps D256 FlashAttention).
- `V100_FP8_TRITON=0`: disable the global sm_70 single-pass Triton FP8 E4M3FN dequantization kernel (falls back to eager PyTorch).
- `V100_FP16_DEBUG=1`: log the first op/block that goes non-finite. This syncs per block, so it's slow.
- `V100_PROFILE=N`: torch-profile the Nth H3 forward and write a table to `~/h3-profile.txt`.
- `V100_H3_FP32_ISLANDS=0`: disable the precision patch (gives NaNs; for comparison only).

**Same seed, different clip (checked 2026-10-30):** with a LoRA (Pika) on the fp8 H3 file, the first run after the model loads differs slightly from later runs on the already-loaded model (MAE ~8–10/255; small details such as a few seagulls change, but composition doesn't). The cause is ComfyUI's dynamic VRAM, not this node. The first cast of each weight applies the LoRA exactly in fp16, then caches the patched weight requantized to fp8 (stochastic rounding) for later steps and runs. How much of it is cached depends on what ran before. Without a LoRA, reruns are byte-identical. Quality is the same either way, but for A/B tests, unload models first. `h3-compare.py` does this, and `h3-determinism.py` reproduces the effect.

**Amduraznak/minimax-h3-fp16-fix (A/B, 2026-10-30):** same idea with fixed output scales and SDPA. On our ComfyUI it crashes ("aimdo memory compile error") unless `--disable-comfy-compiler` is set; with that flag it runs at 21.98 vs our 16.74 s/step, with similar quality. We aren't using it.

**Profile of a 10 s step (before FlashAttention):**
- Attention: 68% of GPU time
- GEMMs: 21%
- fp32 scaling, norm and elementwise work: ~7%
- GPU idle: none

### Rebuilding the attention kernel

The sources are in `setup/h3attn/src` (from 1Cat-vLLM, see `UPSTREAM.md`, `LICENSE`, `1CAT_COMMIT`). Since 2026-11-10 they carry our own tuning (query tile kept in shared memory, lazy softmax reference): the layer is 7.7% faster at the 200 W limit, a 5 s clip 3.2% and a 10 s clip 3.8%. `-DH3_STOCK_KERNEL` builds the kernel as imported; the old build is kept in `~/h3attn/build.stock-20261028`. Measurements, tools and how to go back: `setup/h3attn/tune/NOTES.md`. On the server, `~/h3attn` holds:
- CUTLASS v4.4.2 at `~/h3attn/cutlass`, the revision 1Cat pins
- the build output `~/h3attn/build/h3_flash_v100.so`
- since 2026-12-09 a head_dim-256 build for Ideogram 4.6, from `setup/h3attn/src-d256` (the same kernel with the head dim generalized), at `~/h3attn/build-d256/h3_flash_v100_d256.so`: `build.py d256`. Ideogram 4 MP 12.75 → 8.68 s/step; see `setup/h3attn/tune/NOTES-d256.md`

To rebuild, run this on the server (it needs ninja in the venv, which is already installed):

```bash
~/ComfyUI/venv/bin/python ~/h3attn/build.py
```

To recheck correctness and speed against SDPA:

```bash
~/ComfyUI/venv/bin/python ~/h3attn/bench.py
```

## Image models (ComfyUI)

**Rules for this card:**
- **No int8 or w4a8 files.** `torch._int_mm` fails on Volta ("addmm_cuda not implemented for 'Int'"). That rules out every `int8_convrot` and `w4a8` file, including the local `kromaKrea2_opd.safetensors` W8A8 copy.
- **Use fp16 or fp8 files.** bf16 originals were converted to fp16 with `setup/to_fp16.py`. It streams one tensor at a time, keeps fp32 tensors, and leaves any tensor that would overflow fp16 as bf16 (none did). It reports values that underflow to zero; there were a few thousand per model, all below 6e-8.
- **int8-only releases** (`int8_convrot` / `int8_tensorwise`) are decoded instead: `setup/int8_to_fp16.py in out template_fp16` writes plain fp16 in the exact layout of an existing fp16 file of the same model (MOSS: `moss_image_sft_fp16`), e.g. PornMaster Moss MIX V2 (2026-11-08). For H3 use `setup/int8_to_fp8_scaled.py` (scaled fp8 layout).
- **fp8 trade-off:** fp8 halves disk and RAM. VRAM and speed are the same, because ComfyUI (with `--fp16-unet`) upcasts to fp16 at load, at a small precision cost.

| Model | Files | 1024x1024 | Settings |
|---|---|---|---|
| Krea 2 **Wulver v0.5** turbo (Vaelico) | `Wulver_v0.5_fp8_e4m3fn` (12.8 GB) | 1.78 s/step, **14.7 s** warm | 8 steps, CFG 1, **er_sde**/simple (crisper than euler) |
| Krea 2 **Kroma v0.3.1 turbo OPD** (lodestones) | `kroma-v0.3.1-turbo-opd_fp8_scaled` (13.1 GB, scaled fp8 made with `to_fp8_scaled.py`; near-identical to fp16) | 2.05 s/step, ~18 s warm; ~46 s cold load | 8–12 steps, CFG 1–1.5, **er_sde**/simple |
| **MOSS-Image SFT** | `moss_image_sft_fp16` (10.2 GB) | 1.8 s/step, 45 s for 25 steps | template: 25 steps, CFG 2.5, er_sde/simple, SLG layer 22 for 0–50% |
| **Anima** finetunes (2B, Cosmos-Predict2): animaika v49, novaFurry v30, novaOrange v30A, rdbt v30 BaseSma, realDream V5 | `<name>_fp16` (4.0 GB each), converted from bf16 (rdbt shipped fp16) | 0.75 s/step, **22 s** for 30 steps, ~30 s per image; with Turbo LoRA **3.5 s** | 30 steps, CFG 4.5, er_sde/simple, README's negative prompt. Turbo (preferred): `anima-turbo-lora-v0.2` at **0.6, 14 steps**, CFG 1, euler (~5 s). It somewhat flattens the painterly finetunes, has no negative prompt, and composes differently from the 30-step render. |
| **MOSS SFT + akhaliq 4-step LoRA** (best for SFT) | `moss_image_sft_fp16` + `moss_image_sft_4step_v2.0` (1.2 GB); the 3-step draft LoRA was deleted 2026-10-31 | **2.7 s** sampling | exactly 4 steps, CFG 1, euler/simple |
| **MOSS-Image Base** (bot model `mossbase`, for character / style pictures with SnapRef Moss v4) | `moss_image_base_fp16` (10.2 GB) + SFT's 4-step LoRA; `snapref_moss/snapref_moss_v4` (2.9 GB), node `ComfyUI-SnapRef-Moss` | ~6 s warm; full ~1 min | fast: 4 steps, CFG 1, euler/simple. Full: 28 steps, CFG 4, euler/simple, SLG layer 22 for 0–100% |
| MOSS SFT or **Kromoss** + **8-step DMD2 LoRA** | `moss_image_sft_fp16` / `kromoss_fp16` + `kromoss_8step_dmd2_lora` (1.2 GB, fp32) | 0.8 s/step, **6 s** sampling | 8 steps, CFG 1, euler/simple, LoRA strength 1 |

**Smaller fp8 text encoders** (tested 2026-10-28; both load through the normal CLIPLoader):

| Encoder | fp8 file | Size vs fp16 | Same-seed result |
|---|---|---|---|
| Krea 2 | `qwen3vl_4b_fp8_scaled` (official Comfy-Org) | 5.2 vs 8.5 GB | near-identical (mean pixel diff 3.9/255) |
| MOSS | `qwen3.5_9b_fp8_gptq` | 9.9 vs 18.4 GB | same scene and composition, small layout shifts (diff 13.3/255) |

- **MOSS fp8 source:** sorryhyun's GPTQ-calibrated `MOSS-Image-Qwen3.5-9B-fp8`.
- **MOSS fp8 key rename:** its tensor names lacked the `model.` prefix, so ComfyUI misdetected it as SD1 CLIP. `setup/rename_keys.py` fixes that by rewriting only the header.

**Shared parts:**
- **Krea 2 models:** text encoder `qwen3vl_4b_fp8_scaled` (CLIPLoader type `krea2`), VAE `qwen_image_vae`.
- **Anima models:** text encoder `qwen_3_06b_base_fp16` (CLIPLoader type `stable_diffusion`; ComfyUI detects Anima from the file). VAE is the same `qwen_image_vae` as Krea 2.
  - Optional community VAEs on Civitai need a login to download: HDR VAE (`hdrVAEAnimaKrea2QWEN_fp32`, also for Krea 2) and `QwenimageVAE_liquid1087` v7 (cleaner lineart/fill edges).
- **MOSS models:** text encoder `qwen3.5_9b_fp8_gptq` (type `moss_image`), VAE `flux2-vae_small`. The VAE is byte-identical in both the Comfy-Org and Kromoss repos, so it was downloaded once.
- **fp16 encoders removed:** the fp8 encoders are the defaults in the test scripts and the Wulver workflow, and the fp16 encoders were deleted (2026-10-28).
- **Getting the fp8 encoders again:**
  - Krea 2: `bash get-krea2.sh fp8te`.
  - MOSS: `get-moss.sh` downloads `qwen35_9b_fp8_e4m3fn`. Then run `python3 rename_keys.py qwen35_9b_fp8_e4m3fn.safetensors qwen3.5_9b_fp8_gptq.safetensors model.` and delete the original.

**Precision:**
- **Krea 2:** allows fp16 natively.
- **MOSS-Image:** declares bf16/fp32 only, so the `v100_fp16` node adds fp16. It runs clean in plain fp16 (checked with `V100_FP16_DEBUG=1`) because its `situ` MLP activation is soft-capped (|out| ≤ 100). Unlike H3, no fp32 islands were needed.

**Scripts:**
- Downloads (all SHA-256-verified): `get-krea2.sh` (`kroma` argument for Kroma) and `get-moss.sh`. They fetch the bf16 originals, which were then converted with `to_fp16.py` and deleted (2026-10-28). If you rerun them, convert and delete again, and name the output `<name>_fp16.safetensors` so the tests and workflow still find it. Kroma: convert the fp16 result with `to_fp8_scaled.py <in> kroma-v0.3.1-turbo-opd_fp8_scaled.safetensors <template>`, where the template is the header of Comfy-Org's `krea2_turbo_fp8_scaled` (Krea-2 repo).
- Tests:
  - `krea2-test.py [w h [seed [model [te]]]]`
  - `moss-test.py [--model F] [--lora] [--size W H] [--seed N] [--te F]`
  - `anima-test.py --model F [--turbo] [--size W H] [--seed N] [--vae F]`
  - `anima-rating-test.py out.png [--round 1|2] [--models …] [--prompts …]`: contact sheet showing whether `safe` holds on the bot's fast graph, run from `~` with the ComfyUI venv
- `Wulver_workflow.json` is in ComfyUI's workflow list.
- Reference image: `outputs/reference_krea2_wulver_1024.png`.

## LLM: Qwen3.8-27B on llama.cpp (V100 fork)

- **Fork:** `mistrjirka/llama.cpp`, branch `v100-optimized` (commit `7be506e43`, updated 2026-12-05 from `3739705b1`).
  - Cloned and built at `~/llm/llama-volta` using the fork's SM70 guide: CUDA 12.9, arch 70, CUDA graphs, no web UI.
  - The build took ~10 min. `cmake` and `ninja` come from the small venv `~/llm/tools`, so no sudo was needed.
  - OpenSSL wasn't found, so only llama.cpp's own HTTPS model downloads are disabled.
- **Model:** bartowski `Qwen3.8-27B-Q4_K_M.gguf` (17.4 GB) at `~/models/llm/`. Its SHA-256 matches Hugging Face's. **Deleted 2026-12-22** (user's call); `start-llm.sh` needs a model path until it is downloaded again.
- **Start:** `bash ~/start-llm.sh [model.gguf]` runs it in tmux session `llm` on :8080 (LAN-visible).
  - It uses the fork's tested V100 32 GB preset: 131k context, batch/ubatch 4096, flash-attn, q8_0 KV cache.
  - Log: `~/llm/server.log`.
- **API:** OpenAI-compatible at `http://v100.local:8080/v1`, with model name `qwen`.

**Measured with `setup/llm-test.py`:**

| Measure | Result |
|---|---|
| VRAM | 22.8 GB with the 131k context allocated |
| Generation, short context | 32 tok/s; **53 with MTP** |
| Generation, 22k-token context | 29 tok/s; **50 with MTP** |
| Prompt processing, 22k tokens | 1,050 tok/s |

**Notes:**
- The model thinks before answering; reasoning comes back in `reasoning_content`.
- MTP (speculative decoding with the model's extra prediction heads) is **on** in `start-llm.sh` (`--spec-type draft-mtp --spec-draft-n-max 2`). It costs +2.8 GB VRAM. See `OPTIMIZATIONS.md` for the per-model community tips.
- Don't build with `GGML_CUDA_FORCE_MMQ=ON` for dense Qwen; the fork's docs say it's slower.
- ComfyUI and llama-server can't share the GPU. Stop one before starting the other: `tmux kill-session -t comfy` or `tmux kill-session -t llm`.

## ComfyUI workflows

- **Where:** the tested settings are saved as ComfyUI workflows in the **sidebar → Workflows → `v100/`** (25 workflows). They cover:
  - Krea 2 Wulver and Kroma, each with and without hi-res
  - MOSS SFT: 4-step and 25-step template
  - Kromoss DMD2
  - Anima at 30 steps and turbo 0.6/14, each with and without hi-res
  - H3 Pika Flex text/frames to video, 6 steps (set length to 124 for 5 s, 243 for 10 s); the old 8-step workflow was removed 2026-10-29
  - **H3 reference to video**, 20 steps (official template default) (the 4-step ref2v LoRA variant and its file were deleted 2026-10-29; use the Pika reference workflow). Uses the `minimax_h3_ref2va_pruned_fp8_scaled` model (21 GB) and up to 9 reference images, 3 videos and 3 audios, referred to as `<Picture 1>`, `<Video 1>`, `<Audio 1>` in the prompt. Sample reference: `input/v100_ref_fox.png`. The 20-step version hasn't been run.
  - **H3 Pika Flex** (added 2026-10-29): text/first/last-frame to video and reference to video with the Pika H3 Flex LoRAs, 6 steps (lcm + ManualSigmas). 5 s text-to-video: 2m58 total. Reference video with a picture, a video (with its sound) and a sound clip: 8m42 (~63 s/step; the reference video roughly doubles the tokens). Details in `OPTIMIZATIONS.md`.
  - **H3 Style Transfer** (added 2026-12-04): `Ashmotv/H3-Style-Transfer-LoRA` (`Style_transfer_merge_latetame2.safetensors` @ `1.0`) on Ref2VA — 4 workflows (`video Pika 6-step`, `video Pika 12-step`, `video 28 steps`, and `image Pika 12-step` via `h3_single_frame`). Comparison in `outputs/h3-style-2026-12-04/index.html`.
  - **YuE2-3B Music Generation** (added 2026-12-09): `Comfy-Org/YuE2` `yue2_3b_bf16.safetensors` → `yue2_3b_fp16.safetensors` (7.3 GiB, 0 overflowing tensors) + `sheetsage2_bf16.safetensors` → `sheetsage2_fp16.safetensors` (1.3 GiB) via `setup/get-yue2.sh` & `setup/to_fp16.py`. Native ComfyUI core nodes; `v100_fp16` enables fp16 for both the YuE2 DiT and the AR LM / acoustic conditioning (`V100_YUE2_FP16=0` for fp32) plus a lossless CUDA-graphed Triton fast path (`setup/v100_fp16/yue2_fast.py`, `V100_YUE2_FAST=0` for plain fp16; added 2026-12-10, details in `OPTIMIZATIONS.md`). Runs on the 16 GB card (:8189, ~8.5–11.4 GiB VRAM; **45 s 48 kHz stereo song: ~14–16 s full ABC or direct warm / 26 s SheetSage2 cover; full 120 s direct song: 33 s**; was 59–94 s). 3 workflows: `YuE2 - Text to Music`, `YuE2 - Text to Music (direct, no ABC)`, `YuE2 - Music Cover (SheetSage2)`. Test script: `setup/yue2-test.py` (`--card` = the current preset). **2026-12-10:** sampling switched to the YuE2-RS-FTW-4.6B card's preset (ABC 0.98/0.95/50, music 0.92 / rep 1.3, `cfg_scale` 2.0, 48 steps `dpmpp_2m`) after an A/B against that 38-layer 4.6B model (ComfyUI v0.48 loads it; ~30 % slower, the user kept the 3B).
  - (DaSiWa Hybrid V4 finetune: tested 2026-10-30 and deleted. It's stock ref2va plus a tiny finetune, with no benefit over stock H3. Stock ref2va can also drive frame mode, a bit softer than fl2va. Details in `OPTIMIZATIONS.md`.)
- **Seeds** are set to randomize.
- **Rebuilding:** `python3 setup/make-workflows.py` (on the server, with ComfyUI running) regenerates them from the live node definitions.

## Discord bot

- **What it is:** a bot that lets friends use ComfyUI from Discord, with `/imagine` (18 image models across Anima, Krea 2, MOSS, Qwen 2.1, H3 stills and Ideogram 4.6 (+ Magic Prompt), plus `realDream` in owner DMs; optional SnapRef v1a/v2a/v2s `character` + `character_fit` (`cs` / `char` modes) or `style` transfer on Anima & H3 `h3`/`h3full`; `H3 · Image` T2I uses `H3ImageSigmaFix` `shift=1.75` by default), `/edit` (1–6 pictures on Qwen 2.1, H3 / `H3 · Image` or Ideogram 4.6), `/song` (YuE2-3B full-song music generation with vocals/instrumentals and optional SheetSage2 audio cover mode on the 16 GB card), `/video` (Pika H3 Flex, optional start/end images, `style` transfer (with `quality: normal/high` = 6 / 12 steps), and extra LoRAs), `/video_ref` (up to 5 references: pictures, 1 video, up to 3 sounds, plus optional `style` transfer with `quality: normal/high`), `/queue`, `/cancel`, and owner `/status`, `/free`, `/pause`, `/resume`, `/character_adapter`. Video and H3 models run on the 32 GB card (:8188); all other image models and `/song` run on the 16 GB card (:8189), with guarded fast-job work-stealing on the 32 GB card during bursts.
- **Where:** source in `setup/discord-bot/`, deployed to `~/discord-bot/` (venv installed). Setup steps, config and behavior are in `setup/discord-bot/README.md`.
- **Tested 2026-10-28 without Discord** (`test-graphs.py`):
  - All 9 models, all 5 shapes, plus full and hi-res quality.
  - A 5 s portrait H3 clip from a start image: 5m13s including reloading the models, 1.8 MB, audio OK.
  - 2026-10-29, Pika: start + end image 3m00 (`outputs/test_pika_first_last_5s.mp4`); picture + video with sound + sound 8m42 (`outputs/test_pika_ref_image_video_audio_5s.mp4`), VRAM peaked at the full 32 GB without an OOM, RAM at 30 GB + ~3 GB swap. Deployed and restarted the same day. Not yet tried from Discord itself.
- **Live since 2026-10-29** as "Purri Bot", running as the systemd service `v100-bot` (enabled at boot; logs in `journalctl -u v100-bot`).
- **Restarts are safe** (since 2026-10-29): the queue and the running job are saved to `state.json`. After a restart the bot re-queues waiting jobs and waits for the job ComfyUI is already running, then posts its result. **Again** buttons keep working because they look the request up in `jobs.jsonl` by job number. Tested with a job whose bot side was killed mid-run.
- **Anima rating tag:** without one, the Anima finetunes drift NSFW (nude on a harmless prompt), so the bot always adds a rating tag, `safe` by default. Even with `safe`, about half of short casual prompts still come out NSFW at fast quality (tested 2026-10-31; see `PROMPTING.md`). Fast stays at CFG 1 by choice, and the bot's help warns about it.
- **H3 start/end images:** the bot adds the frame-alignment line that the H3/Pika prompt guides want first (`h3_prompt` in `graphs.py`). Per-model prompt conventions are in `PROMPTING.md`.

## Power and temperature

- **Idle:** 34 W and 33C.
- **Long H3 runs at the default 250 W:** about 216 W average, peaking at 83C (the V100's thermal target) with brief power and thermal throttling.
- **At 220 W:** the same run is only 1.3% slower, peaks at 77C, and stops thermal throttling.
- **At 200 W (the limit since 2026-11-04):** the bot's Pika H3 job is 3.5% slower than at 220 W (17.4 vs 16.9 s/step) and peaks about 4C cooler (72 vs 76C). A kernel sweep from 140 to 250 W (`setup/plbench.py`) found 180–200 W the most energy-efficient, with speed dropping steeply below 180 W. LLM generation isn't affected by any limit down to 140 W. Details are in OPTIMIZATIONS.md.
- **Setting it:** `sudo nvidia-smi -pl 200`, which resets at reboot. Once `setup/headless.sh` has run, the `nvidia-power-limit` service sets it at every boot.
- **Fans (since 2026-11-25):** both shroud fan pairs are driven by an ARCTIC USB fan controller via `fancurve.service` (`setup/fancurve/`, in-process NVML polling + safety failsafes; see `COMMANDS.md`). Both cards under simultaneous 200 W GEMM load settle around 69 °C at ~55% (~11,000 rpm) with no thermal slowdown.
- **To revisit:** optionally re-test 200 vs 220 W / 250 W with `sudo ~/ComfyUI/venv/bin/python ~/plbench.py` (`--gpu 32` / `--gpu 16`) now that the active fan curve is in.
- **Continuous log (since 2026-10-29):** a cron job runs `templog.sh` every minute and takes 4 samples (every 15 s) to `~/templog/YYYY-MM.csv`: both V100s' GPU and HBM temperatures, power, load, SM clock, throttle reasons, lifetime ECC error counts / retired pages, shroud fan duty and RPM, CPU package temperature, load average and Wi-Fi signal. `templog-report.py [days]` prints a daily summary.
- **Details:** see `OPTIMIZATIONS.md`.

## Scripts in `setup/` (also in the server's home folder)

| Script | Purpose |
|---|---|
| `start-comfy.sh` | (re)start ComfyUI in tmux; extra args are passed through. `CARD=16` = the 16 GB card's one (:8189, tmux `comfy16`) |
| `start-comfy16.sh` | the same as `CARD=16 bash start-comfy.sh` (the bot's `small_start_script`) |
| `restart-bot-when-idle.sh` | restart the bot (USR1) once it has no jobs and both ComfyUIs are idle |
| `start-llm.sh <model.gguf>` | (re)start llama-server in tmux `llm` on :8080 with the V100 Qwen preset (its default, Qwen3.8-27B, was deleted 2026-12-22) |
| `archive/` | finished one-off scripts whose models or nodes are gone (pDMD, Regenerate-2K and MOSS-heal tests, Qwen4 v1.0 to v1.3 swaps); kept for reference, not runnable |
| `llm-test.py` | short and ~22k-token chat requests against :8080; prints server-side speeds |
| `h3-test.py [w h secs [steps]]` | queue one H3 job through the API and report timing |
| `run-h3-test.sh [w h secs [steps]]` | run `h3-test.py` while logging GPU/RAM/swap, then print peaks and the ComfyUI log |
| `h3img-test.py case …` | H3 as an image model or editor (one frame, needs the `h3_single_frame` node): `t2i_<name>` or edit cases on the Qwen test pictures; env knobs `MP`, `LORA=pika`, `VAE`, `WRAP=1`; results in `~/h3img/` |
| `grab-frames.py in.mp4 out.png` | 4-frame contact sheet plus brightness stats (catches black/NaN output) |
| `get-h3.sh`, `verify-h3.sh`, `dump-template.py` | H3 model download, verification, template dump |
| `v100-setup.sh`, `wifi-setup.sh`, `gpu-check.py` | initial server setup |
| `headless.sh` | run once with sudo: Wi-Fi power saving off, 200 W GPU limit with persistence mode, avahi (`v100.local`) |
| `host-polish.sh` | run once with sudo: disable unused Docker/containerd, sudoers rule for clean `v100-bot` restarts, fallback DNS (`1.1.1.1`, `9.9.9.9`) |
| `input-to-ssd.sh` | moved `~/ComfyUI/input` from `/mnt/hdd` to `/srv/comfyui-input` (boot SSD) so uploads don't wait for HDD spin-up |
| `templog.sh`, `templog-report.py [days]` | temperature/power/Wi-Fi log every 15 s from cron (`* * * * * bash $HOME/templog.sh`), daily summary |

## Open items

- ~~**4-step turbo LoRA**~~: tested (too soft), then replaced by Pika H3 Flex (6 steps) on 2026-10-29.
- ~~**RAM upgrade to 64 GB + NVMe + PWM fan curve**~~: all installed (NVMe 2026-11-10, 64 GB RAM + 16 GB V100 2026-11-24, ARCTIC `fancurve` 2026-11-25).
- **Anima VAEs:** if wanted, download the Civitai VAEs in a browser, drop them in the project folder, then copy them to `models/vae/` and check their SHA-256 against Civitai's listing.
- **LLM tuning:** MTP is enabled (`32 -> 53 tok/s`); Q5 (`bartowski Q5_K_M` or `unsloth UD-Q5_K_XL`), `--spec-draft-p-min` gating, and Gemma 4 26B-A4B / 31B remain optional tests if LLM usage picks up.
- **Gemini runbook (`Below is the consolidated, agent-re.txt`):** treat with caution.
  - Its cu124 torch / xformers 0.0.29 pins are wrong for this box.
  - Its "scrubber" script is unnecessary.
  - The FearL0rd flash-attention node is unverified.
- **Longer clips and other LoRAs:** these may push other layers past fp16. If a video comes out black, run once with `V100_FP16_DEBUG=1`.
