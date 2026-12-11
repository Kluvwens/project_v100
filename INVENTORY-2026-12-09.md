# V100 server file inventory (2026-12-09)

Scan of `alara@v100.local`; the only changes made were the lynnreal VAE move and the `qwen3vl_8b_fp16` deletion noted below. Sizes are from `du`/`find` (GB = 10^9 bytes for single files).

## Disks

| Device | Model | Mount | Size | Used | Free | Holds |
|---|---|---|---:|---:|---:|---|
| sda (LVM) | Samsung SSD 840, 500 GB | `/` | 455G | 18G (4%) | 419G | OS, `/srv/comfyui-input` (589 MB, 445 files) |
| nvme0n1p1 | Samsung 970 EVO Plus 1 TB | `/mnt/nvme` | 916G | 450G (50%) | 467G | `/home`, `swap.img` (49G) |
| sdb1 | WD10EZEX 1 TB HDD | `/mnt/hdd` | 916G | 110G (12%) | 807G | LLM files (99G), ComfyUI output (5.2G+), tests (2.5G), `models/vae` (3.9G) |

Disk figures rechecked 22:42 server time. NVMe use went 418G → 398G after the cleanup below, then up to 450G from the Magic Prompt build (next section).

## Home folder (`/home/alara`, on NVMe)

| Folder | Size | What |
|---|---:|---|
| `ComfyUI/` | 276G | models 270G, venv 8.1G; `output` → `/mnt/hdd/comfyui-output` (2,827 files, 5.2G), `input` → `/srv/comfyui-input` |
| `models/llm/` | 84G | LLM weights (below) |
| `.cache/` | 5.3G | almost all pip cache |
| `llm/` | 2.5G | engines: llama-volta 1.2G, ninfer-v100 1.1G, ninfer-src, tools, eval JSON/MD |
| `ideogram46/magic/` | 52G | **work in progress in another chat (22:30–22:40):** Magic Prompt LoRA merged into the 8B encoder: `hf/` shards 17.5G, `magic-f16.gguf` 16.4G, q8_0 8.7G, q6_k 6.7G, q4_k_m 5.0G, mmproj 1.2G; a test llama-server on :8090 was running |
| `dl/`, `ideogram46/` (rest), `h3attn/`, `h3image-tools/`, `qi21-omni/` | ~2.2G | downloads, Ideogram install, attention kernel, tool repos |
| `discord-bot/` | 498M | venv 184M + seven `test-out.*` regression folders (~45 MB each) |
| `discord-bot.bak-202611{25,29}`, `-202612{04,05,09}` | ~1.6M | five bot backups |
| ~25 test/page folders (`h3-style-test`, `bot16test`, `vae3-page`, `snapref-*`, …) | ~0.5G | old test outputs and compare pages |
| 28 symlinks (`h3sheets*`, `qi21-*`, `baseline-*`, …) | — | point to `/mnt/hdd/tests/*` |
| ~150 loose `*.sh` / `*.py` | small | start scripts (`start-comfy*.sh`, `start-strata.sh`, `start-ninfer*.sh`, …), test/bench scripts, converters, 6 `v100_fp16*.py` / `snapref.bak*` copies |

## ComfyUI models (270G)

**diffusion_models (167G)**

| File | GB |
|---|---:|
| minimax_h3_fl2va_pruned_fp8_scaled | 21.0 |
| minimax_h3_ref2va_pruned_fp8_scaled | 21.0 |
| minimax_h3_image_pruned_fp8_scaled | 21.0 |
| kroma-v0.3.1-turbo-opd_fp8_scaled | 13.8 |
| Wulver_v0.5_fp8_e4m3fn | 12.8 |
| kromoss_fp16 | 10.2 |
| moss_image_sft_fp16 | 10.2 |
| pornmaster_moss_mix_v2_fp16 | 10.2 |
| ideogram_4.6_fp8_scaled | 9.3 |
| noctQUncensoredRealismBuiltOn_v40Base_fp8 | 7.3 |
| qwen_image_2.1_fp8_scaled | 7.1 |
| qwen-image-2.1-step90000-FP8-comfy | 7.1 |
| redqw21_unlocked_v2_fp8 | 7.1 |
| animaika_v49, novaFurryAM_v30, novaOrangeAM_v30A, rdbtAnima_v30BaseSma, realDream_animaV5 (fp16) | 4.2 each |

**text_encoders (47G):** qwen3vl_32b_minimax_h3_nvfp4_awq 15.7, qwen3vl_8b_fp8_scaled 10.6, qwen3.5_9b_fp8_gptq 9.9, qwen3vl_8b_nvfp4 7.5, qwen3vl_4b_fp8_scaled 5.2, qwen_3_06b_base_fp16 1.2

**loras (20G):** chroma-h3-comfyui 2.9; pika_h3_flex fl2va / ref2va 2.0 each; qwen21_furry_enhancer_v1.5 + `_split` 1.4 each; kromoss_8step_dmd2 1.2; moss_image_sft_4step_v2.0 1.2; qwen_image_2.1_turbo split 1.0 / avg_rank_178 0.9; ideogram magic_prompt 0.8; chatrlabs omni v0.1 + turbo-8step 0.7 each; HMNSFW-Extreme-Realism, furry_lora_epoch31 0.6 each; snapref v1a / v2a / v2s_pre1 0.4–0.5 each; smaller: FRIEREN_H3, NSFW_ANIME_H3, MysticXXX (2), p_q_image_2.1_6_steps, anima_ref_adapter_v2, Style_transfer latetame2, anima-turbo, rdbt moss LoRA

**vae (7G on NVMe):** minimax_h3_lynnreal_light 3.9 (moved to `/mnt/hdd/models/vae/` 2026-12-09, symlinked back), minimax_h3_sol 3.6, minimax_h3_image 1.2, texture_fix (Qwen 2.1) 0.7, h3 audio 0.6, flux2-vae 0.3, qwen_image_vae 0.3, flux2-vae_small 0.2

**checkpoints (7.3G):** yue2_3b_fp16 7.8 · **audio_encoders (1.3G):** sheetsage2_fp16 1.4

**custom_nodes:** ComfyUI-Anima-Ref-Adapter, ComfyUI-SnapRef, ComfyUI-SPEED-Sampler, H3-ImageSigmaFix, h3_single_frame, v100_fp16

## LLM files (183G across NVMe + HDD)

| Path | GB |
|---|---:|
| NVMe `~/models/llm/qwen4-unbound-ninfer/…q4km-vision.ninfer`: **v1.0, the default** (`start-ninfer.sh`). **Since 2026-12-10 evening this is v1.2**; v1.0's `.ninfer` moved to `/mnt/hdd/llm/qwen4-unbound-v1/`. **Since 2026-12-11 it is v1.3**; v1.2's `.ninfer` moved beside its GGUF in `/mnt/hdd/llm/qwen4-unbound-v1.2/`, and the v1.3 GGUF (23.2) is in `/mnt/hdd/llm/qwen4-unbound-v1.3/` | 25.0 |
| NVMe `…/qwen4-unbound-ninfer/…ninfer.ngram` | 21.8 |
| NVMe `~/models/llm/inkling2-unbound-ninfer/inkling2-mini-unbound-v31.ninfer` (+ dflash2 1.0) | 23.9 |
| NVMe `~/models/llm/Qwen3.8-27B-Q4_K_M.gguf` | 17.4 |
| HDD `/mnt/hdd/llm/qwen4-unbound/` (symlinked from `~/models/llm/qwen4-unbound`): **v1.0 GGUFs for Strata** (`start-strata.sh`), Q4_K_M 23.2, engram-Q8_0 21.8, mmproj 0.6 | 45.6 |
| HDD `/mnt/hdd/llm/qwen4-unbound-v1.1/`: **v1.1 archive**, Q4_K_M GGUF 23.2, ninfer 25.0 (runs with `EXTRA_ARGS=--ngram-volume`). **Deleted 2026-12-10**; replaced by `/mnt/hdd/llm/qwen4-unbound-v1.2/` (the v1.2 GGUF, 23.2; its `.ninfer` became the NVMe default the same evening) and `/mnt/hdd/llm/qwen4-unbound-v1/` (the v1.0 `.ninfer`, 25.0, `.ngram` symlinked to the NVMe one) | 48.2 |
| HDD `/mnt/hdd/llm/1cat/` (vLLM cu128 venv + wheel) | 11 |

So v1.0 runs from the NVMe (ninfer). The HDD holds the v1.0 GGUF copy for Strata (moved there 2026-12-09) and the v1.1 archive. No file is a plain duplicate.

## Enabled custom services

`v100-bot`, `fancurve`, `nvidia-power-limit`, `wifi-watchdog`, `wifi-powersave-off`, `avahi-daemon`, `lm-sensors`

## Things that may be worth cleaning (not touched)

- `/mnt/hdd/llm/1cat` (11G): vLLM **cu128** build, which can't run on sm_70.
- `~/.cache/pip` (5.3G).
- ~~`text_encoders/qwen3vl_8b_fp16.safetensors` (17.5G)~~: nothing referenced it; deleted 2026-12-09 (NVMe now 398G used / 519G free). `qwen3vl_8b_nvfp4` is **in use** by every Qwen 2.1 graph (bot `/imagine` + `/edit`, sidebar workflows); Ideogram uses `qwen3vl_8b_fp8_scaled`.
- Keep (user, 2026-12-09): both furry enhancer files, both Qwen 2.1 turbo LoRAs, the lynnreal VAE.
- `discord-bot/test-out.*` older runs (~280M) and bot backups.
