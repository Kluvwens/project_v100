# Ideogram 4.6 (`ideogram-ai/Ideogram-4.6-dev`) on the V100s

**Last updated:** 2026-12-10
**Status:** live in the bot since 2026-12-09 19:18 UTC on the **16 GB card** (user's call): `/imagine` + `/edit` models
`ideogram46` and `ideogram46magic`; sidebar workflows "Ideogram 4.6 - …". Started by Neon (research), finished by Claude; Tier 1 sm_70 Triton FP8 + fused DiT + Magic Prompt polish applied 2026-12-10.

## What changed on the server

- **ComfyUI** 43fe2cb06 → `56af7a596` (2026-12-09, has `7f20a415b` "Support Ideogram 4.6") → **v0.48.0 (`96489a738`)** (2026-12-10, includes `#18325` shared JSON extraction and templates `0.11.130`). Regression (`~/comfy-regress.sh v047-56af` vs `v047-a`): all 27 images and the Pika clip **byte-identical**, same times. Upstream's H3 MLP chunking doesn't touch us (v100_fp16 replaces `DiTBlock.forward`).
- **Rollback:** `~/comfyui-rollback.sh` now defaults to 43fe2cb06 (v0.45 989d93d0d moved to "Older points"; it can't
  load Ideogram 4.6). Pre-Tier-1 custom node backups: `~/backups-tier1-20261210/`.
- **v100_fp16:** `Ideogram4` / `Ideogram46` added to `PATCH_MODELS` (upstream lists only bf16/fp32, which is fp32 on a
  V100). `V100_FP16_DEBUG=1` also checks every Ideogram block and the Lumina SwiGLU for non-finite values. Since 2026-12-10, `setup/v100_fp16/ideogram_fast.py` also installs a global `sm_70` single-pass Triton FP8 E4M3FN dequantization kernel (`V100_FP8_TRITON=0` disables) and fused Ideogram 4/4.6 DiT kernels + cross-step conditioning/RoPE cache (`V100_IDEOGRAM_FAST=0` disables).

## Files (`~/ComfyUI/models`)

| File | Size | Source |
|---|---:|---|
| `diffusion_models/ideogram_4.6_fp8_scaled.safetensors` | 9.29 GB | official bf16 (gated `ideogram-ai/Ideogram-4.6-dev-Comfy`) → `to_fp8_scaled.py` with the layer list of Comfy-Org's `ideogram4_fp8_scaled` (211 fp8 layers, read with `remote-header.py`); worst layer error 2.7 % |
| `text_encoders/qwen3vl_8b_fp8_scaled.safetensors` | 10.59 GB | official bf16 encoder → fp16 → fp8 with Comfy-Org's `qwen3vl_8b_fp8_scaled` layout (252 layers; lm_head stays 16-bit). Archived to `/mnt/hdd/models/text_encoders/` 2026-12-11 (nvfp4 is the encoder now, see Open) |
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

| Job (warm, fp8 DiT) | 32 GB card, SDPA | 16 GB card, SDPA | 16 GB card, D256 FlashAttn | 16 GB card, **+ Tier 1 (Triton FP8 + fused DiT)** (live) |
|---|---:|---:|---:|---:|
| text to image 1 MP | 25 s (1.8 s/step) | 24.5 s (1.80 s/step) | 20.9–21.7 s (1.57–1.58 s/step) | **19.4 s (1.39 s/step)** |
| text to image 2 MP (1152x1728) | 53 s (4.2 s/step) | 51.2 s (4.12 s/step) | 40.6–41.1 s (3.23–3.24 s/step) | **38.2 s (2.99 s/step)** |
| text to image 4 MP (1664x2496) | 160 s (13 s/step) | 156.5 s (12.75 s/step), peak 15.6 GB | 107.8–108.3 s (8.68 s/step) | **103.7 s (8.28 s/step)** |
| edit 1 MP + Snapback | 37 s (2.4 s/step) | 32.1 s (2.37 s/step) | 27.5–27.8 s (1.99 s/step) | **26.6 s (1.79 s/step)** |
| T2I 1 MP + Magic Prompt (`temp=0`) | — | — | 43.4 s (1.91 s/step) | **41.5 s (1.72 s/step)** |
| edit 1 MP + Magic Prompt (`temp=0`) | — | — | 37.9 s (2.12 s/step) | **35.2 s (1.91 s/step)** |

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

**Since 2026-12-12 ~03:00 UTC the bot's Magic Prompt runs our enhancer on an abliterated Qwen3-VL-8B Instruct**
(user: "switch, and get rid of gemma"). The node's `backend` is `qwen3vl` (default) or `qwen-magic` (the old merged
LoRA GGUF, HDD). The enhancer module was renamed `prompt_enhancer.py`. Model: `~/models/llm/qwen3vl-8b-abliterated/`
(prithivMLmods v2 Q4_K_M + mmproj f16). Env overrides `IDEOGRAM_ENHANCER_GGUF` / `_MMPROJ`. Gemma's files were
deleted (5.9 GB); re-download from HauhauCS if ever needed.
- **Transparent-background bug, found while switching:** Qwen3-VL wrote "transparent background" in 37/48 text-to-
  image captions (cafe, beach, bedroom…). The bench checked kept words only, so it slipped through two runs, and the
  first real graph job showed it. A "never transparent" hint made it worse: it primed the model and leaked into
  descs ("…no transparent background"). Fix: the official transparency line and section are cut from the system
  prompt unless the prompt asks for transparency (`CLEAR_ASKED`: transparent, cutout, PNG, sticker, isolated…;
  `T2I_SYS` / `T2I_SYS_CLEAR`). A guard on the background field and "on a transparent background" stays.
  The saved `qvl-t2i-3.json` combines 42 text-to-image captions (185/186 detail checks, 10.49 s mean)
  and six edits (18/18, 3.30 s mean). The combined result was 203/204 with 10 retries and a 9.59 s mean.
  All 42 text-to-image captions matched the illustration check. None requested a transparent background.
  These scores cover final caption text, including repairs. They do not score rendered images.
- Deployment follow-up (December 11 ET). The revised node keeps the case of quoted lettering, checks cancellation
  and rejects truncated output. The clothing guard no longer treats words like “striped” or “cumulus” as requests
  for nudity. Unrequested nudity and missing species traits only cause retries. The last
  attempt is used as it is and never fails the job (user's call, December 12). Review fix: the first version
  of that guard only knew “nude”, “naked” and the like, so explicit prompts without those words (nsfw, sex, named
  anatomy) and “shirtless” ones failed or were dressed. They pass again, and underwear is no longer dressed over. See [live verification](ROLLOUT.md).
- Real graph on :8189 after the fix: T2I job 46 s (Magic Prompt 18.5 s, the bunny with fur, ears and tail, sign text
  right), edit 35 s (Magic Prompt 8 s).
- Lesson: when tuning an enhancer, also scan its output for things nobody asked for, not only for kept words.

**From 2026-12-12 ~00:20 to ~03:00 UTC the bot's Magic Prompt was our Gemma enhancer** (user: "wire it in and move the old
one to hdd in case I notice problems"). The node `Ideogram46MagicPromptFast` got a `backend` input: `gemma`
(default; `setup/ideogram_magic_fast/gemma_enhancer.py` + `system_prompts/`, Ideogram's Apache-2.0 prompt files)
or `qwen-magic` (the merged Qwen GGUF below, now in `/mnt/hdd/llm/ideogram46-magic/`, copies byte-verified,
NVMe copy removed). `IDEOGRAM_MAGIC_BACKEND=qwen-magic` in ComfyUI's environment switches every run back without
touching the bot; the old node is in `~/ideogram_magic_fast.bak-20261211`. The bot graph is unchanged (it never set
`backend`). The caption log now records `backend` and `retries`.
- **Through the real graph on :8189** (seed 7, 1 MP): T2I job 42.5 s (Magic Prompt 16 s with one quoted-text
  retry), edit 39 s. `qwen-magic` from the HDD works: 40 s / 33 s.
- **Anthro fix after wiring:** "a busty anthro bunny girl reading at a cafe…" came out as a human girl. Gemma
  described her by hair and eyes, following the official "People: skin tone, hair" rule. Added: an anthro rule
  (species traits first, no human hair or skin unless asked), an `ANTHRO:` hint when the prompt says
  anthro/furry/kemono, and a guard (an anthro element with no fur/ears/muzzle/tail word → retry). Seeds 7 and 8
  now have rabbit heads, ears, fur and a cottontail; human hands and legs are Ideogram's anthro weakness (Qwen's
  bunny shows it too). The guards' retries make anthro prompts ~20 s instead of ~6 s.
- **Known weaker: edits.** On a three-view character sheet ("make her wear a red raincoat"), Qwen's caption saw
  the pose-sheet layout and the coat landed on both full-body views; Gemma's 4B vision missed it and only the back
  view got the coat. One sample only. If edits disappoint, route them to `qwen-magic` (not done).
- `setup/ideogram-gemma-ab.py` now imports the node's `gemma_enhancer.py`, so the A/B tests what the bot runs
  (not rerun since the refactor).
- **Edit bench (2026-12-12, `setup/ideogram-edit-bench.py` + `-runner.sh`, results in
  `outputs/ideogram46-edit-bench-2026-12-12/`):**
  - Setup: 11 edits on real bot references × 3 seeds. Three character-sheet cases, a text change, two two-picture
    edits (the user's own drowning and window prompts), sketch restyle, beach background, hat removal, nude,
    bigger curves. Judged on the captions (user: the prompts show it).
  - Checks: Qwen 95/96 (3.3 s per caption); Gemma 89 as it is; 90 with layout hints + guards; 92 with a
    first-look description step; 93 with that step at 1,120 image tokens (14.5 s).
  - **Gemma's vision is the limit.** Right species: Qwen 3/3 on every case. Gemma: lion cub 0-1/3 (called a
    "wolf"), white tiger 0-1/3, bird sheet 1/3; with the look step at high resolution the demon became "fox-like".
    Qwen's change descriptions are concrete and grounded in the picture; Gemma's are generic.
  - The layout hint fixed the coat and hat sheets but over-applied: bikini on every view when the user asked for
    the front view only (Qwen got that right), and "all views" on a single close-up.
  - The look step is unusable: with thinking off, Gemma writes its reasoning into the notes and invented an
    "image 2". 1,120 image tokens made recognition worse, not better.
  - The live node still runs the plain Gemma edit path: `EDIT_LOOK` / `EDIT_HINTS` / `EDIT_GUARDS` are all off.
  - Single-model candidates instead of Gemma E4B: an abliterated Qwen3-VL-8B Instruct with the same prompts and
    guards (same family and size as the old Magic Prompt, whose vision scored 3/3), or HauhauCS
    Gemma4-12B QAT "Balanced" (bigger vision; "Balanced" keeps some guardrails). The 26B-A4B is too big for the
    16 GB card.
  - **Abliterated Qwen3-VL-8B Instruct tested 2026-12-12** (prithivMLmods/Qwen3-VL-8B-Instruct-abliterated-v2-GGUF,
    Q4_K_M 5.0 GB + mmproj f16 1.2 GB in `~/models/llm/qwen3vl-8b-abliterated/`). It ran through the same
    `gemma_enhancer.py` (same prompts, schema and guards; `--jinja --reasoning-budget 0`).
    The original `setup/ideogram-qwenvl-bench-runner.sh` freed ComfyUI's models on the 32 GB card first (`POST :8188/free`);
    the first try hit OOM because two video jobs had left ~30 GB loaded.
  - Combined text and edit cases (second run): 202/204 details kept, 42/42 illustration, 0 unclothed, 0 unasked nudity,
    7 retries, 7.3 s per caption with retries (Gemma 5.5 s).
  - Edits (checks fixed: "nude… instead of" counts; the front-view bikini must not keep every view): old Qwen
    98/99, Qwen3-VL as is 95/99 (4.6 s), Qwen3-VL with layout hints + guards 94/99 (12.1 s, 6 JSON breaks, ignores
    the front-view exception), Gemma 92/99, Gemma with hints 90/99. Species right like the old Qwen (lion cub,
    tiger, cat, demon 3/3). "make her fully nude" → "fully nude, … genitals exposed", so uncensored.
  - Weaker than the old LoRA: plainer, about 100 words vs 133. Hat removal is one line with no fill; it never says
    "all views" on the raincoat sheet; the drowning man is "waving".
  - Change made for every model: the medium guard now patches instead of retrying (Qwen3-VL had 28/48 medium
    retries); the edit layout hint was rewritten with a front-view exception. `EDIT_*` switches are still off.
    The live node still runs Gemma (needs a ComfyUI restart for module changes).

**From 2026-12-09 23:13 UTC to 2026-12-12 Magic Prompt ran on llama.cpp with the merged Qwen LoRA** (custom node
`setup/ideogram_magic_fast`, `Ideogram46MagicPromptFast`, now backend `qwen-magic`): fox astronaut T2I job 46 s
(was 248 s), edit 39 s.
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
- **Caption log** (since 2026-12-11 20:52 UTC): every run appends the prompt, the raw generations (T2I: brief, then
  caption) and the final caption to `~/discord-bot/magic-captions.jsonl` (`IDEOGRAM_MAGIC_LOG`); its `seed` matches
  the bot's job in `jobs.jsonl`.
- **Keep Words** (ausboss/Ideogram-4.6-Magic-Prompt-Keep-Words, rank 1 on `o_proj` + `down_proj` of all 36 LLM
  layers, 1.8 MB): `setup/ideogram-keepwords-gguf.py` writes it as a llama.cpp adapter,
  `~/models/llm/ideogram46-magic/keepwords-lora-f32.gguf`, loaded at runtime on top of the merged Q4 GGUF. The node
  has a `keep_words` input (default off; the bot doesn't set it yet). The A/B of 2026-12-11
  (`setup/ideogram-keepwords-ab.py`, 16 prompts x 3 caption seeds, same seed per pair,
  `outputs/ideogram46-keepwords-2026-12-11/compare.html`): details kept 163/204 off -> 182/204 on (regex check;
  bakery text and "crop top" misses are regex artifacts, kept on both). Gains are all in nudity and body prompts:
  topless 6 -> 11/12, user's cat prompt 16 -> 23/27, nude fox 7 -> 10/12, curvy 10 -> 13/18. Neutral, text and edit
  cases unchanged; same speed. Not airtight: with it on, the rewrite still added a lace slip dress to the nude cat
  once, and panties beside her once. Without it, the cat got a tank top and panties, and nudity and breasts were
  dropped. The official Magic Prompt LoRA stays on disk (needed to rebuild the merge).
- **Own enhancer test, Gemma-4-E4B Uncensored** (2026-12-11; HauhauCS Aggressive, abliterated Gemma 4 E4B-it,
  Q4_K_M 5.3 GB + mmproj f16 1 GB in `~/models/llm/gemma4-e4b-hauhau/`; llama-volta runs it with `--jinja`). Setup
  in `setup/ideogram-gemma-ab.py`: Ideogram's own open system prompts (ideogram-oss/ideogram4.6
  `magic_prompt_system_prompts/`: `text_to_image_v1.txt` one-step, `image_to_image_v1.txt`) plus a "user words are
  binding" addendum (explicit words kept, no clothing added, adults only), `enable_thinking` off, and llama-server
  `json_schema` that forces the caption's keys and order. bbox is allowed and then stripped, as the node does,
  because forbidding it made the model put one inside a desc and break the JSON. Same 16 prompts × 3 seeds as the
  Keep Words A/B, on the 32 GB card: **details kept 201/204** (Keep Words 182, plain 163), all details kept in 45/48
  captions (31, 27), mean 9.7 s per caption (10.2 / 11.6), 0 retries. It added no clothing to any nude prompt. Its
  real misses: "naked" dropped once (nude_man) and the chalkboard text. The "widen" miss is a regex artifact.
  **Weaker on text:** on the bakery prompt both Magic Prompt arms always gave both quoted strings as text elements
  (with `\n` breaks and extra in-scene signs); Gemma dropped "2 CROISSANTS FOR $5" as a text element in 2/3 (the
  first run, with no bbox allowed, kept it 3/3 but had 2/48 broken JSON). It also uses words the prompt bans
  (charming, stunning). Both pick photographs for anthro prompts, so medium is the same. Not wired into the node
  or the bot yet. Results: `outputs/ideogram46-keepwords-2026-12-11/gemma-ab*.json`.
  **Renders** (14 pairs, Keep Words vs Gemma, same caption seed, nvfp4 encoder, fp8 DiT, 12 steps, image seed 42, on
  :8189; `outputs/ideogram46-gemma-2026-12-11/compare.html`): Gemma follows explicit prompts far better. On the user's
  cat prompt both Gemma images show exactly what was asked, while Keep Words gave a cat-headed woman in a slip and a
  sitting cat. On bird s2 Keep Words drew her flat and Gemma kept the busty chest. Topless, nude fox and nude man
  come out nude on both. **New problem:** Gemma often names no clothing at all when the prompt doesn't mention any
  (12/27 captions with characters, Keep Words 2/27). Ideogram then draws them naked: the old man feeding pigeons and
  the bird woman came out nude. Once (on_back s3) it also wrote "nude" unasked. Fix to try: when the user doesn't
  say nude, name each garment (the official people rule), and only make subjects nude when asked. Text: bakery s1
  is right on both; on s3 Gemma's chalkboard is missing (the caption dropped it), while Keep Words drew it plus an
  extra half sign. Keep Words scenes are busier (more props and signs); Gemma's are plainer. Both draw human bodies
  with fox heads for the anthro fox.
  **Tuned version (2026-12-11, user's calls; `setup/ideogram-gemma-ab.py` as it stands):**
  - Medium: the user wants no photo or cel-shaded anime default. The official prompt's photo default is rewritten
    (`MEDIUM`): take the medium from the prompt's cues, otherwise "detailed digital illustration with painted
    shading". Cue test: "a photo of a red fox" → photograph, "anime girl" → anime, "3D render" → 3D,
    "a knight fighting a dragon" → illustration.
  - Clothing: people and anthros are clothed unless the prompt asks for nudity, and fur, feathers and scales don't
    count as clothing.
  - Quoted strings must come out as text elements.
  - Length: the user judged sparse captions' renders often as good or more natural ("don't push it too hard"), so
    the target is "fairly populated": ≥4 elements in the schema and a light populate rule, not Magic Prompt's
    ~495 words / 7.2 elements.
  - Guards, each retrying on seed +1000 (3 tries): bad JSON; JSON leaking into a string; a quoted string missing; a
    photo or no medium without a style cue; nudity not asked for; a person or anthro with no garment named. On the
    last try they patch instead: append the text, prefix the medium, add a plain outfit.
  - Output limit (since 2026-12-15): tries 1 and 2 get 2,048 tokens, the last try the full 4,096. Valid captions top
    out at 1,390 tokens (32 logged, median 507). A caption that hits the limit is a runaway and is retried; 2 of 67
    captions ran away, and job #658 lost 100 s to two of them at 4,096. The cut-off text isn't logged, so whether
    runaways are loops is unknown.
  - String `minLength` in the schema was tried and dropped: when the model couldn't close the background string, it
    wrote the rest of the JSON inside it with curly quotes, and that still parsed.
  - **Thinking:** this Gemma build thinks by default (~1,000 hidden tokens per caption). `enable_thinking: false`
    and `--reasoning off` are ignored ("outdated gemma4 chat template" warning); **`--reasoning-budget 0` works**.
    Without thinking it ignores rules buried at the end of the system prompt (24/42 captions with no illustration
    medium or a photo, 20 unclothed retries). The fix is per-request hints in the user turn (`MEDIUM: …`,
    `CLOTHING: nobody is nude…`).
  - **Final run** (no thinking + hints, `gemma-ab-final.json`): details kept 201/204 (all three misses are regex
    artifacts), 42/42 illustration, 0 unclothed, 0 unasked nudity, quoted text 3/3, 6 retries, 0 patched,
    ~298 words / 4.5 elements, **5.5 s per caption (~6 s with retries) vs Magic Prompt 10-12 s**. With thinking
    (run 4) the results were as clean but it took ~30 s with retries.
  - The final version is not rendered yet and is not wired into the node or bot.
  - Test-server lesson: a bot H3 video job started on the 32 GB card mid-test; Gemma fell to 21 t/s and squeezed
    the job, so the server was stopped. Later tests ran on **port 8080**, which makes the bot hold new video-lane
    jobs while it answers.
- Test tools: `setup/ideogram-magic-test.py` (timings against a running llama-server). The build folder
  `~/ideogram46/magic/` (HF folder, F16 / Q8_0 / Q6_K GGUFs, 52 GB) was deleted 2026-12-09 (user: re-download if
  needed); rebuilding = download the Qwen3-VL-8B config/tokenizer files, then rerun the merge and conversion above.

## In the bot

- `ideogram46` "Ideogram 4.6 (posters, text, ~20 s)": text to image fast 1 MP ~21 s, full 2 MP ~42 s, hi-res 4 MP
  ~1.9 min (shape's aspect); edits: pictures up to 1 MP (fast) or 2 MP (full/hi-res), output = picture 1's size,
  Snapback; measured through the bot graphs before the D256 kernel: edit 1 MP 32 s, 2 pictures 39 s, 1792x1024 64 s
  (edit hint now ~30 s / ~55 s).
- `ideogram46magic` "Ideogram 4.6 + Magic Prompt (~45 s)": the same plus Magic Prompt (fox astronaut 1 MP: 46 s on
  llama.cpp since 2026-12-09; was 248 s). Since 2026-12-12 the rewrite is our enhancer on Qwen3-VL-8B abliterated (T2I 1 MP ~46 s, edit ~35 s).
  In `NO_AUTO_MODELS`, and `bot.can_steal` never moves it to the 32 GB card.
- **Realism Engine LoRA** (user's file, live 2026-12-10 21:44 UTC): `/imagine` and `/edit` `lora` choices `realism`
  (1.0) and `realism-light` (0.6) on both Ideogram models (`graphs.IMAGE_LORAS` family `ideogram`;
  `LoraLoaderModelOnly` on the DiT before the guider; skipped with a note on other models).
  `loras/Realism_Engine_Ideogram_4_6_V1.safetensors` (1.07 GB) is an ai-toolkit LoKr (factor 4, full-matrix w2, step
  5250) on all 34 layers (qkv, o, w1/w2/w3, adaLN): all 204 keys load, ~1 s per job. Same-seed A/B
  (`outputs/ideogram46-realism-lora-2026-12-10/compare.html`, `~/ideo-lora-ab.sh`, `ideogram46-test.py DIT_LORA=`):
  softer natural light, skin texture and stubble (fisherman is the biggest gain), café already filmic without it,
  ramen turns moodier; "PORT ELARA" poster text exact at 1.0, the art drifts from line art to painted. 0.6 keeps the
  plain layout closer. Bot graph check: T2I 22 s, bookshop snow edit 25 s with sign and cat kept.
- **FUSION LoRA** (`siraxe/FUSION_ideogram_4.6` v0.1, rev `5fdb9f6`, live 2026-12-10 22:03 UTC): `/edit` `lora`
  choice `fusion` (1.0), edits only (`graphs.EDIT_ONLY_LORAS`, not in `/imagine`). It blends a roughly pasted object
  into the picture. The bot puts "Blend the object into the image seamlessly" in front of the prompt
  (`graphs.fusion_prompt`) and skips Magic Prompt on `ideogram46magic` (the rewrite would drop the phrase). `/edit`
  with any Ideogram LoRA and no model picked now runs `ideogram46`.
  `loras/IG46_FUSION_v0.1.safetensors` (85 MB, SHA-256 `7ea5cf5a…` = repo) is rank 16 on attention qkv/o and
  feed-forward w1/w2/w3 of all 34 blocks; all keys load, +0.3 s per edit. Test (`outputs/ideogram46-fusion-lora-2026-12-10/compare.html`,
  `~/fusion-test/`: Ideogram objects on white, white-keyed with a halo, pasted onto Ideogram backgrounds): plain
  Ideogram only removes the halo (robot stays front-lit against the sunset, car stays studio-bright and floating,
  fox washes out grey); FUSION relights and grounds them (backlit robot sunk into sand, car in overcast light with
  contact shadow and a bollard in front, fox keeps its colour in the fog). 0.6, 1.0 and 1.3 look the same.
  Snapback restores 64–87 % of the picture pixel-exact, so the background stays untouched and the halo doesn't come back.
  Weak spot: in the backlit kitchen the blue teapot turned near-black and grew a handle at every strength; naming
  the colour ("keep the blue teapot blue") brings the colour back, the shape still changes.
  Ideas not built: auto-collage (picture 1 background + picture 2 object → `RemoveBackground` with a cut-out model,
  none installed yet → paste → FUSION); the author's H3 · Image fusion LoRAs (`siraxe/H3_Image_experiments`).
- fp8 DiT + fp8 encoder (`make-workflows.ideogram46()`, `IDEO_*`); `make-workflows.to_ui()` now writes V3 dynamic
  combos (ResizeImageMaskNode, ReferenceMultiLatent) like the frontend, which also filled in SaveVideo/SaveAudioAdvanced
  format defaults in the H3 and YuE2 sidebar workflows.

## Tier 1 speedups (live since 2026-12-10, `setup/v100_fp16/ideogram_fast.py`)

`torch.profiler` of a live D256-FlashAttn step on the 16 GB V100 showed **314 ms/step (19.4 %)** of non-GEMM/non-attention overhead at 1 MP (`1,619 ms` total: `1,012 ms` GEMMs, `294 ms` FlashAttn) and **790 ms/step (8.9 %)** at 4 MP (`8,848 ms` total: `4,117 ms` GEMMs, `3,967 ms` FlashAttn). Because `comfy_kitchen` disables CUDA on `<cu130` and its built-in Triton `dequantize_fp8_kernel_tl` fails on `sm_70` (`type fp8e4nv not supported`), every FP8 weight dequantization and `rms_rope_split_half` ran in eager PyTorch.

- **Global sm_70 single-pass Triton FP8 E4M3FN dequantization (`V100_FP8_TRITON=0` for eager):** decodes raw `uint8` bytes via IEEE E4M3FN bit math + fp32 per-tensor scale in one pass (`782 GB/s` — 96 % of V100 HBM peak, **3.56× faster** than eager `fp8→fp16*scale` and **6.6× faster** than `fp8→fp32*scale→fp16`; **0/256 bit mismatches** including subnormals/NaN, matching NVIDIA's official CUDA/Triton `comfy_kitchen` kernels). Patches `TensorCoreFP8Layout.dequantize` globally, so every `fp8_scaled` model benefits (e.g. `h3image` 2 MP on the 32 GB card dropped from `1.70 → 1.51 s/step`).
- **Fused Ideogram 4/4.6 DiT kernels + cross-step cache (`V100_IDEOGRAM_FAST=0` for stock blocks):**
  - In-place fused QK-RMSNorm + split-half RoPE directly on packed `qkv` using cached fp32 `(cos, sin)` tables (4× smaller than the `2×2` `freqs_cis` matrix; zero `q`/`k` allocations).
  - Fused `attention_norm1(x) * scale_msa`, fused `x = x + gate_msa * attention_norm2(attn_out)` + `h_mlp = ffn_norm1(x) * scale_mlp`, in-place fused `clamp_fp16(silu(x1) * x3)` SwiGLU, and in-place fused `x = x + gate_mlp * ffn_norm2(ff_out)`.
  - In-place 2-row slice adds for `embed_image_indicator` and `reference_latent_indicator` (saves ~300 MB of temporary VRAM at 4 MP).
  - Cross-step cache for `llm_cond_proj(llm_cond_norm(context))` (245M-param linear), `ref_latent_proj(ref_tokens)`, and `(cos, sin)` across the 12 steps, cleaned up via `weakref.finalize` when conditioning drops (and bypassed if any conditioning projection has active LoRA patches).
  - Compatible with `V100_IDEOGRAM_FLASH=0`, DynamicVRAM offloading, LoRAs, and `EasyCache` / `WrappersMP.DIFFUSION_MODEL` wrappers.
- **Magic Prompt polish (`setup/ideogram_magic_fast/__init__.py` & `setup/make-workflows.py`):** 50 ms `/health` polling (was 500 ms), `--no-warmup` (boot `~2.1 s` vs `2.7–3.1 s`), `"cache_prompt": True`, edit `_data_url()` briefly JPEG q90 (reverted to PNG the same day: `magic_prompt_reference` already does the training JPEG q90 round trip, so this compressed the picture twice), and `max_length` default raised from `2048` → **`8192`** (matching ComfyUI `v0.48.0` official templates) with smart KV sizing `min(2048 + max_length, 8192) + 1100 * n_images`.
- **Same-seed live A/B on the 16 GB card (`:8189`, ComfyUI `v0.48.0`, seed 42, PORT ELARA poster / bookshop edit / fox astronaut):**
  - `t2i_1mp`: `21.71 → 19.38 s` (`1.58 → 1.39 s/it`, **−10.7 %**), **41.02 dB PSNR** (`0.54/255` MAE), text exact.
  - `t2i_2mp`: `41.11 → 38.18 s` (`3.24 → 2.99 s/it`, **−7.1 %**), **33.64 dB** (`1.24/255`).
  - `t2i_4mp`: `108.30 → 103.69 s` (`8.67 → 8.28 s/it`, **−4.3 %**), **32.75 dB** (`1.35/255`).
  - `edit_1mp`: `27.75 → 26.63 s` (`1.99 → 1.79 s/it`, **−4.1 %**), **62.77 dB** (`0.03/255`).
  - `magic_t2i` (`temp=0`): `43.42 → 41.51 s` (`1.91 → 1.72 s/it`, **−4.4 %**), **34.82 dB** (`0.90/255`).
  - `magic_edit` (`temp=0`): `37.94 → 35.15 s` (`2.12 → 1.91 s/it`, **−7.3 %**), `25.68 dB` (measured with the double-JPEG reference, since reverted to PNG; snow edit and sign intact).

## Explored & deferred / ruled out (2026-12-10)

- **EasyCache (strong Tier 2 candidate, deferred pending multi-prompt + edit A/B):** `Ideogram4Scheduler` is skewed near $\sigma \approx 1.0$, so default `start_percent=0.15` doesn't activate until step 7/12. Tested on `:8189` (1 MP PORT ELARA poster, seed 42, baseline `20.4 s`):
  - `EasyCache 0.15, sp=0.15`: `0/12` skipped (`20.4 s`).
  - `EasyCache 0.25, sp=0.15`: `1/12` skipped (`18.8 s`, **38.83 dB** / `1.42` MAE).
  - **`EasyCache 0.35, sp=0.15`:** `2/12` skipped (**1.20×**, `17.2 s`, **36.75 dB** / `2.48` MAE — virtually pixel-identical, saves ~17 s at 4 MP).
  - **`EasyCache 0.35–0.55, sp=0.02`:** `4/12` skipped (**1.50×**, `13.9 s`, **27.56 dB** / `6.15` MAE — poster text 100 % sharp and exact, mild water-texture smoothing; far closer to 12-step than plain 8-step `euler` at the same speed, saves ~34 s at 4 MP).
- **Fewer steps & alternative samplers (1 MP poster, seed 42):** `10st euler` (`17.2 s`, `22.06 dB`, text exact) and `8st euler` (`14.1 s`, `20.57 dB`, text exact, slightly simpler cliffs/water) both held up cleanly, while `dpmpp_2m`, `res_multistep`, and `er_sde` at 8–10 steps drifted further (`16.1–18.2 dB`). `EasyCache` strictly dominates plain step reduction on fidelity at the same runtime.
- **Text encoder (`qwen3vl_8b`) swap & unused-weight audit (Tier 2 candidate):** Now that Magic Prompt runs in `llama.cpp`, ComfyUI only uses `qwen3vl_8b` for single-pass `CLIPTextEncode`. Measured on the 16 GB card: `qwen3vl_8b_nvfp4` is **2.9 s faster** on every cold/swapped encode (`5.41 s` vs `8.32 s` for `fp8_scaled`), faster warm (`872 ms` vs `1,022 ms`), and uses less peak VRAM (`13.17` vs `14.56 GB`). Both files also carry **2.40 GB of weights never used by `CLIPTextEncode`** (`lm_head` 1,245 MB + `visual.*` 1,153 MB); stripping those from `nvfp4` shrinks the encoder to **5.15 GB**, so `5.15 GB (TE) + 9.29 GB (DiT) = 14.44 GB` can stay co-resident on the 16 GB card at 1 MP (eliminating TE↔DiT eviction swaps between jobs).
- **Magic Prompt `llama-server` flags ruled out:** `-ctk q8_0 -ctv q8_0` KV cache slows short-context Magic Prompt (`98.8 → 91.0 t/s`). N-gram speculative decoding (`ngram-simple`, `ngram-mod`, `ngram-map-k`, `ngram-cache`) gave no net speedup (`12.4–13.1 s` vs `12.34 s` baseline on f16 KV) because Step 2 paraphrases rather than copying long verbatim spans. A small `Qwen3-0.6B` draft model (`--spec-type draft-simple --spec-draft-model`, same 151,936 vocab, ~600 MB VRAM) remains an untested option if Magic Prompt ever needs further acceleration.
- **Flux2 VAE & Snapback:** Live ComfyUI decodes 1 MP in `~0.6 s` and 2 MP in `~2.5 s` with no OOM/tiling under DynamicVRAM. `Ideogram46Snapback` runs in `57 ms` (1 MP) / `105 ms` (2 MP) on CUDA — neither is a bottleneck.

## Magic Prompt speed and Qwen3.5 enhancer test (2026-12-15/16)

Where an Ideogram T2I caption's ~12 s goes (live Qwen3-VL-8B Q4_K_M, llama-volta, 32 GB card): llama-server start
~2.0 s, reading the 7,049-token instructions 2.6-3.5 s (per-job server, never cached), writing 500-940 tokens at
~87 t/s = 6-11 s, then the image model reloads after `unload_all_models` (Ideogram first step 1.1 → 2.3-4.7 s, H3
~+6 s). Saving the instruction KV with `--slot-save-path` and restoring it in a fresh server: 0.29 s instead of 3.5 s
(1.17 GB f16 file). ninfer can't run Qwen3-VL-8B even converted (its decoder is head_dim 256 only).

Huihui Qwen3.5 abliterated 9B / 4B (mradermacher Q4_K_M + mmproj f16; deleted 2026-12-16 at the user's request)
through the node's own enhancer code, same benches and sampling (`setup/qwen35-enhancer-bench.sh`, results in
`~/qwen35-bench/`). Qwen3.5 needs `--chat-template-kwargs '{"enable_thinking":false}'` (or `--reasoning off`);
`--reasoning-budget 0` alone leaves thinking on and every reply runs to the token cap.

| Bench | Qwen3-VL-8B (live) | Qwen3.5-9B | Qwen3.5-4B |
|---|---|---|---|
| Writing speed | 87 t/s | 85 t/s | 114 t/s |
| Ideogram T2I, 204 details | 203, 9.6 s, 10 retries | **203, 6.2 s**, 4 retries | 197, 9.2 s, 13 retries |
| Ideogram edits, 99 checks | **95, 4.6 s** | 91, 5.9 s | 84, 6.5 s |
| /video, 238 details | **237, 3.6 s** | 232, 4.7 s | 229, 3.9 s |
| /video_ref, 118 details | **117, 9.5 s** | 116, 11.3 s | 116, 8.1 s |
| /video_ref other place kept out, 36 | **35, 9.1 s** | 34, 10.9 s | 23, 9.0 s |

- 9B: same ~285-word T2I captions in ~500 tokens instead of ~790, hence faster there; elsewhere slower and drops more
  (lost the boy's quoted line in all 3 tries). 4B: drops nudity details in T2I and opens /video_ref clips in the
  picture's own background again (13 of 36). Neither replaces Qwen3-VL-8B.
- Unasked text elements (T2I prompts with no quotes / text request): Qwen3-VL-8B 17 of 39 bench captions (10 just
  echo the prompt's words, e.g. "SUNNY FOREST"), 9B 28 of 39, 4B 8 of 39; live log 6 of 18 ("Red Fox / Snow Forest").
- **Fixed, live 2026-12-16 15:42 UTC** (`prompt_enhancer.unasked_label`, both ComfyUIs restarted; backup
  `~/backup-lettering-20261216/`): when the prompt quotes nothing and names no text (sign, says, meme, poster, logo…),
  a text element is dropped, never retried, if it is empty or the aspect ratio, only repeats the prompt's words, or
  its desc puts it on the picture rather than on something in the scene (floating, overlay, "of the image",
  a corner, no sign / shirt / clock / poster / plate…). The whole prompt written out as a message stays. Replayed on
  the stored captions: Qwen3-VL bench 25 dropped / 6 kept (menu, gym signs, weight plate, clock, poster), live 2
  dropped / 3 kept (LIFEGUARD ON DUTY sign, the thanks plaque, "#Gaming" by the head); prompts that ask for text are
  untouched. Live check: seed 2 of "a red fox in a snowy forest" still writes "Red Fox / Snow Forest", the node
  drops it. Unit tests in `setup/test_prompt_enhancer.py`.

### Speed-ups live 2026-12-16 (`setup/ideogram_magic_fast/__init__.py`, backup `~/backup-magicspeed-20261216/`)

- **Free only what llama-server needs** (`make_room`, `server_mib`: 4.93 GB + 0.142 MiB per context token, +1.6 GB
  with vision, +0.5 GB margin, measured per mode: T2I 7.25 GB, edit 9.0-9.3, /video 6.1-8.0, /video_ref 5 pictures
  8.4). ComfyUI is asked for 1 GB more than that (its own count stopped a few MB short); if the card still has too
  little free, or llama-server dies on start, everything is unloaded and it starts again (old behaviour).
- **System prompt saved across jobs:** the first job reads it with a 1-token request and saves the slot to
  `~/.cache/magic-prompt-slots/` (T2I prompt 6,955 tokens = 1.0 GB, /video 969 tokens; 12 newest kept, key = model
  file + prompt text); later jobs restore it in 0.25 s (T2I) / 0.07 s (/video) instead of reading it (~3.5 s / 0.45 s).
  A llama-server build refuses slots saved by another one (HTTP 400). After the 2026-12-21 llama-volta rebuild every job
  therefore read its prompt the slow way ("system prompt cache skipped" in the ComfyUI log). Since 2026-12-23 01:55 UTC
  the node reads it again and replaces the file, so a rebuild costs one slow job per prompt; nothing to delete by hand.
- Measured on the live ComfyUIs, same prompts and seeds (bot graphs through test-graphs.py):

| Job | Before | After |
|---|---|---|
| Ideogram 4.6 + Magic Prompt, 1 MP, warm | 31.3-36.1 s | 26.2-27.5 s (caption part ~10 → ~6.5 s; the DiT stays loaded) |
| /video 5 s + magic_prompt, warm | 134.7 s | 123.5 s (no reload of H3 or its encoder; first step 29 → 22 s) |

### Short mode for the fast image models (2026-12-16; in the bot since 17:08 UTC as /imagine `magic_prompt`, on by default)

`prompt_enhancer.short` + node `ShortMagicPrompt`: "natural" = one paragraph of 50-90 words (Qwen 2.1, Krea, MOSS),
"tags" = 15-30 Danbooru tags (Anima; the bot keeps adding rating + quality tags). Same binding-words, clothing,
anthro and lettering rules as the T2I enhancer, JSON with a length cap. Code then sets the tag list's count tag from the
prompt (the model started nearly every list with 1girl, the old man too), drops furry tags on humans, and takes out a
medium (~1 in 3 replies said "realistic 3D render" / "anime style") or writing (an invented headline) the prompt didn't
ask for. Retries: bad JSON, missing quoted text, unasked nudity; after 3 the prompt goes through unchanged.

Bench (`setup/short-enhancer-bench.py`, the 14 T2I prompts x 3 seeds above, writing time once the server is up):
natural 185/186 details, 1.1 s, ~66 words; tags 186/186, 0.9 s, ~32 tags; no unasked nudity, no runaways.
End to end on the 16 GB card (bot graphs + the node, warm): Qwen 2.1 base fast 12.4 → 16.7 s (+4.2 s), Anima
animaika fast 7.0 → 9.9 s (+3 s). The node takes 2.3-3.4 s, of which 1.8 s is starting llama-server.

In the bot (`graphs.image_magic`, `bot.py` /imagine; backups `~/discord-bot/*.bak-20261216-imagemagic`): Qwen 2.1
and Anima text-to-image only; skipped for edits, character / style pictures, Qwen transparency requests and prompts of
60+ words or 15+ tags; on Qwen it replaces the short-prompt upsampler LoRA. The count-tag word list was widened after
the first bot-graph run ("an old lighthouse keeper" had come out "no humans").

**Keeping llama-server running between jobs (looked at, not built):** its start is 1.9 s, 1.62 s of it loading the
5 GB GGUF onto the card (~3 GB/s from the page cache); `--load-mode` none 2.0 s, mmap+mlock 1.9 s, dio 3.1 s, so no
quicker cold start. A warm server would hold ~6 GB while the image model samples, which only fits next to Anima, and
ComfyUI would have to stop it before loading anything bigger. It saves 1.9 s only on back-to-back jobs: of the last
36 Anima / Qwen 2.1 text-to-image jobs, 4 came within 2 min of one of the same family.

## Open

- Keep `loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` (needed to rebuild the merged GGUF). Delete leftover `~/ideogram46/dl/` metadata if not needed; `qwen3vl_8b_fp16` and the bf16 DiT/TE downloads were already removed.
- **One encoder for Ideogram and Qwen-Image 2.1** (checked 2026-12-11): `qwen3vl_8b_fp8_scaled` and `qwen3vl_8b_nvfp4`
  are both stock Qwen3-VL-8B-Instruct (norms bit-identical to Qwen's repo, fp8 bytes = requantized stock weights).
  Same-seed A/B on `:8189` (`~/ideo-te-ab.sh`, `outputs/ideogram46-te-ab-2026-12-11/`): identical speed (1 MP 19 s,
  2 MP 38 s, 4 MP 103 s, edit 25 s; the 7.2 GB nvfp4 TE + 8.9 GB DiT still swap), text exact on both (PORT ELARA at
  1/4 MP, FRESH BREAD + chalkboard), same composition with seed-level detail drift (T2I 14-20 dB), edits 42.8 dB.
  **Live since 2026-12-11 21:34 UTC (user's call): `IDEO_TE` = `qwen3vl_8b_nvfp4`** for the bot and the sidebar
  workflows, shared with Qwen-Image 2.1. The fp8_scaled file moved to `/mnt/hdd/models/text_encoders/` (sha256 checked,
  kept in case an edge case turns up; copy it back and set `IDEO_TE` to undo). Bot graphs checked after the switch:
  plain T2I 19 s ("OPEN LATE" exact), Magic Prompt 40 s, edit 24 s. A stripped 5.15 GB text-only nvfp4 might let
  TE + DiT coexist at 1 MP (untested).
- **Tier 2 candidates (if wanted):** (2) A/B `EasyCache` (`0.35`, `start_percent=0.15` or `0.02`) across multi-prompt T2I + edits.
- ~~FlashAttention-V100 for head_dim 256~~ done 2026-12-09 (see Attention above).
- ~~Tier 1 sm_70 Triton FP8 + fused DiT + Magic Prompt polish~~ done 2026-12-10 (see Tier 1 above; live on both `:8188` and `:8189`).
