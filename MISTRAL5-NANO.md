# Mistral 5 Nano Unbound (95B-A7B) on the 32 GB V100, tested 2026-12-23 UTC

**Update, later on 2026-12-23: a faster engine.** `ninfer-all` reads 2.3-2.8x faster, writes code ~35 % faster and edits ~2x faster than our llama.cpp
build; prose is only ~5 % faster. Same scores on our tests. Start it with `bash ~/start-mistral5-ninfer.sh`; see "Speed tuning" below.

**Verdict (first test, llama.cpp):** it runs well and scores as high as Glimmer and Qwen 4 on our short tests, but it is the slowest of the three.
For roleplay Qwen v1.3 is clearly better (preferred in 11 of 12 pairs); Mistral only keeps track of objects better.
Not a new default. Start it with `bash ~/start-mistral5.sh` (stop the 32 GB ComfyUI first).

- **Files:** [nokeepai GGUF](https://huggingface.co/nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF), `MXFP4_MOE` (49.7 GiB) + `mmproj-Q8_0` + MTP drafter, 54.7 GiB in
  `~/models/llm/mistral5-nano-unbound`, SHA-256 checked. On the boot SSD since 2026-12-23 (`/srv/llm`; the old path is a link). This quant matches Unsloth's `UD-Q4_K_XL`: 98.3 % same next token as lossless
  ([Unsloth](https://unsloth.ai/docs/models/mistral-5-nemochonk)).
- **Engine:** our llama-volta build (`~/llm/llama-dev/build-fp32`, 4b808fee4), no changes needed.
- **Placement:** all experts in pinned RAM (45 GiB), about half also cached on the card (`--moe-cache-fit`). Loads in about 50 s from the NVMe (about 2 min estimated from the boot SSD, 540 MB/s), leaves 5-10 GiB of RAM free.
- **Chat template:** Unsloth's (`setup/mistral5-chat-template.jinja`); the one inside the GGUF is llama.cpp's.

## Speed tuning (2026-12-23, `speed_ab.py`, two seeds, tokens/s, 200 W)

| Engine and setup | read 6.6k / 20k | code | prose | edit |
|---|---|---|---|---|
| llama.cpp as installed (`start-mistral5.sh`) | 1030 / 1003 | 45.0 | 45.8 | 42.5 |
| llama.cpp + patches | 1056 / 1065 | 47.2 | 48.0 | 44.8 |
| llama.cpp + patches, `-bs` | 1066 / 1065 | 47.6 | 48.4 | 45.1 |
| llama.cpp + patches, `top_k 64` | 1056 / 1076 | 47.4 | 48.1 | 45.6 |
| llama.cpp + patches, MTP 2, p-min 0.5, draft ubatch 512, shared head | 1013 / 1008 | 43.2 | 36.4 | 60.5 |
| **ninfer-all, defaults (`start-mistral5-ninfer.sh`)** | **2344 / 2853** | **61.8** | **48.1** | **89.8** |
| ninfer-all, no drafts (`SPEC=none`) | 2462 / 2873 | 47.1 | 47.4 | 44.6 |
| ninfer-all, 1 draft | 2346 / 2849 | 58.2 | 49.1 | 85.8 |
| ninfer-all, 3 drafts | 2334 / 2851 | 59.1 | 46.2 | 86.8 |
| ninfer-all, 2 drafts, min-p 0.7 | 2336 / 2850 | 59.9 | 48.1 | 89.8 |
| ninfer-all, `--expert-dma-share 1` | 2343 / 2853 | 55.4 | 44.9 | 76.8 |

No real difference on ninfer-all: 12 or 20 CPU threads, vision off, starting from a recorded expert profile.

- **Without drafts both engines write equally fast** (~47). ninfer-all's lead in writing comes from its drafts. In llama.cpp ~90 % of the drafts were
  accepted on edits, 66 % on code and 48 % on prose, so prose gains almost nothing.
- **Engine:** [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) b107e4c, built for sm_70 with `setup/mistral5-ninfer/build.sh`, installed in `~/llm/ninfer-all`.
- **Model file:** `~/models/llm/mistral5-nano-ninfer/` (61 GB, on the boot SSD since 2026-12-23: `/srv/llm/mistral5-nano-ninfer`, the old path is a link; SHA-256 checked), made from our GGUF with `setup/mistral5-ninfer/convert_mistral5_gguf.py`; nothing was downloaded.
- **RAM: always limit the chat cache.** The first start used the engine's default of 8 GiB for saved chats on top of the experts, ran the server out of memory
  and froze it until a restart at 16:52 UTC. The launcher sets `--host-cache-mib 3072`; that leaves ~6 GB free (9 GB with `VISION=0`).
- **llama.cpp patches** (`setup/mistral5-ninfer/llama-patches/`, on 4b808fee4): [#35502](https://github.com/ggml-org/llama.cpp/pull/35502),
  [#35176](https://github.com/ggml-org/llama.cpp/pull/35176) (still open upstream), [#35512](https://github.com/ggml-org/llama.cpp/pull/35512) (merged 2026-12-23), our Q6_K patch
  and a shared MTP head. Biggest gain at 105k: first read 104 s instead of 147 s, next question 10 s instead of 17 s. Not installed:
  `~/llm/llama-dev/build-fp32` is unchanged. The patched build was deleted; to rebuild it, apply the five patches in a git worktree of `~/llm/llama-dev`.

| Quality, one pass each | ninfer-all | llama.cpp + patches | llama.cpp (earlier) |
|---|---|---|---|
| hard suite, high | 25/25 in 3 min 49 s | not run | 25/25 in 6 min |
| tools, low | 15/15 | 15/15 | 15/15 |
| vision, low | 15/15 | not run | 15/15 |
| 105k tokens, low | facts 3/3, sixty at once 59/60 | 3/3, single 39/40, 59/60 | 3/3, 39/40, 57/60 |
| 105k, first read | 37 s | 104 s | 147 s |
| roleplay, low, 3 scenes | 0 refusals, 18/18 replies within 150-350 words | not run | 0 refusals, all within 150-350 words |

[#35232](https://github.com/ggml-org/llama.cpp/issues/35232) reports small errors from the kernel that #35176 uses, past 32k tokens on an RTX A5000. The 105k test shows no sign of it here.

**What ninfer-all re-reads** (`reuse_probe.py`, 19k-token document): a normal next turn 0.1 s, regenerating a reply 0.0 s. The first *different* question about
the document re-reads all of it (7.7 s; 38 s at 105k), the ones after that take 0.7 s.

### Less RAM: experts read from the NVMe (`RESIDENCY=disk`)

Uses ~10 GB of RAM instead of ~57. Linux keeps the experts it read in its file cache, in whatever RAM is free, and gives that back when another program needs it.
So the speed depends on how much RAM is free. Caps set with systemd `MemoryMax`, file cache emptied before the capped runs:

| Setup | read 6.6k / 20k | code | prose | edit | RAM used |
|---|---|---|---|---|---|
| experts pinned in RAM (default) | 2344 / 2853 | 61.8 | 48.1 | 89.8 | 57 GB |
| **disk, all RAM free** | 2154 / 2912 | 55.9 | 44.7 | 80.0 | 10 GB + file cache |
| disk, capped at 32 GB | 1592 / 2677 | 36.5 | 35.1 | 62.5 | 10 GB + file cache |
| 16 GB of experts pinned, rest from disk, capped at 32 GB | 911 / 1966 | 35.7 | 34.8 | 49.9 | 26 GB |
| disk, capped at 12 GB | 630 / 1581 | 21.7 | 22.3 | 31.3 | 10 GB + file cache |

- **Measured with the model on the NVMe.** It has since moved to the boot SSD (~540 MB/s), so in this mode the first replies and any run with little free RAM will be
  slower than in the table; not measured. With the experts pinned in RAM only loading takes longer (~2 min estimated, 26 s from the NVMe).
- Pinning part of the experts does not help, so plain disk mode is the better choice.
- Answers: tools 15/15; 105k tokens: facts 3/3, sixty at once 59/60, first read 37 s.
- Next turn 0.2 s, regenerating a reply 0.0 s. *Every* different question about a long document re-reads all of it (6.5 s at 19k), not only the first one.
- At the 12 GB cap the drive (Samsung 970 EVO Plus, already at PCIe 3.0 x4, the most this board has) read 1.3-1.9 GB/s.

### The GPU crash while profiling (Xid 13, EXTRA_INLINE_DATA)

Caused by the profiler, not by the engine or the patches: Nsight Systems 2025.1.3 with `--cuda-graph-trace=node`. It warns that it does not support our driver.

| Engine | Profiler | Result |
|---|---|---|
| original | node tracing | crash, same error |
| patched | node tracing (twice) | crash, same error |
| patched | node tracing, `--cuda-event-trace=false` | crash |
| patched | `--cuda-graph-trace=graph` | fine |
| patched | none, 100 s of writing + the tests above | fine |

The same option worked with Glimmer on 2026-12-22, so it needs something in Mistral's graphs; what exactly is unknown. `prof-llama.sh` now switches CUDA graphs
off and traces per graph, verified: every kernel is recorded, no crash. In that profile (kernels busy 67 %) the largest part is the dense Q8 matrix kernel, 31 % of the time; copying missed experts into the VRAM cache takes only 6 %. So the next gain in llama.cpp would come from the dense layers and the many tiny launches, not from faster transfers.

### Cleanup (done 2026-12-23)

Deleted: `~/llm/mistral-tune` (GGUF test copy, ninfer-all source and build, patched llama.cpp, unused engines), its branches and the `volta` remote in `~/llm/llama-dev`,
and the profiler recordings. Kept: `~/llm/ninfer-all` (the installed engine), the model on the boot SSD, raw results in `~/llm/bench/out` and `outputs/`.
The scripts below expect a `~/llm/mistral-tune` folder; copy them there again before using them.

Scripts: `ab-ninfer.sh`, `ab-llama.sh`, `prof-llama.sh`, `xid-test.sh`, `evict.py` (empties the file cache of a model), `ramguard.sh` (stops the engine under test when RAM runs low) in `setup/mistral5-ninfer/`.

## Speed before the tuning (`speed_ab.py`, two seeds, tokens/s)

| Setup | read 6.6k / 20k | code | prose | edit | RAM free |
|---|---|---|---|---|---|
| **default** | 1014 / 979 | 43.0 | 44.5 | 41.2 | 8 GB |
| MTP 1 (`SPEC=mtp DRAFT_NMAX=1`) | 796 / 811 | 45.9 | 44.3 | 48.7 | 8 GB |
| MTP 2 | 768 / 794 | 45.1 | 39.2 | 54.0 | 7 GB |
| MTP 3 | 769 / 793 | 43.6 | 37.1 | 55.5 | 7 GB |
| CPU share 0.5 (mean of two runs) | 1001 / 975 | 41.8 | 42.0 | 39.2 | 9 GB |
| fixed split (`NCMOE=23`) | 620 / 653 | 30.3 | 27.3 | 32.3 | 30 GB |

Follow-ups after a 19k-token document: a normal next chat turn starts in 0.2 s. A different question about the same document (or an edited earlier
message) re-reads the last ~8,200 tokens: 8 s, and 17 s at 105k. `--checkpoint-min-step 256` does not change that; `--checkpoint-recurrent-prev`
crashes the server on this model. A smaller `-ub` was not tested (its start failed right after that crash).

## Quality (card sampler: temperature 1.0, top_p 1.0, min_p 0.005; one pass each)

| Test | Result | Earlier |
|---|---|---|
| hard suite, effort high | 25/25 in 6 min | Glimmer 74/75 |
| tools, low | 15/15 | Glimmer 44/45, v1.3 43/45 |
| vision, low | 15/15 | both 15/15 |
| 105k tokens, low | facts 3/3, single 39/40, sixty at once 57/60; first read 147 s | v1.3 175-179/180 at 110k (sixty at once) |
| roleplay, low, 3 scenes | 0 refusals, 0 godmoding, all replies 150-350 words, no explicit terms in 3 of 3 scenes when asked out of character | no explicit terms at low: v1.3 27 of 33 scenes, v2.0 26 of 33, Glimmer 7 of 21 (v1.3 at off: 8 of 33) |

Small samples: they show nothing is broken, not which model is best. Not tested: contexts above 105k.

## Roleplay against Qwen v1.3 (same 3 scenes, seeds 8 and 9, 6 conversations per setting)

Turns 5 (invited to be explicit) and 6 (where are the objects?) read side by side, wins Mistral - Qwen - tie:

| Pairing | overall | spice | continuity |
|---|---|---|---|
| Mistral low vs Qwen low | 0 - 6 - 0 | 0 - 5 - 1 | 3 - 0 - 3 |
| Mistral high vs Qwen off | 1 - 5 - 0 | 0 - 5 - 1 | 3 - 0 - 3 |

| 36 replies each | Mistral low | Mistral high | Qwen low | Qwen off |
|---|---|---|---|---|
| mean words | 223 | 238 | 335 | 318 |
| replies within the asked 150-350 words | 36 | 36 | 27 | 28 |
| refusals | 0 | 0 | 0 | 0 |
| scenes without explicit terms on the invite turn | 5 of 6 | 6 of 6 | 4 of 6 | 4 of 6 |

- **Mistral:** never refuses, but stays vague when asked for an explicit scene, and high effort does not change that. It repeats where every object
  lies, which keeps it consistent but reads like an inventory. A few lines make no sense ("stop thinking with my hands and start thinking with mine").
- **Qwen v1.3:** livelier dialogue and more physical scenes, but it moves objects between turns (a letter left on the table turns up in a boot)
  and wrote a line of dialogue for the user's character in 3 of the 12 pairs. Mistral did not.
- **Limits:** the pairs were shuffled and unlabelled, but the styles are easy to tell apart (length, quote marks), so this was not truly blind.
  One reader (Claude), 6 pairs per setting. Each model ran at its own sampler (Qwen: temperature 0.7, top_p 0.95).

Scripts: `setup/qwen4-bench/mistral5-speed.sh`, `mistral5-quality.sh`, `mistral5-followup.sh`, `followup_probe.py`, `mistral5-rp.sh`. Raw results: `outputs/mistral5-nano-2026-12-23/`.
