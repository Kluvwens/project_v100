# LLM speed work, 2026-12-22 (Qwen 4 and Glimmer on the 32 GB V100)

**Result**

| | Before | After | Change needed |
|---|---|---|---|
| Qwen 4 (Unbound v1.3, ninfer), reading | ~2,770 tokens/s | **~4,695 tokens/s (+69 %)** | our ninfer build with one patch |
| Qwen 4, writing | 149 / 131 / 246 (code / prose / edit) | same | none |
| Glimmer 1.5 (llama-volta), writing step | 58.6 ms | **57.0 ms (-2.7 %)** | our llama-volta build with a four-line patch |
| Glimmer 1.5, reading ~20k tokens | 869 tokens/s | 973 tokens/s (+12 %) | `UBATCH=1024`, optional, for long documents only |

Status: both patches are live since 2026-12-22 (user's call). `start-ninfer.sh` runs `~/llm/ninfer-v100/ninfer-0.27.0-q4k-down/`, `start-glimmer.sh` runs `~/llm/llama-dev/build-fp32/`. The released engines are still installed; to go back for one start:
`BIN=$HOME/llm/ninfer-v100/ninfer-v100-linux-x64-0.27.0-rtx3090/ninfer-serve bash ~/start-ninfer.sh`,
`BIN=$HOME/llm/llama-volta/build-fp32/bin/llama-server bash ~/start-glimmer.sh`.

## Newer versions (checked 2026-12-22)

- **ninfer:** 0.27.0 is the newest release and is what we run. The Qwen problem below is still in its master (`69351e2a7`), so an update does not fix it.
- **llama-volta:** `4b808fee4` is the head of `v100-optimized` and is what we run.
- **RustingStrata:** not compared (1.8.7 installed).

## Qwen 4: why reading was slow, and the fix

ninfer has fast FP16 tensor-core kernels for the experts on a V100. `serves()` in
`src/ops/offloaded_sparse_moe/cuda/expert_hmma_sm70.cu` decides which weight formats may use them, and it left out layers whose
"down" weights are **Q4_K**. In our Q4_K_M file that is 32 of the 40 main layers. They fell back to the kernels meant for writing,
which took about 61 % of the reading time (`results/prof-base.log`). ninfer's published numbers are for other quants, which do not hit this.

`patches/ninfer-0.27.0-q4k-down-tensor-cores.patch` lets Q4_K down through and uses the Q4_K kernel template that was already there.
It also applies to master `69351e2a7`.

| tokens/s | read 8k | read 24k | code | prose | edit |
|---|---|---|---|---|---|
| 0.27.0 | 2863 / 2818 | 2781 / 2765 | 149 / 149 | 131 / 131 | 246 / 246 |
| with the patch | 4623 / 4712 | 4682 / 4708 | 148 / 149 | 131 / 131 | 245 / 246 |

Checks:
- ninfer's own expert test passes for `q4_k+q4_k` and `q4_k+q6_k` (within 0.2 % of exact FP64, the same as the normal route): `results/moe-test.log`.
- Fact lookups, three seeds each: 110k tokens 179/180 (0.27.0: 175/180), 282k tokens 158/180 (159/180). Tool use 20/20 for both. `results/qwen-final.log`.
- A 282k-token question took 81 s instead of 119 s.

Settings tried and not worth changing: `PREFILL_CHUNK=4096`, `--prefill-batch-tokens 4096` (under 1 %, 1 GB more VRAM),
`--moe-gate-up-registers`, `--ngram-prefetch`, `NGRAM_RAM=auto` (no gain), `DRAFT=4` (edits +3 %, prose -8 %).

Not tried: RadixArk's DFlash2 drafter beside MTP (754 MiB download). ninfer's docs give 190.7 against 166.0 tokens/s for MTP3 on another
quant, with stories slower.

## Glimmer

A writing step is about 62 ms under the profiler: 50 ms checking 8 draft words with the main model, 8 ms drafting, the rest gaps.
The fork's newest commit tuned that check for Q4_K on Volta. Half of Glimmer's `ffn_down` layers are Q6_K and were still on the
general setting. `patches/llama-volta-4b808fee4-q6k-narrow-verify.patch` gives Q6_K the same tuning (292 to 209 µs per call).

| ms per step | code | prose |
|---|---|---|
| current (two runs) | 58.35 / 58.58 | 58.72 / 58.72 |
| four-line patch | 57.04 | 57.01 |

Use ms per step, not tokens/s, to compare Glimmer builds: tiny rounding differences change the sampled text and with it how many drafts
are accepted, which moved "code" by 12 % in a three-seed test with no real change (`step_ab.sh`).

Checks: 242 matrix tests pass. Lookups at 98k tokens 359/360 for both versions (both missed the same day once), tool use 20/20 for both.

Tried and dropped:
- the same tuning for Q8_0 and Q4_0: another 0.3 ms per step, not worth the extra code
- [#35371](https://github.com/ggml-org/llama.cpp/pull/35371) and [#35467](https://github.com/ggml-org/llama.cpp/pull/35467): about 0.8 % together; they arrive with a future update
- [#35503](https://github.com/ggml-org/llama.cpp/pull/35503) `--spec-draft-full-block`: slightly slower; with drafts up to 15, edits +25 % but code -30 %
- n-gram drafts beside DFlash2: edits -37 %
- [#34307](https://github.com/ggml-org/llama.cpp/pull/34307) (at most 4 columns, Glimmer checks 8) and [#35431](https://github.com/ggml-org/llama.cpp/pull/35431) (conflicts with the fork's Volta tuning): not applied

Long documents: `UBATCH=1024 bash ~/start-glimmer.sh` reads 12 % faster for 0.4 GB more VRAM and about 3 % slower edits. Default stays 512.

## After an engine update

Run on the server (copies of this folder's scripts and patches are in `~/llm/speedup/`):

    git -C ~/llm/ninfer-dev/src fetch --tags && bash ~/llm/speedup/build-ninfer.sh NEW_TAG
    git -C ~/llm/llama-dev fetch origin && bash ~/llm/speedup/build-glimmer.sh NEW_COMMIT

Tested end to end on 2026-12-22: `build-ninfer.sh` up to its last step, which copies the engine into place (added afterwards, done by hand
that time). `build-glimmer.sh` has not been run yet. Each applies the patches and builds (ninfer takes about 20 minutes), or stops if a patch no longer fits. For a new ninfer version, put the
path it prints into `BIN` in `start-ninfer.sh`; the Glimmer build replaces the one the launcher uses. Then compare with `speed_ab.py` in `setup/qwen4-bench/`.
The ninfer build uses these apt packages, installed 2026-12-22: pkg-config, libavcodec-dev, libavformat-dev, libavutil-dev,
libswscale-dev, libcurl4-openssl-dev, libzstd-dev.

## Links

- ninfer: https://github.com/ashalliants/ninfer-3090 (V100 notes: `docs/tesla-v100.md`; expert kernels: https://github.com/ashalliants/ninfer-3090/pull/728; quant mixes: https://github.com/ashalliants/ninfer-3090/pull/736)
- Glimmer engine: https://github.com/mistrjirka/llama.cpp (branch `v100-optimized`)
- Other V100 work: https://github.com/ddominet/volta-revival-35B
- Models we did not download: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 , https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-NInfer-V100 , https://huggingface.co/WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090

What is on the server because of this: `CLEANUP.md`.

## Swapping between Qwen and Glimmer

If one is started within about a minute of stopping the other, it can fail with "couldn't bind" on port 8080: Linux still holds the old
server's closed connections. The released Glimmer engine does the same (tested 2026-12-22). Wait a minute and start it again.
