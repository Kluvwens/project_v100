# Attention kernel tuning (2026-11-10)

**Status: tested, promoted to `../src/`, NOT yet installed on the server.** The server still runs the kernel built
on 2026-10-28 (`~/h3attn/build/h3_flash_v100.so`). Waiting for the owner's look at
`outputs/attn-kernel-2026-11-10/compare.html` (launch config `attn-kernel`).

## What changed in the kernel

All in `../src/fmha.h` and `../src/default_fmha.h`, on by default, off with `-DH3_STOCK_KERNEL` (that build is
bit-identical to the installed kernel; checked).

| Switch | What it does | Gain per layer | Output |
|---|---|---:|---|
| `H3_PERSIST_Q` | The query tile is copied to shared memory once per block instead of being streamed from global memory for every key tile. | 3% | bit-identical |
| `H3_LAZY_SOFTMAX` | A row keeps its softmax reference until a logit exceeds it by 2^4; only then does the stock max/rescale sequence run. Row sums stay in registers and are combined once per block. The reference cancels in the output, so this is exact up to rounding. | 5% | fp16-level differences |
| `H3_FOLD_SCALE`, `H3_FEWER_SYNCS` | The logit scale goes into the exp argument (one FMA); two barriers the lazy softmax makes redundant are dropped. | 1% | same as above |

Tried and dropped: a polynomial `exp2` (slower than CUDA's `exp2f`), a build specialised to one shape (no gain),
other slack values (4, 7, 10, 13 run at the same speed; 4 is used).

## Results

Shape: 15,444 tokens, 56 heads (a 5 s 864x480 clip), real q/k/v captured from a job with `V100_ATTN_DUMP`.

| Measurement | Installed | New | |
|---|---:|---:|---|
| Layer, builds alternated every 0.4 s (`bench_tune.py`, 10 tensor sets) | 133.7 ms | 122.4 ms | 9.3% faster (9.0–9.7%) |
| Layer, each build alone for 40 s at the 200 W limit (`sustain.py`) | 136.3 ms | 126.5 ms | **7.7% faster** |
| 5 s Pika job, seed 42, both from a 40 °C start | 17.33 s/step | 16.77 s/step | **3.2% faster** |
| 10 s Pika job (new kernel ran second, hotter) | 47.10 s/step | 45.29 s/step | **3.8% faster** |
| Relative RMS error vs an fp32 reference | 2.48e-4 | 2.50e-4 | both at fp16 rounding level |

- The gap between the first two rows is the power limit: the new kernel keeps the card busier, so the limiter
  settles the clock about 3% lower (1226 vs 1260 MHz). Benchmarks that alternate builds hide this; use
  `sustain.py` for anything meant to predict job time.
- Temperature matters at the limit too: the same build was 1.9% slower at 76 °C than at 65 °C. Compare jobs from
  the same starting temperature.
- Clips: the installed kernel twice gives identical frames, and so does the new kernel twice. Installed vs new:
  mean pixel difference 3.77/255 (30.7 dB) on the 5 s clip, 6.07/255 (26.4 dB) on the 10 s clip. For scale: the
  fused-SwiGLU change adopted 2026-10-29 was 3.45/255, a different seed is 39/255.
- Where the layer's time goes (ablation builds, installed kernel): Q.K multiply ~42 ms, P.V multiply ~46 ms
  (both near the card's ~80 TFLOPS ceiling for this tile size), softmax bookkeeping ~19 ms, the rest ~20 ms
  (about half is converting the probabilities to fp16 and storing them).

## Tools

- `build_dev.py <src dir> <name> [-D...]`: build a variant into `~/h3attn-dev/build-<name>/` without touching the
  installed kernel. Needs `export PATH=$HOME/ComfyUI/venv/bin:$PATH` (ninja). About 2 minutes.
- `bench_tune.py`: interleaved A/B on random (`--s`) or real (`--dumps`) tensors, accuracy vs fp32 with `--ref`.
- `sustain.py`: one build at a time at the power limit, with watts, clock and temperature.
- `ab-job.sh <dev.so>`: the same job on the installed and the dev kernel (restarts ComfyUI with
  `V100_H3_FLASH_SO`, restores it at the end). `vidcmp.py`: PSNR and pixel difference between clips.
- `tune/src/` is the experiment copy with ablation switches (`H3_ABL_*`); `../src/` is the clean version.
- `v100_fp16` switches added for this: `V100_H3_FLASH_SO=path` (load another build), `V100_ATTN_DUMP=dir`.

## To install (when approved)

On the server, with the bot idle:

1. `cp ~/h3attn-dev/src-final/* ~/h3attn/src/` (same files as `setup/h3attn/src/`).
2. `mv ~/h3attn/build ~/h3attn/build.stock-20261028` (the running ComfyUI keeps its mapped copy).
3. `PATH=$HOME/ComfyUI/venv/bin:$PATH ~/ComfyUI/venv/bin/python ~/h3attn/build.py`
4. `bash ~/start-comfy.sh`, then check the log line `FlashAttention-V100 attention` and one H3 job.

To go back: stop ComfyUI, `rm -r ~/h3attn/build && mv ~/h3attn/build.stock-20261028 ~/h3attn/build`, start it.

## Ideas left

- The fp16 conversion and store of the probabilities (~10 ms per layer) and the remaining softmax (~13 ms).
- K is streamed in 64-byte pieces (column-major), V in 256-byte rows.
- Each further 1% on the layer is about 0.4% on a clip, and the power limit takes part of it back.
- Profiling with `ncu` needs root here (`RmProfilingAdminOnly: 1`), hence the ablation builds.
