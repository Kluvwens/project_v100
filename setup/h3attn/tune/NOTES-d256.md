# D256 FlashAttention-V100 for Ideogram 4.6: feasibility probe (2026-12-09)

**Verdict: go.** A head-dim-256 build of our kernel runs Ideogram 4.6's attention **2.1–2.2x faster than PyTorch
SDPA**, sustained at the 200 W limit, with fp16-level error. That works out to roughly **−3.7 s per step at 4 MP
(about −28 %), −0.9 s at 2 MP (−22 %) and −0.26 s at 1 MP (−14 %)**. **Integrated the same day** (last section):
measured in real jobs, 4 MP went from 12.75 to 8.68 s/step (−32 %).

## Results

Shape: B=1, 18 heads, D=256, fp16, non-causal, no mask, random q/k (×2) and v. 32 GB card at 200 W, both ComfyUI
queues empty before and after. `bench_d256.py --sustain 30`: each kernel runs alone for 30 s after a 6 s warm-in,
in A B A B order (mean of the two rounds).

| Sequence (Ideogram) | SDPA | D256 kernel | Speed-up | SDPA TFLOPS | Kernel TFLOPS |
|---|---:|---:|---:|---:|---:|
| 4,300 (1 MP) | 16.52 ms | 7.96 ms | **2.08x** | 20.6 | 42.8 |
| 8,400 (2 MP) | 62.61 ms | 28.93 ms | **2.16x** | 20.8 | 44.9 |
| 16,600 (4 MP) | 244.7 ms | 111.4 ms | **2.20x** | 20.8 | 45.6 |

- Clocks: SDPA ran at ~1,375 MHz and the kernel at ~1,255 MHz, both at 199–200 W and 66–69 °C. The kernel keeps the
  card busier, so the limiter clocks it lower. That is already included in the times above. Interleaved timing
  (`--speed`) gave 2.18 / 2.24 / 2.23x, which is the usual optimistic bias.
- The SDPA baseline here (16.5 / 62.6 / 245 ms) is slower than the earlier 15.5 / 55.7 / 219 ms. Here SDPA gets the
  same transposed BSND views that `Ideogram4Attention` passes. The savings below use the **earlier, faster** baseline,
  so they are the conservative figures.
- Registers and shared memory (from `cudaFuncGetAttributes`, exported as `info()`):
  64-query tile, 256 threads, **207 registers, 0 bytes local (no spills), 83,984 B shared** (one block per SM, the
  same occupancy as the D128 128-query tile at 85,008 B). The 32-query tile (128 threads, 223 registers, 58,384 B)
  was 1.24–1.33x SDPA only, so it is dropped.
- Error (`--check`, 11 lengths 1–8,400 including 63/65/127/129/777/4,099 tails, |q·k| ×1/×2/×4): relative RMS vs an
  fp32 reference is **≤ 2.94e-4**; SDPA's own is 1.9–2.9e-4 on the same data. The largest absolute difference from
  SDPA was 3.9e-3, all outputs were finite, and strided q/k/v views split from one packed projection also match.
- The generalized source still builds D128 (`-DH3_HEAD_DIM` defaults to 128). That build was checked
  **bit-identical** to the installed `~/h3attn/build/h3_flash_v100.so` at S = 63, 777, 4,099 and 15,444 (56 heads),
  for both query tiles.

## Estimated saving per Ideogram step (34 attention calls per step)

Per call: earlier SDPA baseline minus the sustained kernel time above.

| Size | Attention now | With kernel | Step now | Step after | 12-step image |
|---|---:|---:|---:|---:|---:|
| 1 MP | 0.53 s | 0.27 s | 1.8 s | ~1.54 s (−14 %) | 25 s → ~22 s |
| 2 MP | 1.89 s | 0.98 s | 4.2 s | ~3.3 s (−22 %) | 53 s → ~42 s |
| 4 MP | 7.45 s | 3.79 s | 13 s | ~9.3 s (−28 %) | 160 s → ~116 s |

These are estimates; they are not measured in a job. Ideogram runs on the 16 GB card, which is the same V100 at
the same 200 W limit, but it was not benchmarked here. In a real job the clock between attention calls also depends
on the other kernels.

## How the D256 variant works

The kernel holds every output channel in fp32 registers, with each warp owning a 32-query × 64-channel slice (64
floats per thread). D128 has 2 warps across the channels, so a 128-query tile gives 8 warps. For D256, 4 warps sit
across the channels, so a **64-query tile gives 8 warps (256 threads)**. The register load per thread stays the same
as D128 (the QK tile per warp shrinks from 32×64 to 32×32, so it even drops). A 128-query D256 tile would need 16
warps and at most 128 registers per thread, so it would spill. Only the 128-key tile exists for D256: 64 keys over
4 warps would be 16 keys per warp, below the 32×32 Volta warp tile. The persisted Q tile (64×256 fp16 = 32 KB) fits
alongside the K/V staging and the probability tile in 84 KB.

Changes (`../src-d256/`, a copy of `../src/` with D generalized):
- `default_fmha.h`: `kNumWarpsPerBlock = (Q/32) * (D/64)`; QK warp tile `32 × (keys / (D/64))`; PV threadblock
  `Q × D` (warp 32×64 unchanged); `B2bGemm` writes `WarpShape::kN / 32` 32×32 sub-tiles per warp (the same as before
  for D128); `kSingleValueIteration` is always true (output in registers).
- `fmha.h`: the hard-coded 128s (head offsets, strides, problem sizes, the persisted-Q copy loop) use
  `kHeadDim = MM1::ThreadblockShape::kN`.
- `forward.cu`: `-DH3_HEAD_DIM=256` selects D256 with tiles <64,128> (and <32,128>); `__launch_bounds__` uses the
  kernel's thread count; there is a new `info()` export (threads, registers, local bytes, shared bytes per tile).
  The tuning switches (`H3_PERSIST_Q`, `H3_LAZY_SOFTMAX`, …) stay on.
- `prefetch_mma.h` is an unchanged copy (the build resolves headers from the source directory).

The rest of the D256 shortfall against D128's ~55 TFLOPS is expected. The 64-query tile reuses each K/V tile for
half as many queries, so K/V traffic per flop doubles.

## Reproduce

On the server, with both ComfyUI queues empty (`curl -s localhost:8188/queue`, `:8189`):

```
cd ~/h3attn-dev && export PATH=$HOME/ComfyUI/venv/bin:$PATH
python build_dev.py src-d256 d256 -DH3_HEAD_DIM=256      # -> build-d256/d256.so (~2 min)
python build_dev.py src-d256 g128                         # D128 from the same source (bit-identity check)
python bench_d256.py build-d256/d256.so --check --qt 64   # correctness
python bench_d256.py build-d256/d256.so --sustain 30      # sustained vs SDPA at 4,300 / 8,400 / 16,600
```

The server keeps `~/h3attn-dev/src-d256/`, `build-d256/`, `build-g128/` and `sustain-d256.log`.

## Integrated (2026-12-09 20:02 UTC, user's call)

- Source moved to `setup/h3attn/src-d256/`; `build.py d256` builds it into `~/h3attn/build-d256/h3_flash_v100_d256.so`
  (checked bit-identical to the benchmarked dev build). `~/h3attn/build/` (D128, H3) untouched; no backup kept, the
  fallback is stock SDPA (`V100_IDEOGRAM_FLASH=0`; `V100_IDEOGRAM_FLASH_SO=path` loads another build).
- `v100_fp16._patch_ideogram4_attention` replaces `comfy.ldm.ideogram4.model.optimized_attention_masked`. Calls with no
  mask, fp16 (B, H, L, 256) containers, skip_reshape, no override / preferred backend and not training take the
  kernel: the containers' tensors are transposes of (B, L, H, 256) views of the packed qkv, which the kernel reads
  without a copy, and its (B, L, H, 256) output is viewed as (B, L, H·256). Everything else goes to the original,
  logging the reason once. Ideogram builds a mask only from a text padding mask; no fallback appeared in any test.
- Both ComfyUIs restarted with it (idle bot). Real jobs on the 16 GB card, seed 42, same prompt before/after:

| Job | SDPA | D256 kernel | PSNR | Text |
|---|---:|---:|---:|---|
| 1 MP t2i | 24.5 s, 1.80 s/step | **20.9 s, 1.57 s/step** | 36.0 dB | exact |
| 2 MP t2i (1152x1728) | 51.2 s, 4.12 s/step | **40.6 s, 3.23 s/step** | 33.7 dB | exact |
| 4 MP t2i (1664x2496) | 156.5 s, 12.75 s/step | **107.8 s, 8.68 s/step** | 20.1 dB | exact |
| 1 MP edit + Snapback | 32.1 s, 2.37 s/step | **27.5 s, 1.99 s/step** | 68.2 dB | sign intact |

  The step savings (0.23 / 0.89 / 4.07 s) match or beat the estimate above (0.26 / 0.91 / 3.66 s). The 4 MP pair
  has the same layout, boats and text; the headline letters lost their dark outline and the fine water texture
  shifted, which is what brings the PSNR down. Bot graph (`test-graphs.py imagine ideogram46`, portrait): 21 s.
  Pictures: `outputs/ideogram46-d256-2026-12-09/` (local, not in git). Real q/k/v were not captured separately; the
  jobs above are the real-data check.
