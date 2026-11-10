# Attention kernel tuning: work in progress (paused 2026-11-10)

**Nothing here is deployed.** The live kernel (`~/h3attn/build/h3_flash_v100.so`, built from `../src/`) is untouched.
`tune/src/` is a copy of `../src/` with the experiments behind `-D` switches. Builds live on the server in
`~/h3attn-dev/build-<name>/<name>.so` and take about 2 minutes each (3.5 minutes for four in parallel).

## How to run

On the server (`export PATH=$HOME/ComfyUI/venv/bin:$PATH` first, ninja is in the venv):

- Build a variant: `python build_dev.py src <name> -DH3_PERSIST_Q -DH3_LAZY_SOFTMAX ...`
- Compare variants: `python bench_tune.py --ref --s 15475 live=~/h3attn/build/h3_flash_v100.so <name>=build-<name>/<name>.so`
  (interleaved rounds, prints ms per layer, TFLOPS, ratio to the first, difference from the first and from an fp32
  reference). Check the bot is idle first; ComfyUI holds ~28 GB of VRAM, so the 10 s shape (`--s 30300`) needs
  ComfyUI's models freed.

## Where the time goes (5 s clip shape: 15,475 tokens, 56 heads, per layer)

Measured by building variants with one part removed. Live kernel: **133 ms, 51.5 TFLOPS**.

| Part | Time | Note |
|---|---:|---|
| Q.K multiply | ~42 ms | near the card's ceiling (~80 TFLOPS on its own) |
| P.V multiply | ~46 ms | same |
| Softmax bookkeeping | ~19 ms | max pass, shared-memory atomics, rescale, row-sum hand-off, 4 barriers per key tile |
| Everything else | ~20 ms | about half is converting the probabilities to fp16 and storing them to shared memory |

So the two multiplies are already close to what the hardware does; the slack is the 30% around them.
A shape-specialised build (fixed heads and token count, like upstream's 12323/14) made no difference.

## Results so far

| Variant | Switches | ms | vs live | Output |
|---|---|---:|---:|---|
| live | | 133.7 | 1.000 | |
| `pq` | `H3_PERSIST_Q` | 128.8 | 1.03 | bit-identical |
| `pql` | + `H3_LAZY_SOFTMAX` | 123.2 | 1.086 | fp16-level differences |
| **`pql_fs`** | + `H3_FOLD_SCALE` `H3_FEWER_SYNCS` | **122.4** | **1.092** | same as `pql` |
| `pql_fe` | + `H3_FAST_EXP2` | 134.0 | 1.00 | **slower: drop it** (CUDA's `exp2f` beats the polynomial) |

- **`H3_PERSIST_Q`**: the query tile is copied to shared memory once per block instead of being streamed from
  global memory for every key tile. Exactly the same arithmetic.
- **`H3_LAZY_SOFTMAX`**: a row keeps its softmax reference until a logit exceeds it by more than 2^10; only then
  does the stock max/rescale sequence run. Row sums stay in registers and are combined once per block. The
  reference cancels in the output, so this is exact up to rounding. Error against an fp32 reference: mean 6.8e-5
  (stock 5.4e-5), max 2.3e-3 (stock 1.1e-3). The stock version is slightly better because its running maximum
  gets a probability of exactly 1.0; both are at the level of rounding the output to fp16.
- 9.2% on attention is about **3.5% of a 5 s step** (attention is ~39% of a step), more on 10 s clips.

## Not done yet (in this order)

1. **Real data.** All timings use random tensors, where the slow path almost never runs after the first tile.
   Real attention is peaky (the diagonal), so capture q/k/v from an H3 job and check speed, the slow-path rate
   and accuracy on them. Sweep `kSlack` (10 now).
2. **10 s shape** (`--s 30300`) and the small/refiner shapes for speed; correctness was checked at
   63/129/777/1024/4099 tokens.
3. **A real job A/B** with `h3-compare.py` (same seed, unload first), frames compared, before any deploy.
4. Promote to `../src/` with the switches turned into the default path, rebuild with `../build.py`, restart
   ComfyUI (the live `.so` is mapped by the running process: never overwrite it in place).
5. More to try: the fp16 conversion and store of the probabilities (~10 ms); the softmax still costs ~13 ms;
   K is streamed in 64-byte pieces (column-major), V in 256-byte rows.

Profiling with `ncu` needs root on this box (`RmProfilingAdminOnly: 1`), hence the ablation builds.
