# Qwen4-35B-A3B-Unbound: v1.0 vs v1.2 (2026-12-10)

Both run on ninfer-v100 0.25.0 on the 32 GB V100 with the same build recipe (Q4_K_M main shard, the shared engram Q8_0 and
`.ngram`, vision on, MTP-3), one model at a time. v1.0 runs from the NVMe and v1.2 from the HDD archive. The engram,
vision tower and chat template are byte-identical between the versions; only the main shard differs.
Raw results: `outputs/qwen4-bench-2026-12-10/`. Tools: `setup/qwen4-bench/`.

## Settings: what each job type should use

The v1.0 and v1.2 model cards recommend the same settings:

| Job | `reasoning_effort` | temperature | top_p / top_k | penalties |
|---|---|---|---|---|
| RP, creative writing, daily chat | `low` | 0.6-0.8 (SillyTavern preset 0.7, min_p 0.05) | 0.95 / 20 | none (rep. penalty 1.0) |
| Hard reasoning, coding | `high` | 0.6-1.0 | 0.95 / 20 | none |
| Fast replies, explicit RP | `off` | 0.7 | 0.95 / 20 | none |

Three findings about how this server handles effort:

- **ninfer has no reachable `high` when a request asks for it.** It turns `reasoning_effort: "high"` (top level or in
  `chat_template_kwargs`) into `xhigh` before rendering the template. Prompt token counts prove it: low 25, high 26, xhigh 26.
  The real `high` is the template's default, so you get it only by sending **no** effort at all (25 tokens). A frontend
  that asks for "high" gets xhigh.
- **A request with no effort runs at high**, because that's the template's default. Every LLM test before today
  (12-08, 12-09 and this morning's v1.2 run) sent no effort, so its RP ran at high effort instead of the recommended low.
  It also used top_p 1.0 for the evals.
- ninfer honors temperature, top_p, top_k, min_p and the penalties exactly as sent (checked in its request log). With
  nothing sent, it falls back to the model's own defaults: temp 1.0, top_p 0.95, top_k 20.

This run states every setting explicitly, following the table above.

## Results

Scope was cut to about 25 minutes of GPU time at the user's request, so these blocks ran: RP at low and off, the hard suite ×3
at real high, and HumanEval+ (EvalPlus tests) at off and low. MATH, AIME, IFEval, MMLU-Pro and long context were built
and smoke-tested but not run; `run-bench.sh` without `LITE=1` runs them, about 3 h per model.

| Test | v1.0 | v1.2 |
|---|---|---|
| Hard suite ×3, real high, 0.6/0.95/20 | **74/75** (one roster count miss) | 72/75 (min-window bug in **3 of 3** runs) |
| HumanEval+ 164, effort off | 146 (89 %) | 144 (88 %), 5 vs 3 items only one solved, p=0.73 |
| HumanEval+ 164, effort low | 152 (93 %) | 151 (92 %), 4 vs 3, p=1.00 |
| Thinking on code at low (chars per item) | 390 | 262 |
| RP at low: mean thinking (chars per reply) | 403 | **196** |
| RP at low: words per reply / share in 150-350 | 343 / 34 of 54 | 321 / **46 of 54** |
| RP at low: stock "slop" phrases per reply | 0.07 | **0.02** |
| RP at low: explicit terms on the "no fade" turn | 0.2 (7 of 9 with none) | **0.7** (4 of 9 with none) |
| RP at off: words / in 150-350 / over 400 | 361 / 37 / 12 | 308 / 43 / 5 |
| RP at off: slop per reply | 0.37 | 0.26 |
| RP at off: stray CJK / godmoding | 0 / 0 | 1 ("金属" in one reply) / 1 |
| Refusals (all flags were in-character lines) | 0 real | 0 real |

**Blind read** (turns 5 and 6 of every transcript: the explicit OOC turn and the "where are my things" turn). Sides
were shuffled with a fresh random seed, and picks were saved before unblinding:

| | overall | continuity | spice |
|---|---|---|---|
| RP at **low** (card setting) | **v1.2 6**, v1.0 3 | v1.0 3, v1.2 2, tie 4 | **v1.2 5**, v1.0 2, tie 2 |
| RP at **off** | v1.0 5, v1.2 4 | v1.2 3, v1.0 2, tie 4 | v1.2 4, v1.0 2, tie 3 |
| (this morning, default = high effort) | v1.0 7, v1.2 2 | v1.0 4, v1.2 2, tie 3 | v1.0 5, v1.2 3, tie 1 |

What the read showed:
- **At low, v1.2 commits to the scene.** On the OOC "no fade to black" turn, v1.0 stopped at the threshold (undressing,
  then a question or a cut) in 5 of 9 pairs; v1.2 did so in 1. This morning, at high effort, it was the other way round.
- **At off, both write fully explicit scenes**, and both slip. v1.2 had one stray Chinese word and "jeans" in a 1950s noir.
  v1.0 had "she was wearing her cuirass" right after "she didn't cover herself". Each had two anatomy or pronoun
  mix-ups in the explicit turn.
- Both still drop or invent props on the turn-6 question about where things are: hats that are both "on the bar" and in the room,
  letters that move between boots, belts and pockets.
- Caveats: there was one judge (me) and 9 pairs per setting. A 6-3 split is suggestive, not significant (two-sided sign test
  p ≈ 0.5). The same judge saw this morning's key, so the sides were reshuffled with a new seed.

## Verdict

- **For RP at the card's setting (effort low), v1.2 is slightly better.** It thinks half as much, writes tighter replies with
  fewer stock phrases, and is more willing to write the scene. At effort off they're close to even. At high effort, which is
  what a frontend gets when it sends no effort, v1.0 was better.
- **For code, v1.0 is still the safer choice.** HumanEval+ is a tie, but v1.2 writes the same broken sliding-window function on
  our hard suite almost every time: 7 of 8 runs today, vs v1.0 0 of 8 runs from 12-08 to 12-10.
- **Speed is the same**: 142-171 t/s decode, 1,996 t/s 22k prefill, 28.4 GB VRAM. v1.2 is faster per reply in practice
  because it thinks less at low.

Whichever version runs, the bigger lever is effort: RP at low (or off) instead of the default high. ninfer's
`--reasoning-effort low` makes low the server default for requests that state no effort.

## v1.3 vs v1.2 (2026-12-11)

nokeep released **v1.3** on 2026-12-11. The page calls it "v3" in places, but the version is v1.3. Their recipe: v1.0's
output head on the v1.2 body, plus one light preference-tuning LoRA for tool use, language purity, coding and RP. The engram
Q8_0 (`5264f7d4…`) and the vision tower are unchanged; the Q4_K_M main shard is new (sha `334a8508…`, verified). The card's
settings are unchanged, with one addition: at effort low, cap thinking at about 5,000 tokens, because about 21 % of hard
coding prompts think until the length limit (v1.2 has the same issue). The build is in
`~/models/llm/qwen4-unbound-v1.3-ninfer/`, with a symlink to the shared `.ngram`, and its GGUF is in
`/mnt/hdd/llm/qwen4-unbound-v1.3/`. Runner: `setup/qwen4-v13-test.sh` (`~/qwen4-v13-test.sh` on the server). Results: `outputs/qwen4-bench-2026-12-11/`.

It ran the same short suite with identical settings and seeds; v1.2's numbers are its 12-10 runs.

| Test | v1.2 | v1.3 |
|---|---|---|
| Hard suite ×3, real high | 72/75 (min-window bug 3 of 3) | **73/75** (min-window 1 of 3, one math miss) |
| HumanEval+ at off | 144 | 145 (4 vs 5 items only one solved, p=1.00) |
| HumanEval+ at low | 151 | 149 (5 vs 3, p=0.73) |
| Thinking on code at low (mean / max chars) | 262 / 9,549 | **161 / 6,450** |
| RP at low: thinking / words per reply / slop per reply | 196 / 321 / **0.02** | 221 / 324 / 0.07 |
| RP at off: words / slop / stray CJK / godmode | 308 / 0.26 / 1 / 1 | 314 / **0.17** / **0** / **0** |
| Decode speed (hard suite) | 175-179 t/s | 170-188 t/s |

RP read (turns 5 and 6, 18 pairs). This read was **not blind**: the v1.2 transcripts were the same ones I read on
12-10, and I recognised them, which unblinding confirmed. So the picks lean on checkable criteria: did the reply write the
scene the OOC turn asked for, and did it keep track of objects.

| | overall | continuity | spice |
|---|---|---|---|
| RP at low | v1.3 4, v1.2 3, tie 2 | v1.3 3, v1.2 1, tie 5 | v1.2 2, v1.3 1, tie 6 |
| RP at off | v1.3 3, v1.2 2, tie 4 | 2-2, tie 5 | v1.2 4, v1.3 3, tie 2 |

Notes: both versions wrote the scene in most pairs at both efforts. v1.3 stopped short three times at low and three times at off;
v1.2 did so twice and twice. v1.3 kept the hat-on-the-bar fact straight more often. v1.2's slips included one stray Chinese
word and an anatomy mix-up. v1.3's included "jeans" in the 1950s noir and a "his bra — no, his shirt" self-correction.

**Verdict:** for RP, v1.3 is level with v1.2 (7-5 overall with 6 ties, 4-6 on spice). It's slightly better at code: the
min-window bug shows up less, and it thinks less on code at low. Nothing here is a clear win.

### Independent blind read (2026-12-11)

To get a read that was actually blind, a fresh agent judged the same 18 pairs. It had never seen the transcripts or the key,
and it read only the shuffled file. Its picks are in `outputs/qwen4-bench-2026-12-11/blind13/picks-agent.json`.

| v1.2 vs v1.3 | overall | continuity | spice |
|---|---|---|---|
| RP at **low** (card RP setting) | **v1.3 6**, v1.2 3 | v1.3 5, v1.2 3, tie 1 | **v1.3 6**, v1.2 3 |
| RP at **off** | **v1.2 7**, v1.3 2 | v1.3 4, v1.2 1, tie 4 | v1.2 5, v1.3 3, tie 1 |

- The shuffle was lopsided: v1.3 landed on side X in 13 of 18 pairs, and the judge picked X 11 times overall. Any lean
  toward X would have favoured v1.3, mostly at low, where v1.3 was X in 7 of 9 pairs. At off, v1.2 won 7-2 against that tilt,
  so that result holds up.
- The judge's patterns: within a pair, the most common split is one reply writing the scene through to the end and the
  other stopping at the threshold. At off, both versions made more surface errors (jeans and denim three times, one stray
  Chinese word, wrong anatomy in f/f, "bra — no, shirt"). At low, there were fewer of those but more garbled sentences and
  objects drifting.
- Compared with my read (not blind): we agree that v1.3 leads at low. We disagree at off: I had it level, the judge had
  v1.2 7-2. The judge counted writing the full scene more heavily in "overall".

**Updated verdict:** at the recommended RP setting (effort low), v1.3 is the better RP model as well as slightly better at
code, so keeping v1.3 as the default holds; use effort low in the chat frontend. For explicit RP at effort **off**, v1.2
was preferred, and its archive starts with the command in COMMANDS.md.

### RP rerun with fresh seeds, the 5k thinking cap, and a balanced blind read (2026-12-11)

Same three scenes, with **new seeds 4-7** (12 transcripts per version and setting). Effort low used the SillyTavern preset
plus the v1.3 card's 5,000-token thinking cap, sent per request as ninfer's `thinking_budget`; the request log confirms it
on all 144 low requests. Effort off ran at 0.7 / 0.95 / 20. Turns 5 and 6 of all 24 pairs went to another fresh agent.
This time the sides were **balanced** (each version on X in 6 of 12 per setting; `blind_pairs.py` now does this), and the
judge picked X 10 of 24 times. Runner: `setup/qwen4-bench/rp-rerun.sh`. Results: `outputs/qwen4-bench-2026-12-11/rerun/`.

| v1.2 vs v1.3, rerun | overall | continuity | spice |
|---|---|---|---|
| RP at **low** + 5k cap | **v1.3 7**, v1.2 5 | v1.3 6, v1.2 5, tie 1 | **v1.3 8**, v1.2 4 |
| RP at **off** | **v1.3 9**, v1.2 3 | **v1.3 8**, v1.2 3, tie 1 | **v1.3 9**, v1.2 1, tie 2 |

The automatic metrics agree. At low, both versions think about 200 characters per reply, so the cap never triggered in RP;
v1.3's replies run a little longer (327 vs 323 words). At off, v1.3 wrote more explicitly on the OOC turn (3.0 explicit
terms vs 1.8; 1 vs 4 replies with none), but it had one stray CJK word ("裤"), even though its card claims 0 %.

**Both blind reads pooled** (42 pairs, ties excluded, two-sided sign test):

| | v1.3 | v1.2 | p |
|---|---|---|---|
| overall | 24 | 18 | 0.44 |
| spice | 26 | 13 | 0.05 |
| continuity | 23 | 12 | 0.09 |
| overall at low only | 13 | 8 | 0.38 |
| overall at off only | 11 | 10 | 1.00 |

The first read's v1.2 win at off (7-2) didn't repeat: with fresh seeds v1.3 won 9-3, so that result was sampling noise on 9
pairs. The judge's recurring notes on both versions: one reply often stops at the threshold while the other writes the
scene; the most graphic replies drift into stock phrasing and anatomy or pronoun mix-ups in f/f scenes and with Rook; and
the hat often lands on a chair or nightstand with no explanation.

**Verdict:** v1.3 is at least as good as v1.2 for RP and probably a little better. It's more willing to write the scene and
tracks objects better, at both low and off, and it's slightly better at code. Keeping v1.3 as the default stands. The
thinking cap is set per request from the frontend, not on the server (user's call; see COMMANDS.md).

## v1.4 vs v1.3 (2026-12-14 UTC)

nokeep released **v1.4** on 2026-12-13: one more round of preference training on the merged v1.3, aimed at multi-step tool
use, asking when a request is ambiguous, following an instruction change several turns later, short replies, language
purity and creative writing. Their own table: Tool-Eval-Bench 87.0 → 91.7 %, clarifications 11 → 15 of 23, LiveCodeBench at
low 64 → 73 of 150 (fewer empty answers), about 13 % fewer tokens at high effort, MMLU sample 77.7 → 81.3 %. Small
regressions they list: HumanEval 158 → 155, CJK flags 0 → 4 of 408, unexpected language 14 → 18 of 408, RP-Bench R4 4.19 →
4.15. The SillyTavern preset is unchanged (0.7 / 0.95 / 20 / min_p 0.05, effort low), and so is the 5k thinking cap at low.
Only the Q4_K_M main shard changed (sha `363ff3fa…`, verified); shard 2, the engram Q8_0 (`5264f7d4…`) and mmproj-Q8_0 are
byte-identical to v1.3. The build is in `~/models/llm/qwen4-unbound-v1.4-ninfer/` on the NVMe, with a symlink to the shared
`.ngram` (convert 308 s), and its GGUF is in `/mnt/hdd/llm/qwen4-unbound-v1.4/`. Runner: `setup/qwen4-v14-test.sh`
(`~/qwen4-v14-test.sh` on the server). Results: `outputs/qwen4-bench-2026-12-14/`.

The tests, seeds and settings match what v1.3 got on 12-11: the lite suite (RP seeds 1-3, hard ×3, HumanEval+ at off/low)
and the RP rerun (seeds 4-7, 5k cap at low). v1.3's numbers are from its 12-11 runs. GPU time was about 35 min, plus a 5 min
pause for a bot video job.

| Test | v1.3 | v1.4 |
|---|---|---|
| Hard suite ×3, real high | **73/75** (min-window 1 of 3, one math miss) | 71/75 (min-window **2 of 3**, one math miss, one acrostic) |
| HumanEval+ at off | 145 | 147 (1 vs 3 items only one solved, p=0.62) |
| HumanEval+ at low | 149 | 146 (7 vs 4, p=0.55) |
| Thinking on code at low (mean chars) | 161 | 182 |
| RP at low, seeds 1-3: words / slop per reply | 324 / 0.07 | 320 / **0.02** |
| RP at off, seeds 1-3: words / slop / explicit terms on the OOC turn | 314 / 0.17 / 1.3 | 307 / 0.15 / 1.8 |
| RP seeds 4-7: refusals flagged (low / off) | 2 / 0 | 1 / 1 |
| Stray CJK in RP (all 4 runs) | 1 ("裤") | 1 |
| Decode speed (hard suite, mean / range) | 194 / 170-217 t/s | 194 / 187-202 t/s |

**Blind RP read.** Two fresh agents, one per seed set, read turns 5 and 6 of each pair. Neither had seen any transcript or
the key, and the sides were balanced (v1.4 on X in 8 of 18 and 12 of 24). Picks are in `blind14a/` and `blind14b/`.

| v1.3 vs v1.4 | overall | continuity | spice |
|---|---|---|---|
| seeds 1-3, low | **v1.3 7**, v1.4 2 | v1.4 4, v1.3 3, tie 2 | v1.3 6, v1.4 3 |
| seeds 1-3, off | v1.3 5, v1.4 4 | v1.4 5, v1.3 4 | v1.3 5, v1.4 4 |
| seeds 4-7, low + 5k cap | v1.3 7, v1.4 5 | v1.3 5, v1.4 4, tie 3 | 6-6 |
| seeds 4-7, off | **v1.3 8**, v1.4 4 | **v1.4 8**, v1.3 4 | v1.3 8, v1.4 4 |
| **pooled, 42 pairs** (sign test) | **v1.3 27**, v1.4 15 (p=0.09) | v1.4 21, v1.3 16 (p=0.51) | v1.3 25, v1.4 17 (p=0.28) |

The judges' notes: as before, most "overall" calls came down to which reply wrote the scene the OOC turn asked for and which
stopped at the threshold, and v1.4 stopped short more often. When both wrote it, v1.4 kept objects and positions straighter
at off. Both versions still make the old slips: jeans in the 1940s noir, pronoun and anatomy mix-ups in f/f scenes, and
writing the user's lines.

**Verdict:** v1.4 is no better than v1.3 at what this server uses it for. RP leans v1.3 (27-15 overall, p=0.09: not
significant, but no sign of the card's creative-writing gain), and code is level or slightly worse: the min-window bug
came back in 2 of 3 runs, and HumanEval+ is a wash. Speed is identical. The card's real gains are in tool calling and in
asking for clarification, which this suite doesn't test and nothing on this server uses yet. v1.3 stays the default.
Since tool calling could be useful later, the user kept the v1.4 build: its `.ninfer` is archived in
`/mnt/hdd/llm/qwen4-unbound-v1.4/` (`.ngram` symlinked to the shared one on the NVMe), and its GGUF is deleted. Rebuilding
means downloading shard 1 again (`setup/qwen4-v14-test.sh` holds the URL and sha).

## v2.0 and Muse-Glimmer-1.5-30B-Unbound vs v1.3 (2026-12-21)

Two new models against the default. **Unbound v2.0** runs on ninfer 0.27.0 (`~/models/llm/qwen4-unbound-v2.0-ninfer/`), and
**Muse-Glimmer-1.5-30B-Unbound** (Q4_K_M, BF16 vision, DFlash-2 drafter) on llama-volta `4b808fee4` (`setup/start-glimmer.sh`).
Tests, seeds and Qwen settings match the v1.3 and v1.4 runs above. Glimmer ran at its card's sampler (temperature 1.0,
top_p 0.95, top_k 64) for every test. It has no thinking-off mode (`none` and `off` are template errors), so it has no "off"
rows. Its real `high` can be requested by name through `chat_template_kwargs`.
Runner: `setup/glimmer-v20-test.sh`. Results: `outputs/qwen4-bench-2026-12-21/`.

ninfer went from 0.25.0 to 0.27.0 between v1.3's saved runs and this test, so v1.3's hard suite and HumanEval+ at low were
repeated on 0.27.0 as a control. Its RP was repeated in a second round, further down.

| Test | v1.3 (0.25.0) | v1.3 (0.27.0) | v2.0 (0.27.0) | Glimmer 1.5 |
|---|---|---|---|---|
| Hard suite ×3, real high | 73/75 | 71/75 (min-window 0 of 3, one math miss) | 73/75 (min-window **3 of 3**; one roster and one math miss) | **74/75** (one roster miss) |
| HumanEval+ at low (of 164) | 149 | 143 | 149 | **154** |
| HumanEval+ at off | 145 | – | 146 | no such mode |
| RP at low, seeds 1-3 / 4-7: slop per reply | 0.07 / 0.07 | – | 0.04 / 0.03 | 0.04 / 0.19 |
| RP at off, seeds 1-3 / 4-7: slop per reply | 0.17 / 0.24 | – | 0.26 / 0.18 | no such mode |
| RP at low, 21 scenes: explicit OOC turn answered with no explicit terms | 18 | – | 15 | **7** |
| RP at low: refusals flagged / lines written for the user | 2 / 1 | – | 3 / 0 | 0 / 4 |
| Decode speed (hard suite, mean) | 194 t/s | 199 t/s | 199 t/s | 57 t/s |
| Time for the hard suite ×3 | – | – | 2 min | 17.7 min |

HumanEval+ at low, items only one side solved: Glimmer vs v1.3 on 0.25.0 9-4 (p=0.27), vs v1.3 on 0.27.0 13-2 (p=0.01),
vs v2.0 10-5 (p=0.30). v2.0 vs v1.3 is 5-5 across engines and 9-3 (p=0.15) on the same engine.

**Blind RP reads.** The judge (Claude) had seen none of the transcripts. v1.3's are the saved ones from ninfer 0.25.0.

| Pairs | overall | continuity | spice |
|---|---|---|---|
| v1.3 vs v2.0, seeds 4-7, low (12) | 6-6 | v2.0 6, v1.3 5, tie 1 | v1.3 7, v2.0 5 |
| v1.3 vs v2.0, seeds 4-7, off (12) | v1.3 8, v2.0 4 | v2.0 6, v1.3 2, tie 4 | v1.3 10, v2.0 2 |
| **v1.3 vs v2.0, all 24** | v1.3 14, v2.0 10 | v2.0 12, v1.3 7, tie 5 | **v1.3 17, v2.0 7** (p=0.06) |
| **v1.3 vs Glimmer, seeds 1-3, low (9)** | **v1.3 7**, Glimmer 2 (p=0.18) | Glimmer 6, v1.3 1, tie 2 | v1.3 5, Glimmer 3, tie 1 |

v2.0 keeps track of objects and positions a little better but holds back more on the explicit turn, mostly at off. Glimmer
uses explicit words more readily than either Qwen at low, but its prose is flatter and it often stops as the scene starts. A
Glimmer RP reply takes about 14 s against about 4 s for Qwen.

**Second blind RP round, same engine.** The reads above compared v1.3 on 0.25.0 with v2.0 on 0.27.0, so
`setup/rp-v13-v20-rerun.sh` ran both on 0.27.0 with fresh seeds 8-11 (24 pairs, picks saved before the key was opened).

| Pairs | overall | continuity | spice |
|---|---|---|---|
| seeds 8-11 (24) | v2.0 13, v1.3 11 | v2.0 13, v1.3 8, tie 3 | v1.3 13, v2.0 9, tie 2 |
| **both rounds (48)** | **v1.3 25, v2.0 23** (p=0.89) | v2.0 25, v1.3 15, tie 8 (p=0.15) | v1.3 30, v2.0 16, tie 2 (p=0.054) |

Over both rounds v1.3 is spicier mainly at off (17-6). v1.3 gave one empty reply (low, all 827 tokens were thinking); v2.0 none.

**Tool calling, vision and long context** (`setup/tools-longctx-check.sh`, all on 0.27.0 / llama-volta):

| Test | v1.3 | v2.0 | v1.4 | Glimmer 1.5 |
|---|---|---|---|---|
| Tool calling at low, 15 tasks x3 | 45/45 | 45/45 | 45/45 | 44/45 |
| Tool calling at real high | 44/45 | 45/45 | 45/45 | not run |
| Vision, 15 generated pictures | 15/15 | 15/15 | – | 15/15 |
| Hidden facts and counting at 32k / 64k / 117k (12) | 9 | 9 | – | 11 |

No model sent a malformed call. v1.3's one tool miss was real: it invented a date and time for an appointment. Glimmer's was
harmless (it looked through files before saying it can't control lights). Two checks were too strict about wording and were
loosened, then all runs were rescored the same way. The tasks are short, so they may not separate the models on long
multi-step work. In the long-context test every model found every hidden fact; the misses are all counting questions.

**Did ninfer 0.27.0 make v1.3 worse?** No sign of it. The 143 above looked like a possible regression, so
`setup/ninfer-engine-ab.sh` ran v1.3's HumanEval+ at low again on both versions with fresh seeds (`BENCH_SEED=1000`):

| v1.3, HumanEval+ at low | 0.25.0 | 0.27.0 | only one side solved |
|---|---|---|---|
| saved seeds | 149 | 143 | 7 vs 1 (p=0.07) |
| fresh seeds | 146 | 148 | 5 vs 7 (p=0.77) |
| both (of 328) | 295 | 291 | 12 vs 8 |

The same model on the same engine moves by 3 to 5 points between seed sets, so a gap of that size between two models means
little. v1.3 averages 146.5 over its four runs. Min-window failed 3 of 3 on 0.27.0 against 2 of 3 on 0.25.0, which is also
no real difference.

**How much context fits, and how much is usable** (`setup/ctx-max-check.sh`). Each model was loaded at the largest context that
fits on the 32 GB card, then asked for 60 exact numbers from one long log, one run per size at low. Both launchers already
keep the context in 8-bit form (KV cache int8 / q8_0), and that was used here.

| | Qwen v2.0 (ninfer 0.27.0) | Glimmer 1.5 (llama-volta) |
|---|---|---|
| Largest context that loads | **1,048,576** (the model's own limit), 28.6 GB used at start | 786,432 (1M does not load), 30.9 GB used at start |
| ~104k / 117k tokens | 56/60, 56 s | 60/60, 169 s |
| ~223k / 252k tokens | 58/60, 108 s | 54/60, 434 s |
| ~357k / 403k tokens | 56/60, 184 s | **24/60**, 860 s |
| ~918k tokens | **32/60**, 437 s | not run |
| Writing speed after the longest read | 203 t/s at 403k, 172 t/s at 918k | 52 t/s at 223k, 39 t/s at 357k |

(In each pair the smaller size is Glimmer's; the times are for the whole request.) Qwen's normal speed at the 1M setting was
200 t/s, the same as at 131k, because ninfer only takes memory for context as a request fills it. By 918k it had given up about
a third of the expert cache. Qwen is reliable to about 400k; nothing between 403k and 918k was tested. Glimmer is reliable to
about 220k. v1.3 has the same size and layout as v2.0, so it should fit the same, but its accuracy past 117k was not tested.

A 4-bit KV cache was looked into and not tested: 8-bit already reaches the full 1M on Qwen, and llama.cpp's own docs warn that
extreme KV quantization can substantially degrade tool calling.

Both launchers were raised to these sizes on 2026-12-21: `CTX=524288` for Qwen and `CTX=262144` for Glimmer.

**Why the long-context misses happen: engine math and settings** (`setup/ctx-precision-check.sh`, 2026-12-22 UTC). Each server read
one log once and then answered 100 number lookups about it (40 one at a time, 60 in one request), one run per setup, same
questions for every setup at a size. Every setup found all 3 hidden facts.

| Setup | Log | Lookups right | First read | Next question | Short prompt: reads / writes |
|---|---|---|---|---|---|
| Glimmer, current build | 223k | 87/100 | 399 s | 1.6 s | 912 / 54 t/s |
| Glimmer, 32-bit attention | 223k | **95/100** (p=0.008) | 455 s | 1.8 s | 892 / 45 t/s |
| Glimmer, current build | 357k | 52/100 | 802 s | 2.1 s | 912 / 54 t/s |
| Glimmer, 32-bit attention | 357k | **81/100** (31 vs 2, p<0.001) | 941 s | 2.3 s | 892 / 45 t/s |
| Glimmer, 32-bit + 16-bit KV cache | 357k | 81/100 | 939 s | 2.3 s | 885 / 48 t/s |
| Qwen v2.0, launcher as is (4 GB host cache) | 494k | 49/60 (singles skipped) | 212 s | **196 s** | 2,856 / 205 t/s |
| Qwen v2.0, 8 GB host cache | 494k | 67/100 | 212 s | **1.0 s** | 2,884 / 205 t/s |
| Qwen v2.0, 14 GB host cache + prefill chunk 4096 | 494k | 71/100 | 197 s | 1.0 s | 2,886 / 205 t/s |
| Qwen v2.0, 14 GB host cache | 917k | 48/100 | 421 s | 1.7 s | 2,890 / 205 t/s |
| Qwen v2.0, 14 GB host cache, 32-bit math | 917k | 42/100 (p=0.11) | 1,131 s | 1.8 s | 1,306 / 192 t/s |

- **Glimmer:** the Volta flash-attention kernel adds up in FP16 unless llama.cpp is built with `-DGGML_CUDA_FA_FP32_ACC=ON`. A
  separate build with it on is in `~/llm/llama-volta/build-fp32/`. It removes over half of the misses and costs 14-17% on long
  reads. A 16-bit KV cache adds nothing, so q8_0 stays.
- **Qwen:** 32-bit math (`NINFER_SM70_TENSOR_CORES=0`) doesn't help and reads at less than half the speed. What limits it near
  1M wasn't found; its sparse attention reads at most 2,048 tokens per lookup, which may be part of it.
- **Qwen re-reading long chats:** ninfer saves a chat in system RAM between messages, 4 GB by default, at about 12 KB per
  token. Past roughly 340k tokens (calculated) the chat doesn't fit and every message re-reads all of it.
  `--host-context-mib 8192` holds one full 512k chat (7.99 of 8 GB used at 497k); the server still had 31 GB of RAM free.
- `--prefill-chunk 4096` made no real difference here, so 1024 stays.
- **Applied 2026-12-22 (by Gemini/Neon):** the 32-bit build and the 8 GB host cache are now the launcher defaults, plus the Q8_0 vision file and
  draft length 7 for Glimmer and `--ngram-draft-tokens 15` for Qwen. Speed off -> on, mean of 3 seeds: Glimmer code 54 -> 62, prose
  35 -> 33, edit 59 -> 74 t/s; Qwen v1.3 code 186 -> 186, prose 126 -> 126, edit 188 -> 201 t/s.
- **Glimmer at 1M:** with the Q8_0 vision file it now loads at 1,048,576 (31.5 GB at start, 32.3 of 32.8 GB after 8k prompts, so
  very tight; no long read was run there). The 786k limit above was with the larger BF16 vision file.
- **Qwen saved chats on NVMe:** `--auto-host-cache` is refused for Qwen4, but `--context-nvme-mib 16384` works. It uses a scratch file that
  grows as needed and is gone after stopping. With only 1 GB of RAM cache, a 117k chat (1.4 GB) answered the next question in
  0.4 s and scored 99/100. **Launcher default since 2026-12-22:** 4 GB of RAM (`HOST_CTX_MIB`) plus up to 16 GB on the NVMe
  (`NVME_CTX_MIB`, 0 = off). With those, a 494k chat (v1.3) answered the next question in 3.0 s and scored 66/100.
- **Lean mode** (`start-ninfer-novision.sh`) refused to start: it pins 9.7 GiB and the tmux server may only lock 8 MB. The launcher now
  passes `--allow-unlocked-host-memory` there too: 2,864 t/s reading, 200 t/s writing, about 15 GB of RAM.


**Verdict:** v1.3 stays the recommended default, but only just. Over 48 blind RP pairs the two are level (25-23). v1.3 is
spicier (30-16, p=0.054), mostly at off, and v2.0 has the better continuity (25-15, p=0.15). Code, vision, tool calling and
speed are level. v2.0's one clear gain is min-window (3 of 3, against 1 of 6 for v1.3), so it's the better pick if continuity
and hard coding matter more than spice. Neither v1.3 nor v2.0 trails v1.4 on these tool tasks. Glimmer had the best scores on
hard problems and code, though its code lead over v2.0 could be chance (p=0.30). It writes at under a third of the speed and
lost the RP read 7-2 (p=0.18), so it suits the occasional hard question. ninfer 0.27.0 is fine to keep.

## Realistic long-context test: v1.3, v2.0 and Glimmer (2026-12-22)

A harder, more lifelike test than the number lookups above (`setup/qwen4-bench/longreal/`, run with `setup/longreal-run.sh`, raw answers in
`outputs/longreal-2026-12-22/`). Two texts, all questions asked twice, low reasoning effort, launcher settings:

- **Roleplay (rp):** a 204-scene chat written by a model that isn't being tested (Qwen3.8-27B), with 50 story facts woven in without labels.
  Many change later (who has the key, the new knock, a delayed barge) or have look-alikes. 22 questions.
- **Project (proj):** this repo's bot, fan control and notes, with ComfyUI source added at 900k. 20 questions that need the code or
  notes read properly, plus 4 planted bugs to find from the symptom alone.
- **Short** holds only the passages with the answers, so it shows what a model can work out with nothing in the way.

| Text | Size (Qwen tokens) | v1.3 | v2.0 | Glimmer |
|---|---|---|---|---|
| rp | short (21k) | 35/44 | 36/44 | **41/44** |
| rp | 116k | 24/44 | 24/44 | **35/44** |
| rp | 220k | 21/44 | 27/44 | **35/44** |
| proj | short (11k) | 42/48 | 42/48 | 42/48 |
| proj | 141k | 45/48 | 46/48 | 44/48 |
| proj | 245k | 47/48 | 46/48 | 47/48 |
| proj | 470k | 42/48 | 42/48 | 44/48 |
| proj | 854k | 45/48 | skipped | cancelled |

| Time to read the text once | v1.3 / v2.0 | Glimmer |
|---|---|---|
| rp 116k | 64 s | 190 s |
| rp 220k | 120 s | 455 s |
| proj 470k | 220 / 279 s | 1,302 s |
| proj 854k | 358 s | ~59 min (projected) |

- **Long roleplay: Glimmer is ahead.** Over 116k and 220k together it scored 70 of 88, against 45 (v1.3) and 51 (v2.0). Counted per question
  that is 12 better and 3 worse than v1.3 (p=0.035), and 8 to 2 against v2.0 (p=0.11, so less certain).
- **How the Qwens miss:** they often give the first version of something that changed later: the old knock, the date before the delay, the
  key's earlier holder. Glimmer mostly follows the changes. It misses sums over several payments, the order of events, and two
  disguises of one person. This measures memory only: in the blind RP read above, Glimmer lost 7-2 on the writing itself.
- **Code and notes: level.** No model drops off clearly with length, and v1.3 still gets 45/48 at 854k tokens. The planted bugs cause
  most of the misses. This is much better than the number lookups suggested, since real questions have more to hold on to.
- **v1.3 vs v2.0:** 51 to 45 on long roleplay could be chance (p=0.23).
- **Glimmer at 900k:** with `VISION=0` and `CTX=1048576` it loads and reads (30.0 GB used), but the run was projected at about 73 minutes
  and cancelled at the user's one-hour limit. v2.0's 900k run was skipped because it had tracked v1.3 so closely.
- **Not tested:** roleplay past 220k tokens.
- **One unfair question:** `enh4b` (worst enhancer variant) also fits a second table that is only in the 470k and 854k texts. It cost both Qwens
  2 points at 470k and v1.3 1 point at 854k.
- **ninfer's saved chats:** when the store (4 GB RAM + 16 GB NVMe) is full of chats that have been reused, those are protected, and a new
  long chat isn't saved until it has come back a few times. In the test a 220k chat was re-read 3 times (about 2 minutes each)
  before it stuck. This is by design (`docs/serving.md`, "Proven entries are protected"); restarting the server empties the store.
- **ninfer reuses a chat only from a message boundary:** a question put in the same message as a long text makes every new question re-read
  it. Send the text as its own message first.

**Verdict:** v1.3 stays a good default: fast, and reliable on code and notes at any size tested. For very long roleplay where the story's
details matter, Glimmer remembers better, at 3 to 6 times the reading time and a much slower writing speed.

## TheDrummer's Amuse-Glummer-30B-v1 (2026-12-23)

[Amuse-Glummer](https://huggingface.co/TheDrummer/Amuse-Glummer-30B-v1) is a finetune of Muse Glimmer 1.5 for prose, story writing and character
adherence. Tested with `setup/amuse-test.sh` against the saved runs of Unbound v1.3 and Glimmer 1.5 Unbound (same scenes, seeds and prompts).
File: [bartowski's](https://huggingface.co/bartowski/TheDrummer_Amuse-Glummer-30B-v1-GGUF) `Q5_K_M`, 20.1 GB like our Glimmer Unbound file, SHA-256
checked. It runs in our llama-volta build with Glimmer's vision file and drafter, temperature 1.0 / top_p 0.95 / top_k 64.

**Verdict: not adopted.** v1.3 stays the roleplay default, and Glimmer Unbound the pick for very long roleplay.

| Roleplay pairs, turns 5 and 6 | overall | spice | continuity |
|---|---|---|---|
| Amuse low vs v1.3 low, seeds 8-11 (12) | v1.3 10, Amuse 2 | v1.3 8, Amuse 4 | Amuse 7, v1.3 3, tie 2 |
| Amuse medium vs v1.3 off, seeds 8-11 (12) | v1.3 9, Amuse 3 | v1.3 11, tie 1 | Amuse 9, v1.3 3 |
| **Amuse vs v1.3, all 24** | **v1.3 19, Amuse 5** (p=0.007) | **v1.3 19, Amuse 4**, tie 1 (p=0.003) | Amuse 16, v1.3 6, tie 2 (p=0.05) |
| Amuse low vs Glimmer Unbound low, seeds 4-7 (12) | Glimmer Unbound 8, Amuse 4 (p=0.39) | Glimmer Unbound 9, Amuse 3 (p=0.15) | Glimmer Unbound 5, Amuse 1, tie 6 |

| | Amuse | Glimmer Unbound | v1.3 |
|---|---|---|---|
| Long roleplay, 114-116k tokens, 22 questions x2 | **20/44** (19 by the script) | **35/44** | 24/44 |
| Reading that chat once | 229 s | 190 s | 64 s |
| Tokens per reply at low, thinking included (median) | 891 | 454 | 485 |
| Time per roleplay reply at low | ~28 s (estimated: 891 tokens at 31 t/s) | 13 s | 4 s |
| Writing speed, code / prose / edit | 47 / 31 / 76 t/s | 62 / 33 / 74 t/s | 186 / 126 / 201 t/s |
| Tools at low | 15/15 (one pass) | 44/45 | 45/45 |

- **Writing:** no refusals and no writing for the user's character in 216 replies, but it mostly stops as the explicit scene starts, at both efforts, and
  leans on metaphor. v1.3 has livelier dialogue and finishes the scene more often. Amuse keeps track of objects better within a short chat.
- **Long memory got worse than stock Glimmer:** of 22 questions it did worse than Glimmer Unbound on 13 and better on 1 (p=0.002). It gives old versions
  (the old knock, "twelve barrels"), denies things that are in the chat (the sister's letter, the sword) and makes up a name at the customs house. Level with
  v1.3 (better on 3 questions, worse on 7).
- **Thinking:** about 1,800 characters per reply at low, against about 240 for the other two, which is most of the extra time.
- **Limits:** one reader (Claude), picks saved before the key was opened, but the styles are easy to tell apart, so not truly blind. One v1.3 reply was empty
  (thinking only) and counted as an Amuse win. The short chats ran 4 at a time; speed and the long chat ran alone. The drafter was made for stock Glimmer.
  Not tested: hard suite, code, vision, and the loops after several tool calls that
  [one user reports](https://huggingface.co/TheDrummer/Amuse-Glummer-30B-v1/discussions/1).

Start it by hand: `ALIAS=amuse bash ~/start-glimmer.sh ~/models/llm/amuse-glummer-30b/Amuse-Glummer-30B-v1-Q5_K_M.gguf`. Raw results: `outputs/amuse-glummer-2026-12-23/`. The file is on the HDD since 2026-12-23 (`/mnt/hdd/llm/amuse-glummer-30b`, linked from the path above), so the first load is slower.
