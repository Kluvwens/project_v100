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
