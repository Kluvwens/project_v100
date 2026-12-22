# LLM speedup work (started 2026-12-22): what to clean up

Everything here was made by this work. Nothing listed was there before. The launchers use the two engines marked "live".
Status: `keep` = part of the result, `delete` = safe to remove when the work is done, `decide` = depends on the outcome.

## Server (v100)

| Path | What | Status |
|---|---|---|
| `~/llm/ninfer-dev/src` | full clone of ashalliants/ninfer-3090 (203 MB) | keep: `build-ninfer.sh` builds updates from it |
| `~/llm/ninfer-dev/n27` | build tree of the installed ninfer (the engine itself is copied to `~/llm/ninfer-v100/ninfer-0.27.0-q4k-down/`) | delete with `git -C ~/llm/ninfer-dev/src worktree remove --force` |
| `~/llm/llama-dev` | our Glimmer build: llama-volta 4b808fee4 + the four-line patch, in `build-fp32/`; the live Glimmer engine | keep |
| `~/llm/llama-dev-build.log`, `llama-dev-build2.log`, `llama-dev-build3.log`, `~/llm/ninfer-n27-build.log`, `ninfer-n27-test-build.log` | build logs | delete |
| `~/llm/speedup/` | build scripts and patches, copied from `setup/llm-speedup/` (`build-ninfer.log` can go) | keep |
| `~/llm/ninfer-dev/v0.27.0-rtx3090/` | test run of `build-ninfer.sh` | delete the same way |
| `~/llm/ninfer-v100/ninfer-0.27.0-q4k-down/` | the live Qwen engine (0.6 GB) | keep |
| `~/start-ninfer.sh.bak-20261222`, `~/start-glimmer.sh.bak-20261222` | launchers before the switch (also in git) | delete |
| `~/llm/bench/speed_ab.py`, `speed-ab-run.sh`, `prefill-profile.sh`, `glimmer-profile.sh`, `step_ab.sh`, `prof_report.py` | benchmark scripts (copies are in `setup/qwen4-bench/`) | keep |
| `~/llm/bench/out/speed-ab.jsonl`, `speed-ab-q1.log` | results | copied to `setup/llm-speedup/results/`: delete |
| `~/llm/bench/out/prof/` | nsys profiles (large) | delete |
| `~/llm/bench/out/prof-base.log`, `prof-glimmer.log`, `prof-glimmer2.log`, `prof-glimmer3.log`, `mm-test*.log`, `step-ab*.log`, `glimmer-all-types-experiment.patch`, `final-glimmer.sh`, `final-glimmer-q.sh`, `final-glimmer-q2.sh`, `glim-final*.log`, `glim-final/`, `speed-ab-g*.log`, `speed-ab-q*.log`, `moe-test.log`, `final-qwen-q.sh`, `moe-unit.sh`, `qwen-final.log`, `qwen-final/`, `switch-check*.sh`, `switch-check*.log`, `switch-vision-*.json` | profile reports, Glimmer sweep logs | delete after the write-up |
| `/tmp/q1.txt`, `/tmp/g1.txt`, `/tmp/g2.txt`, `/tmp/g3.txt`, `/tmp/q2.txt`, `/tmp/q3.txt`, `/tmp/ab-start.log`, `/tmp/cp.log`, `/tmp/tw.py`, `/tmp/tw.log` | scratch | delete |

## PC

| Path | What | Status |
|---|---|---|
| `setup/llm-speedup/` | patches, reapply script, this list | keep |

## Downloads

| Path | What | Status |
|---|---|---|
| `~/llm/ninfer-dev/deps/` | 9 Ubuntu build packages (9.4 MB) unpacked privately, used only to compile ninfer | delete: replaced on 2026-12-22 by the same packages installed with apt (those stay; `build-ninfer.sh` uses them) |

## Must be back to normal at the end

- tmux session `llm` stopped (the bot holds video jobs while the LLM answers on :8080)
- 32 GB ComfyUI (`comfy`) still running; it was not stopped for these tests
- `~/llm/llama-volta`, `~/llm/ninfer-src` and the installed ninfer 0.27.0 untouched
