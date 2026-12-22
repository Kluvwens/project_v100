# LLM speedup work (2026-12-22): what is left on the server

Cleaned up on 2026-12-22 (user's OK): build folders, private Ubuntu packages, logs, nsys profiles, test outputs, scratch files and launcher
backups. The results worth keeping are in `results/`.

| Path | What | Status |
|---|---|---|
| `~/llm/ninfer-v100/ninfer-0.27.0-q4k-down/` | the live Qwen engine (0.6 GB) | keep |
| `~/llm/llama-dev/` | the live Glimmer engine (`build-fp32/`) and its source | keep |
| `~/llm/speedup/` | rebuild scripts and patches, copied from this folder | keep |
| `~/llm/ninfer-dev/src` | clone of ashalliants/ninfer-3090 (203 MB) that `build-ninfer.sh` builds updates from | keep |
| `~/llm/ninfer-dev/<version>/` | build folder left by each `build-ninfer.sh` run (~2 GB) | delete after a build: `git -C ~/llm/ninfer-dev/src worktree remove --force <folder>` |
| `~/llm/bench/speed_ab.py`, `speed-ab-run.sh`, `prefill-profile.sh`, `glimmer-profile.sh`, `step_ab.sh`, `prof_report.py` | benchmark scripts, copied from `setup/qwen4-bench/` | keep |

Installed with apt (user, 2026-12-22): pkg-config, libavcodec-dev, libavformat-dev, libavutil-dev, libswscale-dev, libcurl4-openssl-dev,
libzstd-dev.
