# V100 audit follow-up · December 11, 2026

**Deployed to `v100.local` on December 11, 2026 (New York time).** The [audit](AUDIT-2026-12-11.md) captures the earlier state. All 53 release files, including the updated graph test runner, match the latest server snapshot. The operator installed the systemd fan unit.

## Reverted on December 12

The operator did not want the scripts to behave differently. These went back to their versions from before the audit, in the checkout and on the server:

- **Launchers:** `start-*.sh`, `comfyui-rollback.sh`, `restart-bot-when-idle.sh` and the Qwen4 converter and swap scripts. They replace what is running again. `gpu-handoff.sh`, `stop-comfy.sh`, `select-ninfer.py`, `qwen_artifact.py` and the `v100_admission` node are gone.
- **Benchmarks:** all runners and graders. Podman, `grade_sandbox.py` and the run manifests are gone. Generated code is graded directly on the server again, with the earlier time and memory limits.
- **Caption guard:** unrequested nudity causes up to two retries and never fails the job.
- **Backups** no longer need an empty queue. The bot's state, job log and config are copied first and packed from that copy. Uploads of queued jobs are still left out.

Kept: the bot's queue, privacy and reconnect fixes, the fan controller changes, the caption truncation and cancel checks, the Ideogram cache fix and the verified backup transfer. The bot still treats a tmux session named `llm` or `benchllm` as a busy card, which also covers model loading. Lines below that mention the admission guard or locks describe the first deployment.

## Deeper review on December 12

Everything left of the audit's changes was compared with the version before it. Fixed, and deployed at 05:22 UTC:

- **Reference videos:** 23.976 fps clips got a doubled first frame and ran one frame late. Clips with a damaged part were rejected, they are used up to that part again.
- **Jobs after downtime:** a job whose deadline passed while the bot was down was cancelled after 0.1 seconds. It gets at least a minute again.
- **`/cancel`:** works for your own jobs from any channel again, and can be repeated if ComfyUI didn't answer the first time.
- **`/queue`:** shows your own jobs from any channel, and everything to the owner. Others' jobs in other channels stay hidden.
- **Damaged `state.json`:** kept the bot offline in a restart loop. The bot now sets the file aside and uses the previous save. A saved job for a card that is no longer configured had the same effect.
- **File permissions:** ComfyUI and tmux inherited the bot's private umask when the bot started them first after a reboot.
- **Fans:** ports can be rewired in `fancurve.json` without a restart, and `fanctl.py set` accepts ports that aren't configured yet.
- **Captions:** the same text quoted twice in different case than the caption caused needless retries.

Kept on purpose: pause, resume and the character adapter are owner-only (the README always said so, guild admins could use them before). Fans go to 100 % when the controller stops reporting RPM or one of a card's two temperatures is missing.

Offline suites: 139 bot, 11 caption and 7 fan checks. Live after the restart: a small non-GPU job on both ComfyUIs, following up a finished job, a 23.976 fps clip frame for frame, a caption with the same text quoted twice, and setting an unconfigured fan port. The Discord commands, the damaged queue file and the umask after a reboot were only tested offline. Previous files are in `~/v100-deep-1212/before/` on the server.

## Third audit on December 12

Four findings of the [audit of December 12](AUDIT-2026-12-12.md) were fixed and deployed at 06:07 UTC. The others were left: they need a hand-edited state file, a song without audio or similar.

- **`/cancel`:** a running job left `state.json` before ComfyUI had confirmed the cancel, so a restart at that moment lost track of it. It now stays, marked as cancelled, until it ends. It isn't posted. A job cancelled before it was sent is still dropped at once.
- **ComfyUI errors:** a 5xx answer to a new job fails it at once with the error. Since the first deployment it took 12 seconds and hid the reason.
- **Fan failsafe:** cron waits 90 seconds without a status update again, not 10, and a clock set back no longer triggers it.
- **Captions:** a photo among the objects of a scene no longer doubles the illustration prefix.

Offline suites: 144 bot, 12 caption and 8 fan checks. Live after the restart: both ComfyUIs and the bot up without errors, the fan status healthy and one caption in 18 seconds. The four cases themselves were only tested offline. Previous files are in `~/v100-neon-1212/before/` on the server.

## Verified on the server

- Both ComfyUI lanes started with the admission guard and Qwen3-VL as the default caption backend. The locked lanes returned HTTP 503 to an empty submission. Four stale Magic Prompt workflows were regenerated. All 48 generated workflows on each lane match the current schema.
- Two synthetic, text-only caption jobs completed in 12 and 15 seconds. Both retained the exact sign text and an opaque background. No images were rendered. The expanded D256 check passed for both tile sizes, unequal lengths, batch two and broadcast keys and values. Worst relative RMS error against the FP32 reference was 0.000294.
- The bot reconnected, both queues were empty, and the queue files and logs had owner-only access. The fan stop hook commanded 100% on all channels during a controlled restart. The new process reported an OOM score adjustment of −900, fresh GPU and HBM readings, matching duty reports and four working RPM readings.
- The bot passed 126 offline checks after the follow-up. The fan and caption suites each passed six. Four maintenance checks and the graph checks for 1,870 bot combinations and 48 sidebar workflows passed locally. No user-facing Discord jobs, full image comparisons, model conversions or extended LLM benchmarks were run.
- Local backups are `server-backup/2026-12-11_224935_f5f74c7a` and `server-backup/2026-12-11_230003_62d7ef13`. Both have 613 readable job records. The release directory on the V100 is `~/v100-release-1211-2249/`. Its `before/` directory holds previous versions of the affected files and four sidebar workflows. The initial staging archive predates the last bot permission fix.

## Queue, media and YuE2 follow-up

- The bot saves a prompt UUID before submitting a graph. On each live ComfyUI lane a text-only probe recovered the same job after a simulated disconnect following acceptance and again on client resume. Each lane received one submission. The offline suite also simulated losing the HTTP reply itself. An unconfirmed submission can still fail, and Discord can still duplicate a post if its acknowledgement is lost.
- A restored job waiting in the bot queue now sends cancellation to the original lane and remains tracked on an unconfirmed cancellation. The bot records acknowledged deliveries before deleting status messages. It retries failed output downloads individually. The graph runner retains successful batch members under separate filenames.
- The installed media converters kept exactly two seconds of audio at seven sample rates from 8 through 96 kHz. At 12, 24, 30 and 60 fps, a one-second scene change landed on frame 24 in the 24 fps output. All six image sizes stayed within the pixel budget.
- [The YuE2 check](setup/check-yue2.py) ran in a separate GPU process with the installed checkpoint. Eight comparisons covered one and two chunks, guidance scales 1 and 2, budget exhaustion and forced early stops. Maximum relative RMS error against stock acoustic conditioning for the same tokens was 0.001626. The test shortened the context in memory to move the boundary to eight tokens. Full-length audio and listening quality remain untested.
- The bot restarted while both lanes were idle, logged in and reported no startup errors. The latest local snapshot is `server-backup/2026-12-11_232204_b3dabfc2` with 613 readable job records. Use this snapshot or the checkout for the current release. The V100 directory `~/v100-review-1211-2304/` contains the five-file manifest and the preceding bot files in `before/discord-bot/`. To revert only this follow-up, drain the queues, restore the five Python files listed in that manifest together and restart the bot. Keep live state and credentials in place.

## Review fixes

A second review on December 11 (ET) found regressions in the deployed files. These three were deployed at 04:53 UTC on December 12. Previous versions are in `~/v100-fixes-1211/before/` on the server:

- `discord-bot/comfy.py`: with ComfyUI gone (crash, reboot, power cut) the bot retried a refused connection until the job's full timeout, 30 minutes or more, and held the card's queue. It now gives up after 30 seconds and the next job starts ComfyUI again.
- `ideogram_magic_fast/prompt_enhancer.py`: explicit prompts without the word "nude" and "shirtless" prompts failed or were dressed.
- `start-comfy.sh`: refused to start a stopped ComfyUI while the bot had jobs waiting for it. (Superseded by the revert above.)

Both ComfyUIs and the bot restarted without errors. Live, a "shirtless" caption that the earlier guard would have rejected completed in 12 seconds. The offline failure cases (dead ComfyUI, stopped ComfyUI with waiting jobs) were not repeated on the live services.

A fourth fix followed at about 05:00 UTC: `ideogram_magic_fast/__init__.py`. A caption that ran to the token limit (1 of 16 live test captions) failed the job instead of being retried on the next seed. Live, the same prompt and seed now hit the limit, retried once and completed in 58 seconds. 
Offline suites after the fixes and the revert: 128 bot, 11 caption and 6 fan checks.

The remaining sections describe recovery and future installations. No reinstall is required on this host.

## 1. Recoverable baseline

Let queued work finish before pausing new submissions. Check both ComfyUI queues and any active LLM clients separately. Keep a private copy of the current scripts, custom nodes, unit files, venv package lists and bot directory including pending files. Keep the Discord token separate. A rollback needs the code and matching state together.

Run [backup-server.ps1](setup/backup-server.ps1) on Windows with the updated collector next to it. It can run at any time. A failed local transfer leaves a unique `.partial` directory. Only a verified and extracted archive gets its final directory name. The saved checksum covers the transferred archive. Protect local backups with restrictive filesystem permissions. They contain private prompts, account IDs and settings.

The backup omits reference uploads, pending and quarantined media, raw caption logs, the Discord token, large weights, outputs and venvs. Old **Again** requests that need lost inputs require a fresh upload. Preserve any needed inputs separately with their owners' agreement. The inventory includes mounted and linked model directories. Mount options and credentials must be restored separately. Check the tracked inventory diff before committing it.

**Partial restore verified.** A disposable copy of the post-deployment bot and fan scripts passed the offline suites. Both snapshots contained the expected kernel builds, sources and workflow sets. Neither live user directory contained SQLite databases. A full clean-machine rebuild is still untested. In a separate directory, restore one generation, validate both database copies with SQLite `PRAGMA quick_check`, parse each job log record, verify both kernel source trees and builds, and rebuild the venvs. Keep the rehearsal offline with a dummy bot config. Run the tests below. Keep the previous generation until recovery has been verified.

## 2. Bot

Install `discord-bot/{bot,comfy,media,test-network,test-graphs}.py` together in `~/discord-bot/` while the queue is empty, retaining the existing config and token, then restart the bot.

1. Verify `admin_ids` contains the owner. Only owners can pause, resume, change the adapter and cancel across channels. Guild admins retain same-channel cancellation.
2. If startup reports damage, preserve `state.json`, `state.json.previous`, pending media, quarantines and any torn log fragment. Compare against logged request IDs and ComfyUI history before restoring anything. A network lookup failure during startup leaves the snapshot intact for retry.

### Magic Prompt and caption benchmarks

Install the updated `ideogram_magic_fast/` and `v100_fp16/ideogram_fast.py` under `~/ComfyUI/custom_nodes/`, and the workflow generator at `~/make-workflows.py`. Keep the system prompts and notice with the node. After both lanes restart, compare generated workflows in memory before replacing outdated files. The Qwen3-VL output budget is capped at 4,096 tokens. The legacy backend allows 8,192. Caption generation reports truncation and checks cancellation while waiting for its private server.

The caption benchmark launchers live in `~/gemma-ab/` as `edit-runner.sh`, `qwenvl-runner.sh` and `qwenvl-t2i-runner.sh`.

## 3. Cooling

Install the revised `fancurve/` scripts and unit together during an attended idle window. Keep the existing wiring configuration. Confirm the controller is reachable before running `sudo bash ~/fancurve/install-fancurve.sh`. Verify service and watchdog health, both temperature readings on each GPU, fresh RPM reports and per-port duties with `python3 ~/fancurve/fanctl.py status`. The loop requests full duty when feedback goes stale. The stop hook also requests full duty outside system shutdown. A disconnected controller cannot acknowledge a command. Stop workloads if feedback is missing. Controller disconnect, thermal faults and watchdog timeouts were simulated or reviewed only.

## 4. Regression checks

- From the checkout run `python setup/fancurve/test_fancurve.py` and, with ComfyUI's venv, `setup/test_prompt_enhancer.py`. The fan checks use simulated hardware.
- In a disposable bot copy with its venv dependencies, example configuration and sibling workflow generator, run `python test-network.py`. Use Python 3.11 or newer. No login or GPU is needed.
- The deployed `v100_fp16/ideogram_fast.py` cache fix is separate from the prompt enhancer. The CPU object-lifetime test retained one current cache entry across five replacements. The expanded `h3attn/tune/bench_d256.py --check` needs the built extension path and an idle GPU. Compare fixed-seed reference and fused outputs, multi-image memory use and repeated runs when profiling on-device memory use.
- To repeat the YuE2 check, copy `setup/check-yue2.py` to `~/check-yue2.py` on the server. Confirm both lanes are idle, fan feedback is healthy and no LLM or benchmark owns the big card.

  ```bash
  cd ~/ComfyUI && CUDA_VISIBLE_DEVICES=GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 venv/bin/python -B ~/check-yue2.py
  ```

- If a rollout fails, stop the affected work, restore the matched scripts and service files, and verify queues before resuming. The ComfyUI revision rollback changes a shared checkout and packages in place. Keep a matching environment copy to recover from a partial installation.
