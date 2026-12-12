# V100 audit follow-up · December 11, 2026

**Deployed to `v100.local` on December 11, 2026 (New York time).** The [audit](AUDIT-2026-12-11.md) captures the earlier state. All 53 release files, including the updated graph test runner, match the latest server snapshot. The operator installed the systemd fan unit. Rootless Podman was deliberately deferred. The grader refuses to run without it.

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
- `start-comfy.sh`: refused to start a stopped ComfyUI while the bot had jobs waiting for it.

Both ComfyUIs and the bot restarted without errors. Live, a "shirtless" caption that the earlier guard would have rejected completed in 12 seconds. The offline failure cases (dead ComfyUI, stopped ComfyUI with waiting jobs) were not repeated on the live services.

A fourth fix followed at about 05:00 UTC: `ideogram_magic_fast/__init__.py`. A caption that ran to the token limit (1 of 16 live test captions) failed the job instead of being retried on the next seed. Live, the same prompt and seed now hit the limit, retried once and completed in 58 seconds. The test files and a typo fix in `qwen4-bench/bench-common.sh` still differ from the server's copies, with no effect there.

Offline suites after the fixes: 128 bot, 10 caption, 6 fan and 4 maintenance checks.

The remaining sections describe recovery and future installations. No reinstall is required on this host.

## 1. Recoverable baseline

Let queued work finish before pausing new submissions. Check both ComfyUI queues and any active LLM clients separately. Keep a private copy of the current scripts, custom nodes, unit files, venv package lists and bot directory including pending files. Keep the Discord token separate. A rollback needs the code and matching state together.

Run [backup-server.ps1](setup/backup-server.ps1) on Windows with the updated collector next to it. It requires an empty bot queue and unchanged job log, configuration and state during collection. A failed local transfer leaves a unique `.partial` directory. Only a verified and extracted archive gets its final directory name. The saved checksum covers the transferred archive. Protect local backups with restrictive filesystem permissions. They contain private prompts, account IDs and settings.

The backup omits reference uploads, pending and quarantined media, raw caption logs, the Discord token, large weights, outputs and venvs. Old **Again** requests that need lost inputs require a fresh upload. Preserve any needed inputs separately with their owners' agreement. The inventory includes mounted and linked model directories. Mount options and credentials must be restored separately. Check the tracked inventory diff before committing it.

**Partial restore verified.** A disposable copy of the post-deployment bot and fan scripts passed the offline suites. Both snapshots contained the expected kernel builds, sources and workflow sets. Neither live user directory contained SQLite databases. A full clean-machine rebuild is still untested. In a separate directory, restore one generation, validate both database copies with SQLite `PRAGMA quick_check`, parse each job log record, verify both kernel source trees and builds, and rebuild the venvs. Keep the rehearsal offline with a dummy bot config. Run the tests below. Keep the previous generation until recovery has been verified.

## 2. Bot and GPU handoff

Install these as a matched set during an idle window. Paths on the left are relative to `setup/`.

| Files | Server location |
|---|---|
| `discord-bot/{bot,comfy,media,test-network,test-graphs}.py` | `~/discord-bot/`, retaining the existing config and token |
| `gpu-handoff.sh`, `start-comfy*.sh`, `stop-comfy.sh`, `start-{llm,ninfer,ninfer-novision,inkling,strata}.sh`, `restart-bot-when-idle.sh`, `comfyui-rollback.sh` | `~/` |
| `v100_admission/` | `~/ComfyUI/custom_nodes/v100_admission/` |
| `qwen_artifact.py`, `select-ninfer.py`, `swap-qwen4-*.sh` | `~/` |

1. Verify `admin_ids` contains the owner. Only owners can pause, resume, change the adapter and cancel across channels. Guild admins retain same-channel cancellation. A request saved before a lost Discord reply remains queued. Check the queue before submitting it again.
2. During initial migration, drain traffic and stop the legacy instances manually after confirming no active work. The guard intentionally refuses to terminate an unmarked server. Keep submissions paused through installation. Start both lanes using the new launchers and check `curl -si http://127.0.0.1:8188/queue` and port 8189 for `X-V100-Lane` values `big` and `small` respectively. Check both queue arrays. If a header is missing, inspect custom-node import logs before attempting a handoff.
3. Restart the bot and verify health before resuming. Test in two channels that queue details stay local. Confirm one small job and one big job complete and that an occupied card refuses a switch. A failed startup should be investigated via the relevant tmux session and log. The start scripts now refuse to replace an active LLM. Drain chats before stopping it.
4. If startup reports damage, preserve `state.json`, `state.json.previous`, pending media, quarantines and any torn log fragment. Compare against logged request IDs and ComfyUI history before restoring anything. A previous state file may reference inputs already aged out. A network lookup failure during startup leaves the snapshot intact for retry. No local snapshot can guarantee exactly-once remote submission if the server accepts a request just before the response is lost.

### Magic Prompt and caption benchmarks

Install the updated `ideogram_magic_fast/` and `v100_fp16/ideogram_fast.py` under `~/ComfyUI/custom_nodes/`, and the workflow generator at `~/make-workflows.py`. Keep the system prompts and notice with the node. After both lanes restart, compare generated workflows in memory before replacing outdated files. The Qwen3-VL output budget is capped at 4,096 tokens. The legacy backend allows 8,192. Caption generation reports truncation and checks cancellation while waiting for its private server.

The three caption launchers in `~/gemma-ab/` source `ideogram-bench-common.sh`. The Qwen3-VL launchers are `qwenvl-runner.sh` and `qwenvl-t2i-runner.sh`. The historical `edit-runner.sh` requires the archived Gemma files. It will stop before claiming the card if these are missing. Results use unique directories under `~/gemma-ab/out/`. Completion requires both successful generation and a healthy return to ComfyUI.

## 3. Cooling

Install the revised `fancurve/` scripts and unit together during an attended idle window. Keep the existing wiring configuration. Confirm the controller is reachable before running `sudo bash ~/fancurve/install-fancurve.sh`. Verify service and watchdog health, both temperature readings on each GPU, fresh RPM reports and per-port duties with `python3 ~/fancurve/fanctl.py status`. The loop requests full duty when feedback goes stale. The stop hook also requests full duty outside system shutdown. A disconnected controller cannot acknowledge a command. Stop workloads if feedback is missing. Controller disconnect, thermal faults and watchdog timeouts were simulated or reviewed only.

## 4. Graders and Qwen builds

Copy `grade_sandbox.py`, `grading/`, `llm-qual-eval.py`, `llm-rp-test.py` and the versioned test drivers to `~/`. Copy `qwen4-bench/` scripts to `~/llm/bench/` and `convert_qwen4_unbound.py` to `~/llm/`. Use `LITE=1 bash ~/llm/bench/run-bench.sh LABEL MODEL` for short runs. The old lite entry point now forwards to the full runner with the lite flag set. The historical v1.2 driver also needs its two legacy evaluation scripts.

**Code grading is disabled until rootless Podman is available.** The inspected host lacked Podman. Provision it separately under the non-root service account with resource limits supported. Build the worker and check it using a trusted fixture before running a suite.

```bash
cd "$HOME"
podman build -t localhost/v100-grader:1 -f grading/Containerfile grading
python3 -c 'import grade_sandbox as g; print(g.grade("humaneval", "assert 2 + 2 == 4"))'
```

Expect one passing check. Verify an intentionally failing assertion returns false. Do not bypass the runtime check. The worker has no project volume mounts or network. Grading is intended for evaluation, and a model's score is not a security guarantee.

Select a fresh label when run inputs change. Only resume a matching manifest. Completion requires a successful return to ComfyUI. Model preflight checks the known NInfer v3 Qwen4 Q8_0 layout and bound volume ID. New formats need a separate validation pass. Keep builds in separate version directories, use explicit conversion arguments and test the new path directly before selecting it with `python3 ~/select-ninfer.py /absolute/path/model.ninfer v1.3`. Selection writes a pointer and retains the previous one. Existing weights stay in place.

## 5. Regression checks

- From the checkout run `python setup/test_maintenance.py` and `python setup/fancurve/test_fancurve.py`. The fan checks use simulated hardware.
- In a disposable bot copy with its venv dependencies, example configuration and sibling workflow generator, run `python test-network.py`. Use Python 3.11 or newer. No login or GPU is needed.
- The deployed `v100_fp16/ideogram_fast.py` cache fix is separate from the prompt enhancer. The CPU object-lifetime test retained one current cache entry across five replacements. The expanded `h3attn/tune/bench_d256.py --check` needs the built extension path and an idle GPU. Compare fixed-seed reference and fused outputs, multi-image memory use and repeated runs when profiling on-device memory use.
- To repeat the YuE2 check, copy `setup/check-yue2.py` to `~/check-yue2.py` on the server. Confirm both lanes are idle, fan feedback is healthy and no LLM or benchmark owns the big card. The subshell releases the lock on exit.

  ```bash
  (
      set -e
      source "$HOME/gpu-handoff.sh"
      gpu_lock big
      gpu_idle big 8188 running
      cd "$HOME/ComfyUI"
      CUDA_VISIBLE_DEVICES=GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3 venv/bin/python -B "$HOME/check-yue2.py"
  )
  ```

- If a rollout fails, stop the affected work, restore the matched scripts and service files, and verify queues before resuming. The ComfyUI revision rollback changes a shared checkout and packages in place. Keep a matching environment copy to recover from a partial installation.
