# V100 quick commands

Run these from your PC. Anything with `sudo` asks for your password, which is why those commands use `ssh -t`.
If `v100.local` ever doesn't resolve, use the IP instead (192.168.0.12 on Wi-Fi last time, 192.168.0.81 on Ethernet).
On 2026-11-07 the network had moved to 192.168.1.x: the box was at **192.168.1.152** (Wi-Fi) and `v100.local` didn't resolve from the PC. To find it, ping-sweep the subnet and look for its Wi-Fi MAC `58-d8-12-ba-32-d8` in `arp -a`; the SSH host key fingerprint is `SHA256:b8VXACj1hcqaFZSbAuReElRWKBLrMzcsGrjxc3T+VzY`.

## Connect

| What | Command |
|---|---|
| Log in | `ssh alara@v100.local` |
| ComfyUI in the browser (32 GB card: video, H3) | http://v100.local:8188 |
| ComfyUI in the browser (16 GB card: other image models) | http://v100.local:8189 |
| LLM chat (when it's running) | http://v100.local:8080 |

## Power

| What | Command |
|---|---|
| Shut down | `ssh -t alara@v100.local "sudo poweroff"` |
| Reboot | `ssh -t alara@v100.local "sudo reboot"` |
| Turn on | Press the power button (Wake-on-LAN doesn't work over Wi-Fi) |

**GPU power-limit benchmark** (`setup/plbench.py`, about 9 minutes): run `/pause` in Discord first, then
`ssh -t alara@v100.local "sudo ~/ComfyUI/venv/bin/python ~/plbench.py"`. It measures speed, watts and temperatures for H3 attention, fp16 GEMMs and memory copies at 220/250/200/180/160/140 W, and puts the limit back afterwards. Add `--secs 10` for a ~5 min run, or `--limits 220,150,120,220` for other limits. Results go to `~/plbench/`. Then `/resume`.

Before shutting down while friends are using the bot: run `/pause` in Discord, and wait until `/queue` says nothing is running. Waiting jobs come back after the restart; a running job would be lost.

## Backup and history (since 2026-11-09)

| What | Command (on the PC) |
|---|---|
| Copy the server's small state here (`server-backup\<date>\`, ~10 MB, 20 s) | `powershell -ExecutionPolicy Bypass -File E:\desktop\ClaudeProjects\project_v100\setup\backup-server.ps1` |
| What changed in this folder since the last commit | `git -C E:\desktop\ClaudeProjects\project_v100 status` (and `diff`) |
| Save the current state | `git -C E:\desktop\ClaudeProjects\project_v100 add -A`, then `git -C E:\desktop\ClaudeProjects\project_v100 commit -m "what changed"` |

The backup takes the bot's config, job log and old code backups, the temperature log, ComfyUI's settings and sidebar workflows, the custom nodes, the built attention kernel, every script in the server's home folder, the systemd units and version lists. It leaves out models, venvs, outputs and the Discord token (make a new token in the Discord developer portal if the disk dies). It also refreshes `setup/server-versions/` (pip freeze of both venvs, ComfyUI commit, driver, installed model files), which is in git. Old `server-backup\` folders can be deleted by hand; run it after any day of changes on the server.

Git ignores `outputs/`, `server-backup/` and model files. It lives on the same disk as the folder, so it's history, not a second copy.

## Upgrades (manual since 2026-11-09)

Automatic upgrades are off (`setup/upgrades-off-remove-ollama.sh`, run 2026-11-09; it also removed Ollama). To turn them back on: `sudo rm /etc/apt/apt.conf.d/99-v100-no-auto-upgrades`. An NVIDIA library upgraded under a running system breaks every new GPU process until a reboot, and the box now stays up for days.

| What | Command |
|---|---|
| What is waiting | `ssh alara@v100.local "apt list --upgradable 2>/dev/null"` |
| Upgrade and reboot (run `/pause` first and let the queue empty) | `ssh -t alara@v100.local "sudo apt update && sudo apt full-upgrade && sudo reboot"` |
| Check the GPU afterwards | the health check below |

**ComfyUI's Python packages:** pip in `~/ComfyUI/venv` is pinned to torch 2.14.1+cu126 (`venv/pip.conf` → `venv/v100-constraints.txt`, source `setup/v100-constraints.txt`). Newer CUDA builds don't run on the V100, so pip refuses to replace torch. To move to a newer cu126 build on purpose, follow the note at the top of that file.

## Wi-Fi watchdog

The USB Wi-Fi adapter's firmware can lock up during long uploads (it did on 2026-10-30, after ~24 min at full speed). Since then `wifi-watchdog` pings the router every 30 s and, after ~2 min without an answer, resets the adapter the same way unplugging it does. If it still doesn't come back, unplug and replug the adapter.

| What | Command |
|---|---|
| Did it reset anything? | `ssh alara@v100.local "journalctl -u wifi-watchdog --no-pager \| tail"` |
| Reinstall it (after editing `setup/wifi-watchdog.*`) | `ssh -t alara@v100.local sudo bash /home/alara/install-wifi-watchdog.sh` |
| Band and signal now | `ssh alara@v100.local "iw dev wlx58d812ba32d8 link"` (5 GHz: freq 5xxx) |

Since 2026-12-08 two more Wi-Fi settings are in place:
- **The adapter's deep power save is off.** `/etc/modprobe.d/rtw88.conf` sets `rtw88_core disable_lps_deep=Y`; it's step 1b of `setup/headless.sh`. Check it with `cat /sys/module/rtw88_core/parameters/disable_lps_deep`, which should say `Y`.
- **The link is pinned to 5 GHz.** `setup/pin-5ghz.sh` (`~/pin-5ghz.sh`) adds `band: 5GHz` to `/etc/netplan/60-wifi.yaml`. Pinned, the box has no 2.4 GHz fallback, so if it drops off the network after a router change, undo the pin with `ssh -t alara@v100.local "sudo cp /etc/netplan/60-wifi.yaml.bak /etc/netplan/60-wifi.yaml && sudo netplan apply"`. That `.bak` is the copy from the 2026-12-08 run; the updated script saves to `.pre-5ghz` instead.

## Shroud fans (ARCTIC fan controller, since 2026-11-25)

The `fancurve` service drives the shroud fans from each card's temperature: ports 1 and 2 are the 32 GB card, 6 and 7 the 16 GB card. Each pair follows the hotter of its card's GPU and HBM: 30 % up to 50 °C, then 40 % at 62, 62 % at 72, 85 % at 78 and 100 % at 81 °C. Fans speed up at once, and slow down only after the temperature has dropped for 30 s. These fans never stop: at 30 % and below (0 % included) they sit at their minimum ~3,900 rpm, so 30 % is the quietest they get. Both cards at full load settle around 69 °C at ~55 % (~11,000 rpm).

Safety: a missing temperature, a stalled fan, an error or stopping the service puts the fans on 100 % (the controller keeps its last speed forever otherwise). `templog.sh` also sets 100 % every minute if the service stops updating. A manual `set` is ignored while a card is above 80 °C. Code and config: `~/fancurve/` (source `setup/fancurve/`); editing `fancurve.json` takes effect within 2 s, no restart.

| What | Command |
|---|---|
| Temps, fan speed and rpm now | `ssh alara@v100.local "python3 ~/fancurve/fanctl.py status"` |
| Fans to 100 % for 60 min (e.g. before a long batch) | `ssh alara@v100.local "python3 ~/fancurve/fanctl.py set 100 60"` |
| Only one card's fans | `ssh alara@v100.local "python3 ~/fancurve/fanctl.py set 70 30 1,2"` |
| Back to the curve | `ssh alara@v100.local "python3 ~/fancurve/fanctl.py auto"` |
| Service log (speed changes, stalls, errors) | `ssh alara@v100.local "journalctl -u fancurve --no-pager \| tail -20"` |
| Restart after editing `fancurve.py` (no sudo; back in 3 s) | `ssh alara@v100.local "kill -KILL \$(systemctl show -p MainPID --value fancurve)"` |
| Reinstall (after editing the unit or udev rule) | `ssh -t alara@v100.local "sudo bash ~/fancurve/install-fancurve.sh"` |

## Quick health check (handy after a reboot)

```
ssh alara@v100.local "uptime; iw dev wlx58d812ba32d8 get power_save; nvidia-smi --query-gpu=temperature.gpu,power.draw,power.limit,persistence_mode --format=csv,noheader; systemctl is-active v100-bot; tmux ls"
```

What good looks like:
- `Power save: off`
- `200.00 W, Enabled`
- `active`
- The last line lists `comfy` and/or `llm` if they're running. If neither is, you get "error connecting to /tmp/tmux-1000/default", which is normal: ComfyUI starts on its own when the bot gets a job.

## ComfyUI and the LLM (the LLM and the 32 GB card's ComfyUI can't run at the same time; both need the whole card)

Since 2026-11-24 there are two ComfyUIs, one per card. Both share the install, the models and the input folder:
- **32 GB card:** `start-comfy.sh`, tmux `comfy`, :8188, log `~/comfy.log`. Runs video and the H3 models.
- **16 GB card:** `start-comfy16.sh` (same as `CARD=16 bash ~/start-comfy.sh`), tmux `comfy16`, :8189, log `~/comfy16.log`. Runs every other image model. It has its own output subfolder (`~/ComfyUI/output/card16`), temp folder and user folder (`~/comfy16/`; settings and sidebar workflows were copied from the main one on its first start).

The bot starts each one on its own when a job for that card comes in. The scripts pin each card by UUID: the 16 GB card is listed first (GPU 0 in `nvidia-smi`), and the 32 GB card is GPU 1. To run on another card, put `GPU=<uuid or index>` in front of the command, e.g. `GPU=0 bash ~/start-comfy.sh`. `start-llm.sh` uses the 32 GB card.

| What | Command |
|---|---|
| Start or restart ComfyUI (32 GB card) | `ssh alara@v100.local "bash ~/start-comfy.sh"` |
| Start or restart ComfyUI (16 GB card) | `ssh alara@v100.local "bash ~/start-comfy16.sh"` |
| Stop ComfyUI | `ssh alara@v100.local "tmux kill-session -t =comfy"` (16 GB card: `-t =comfy16`; the `=` stops `comfy` from matching `comfy16`) |
| Start the LLM — `llama-volta` with **Muse-Glimmer-1.5-30B-Unbound** (our patched build since 2026-12-22, on the boot SSD, `Q4_K_M` + `Q8_0` vision + DFlash-2 `Q4_0` `n_max=7` + FP32 FA, ~63–80 t/s code/edit, 24.6 GiB VRAM @ 262k, model name `glimmer`) | `ssh alara@v100.local "tmux kill-session -t =comfy; bash ~/start-glimmer.sh"` |
| Start the LLM — `ninfer-all` with **Mistral-5-Nano-95B-A7B-Unbound** (**fastest engine for this model** since 2026-12-23: reads ~2,300–2,850 t/s, writes code ~62, prose ~48, edits ~90 t/s; vision, 131k context, on the boot SSD, ~2 min load (estimated), all experts in RAM: uses ~57 GB, model name `mistral5`; details in `MISTRAL5-NANO.md`) | `ssh alara@v100.local "tmux kill-session -t =comfy; bash ~/start-mistral5-ninfer.sh"` |
| Same, **low-RAM option**: experts read from disk and cached in whatever RAM is free (~10 GB of RAM; code 56 / prose 45 t/s with RAM free, ~22 when short; measured on the NVMe, slower to warm up from the boot SSD) | `ssh alara@v100.local "tmux kill-session -t =comfy; RESIDENCY=disk bash ~/start-mistral5-ninfer.sh"` |
| Start the LLM — `llama-volta` with **Mistral-5-Nano-95B-A7B-Unbound** (`MXFP4_MOE` + `Q8_0` vision, experts in RAM with a VRAM cache, ~43 t/s, needs ~50 GB of free RAM, model name `mistral5`; results in `MISTRAL5-NANO.md`) | `ssh alara@v100.local "tmux kill-session -t =comfy; bash ~/start-mistral5.sh"` (`SPEC=mtp DRAFT_NMAX=1` for faster edits) |
| Start the LLM — `ninfer-v100` v0.27.0 (`Qwen4-35B-A3B` Unbound **v1.3** `.ninfer`, current default, our patched build since 2026-12-22: reads ~4,700 t/s (see `setup/llm-speedup/README.md`), writes ~170–190 t/s, 23 s load, vision + `O_DIRECT` NVMe) | `ssh alara@v100.local "tmux kill-session -t =comfy; bash ~/start-ninfer.sh"` |
| Same, Unbound **v2.0** from the HDD (~2–3 min load; moved there 2026-12-22, new v2.0 `mmproj-Q8_0`, 28.5 GiB VRAM; ready for testing) | `ssh alara@v100.local "tmux kill-session -t =comfy; bash ~/start-ninfer.sh ~/models/llm/qwen4-unbound-v2.0-ninfer/qwen4-35b-a3b-unbound-q4km-vision.ninfer"` |
| Same, Unbound **v1.4** from the HDD archive (~2–3 min load; tested 2026-12-14, not adopted: RP leans v1.3, code level, better tool calling per its card) | `ssh alara@v100.local "tmux kill-session -t =comfy; bash ~/start-ninfer.sh /mnt/hdd/llm/qwen4-unbound-v1.4/qwen4-35b-a3b-unbound-q4km-vision.ninfer"` |
| Start the LLM — `ninfer-v100` lean text-only (no vision, ~15 GiB RAM, ~12 s boot) | `ssh alara@v100.local "tmux kill-session -t =comfy; bash ~/start-ninfer-novision.sh"` |
| Start the LLM — `ninfer-v100` with **Inkling-2-Mini-Unbound v3.1** (exact build, on the HDD since 2026-12-22, ~100–148 t/s, vision, model name `inkling`) | `ssh alara@v100.local "tmux kill-session -t =comfy; bash ~/start-inkling.sh"` |
| Stop the LLM | `ssh alara@v100.local "tmux kill-session -t =llm"` (when swapping Qwen and Glimmer, wait about a minute before starting the other, or it may not get port 8080) |
| Watch one live (Ctrl-B then D to leave it running) | `ssh -t alara@v100.local "tmux attach -t =comfy"` (or `=comfy16`, `llm`) |

While the LLM is running, video and H3 jobs wait with "GPU is busy" and start once the LLM is stopped. The 16 GB card's image jobs keep running.

**Qwen4 Unbound chat settings** (model card; details in `QWEN4-UNBOUND-V10-V12.md`). Send these from the frontend, e.g. as SillyTavern's additional body parameters:
- RP, creative, chat: `"reasoning_effort": "low"`, `"thinking_budget": 5000`, temperature 0.7, top_p 0.95, top_k 20, min_p 0.05.
- Explicit RP or fast replies: `"reasoning_effort": "none"` (= off), temperature 0.7, top_p 0.95, top_k 20.
- Hard reasoning or code: send no `reasoning_effort` (the template's real "high"), temperature 0.6, top_p 0.95, top_k 20. ninfer turns a requested `"high"` into xhigh.

The server has no thinking cap (user's call, 2026-12-11), because `--default-thinking-budget` would cap high/xhigh too. Send `thinking_budget` per request instead.

The bot treats the card as busy while a tmux session named `llm` or `benchllm` exists, also while the model is still loading, or while anything answers on `:8080`. Nothing stops a job the bot is already running: the commands above kill it with ComfyUI, so check `/queue` first.
- **To give the card back, stop the tmux `=llm` session.** RustingStrata's `/api/unload` and `AUTO_UNLOAD` free the VRAM but keep `/health` answering, so jobs go on waiting. With `AUTO_UNLOAD`, the next chat request also loads the model again, even if ComfyUI has the card by then.

RustingStrata has no model since 2026-12-22 (the Unbound v1.0 GGUF files were deleted): download one again before using `start-strata.sh`. RustingStrata accepts only the `v100.local` name (and localhost). If you reach the box by its IP address, start it with `ALLOWED_HOSTS=v100.local,<ip> bash ~/start-strata.sh`.

### ComfyUI updates and rollback

ComfyUI was updated on 2026-10-30 (commit 87c0efc2 → b5a43215) for the SOL VAE, and on 2026-11-10 (b5a43215 → v0.45.0, 989d93d0d; frontend 1.58.5, templates 0.11.105, docs 0.5.16, comfy-kitchen 0.2.41) for MiniMax-H3-Image, and on 2026-12-07 (v0.45.0 → master 43fe2cb06, v0.47.0 + 3 weeks; frontend 1.61.13, templates 0.11.127, docs 0.5.18, comfy-kitchen 0.2.42, comfy-aimdo 0.6.2) for dynamic-VRAM fixes and H3 sequential context windows, and on 2026-12-09 (43fe2cb06 → master 56af7a596; templates 0.11.128, docs 0.5.19, comfy-kitchen 0.2.43) for Ideogram 4.6. On 2026-12-20 it went from the v0.48.0 tag (96489a738) to the v0.49.0 tag (81ede5430; frontend 1.61.21, templates 0.11.135, docs 0.5.20, comfy-kitchen 0.2.44, comfy-aimdo 0.6.2, torch unchanged) for the Seamless Tiling nodes. The regression was byte-identical. The current tag is v0.49.0 (81ede5430). `comfyui-rollback.sh` with no arguments goes back to v0.48.0 (96489a738). Going back to v0.45.0 (989d93d0d, its "Older points") means Ideogram 4.6 can't load: take the `ideogram46` / `ideogram46magic` models out of `graphs.py` first; further back to b5a43215, H3-Image can't load either: take `h3image` out too. Our custom work (`v100_fp16`, the FlashAttention-V100 build, the bot, the workflows) lives outside ComfyUI's git checkout, so updates and rollbacks don't touch it. Check that the bot queue is empty first.

| What | Command |
|---|---|
| Which version is running | `ssh alara@v100.local "cd ~/ComfyUI && git log -1 --format='%h %cd' --date=short"` |
| Roll back to the pre-update version (and restart) | `ssh alara@v100.local "bash ~/comfyui-rollback.sh"` |
| Roll back to another version | `ssh alara@v100.local "bash ~/comfyui-rollback.sh <commit> <frontend> <templates> <docs> <comfy-kitchen> <comfy-aimdo>"` (older points listed at the top of the script) |
| Same-seed regression run before/after an update (both cards, every bot model + an edit each + a Pika clip, ~8 min) | `ssh alara@v100.local "tmux new -d -s regress 'bash ~/comfy-regress.sh TAG'"` → `~/discord-bot/test-out.TAG/{big,small}` + `.log` |
| Compare two regression runs | `ssh alara@v100.local "cd ~/discord-bot && ~/ComfyUI/venv/bin/python -I ~/img-diff.py test-out.A/small test-out.B/small"` |
| Seamless tiling check (plain vs tiled per model family, seam scores + 2×2 previews, ~5 min) | `ssh alara@v100.local "cd ~/discord-bot && ~/ComfyUI/venv/bin/python ~/tile-test.py [model …]"` → `~/discord-bot/test-out.tile/` |
| Time `/imagine` on the 16 GB card (3 seeds per model, e.g. to A/B a start flag) | `ssh alara@v100.local "bash ~/graphs-bench.sh TAG [model …]"` |

The rollback script restarts only the 32 GB card's ComfyUI; restart the 16 GB one too (`tmux kill-session -t =comfy16; bash ~/start-comfy16.sh`). The first H3 job after a ComfyUI start differs from later same-seed runs (LoRA fp8 cache); compare cold with cold.

**If you roll back to 87c0efc2:** that version can't load the SOL VAE, which the workflows and the bot use since 2026-10-30. Point `vae_name` in `make-workflows.py` `h3()` back to `minimax_h3_video_vae_fp16.safetensors` (deleted 2026-10-31 to save space; re-download it first with the `wget` line at the top of `comfyui-rollback.sh`), re-run `make-workflows.py`, and restart the bot.

After any update, check that the ComfyUI log shows `[v100_fp16] MiniMax H3: fp32 residual/SwiGLU/text islands … FlashAttention-V100 attention`, and that H3 still runs at about 17 s/step.

### Test nodes added 2026-11-06 (not used by the bot)

`custom_nodes/ComfyUI-SPEED-Sampler` (starts sampling at half size) and `custom_nodes/ComfyUI-Anima-Ref-Adapter` (one reference picture → same character in new scenes). Results are in `OPTIMIZATIONS.md`. To remove either, delete its folder and restart ComfyUI.

| What | Command |
|---|---|
| SPEED A/B on the bot's graphs (model `h3`, `kroma`, `anima`; variant `base`, `m2`, `m3`, `m10`…) | `ssh alara@v100.local "~/ComfyUI/venv/bin/python ~/speed-test.py kroma m3 42"` |
| Anima Ref Adapter: put a character from a picture in `~/ComfyUI/input` into a new scene | `ssh alara@v100.local "~/ComfyUI/venv/bin/python ~/anima-ref-test.py mytest animaika_v49_fp16.safetensors v100_ref_oc.png \"1girl, solo, cowboy shot, cafe, smile\""` |
| Re-run the whole adapter batch from 2026-11-06 | `ssh alara@v100.local "setsid nohup ~/anima-ref.sh > ~/anima-ref.log 2>&1 < /dev/null &"` |

## Discord bot

| What | Command |
|---|---|
| Is it running? | `ssh alara@v100.local "systemctl status v100-bot --no-pager"` |
| Live log | `ssh -t alara@v100.local "journalctl -u v100-bot -f"` |
| Restart (the queue is kept) | `ssh -t alara@v100.local "sudo systemctl restart v100-bot"` |
| Restart as soon as nothing is running (no sudo) | `ssh alara@v100.local "setsid nohup ~/restart-bot-when-idle.sh > ~/restart-bot-when-idle.log 2>&1 < /dev/null &"` |
| Settings (limits, admins, default model) | `ssh -t alara@v100.local "nano ~/discord-bot/config.toml"`, then restart it |
| Last 10 jobs | `ssh alara@v100.local "tail -10 ~/discord-bot/jobs.jsonl"` |
| Jobs that failed or couldn't be posted | `ssh alara@v100.local "grep -E '\"outcome\": \"(failed\|undelivered)\"' ~/discord-bot/jobs.jsonl \| tail"` |
| Test the network-drop handling (no Discord, no GPU) | `ssh alara@v100.local "rm -rf ~/bot-test; mkdir ~/bot-test && cp ~/discord-bot/{bot,graphs,comfy,media,test-network,test-graphs}.py ~/discord-bot/config{,.example}.toml ~/bot-test/ && cd ~/bot-test && ~/discord-bot/venv/bin/python test-network.py; rm -rf ~/bot-test"` |

In Discord: `/pause` and `/resume` (owner only). `/character_adapter` (owner only) sets what `/imagine character` uses by default: SnapRef v1a (default), SnapRef v2a (strict) or the old Ref Adapter. Anyone can pick per job with `/imagine character_fit` (scene = v1a, strict = v2a). `/queue` shows what's waiting, and `/cancel 12` cancels job #12. React with 🗑️ to a result to delete it.

## Temperature log

The server logs temperatures every 15 s, around the clock, to `~/templog/YYYY-MM.csv`. Each row has the GPU, its memory (HBM), the CPU, GPU power and load, throttling, and Wi-Fi signal. Since 2026-11-24 it logs both V100s: the original columns are always the 32 GB card, and the `g16_*` columns are the 16 GB card. The daily summary shows them side by side, with ECC as `32 GB / 16 GB`. Case air was the idle Radeon's temperature; the card was removed on 2026-11-10, so that column only shows up for older days. Since 2026-10-30 each row also has the V100's memory health: its lifetime ECC error counts (corrected, uncorrected), retired memory pages, and whether a retirement is pending. The daily summary's **ECC** column says `ok` or what grew that day (`+3c` corrected, `+1u` uncorrected, `+1p` retired pages), and the summary prints a warning if anything uncorrected or retired ever shows up. Since 2026-11-25 the last columns are the shroud fans: `f32_duty`, `f32_rpm_a/b` (32 GB card) and `f16_*` (16 GB card).

| What | Command |
|---|---|
| Daily summary, last 7 days | `ssh alara@v100.local "python3 ~/templog-report.py"` |
| Same for the last 30 days | `ssh alara@v100.local "python3 ~/templog-report.py 30"` |
| Last few raw readings | `ssh alara@v100.local "tail -5 ~/templog/*.csv"` |
| GPU memory health right now | `ssh alara@v100.local "nvidia-smi -q -d ECC,PAGE_RETIREMENT"` |
| Copy the logs to this PC | `scp -r alara@v100.local:templog .` |

What to watch for: GPU over 80C when busy, or any "throttled" minutes. The V100 slows itself down at 87C.

## GPU and disk

| What | Command |
|---|---|
| GPU now | `ssh alara@v100.local "nvidia-smi"` |
| GPU every 2 s | `ssh -t alara@v100.local "watch -n 2 nvidia-smi"` |
| Disk space (boot SSD, NVMe = /home, WD HDD) | `ssh alara@v100.local "df -h / /home /mnt/hdd"` |
| Bot outputs size (32 GB + 16 GB) | `ssh alara@v100.local "du -sh ~/ComfyUI/output/discord ~/ComfyUI/output/card16/discord"` |
| Move new test folders to the HDD (edit the list in the script first) | `ssh alara@v100.local "bash ~/move-to-hdd.sh"` |

**Where things live (since 2026-11-11):** models, tools and the bot on the NVMe (`/home`); ComfyUI's input folder (bot uploads, test pictures) on the boot SSD since 2026-11-25: `~/ComfyUI/input` → `/srv/comfyui-input` (`setup/input-to-ssd.sh`; the HDD's spin-up delayed the first upload after idle); outputs and old tests on the WD 1 TB HDD (`/mnt/hdd`): `~/ComfyUI/output` → `/mnt/hdd/comfyui-output`, and the old test/result folders (`~/h3img`, `~/matrix-out`, `~/qi21-*`, the comparison pages…) → `/mnt/hdd/tests/`, each with a symlink at its old path (`setup/move-to-hdd.sh`). The HDD is mounted `nofail`: if it ever doesn't mount, ComfyUI can't save and bot jobs fail, so check `df -h /mnt/hdd` first.
