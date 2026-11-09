# V100 quick commands

Run these from your PC. Anything with `sudo` asks for your password, which is why those commands use `ssh -t`.
If `v100.local` ever doesn't resolve, use the IP instead (192.168.0.12 on Wi-Fi last time, 192.168.0.81 on Ethernet).
On 2026-11-07 the network had moved to 192.168.1.x: the box was at **192.168.1.152** (Wi-Fi) and `v100.local` didn't resolve from the PC. To find it, ping-sweep the subnet and look for its Wi-Fi MAC `58-d8-12-ba-32-d8` in `arp -a`; the SSH host key fingerprint is `SHA256:b8VXACj1hcqaFZSbAuReElRWKBLrMzcsGrjxc3T+VzY`.

## Connect

| What | Command |
|---|---|
| Log in | `ssh alara@v100.local` |
| ComfyUI in the browser | http://v100.local:8188 |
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

## Quick health check (handy after a reboot)

```
ssh alara@v100.local "uptime; iw dev wlx58d812ba32d8 get power_save; nvidia-smi --query-gpu=temperature.gpu,power.draw,power.limit,persistence_mode --format=csv,noheader; systemctl is-active v100-bot; tmux ls"
```

What good looks like:
- `Power save: off`
- `200.00 W, Enabled`
- `active`
- The last line lists `comfy` and/or `llm` if they're running. If neither is, you get "error connecting to /tmp/tmux-1000/default", which is normal: ComfyUI starts on its own when the bot gets a job.

## ComfyUI and the LLM (they can't run at the same time; both need the whole GPU)

| What | Command |
|---|---|
| Start or restart ComfyUI | `ssh alara@v100.local "bash ~/start-comfy.sh"` |
| Stop ComfyUI | `ssh alara@v100.local "tmux kill-session -t comfy"` |
| Start the LLM (stop ComfyUI first) | `ssh alara@v100.local "tmux kill-session -t comfy; bash ~/start-llm.sh"` |
| Stop the LLM | `ssh alara@v100.local "tmux kill-session -t llm"` |
| Watch one live (Ctrl-B then D to leave it running) | `ssh -t alara@v100.local "tmux attach -t comfy"` (or `-t llm`) |

While the LLM is running, bot jobs wait with "GPU is busy". They start once the LLM is stopped.

### ComfyUI updates and rollback

ComfyUI was updated on 2026-10-30 (commit 87c0efc2 → b5a43215) for the SOL VAE. Our custom work (`v100_fp16`, the FlashAttention-V100 build, the bot, the workflows) lives outside ComfyUI's git checkout, so updates and rollbacks don't touch it. Check that the bot queue is empty first.

| What | Command |
|---|---|
| Which version is running | `ssh alara@v100.local "cd ~/ComfyUI && git log -1 --format='%h %cd' --date=short"` |
| Roll back to the pre-update version (and restart) | `ssh alara@v100.local "bash ~/comfyui-rollback.sh"` |
| Roll back to another version | `ssh alara@v100.local "bash ~/comfyui-rollback.sh <commit> <frontend-version> <templates-version>"` |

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
| Test the network-drop handling (no Discord, no GPU) | `ssh alara@v100.local "rm -rf ~/bot-test; mkdir ~/bot-test && cp ~/discord-bot/{bot,graphs,comfy,media,test-network}.py ~/discord-bot/config.toml ~/bot-test/ && cd ~/bot-test && ~/discord-bot/venv/bin/python test-network.py; rm -rf ~/bot-test"` |

In Discord: `/pause` and `/resume` (owner only). `/character_adapter` (owner only) switches `/imagine character` between SnapRef (default) and the old Ref Adapter. `/queue` shows what's waiting, and `/cancel 12` cancels job #12. React with 🗑️ to a result to delete it.

## Temperature log

The server logs temperatures every 15 s, around the clock, to `~/templog/YYYY-MM.csv`. Each row has the GPU, its memory (HBM), the CPU, case air, GPU power and load, throttling, and Wi-Fi signal. Case air is the idle Radeon's temperature, a rough stand-in for the room. Since 2026-10-30 each row also has the V100's memory health: its lifetime ECC error counts (corrected, uncorrected), retired memory pages, and whether a retirement is pending. The daily summary's **ECC** column says `ok` or what grew that day (`+3c` corrected, `+1u` uncorrected, `+1p` retired pages), and the summary prints a warning if anything uncorrected or retired ever shows up.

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
| Disk space | `ssh alara@v100.local "df -h /"` |
| Bot outputs size | `ssh alara@v100.local "du -sh ~/ComfyUI/output/discord"` |
