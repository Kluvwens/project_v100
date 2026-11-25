# V100 Discord bot

This bot lets friends on Discord generate images and videos with ComfyUI on the V100. It runs on the V100 box in `~/discord-bot/`. It only makes an outbound connection to Discord, so ComfyUI (:8188 on the 32 GB card, :8189 on the 16 GB card) stays private on the LAN.

## What friends get

| Command | What it does |
|---|---|
| `/imagine prompt [model] [shape] [quality] [negative] [rating] [character] [seed]` | **H3 · Image (`h3image`, since 2026-11-10):** the official MiniMax-H3-Image stills model, in `/imagine` and `/edit` after the other H3 models; fast = 2 MP (~15 s, edits ~40 s), hi-res = 4 MP; the owner (config `admin_ids`) also gets 8 and 16 MP in `quality`, which is autocomplete for that reason (see OPTIMIZATIONS.md). One image (`character`: Anima models only, see "Character picture" below) (prompts up to 4000 characters on every command; the posted result shortens the prompt to fit Discord's 2000-character bot message limit). 10 models: 4 Anima finetunes (animaika, novaFurry, novaOrange, rdbt; realDream is installed but left out of the bot), Krea 2 Wulver and Kroma, MOSS SFT and Kromoss, Qwen 2.1 redqw21 and the official Qwen 2.1 base. Picking a Qwen 2.1 model (also from the menus or Again) adds a short warning to the private "Queued" reply that it makes most prompts photorealistic (`graphs.REALISM_WARNING`). Qwen 2.1 prompts go through `make-workflows.qwen21_route` (no menu options): text-to-image prompts of 15 words or less without quotes get Pruna's prompt-upsampler LoRA (richer pictures from short prompts; "a dragon" stopped coming out as an eagle), and asking for a transparent background, sticker, cutout or no background adds the wording that makes Qwen 2.1 write a transparent PNG. Both show up as a "Note:" line under the result. In `/edit`, "remove the background" (or "transparent"…) gets "Output a PNG image with a transparent background." added. Shapes: square, portrait, landscape, tall, wide (about 1 MP). `model` is optional: left empty, it's the model that's loaded (the newest queued or running image job's, else the last one that ran; `defaults.model` in `config.toml` before any image has run), so people who don't care don't cause a reload. Switches cost 15–35 s of disk reads and were 45% of jobs (2026-10-29). The `model` list is autocomplete: the loaded model is first, marked "loaded, no wait", then the config default; typing filters it. The private "Queued" reply names the model when it was picked automatically. |
| `/video prompt [seconds] [shape] [start_image] [end_image] [seed]` | Pika H3 Flex video with sound (6 steps), 864x480 or 480x864, 5 s (~3 min) or 10 s (~7 min). Optional start and end images are shrunk to 1 MP, center-cropped and used as the first/last frame. |
| `/video_ref prompt ref1 [ref2…ref5] [seconds] [shape] [seed]` | Video from references: pictures (any number up to 5), `max_ref_videos` videos (default 1) and up to 3 sounds, sorted by attachment type. The private "Queued" reply lists the names the model knows them by (`ref1 = <Picture 1>`, `ref2 = <Video 1> (its sound: <Audio 1>)`…; pictures first, then videos, then sounds), and says so if the prompt uses none. Pika Ref2VA, 6 steps; a reference video triggers a warning in that reply (much slower, and its subject can replace the pictures). See "References" below. |
| `/edit prompt image [image2…image6] [quality] [model] [shape] [seed]` | **Up to 6 pictures, and the tips moved up front (2026-11-01 18:04 UTC):** each picture option's description gives its name ("the second image" / `<Picture 2>`), and the model choice names carry each model's catch, because Discord shows those while the command is typed; the Queued reply now only says what the bot decided (H3 for a shape, redqw21 for background removal, shape dropped). Combining test (bookshop + cat + coffee bag + woman…, seed 42/7): base Qwen dropped the woman with 3, 4 and 6 pictures, redqw21 got all 4, H3 Pika got 4/4 and 5/6 (6 pictures 187 s warm, ~25 s per extra picture), so the descriptions steer 3+ pictures to H3. The image timeout grows 5 min per picture beyond 3. `h3img_prompt` also turns "the fourth…sixth image" and "image 2" into `<Picture N>`. **`shape` (since 2026-11-01, H3 only):** square, portrait, landscape, tall or wide; left empty, the result keeps the first picture's shape. H3 renders the canvas in that shape at ~2 MP (hi-res 3 MP) and the picture goes in as a reference with its own aspect (the reference node never stretches), so H3 redraws the scene with more around it; the view can shift a little. When the shape differs from the picture by more than 5%, `graphs.H3IMG_RESHAPE` adds "Show more of the scene to the left and right (or above and below), keep everything at the same size, don't crop it." (kept the subject placed like the source, and stopped invented text in the new space). Padding the picture was tested and fails: H3 keeps grey or blurred bars as they are (`OPTIMIZATIONS.md`, `../h3img-pad-test.py`). A shape with no model picked uses H3 Pika; with a Qwen model picked, the shape is dropped and the Queued reply says so. The result line shows the shape, and Again keeps it. **`h3chroma` = "H3 · Pika + chroma" (since 2026-11-02 01:35 UTC, in `/edit` and `/imagine`, opt-in, after the other H3 models):** the H3 Pika graph plus lodestones' chroma-h3 stills LoRA at 1.0 (`make-workflows.h3img(chroma=1.0)`, sidebar "H3 image edit - Pika + chroma"). Tested 2026-11-01 (`outputs/chroma-h3-2026-11-01/compare.html`): real anthro characters, more illustrated, reads tags and prompts better, same speed as Pika; with pictures it keeps the edit and pushes restyles further. Always 6 steps (quality full gives a note), in `NO_AUTO_MODELS`. Bot test (`test-graphs.py`): otter from tags, wolf edit kept her fur and outfit. **MiniMax H3 is available since 2026-10-31** as two models, in `/edit` and `/imagine`: `h3` = "H3 · Pika 6-step" and `h3full` = "H3 · 20 steps". The `/edit` list order is base Qwen, redqw21, H3 Pika, H3 20 steps, and **base Qwen stays the default** (owner's call: H3 is "mostly quite a bit better than Qwen 2.1" but much slower). In `/imagine` the order is the other models, then Qwen base and redqw21, then the two H3 models last. H3 renders one frame of the fl2va video model (`make-workflows.h3img()`, needs the `h3_single_frame` custom node) at ~2 MP in the first picture's aspect for edits, or the shape's aspect for `/imagine` (hi-res: ~3 MP). `h3` fast = Pika fl2va LoRA, 6 steps (edits ~67 s warm, ~90 s with 2 pictures; text to image ~42 s), `h3` full or `h3full` = 20 steps euler (edits ~150 s; a text poster ~108 s with exact lettering), hi-res = 3 MP (Pika edit ~81 s). H3 models are in `graphs.NO_AUTO_MODELS`, so an empty `/imagine` model never falls back to them as "the loaded one". Picture sizes are stored in `params.refs[i].size` for the canvas. `make-workflows.h3img_prompt` turns "the first/second image" into `<Picture N>`, prefixes "Edit <Picture 1>." when no picture is named, and starts the prompt with "Task: Reference-guided generation." (that kept a 20-step sign edit from re-imagining the whole shop). Relights and restyles that Qwen missed work, faces and layout are kept. Known quirks: with Pika it put snow on an indoor cat in both snow tests; with 2 pictures it zoomed into the changed spot at 1 of 2 seeds (the H3 · Pika choice name says so). H3 can't make transparency, so background removal still goes to redqw21 when no model is picked, and picking H3 for it gives a note. The Qwen notes that follow apply to the default. Edit a picture with words, using Qwen 2.1: change clothes, backgrounds or expressions, remove or add things, rewrite text on signs and labels, combine pictures. Extra pictures are "the second/third image" in the prompt (the Queued reply says so if the prompt doesn't name them). The output keeps the first picture's aspect at ~1 MP (hi-res: ~2.25 MP). Pictures are shrunk to 1 MP like other references. fast = Pruna 6 steps (~17 s once loaded), full = 25 steps (~45 s), hi-res = Pruna 6 steps at ~2.25 MP (~51 s). The official 8-step turbo LoRAs stay installed and have their own sidebar workflows (rated slightly better overall by the owner, but slower). `model`: **base by default since 2026-10-31**, because redqw21 moves every edit ~50–80 px left, so repeated edits slide out of frame (`../qi21-shift-stats.py`: redqw21 8/8 seeds shifted, base 0/8). Base was also equal or better on every other edit tested. Exception when no model is picked: background removal (`make-workflows.QI21_RGBA_EDIT`) goes to redqw21, because base often returned an empty picture there. Picking redqw21 explicitly adds a drift warning to the Queued reply. Weak on both: weather/relighting (snow), watercolor-type restyles, swapping one animal for another from a second picture. Results get Again and Edit this, but no model/shape menus. |
| **✏️ Edit this** button under each image result | Opens a prompt box and edits that result at fast quality, with the same model choice as `/edit` (base Qwen, or redqw21 for background removal), so edits chain step by step. It reads the picture back from the post, so it works on any image result, old ones and other models' included, and after restarts. Each edit adds a little contrast and sharpness (measured: not the VAE, LoRA or fp16; the model does it), so the Queued reply suggests putting several changes in one prompt. |
| `/queue` | What's running and waiting (only the caller sees it). |
| `/cancel [job]` | Cancel your own job: the latest, or a given `#number`. |
| `/help` | The model list and tips. |
| **Try another model / shape** menus under each image result | The same request on the picked model or shape, with a new seed. They also show everyone that those options exist: Discord hides optional slash-command options under "+N optional". (For the same reason, both commands list their optional options in their descriptions, and the private "Queued" reply lists them when the model was left empty.) |
| **Again** button under each result | The same request with a new seed. Keeps working after a bot restart (except on results posted before 2026-10-29 03:38). Job numbers 1–29 were used twice before numbers persisted, so the bot picks the logged job from that channel closest to the post's time. Results from a model that has since left the bot (realDream) get a "pick another model" reply. |
| 🗑️ reaction on a bot post | Deletes the post, if the reaction comes from the person it was for (the first mention in the post) or an admin. Other people's 🗑️ do nothing. The file stays in `~/ComfyUI/output/discord/`. |
| `/pause`, `/resume` | Owner only (Discord shows them to admins only). |
| `/status` | Owner only (`admin_ids`; since 2026-11-25): per card the GPU temperature (+ HBM), power, load, VRAM, thermal-slowdown and ECC warnings (`nvidia-smi`), whether its ComfyUI answers (+ version), the running job, how many wait, and what ran last; then the server's RAM, swap, free disk for models and outputs, Wi-Fi signal, uptime, today's jobs with the median and longest wait, and the last failure from `jobs.jsonl`. Works in DMs and on the server, only the caller sees it. |
| `/free [card]` | Owner only: ComfyUI's `/free` (unload models, free VRAM) on both cards or one. ComfyUI does it between jobs, so a running job finishes; the next job on that card loads its model again. |
| `/character_adapter` | Owner only: which adapter `/imagine character` uses when `character_fit` is left empty: SnapRef v1a (default since 2026-11-08), SnapRef v2a (strict) or the old Anima Ref Adapter v2. Saved in `state.json`; each job keeps its own. |

**Quality settings**, all taken from `../make-workflows.py` (the tested settings in `OPTIMIZATIONS.md`):

| Quality | Anima | Krea 2 | MOSS SFT / Kromoss | Qwen 2.1 (also /edit) |
|---|---|---|---|---|
| **fast** (default) | turbo LoRA 0.6, 14 steps (~5 s) | er_sde, 8 steps (~15 s) | 4-step LoRA / DMD2 8-step | Pruna v0.2 6-step LoRA + its sigmas (~10 s; edits ~17 s). Replaced the 8-step turbo on 2026-10-31: same or better quality, 12–19% faster |
| **full** | 30 steps, CFG 4.5. Full finetune style; the negative prompt works. (~30 s) | same as fast | same as fast | 25 steps, no LoRA (~35 s) |
| **hires** | turbo + 1.5x pass (~31 s) | 1.5x pass at denoise 0.25 (~42 s) | same as fast (a note says so) | Pruna 6-step at 1.5x size directly (Qwen 2.1 renders 2K natively; tested fine at 1536², ~24 s) |

**Extra tags on Anima prompts:**
- **Rating:** a `rating` tag (`safe` by default; the option offers `sensitive`, `nsfw`, `explicit`), unless the prompt already has one. The finetunes drift NSFW without a rating tag, even on harmless prompts: a plain "fox girl in a cloak" test came back nude on several of them.
- **Quality:** prompts that don't already have `masterpiece` or `score_N` get `anima_prefix` in front.
- **Character picture (since 2026-11-06 22:49 UTC):** `/imagine character:` takes a picture of a character, and the Anima models draw that character (looks and outfit) in the scene the prompt describes. It's ArcAnima's Anima Ref Adapter v2 (`custom_nodes/ComfyUI-Anima-Ref-Adapter`, LoRA `anima_ref_adapter_v2_r64`) between the model (after the turbo LoRA) and the sampler, the hi-res pass included (`graphs.image`). fast = turbo, ref_guidance 1 (~12 s at 832x1216); full = 30 steps, ref_guidance 4.5 (~50 s); hi-res works (tested). No SPEED with it (it cropped heads in the 2026-11-06 matrix). With no model picked, a character picture picks an Anima model (the loaded one if it's Anima, else the config default if Anima, else animaika); with a non-Anima model picked, or one switched to from the menu under a result, the picture is skipped and a note says so (`graphs.CHARACTER_SKIPPED`). The picture is shrunk like other references, uploaded as `<job>-character-<name>.png`, and kept in `params.character`, so Again reuses it. Tests: `CHARACTER=pic.png test-graphs.py imagine animaika "1girl, solo, …" portrait`. Backup of the files before this change: `~/discord-bot.bak-20261106/pre-character`. Results and timings: `../../OPTIMIZATIONS.md` (Anima), `../../outputs/matrix-2026-11-06.html`. **Since 2026-11-08 the default adapter is SnapRef v1a** (see `/character_adapter`). **`character_fit` (since 2026-11-11 03:55 UTC):** per job, `scene` = SnapRef v1a (outfit and props may change to suit the scene), `strict` = SnapRef v2a (`snapref_v2a.safetensors`, same node and speed; keeps the reference outfit far more reliably, but can copy props the character holds in the picture). Empty = the owner's `/character_adapter` setting. Stored as `params.char_adapter` (`snapref` / `snapref2` / `refadapter`), so Again keeps it; the result line says "(strict)". With no `character`, a note says it was ignored. Comparison: `../../outputs/snapref-v2a-2026-11-10/index.html`. Backup: `~/discord-bot.bak-20261110/pre-snapref2`.

**References** (`media.py` prepares the attachments before they go to ComfyUI):
- **Pictures** are shrunk to at most 1 MP. The H3 node already scales each one down to the clip's pixel area (~0.4 MP with `ref_image_size` "match"), so a big picture costs no more GPU time than a small one. The 1 MP cap only keeps uploads small, and keeps a 50 MP photo from becoming a ~600 MB float32 tensor in RAM.
- **Videos** are the expensive part. The node scales them to the 768p canvas whatever the clip size, and decodes every frame to float32 (a 1080p 15 s clip is ~9 GB of RAM). So the bot re-encodes them first: scaled to the clip's pixel area, 24 fps, cut to the clip's length, phone rotation applied, at least 2 s. Their sound goes to a WAV that is wired in as the video's soundtrack. Even shrunk, one reference video adds about as many tokens as the clip itself (~63 s/step instead of 18), so `max_ref_videos` is 1. Going smaller is faster (360p 41 s/step, 270p 30) but the video's subject then takes over from the reference pictures, so `media.VIDEO_PIXELS` stays at the clip size.
- **Sounds** become 48 kHz stereo WAV, 2–15 s; all reference sounds together, and all reference videos together, can't pass 15 s (Pika's limits).
- Transparent pictures (PNG with alpha) are flattened onto white before an edit, and before the JPEG fallback for results too big for Discord: Qwen 2.1 hides arbitrary colors (often purple) under transparent pixels, which used to show up as the background.
- Uploads get the job number in the file name, so two people's `image.png` no longer overwrite each other, and **Again** reuses the right files.

## How it behaves

- **Two cards, one job at a time on each (since 2026-11-24).** There are two ComfyUIs: `[comfy] url` (:8188, the 32 GB V100) runs video and the H3 models (`h3`, `h3full`, `h3chroma`, `h3image`), and `small_url` (:8189, the 16 GB V100, `~/start-comfy16.sh`) runs every other image model (`graphs.lane`, `graphs.BIG_FAMILIES`). Jobs share one queue list. Each card's worker takes the oldest job meant for its card, and sends it to its ComfyUI only once the previous one is finished, so a picture never waits behind a video, and "n ahead" counts only jobs for the same card. `/queue` shows the two cards separately. Each job's card is saved in `state.json` and logged as `lane` in `jobs.jsonl`. If the 16 GB card's ComfyUI is down and its start script fails, the job, and every 16 GB job for the next 10 minutes, runs on the 32 GB card instead of failing (that card ran everything before). With no `small_url` the bot works as before, with everything on one card. Only the 16 GB card's models count as "the loaded model" for an empty `/imagine` model, because an H3 · Image job would wait behind the videos. Your own jobs from the ComfyUI web UI share the card and run in between.
- **Messages.** The person who asked gets a private "Queued as #N". The channel gets a status message that updates (queued, n ahead → loading model → drawing 7/14 → time). When the job is done, that message is replaced by the result, which pings the person.
  - Results are posted as normal channel messages, not slash-command replies, so jobs longer than Discord's 15-minute reply limit still arrive.
- **Big files.** A PNG over the server's upload limit (10 MB without boosts) is re-saved as JPEG. A video that's too big stays on the server, in `~/ComfyUI/output/discord/`, and the result says so. A 10 s H3 clip is ~4 MB, so this shouldn't happen.
- **When the LLM is running.** If anything answers on `gpu_busy_urls` (llama-server's `/health` on :8080), jobs for the 32 GB card wait with "GPU is busy" and give up after `max_gpu_wait_minutes`. Stop the LLM and they start. The 16 GB card has its own list, `small_gpu_busy_urls` (empty).
- **When ComfyUI is down.** The bot runs that card's start script (`~/start-comfy.sh` or `~/start-comfy16.sh`) before its next job, so after a morning boot the first job on each card just takes longer.
- **Limits** (in `config.toml`):
  - Max 2 jobs per person and 15 in the queue.
  - 3 videos per person per day, optionally only for certain people or roles. The day resets at midnight in `limits.timezone` (America/New_York; the server's own clock is UTC).
  - Admins skip the limits.
- **Blocked words.** Prompts with a word from `blocked_words` are refused and logged. The default list covers minors, because Discord bans that content outright and the Anima finetunes will draw anything. **Active only since 2026-11-25 00:23 UTC:** until then the list sat below `[comfy]` in `config.toml`, which made it `comfy.blocked_words`, so the bot never loaded it (0 blocked jobs out of 498; none of the logged prompts would have matched). It's now at the top level, and the bot logs "N blocked words" at startup (plus a warning if the list is ever found under `[comfy]` again, which it still honours).
- **Log.** Every job (who, prompt, settings, outcome, time) goes to `~/discord-bot/jobs.jsonl`. The bot's own log goes to the journal (`journalctl -u v100-bot`), or to `bot.log` when started with `start-bot.sh`.
- **Job log timings (since 2026-11-25).** Each record also has `queued_at` (server time), `wait` (seconds from queueing until its card took it, including a ComfyUI start) and a `timing` object. `seconds` is unchanged: from the card taking the job until the result was ready. Fields in `timing`, each only when it applies:
  - From the bot: `after` (number of the previous job on the same card), `after_model` (its model, or `video`), `idle` (seconds the card sat idle before this job), `other_busy` (the other card was running a job when this one started; both share the CPU, RAM and disk), `upload` (sending attachments to ComfyUI), `comfy_start` (the bot had to start ComfyUI), `deliver` (shrinking and posting, retries included), `resumed` (picked up after a bot restart, so ComfyUI's timings only cover the part after it).
  - From ComfyUI's websocket (`comfy.Timing`): `prep` (job accepted until its first node runs), `nodes` (seconds per node id that actually ran, e.g. `unet`, `clip`, `pos`, `sampler`, `decode`), `cached` (node ids ComfyUI reused from the previous job: a cached `unet` means no model switch), `steps` (sampler steps), and `first_step` (sampler start until its first step is done). The weights move to the GPU inside the sampler node, so the load cost is about `first_step − nodes.sampler / steps`. Checked live on the 16 GB card: animaika fast after another model 3.9 s to the first step, the same model again 0.3 s.
- **Output files.** All outputs are also kept in `~/ComfyUI/output/discord/`.
- **Restarts.** The queue and the running job are saved to `state.json` on every change, and the attachments of waiting `/video` and `/video_ref` jobs go to `pending/`. On startup the bot puts the saved jobs back in order and keeps their status messages.
  - A job that ComfyUI already had keeps running there. The bot reconnects with the job's websocket ID, so progress shows again, and it posts the result when the job is done.
  - If ComfyUI lost the job (it restarted too), the job fails with a message.
- **Jobs deleted in ComfyUI.** If a bot job is deleted from ComfyUI's queue before it runs (web UI, or `/cancel` while it waits behind your own web-UI jobs), the bot notices within 15 s and marks it cancelled instead of waiting for the timeout.
- **Network drops (since 2026-11-09).** The Wi-Fi goes down for a few minutes now and then. A job keeps rendering through that, because ComfyUI is on the same machine:
  - Status updates that can't reach Discord are skipped (after a failed one the bot waits 30 s before the next).
  - A finished result is posted again after 5, 15, 30, 60, 90 and 120 s until it goes through (`RETRY_DELAYS` in `bot.py`, ~5 min in all). If it never does, or Discord refuses the upload, the job is logged as `undelivered` in `jobs.jsonl` with the reason, the file stays in `~/ComfyUI/output/discord/`, and the bot says so in the channel if it can.
  - Failures are written to `jobs.jsonl` before the bot tries to tell Discord.
  - If the worker that runs jobs ever stops, the bot exits so systemd restarts it, and the queue is restored.
  - Before this, a DNS failure during a status update dropped the running job (#163 on 2026-10-31) and left no log record. Test without Discord or the GPU: `test-network.py` (run it in a copy of the folder; see its first lines).
- **Boot.** The bot waits up to 3 minutes for DNS before logging in, since Wi-Fi can come up after the service starts.
  - Job numbers keep counting across restarts.

## Setup

### 1. Create the bot on Discord

1. Go to https://discord.com/developers/applications and click **New Application**. Give it a name.
2. On the **Bot** tab, click **Reset Token** and copy the token.
   - No privileged intents are needed.
   - Turn off **Public Bot** so only you can add it.
3. On the **OAuth2** tab, open the URL generator.
   - Scopes: `bot` and `applications.commands`.
   - Bot permissions: View Channels, Send Messages, Send Messages in Threads, Attach Files, Embed Links, Read Message History.
4. Open the generated URL and add the bot to your server. Then give it access to the channels it should work in.

### 2. Install on the server

The files are already in `~/discord-bot` and `install.sh` has been run. To set it up from scratch, copy this folder there and run `bash install.sh`.

Then put the token in place:

```bash
nano ~/discord-bot/token.txt
```

```bash
chmod 600 ~/discord-bot/token.txt
```

In `~/discord-bot/config.toml`, set:
- `guild_ids`: your server's ID, so commands appear instantly instead of within an hour.
- `admin_ids`: your user ID.
- Check the limits.

### 3. Try it in tmux

```bash
bash ~/discord-bot/start-bot.sh
```

Watch it with `tmux attach -t bot` (detach with Ctrl-B D). Stop it with `tmux kill-session -t bot`.

### 4. Make it start at boot

These commands need sudo:

```bash
sudo cp ~/discord-bot/v100-bot.service /etc/systemd/system/
```

```bash
sudo systemctl daemon-reload
```

```bash
sudo systemctl enable --now v100-bot
```

Check it with `systemctl status v100-bot` and `journalctl -u v100-bot -f`. After editing `config.toml` or the code, run `sudo systemctl restart v100-bot`. Without sudo, `kill -USR1 $(systemctl show -p MainPID --value v100-bot)` also works: systemd sees an unclean exit and restarts the bot after 15 s.

- **ComfyUI survives bot restarts.** `KillMode=process` keeps a ComfyUI that the bot started (in tmux `comfy`) running when the bot stops.
- **So does the queue.** It's saved in `state.json` (see "Restarts" above).

## Files

| File | Purpose |
|---|---|
| `bot.py` | Discord commands, the queue, status messages, limits |
| `comfy.py` | Async ComfyUI client: queue a graph, follow the websocket, fetch outputs, upload images, targeted cancel |
| `graphs.py` | Bot requests → API graphs, built with `../make-workflows.py` (on the server: `~/make-workflows.py`) |
| `test-graphs.py` | Runs every model's graph without Discord and saves the results to `test-out/` (`video [start] [end]` for a clip, `ref FILE...` for a reference clip) |
| `media.py` | Shrinks /video attachments: pictures to 1 MP, videos to the clip size and length (+ WAV soundtrack), sounds to WAV |
| `config.example.toml` | Settings template |
| `state.json`, `pending/` (created on the server) | The saved queue and the attachments of waiting video jobs |
| `install.sh`, `start-bot.sh`, `v100-bot.service` | Setup, tmux start, systemd unit |
