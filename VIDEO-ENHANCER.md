# Video prompt enhancer: `magic_prompt` on /video and /video_ref

Live on /video since 2026-12-12 06:16 UTC and on /video_ref since the same afternoon, **on by default since 2026-12-13 02:49 UTC** (the user's call; it was opt-in until then), `magic_prompt: False` turns it off. Discord's app now won't let people leave an empty required prompt to set other options first; dropping the prompt's min length and an on/off choice list instead of True/False were both tried 2026-12-13 and didn't help, so both were undone (cause on Discord's side). It rewrites a short
prompt into H3's three fields on our abliterated Qwen3-VL-8B, looking at the start / end image.

- Node `H3MagicPrompt` in `setup/ideogram_magic_fast` (`video_enhancer.py`, instructions in `system_prompts/h3_guide.txt`,
  written from the Pika and MiniMax guides). Bot: `graphs.video_magic`, `graphs.h3_align`.
- Skipped with a note: `style` jobs and prompts already in H3's format; more for /video_ref below.
- It never fails a job: up to 3 tries, the best one is used, otherwise the plain prompt goes through.
- Code, not the model, handles: the picture line, the style (the user's words, else "In the visual style of <Picture 1>",
  else none), cut markers, speech tags, background music (N/A unless asked).
- Every rewrite is logged in `~/discord-bot/magic-captions.jsonl` with backend `h3-video`.
- Rollback on the server: `~/backup-magicref-20261212` (before /video_ref), `~/backup-magicvideo-20261212` (before both).
- Back to opt-in: `~/discord-bot/bot.py.bak-20261213-magicoff` (the bot before the default changed), then restart `v100-bot`.

**Little tested on video:** /video's rewrites were only checked as text. /video_ref: three clips on 2026-12-12 (below), 13-17 s
extra per job. Whether clips get better overall than with the plain prompt is open.

**Speed (2026-12-16):** the node frees only the ~6-8.5 GB llama-server needs instead of unloading H3 and its encoder,
and reuses the saved system prompt (IDEOGRAM-4.6.md "Speed-ups live 2026-12-16"). A warm 5 s /video job with
magic_prompt went from 134.7 to 123.5 s: nothing reloads afterwards, the first step is 22 s instead of 29 s.

## /video_ref

63 jobs were logged before this: all had pictures (47 exactly one), 9 also a sound (nearly always music to dance to), none a
video, and only 2 used tags like `<Picture 1>`.

- Three short steps, each a JSON form (`enhance_ref`): which place and look the **prompt** names (text only), who or what is in
  which picture (`h3_guide_ref_look.txt`), then the scene, written **without seeing the pictures** (`h3_guide_ref.txt`). Code
  writes the six fields from them: labels, what is kept or changed, what the sounds are for.
- A picture's background is only passed on when the prompt names no other place. Pose and surroundings are cut from the look.
- It swaps names like "the grey wolf girl" for her `<Subject 1>` label. Without that nearly every rewrite skipped the labels.
- Sounds can't be heard by the model. They count as the music, unless the prompt speaks of a voice or a sound effect.
- Skipped with a note: `style`, a reference video, sounds without a picture, prompts in H3's format, and "in the style of
  picture 1" (the rewrite turned the picture's fox into the knight; the `style` option does this properly).
- Text test, 15 prompts x 2 seeds: 117/118 details kept, 9.5 s per rewrite, ~275 words.

### The picture's own background (fixed 2026-12-12)

Until then one call saw the pictures and wrote the scene, and it opened nearly every clip in the picture's background: the fox
for "runs along the beach" started on his cliff. The check for it only ran with two or more pictures, and the first test set
missed it because nearly all its single pictures are characters on white. Test: `h3-enhancer-bench.py --refs --places`, pictures
with a real background and prompts that name another place, plus controls whose background has to stay.

| Version | Right place | Per rewrite |
|---|---|---|
| One call with the pictures | 16/42 | 9.7 s |
| Scene written without the pictures | 34/42 | 8.1 s |
| + place read from the prompt alone, pose and scenery cut from the look | **54/54** | 9.1 s |

The last row has four more prompts and partly other seeds; a few of the old misses are false alarms (the shop sign "Moss & Pages").
With two pictures and no named place ("friends hugging") the model picks a new simple place.
Also fixed: "hugging" never counted as said when the rewrite had "hug", which cost two retries.
Rendered on the live node, seed 42: the failing fox clip again on Pika and on 10Eros-Max, and the beach dog jumping onto a bed. All three are in
the named place from the first frame. A running character sometimes leaves the frame before the end (about 3 of 84 rewrites).
Rollback on the server: `~/backup-magicplace-20261212`.

## /video rewrites tested (30 prompts x 2 seeds, text only, temp 0.7)

| Version | Details kept | Per rewrite | Notes |
|---|---|---|---|
| LightX2V rewriter LoRA | 220/238 | 8.5 s | Clean format, but an anthro wolf girl became a human, "fat" lost 2/2, "huge breasts" lost 1/2, music nearly always. Rejected |
| Our instructions, first version | 218/238 | 2.4 s | Called almost everything "live-action"; speech tags missing |
| **Live version** | **237/238** | 3.7 s | Remaining: some verbs replaced by synonyms, a generic sound line when the model gives none |

The checks are regexes on the words the user named; they don't judge the writing. Two small fixes came after that run
(no cuts for "smooth transition", a doubled "says"), covered by `setup/test-video-enhancer.py` (50 checks, both commands).
Bench: `setup/h3-enhancer-bench.py` + `-runner.sh` (`--refs` for /video_ref, `--refs --places` for the background test). Raw results: `outputs/h3-enhancer-2026-12-12`.

## Sources

[Pika prompt guidance](https://github.com/Pika-Labs/Pika-H3-Flex/blob/main/docs/prompt-guidance.md),
[MiniMax base guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md),
[MiniMax reference guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md),
[ComfyUI H3 prompt tips](https://docs.comfy.org/tutorials/video/minimax/minimax-h3-prompt-guide),
[LightX2V rewriter LoRA 8B](https://huggingface.co/lightx2v/MiniMax-H3-Prompt-Rewriter-LoRA-8B) as
[GGUF](https://huggingface.co/pytraveler/MiniMax-H3-Prompt-Rewriter-LoRA-8B-GGUF) (Q8_0, 742 MB; tested, then deleted from the server 2026-12-12),
and a [node pack with other rewriters](https://github.com/pytraveler/MiniMax-H3-Prompt-Rewriter-ComfyUI).
