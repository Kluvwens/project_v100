# Video prompt enhancer: /video `magic_prompt`

Live since 2026-12-12 06:16 UTC, **off by default** (the user's call: people have to select it). It rewrites a short
prompt into H3's three fields on our abliterated Qwen3-VL-8B, looking at the start / end image.

- Node `H3MagicPrompt` in `setup/ideogram_magic_fast` (`video_enhancer.py`, instructions in `system_prompts/h3_guide.txt`,
  written from the Pika and MiniMax guides). Bot: `graphs.video_magic`, `graphs.h3_align`.
- Skipped with a note: `style` jobs and prompts already in H3's format. Not in `/video_ref` (needs the six-field format).
- It never fails a job: up to 3 tries, the best one is used, otherwise the plain prompt goes through.
- Code, not the model, handles: the picture line, the style (the user's words, else "In the visual style of <Picture 1>",
  else none), cut markers, speech tags, background music (N/A unless asked).
- Every rewrite is logged in `~/discord-bot/magic-captions.jsonl` with backend `h3-video`.
- Rollback: `~/backup-magicvideo-20261212` on the server.

**Not tested:** no video was rendered with it (the user's call), so whether clips get better is open, and so is the total
extra time per job. The live node was checked with text only: 11 s with two pictures and three tries.

## Rewrites tested (30 prompts x 2 seeds, text only, temp 0.7)

| Version | Details kept | Per rewrite | Notes |
|---|---|---|---|
| LightX2V rewriter LoRA | 220/238 | 8.5 s | Clean format, but an anthro wolf girl became a human, "fat" lost 2/2, "huge breasts" lost 1/2, music nearly always. Rejected |
| Our instructions, first version | 218/238 | 2.4 s | Called almost everything "live-action"; speech tags missing |
| **Live version** | **237/238** | 3.7 s | Remaining: some verbs replaced by synonyms, a generic sound line when the model gives none |

The checks are regexes on the words the user named; they don't judge the writing. Two small fixes came after that run
(no cuts for "smooth transition", a doubled "says"), covered by `setup/test-video-enhancer.py` (21 checks).
Bench: `setup/h3-enhancer-bench.py` + `-runner.sh`. Raw results: `outputs/h3-enhancer-2026-12-12`.

## Sources

[Pika prompt guidance](https://github.com/Pika-Labs/Pika-H3-Flex/blob/main/docs/prompt-guidance.md),
[MiniMax base guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md),
[MiniMax reference guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md),
[ComfyUI H3 prompt tips](https://docs.comfy.org/tutorials/video/minimax/minimax-h3-prompt-guide),
[LightX2V rewriter LoRA 8B](https://huggingface.co/lightx2v/MiniMax-H3-Prompt-Rewriter-LoRA-8B) as
[GGUF](https://huggingface.co/pytraveler/MiniMax-H3-Prompt-Rewriter-LoRA-8B-GGUF) (Q8_0, 742 MB; tested, then deleted from the server 2026-12-12),
and a [node pack with other rewriters](https://github.com/pytraveler/MiniMax-H3-Prompt-Rewriter-ComfyUI).
