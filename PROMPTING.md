# Prompting guide per model (researched 2026-10-31)

What each model's own docs say about prompts, and what the Discord bot adds for you. Sources are at the end.
Short version: only **Anima** (tags) and **H3** (structured fields) have real conventions. Krea 2, MOSS and
Qwen 2.1 want plain descriptive prose, with no quality tags.

## Pika H3 Flex (video): `/video`, `/video_ref`

Full guide: Pika's `prompt-guidance.md` (it's in `E:\newnewdownloads`). MiniMax's base guide
(`docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md` in the H3 repo) uses the same fields and tags, so the two agree.

- **Fields** (text, start image or end image): `integrated_multimodal_description:` (visuals, action, camera,
  speech), `overall_soundscape:` (1–4 sentences of ambience and physical sounds) and `non_diegetic_music:`
  (1–3 sentences, or `N/A`). Prose without the field names still works, but the model was trained on the
  structured form. MiniMax says their hosted prompt rewriter, which writes this form, is "critical to the quality".
- **Shots:** `[Shot 1] ...`, then `[Shot 2] At 00:03.000, the camera cuts to ...`. Use one continuous shot
  between a start and an end image.
- **Style:** state it at the start of `[Shot 1]` ("Live-action, cinematic, a medium-wide shot…"; also 2D-animated,
  3D CG, claymation, watercolor, vintage film).
- **Speech:** a speaker ID plus a dialogue tag: `says in a quiet voice (S1), <d>[English] It works again.</d>`.
  Only the language and the words go inside `<d>`. For narration, write "says in an off-screen voiceover" and
  add that the character's lips stay closed.
- **On-screen text:** in double quotes, verbatim: `a sign reading "OPEN"`.
- **Camera:** push in / pull out, pan, truck, tilt, pedestal, arc, tracking, static, plus amplitude and speed
  ("slowly pushes in from the front, ending on a close-up"). "Push in" moves the camera; "zoom in" changes the lens.
- **Endings:** state the final visible result ("…then sets the spoon on the saucer and lets go").
- **Reference video (`/video_ref`):** six fields: `subject_definitions`, `summary` (starting with
  `[reference generation]`), `retention_analysis` (fully_preserved / partially_preserved / attribute_transfer /
  weak_reference; audio: fully_copy / partially_copy / reference / weak_reference), `detailed_description`,
  `overall_soundscape`, `non_diegetic_music`. Give each reference one role.
- **No negative prompt, no quality tags.** H3 is CFG-distilled.

**Short idea?** `/video` and `/video_ref` have `magic_prompt` (since 2026-12-12, on by default since 2026-12-13; set it to False to keep your prompt as written): it writes the three fields for you,
looking at the start/end image or your reference pictures. Details in `VIDEO-ENHANCER.md`.

**The bot adds** (since 2026-10-31): with a start and/or end image, the alignment line the guides say must
come first, for example `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1])
is fully referenced.` It's skipped if your prompt already has one.

## Anima finetunes (animaika, novaFurry, novaOrange, rdbt, realDream): `/imagine`

From circlestone-labs' Anima card. Civitai blocked fetching, so the finetunes' own pages weren't read. They
follow the base conventions.

- **Order:** `[quality/meta/year/safety] [1girl/1boy/1other…] [character] [series] [artist] [general tags]`.
  Within a group, order doesn't matter.
- **Tags:** lowercase, with spaces instead of underscores. Only `score_N` keeps the underscore.
- **Quality:** `masterpiece, best quality` and/or `score_9`…`score_1`. The card's recommended prefix is
  `masterpiece, best quality, score_7, safe, `. The bot uses `score_8`.
- **Year:** `year 2025` or `newest / recent / mid / early / old`.
- **Safety (rating) tags:** `safe, sensitive, nsfw, explicit`. The card: "use the appropriate safety tags in the
  positive **and negative** prompts, and write sufficiently detailed prompts". It also says short prompts are
  when the model is most likely to generate content you didn't ask for.
- **Artists:** need an `@`: `@nnn yryr`. Without it, the effect is "very weak".
- **Natural language** works, mixed with tags in any order. For pure prose, write at least 2 sentences.
- **Weights** need to be stronger than SDXL's: `(chibi:2)`.
- **Negative** (only at full quality, since fast runs at CFG 1): `worst quality, low quality, score_1, score_2,
  score_3, artist name, blurry, jpeg artifacts, chromatic aberration`.
- Censor bars tied to an artist style can't be removed with a negative prompt. The community fix is
  `uncensored` in the positive.

**The bot adds:** the rating tag you pick (default `safe`) unless your prompt names one, and
`masterpiece, best quality, score_8, ` unless your prompt has quality tags.

**`safe` doesn't hold on these finetunes** (tested 2026-10-31 with `setup/anima-rating-test.py`, using the bot's
exact fast graph, 4 short casual prompts × 3 seeds). At fast quality, about half the images on both novaFurry and
animaika came out nude or explicit. "anthro fox girl, cute" and "husbando" did so on most seeds, while "woman
relaxing at the beach" stayed in a bikini. `(safe:1.5)` alone helped a little. `(safe:1.5)` with CFG 1.5 and the
negative `nsfw, explicit, nude, nipples` cut it to a few leaks, but doubled the time (6.6 → 12.6 s) and goes off
the turbo spec. **Decision: fast stays at CFG 1 and the plain rating tag. NSFW is likely even with `safe`, and
the bot's help says so.** Longer prompts that describe the outfit and scene steer it best, as the card says.

**With a `character` picture** (SnapRef v1a/v2a, since 2026-11-08/10; replaces Anima Ref Adapter): write only the
scene, `1girl, solo` (or `1boy`, `furry female, anthro,` …) plus framing, pose and place, like `1girl, solo, cowboy
shot, sitting, cafe, holding cup, smile`. No name, hair, eye or outfit tags: those come from the picture. A plain
full-body picture on a simple background works best as the reference. `character_fit: scene` (default, v1a) lets
outfits/props adapt to the scene; `strict` (v2a) keeps the reference outfit reliably (even a raincoat at the beach)
and may copy held props. Pose words like "looking up" are weaker on both.

## Krea 2 (Wulver, Kroma): `/imagine`

- Krea's own guide: plain prose. Start vague, then narrow ("a cat riding a bicycle" → add "retro cartoon
  illustration"). There is no "right way", no quality tags and no negative prompt (Turbo runs at CFG 0/1).
- **Wulver v0.5:** its training captions are `sfw, @artistname, A digital painting of …`, so it's
  "rating tag, artist, description". Only `sfw` is documented. Artist tokens are `@name` from its ARTISTS.md.
  Detailed prose works best, and booru tags also work.
- **Kroma v0.3.1:** the card has no prompt notes. Its teacher model was trained on booru and e621 tags, so tags
  probably work too.

## MOSS SFT, Base and Kromoss: `/imagine`

- Natural language, tags (order: quality → score → meta → year → character → series → artist → general) or a
  JSON layout (experimental) are all accepted. English is best.
- **Text in images:** put it in quotes in a sentence. `\n` or real line breaks control line layout.
- The guide's negative is `nsfw, worst quality, bad anatomy, watermark, jpeg artifact`, but the bot's 4/8-step
  LoRAs run at CFG 1, so no negative prompt applies (MOSS · Base at `full` runs CFG 4 and uses it).
- **With a `character` picture** (SnapRef Moss v4; pick MOSS · Base for 3-6 characters or character + style, Anima for 1-2): plain sentences about the scene; looks and outfit
  come from the picture. Name the medium and the head count ("An anime illustration of one young woman alone in…"), then the
  framing, action, place and light. For furry characters say what they are ("one anthropomorphic fox man").
- **Several characters (up to 6):** give the count, then for each one a place, who they are, **their outfit** and an action
  ("on the far left, a silver-haired woman in a navy military coat dress and red scarf, waving…"). Naming the outfits is what
  stops clothes from swapping (from 3 people on); picture order doesn't place anyone.
- **With a `style` picture** (MOSS · Base only, always the 28-step recipe): describe the subject, clothes and setting; the
  picture only gives the look.

## MiniMax H3 images and edits (`/imagine` and `/edit`: `h3`, `h3full`, `h3chroma`, `h3image`)

- Text to image: plain descriptive sentences, text in quotes (a 20-step poster got both lines exact).

- Pictures are `<Picture 1>`, `<Picture 2>`… (up to 6 in `/edit`); the bot also turns "the first…sixth image" and "image 2" into those.
- With 3 or more pictures use H3: in a 2026-11-01 test base Qwen dropped a person with 3+ pictures, redqw21 managed 4, H3 placed 4 of 4 and 5 of 6.
- Shape that worked (Bambushu's notes): `Task: Reference-guided generation.`, then what each picture supplies
  (and doesn't), the change, and what must stay. The bot adds the `Task:` opener and "Edit <Picture 1>." when
  no picture is named.
- Say what to keep (face, pose, camera angle, framing); with two pictures, "Keep everything else in <Picture 1>"
  still let it zoom in at some seeds.

## Ideogram 4.6 (`/imagine` and `/edit`: `ideogram46`, `ideogram46magic`)

- Trained on long structured captions, so **describe the whole picture**: subject, setting, style or medium,
  lighting, layout. Put every piece of text in double quotes and say where it goes ("bold lettering at the top
  reads \"PORT ELARA\""). Both lines of a two-line poster came out exact at 1 MP.
- **Short prompts:** pick `ideogram46magic`. Its Magic Prompt LoRA turns a few words (or a short edit instruction,
  looking at the pictures) into Ideogram's JSON caption first. Good captions, but ~3 min more on the V100.
- **Edits:** say what to change and what to keep; picture 1 is the one edited and sets the size. Snapback copies
  back every area that didn't change, so the rest stays pixel-exact. Other pictures bring things in ("put the cat
  from the second image on the books in the window").
- No negative prompt (no CFG), no transparency.

## Qwen-Image 2.1 (redqw21, base, `/edit`)

- Long, observational prose. The official prompt rewriter aims for ~20 sentences: the opening sentence names the
  medium and subject, then it walks the frame from the background through top, middle and bottom, gives the
  lighting a sentence, and ends with one line about composition.
- **No quality boosters.** The official rewriter bans "masterpiece", "8K", "highly detailed" and "award-winning".
- **Text:** in straight double quotes, in its own script: `a bold black headline across the top reads "…"`.
- **Transparency:** `This is an RGBA image with transparency. … The image has alpha channel and the background
  is transparent.` The bot adds this when you ask for a transparent background or a sticker.
- **Edits:** state requirements affirmatively, and name each picture's role (which one is the canvas).
- **The bot adds:** the prompt-upsampler LoRA (at 0.5 on top of turbo) for text-to-image prompts of 5 words or fewer (without quotes, lettering words or transparency), and the RGBA wording.

## Sources

- Pika H3 Flex prompt guidance (local file)
- [MiniMax H3 base prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md), [model card](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [Anima card](https://huggingface.co/circlestone-labs/Anima/blob/main/README.md), discussions [#104](https://huggingface.co/circlestone-labs/Anima/discussions/104) and [#152](https://huggingface.co/circlestone-labs/Anima/discussions/152)
- [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo), [Krea prompting guide](https://www.krea.ai/blog/explorative-prompting-krea-2), [Wulver](https://huggingface.co/Vaelico/Wulver), [Kroma](https://huggingface.co/lodestones/Kroma)
- [MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT), [MOSS user guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md), [Kromoss](https://huggingface.co/lodestones/Kromoss)
- [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) (gated), ComfyUI PR #18322 (nodes, Magic Prompt), workflow_templates PR #1562
- [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), [T2I rewriter prompt](https://huggingface.co/Qwen/Qwen-Image-2.1-PE-T2I/blob/main/system_prompt.txt), [edit rewriter prompt](https://huggingface.co/Qwen/Qwen-Image-2.1-PE-I2I/blob/main/system_prompt.txt)
