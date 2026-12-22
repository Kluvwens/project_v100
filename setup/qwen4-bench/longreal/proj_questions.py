# The project half of the realistic long-context test: this repository itself (private, so no model knows it by heart), four
# bugs planted in the copy the models read, and questions a maintainer would ask. Run by longreal.py.

# files of the ~130k version; the ~240k version adds MID, the ~480k one everything else that is text
CORE = """setup/discord-bot/graphs.py setup/discord-bot/bot.py setup/discord-bot/comfy.py setup/discord-bot/media.py setup/fancurve/fancurve.py
setup/fancurve/fanctl.py setup/fancurve/fancurve.json AUDIT-2026-12-12.md ROLLOUT.md IDEOGRAM-4.6.md OPTIMIZATIONS.md""".split()
MID = """README.md COMMANDS.md PROMPTING.md AUDIT-2026-11-09.md AUDIT-2026-12-02.md AUDIT-2026-12-11.md setup/make-workflows.py
setup/discord-bot/README.md setup/ideogram_magic_fast/prompt_enhancer.py setup/ideogram_magic_fast/video_enhancer.py
setup/ideogram_magic_fast/__init__.py""".split()
SKIP = ("setup/qwen4-bench/longreal/",)

# (file, original text, text in the models' copy); each original must occur exactly once
BUGS = [
    ("setup/discord-bot/bot.py", '"user": str(job.user), "request_id": job.request_id,', '"user": str(job.user), "req_id": job.request_id,'),
    ("setup/discord-bot/bot.py", "    now = time.time() if now is None else now\n    return next((j for j in queue if can_steal(j)",
     "    now = time.monotonic() if now is None else now\n    return next((j for j in queue if can_steal(j)"),
    ("setup/fancurve/fancurve.py", "                    below_since.setdefault(name, now)\n", "                    below_since[name] = now\n"),
    ("setup/discord-bot/comfy.py", "return any(item[1] == prompt_id for item in", "return any(item[0] == prompt_id for item in"),
]

# the passages the answers come from, for the short version: (file, a line that starts it, number of lines)
EXCERPTS = [
    ("AUDIT-2026-12-12.md", "## Summary of findings", 13),
    ("ROLLOUT.md", "## Third audit on December 12", 10),
    ("IDEOGRAM-4.6.md", "## Explored & deferred", 8),
    ("IDEOGRAM-4.6.md", "| Bench | Qwen3-VL-8B (live)", 13),
    ("IDEOGRAM-4.6.md", "- **One encoder for Ideogram", 10),
    ("OPTIMIZATIONS.md", "### Kernel sweep (2026-11-04", 34),
    ("OPTIMIZATIONS.md", "| ❌ **tested 2026-12-05**, removed | **`poisonxa16/pxa`", 1),
    ("setup/discord-bot/bot.py", "RETRY_DELAYS = ", 1),
    ("setup/discord-bot/bot.py", "TIMEOUTS = ", 1),
    ("setup/discord-bot/bot.py", "def home_lane(", 3),
    ("setup/discord-bot/bot.py", "def log_job(", 24),
    ("setup/discord-bot/bot.py", "def loaded_model(", 24),
    ("setup/discord-bot/bot.py", "async def restore(", 45),
    ("setup/discord-bot/bot.py", "def videos_today(", 8),
    ("setup/discord-bot/bot.py", "async def discord_call(", 20),
    ("setup/discord-bot/bot.py", "async def submit(", 22),
    ("setup/discord-bot/bot.py", "            # every H3 edit picture beyond the third", 13),
    ("setup/discord-bot/bot.py", "    # the picture or clip is finished and on disk", 27),
    ("setup/discord-bot/bot.py", "def can_steal(", 22),
    ("setup/discord-bot/comfy.py", "    async def _queued(", 8),
    ("setup/discord-bot/comfy.py", "    async def _follow(", 13),
    ("setup/discord-bot/graphs.py", "def lane(kind", 6),
    ("setup/discord-bot/graphs.py", "NO_AUTO_MODELS = ", 1),
    ("setup/discord-bot/graphs.py", "H3IMAGE_MP = ", 31),
    ("setup/discord-bot/graphs.py", "STYLE_FITS = ", 4),
    ("setup/discord-bot/graphs.py", "VIDEO_FRAMES = ", 9),
    ("setup/discord-bot/graphs.py", "MAGIC_LONG_WORDS = ", 31),
    ("setup/discord-bot/graphs.py", "    if VIDEO_FRAMES[p[\"seconds\"]] > LONG_CONTEXT", 6),
    ("setup/discord-bot/graphs.py", "def song(p)", 14),
    ("setup/make-workflows.py", "def eros(", 12),
    ("setup/fancurve/fanctl.py", "def healthy(", 10),
    ("setup/fancurve/fanctl.py", "STALE_S", 1),
    ("setup/fancurve/fancurve.py", "                t = temps.get(c[\"uuid\"])", 33),
]

# id, question, all must match, none may match
QUESTIONS = [
    ("steal", "The 16 GB card is busy and the 32 GB card is idle with ComfyUI up. A fast /edit on base Qwen 2.1 with 3 pictures has been waiting for a minute. Will the 32 GB card take it over, and why or why not?",
     [r"(?i)\bno\b|not |won't|won’t", r"(?i)\b2\b|two"], [r"(?i)^\W*yes"]),
    ("again20", "The owner made a 20 second video. Someone else presses Again under it. How long is the video they get?", [r"\b10\b|(?i:\bten\b)"], []),
    ("timeout_ref", "How long does the bot let a 10 second /video_ref job run in ComfyUI before it times out?", [r"\b90\b|1\.5 h|5,?400"], []),
    ("timeout_edit", "What is the time limit for an H3 /edit with six pictures?", [r"\b30\b|1,?800"], []),
    ("ideo_edit", "If I run an /edit with Ideogram 4.6 at hi-res, how many megapixels do I get?", [r"\b2(\.0)? ?(MP|mega)"], [r"(?i)you get 4 ?MP"]),
    ("shrink16", "The owner runs an edit on H3 · Image at 16 MP. To what size at most are the attached pictures shrunk before they're uploaded?", [r"\b8(\.0)? ?(MP|mega|\*|×|x)|8,?388,?608"], []),
    ("autopick", "Two-card setup. The last finished image job used H3 · Image, and the queue is empty. Someone now runs /imagine without picking a model. Will the bot reuse H3 · Image, and which check decides that?",
     [r"(?i)\bno\b|not |won't|won’t", r"(?i)home_lane|lane|card"], [r"(?i)^\W*yes"]),
    ("retry429", "Posting a finished result to Discord keeps failing with HTTP 429. Does the bot retry, and how many seconds of waiting between tries does it add up to before it gives up?", [r"\b320\b|5 ?(min\w*) (and )?20"], []),
    ("tags18", "My Anima prompt has 18 comma-separated tags but only about 30 words, and magic_prompt is on. Does it get rewritten?", [r"(?i)\bno\b|not |won't|won’t|skip|left as", r"\b15\b"], [r"(?i)^\W*yes"]),
    ("eros20", "When the owner makes a 20 second video with 10Eros-Max, what is sequential_steps set to in the context windows node?", [r"\b8\b|(?i:eight)"], []),
    ("undelivered", "My video rendered fine but the bot couldn't post it, and the job log says undelivered. Does it count against my videos for today?", [r"(?i)\bno\b|not |doesn't|doesn’t|n't"], [r"(?i)^\W*yes"]),
    ("coveroff", "What happens to the plan setting when I run /song with a cover and plan off?", [r"(?i)melody"], []),
    ("styleguide", "Which reference guidance number does an Anima picture get with a style picture, style_fit stronger and full quality?", [r"\b12(\.0)?\b"], []),
    ("stall_ov", "I use fanctl to hold the fans at 0% for a few minutes and it's in effect. Will the stall protection kick in and push them to 100%?", [r"(?i)\bno\b|not |won't|won’t"], [r"(?i)^\W*yes"]),
    ("failsafe", "After how many seconds without a fresh status update does the cron fan failsafe step in, as the code is now?", [r"\b90\b"], []),
    ("unfixed", "Of the eight findings in the December 12 audit, which ones were deliberately left unfixed? Give the numbers.", [r"3\b.*4\b.*7\b.*8\b"], [r"\b[1256]\b[^.\n]{0,12}(?:and|,) ?3\b"]),
    ("ideo_te", "Which text encoder file does Ideogram 4.6 use at the moment, and since when?", [r"nvfp4", r"(?i)12-11|dec\w* 11|11 dec"], []),
    ("power", "How much slower was a real 5 second H3 clip at 200 W than at 220 W?", [r"3\.5"], []),
    ("enh4b", "In the test of the magic prompt writers, which model did worst at keeping the reference picture's own place out of the video, and what was its score?", [r"(?i)4B", r"\b23\b"], []),
    ("pxa", "The pxa build of llama.cpp was faster in the raw benchmark. Why wasn't it kept?", [r"MTP", r"(?i)slow|behind|worse"], []),
    ("bug_rerun", "After a crash or restart the bot sometimes runs a job again that was already finished and posted. Where in the code is the cause?", [r"req_id", r"request_id"], []),
    ("bug_idle", "The 32 GB card has stopped helping out: fast pictures pile up behind the 16 GB card while it sits idle. There are no errors in the log. Where in the code is the cause?", [r"monotonic"], []),
    ("bug_fans", "Since the last change the fans go up with the temperature, but they never come back down after a job. Where in the code is the cause?", [r"below_since", r"(?i)setdefault|reset|every (?:loop|pass|iteration|cycle|tick|2)|overwr|= now|each (?:loop|pass|iteration|cycle|tick)"], []),
    ("bug_queue", "A job that has to wait inside ComfyUI behind another one gets reported as cancelled after about 15 seconds, although ComfyUI still runs it later. Where in the code is the cause?", [r"_queued", r"item\[0\]|item\[1\]|index|first element|second element|position"], []),
]
