"""MiniMax H3 (Pika H3 Flex) video prompt enhancer: a short idea, plus the start / end image, -> H3's structured prompt.

/video's `magic_prompt` option (node H3MagicPrompt). Same abliterated Qwen3-VL-8B and per-job llama-server as the
Ideogram enhancer (prompt_enhancer.py). system_prompts/h3_guide.txt is written from Pika's prompt-guidance.md and
MiniMax's base guide. LightX2V's rewriter LoRA for the same model was tested 2026-12-12 and lost: it dropped body and
species words (VIDEO-ENHANCER.md, setup/h3-enhancer-bench.py).

The output is H3's three fields. The line that says where the start / end image sits in the clip is not left to the
model: graphs.h3_align builds it and passes it as `align`, with LAST_SHOT where the number of the final shot goes.

A video job never fails because of the enhancer: every try is checked, the first clean one wins, otherwise the one
with the fewest problems, and with no usable try at all the user's own prompt goes through.
"""
import os
import re

try:
    from . import prompt_enhancer as pe
except ImportError:  # the bench imports this file on its own
    import prompt_enhancer as pe

FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
LAST_SHOT = "[Shot LAST]"
TRIES = 3


def _read(name):
    with open(os.path.join(pe.PROMPT_DIR, name), encoding="utf-8") as f:
        return f.read().strip()


SYSTEM = _read("h3_guide.txt")

SPEECH_ASKED = (r"[\"“]|\b(say|says|said|saying|speak\w*|spoke|talk\w*|tells?|telling|ask(?:s|ed|ing)?|repl(?:y|ies)|answers?|"
                r"shout\w*|yell\w*|scream\w*|whisper\w*|sing|sings|singing|song|rap|raps|rapping|chant\w*|announc\w*|narrat\w*|"
                r"voice\w*|dialogue?|monologue|speech|conversation|lyrics|joke|interview|vlog\w*|podcast|news|report\w*)\b")
CUTS_ASKED = r"\[shot|\b(cuts?|shots|scenes|montage|then we see|trailer)\b"
# words that name a look; prompt_enhancer's lists also match "looks at the camera" or "students sketching"
STYLE_ASKED = re.compile(r"\b(anime|manga|cel[- ]?shad\w*|cartoon\w*|comic|2d|3d|cgi|pixar|disney|ghibli|blender|clay\w*|"
                         r"stop[- ]motion|time[- ]?lapse|slow[- ]?motion|live[- ]action|cinematic|photo\w*|realistic|real life|hyperreal\w*|footage|vhs|"
                         r"cctv|dashcam|35mm|polaroid|black and white|noir|vintage film|watercolou?r|"
                         r"(?:oil|digital) painting|pencil (?:sketch|drawing)|pixel art|furry art(?: style)?|"
                         r"digital (?:art|illustration)|illustrat\w*|"
                         r"(?!(?:the|an?|in|of|my|his|her|this|that|same|own)\b)\w+ style)\b", re.I)
MUSIC_ASKED = r"\b(music\w*|score|soundtrack|song|beat|bass|synth\w*|orchestra\w*|piano|guitar|techno|jazz|hip[- ]?hop|lo-?fi|trailer|montage|danc\w*)\b"
SILENT_ASKED = r"\b(complete(?:ly)? silen\w*|total silence|in silence|no (?:sound|audio)|without (?:sound|audio)|mute[d]?|soundless)\b"
# words too common to demand back
SKIP = set("""about above after again along also and any are around away back be been before behind being below between both but can come
comes could does doing down each even ever every for from get gets getting give gives goes going had has have her here him his how into its
just like look looks looking lot make makes making maybe more most much near now off onto other our out over own please put puts really
scene shot show shows showing side slow slowly some someone something start starts starting still such take takes than that the their them
then there they thing things this those through too toward towards turn turns under until upon very video want was way well went were what
when where which while who will with would you your audio clip frame camera second seconds style art realistic quality high best masterpiece
detailed smooth transition solo move moves moving hello complete completely silence silent sound sounds music phone hand made
timelapse""".split())
NO_SOUND = "Quiet ambient sound of the place, with the soft sounds of the movements."  # the model gave none
TIME = re.compile(r"\[Shot (\d+)\]\s*(?:At\s+(\d+):(\d+(?:\.\d+)?))?", re.I)


def style_words(prompt):
    """The look the user asks for, as they wrote it ("3d pixar style"), or "". "not realistic" doesn't count."""
    out, end = [], -9
    for m in STYLE_ASKED.finditer(prompt):
        if re.search(r"\b(not|no|non|without|less|never)[\s-]+$", prompt[:m.start()], re.I):
            continue
        if out and not prompt[end:m.start()].strip(" "):
            out[-1] += " " + m.group(0)
        elif m.group(0).lower() not in [o.lower() for o in out]:
            out.append(m.group(0))
        end = m.end()
    out = [o + " style" if re.match(r"\s+style\b", prompt[prompt.index(o) + len(o):], re.I) else o for o in out if o in prompt]
    return ", ".join(out)


def words(prompt):
    """The content words of the prompt, as stems that must come back in the rewrite."""
    out = []
    for w in re.findall(r"[a-zA-Z]{3,}", re.sub(r'"[^"]*"|“[^”]*”', " ", prompt)):
        w = w.lower()
        if w not in SKIP and w not in [o[0] for o in out]:
            stem = re.sub(r"(ing|ied|ies|ed|es|s|e|y)$", "", w)
            out.append((w, stem if len(stem) >= 3 else w))
    return out


def dropped(prompt, text):
    """Words of the prompt that the rewrite lost. A synonym counts as lost, which costs a retry and nothing else."""
    low = text.lower()
    return [w for w, stem in words(prompt) if not re.search(r"\b" + re.escape(stem), low)]


def hints(prompt):
    """Rules repeated next to the idea: an 8B without thinking skips what is buried in the system prompt."""
    out = []
    if style_words(prompt):
        out.append("STYLE: the user asks for: %s." % style_words(prompt))
    else:
        out.append("STYLE: none named, so name none; open [Shot 1] with the framing.")
    if re.search(SPEECH_ASKED, prompt, re.I) and pe.quoted(prompt):
        out.append("SPEECH: identify the speaker and the voice, then the ID and the exact words: (S1) says, "
                   "<d>[English] the words</d>. Lettering on signs stays in double quotation marks, without <d>.")
    if re.search(CUTS_ASKED, prompt, re.I):
        out.append("CUTS: every cut starts with its marker: [Shot 2] At 00:03.000, the camera cuts to ...")
    if re.search(pe.ANTHRO_ASKED, prompt, re.I):
        out.append("ANTHRO: an animal person with muzzle, animal ears, fur, feathers or scales and a tail, not a human "
                   "with human skin.")
    return out


def repair(prompt, got, pictures):
    """Small format slips that code fixes more surely than another try."""
    got = {k: re.sub(r"\*(\w[^*]*)\*", r"\1", v) for k, v in got.items()}
    body = got[FIELDS[0]]
    # the style comes from the user's words or the picture, never from the model's guess (it called everything
    # "live-action, cinematic"); with neither, H3 picks, as it would for the plain prompt
    style = style_words(prompt)
    asked = {w.lower() for w in re.findall(r"\w+", style)}
    body = re.sub(r"^\[Shot 1\]\s*(?:(?:live-action|cinematic|realistic|photorealistic|[23]D[- ]?animated|watercolor|anime|"
                  r"painterly|claymation)\b(?! (?:style|painting|snail))[,.]?\s*)*", "", body, flags=re.I)
    lead = ""
    if style and not asked <= {w.lower() for w in re.findall(r"\w+", body[:110])}:
        lead = style[0].upper() + style[1:] + ", "
    elif not style and pictures:
        lead = "In the visual style of <Picture 1>, "
    body = "[Shot 1] " + lead + (re.sub(r"^(An?|The|In|On) ", lambda m: m.group(0).lower(), body) if lead else body[:1].upper() + body[1:])
    # cuts without their [Shot N] marker, or with it in the wrong place
    body = re.sub(r"[;,.]?\s*(?:then\s+)?\bat (\d+:\d\d(?:\.\d+)?), the (camera|shot) (cuts|switches|transitions|changes) to "
                  r"(\[Shot \d+\])\s*[—–:,-]*\s*", r". \4 At \1, the \2 \3 to ", body, flags=re.I)
    body = re.sub(r"(?<!\] )(?<!\]  )\b[Tt]he (camera|shot) (cuts|switches|transitions|changes) to ([^.,]{3,60}?) at (\d+:\d\d\.\d+),?",
                  r"[Shot 0] At \4, the \1 \2 to \3,", body)
    body = re.sub(r"(?<!\] )\bAt (\d+:\d\d(?:\.\d+)?), the (camera|shot) (cuts|switches|transitions|changes)\b",
                  r"[Shot 0] At \1, the \2 \3", body)
    if "[Shot 0]" in body:
        n = iter(range(1, 100))
        body = re.sub(r"\[Shot \d+\](?= At \d|(?<=^.{8}))", lambda m: "[Shot %d]" % next(n), body)
    # speech: the language tag and, with a single line, the speaker ID
    body = re.sub(r"<d>(?!\s*\[)\s*([\x00-\x7f“”‘’…—–]+?)\s*</d>", r"<d>[English] \1</d>", body)
    if body.count("<d>") == 1 and not re.search(r"\(S\d", body):
        body = re.sub(r"\s*([,:]?)\s*<d>", r" (S1)\1 <d>", body)
    body = re.sub(r"(\b(?:says|asks|replies|shouts|whispers)\b[^.(]{0,80}\(S\d\)) says,", r"\1,", body)
    got[FIELDS[0]] = body
    if re.search(SILENT_ASKED, prompt, re.I):
        got[FIELDS[1]] = "N/A"
    elif got[FIELDS[1]].strip(" .").upper() == "N/A":
        got[FIELDS[1]] = NO_SOUND
    if not re.search(MUSIC_ASKED, prompt, re.I) or re.search(SILENT_ASKED, prompt, re.I):
        got[FIELDS[2]] = "N/A"
    return got


def request(prompt, seconds, ratio, first=None, last=None):
    """The user turn: the pictures with their place in the clip, then the idea and its hints."""
    text = "\n".join(["Duration: %d seconds. Shape: %s." % (seconds, ratio), "User idea: %s" % prompt.strip()] + hints(prompt))
    frames = [(im, role) for im, role in ((first, "exact first frame"), (last, "exact final frame")) if im is not None]
    content = []
    for i, (im, role) in enumerate(frames, 1):
        content.append({"type": "text", "text": "Picture %d, the video's %s:\n" % (i, role)})
        content.append({"type": "image_url", "image_url": {"url": pe.data_url(im)}})
    return content + [{"type": "text", "text": "\n" + text}] if content else text


def parse(out):
    """{field: text} from the reply; ValueError when a field is missing or empty."""
    out = out.replace("\r", "").replace("**", "")
    pos = [(m.start(), m.end(), m.group(1)) for m in re.finditer(r"(?m)^\W*(%s)\s*:" % "|".join(FIELDS), out)]
    if [p[2] for p in pos] != list(FIELDS):
        raise ValueError("fields missing or out of order: %s" % [p[2] for p in pos])
    ends = [p[0] for p in pos[1:]] + [len(out)]
    got = {name: " ".join(out[b:e].split()) for (_, b, name), e in zip(pos, ends)}
    if any(not v for v in got.values()):
        raise ValueError("empty field")
    if not re.match(r"\[Shot 1\]", got[FIELDS[0]], re.I):
        got[FIELDS[0]] = "[Shot 1] " + got[FIELDS[0]]
    return got


def problems(prompt, got, seconds, first=False, last=False):
    """What is wrong with a parsed rewrite, as short reasons (empty = clean). They cause retries, never a failure."""
    body = got[FIELDS[0]]
    whole = "\n".join(got.values())
    why = []
    shots = []
    for m in TIME.finditer(body):  # the first mention of each shot is its marker
        if int(m.group(1)) not in [n for n, _ in shots]:
            shots.append((int(m.group(1)), None if m.group(2) is None else 60 * int(m.group(2)) + float(m.group(3))))
    if [n for n, _ in shots] != list(range(1, len(shots) + 1)):
        why.append("shot numbers out of order")
    times = [t for _, t in shots[1:]]
    if any(t is None for t in times) or times != sorted(set(times)) or any(t >= seconds for t in times if t is not None):
        why.append("cut times missing, out of order or past the end")
    if first and last and len(shots) > 1 and not re.search(CUTS_ASKED, prompt, re.I):
        why.append("cuts between a start and an end image")
    for q in pe.quoted(prompt):
        if pe._norm(q).rstrip(".,!?") not in pe._norm(whole):
            why.append("quoted words missing: %s" % q[:60])
    if "<d>" in whole and not re.search(SPEECH_ASKED, prompt, re.I):
        why.append("speech the prompt did not ask for")
    intent = re.sub(r'"[^"]*"|“[^”]*”', "", prompt)
    asked = re.search(pe.NUDE_ASKED, re.sub(pe.NUDE_NEGATED, "", intent, flags=re.I), re.I)
    if asked and not re.search(pe.NUDE_ASKED, whole, re.I):
        why.append("nudity the prompt asked for is missing")
    if not asked and not (first or last) and re.search(pe.NUDE_SAID, whole, re.I):
        why.append("nudity the prompt did not ask for")
    if got[FIELDS[1]] == NO_SOUND:
        why.append("no sound, though the prompt did not ask for silence")
    lost = dropped(prompt, whole)
    if lost:
        why.append("words missing: " + ", ".join(lost))
    return why


def weight(why):
    """Order of tries that all have problems: a lost word counts one, everything else three."""
    return sum(len(w.split(",")) if w.startswith("words missing") else 3 for w in why)


def again(user, best):
    """The next try names the words the best try lost."""
    lost = [w[len("words missing: "):] for w in (best[1] if best else []) if w.startswith("words missing")]
    if not lost:
        return user
    note = "\nMUST APPEAR: the last draft dropped these words of the user idea, use them: %s." % lost[0]
    return user + note if isinstance(user, str) else user[:-1] + [{"type": "text", "text": user[-1]["text"] + note}]


def enhance(chat, prompt, seed, seconds, width, height, first=None, last=None, align=""):
    """chat(system, user_content, schema, seed) -> reply text. first / last: [1, H, W, 3] pictures or None.
    Returns (prompt for H3, retry reasons, True when the model's text is used)."""
    ratio = "16:9" if width >= height else "9:16"
    user = request(prompt, seconds, ratio, first, last)
    pictures = first is not None or last is not None
    best, notes = None, []
    for attempt in range(TRIES):
        try:
            got = repair(prompt, parse(chat(SYSTEM, again(user, best), None, seed + 1000 * attempt)), pictures)
        except (ValueError, KeyError, TypeError) as e:  # a cut-off reply is a ValueError too
            notes.append(str(e)[:200])
            continue
        why = problems(prompt, got, seconds, first is not None, last is not None)
        if best is None or weight(why) < weight(best[1]):
            best = (got, why)
        if not why:
            break
        notes.append("; ".join(why))
    if best is None:
        body, used = prompt, False
        shots = 1
    else:
        body, used = "\n\n".join("%s: %s" % (k, best[0][k]) for k in FIELDS), True
        shots = max(int(m.group(1)) for m in TIME.finditer(best[0][FIELDS[0]]))
    line = align.replace(LAST_SHOT, "[Shot %d]" % shots).strip()
    return (line + "\n\n" if line else "") + body, notes, used
