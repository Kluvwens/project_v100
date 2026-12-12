"""MiniMax H3 (Pika H3 Flex) video prompt enhancer: a short idea, plus the start / end image, -> H3's structured prompt.

/video's and /video_ref's `magic_prompt` option (node H3MagicPrompt). Same abliterated Qwen3-VL-8B and per-job llama-server as the
Ideogram enhancer (prompt_enhancer.py). system_prompts/h3_guide.txt is written from Pika's prompt-guidance.md and
MiniMax's base guide. LightX2V's rewriter LoRA for the same model was tested 2026-12-12 and lost: it dropped body and
species words (VIDEO-ENHANCER.md, setup/h3-enhancer-bench.py).

The output is H3's three fields. The line that says where the start / end image sits in the clip is not left to the
model: graphs.h3_align builds it and passes it as `align`, with LAST_SHOT where the number of the final shot goes.

/video_ref (enhance_ref) needs H3's six reference fields. The model only fills in a JSON form (who is in which picture,
what happens; system_prompts/h3_guide_ref.txt); the labels, what is kept and what the sounds are for are written by code.

A video job never fails because of the enhancer: every try is checked, the first clean one wins, otherwise the one
with the fewest problems, and with no usable try at all the user's own prompt goes through.
"""
import json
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
SYSTEM_REF = _read("h3_guide_ref.txt")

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
                         r"(?!(?:the|an?|in|of|my|his|her|this|that|same|own|art|visual|drawing)\b)\w+ style)\b", re.I)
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
timelapse picture pictures image images photo reference references ref first second third fourth fifth character characters subject
create use using used track background simple animation voice confidently friends two""".split())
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
    """The next try names what the best try lost or wrongly kept."""
    note = ""
    for w in best[1] if best else []:
        if w.startswith("words missing: "):
            note += "\nMUST APPEAR: the last draft dropped these words of the user idea, use them: %s." % w.split(": ", 1)[1]
        elif w.startswith("backgrounds mixed: "):
            note += ("\nLEAVE OUT: the last draft kept the backgrounds of single pictures (%s). Put everyone together in one new "
                     "place from the first second." % w.split(": ", 1)[1])
    if not note:
        return user
    return user + note if isinstance(user, str) else user[:-1] + [{"type": "text", "text": user[-1]["text"] + note}]


def _best_of(chat, system, user, schema, seed, build, check):
    """Up to TRIES replies: the first without problems, else the one with the fewest. -> ((fields, problems) or None, notes)"""
    best, notes = None, []
    for attempt in range(TRIES):
        try:
            got = build(chat(system, again(user, best), schema, seed + 1000 * attempt))
        except (ValueError, KeyError, TypeError) as e:  # a cut-off reply is a ValueError too
            notes.append(str(e)[:200])
            continue
        why = check(got)
        if best is None or weight(why) < weight(best[1]):
            best = (got, why)
        if not why:
            break
        notes.append("; ".join(why))
    return best, notes


def enhance(chat, prompt, seed, seconds, width, height, first=None, last=None, align=""):
    """chat(system, user_content, schema, seed) -> reply text. first / last: [1, H, W, 3] pictures or None.
    Returns (prompt for H3, retry reasons, True when the model's text is used)."""
    ratio = "16:9" if width >= height else "9:16"
    user = request(prompt, seconds, ratio, first, last)
    pictures = first is not None or last is not None
    best, notes = _best_of(chat, SYSTEM, user, None, seed, lambda out: repair(prompt, parse(out), pictures),
                           lambda got: problems(prompt, got, seconds, first is not None, last is not None))
    if best is None:
        body, used = prompt, False
        shots = 1
    else:
        body, used = "\n\n".join("%s: %s" % (k, best[0][k]) for k in FIELDS), True
        shots = max(int(m.group(1)) for m in TIME.finditer(best[0][FIELDS[0]]))
    line = align.replace(LAST_SHOT, "[Shot %d]" % shots).strip()
    return (line + "\n\n" if line else "") + body, notes, used


# --- /video_ref ---------------------------------------------------------------------------------------------------

ROLES = ("character", "place", "object", "style", "pose")
VOICE_ASKED = r"\b(voice|timbre|accent|speak\w*|says?|saying|talk\w*|narrat\w*|lip[- ]?sync\w*)\b"
EFFECT_ASKED = r"\b(sound effects?|sfx|noise)\b"


def ref_schema(n):
    text = {"type": "string"}
    subject = {"pictures": {"type": "array", "minItems": 1, "maxItems": n, "items": {"type": "integer", "enum": list(range(1, n + 1))}},
               "role": {"enum": list(ROLES)}, "who": text, "look": text, "changed": text, "background": text}
    form = {"subjects": {"type": "array", "minItems": 1, "maxItems": 2 * n + 2, "items": {
                "type": "object", "additionalProperties": False, "required": list(subject), "properties": subject}},
            "summary": text, "place": text, "detailed_description": text, "overall_soundscape": text, "non_diegetic_music": text}
    return {"type": "object", "additionalProperties": False, "required": list(form), "properties": form}


def sound_roles(prompt, sounds):
    """What each attached sound is for: "voice", "effect" or "music". The model can't hear them. In the bot's jobs they
    are nearly always music, so that is the default; the words around a sound's own tag count most."""
    out = []
    for i in range(1, sounds + 1):
        tag = re.search(r".{0,50}<Audio %d>.{0,50}" % i, prompt, re.S)
        near = tag.group(0) if tag else prompt if sounds == 1 else ""
        music = re.search(MUSIC_ASKED, near, re.I)
        out.append("voice" if re.search(VOICE_ASKED, near, re.I) and not music else
                   "effect" if re.search(EFFECT_ASKED, near, re.I) and not music else "music")
    return out


def ref_request(prompt, seconds, ratio, pictures, roles):
    lines = ["Duration: %d seconds. Shape: %s. Pictures: %d." % (seconds, ratio, len(pictures)), "User idea: %s" % prompt.strip()]
    lines += hints(prompt)
    for i, role in enumerate(roles, 1):
        lines.append({"music": "SOUND: the user attached music, <Audio %d>. It plays from start to end and the movement follows its "
                               "beat. You can't hear it, so don't describe it.",
                      "voice": "SOUND: the user attached a voice, <Audio %d>; the speaker sounds like it. You can't hear it.",
                      "effect": "SOUND: the user attached a sound effect, <Audio %d>; say when it is heard."}[role] % i)
    if len(pictures) > 1:
        lines.append("PLACE: everyone is in the same place from the start. Characters leave the background of their own picture behind.")
    lines.append("LENGTH: detailed_description has 120 to 200 words.")
    lines.append("LABELS: in summary and detailed_description write <Subject 1> every time, not \"the girl\" or \"the man\".")
    content = []
    for i, im in enumerate(pictures, 1):
        content += [{"type": "text", "text": "Picture %d:\n" % i}, {"type": "image_url", "image_url": {"url": pe.data_url(im)}}]
    return content + [{"type": "text", "text": "\n" + "\n".join(lines)}]


def stray(prompt, place, subjects, body):
    """Background words of a character's own picture that slipped into a scene made from several pictures ("stands on a
    mossy cliff" while the other one is in a street). Not when the prompt, the chosen place or a place picture has them."""
    if len({p for s in subjects for p in s["pictures"]}) < 2:
        return []
    wanted = " ".join([prompt] + [s["who"] + " " + s["look"] for s in subjects if s["role"] == "place"]).lower()
    out = []
    for s in subjects:
        own = [(w, stem) for w, stem in words(s["background"]) if w not in ("plain", "white", "empty", "none", "blank", "simple")]
        if s["role"] in ("place", "style") or any(re.search(r"\b" + re.escape(stem), wanted) for _, stem in own):
            continue
        out += [w for w, stem in own if w not in out and re.search(r"\b" + re.escape(stem), body.lower())
                and not re.search(r"\b" + re.escape(stem), s["look"].lower())]
    return out


def ref_parse(prompt, out, n):
    """The filled-in form, with its description repaired like /video's."""
    form = json.loads(out)
    subjects = form["subjects"]
    for s in subjects:
        s["pictures"] = sorted(set(s["pictures"]))
        for k in ("who", "look", "changed", "background"):
            s[k] = re.sub(r"\.\s+(\w)", lambda m: ", " + m.group(1).lower(), " ".join(s[k].split())).strip(" .,;")
        if s["role"] == "character":  # where it stands in the picture isn't part of its look
            s["look"] = re.sub(r"[,;]?\s*\b(?:standing|sitting|posing|set) (?:in|on|at|against|by|beside|near)\b[^,;]*", "", s["look"]).strip(" .,;")
        if not s["who"] or not s["look"]:
            raise ValueError("a subject without a description")
    got = {FIELDS[0]: form["detailed_description"], FIELDS[1]: form["overall_soundscape"], FIELDS[2]: form["non_diegetic_music"]}
    got = {k: " ".join(v.split()) or "N/A" for k, v in got.items()}
    if any(pe.LEAK.search(x) for x in pe._strings(form)):
        raise ValueError("JSON leaked into a string value")
    if len(got[FIELDS[0]].split()) < 25:
        raise ValueError("no description")

    def label(m):  # a picture named in the text means what it shows
        hit = [i for i, s in enumerate(subjects, 1) if int(m.group(1)) in s["pictures"]]
        return "<Subject %d>" % hit[0] if hit else m.group(0)

    def labels(text):
        text = re.sub(r"(?<!<)\b([Ss]ubject|[Pp]icture) (\d)\b(?!>)", lambda m: "<%s %s>" % (m.group(1).title(), m.group(2)), text)
        text = re.sub(r"<Picture (\d)>", label, text)
        for i, s in enumerate(subjects, 1):  # "the grey wolf girl" -> its label, or H3 can't tell it is the one in the picture
            me, who = "<Subject %d>" % i, re.sub(r"^(the|an?)\s+", "", s["who"], flags=re.I)
            if s["role"] in ("character", "object", "place") and sum(who.lower() in x["who"].lower() for x in subjects) == 1:
                text = re.sub(r"\b(?:the|an?)\s+%s\b" % re.escape(who), me, text, flags=re.I)
                text = re.sub(r"%s, %s, |%s(?:, | )\(?%s\)?" % (me, me, me, me), lambda m: me + " " * m.group(0).endswith(" "), text)
        return text
    body = labels(got[FIELDS[0]])
    for i, s in enumerate(subjects, 1):  # a place is easily described without its label
        if s["role"] == "place" and "<Subject %d>" % i not in body:
            body = re.sub(r"^(?:\[Shot 1\]\s*)?", "[Shot 1] The scene is set in <Subject %d>. " % i, body, count=1)
    got[FIELDS[0]] = body if re.match(r"\[Shot 1\]", body) else "[Shot 1] " + body
    got = repair(prompt, got, False)
    people = [i for i, s in enumerate(subjects, 1) if s["role"] == "character"]
    if len(people) == 1:  # "(S1) says" on its own: the only character speaks
        got[FIELDS[0]] = re.sub(r"(?<=[.!?\]] )\(S1\) (?=\w)", "<Subject %d> (S1) " % people[0], got[FIELDS[0]])
    got["summary"] = re.sub(r"^\[[^\]]*\]\s*", "", labels(" ".join(form["summary"].split())))
    got["subjects"] = subjects
    bad = [x for x in re.findall(r"<Subject (\d+)>", got[FIELDS[0]] + got["summary"]) if not 1 <= int(x) <= len(subjects)]
    if bad:
        raise ValueError("labels that don't exist: %s" % bad)
    for i, s in enumerate(subjects, 1):  # "<Subject 1>, the fox knight, rides": worse than no rewrite
        if s["role"] == "style" and "<Subject %d>" % i in got[FIELDS[0]]:
            raise ValueError("a style picture taken for a character")
    got["stray"] = stray(prompt, form["place"], subjects, got[FIELDS[0]])
    return got


def ref_problems(prompt, got, seconds, n):
    text = {k: got[k] for k in FIELDS}
    text["subjects"] = " ".join("%s %s %s" % (s["who"], s["look"], s["changed"]) for s in got["subjects"])  # count as said
    why = problems(prompt, text, seconds, first=True)
    unused = [i for i in range(1, n + 1) if not any(i in s["pictures"] for s in got["subjects"])]
    if unused:
        why.append("pictures without a role: %s" % unused)
    for i, s in enumerate(got["subjects"], 1):
        if s["role"] != "style" and "<Subject %d>" % i not in got[FIELDS[0]]:
            why.append("<Subject %d> is not used" % i)
    if got["stray"]:
        why.append("backgrounds mixed: " + ", ".join(got["stray"]))
    return why


def _and(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def ref_assemble(prompt, got, roles):
    """H3's six fields. Labels, retention markers and the sounds' jobs follow MiniMax's reference guide."""
    subjects, body = got["subjects"], got[FIELDS[0]]
    style = style_words(prompt)
    shots = re.split(r"(?=\[Shot \d+\])", body)
    define, keep, kinds = [], [], ["reference generation"]
    for i, s in enumerate(subjects, 1):
        me, pics = "<Subject %d>" % i, _and(["<Picture %d>" % p for p in s["pictures"]])
        seen = re.findall(r"\[Shot \d+\]", " ".join(x[:9] for x in shots if me in x))
        where = " (appears in %s)" % ", ".join(seen) if seen else ""
        if s["role"] == "style":
            define.append("%s is the visual style of %s: %s. The people and layout of the picture are not used." % (me, pics, s["look"]))
            keep.append("%s: attribute_transfer - apply its rendering, shading and colors to the whole video." % me)
        elif s["role"] == "pose":
            define.append("%s is the pose or movement in %s: %s. The figure in the picture is not used." % (me, pics, s["look"]))
            keep.append("%s%s: attribute_transfer - apply only the pose or movement." % (me, where))
        else:
            views = " The pictures are views of the same one; it appears once in the video." if len(s["pictures"]) > 1 else ""
            define.append("%s is %s in %s: %s.%s" % (me, s["who"], pics, s["look"], views))
            what = {"character": "the face, body, colors, markings and clothes", "place": "the layout, objects and light",
                    "object": "the shape, colors and details"}[s["role"]]
            changed = "" if s["changed"].lower() in ("", "nothing", "none", "n/a", "no change", "no changes") else s["changed"]
            if style:
                changed = "; ".join(x for x in (changed, "rendered as %s" % style) if x)
            keep.append("%s%s: %s" % (me, where, "partially_preserved - %s are retained, except: %s." % (what, changed) if changed else
                                      "fully_preserved - %s are retained." % what))
    speaker = next((i for i, s in enumerate(subjects, 1) if s["role"] == "character"), 1)
    sound, music = got[FIELDS[1]], got[FIELDS[2]]
    for i, role in enumerate(roles, 1):
        me = "<Audio %d>" % i
        if role == "voice":
            if me not in body:
                body = re.sub(r"\(S1\) (says|speaks|asks|whispers|shouts)\b", r"(S1) \1 with the voice of %s" % me, body, count=1)
            define.append("%s is the voice-timbre reference for <Subject %d> (S1)." % (me, speaker))
            keep.append("%s: reference - the voice follows its timbre and delivery, without copying the recording." % me)
            kinds.append("audio reference")
        elif role == "effect":
            define.append("%s is a recorded sound effect." % me)
            keep.append("%s: partially_copy - reused at the matching moment, mixed with the scene's other sounds." % me)
            kinds.append("audio reuse")
        else:
            define.append("%s is the music of the video." % me)
            keep.append("%s: partially_copy - reused as the music from start to end, with the scene's own sounds added." % me)
            kinds.append("audio reuse")
    tunes = ["<Audio %d>" % i for i, role in enumerate(roles, 1) if role == "music"]
    if tunes:
        music = "%s %s directly reused as the music from the first to the last frame. No other music." % (
            _and(tunes), "is" if len(tunes) == 1 else "are")
    look = next(("<Subject %d>" % i for i, s in enumerate(subjects, 1) if s["role"] == "style"), None)
    first = "<Picture %d>" % subjects[speaker - 1]["pictures"][0]
    opening = "" if style else "The video uses the visual style of %s.\n" % look if look else "The video keeps the visual style of %s.\n" % first
    return "\n\n".join(["subject_definitions:\n" + "\n".join(define),
                        "summary:\n[%s] %s" % (" + ".join(dict.fromkeys(kinds)), got["summary"]),
                        "retention_analysis:\n" + "\n".join(keep),
                        "detailed_description:\n" + opening + body,
                        "overall_soundscape:\n" + sound,
                        "non_diegetic_music:\n" + music])


def enhance_ref(chat, prompt, seed, seconds, width, height, pictures, sounds=0):
    """enhance() for /video_ref: pictures [1, H, W, 3] in H3's order (<Picture 1>...), sounds = how many <Audio N>."""
    roles, n = sound_roles(prompt, sounds), len(pictures)
    user = ref_request(prompt, seconds, "16:9" if width >= height else "9:16", pictures, roles)
    best, notes = _best_of(chat, SYSTEM_REF, user, ref_schema(n), seed, lambda out: ref_parse(prompt, out, n),
                           lambda got: ref_problems(prompt, got, seconds, n))
    if best is None:
        return prompt, notes, False
    return ref_assemble(prompt, best[0], roles), notes, True
