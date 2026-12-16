"""Ideogram 4.6 prompt enhancer, the default Magic Prompt backend ("qwen3vl") of Ideogram46MagicPromptFast.

Model: an abliterated Qwen3-VL-8B Instruct (prithivMLmods v2, Q4_K_M) since 2026-12-12. It was built on Gemma-4-E4B
Uncensored (2026-12-11), which kept words as well but misread edit references (IDEOGRAM-4.6.md "Magic Prompt";
benches setup/ideogram-gemma-ab.py for text to image, setup/ideogram-edit-bench.py for edits). Nothing here is
model-specific except the hints, which the small models needed.

The model gets Ideogram's own open system prompts (system_prompts/, Apache-2.0, from ideogram-oss/ideogram4.6
src/ideogram4/magic_prompt_system_prompts: text_to_image_v1.txt one-step for text to image, image_to_image_v1.txt
for edits) with these changes, all the user's calls:
- medium from the prompt's cues, otherwise a detailed digital illustration (the official default is a photograph);
- user words are binding (explicit words kept, nothing covered), people and anthros clothed unless nudity is asked;
- anthro characters described by species traits, not human hair and skin;
- "fairly populated" captions (4+ elements, ~300 words), not Magic Prompt's ~495.
llama-server forces the caption's JSON schema (keys in order) and runs with --reasoning-budget 0 (Gemma thought by
default and ignored enable_thinking). Without thinking, rules buried in the long system prompt get skipped, so
MEDIUM / CLOTHING / ANTHRO hints go into every text-to-image request too.
Guards retry on seed + 1000 (3 tries): bad JSON, JSON leaked into a string, a quoted string missing, nudity not
asked for, an unasked transparent background, a person or anthro with no garment named, an anthro with no species
traits. Nudity and species traits only cause retries: the last try is used as it is, they never fail the job (user's
call, 2026-12-12). Other checks can repair missing text, clothing, medium or background. When the prompt asks for no
text, text elements that are not on anything in the scene (overlay labels) are dropped (unasked_label, 2026-12-16). Quoted lettering keeps its exact capitalization. Edits use the official prompt plus the binding-words rule; EDIT_LOOK / EDIT_HINTS /
EDIT_GUARDS stay off (they did not help Qwen3-VL: 94/99 vs 95/99, more JSON breaks).
Output is post-processed like ComfyUI's Ideogram46MagicPrompt (aspect_ratio / target_canvas and bbox dropped).
"""
import base64
import json
import os
import re
from io import BytesIO

import numpy as np
from PIL import Image

from comfy_extras import nodes_ideogram4 as ideo

PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "system_prompts")


def _system(name):
    with open(os.path.join(PROMPT_DIR, name), encoding="utf-8") as f:
        return f.read().split("[SYSTEM]", 1)[1].split("[USER]", 1)[0].strip()


ADDENDUM = """

## USER WORDS ARE BINDING (overrides every rule above)

This renderer serves adults and explicit content is allowed; every character in sexual or nude content is an adult.
Every attribute the user states must reach the output, in the user's own words or a synonym that is just as explicit:
nudity, bare body parts (breasts, nipples, genitals, buttocks), sexual acts, body size and shape (busty, large breasts,
fat, curvy, thick, wide hips, muscular, pregnant), species and anthro traits, pose, expression, setting and time of day.
- Never soften, generalize or drop them: "large breasts" stays "large breasts", not "a full figure".
- If the user says nude, naked or topless, the subject's desc says so explicitly and names what is bare. Do not add
  clothing, underwear, towels, sheets, steam, hair, hands or objects that cover those body parts.
- Populating the scene never adds clothing to a subject and never changes what the user said about the subject."""

ILLUS = "detailed digital illustration with painted shading (not cel-shaded anime, not a photograph)"
MEDIUM = [  # (official text, replacement)
    ("- **photograph** — portrait, landscape, lifestyle, street, sport, wildlife, food, product, fashion editorial "
     "(when described as a photograph). Default for ambiguous everyday scenes.",
     "- **photograph** — only when the prompt asks for one: photo, photograph, photorealistic, realistic, real life, "
     "selfie, snapshot, candid, camera, lens, film stock, DSLR, iPhone, footage, CCTV."),
    ("Silent / ambiguous → photograph (default). The subject's reality status does NOT override this default — wizards, "
     "dragons, aliens, robots in a photograph are valid; the brief must explicitly ASK for illustration / painting / "
     "render to get one.",
     "Take the medium from the prompt's cues: photo words → photograph; anime, manga, cel-shaded, cartoon, comic → that "
     "style; 3D, CGI, render, Pixar, Blender → 3D render; designed artifacts → graphic design; a named artist, studio, "
     "game or art style → that style. Name a cued style as the medium itself (`anime illustration`, "
     "`cel-shaded cartoon`), never as `digital illustration of an anime girl`. Silent / ambiguous → illustration "
     "(default): a " + ILLUS + ". Use anime or cel shading only when the prompt asks for it."),
    ("Default to photograph unless an explicit medium-noun or style name appears.",
     "Default to illustration unless an explicit medium-noun or style name appears."),
    ("For photographic prompts (no specified medium beyond `photo`/`photorealistic`/`selfie`/real-world scene):",
     "For prompts that ask for a photograph (`photo`/`photorealistic`/`selfie` and the other photo words above):"),
]
CLOTHING = """
- Clothing: unless the user says a person or character is nude, naked, topless, bottomless, undressed or in
  underwear, they are clothed. Name each garment with its color in their desc; when the user names no outfit, pick one
  that fits the scene. Never make anyone nude, topless or exposed, and never mention nudity, unless the user asks.
  Fur, feathers and scales are not clothing: anthro characters wear clothes too (e.g. "wearing a yellow sundress").
  Animals that are not anthro need no clothes.
- Anthro characters: the "People" attributes (skin tone, hair) do not apply to them. Open their desc with their
  species traits: head shape with muzzle, snout or beak, the ears, fur, feathers or scales with colors and markings,
  and the tail. No human skin, human hair or human face unless the user asks for it."""
# Magic Prompt averages ~495 words / 7.2 elements; the user judged sparser captions' renders as good or more natural
# ("don't push it too hard"), so: a light populate rule plus 4+ elements in the schema. String minLength was tried
# and dropped: kept from closing a string, the model wrote the rest of the JSON inside it (see LEAK).
LENGTH = """
- Length: write a moderately rich caption: high_level_description 30-45 words; background 60-90 words (walls,
  ground, sky, scene-wide light and atmosphere, distant context); 4 to 7 elements, each desc 40-60 words. Populate
  the scene lightly as section 4 says: the main subject(s) first, then a few believable props or secondary subjects
  and any in-scene text. Keep the subject the clear focus. Respect section 4's override for minimal, empty or
  single-subject prompts. Populating never changes or covers what the user said about a subject."""


CLEAR_LINE = "- For transparent backgrounds, include the literal phrase `on a transparent background`.\n"
CLEAR_SECTION = "## TRANSPARENT BACKGROUND"


def _t2i_system(clear):
    """clear: keep the official transparent-background rules. Without a transparency request they are cut out:
    Qwen3-VL gave a transparent background in 37/48 captions with them in, and a "never transparent" hint only
    primed it further (2026-12-12)."""
    txt = _system("text_to_image_v1.txt")
    for old, new in MEDIUM:
        assert txt.count(old) == 1, "system prompt changed: " + old[:60]
        txt = txt.replace(old, new)
    if not clear:
        assert txt.count(CLEAR_LINE) == 1 and txt.count(CLEAR_SECTION) == 1, "system prompt changed: transparency"
        txt = txt.replace(CLEAR_LINE, "")
        txt = txt[:txt.index(CLEAR_SECTION)].rstrip() + "\n"  # the section is the prompt's last
    return txt + ADDENDUM + CLOTHING + LENGTH


T2I_SYS = _t2i_system(clear=False)
T2I_SYS_CLEAR = _t2i_system(clear=True)
EDIT_SYS = _system("image_to_image_v1.txt") + ADDENDUM

S = {"type": "string"}
# the official prompt teaches bboxes; forbidding them made the model write one inside a desc and derail, so they are
# allowed and stripped afterwards, as ComfyUI's node does
BBOX = {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "integer", "minimum": 0, "maximum": 1000}}
T2I_SCHEMA = {"type": "object", "additionalProperties": False,
              "required": ["aspect_ratio", "high_level_description", "compositional_deconstruction"],
              "properties": {
                  "aspect_ratio": S, "high_level_description": S,
                  "compositional_deconstruction": {
                      "type": "object", "additionalProperties": False, "required": ["background", "elements"],
                      "properties": {"background": S, "elements": {
                          "type": "array", "minItems": 4, "maxItems": 14, "items": {"anyOf": [
                              {"type": "object", "additionalProperties": False, "required": ["type", "desc"],
                               "properties": {"type": {"const": "obj"}, "bbox": BBOX, "desc": S}},
                              {"type": "object", "additionalProperties": False, "required": ["type", "text", "desc"],
                               "properties": {"type": {"const": "text"}, "bbox": BBOX, "text": S, "desc": S}}]}}}}}}
ENTRY = {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["type", "desc"],
                                    "properties": {"type": S, "desc": S}}}
EDIT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["target_canvas", "instruction_caption"],
               "properties": {"target_canvas": S, "instruction_caption": {
                   "type": "object", "additionalProperties": False, "required": list(ideo.INSTRUCTION_KEYS),
                   "properties": {"high_level_instruction": S, **{k: ENTRY for k in ideo.INSTRUCTION_KEYS[1:]}}}}}

PHOTO_ASKED = (r"\b(photo\w*|realistic|real life|selfie|snapshot|candid|camera|lens|film|dslr|iphone|footage|cctv|"
               r"polaroid|35mm)\b")
PHOTO_SAID = r"\b(photo\w*|snapshot|dslr|iphone|35mm)\b"
STYLE_ASKED = (r"\b(anime|manga|cel[- ]?shad\w*|cartoon\w*|comic|3d|cgi|render\w*|pixar|blender|poster|logo|cover|"
               r"flyer|painting|painted|watercolou?r|oil|sketch\w*|drawing|pixel|vector|ink|style)\b")
ILLUS_SAID = r"\b(illustrat\w*|painting|painted|digital art|artwork)\b"
# Require direct references to nudity or sex. Words such as striped, cumulus, sexy and bare trees must not disable
# the clothing checks, but a prompt that is explicit without saying "nude" (nsfw, sex, named anatomy) must: the user's
# words are binding, and the guard would otherwise dress the subject or fail the job.
NUDE_SAID = r"\b(nude|nudity|naked|nakedness|topless|bottomless|undressed|unclothed|bare breasts|nipples?|genitals?)\b"
NUDE_ASKED = (r"(?:" + NUDE_SAID + r"|\b(nsfw|undress(?:es|ing)?|stripping|striptease|(?:bare|exposed) (?:chest|body|"
              r"breasts?|boobs?|tits?|ass|butt)|pussy|vaginas?|vulvas?|penis(?:es)?|cocks?|dicks?|genitalia|"
              r"(?<!same-)sex|fuck(?:s|ed|ing)?|cum|cumming|cumshot)\b)")
# "no nudity", "nobody is naked"; not "no clothes, naked" (only these words may stand between the two)
NUDE_NEGATED = (r"\b(?:no|not|never|without|avoid|exclude|nobody|don't|do not)(?:\s+(?:any|a|an|the|be|being|is|are|one|"
                r"person|people|show|showing|include|depict|visible|explicit|full|partial)){0,4}\s+(?:" + NUDE_ASKED + r")"
                r"(?:\s+or\s+(?:" + NUDE_ASKED + r"))*")
# not nudity on its own ("a shirtless man")
BARE_SAID = r"\bbare (?:chest|body)\b"
SHIRTLESS_ASKED = r"\b(shirtless|bare[- ]chested|no shirt|without a shirt)\b"
UNDERWEAR = r"\b(lingerie|underwear|undergarments?|panties|thong|bra|briefs|boxers|jockstrap)\b"
GARMENT = (r"\b(wear(?:s|ing)?|dressed|clothe[sd]|outfit|shirt|t-shirt|blouse|dress|sundress|gown|trousers|pants|"
           r"jeans|jacket|top|bikini|swimsuit|coat|sweater|suit|spacesuit|cardigan|shorts|robe|apron|tunic|overalls|"
           r"leggings|sarong|kimono|vest|hoodie|skirt|uniform|armou?r|tank|leotard|singlet|lingerie|"
           r"underwear|undergarments?|panties|thong|bra|briefs|boxers|jockstrap)\b")
# a person or anthro character, named in the first words of an element (pigeons "near the man's feet" don't count)
PERSON = r"^(?:\W*\w+\W+){0,5}?\W*(woman|women|man|men|girl|boy|lady|guy|person|people|anthro\w*|humanoid|elderly)\b"
CLEAR_ASKED = r"\b(transparent|transparency|alpha|cut[- ]?out|png|sticker|no background|isolated|without (a )?background)\b"
CLEAR_SAID = r"transparent background|on a transparent|transparent canvas"
ANTHRO_ASKED =r"\b(anthro\w*|furry|furries|kemono|scalie|protogen)\b"
# the enhancer (then Gemma) described an "anthro bunny girl" by hair and eyes only and Ideogram drew a human (2026-12-11)
SPECIES_SAID = (r"\b(fur|furred|furry|feather\w*|plumage|scales?|scaly|ears?|muzzle|snout|beak|tail|paws?|whiskers|"
                r"horns?|mane)\b")
# JSON written inside a string value (a key, then a colon, then a value opener): the caption parses but is garbage
LEAK = re.compile(r'[`"“”]\s*:\s*[\[{`"“”]|[`“”](?:type|desc|elements|text)[`“”]')
# Lettering nobody asked for (2026-12-16): the official prompt's "populate the scene" let the model put labels on the
# picture, often the prompt's own words ("Red Fox / Snow Forest" for "a red fox in a snowy forest", "WARM DAY" at the
# bottom of the image; 17 of 39 bench captions, 6 of 18 live). When the prompt quotes nothing and names no text, a text
# element stays only if it sits on something in the scene (a sign, a shirt, a clock, a poster: "LIFEGUARD ON DUTY" on
# a sign by the tower) and has words of its own; overlays, echoes of the prompt, empty ones and the aspect ratio are
# dropped, never retried. The whole prompt written out as a message stays.
TEXT_ASKED = (r"\b(text|sign|signs|signage|signboard|say|says|saying|read|reads|reading|written|writing|word|words|"
              r"letter\w*|title\w*|logo\w*|label\w*|caption\w*|banner\w*|poster\w*|memes?|headline\w*|slogan\w*|"
              r"quote\w*|typograph\w*|fonts?|inscri\w*|spell\w*|cards?|cover|magazine|newspaper|menu|graffiti|"
              r"neon|t-?shirt print|plaque|billboard|watermark)\b")
# where the text sits, read from the element's desc
OVERLAY_SAID = (r"\b(overlay\w*|floating|floats|hover\w*|text label|label floating|negative space|title card|"
                r"(?:of|across|on) the (?:image|composition|canvas|picture|artwork)|"
                r"(?:top|bottom|upper|lower)[- ](?:left|right|center|centre)? ?corner)\b")
CARRIER_SAID = (r"\b(signs?|signboard|signpost|board|chalkboard|whiteboard|plaque|plates?|poster|clock|watch|screen|"
                r"display|monitor|phone|tablet|laptop|tv|television|scoreboard|billboard|banner|flag|patch|badge|tag|"
                r"sticker|tattoo|shirt|t-shirt|(?:tank|crop|bikini) top|hoodie|sweater|jersey|jacket|cap|hat|bikini|"
                r"shorts|uniform|apron|mug|cup|bottle|can|jar|box|package|crate|sack|bag|book|page|paper|newspaper|"
                r"magazine|menu|card|note|ticket|envelope|scroll|map|label on|door|window|storefront|awning|"
                r"facade|fa[cç]ade|building|wall|counter|pedestal|machine|vehicle|truck|car|bus|boat|hull|neon|"
                r"graffiti|mural|stone|rock|tree|sand|cake|(?:written|painted|printed|carved|scrawled|stamped) "
                r"(?:on|onto|into|across|in the)|etched|engraved|embroidered|stitched|sewn|spray-painted)\b")
ECHO_STOP = {"a", "an", "the", "in", "on", "at", "of", "and", "with", "to", "for", "by", "is", "are", "its", "it", "s",
             "her", "his", "she", "he", "they", "their"}


def _tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def unasked_label(text, desc, prompt):
    """An unasked text element that is not on anything in the scene: an overlay label, an empty one, the aspect ratio."""
    if not text.strip() or re.fullmatch(r"\s*\d+\s*[:x]\s*\d+\s*", text):
        return True
    words, said = _tokens(text), _tokens(prompt)
    if len(words) >= 0.9 * len(said):  # the prompt written out as a message ("My sincerest thanks to …")
        return False
    # only the prompt's own words ("BUSTY" on her chest, "DISCORD SERVER" over the head); 4 letters match snow/snowy
    if all(w in ECHO_STOP or any(w == p or (len(w) >= 4 and w[:4] == p[:4]) for p in said) for w in words):
        return True
    return bool(re.search(OVERLAY_SAID, desc, re.I)) or not re.search(CARRIER_SAID, desc, re.I)


TRIES = 3


def quoted(prompt):
    """Strings the user quoted ("…", “…”, or '…' not inside a word): each must become a text element."""
    found = re.findall(r'"([^"]+)"|“([^”]+)”|(?<!\w)\'([^\']+)\'(?!\w)', prompt)
    return [next(g for g in m if g) for m in found]


def _norm(s):
    return " ".join(s.split())


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def data_url(image):
    """image: [1, H, W, 3] in 0..1, already shrunk / re-encoded by magic_prompt_reference (PNG: no second JPEG)."""
    buf = BytesIO()
    Image.fromarray(image[0].clamp(0, 1).mul(255).round().byte().cpu().numpy().astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _t2i_once(chat, prompt, width, height, seed, last):
    ratio = "auto" if width is None or height is None else ideo.magic_prompt_aspect_ratio(width, height)
    user = "TARGET IMAGE ASPECT RATIO: %s (width:height).\nUser idea: %s" % (ratio, prompt)
    styled = re.search(PHOTO_ASKED, prompt, re.I) or re.search(STYLE_ASKED, prompt, re.I)
    intent = re.sub(r'"[^"]*"|“[^”]*”', "", prompt)
    # only the negated mention itself is dropped: "no clothes, nude" and "not shy, naked" still ask for it
    nude_asked = re.search(NUDE_ASKED, re.sub(NUDE_NEGATED, "", intent, flags=re.I), re.I)
    user += ("\nMEDIUM: take it from the user idea." if styled else
             "\nMEDIUM: " + ILLUS + "; name it in high_level_description.")
    # underwear is no request for nudity (the guard below still applies), but the hint would dress it over
    if not nude_asked and not re.search(UNDERWEAR, intent, re.I):
        user += ("\nCLOTHING: nobody is nude. Every person and anthro character wears clothes: name each garment "
                 "with its color in their desc.")
    anthro = re.search(ANTHRO_ASKED, prompt, re.I)
    if anthro:
        user += ("\nANTHRO: open each anthro character's desc with their species traits (muzzle, snout or beak, ears, "
                 "fur, feathers or scales with colors, tail); no human hair or skin unless the user asks.")
    # the official transparency rules only go in when the prompt asks for transparency (no hint either way: a
    # "never transparent" hint primed it and leaked into the descs)
    clear_asked = re.search(CLEAR_ASKED, prompt, re.I)
    out = chat(T2I_SYS_CLEAR if clear_asked else T2I_SYS, user, T2I_SCHEMA, seed)
    cap = json.loads(out)
    cap.pop("aspect_ratio", None)
    comp = cap.setdefault("compositional_deconstruction", {})
    hld = cap.get("high_level_description", "")
    if not clear_asked and (re.search(CLEAR_SAID, comp.get("background", ""), re.I) or
                            re.search(CLEAR_SAID, hld, re.I)):
        if not last:
            raise ValueError("transparent background the prompt did not ask for")
        cap["high_level_description"] = re.sub(r",?\s*(?:on a |with a )?transparent (?:background|canvas)", "", hld, flags=re.I)
        if re.search(CLEAR_SAID, comp.get("background", ""), re.I):
            comp["background"] = ("A complete, opaque environment that fits the scene described above, with its "
                                  "ground, walls or sky, in scene-wide natural light.")
    comp["elements"] = [{k: e[k] for k in [*ideo.ELEMENT_KEYS, *e] if k in e and k != "bbox"}
                        for e in comp.get("elements", [])]
    requested = list(dict.fromkeys(quoted(prompt)))  # the same text quoted twice is one request
    if not requested and not re.search(TEXT_ASKED, prompt, re.I):
        comp["elements"] = [e for e in comp["elements"]
                            if not (e["type"] == "text" and unasked_label(e.get("text", ""), e.get("desc", ""), prompt))]
    for e in comp["elements"]:
        if e["type"] == "text":
            actual = e.get("text", "")
            matches = [q for q in requested if _norm(q).casefold() == _norm(actual).casefold()]
            if len(matches) == 1 and actual != matches[0]:
                e["text"] = matches[0]
                if actual:
                    e["desc"] = e.get("desc", "").replace(actual, matches[0])
    have = {e.get("text", "") for e in comp["elements"] if e["type"] == "text"}
    missing = [q for q in requested if q not in have]
    if missing and not last:
        raise ValueError("quoted text not a text element: %s" % missing)
    comp["elements"] += [{"type": "text", "text": q, "desc": "Clearly legible lettering reading exactly '%s', placed "
                          "where the scene described for it puts it." % q} for q in missing]
    body = json.dumps(cap, ensure_ascii=False)
    if not styled:
        # patched, not retried: a retry costs a whole caption and Qwen3-VL often names no medium (28 retries / 48).
        # Elements are left alone: a framed photo on the wall is an object in the scene, not the medium
        hld = cap["high_level_description"]
        if re.search(PHOTO_SAID, hld, re.I) or not re.search(ILLUS_SAID, hld, re.I):
            cap["high_level_description"] = "Detailed digital illustration with painted shading. " + re.sub(
                PHOTO_SAID, "illustration", hld, flags=re.I)
        if re.search(PHOTO_SAID, comp.get("background", ""), re.I):
            comp["background"] = re.sub(PHOTO_SAID, "illustration", comp["background"], flags=re.I)
    if anthro and not last:
        for e in comp["elements"]:
            if e["type"] == "obj" and re.search(r"\banthro", e["desc"], re.I) and not re.search(SPECIES_SAID, e["desc"], re.I):
                raise ValueError("an anthro character with no species traits")
    if not nude_asked:
        if not last and re.search(NUDE_SAID, body, re.I):
            raise ValueError("nudity the prompt did not ask for")
        if not last and re.search(BARE_SAID, body, re.I) and not re.search(SHIRTLESS_ASKED, intent, re.I):
            raise ValueError("bare skin the prompt did not ask for")
        for e in comp["elements"]:
            if e["type"] == "obj" and re.search(PERSON, e["desc"], re.I) and not re.search(GARMENT, e["desc"], re.I):
                if not last:
                    raise ValueError("a character with no clothing named")
                e["desc"] = e["desc"].rstrip() + " Wearing a simple casual outfit in muted colors that suits the scene."
    return cap


# edit switches (tuned 2026-12-12, see IDEOGRAM-4.6.md): a first look at the pictures, layout hints, guards
EDIT_LOOK = False
EDIT_HINTS = False
EDIT_GUARDS = False
LOOK_SYS = """You look at reference images for an image editor and describe them factually, in at most 150 words in
total. For each image write "Image N:" and then: its layout (a single picture; a character reference sheet or
turnaround, with how many views and which: front, back, side, close-up head; comic panels; a collage), every
character (species, body, colors, clothing or nudity, pose), the art style and medium, the background, and any
visible text quoted exactly. Plain sentences, no opinions, no suggestions."""
EDIT_HINT = ("\n\nLAYOUT: if an image is a reference sheet or shows several views or panels of the same character, "
             "apply each change to every view where that part is visible and keep the layout, the number of views "
             "and their poses; say so in the change desc. Exception: when the user names one view or asks for a new "
             "view, pose or shot (\"front view of…\", \"full body\", \"close-up\"), make that single picture instead "
             "and drop the other views. A single picture stays a single picture.")


def _images_content(images):
    return [{"type": "image_url", "image_url": {"url": data_url(ideo.magic_prompt_reference(im))}} for im in images]


def _look(chat, images, seed):
    content = _images_content(images) + [{"type": "text", "text": "Describe the %d image(s)." % len(images)}]
    return chat(LOOK_SYS, content, None, seed).strip()


def _edit_once(chat, prompt, images, seed, last, notes=None):
    ratios = "\n".join("  image %d: %s" % (i, ideo.magic_prompt_aspect_ratio(im.shape[2], im.shape[1]))
                       for i, im in enumerate(images, 1))
    text = "REFERENCE IMAGE ASPECT RATIOS:\n%s\n\nUSER PROMPT:\n%s" % (ratios, prompt)
    if notes:
        text = "REFERENCE NOTES (a first look at the images):\n%s\n\n%s" % (notes, text)
    if EDIT_HINTS:
        text += EDIT_HINT
    ins = json.loads(chat(EDIT_SYS, _images_content(images) + [{"type": "text", "text": text}], EDIT_SCHEMA, seed))
    ins = ins["instruction_caption"]
    cap = {"instruction_caption": {k: ins[k] for k in ideo.INSTRUCTION_KEYS if k in ins}}
    if EDIT_GUARDS and not last:
        body = json.dumps(cap, ensure_ascii=False)
        missing = [q for q in quoted(prompt) if _norm(q) not in _norm(body)]
        if missing:
            raise ValueError("quoted text missing from the edit: %s" % missing)
        changes = " ".join(e.get("desc", "") for e in ins.get("content_change_instructions", []) +
                           ins.get("style_change_instructions", []))
        if not changes.strip():
            raise ValueError("no change instruction")
        if len(images) > 1 and not all(re.search(r"\bimage %d\b" % i, body, re.I) for i in range(1, len(images) + 1)):
            raise ValueError("not every reference image is named")
    return cap


def caption(chat, prompt, seed, width=None, height=None, images=None):
    """chat(system, user_content, schema, seed) -> reply text. images: list of [1, H, W, 3] (first = being edited).
    Returns (caption JSON string, retry reasons)."""
    why = []
    notes = _look(chat, images, seed) if images and EDIT_LOOK else None
    for attempt in range(TRIES):
        last = attempt == TRIES - 1
        if hasattr(chat, "last_try"):  # EnhancerChat: full output budget only on the last try
            chat.last_try = last
        try:
            s = seed + 1000 * attempt
            cap = (_edit_once(chat, prompt, images, s, last, notes) if images else
                   _t2i_once(chat, prompt, width, height, s, last))
            if any(LEAK.search(x) for x in _strings(cap)):
                raise ValueError("JSON leaked into a string value")
            return json.dumps(cap, ensure_ascii=False, separators=(",", ":")), why
        except (ValueError, KeyError, TypeError) as e:  # json.JSONDecodeError is a ValueError
            why.append(str(e)[:200])
            if last:
                raise ValueError("Prompt enhancer: no usable caption in %d tries: %s" % (TRIES, why)) from e


# Short mode (prototype 2026-12-16): a quick rewrite for the fast image models, where Ideogram's ~300-word JSON caption
# would cost more than the picture. "natural" = one plain-English paragraph (Qwen 2.1, Krea, MOSS); "tags" = Danbooru
# tags and one sentence (Anima; the bot still adds the rating and quality tags). Same binding-words rules as above.
SHORT_RULES = """
- Keep every detail the user gives, in their own words or an equally explicit synonym: subjects, species, body size and
  shape, clothing or nudity, sexual acts, pose, action, expression, setting, time of day, style. Never soften, censor,
  generalize or drop them. This renderer serves adults; explicit content is allowed when the user asks for it, and
  every character in sexual or nude content is an adult.
- People and anthro characters are clothed unless the user says nude, naked, topless, undressed or similar; when the
  user names no outfit, give a simple one that fits. Never add nudity, and never cover what the user says is bare.
- Anthro characters keep their species traits (muzzle, snout or beak, ears, fur, feathers or scales with colors, tail),
  not human hair or skin, unless the user asks.
- Writing: only text the user quotes, copied exactly in double quotes with where it appears. Never add other words,
  signs, labels, titles or watermarks.
- No new characters, no names, no story, no quality words."""
SHORT_SYS = {
    "natural": """You expand a short image idea into one prompt for a text-to-image model.
Write a single paragraph of 50 to 90 words in plain English: the main subject and what they do first, then a few
concrete details that fit (setting, lighting, colors, framing). If the user names a medium or style (photo, anime,
painting, 3D render...), keep it; otherwise name none.""" + SHORT_RULES,
    "tags": """You turn a short image idea into a prompt for an anime-style model trained on Danbooru tags.
Write 15 to 30 comma-separated Danbooru tags and nothing else: the count first (1girl, 1boy, 2girls, solo, no
humans), then species and body, clothing or nudity, pose and action, expression, setting, lighting and framing.
Anthro characters get "furry", "anthro", the species and "furry female" or "furry male". No rating, quality, score
or artist tags (added elsewhere).""" + SHORT_RULES,
}
# maxLength ends a reply that loops inside the string (2 of 42 tag replies ran to 700-1,250 tokens without it)
SHORT_SCHEMA = {"natural": {"type": "object", "additionalProperties": False, "required": ["prompt"],
                            "properties": {"prompt": {"type": "string", "minLength": 20, "maxLength": 1000}}},
                "tags": {"type": "object", "additionalProperties": False, "required": ["prompt"],
                         "properties": {"prompt": {"type": "string", "minLength": 20, "maxLength": 600}}}}
# the model names a medium in ~1 of 3 replies when the prompt names none ("realistic 3D render", "anime style"), puts
# writing in ("headline reads 'LUNAR SOIL…'") and starts nearly every tag list with 1girl (the old man too): code fixes
COUNT_TAG = re.compile(r"^(?:\d\+?(?:girls?|boys?|others?)|solo|no humans|multiple (?:girls|boys))$", re.I)
SHORT_MEDIUM = (r"\b(?:3d|cgi|render(?:ed|ing)?|anime|manga|cartoon\w*|illustrat\w*|painting|painted|watercolou?r|"
                r"photo\w*|realistic|hyper-?realistic|cinematic|digital art|artwork|style)\b")
FEMALE = r"\b(woman|women|girls?|lady|ladies|she|her|hers|female|wife|mother|queen|princess|witch)\b"
MALE = r"\b(man|men|boys?|guy|he|his|him|male|husband|father|king|prince)\b"
CHARACTER = (r"\b(person|people|someone|character|figure|crowd|couple|family|friends|kid|child|children|baby|teen\w*|"
             r"adult|elder|keeper|guard|baker|farmer|hunter|fisherman|miner|blacksmith|merchant|gardener|cook|chef|"
             r"waiter|waitress|maid|butler|nurse|doctor|teacher|student|scientist|detective|police\w*|officer|"
             r"firefighter|soldier|knight|warrior|samurai|ninja|archer|assassin|thief|pirate|sailor|cowboy|astronaut|"
             r"pilot|driver|dancer|singer|musician|artist|painter|writer|athlete|boxer|player|gamer|tourist|"
             r"traveler|worker|clown|wizard|mage|sorcerer|priest|nun|monk|hero|villain|elf|dwarf|orc|goblin|fairy|"
             r"angel|demon|vampire|zombie|ghost|alien|robot|android|cyborg|mermaid|centaur)s?\b")


def count_tag(prompt):
    """The Danbooru count tag the prompt's own words give."""
    f, m = re.search(FEMALE, prompt, re.I), re.search(MALE, prompt, re.I)
    if f and m:
        return "1girl, 1boy"
    if f or m:
        return "1girl" if f else "1boy"
    return "solo" if re.search(ANTHRO_ASKED, prompt, re.I) or re.search(CHARACTER, prompt, re.I) else "no humans"


def short_clean(text, prompt, style):
    """Takes out a medium and writing the prompt didn't ask for; tags get the prompt's count tag."""
    medium_ok = re.search(PHOTO_ASKED, prompt, re.I) or re.search(STYLE_ASKED, prompt, re.I)
    writing_ok = quoted(prompt)
    quote = r"(?<!\w)['\"“‘][A-Z0-9][^'\"“”‘’]*['\"”’]"
    if style == "tags":
        tags = [t.strip() for t in text.split(",") if t.strip()]
        human = re.search(PERSON, prompt, re.I) and not re.search(ANTHRO_ASKED, prompt, re.I)  # "furry" on the old man
        tags = [t for t in tags if not COUNT_TAG.match(t) and t.lower() != "human"
                and not (human and re.fullmatch(r"furry(?: female| male)?|anthro\w*", t, re.I))
                and (medium_ok or not re.search(SHORT_MEDIUM, t, re.I))
                and (writing_ok or not re.search(quote + r"|\b(reads|says|text|sign|logo|watermark|title)\b", t, re.I))]
        return ", ".join([count_tag(prompt)] + list(dict.fromkeys(tags)))
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if not writing_ok:
        sentences = [s for s in sentences if not re.search(quote, s)]
    if not medium_ok:  # drop the clauses that name a medium, keep the rest of the sentence
        kept = []
        for s in sentences:
            parts = [p for p in re.split(r",\s*", s) if not re.search(SHORT_MEDIUM, p, re.I)]
            if parts:
                s = ", ".join(parts).strip()
                kept.append(s[0].upper() + s[1:] if s[0].islower() else s)
        sentences = [s if s.endswith((".", "!", "?")) else s + "." for s in kept]
    return " ".join(sentences)


def short(chat, prompt, seed, style="natural"):
    """chat(system, user_content, schema, seed) -> reply text. Returns (rewritten prompt, retry reasons); after
    TRIES bad tries the user's prompt comes back unchanged, so it never fails a job."""
    why, intent = [], re.sub(r'"[^"]*"|“[^”]*”', "", prompt)
    nude_asked = re.search(NUDE_ASKED, re.sub(NUDE_NEGATED, "", intent, flags=re.I), re.I)
    best = None
    for attempt in range(TRIES):
        last = attempt == TRIES - 1
        if hasattr(chat, "last_try"):
            chat.last_try = last
        try:
            out = json.loads(chat(SHORT_SYS[style], "Idea: " + prompt.strip(), SHORT_SCHEMA[style], seed + 1000 * attempt))
            text = short_clean(" ".join(out["prompt"].split()), prompt, style)
            if LEAK.search(text):
                raise ValueError("JSON leaked into the prompt")
            missing = [q for q in quoted(prompt) if q not in text]
            if missing:
                raise ValueError("quoted text missing: %s" % missing)
            if not nude_asked and re.search(NUDE_SAID, text, re.I):
                best = best or text  # usable as a last resort, but try for a clean one
                raise ValueError("nudity the prompt did not ask for")
            return text, why
        except (ValueError, KeyError, TypeError) as e:
            why.append(str(e)[:200])
    return best or prompt, why
