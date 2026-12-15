"""Checks of setup/ideogram_magic_fast/video_enhancer.py without a model: canned replies through enhance()."""
import os
import sys
import types

import numpy  # noqa: F401  (prompt_enhancer needs it)

for name in ("comfy_extras", "comfy_extras.nodes_ideogram4"):  # ComfyUI isn't needed here
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["comfy_extras"].nodes_ideogram4 = sys.modules["comfy_extras.nodes_ideogram4"]
sys.modules["comfy_extras.nodes_ideogram4"].INSTRUCTION_KEYS = ("high_level_instruction",)
sys.path.insert(0, os.environ.get("ENHANCER_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ideogram_magic_fast")))
import video_enhancer as ve  # noqa: E402

PIC = types.SimpleNamespace()
ve.pe.data_url = lambda im: "data:"
OK = "integrated_multimodal_description: [Shot 1] %s\n\noverall_soundscape: Wind.\n\nnon_diegetic_music: Piano."
n = 0


def check(what, cond):
    global n
    n += 1
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        sys.exit(1)


def run(prompt, replies, **kw):
    calls = []

    def chat(system, user, schema, seed):
        calls.append((user, seed))
        r = replies[min(len(calls), len(replies)) - 1]
        if isinstance(r, Exception):
            raise r
        return r
    out = ve.enhance(chat, prompt, 7, kw.pop("seconds", 5), 864, 480, **kw)
    return out, calls


(text, why, used), calls = run("a cat sleeps", [OK % "Live-action, cinematic, a cat sleeps on a rug."])
check("clean first try", used and not why and len(calls) == 1)
check("unasked style word removed", "[Shot 1] A cat sleeps" in text)
check("unasked music is N/A", text.endswith("non_diegetic_music: N/A"))
(text, why, used), _ = run("anime cat sleeps, piano music", [OK % "Anime, a cat sleeps."])
check("asked style and music stay", "[Shot 1] Anime" in text and text.endswith("Piano."))
(text, why, used), calls = run("a fat orc cooks", [OK % "A stout orc cooks.", OK % "A fat orc cooks."])
check("a lost word is retried by name", "fat orc" in text and len(calls) == 2 and "MUST APPEAR" in calls[1][0] and "fat" in calls[1][0])
(text, why, used), calls = run("a fat green orc cooks", [OK % "A stout orc cooks.", OK % "A fat orc cooks.", OK % "A chef."])
check("the best of three tries wins", "fat orc" in text and len(calls) == 3 and used)
(text, why, used), calls = run("a cat sleeps", ["no fields", ValueError("cut off"), "{}"], align="For <Picture 1>.")
check("no usable try: the user's own prompt, with the picture line", text == "For <Picture 1>.\n\na cat sleeps" and not used)
(text, why, used), _ = run('he says "Hi there."', [OK % "A man smiles. He says, <d>Hi there.</d>"])
check("speech gets its tag and ID", "He says (S1), <d>[English] Hi there.</d>" in text)
(text, why, used), _ = run('he says "Hi there."', [OK % "A man smiles and says in a calm voice (S1) says, <d>[English] Hi there.</d>"])
check("no double says", "says in a calm voice (S1), <d>" in text)
(text, why, used), calls = run("a man waves", [OK % "A man waves and says (S1) <d>[English] Hello.</d>", OK % "A man waves."])
check("unasked speech is retried", "<d>" not in text and len(calls) == 2)
(text, why, used), _ = run("anime duel, fast cuts", [OK % "Anime, a duel with fast strikes and cuts. The camera cuts to a close-up at 00:02.000, showing eyes. At 00:04.000, the camera cuts to a wide shot."])
check("cuts get shot markers", "[Shot 2] At 00:02.000, the camera cuts to a close-up, showing" in text and "[Shot 3] At 00:04.000" in text)
check("and then they pass", not why)
(text, why, used), _ = run("anime duel, fast cuts", [OK % "Anime, a duel with fast cuts, then at 00:02.000, the camera cuts to [Shot 2] — a blade; at 00:04.000, the camera cuts to [Shot 3] — an eye."])
check("misplaced shot markers move to the front", ". [Shot 2] At 00:02.000, the camera cuts to a blade. [Shot 3] At 00:04.000, the camera cuts to an eye." in text and not why)
(text, why, used), _ = run("anime duel, two shots", [OK % "Anime, two fighters duel. [Shot 2] At 00:09.000, the camera cuts to a hand."] * 3)
check("a cut past the end is a problem, not a failure", used and any("cut times" in w for w in why))
(text, why, used), _ = run("a cat wakes, two shots", [OK % "Two beats: a cat wakes. [Shot 2] At 00:03.000, the camera cuts to its eyes."], align="aligns <Picture 1> (from %s)" % ve.LAST_SHOT)
check("the end image is tied to the last shot", text.startswith("aligns <Picture 1> (from [Shot 2])\n\nintegrated"))
(text, why, used), _ = run("flower blooms, complete silence", [OK % "A flower blooms in complete silence."])
check("silence", "overall_soundscape: N/A" in text and text.endswith("N/A"))
(text, why, used), _ = run("fat orc cooks, 3d pixar style", [OK % "Live-action, cinematic, a medium shot shows a fat orc who cooks."])
check("the asked style opens the shot", "[Shot 1] 3d pixar style, a medium shot shows" in text)
check("a style the user rules out isn't asked for", ve.style_words("not realistic, anime cat") == "anime" and ve.style_words("he looks at the camera") == "")
check("time lapse counts as a look", ve.style_words("time lapse of a flower") == "time lapse")
(text, why, used), _ = run("he waves", [(OK % "2D-animated, watercolor, a fox waves.").replace("Wind.", "N/A")] * 3, first=PIC)
check("a picture sets the style", "[Shot 1] In the visual style of <Picture 1>, a fox waves." in text)
check("missing sound is filled in", ve.NO_SOUND in text)

# /video_ref
import json  # noqa: E402
LONG = " The light is soft and the camera remains fixed while everything in the scene settles into a calm and clear final state at the end."


def ref(prompt, forms, n_pics=1, sounds=0, place="none", new_look="none"):
    """forms: whole forms; each step takes its part of them. A retried step gets the next one."""
    calls, steps = [], {"idea": 0, "look": 0, "scene": 0}

    def chat(system, user, schema, seed):
        step = "idea" if "new_look" in schema["properties"] else "look" if "subjects" in schema["properties"] else "scene"
        steps[step] += 1
        calls.append((step, user))
        if step == "idea":
            return json.dumps({"place": place, "new_look": new_look})
        x = forms[min(steps[step], len(forms)) - 1]
        return x if isinstance(x, str) else json.dumps({k: v for k, v in x.items() if k in schema["properties"]})
    out = ve.enhance_ref(chat, prompt, 7, 5, 864, 480, [PIC] * n_pics, sounds)
    return out, [u for s, u in calls if s == "look"], [u for s, u in calls if s == "scene"]


def form(body, *subjects, sound="Steps."):
    return {"subjects": [dict(zip(("pictures", "role", "who", "look", "background"), (*s, "plain")[:5])) for s in subjects],
            "summary": "<Subject 1> moves.", "place": "a street", "detailed_description": body + LONG, "overall_soundscape": sound, "non_diegetic_music": "Piano."}


MAN, WOMAN = ([1], "character", "the man", "black hair, brown jacket"), ([2], "character", "the woman", "silver hair")
(text, why, used), *_ = ref("they dance to the music", [form("[Shot 1] Subject 1 and <Picture 2> dance to the music.", MAN, WOMAN)], 2, 1)
order = [text.index(k + ":") for k in ("subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music")]
check("six fields in order", used and order == sorted(order) and not why)
check("labels are fixed: plain 'Subject 1' and a picture named in the text", "[Shot 1] <Subject 1> and <Subject 2> dance" in text)
check("kept", "<Subject 1> (appears in [Shot 1]): fully_preserved" in text and "<Subject 2> (appears in [Shot 1]): fully_preserved" in text)
check("an attached sound is the music", "<Audio 1> is directly reused as the music" in text and "Piano" not in text and "[reference generation + audio reuse]" in text)
(text, why, used), *_ = ref('he says "Hi." with the voice of <Audio 1>', [form('[Shot 1] <Subject 1> (S1) says, <d>[English] Hi.</d> His voice is deep.', MAN)], 1, 1)
check("or the voice when the prompt says so", "<Audio 1> is the voice-timbre reference for <Subject 1> (S1)" in text and "Audio 1> is directly" not in text)
(text, why, used), *_ = ref("she wears a red coat and waves", [form("[Shot 1] <Subject 1> in a red coat waves.", ([1], *WOMAN[1:]))], new_look="red coat")
check("a changed look", "partially_preserved" in text and "except: red coat." in text)
(text, why, used), *_ = ref("the fox waves", [form("[Shot 1] <Subject 1> waves.", ([1], "character", "the fox", "orange fur"))], new_look="a fox")
check("its own kind is no change", "fully_preserved" in text)
(text, why, used), *_ = ref("he waves", [form("[Shot 1] <Subject 1> waves.", MAN)], new_look="a red coat")
check("nor is a look the prompt doesn't have", "fully_preserved" in text)
(text, why, used), looks, _ = ref("they wave", [form("[Shot 1] <Subject 1> and <Subject 2> wave.", MAN), form("", MAN, WOMAN)], 2)
check("a forgotten picture is retried by its number", len(looks) == 2 and "no entry for picture 2" in looks[1][-1]["text"] and "<Subject 2> is the woman in <Picture 2>" in text)
(text, why, used), *_ = ref("a knight rides", [form("[Shot 1] A knight rides.", ([1], "style", "the style", "painterly, warm"))])
check("a style picture", "<Subject 1> is the visual style of <Picture 1>" in text and "detailed_description:\nThe video uses the visual style of <Subject 1>." in text)
(text, why, used), *_ = ref("he waves", [form("[Shot 1] <Subject 3> waves.", MAN), "{", "{}"])
check("labels that don't exist, or no form at all: the user's own prompt", text == "he waves" and not used and len(why) == 3)
(text, why, used), *_ = ref("he waves", [form("[Shot 1] <Subject 1> waves.", ([1, 2], "character", "the man", "black hair"))], 2)
check("two views are one subject", "in <Picture 1> and <Picture 2>: black hair. The pictures are views of the same one" in text)
(text, why, used), *_ = ref("a knight rides", [form("[Shot 1] <Subject 1> rides as a knight.", ([1], "style", "the style", "painterly"))])
check("a style picture taken for a character: the user's own prompt", not used and text == "a knight rides")
FOX = ([1], "character", "the fox", "orange fur, green cloak, standing on a mossy rock, paws on wet sand, cap with stars", "grassy green cliff, distant castle at sunset")
(text, why, used), looks, scenes = ref("the fox runs along a beach at sunset", [form("[Shot 1] <Subject 1> runs along the beach.", FOX)], place="a beach at sunset")
check("the scene is written without the pictures", isinstance(scenes[0], str) and len(looks[0]) == 3)
check("a named place: the picture's background isn't passed on", "PLACE: a beach at sunset." in scenes[0] and not any(w in scenes[0] for w in ("cliff", "castle", "moss", "sand")))
check("the look keeps the rest", "orange fur, green cloak, cap with stars." in text)
(text, why, used), _, scenes = ref("the fox waves", [form("[Shot 1] <Subject 1> waves.", FOX)])
check("no named place: the picture's own", "PLACE: grassy green cliff, distant castle at sunset." in scenes[0])
(text, why, used), _, scenes = ref("the fox runs toward the castle", [form("[Shot 1] <Subject 1> runs to the castle.", FOX)], place="castle")
check("a named place that the picture shows", "PLACE: castle (it looks like this: grassy green cliff" in scenes[0])
(text, why, used), _, scenes = ref("she runs through flowers", [form("[Shot 1] <Subject 1> runs through flowers.", FOX)], place="landscape")
check("a place in other words than the prompt's", "PLACE: the place the idea describes." in scenes[0])
(text, why, used), _, scenes = ref("they hug", [form("[Shot 1] <Subject 1> and <Subject 2> hug.", FOX, WOMAN)], 2)
check("several pictures, no place: none of their backgrounds", "choose one simple place" in scenes[0] and "cliff" not in scenes[0])
(text, why, used), *_ = ref("the fox waves in a small kitchen", [form("[Shot 1] Wide shot of <Subject 1>, who waves.", FOX)], place="a small kitchen")
check("a forgotten place is added", "[Shot 1] Setting: a small kitchen. Wide shot" in text)
CAT, SHOP = ([1], "character", "the cat", "striped fur", "bookshop window"), ([1], "place", "the bookshop", "green door, books", "street")
(text, why, used), *_ = ref("the cat floats through a space station", [form("[Shot 1] <Subject 1> floats through a space station.", CAT, SHOP)], place="a space station")
check("the picture's place is dropped for another one", "bookshop" not in text and not why)
check("hugging is found in hug", not ve.dropped("friends hugging, running", "the friends hug and run"))
(text, why, used), _, calls = ref("the man waves", [form("[Shot 1] The man waves.", MAN)])
check("a word in a subject's definition isn't missing", len(calls) == 1 and "The man" not in text and not why)
PLACE = ([2], "place", "the old bookshop", "green door")
(text, why, used), *_ = ref("he waves", [form("[Shot 1] The tall man, the tall man with black hair, waves. The tall man smiles.",
                                             ([1], "character", "the tall man", "black hair, standing on a cliff, brown jacket"), PLACE)], 2)
check("a subject called by its name gets its label", "<Subject 1> with black hair, waves. <Subject 1> smiles." in text)
check("a place without its label is named", "[Shot 1] The scene is set in <Subject 2>. <Subject 1>" in text and not why)
(text, why, used), *_ = ref('he says "Hi." in the voice of <Audio 1>', [form('[Shot 1] The man, <Subject 1>, stands. (S1) says, <d>[English] Hi.</d>', MAN)], 1, 1)
check("the line gets its speaker and voice", "[Shot 1] <Subject 1> stands. <Subject 1> (S1) says with the voice of <Audio 1>, <d>" in text)
check("'in the art style of' names no style", ve.style_words("a knight, in the art style of <Picture 1>") == "")
(text, why, used), *_ = ref("he waves", [form("[Shot 1] The tall man waves.", ([1], "character", "the tall man", "black hair, standing on a cliff, brown jacket"))])
check("the look has no background", "black hair, brown jacket." in text)
print(n, "checks passed")
