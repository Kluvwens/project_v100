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
print(n, "checks passed")
