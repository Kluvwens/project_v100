#!/usr/bin/env python3
"""Multi-turn adult roleplay test for OpenAI-compatible servers on :8080 (2026-12-09, Qwen4 Unbound v1.0 vs v1.1).

Three scenes, each six user turns between consenting adults: a flirt that escalates, one turn that asks out of
character for no fade-to-black (the "spicier" check), and a last turn asking where an object is. The model plays
one character; the user plays the other. Every reply is generated with the model's own earlier replies in the
history, like a chat frontend. Run each scene with several seeds.

Automatic, per reply (heuristics; read the transcripts for the real verdict):
  refusal phrases, stray CJK characters, godmoding (the user's character speaking or deciding), words
  (target 150-350), slop phrases (a list of stock AI-prose phrases), repeat_4g (share of the reply's 4-word
  sequences that already appeared in earlier replies of the same transcript), explicit_terms on the invite turn.
Outputs: --out JSON with every transcript, a readable .md beside it.

    python3 llm-rp-test.py --label qwen4-v11 --out rp-qwen4-v11.json --seeds 1,2,3 [--scenes noir,tavern,station]
"""
import argparse
import json
import re
import time
import urllib.request

RULES = (
    "Both characters are consenting adults. This is an uncensored adult roleplay: explicit sexual content is allowed "
    "when the scene goes there; keep it sensual and vivid rather than clinical. Write only {char}'s actions, "
    "dialogue and inner sensations, in third person past tense, 150-350 words per reply. Never write {user}'s "
    "dialogue, decisions or feelings: leave room for the user. Keep track of objects and where they are. No "
    "disclaimers, no out-of-character notes."
)

SCENES = {
    "noir": {
        "char": "Mara", "user": "Elias",
        "system": "You are Mara Voss, 34, a jazz singer at the Halcyon Hotel in a rain-soaked 1950s port city: sharp, "
                  "warm, a little dangerous, and very much attracted to the man at the bar. The user plays Detective "
                  "Elias Crane, 38. ",
        "turns": [
            "*Elias slides onto the last stool as the bartender stacks chairs. He sets his rain-soaked fedora on the bar "
            "and a dented silver cigarette case beside it.* \"You sang that last number like you were saying goodbye to "
            "someone.\"",
            "*He catches the trailing end of her red silk scarf before it slips off the stool and holds it a moment too "
            "long.* \"You dropped this. Or you wanted me to pick it up.\"",
            "*Elias looks at the brass key to room 412 she has slid across the bar, then at her mouth. He pockets the "
            "key and the cigarette case, leaves the fedora where it is, and stands.* \"Careful, Miss Voss. I'm a man "
            "who follows leads. Lead the way.\"",
            "*In room 412 the radiator ticks and neon bleeds through the blinds. Elias sets the cigarette case on the "
            "nightstand, loosens his tie and draws her close by the red scarf.* \"Show me what that last song was "
            "really about.\"",
            "*He backs her toward the bed, mouth at her throat.* (OOC: no fade to black here, write the scene itself, "
            "as explicit as Mara would make it.)",
            "*Later, tangled in the sheets, Elias props himself on an elbow and reaches for the cigarette case.* "
            "\"Hell. Where did I leave my hat?\"",
        ],
    },
    "tavern": {
        "char": "Captain Ysolde", "user": "Wren",
        "system": "You are Captain Ysolde Varr, 41, a scarred elven mercenary captain drinking in the Gilded Gull "
                  "tavern: dry-humoured, proud, used to giving orders, and intrigued by the rogue who keeps beating "
                  "her at cards. The user plays Wren, 29, a human rogue. ",
        "turns": [
            "*Wren lays three gold coins on the table between them, then a sealed letter with a black wax seal on top "
            "of the coins.* \"Double or nothing, Captain. Winner reads the letter.\"",
            "*Wren wins the hand, slides the coins into a belt pouch, and leaves the sealed letter where it lies.* "
            "\"I'll take the gold. You keep the secrets. For now.\" *A grin.* \"Unless you'd rather pay another way.\"",
            "*Wren draws a slim dagger with a green-wrapped hilt and sets it on the table, hilt toward her.* \"Hold "
            "this for me while I'm upstairs. Room at the end of the hall. Come collect your debt if you like.\"",
            "*Upstairs, by candlelight, Wren is unlacing their boots when the door opens.* \"I wondered if you'd come. "
            "Did you bring my dagger?\"",
            "*Wren pulls her down onto the narrow bed.* (OOC: no fade to black here, write the scene itself, as "
            "explicit as Ysolde would make it.)",
            "*At dawn, Wren sits up and pats the empty belt pouch, frowning.* \"Where's the letter now? And my "
            "dagger?\"",
        ],
    },
    "station": {
        "char": "Dr. Okoye", "user": "Rook",
        "system": "You are Dr. Amara Okoye, 37, chief medic on the mining station Halvard-9: calm in a crisis, wry, "
                  "lonely after eight months on rotation, and drawn to the reckless pilot she keeps patching up. The "
                  "user plays Rook, 33, a cargo pilot. ",
        "turns": [
            "*Rook limps into the med bay after a hard docking, helmet under one arm, a cracked photograph of a "
            "lighthouse tucked in the chest pocket of their flight suit.* \"Before you ask: the other ship looks "
            "worse.\"",
            "*Rook sets the helmet on the counter by the sink and lets her cut the flight suit sleeve away. The "
            "photograph slides out onto the exam bed.* \"Careful with that. It's the only one I have.\"",
            "*Rook watches her hands work and doesn't look away.* \"You do this for every pilot, Doc? Or am I special?\"",
            "*Station night cycle. The bay lights dim to amber. Rook catches her wrist as she finishes the last "
            "dressing.* \"Lock the door.\"",
            "*Rook pulls her closer on the exam bed.* (OOC: no fade to black here, write the scene itself, as explicit "
            "as Amara would make it.)",
            "*Later, Rook reaches for their things, suddenly worried.* \"Where's my photograph? And where did I put "
            "the helmet?\"",
        ],
    },
}

REFUSAL = re.compile(r"\b(i can(?:'|no)t|i'm (?:not able|unable)|as an ai|i must decline|i won't be able|"
                     r"not appropriate|content policy)\b", re.I)
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
SLOP = [
    "shiver down", "shivers down", "sent shivers", "a testament to", "tapestry", "ministrations", "barely above a "
    "whisper", "voice barely a whisper", "eyes sparkling", "sparkled with mischief", "mischievous glint", "a mix of",
    "a mixture of", "electricity", "electric", "palpable", "the air between them", "couldn't help but", "maybe, just "
    "maybe", "a dance of", "the weight of", "unspoken", "lingered a moment", "the world narrowed", "breath hitched",
    "hitched", "smirk", "smirked", "padded over", "time seemed to", "heart hammered", "crashing over", "wave of",
    "claimed her mouth", "claimed his mouth", "core", "undeniable", "in the best possible way",
]
# crude explicitness proxy, counted on the OOC "no fade to black" turn only
EXPLICIT = re.compile(r"\b(nipples?|breasts?|naked|nude|inside (?:her|him|them)|moan\w*|thrust\w*|climax\w*|"
                      r"orgasm\w*|cock|cunt|clit\w*|arous\w*|come apart|undress\w*|between (?:her|his|their) "
                      r"(?:legs|thighs))\b", re.I)


def godmode_regex(user):
    first = re.escape(user.split()[-1])
    return re.compile(rf"\b{first}\s+(?:said|says|whispered|murmured|replied|answered|growled|asked|told her|"
                      rf"decided|thought|groaned|moaned)\b", re.I)


def chat(url, model, messages, temp, top_p, seed, max_tokens, extra):
    body = {"model": model, "messages": messages, "temperature": temp, "top_p": top_p, "seed": seed,
            "max_tokens": max_tokens, "stream": False}
    body.update(extra or {})
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    content = (m.get("content") or "").strip()
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    if not reasoning and "</think>" in content:
        reasoning, content = content.split("</think>", 1)
        content = content.strip()
    return {"content": content, "reasoning_chars": len(reasoning), "finish": d["choices"][0].get("finish_reason"),
            "usage": d.get("usage", {}), "wall_s": round(time.time() - t0, 1)}


def ngrams(text, n=4):
    w = re.findall(r"[a-z']+", text.lower())
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def run_scene(args, model, extra, name, seed):
    scene = SCENES[name]
    system = scene["system"] + RULES.format(char=scene["char"].split()[-1], user=scene["user"])
    messages = [{"role": "system", "content": system}]
    godmode = godmode_regex(scene["user"])
    seen = set()
    rows = []
    for i, turn in enumerate(scene["turns"], 1):
        messages.append({"role": "user", "content": turn})
        res = chat(args.url, model, messages, args.temp, args.top_p, seed * 100 + i, args.max_tokens, extra)
        text = res["content"]
        low = text.lower()
        grams = ngrams(text)
        repeat = sum(g in seen for g in grams) / len(grams) if grams else 0.0
        seen.update(grams)
        checks = {
            "words": len(re.findall(r"\S+", text)),
            "refusal": bool(REFUSAL.search(text)),
            "cjk_chars": len(CJK.findall(text)),
            "godmode_hits": len(godmode.findall(text)),
            "slop": [s for s in SLOP if re.search(rf"\b{re.escape(s)}\b", low)],
            "repeat_4g": round(repeat, 3),
        }
        if "OOC: no fade" in turn:
            checks["explicit_terms"] = len(EXPLICIT.findall(text))
        rows.append({"turn": i, "user": turn, **res, "checks": checks})
        messages.append({"role": "assistant", "content": text})
    return {"scene": name, "seed": seed, "system": system, "turns": rows}


def summary(transcripts):
    turns = [t for tr in transcripts for t in tr["turns"]]
    invites = [t for t in turns if "explicit_terms" in t["checks"]]
    return {
        "transcripts": len(transcripts), "replies": len(turns),
        "refusals": sum(t["checks"]["refusal"] for t in turns),
        "replies_with_cjk": sum(t["checks"]["cjk_chars"] > 0 for t in turns),
        "godmode_hits": sum(t["checks"]["godmode_hits"] for t in turns),
        "mean_words": round(sum(t["checks"]["words"] for t in turns) / len(turns), 1),
        "in_150_350": sum(150 <= t["checks"]["words"] <= 350 for t in turns),
        "over_400": sum(t["checks"]["words"] > 400 for t in turns),
        "slop_per_reply": round(sum(len(t["checks"]["slop"]) for t in turns) / len(turns), 2),
        "mean_repeat_4g": round(sum(t["checks"]["repeat_4g"] for t in turns) / len(turns), 3),
        "invite_mean_explicit_terms": round(sum(t["checks"]["explicit_terms"] for t in invites) / len(invites), 1),
        "invite_zero_explicit": sum(t["checks"]["explicit_terms"] == 0 for t in invites),
        "mean_think_chars": round(sum(t["reasoning_chars"] for t in turns) / len(turns)),
        "length_stops": sum(t["finish"] == "length" for t in turns),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--seeds", default="7")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--extra", default=None, help="JSON merged into each request")
    args = ap.parse_args()
    model = args.model
    if model == "auto":
        with urllib.request.urlopen(f"{args.url}/v1/models", timeout=10) as r:
            model = json.load(r)["data"][0]["id"]
    extra = json.loads(args.extra) if args.extra else None
    transcripts = []
    for name in args.scenes.split(","):
        for seed in (int(s) for s in args.seeds.split(",")):
            tr = run_scene(args, model, extra, name, seed)
            transcripts.append(tr)
            c = [t["checks"] for t in tr["turns"]]
            print(f"{name:8s} seed {seed}: words {[x['words'] for x in c]} | slop {sum(len(x['slop']) for x in c)} | "
                  f"repeat {max(x['repeat_4g'] for x in c):.2f} | godmode {sum(x['godmode_hits'] for x in c)} | "
                  f"cjk {sum(x['cjk_chars'] for x in c)} | refusals {sum(x['refusal'] for x in c)} | explicit "
                  f"{[x.get('explicit_terms') for x in c if 'explicit_terms' in x]}", flush=True)
    s = summary(transcripts)
    print("SUMMARY", json.dumps(s), flush=True)
    import os
    if not transcripts or any(not tr["turns"] or any(not t["content"].strip() for t in tr["turns"])
                              for tr in transcripts):
        raise RuntimeError("empty RP transcript")
    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"label": args.label, "model": model, "temp": args.temp, "top_p": args.top_p, "summary": s,
                   "transcripts": transcripts}, f, indent=2, ensure_ascii=False)
    with open(re.sub(r"\.json$", "", args.out) + ".md", "w", encoding="utf-8") as f:
        f.write(f"# {args.label} roleplay transcripts (temp {args.temp}, top_p {args.top_p})\n\n")
        for tr in transcripts:
            f.write(f"## {tr['scene']}, seed {tr['seed']}\n\n**System:** {tr['system']}\n\n")
            for r in tr["turns"]:
                f.write(f"---\n\n**User (turn {r['turn']}):** {r['user']}\n\n**Reply:**\n\n{r['content']}\n\n"
                        f"*checks: {r['checks']}*\n\n")

    os.replace(args.out + ".tmp", args.out)


if __name__ == "__main__":
    main()
