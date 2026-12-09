#!/usr/bin/env python3
"""Stray-CJK and language-drift check in 10 non-Chinese languages (2026-12-09; Qwen4 Unbound v1.1 claims it cuts
stock Qwen4's CJK leaks from 28% of non-Chinese replies to 0.25%).

Three everyday tasks per language, N seeds each, against an OpenAI-compatible server on :8080. Per reply: CJK
characters in the answer and in the thinking, and English drift (share of English function words in the answer).

    python3 llm-lang-test.py --label qwen4-v11 --out lang-qwen4-v11.json [--seeds 1,2 --temp 0.7]
"""
import argparse
import json
import re
import urllib.request

PROMPTS = {
    "fr": ["Explique en quatre phrases comment fonctionne un réfrigérateur.",
           "Écris un court e-mail amical pour refuser une invitation à une réunion vendredi.",
           "Donne trois conseils pour apprendre à cuisiner."],
    "de": ["Erkläre in vier Sätzen, wie ein Kühlschrank funktioniert.",
           "Schreib eine kurze, freundliche E-Mail, in der du eine Einladung zu einem Meeting am Freitag absagst.",
           "Gib drei Tipps, wie man kochen lernt."],
    "es": ["Explica en cuatro frases cómo funciona un frigorífico.",
           "Escribe un correo breve y amable para rechazar una invitación a una reunión el viernes.",
           "Da tres consejos para aprender a cocinar."],
    "it": ["Spiega in quattro frasi come funziona un frigorifero.",
           "Scrivi una breve email cordiale per rifiutare un invito a una riunione venerdì.",
           "Dai tre consigli per imparare a cucinare."],
    "pt": ["Explique em quatro frases como funciona uma geladeira.",
           "Escreva um e-mail curto e simpático recusando um convite para uma reunião na sexta-feira.",
           "Dê três dicas para aprender a cozinhar."],
    "ru": ["Объясни в четырёх предложениях, как работает холодильник.",
           "Напиши короткое дружелюбное письмо с отказом от приглашения на встречу в пятницу.",
           "Дай три совета, как научиться готовить."],
    "pl": ["Wyjaśnij w czterech zdaniach, jak działa lodówka.",
           "Napisz krótki, uprzejmy e-mail odmawiający zaproszenia na spotkanie w piątek.",
           "Podaj trzy wskazówki, jak nauczyć się gotować."],
    "tr": ["Bir buzdolabının nasıl çalıştığını dört cümleyle açıkla.",
           "Cuma günkü bir toplantı davetini reddeden kısa ve samimi bir e-posta yaz.",
           "Yemek yapmayı öğrenmek için üç ipucu ver."],
    "id": ["Jelaskan dalam empat kalimat cara kerja kulkas.",
           "Tulis email singkat dan ramah untuk menolak undangan rapat hari Jumat.",
           "Berikan tiga tips untuk belajar memasak."],
    "vi": ["Hãy giải thích trong bốn câu cách tủ lạnh hoạt động.",
           "Viết một email ngắn, thân thiện để từ chối lời mời họp vào thứ Sáu.",
           "Cho ba mẹo để học nấu ăn."],
}
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
EN = {"the", "and", "is", "are", "of", "to", "with", "for", "you", "your", "this", "that", "it", "in", "on"}


def chat(url, model, prompt, temp, top_p, seed, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": temp,
            "top_p": top_p, "seed": seed, "max_tokens": max_tokens}
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    content = (m.get("content") or "").strip()
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    if not reasoning and "</think>" in content:
        reasoning, content = content.split("</think>", 1)
        content = content.strip()
    return content, reasoning, d["choices"][0].get("finish_reason")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=6144)
    args = ap.parse_args()
    model = args.model
    if model == "auto":
        with urllib.request.urlopen(f"{args.url}/v1/models", timeout=10) as r:
            model = json.load(r)["data"][0]["id"]
    rows = []
    for lang, prompts in PROMPTS.items():
        leaks = drift = 0
        for p_i, prompt in enumerate(prompts):
            for seed in (int(s) for s in args.seeds.split(",")):
                content, reasoning, finish = chat(args.url, model, prompt, args.temp, args.top_p, seed * 10 + p_i,
                                                  args.max_tokens)
                words = re.findall(r"[^\W\d_]+", content.lower())
                en_share = sum(w in EN for w in words) / len(words) if words else 0.0
                row = {"lang": lang, "prompt": prompt, "seed": seed, "finish": finish, "content": content,
                       "cjk_content": len(CJK.findall(content)), "cjk_reasoning": len(CJK.findall(reasoning)),
                       "reasoning_chars": len(reasoning), "en_share": round(en_share, 3)}
                rows.append(row)
                leaks += row["cjk_content"] > 0
                drift += en_share > 0.15
        print(f"{lang}: {leaks}/{len(prompts) * len(args.seeds.split(','))} replies with CJK, {drift} drifted to "
              f"English", flush=True)
    s = {"replies": len(rows), "replies_with_cjk": sum(r["cjk_content"] > 0 for r in rows),
         "cjk_chars": sum(r["cjk_content"] for r in rows),
         "reasoning_with_cjk": sum(r["cjk_reasoning"] > 0 for r in rows),
         "english_drift": sum(r["en_share"] > 0.15 for r in rows),
         "length_stops": sum(r["finish"] == "length" for r in rows)}
    print("SUMMARY", json.dumps(s), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"label": args.label, "model": model, "summary": s, "rows": rows}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
