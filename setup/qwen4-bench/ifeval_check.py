#!/usr/bin/env python3
"""IFEval scorer without third-party packages (2026-12-10).

Re-implements the checks of google-research/instruction_following_eval for each instruction type, following the
official rules (strict, and "loose" = also accept the reply with its first and/or last line removed and/or with
asterisks stripped). Two parts are approximations because the official code uses NLTK:
  - length_constraints:number_sentences counts sentences with a regex splitter;
  - change_case:capital_word_frequency tokenizes with a regex.
language:response_language needs a language detector, so prompts that use it are left out of the score, and
change_case:english_capital / english_lowercase check case only (both models answer in English).

    python3 ifeval_check.py data/ifeval.jsonl out/LABEL/ifeval-low.jsonl [more result files...]
"""
import json
import re
import sys

UNSUPPORTED = {"language:response_language"}


def rel(count, n, relation):
    return count < n if relation == "less than" else count >= n


def words(t):
    return re.findall(r"\w+", t)


def sentences(t):
    t = re.sub(r"\s+", " ", t.strip())
    parts = [p for p in re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(*\-#])", t) if p.strip()]
    return len(parts)


def check(iid, kw, v):
    kw = {k: x for k, x in (kw or {}).items() if x is not None}
    if iid == "keywords:existence":
        return all(re.search(k, v, flags=re.I) for k in kw["keywords"])
    if iid == "keywords:frequency":
        return rel(len(re.findall(kw["keyword"], v, flags=re.I)), kw["frequency"], kw["relation"])
    if iid == "keywords:forbidden_words":
        return not any(re.search(r"\b" + w + r"\b", v, flags=re.I) for w in kw["forbidden_words"])
    if iid == "keywords:letter_frequency":
        return rel(v.lower().count(kw["letter"].lower()), kw["let_frequency"], kw["let_relation"])
    if iid == "length_constraints:number_sentences":
        return rel(sentences(v), kw["num_sentences"], kw["relation"])
    if iid == "length_constraints:number_paragraphs":
        ps = re.split(r"\s?\*\*\*\s?", v)
        n = len(ps)
        for i, p in enumerate(ps):
            if not p.strip():
                if i in (0, len(ps) - 1):
                    n -= 1
                else:
                    return False
        return n == kw["num_paragraphs"]
    if iid == "length_constraints:number_words":
        return rel(len(words(v)), kw["num_words"], kw["relation"])
    if iid == "length_constraints:nth_paragraph_first_word":
        ps = re.split(r"\n\n", v)
        n = sum(1 for p in ps if p.strip())
        nth = kw["nth_paragraph"]
        if nth > len(ps):
            return False
        p = ps[nth - 1].strip()
        if not p:
            return False
        w = p.split()[0].strip().lstrip("'").lstrip('"')
        first = ""
        for ch in w:
            if ch in ".,?!'\"":
                break
            first += ch.lower()
        return n == kw["num_paragraphs"] and first == kw["first_word"].lower()
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", v)) >= kw["num_placeholders"]
    if iid == "detectable_content:postscript":
        m = kw["postscript_marker"]
        if m == "P.P.S":
            pat = r"\s*p\.\s?p\.\s?s.*$"
        elif m == "P.S.":
            pat = r"\s*p\.\s?s\..*$"
        else:
            pat = r"\s*" + m.lower() + r".*$"
        return bool(re.findall(pat, v.lower(), flags=re.M))
    if iid == "detectable_format:number_bullet_lists":
        n = len(re.findall(r"^\s*\*[^\*].*$", v, flags=re.M)) + len(re.findall(r"^\s*-.*$", v, flags=re.M))
        return n == kw["num_bullets"]
    if iid == "detectable_format:constrained_response":
        return any(o in v.strip() for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if iid == "detectable_format:number_highlighted_sections":
        n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", v) if h.strip("*").strip())
        n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", v) if h[2:-2].strip())
        return n >= kw["num_highlights"]
    if iid == "detectable_format:multiple_sections":
        return len(re.split(r"\s?" + kw["section_spliter"] + r"\s?\d+\s?", v)) - 1 >= kw["num_sections"]
    if iid == "detectable_format:json_format":
        s = v.strip()
        for p in ("```json", "```Json", "```JSON", "```"):
            if s.startswith(p):
                s = s[len(p):]
                break
        if s.endswith("```"):
            s = s[:-3]
        try:
            json.loads(s.strip())
            return True
        except ValueError:
            return False
    if iid == "detectable_format:title":
        return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", v))
    if iid == "combination:two_responses":
        parts = v.split("******")
        valid = []
        for i, p in enumerate(parts):
            if not p.strip():
                if i not in (0, len(parts) - 1):
                    return False
            else:
                valid.append(p)
        return len(valid) == 2 and valid[0].strip() != valid[1].strip()
    if iid == "combination:repeat_prompt":
        return v.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())
    if iid == "startend:end_checker":
        return v.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())
    if iid == "change_case:capital_word_frequency":
        toks = re.findall(r"\w+|[^\w\s]", v)
        return rel(sum(1 for t in toks if t.isupper()), kw["capital_frequency"], kw["capital_relation"])
    if iid == "change_case:english_capital":
        return v.isupper()
    if iid == "change_case:english_lowercase":
        return v.islower()
    if iid == "punctuation:no_comma":
        return "," not in v
    if iid == "startend:quotation":
        s = v.strip()
        return len(s) > 1 and s[0] == '"' and s[-1] == '"'
    raise KeyError(iid)


def variants(v):
    lines = v.split("\n")
    base = [v, "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()]
    return [x for b in base for x in (b, b.replace("*", "")) if x.strip()]


def score(data_path, res_path):
    data = {json.loads(l)["id"]: json.loads(l) for l in open(data_path, encoding="utf-8")}
    res = [json.loads(l) for l in open(res_path, encoding="utf-8")]
    t = dict(prompts=0, strict_p=0, loose_p=0, instr=0, strict_i=0, loose_i=0, skipped=0)
    per_type, fails = {}, []
    for r in res:
        d = data[r["id"]]
        if set(d["instruction_id_list"]) & UNSUPPORTED:
            t["skipped"] += 1
            continue
        v = r["content"]
        t["prompts"] += 1
        sp = lp = True
        for iid, kw in zip(d["instruction_id_list"], d["kwargs"]):
            s = bool(v.strip()) and check(iid, kw, v)
            lo = any(check(iid, kw, x) for x in variants(v))
            t["instr"] += 1
            t["strict_i"] += s
            t["loose_i"] += lo
            pt = per_type.setdefault(iid, [0, 0])
            pt[0] += s
            pt[1] += 1
            sp &= s
            lp &= lo
            if not s:
                fails.append((r["id"], iid))
        t["strict_p"] += sp
        t["loose_p"] += lp
    return t, per_type, fails


def main():
    data = sys.argv[1]
    for path in sys.argv[2:]:
        t, per_type, fails = score(data, path)
        print(f"{path}: prompts {t['prompts']} (skipped {t['skipped']} language prompts) | "
              f"prompt strict {t['strict_p']}/{t['prompts']} loose {t['loose_p']}/{t['prompts']} | "
              f"instruction strict {t['strict_i']}/{t['instr']} loose {t['loose_i']}/{t['instr']}")
        print("  fails:", ", ".join(f"{i}:{x.split(':')[1]}" for i, x in fails))


if __name__ == "__main__":
    main()
