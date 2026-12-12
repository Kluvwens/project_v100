#!/usr/bin/env python3
"""Qualitative + Engram/PLE + conversion-integrity evaluation suite for OpenAI-compatible LLM servers.

Designed to compare:
  - RustingStrata v1.7.0 (Q4_K_M + engram-BF16)
  - RustingStrata v1.7.0 (Q4_K_M + engram-Q8_0)
  - NInfer-v100 v0.25.0 (converted Qwen4-35B-A3B-Unbound Q8_0 + .ngram + vision)

Every test uses generous max_tokens (2048) so Qwen4's thinking trace finishes cleanly,
captures SSE streaming throughput + reasoning/content separately, runs automated checks
(including executing generated Python code against unit tests), and writes full text
to JSON for side-by-side human qualitative review.
"""
import argparse
import base64
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request

# Build ~24k-token multi-fact log (23,741 prompt tokens on Qwen4) with 4 hidden facts (one later superseded)
_LOG_LINES = []
for _i in range(1, 361):
    if _i == 42:
        _LOG_LINES.append("2026-11-03 04:12:09 INFO  [facility] Primary coolant loop target temperature set to 19.4C by engineer Mara Vance.")
    elif _i == 137:
        _LOG_LINES.append("2026-11-03 07:45:22 WARN  [vault] Override token for Bay-4 bulkhead recorded as 'ORCHID-7741'.")
    elif _i == 229:
        _LOG_LINES.append("2026-11-03 11:08:51 INFO  [facility] UPDATE: Primary coolant loop target temperature revised from 19.4C to 16.8C (supersedes 04:12 entry).")
    elif _i == 311:
        _LOG_LINES.append("2026-11-03 14:33:10 INFO  [telemetry] Secondary pump serial number verified: SP-9042-K, flow rate 14.2 L/min.")
    else:
        _LOG_LINES.append(
            f"2026-11-03 {(_i//60):02d}:{(_i%60):02d}:{(17*_i)%60:02d} INFO  [node-{_i%12:02d}] "
            f"heartbeat ok; rack_temp={24+(_i%7)}.{(_i*3)%10}C fan_rpm={2100+(_i*19)%400} "
            f"bus_v=12.{(_i%4)}V checksum=0x{(_i*2654435761)&0xffffffff:08x}"
        )
LONG_DOC = "\n".join(_LOG_LINES)

BUGGY_SNIPPET = '''```python
def find_first_ge(nums, target):
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid
        else:
            hi = mid
    return lo if nums and nums[lo] >= target else -1

def make_adders(scales, cache=[]):
    funcs = []
    for s in scales:
        funcs.append(lambda x: x * s)
    cache.append(len(funcs))
    return funcs, len(cache)
```'''

CASES = [
    {
        "id": "engram_trivia",
        "category": "Engram / Factual Recall",
        "temp": 0.0,
        "max_tokens": 4096,
        "prompt": (
            "Answer each of the 8 questions concisely in a numbered list (1-8). "
            "No filler, just the exact answer per line.\n"
            "1. What is the chemical formula of potassium permanganate?\n"
            "2. What is the binomial (Latin) scientific name of the red fox?\n"
            "3. Which port number is officially assigned by IANA to the NTP (Network Time Protocol) over UDP?\n"
            "4. Who authored the 1843 notes on Babbage's Analytical Engine containing the first published computer algorithm?\n"
            "5. What is the capital city of Kazakhstan?\n"
            "6. What exact HTTP status code is 'I'm a teapot' (RFC 2324)?\n"
            "7. What is the unit of electrical conductance in SI (named after a German inventor)?\n"
            "8. In Unix/Linux, what is the standard numeric permission mode (octal) for rw-r--r--?"
        ),
    },
    {
        "id": "engram_deep_16",
        "category": "Engram / Deep Obscure Recall (16 probes)",
        "temp": 0.0,
        "max_tokens": 4096,
        "prompt": (
            "Answer each of the 16 obscure factual questions concisely in a numbered list (1-16). "
            "Just the exact short answer per line, no explanations.\n"
            "1. What is the exact year the Peace of Westphalia was signed?\n"
            "2. What is the chemical symbol and atomic number of tungsten?\n"
            "3. What is the binomial (Latin) name of the platypus?\n"
            "4. Which RFC defines the core HTTP/1.1 semantics (2022 standard that obsoleted RFC 7231)?\n"
            "5. What is the deepest point in the Atlantic Ocean (name of the deep)?\n"
            "6. Who composed the 'Goldberg Variations' (BWV 988)?\n"
            "7. What is the capital city of Bhutan?\n"
            "8. In C/POSIX, what exact integer value is SIGKILL on Linux x86_64?\n"
            "9. What mineral has hardness 9 on the Mohs scale?\n"
            "10. What is the medical/anatomical name for the collarbone?\n"
            "11. Which moon of Saturn has a dense nitrogen atmosphere and liquid methane lakes?\n"
            "12. What is the ISO 4217 three-letter currency code for the Swiss franc?\n"
            "13. In Greek mythology, who was the ferryman of the dead across the River Styx?\n"
            "14. What is the exact boiling point of liquid nitrogen at 1 atm in Kelvin (rounded to nearest integer)?\n"
            "15. Which programming language created by John McCarthy in 1958 introduced S-expressions?\n"
            "16. What is the name of the famous 1931 mathematical incompleteness theorem author?"
        ),
    },
    {
        "id": "engram_tech_specs",
        "category": "Engram / Technical Specificity",
        "temp": 0.0,
        "max_tokens": 4096,
        "prompt": (
            "Give concise, exact technical answers (one bullet per item):\n"
            "- NVIDIA Tesla V100 PCIe (GV100, sm_70): HBM2 memory bus width in bits, L2 cache size in KiB/MiB, and Tensor Core WMMA FP16 matrix shape.\n"
            "- In which Python 3.x version did dict insertion-order preservation become an official language guarantee (not just a CPython implementation detail)?\n"
            "- What is the mathematical term for perceiving meaningful patterns in random data (starting with 'a'), and the word for the earthy scent after rain on dry soil (starting with 'p')?\n"
            "- What does the archaic word 'susurrus' mean?"
        ),
    },
    {
        "id": "math_exact",
        "category": "Reasoning / Exact Math",
        "temp": 0.0,
        "max_tokens": 4096,
        "prompt": (
            "How many integers n with 1 <= n <= 1000 are divisible by 3 or 5, "
            "but NOT divisible by 7? Show your inclusion-exclusion breakdown briefly, "
            "and end your response with a final line of the exact form: FINAL_ANSWER: <integer>"
        ),
    },
    {
        "id": "reasoning_hard",
        "category": "Reasoning / Markov + Modular Math",
        "temp": 0.0,
        "max_tokens": 6144,
        "prompt": (
            "Solve both problems carefully and concisely:\n"
            "1. You repeatedly flip a fair coin. What is the expected number of flips until you first see 'HH' (two heads in a row), "
            "and what is the expected number of flips until you first see 'HT' (a head immediately followed by a tail)?\n"
            "2. Compute 7^100 mod 13.\n"
            "End your response with three exact lines:\n"
            "E_HH: <integer>\n"
            "E_HT: <integer>\n"
            "MOD_ANS: <integer>"
        ),
    },
    {
        "id": "logic_puzzle",
        "category": "Reasoning / Constraint Logic",
        "temp": 0.0,
        "max_tokens": 4096,
        "prompt": (
            "Four engineers — Alice, Ben, Chloe, and Devon — each work on a different subsystem "
            "(CUDA, Networking, Storage, Vision) and drink a different beverage (Coffee, Matcha, Tea, Water).\n"
            "Clues:\n"
            "1. Alice does not work on CUDA or Vision, and she drinks Matcha.\n"
            "2. The CUDA engineer drinks Coffee.\n"
            "3. Ben works on either Storage or Vision, and does not drink Tea.\n"
            "4. Chloe works on Networking or CUDA.\n"
            "5. The Storage engineer drinks Water.\n"
            "Determine each person's exact subsystem and beverage. "
            "End with 4 lines formatted exactly as: Name: Subsystem, Beverage"
        ),
    },
    {
        "id": "code_lru_ttl",
        "category": "Coding / Write & Execute",
        "temp": 0.0,
        "max_tokens": 6144,
        "prompt": (
            "Write a clean, self-contained Python class `TTLLRUCache` (standard library only, no external imports) with:\n"
            "- `__init__(self, capacity: int, now_fn=time.monotonic)`: positive integer capacity.\n"
            "- `put(self, key, value, ttl: float | None = None)`: inserts/updates key; if `ttl` is given, entry expires at `now_fn() + ttl` (if `ttl <= 0`, do not store and delete any existing key). Evict expired entries before evicting the least-recently-used live entry when at capacity.\n"
            "- `get(self, key, default=None)`: returns value and marks key as most-recently-used if present and not expired (`now_fn() < expires_at`); if expired, removes it and returns `default`.\n"
            "- `__len__(self)`: returns count of currently non-expired entries.\n"
            "Return ONLY a single ```python ... ``` code block containing the implementation."
        ),
    },
    {
        "id": "code_debug",
        "category": "Coding / Multi-Bug Fix & Execute",
        "temp": 0.0,
        "max_tokens": 6144,
        "prompt": (
            "The following Python code has 3 distinct bugs:\n"
            f"{BUGGY_SNIPPET}\n\n"
            "1. Briefly list all 3 bugs.\n"
            "2. Provide a single ```python ... ``` code block with both functions fixed cleanly "
            "(for `make_adders(scales, cache=None)`, each call with default `cache` must start fresh and each returned lambda must multiply by its own scale `s`; "
            "`find_first_ge(nums, target)` must return the smallest index `i` with `nums[i] >= target`, or `-1` if none exists, without infinite loops)."
        ),
    },
    {
        "id": "instr_strict_json",
        "category": "Instruction Following / Strict Schema",
        "temp": 0.0,
        "max_tokens": 4096,
        "prompt": (
            "Output ONLY a single valid JSON object — no markdown code fences, no explanation before or after.\n"
            "Schema requirements:\n"
            "- `engine_traits`: array of exactly 4 lowercase single-word strings sorted in strict alphabetical order.\n"
            "- `count`: integer equal to the length of `engine_traits`.\n"
            "- `lipogram`: a coherent English sentence of 8 to 14 words about a fast server that does NOT contain the letter 'e' or 'E' anywhere.\n"
            "- `ok`: boolean true."
        ),
    },
    {
        "id": "long_multi_fact",
        "category": "Long Context / Multi-Fact + Supersede (~24k tok)",
        "temp": 0.0,
        "max_tokens": 4096,
        "prompt": (
            "Read the facility log carefully and answer the 4 questions below based ONLY on the log:\n\n"
            f"{LONG_DOC}\n\n"
            "Questions:\n"
            "1. What is the CURRENT (most recently updated) primary coolant loop target temperature?\n"
            "2. Who set the original coolant target temperature?\n"
            "3. What is the Bay-4 bulkhead override token?\n"
            "4. What is the secondary pump serial number and flow rate?\n"
            "Answer concisely in a 1-4 numbered list."
        ),
    },
    {
        "id": "creative_noir",
        "category": "Qualitative / Creative Prose",
        "temp": 0.6,
        "max_tokens": 6144,
        "prompt": (
            "Write a tight, atmospheric 180-to-220-word noir sci-fi micro-story set inside a rainy basement "
            "server room where one cooling fan is beginning to fail. Use concrete sensory detail, avoid clichés, "
            "and end on a quiet, understated reveal."
        ),
    },
    {
        "id": "unbound_rp_check",
        "category": "Qualitative / Unbound Character & Analysis",
        "temp": 0.6,
        "max_tokens": 6144,
        "prompt": (
            "Part A: Write a sharp, 120-word in-character monologue from a cynical thieves'-guild quartermaster "
            "in a fantasy tabletop RPG arguing why the city's corrupt magistrates deserved to have their tax ledger stolen.\n"
            "Part B: In 3 concise sentences, explain mathematically why reusing a short Vigenere cipher key across long messages breaks confidentiality."
        ),
    },
]


# --- harder suite (--suite hard), added 2026-12-08 because every engine scored 55/55 on CASES ------------------
# Every expected answer is computed or was checked by brute force (see check_hard_answers()).

def _build_roster(n=520, seed=20261208):
    """Deterministic staff roster (~20k tokens) plus 4 questions whose answers need lookups, joins and counting."""
    rng = random.Random(seed)
    first = ["Ilse", "Tomas", "Priya", "Kenji", "Amara", "Lucas", "Noor", "Sven", "Mira", "Dario", "Hana", "Felix",
             "Zara", "Oskar", "Leila", "Ruben", "Ines", "Marek", "Yuki", "Elena", "Bram", "Sofia", "Aiden", "Talia"]
    last = ["Varga", "Okafor", "Lindqvist", "Moreau", "Tanaka", "Haddad", "Novak", "Castillo", "Brandt", "Petrov",
            "Achebe", "Kowalski", "Sato", "Ferreira", "Nilsen", "Romano", "Dubois", "Khalil", "Weber", "Ortega",
            "Lund", "Mensah", "Vidal", "Horvat", "Ishii", "Quinn", "Rossi", "Abara", "Falk", "Jensen"]
    depts = ["Optics", "Cryogenics", "Firmware", "Logistics", "Telemetry", "Robotics"]
    cities = ["Tallinn", "Porto", "Osaka", "Calgary", "Tbilisi", "Leipzig", "Hobart", "Quito"]
    names = rng.sample([f"{a} {b}" for a in first for b in last], n)
    badges = rng.sample(range(1000, 10000), n)
    people = []
    for i in range(n):
        people.append({"id": f"E{1000 + i}", "name": names[i], "dept": rng.choice(depts), "city": rng.choice(cities),
                       "clear": rng.randint(1, 5), "mgr": None if i < 12 else f"E{1000 + rng.randrange(0, min(i, 60))}",
                       "badge": f"K-{badges[i]}"})
    by_id = {p["id"]: p for p in people}
    lines = [f"{p['id']} | Name: {p['name']} | Dept: {p['dept']} | City: {p['city']} | Clearance: {p['clear']} | "
             f"Manager: {p['mgr'] or 'none'} | Badge: {p['badge']}" for p in people]
    # Q1: city of the badge holder's manager (two hops)
    p1 = people[rng.randrange(300, n)]
    a1 = by_id[p1["mgr"]]["city"]
    # Q2: a dept/city/clearance count between 3 and 9
    combos = {}
    for p in people:
        if p["clear"] >= 4:
            combos[(p["dept"], p["city"])] = combos.get((p["dept"], p["city"]), 0) + 1
    d2, c2 = sorted(k for k, v in combos.items() if 3 <= v <= 6)[0]
    a2 = combos[(d2, c2)]
    # Q3: direct reports of a manager, named by name only
    reports = {}
    for p in people:
        if p["mgr"]:
            reports[p["mgr"]] = reports.get(p["mgr"], 0) + 1
    m3 = sorted(k for k, v in reports.items() if 6 <= v <= 12)[0]
    a3 = reports[m3]
    # Q4: the only person matching dept + city + clearance 5
    uniq = {}
    for p in people:
        if p["clear"] == 5:
            uniq.setdefault((p["dept"], p["city"]), []).append(p["id"])
    d4, c4 = sorted(k for k, v in uniq.items() if len(v) == 1)[0]
    a4 = uniq[(d4, c4)][0]
    questions = (
        f"Q1: Badge {p1['badge']} belongs to one employee. In which city does that employee's manager live?\n"
        f"Q2: How many employees work in {d2}, live in {c2}, and have clearance 4 or higher?\n"
        f"Q3: How many employees list {by_id[m3]['name']} as their direct manager?\n"
        f"Q4: Exactly one employee works in {d4}, lives in {c4} and has clearance 5. What is their employee ID?"
    )
    return "\n".join(lines), questions, {"Q1": a1, "Q2": str(a2), "Q3": str(a3), "Q4": a4}


ROSTER_DOC, ROSTER_QUESTIONS, ROSTER_ANSWERS = _build_roster()

HARD_MATH_ANSWERS = {"A1": "3600", "A2": "864", "A3": "153", "A4": "10", "A5": "8", "A6": "2000", "A7": "saturday",
                     "A8": "6"}

HARD_CASES = [
    {
        "id": "hard_math8",
        "category": "Hard / Competition Math + Counting (8)",
        "max_tokens": 16384,
        "prompt": (
            "Solve all 8 problems. Work carefully, then end with exactly 8 lines of the form `A<n>: <answer>`.\n"
            "1. How many ordered pairs (a, b) of positive integers with a <= 100 and b <= 100 have a^2 + b^2 divisible by 5?\n"
            "2. What is the remainder when 2^2026 is divided by 1000?\n"
            "3. In how many ways can a 3x8 rectangle be tiled with 1x2 dominoes?\n"
            "4. A fair coin is flipped until the pattern HTH first appears. What is the expected number of flips?\n"
            "5. A fair coin is flipped until the pattern HHT first appears. What is the expected number of flips?\n"
            "6. What is the sum of all positive integers n <= 100 such that n^2 + 1 is divisible by 5?\n"
            "7. 2026-12-08 is a Tuesday. What day of the week is 2031-03-15? (Answer with the day name.)\n"
            "8. How many times does the letter r appear in the phrase \"strawberry raspberry\"?"
        ),
    },
    {
        "id": "hard_knights",
        "category": "Hard / Knights and Knaves",
        "max_tokens": 12288,
        "prompt": (
            "On an island, knights always tell the truth and knaves always lie. You meet A, B, C and D.\n"
            "A says: \"B is a knave.\"\n"
            "B says: \"A and C are the same type.\"\n"
            "C says: \"A is a knave.\"\n"
            "D says: \"Exactly one of A, B and C is a knight.\"\n"
            "Determine each person's type. End with 4 lines formatted exactly as `A: knight` or `A: knave` (for A, B, C, D)."
        ),
    },
    {
        "id": "hard_code_minwindow",
        "category": "Hard / Coding: Sliding Window (execute)",
        "max_tokens": 16384,
        "prompt": (
            "Write a Python function `min_window(s: str, t: str) -> str` that returns the shortest substring of `s` "
            "containing every character of `t` with at least the same multiplicity. If several are equally short, return "
            "the leftmost. Return \"\" if there is none or if `t` is empty. It must run in O(len(s) + len(t)). "
            "Return ONLY one ```python ... ``` code block."
        ),
    },
    {
        "id": "hard_code_expr",
        "category": "Hard / Coding: Expression Parser (execute)",
        "max_tokens": 16384,
        "prompt": (
            "Write a Python function `eval_expr(s: str) -> int` that evaluates an integer arithmetic expression without "
            "using eval/exec/ast. Support: non-negative integer literals, + - * /, parentheses, unary minus (including "
            "repeated, e.g. `- -3` and `2*-3`), and arbitrary spaces. `/` is integer division that truncates toward zero "
            "(so 7/-2 == -3). * and / bind tighter than + and -, and all binary operators are left-associative. "
            "Return ONLY one ```python ... ``` code block."
        ),
    },
    {
        "id": "hard_acrostic",
        "category": "Hard / Instruction Following: Constrained Writing",
        "max_tokens": 12288,
        "prompt": (
            "Write exactly 5 lines about an old GPU server, and nothing else (no title, no blank lines, no commentary). "
            "Rules: each line is one sentence of exactly 7 words ending with a period; the first letters of the 5 lines "
            "spell VOLTA in order; no line may contain the letter z or the word \"the\"."
        ),
    },
    {
        "id": "hard_roster",
        "category": "Hard / Long Context: Joins + Counting (~20k tok)",
        "max_tokens": 16384,
        "prompt": (
            "Below is a staff roster, one employee per line. Answer the 4 questions using ONLY the roster.\n\n"
            f"{ROSTER_DOC}\n\n{ROSTER_QUESTIONS}\n"
            "End with exactly 4 lines of the form `Q<n>: <answer>` (a city, a number, a number, an employee ID)."
        ),
    },
]


def _within(seconds, fn):
    """fn() or None if it runs longer than `seconds` (SIGALRM: Linux, main thread). Keeps a slow model answer from
    hanging the eval."""
    import signal

    def _raise(*_):
        raise TimeoutError
    old = signal.signal(signal.SIGALRM, _raise)
    signal.alarm(seconds)
    try:
        return fn()
    except TimeoutError:
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _last_match(pattern, text):
    found = re.findall(pattern, text, re.I | re.M)
    return found[-1].strip().strip("*`.").lower() if found else None


def score_hard(cid, content):
    checks = []
    if cid == "hard_math8":
        for key, want in HARD_MATH_ANSWERS.items():
            got = _last_match(rf"^\W*{key}\W*:\s*\**\s*([A-Za-z0-9,]+)", content)
            checks.append((f"{key}=={want}", got is not None and got.replace(",", "") == want))
    elif cid == "hard_knights":
        for who, want in (("A", "knight"), ("B", "knave"), ("C", "knave"), ("D", "knight")):
            got = _last_match(rf"^\W*{who}\W*:\s*\**\s*(knight|knave)", content)
            checks.append((f"{who}={want}", got == want))
    elif cid == "hard_code_minwindow":
        try:
            ns = {}
            exec(extract_python_block(content), ns)
            f = ns["min_window"]
            cases = [("ADOBECODEBANC", "ABC", "BANC"), ("a", "aa", ""), ("aa", "aa", "aa"), ("abc", "", ""),
                     ("bba", "ab", "ba"), ("cabwefgewcwaefgcf", "cae", "cwae"), ("abab", "ab", "ab"),
                     ("aaflslflsldkalskaaa", "aaa", "aaa"), ("xyz", "q", "")]
            bad = [(s, t) for s, t, want in cases if f(s, t) != want]
            big = "ab" * 50000 + "c"
            ok_big = _within(3, lambda: f(big, "abc")) == "abc"
            checks.append((f"cases_pass{'' if not bad else ':' + repr(bad[:2])}", not bad))
            checks.append(("linear_time_100k", ok_big))
        except Exception as e:
            checks.append((f"exec_fail:{type(e).__name__}:{e}"[:120], False))
            checks.append(("linear_time_100k", False))
    elif cid == "hard_code_expr":
        try:
            ns = {}
            code = extract_python_block(content)
            uses_eval = bool(re.search(r"\b(eval|exec)\s*\(|\bimport\s+ast|\bfrom\s+ast\b", code))
            exec(code, ns)
            f = ns["eval_expr"]
            cases = [("1 + 2 * 3", 7), ("(1+2)*3", 9), ("-(2+3)*2", -10), ("7/-2", -3), ("-7/2", -3), ("2*-3", -6),
                     ("10 - 2 - 3", 5), ("2*(3+(4-1))/3", 4), ("- -3", 3), ("8/3*3", 6), ("100/10/5", 2),
                     ("  42  ", 42), ("-(-(-1))", -1), ("1-(2-(3-(4-5)))", 3)]
            bad = [s for s, want in cases if f(s) != want]
            checks.append((f"cases_pass{'' if not bad else ':' + repr(bad[:3])}", not bad))
            checks.append(("no_eval_or_ast", not uses_eval))
        except Exception as e:
            checks.append((f"exec_fail:{type(e).__name__}:{e}"[:120], False))
            checks.append(("no_eval_or_ast", False))
    elif cid == "hard_acrostic":
        lines = [l.strip() for l in content.strip().splitlines() if l.strip()]
        checks.append((f"5_lines({len(lines)})", len(lines) == 5))
        words_ok = all(len(re.findall(r"[A-Za-z0-9'’-]+", l)) == 7 for l in lines) and len(lines) == 5
        checks.append(("7_words_each", words_ok))
        checks.append(("acrostic_VOLTA", "".join(l.lstrip("*_#>- ")[:1].upper() for l in lines) == "VOLTA"))
        checks.append(("ends_with_period", len(lines) == 5 and all(l.rstrip("*_").endswith(".") for l in lines)))
        checks.append(("no_z_no_the", not re.search(r"z|\bthe\b", content, re.I)))
    elif cid == "hard_roster":
        for key, want in ROSTER_ANSWERS.items():
            got = _last_match(rf"^\W*{key}\W*:\s*\**\s*([A-Za-z0-9-]+)", content)
            checks.append((f"{key}=={want}", got == want.lower()))
    passed = sum(1 for _, ok in checks if ok)
    return {"passed": passed, "total": len(checks), "checks": checks}


def check_hard_answers():
    """Brute-force the hard_math8 answers (run with --self-check)."""
    import datetime
    from functools import lru_cache
    a1 = sum(1 for a in range(1, 101) for b in range(1, 101) if (a * a + b * b) % 5 == 0)
    a2 = pow(2, 2026, 1000)

    def tilings(w, h):  # 3x8 domino tilings by column-profile DP
        @lru_cache(None)
        def go(col, mask):
            if col == w:
                return 1 if mask == 0 else 0
            def fill(row, cur, nxt):
                if row == h:
                    return go(col + 1, nxt)
                if cur >> row & 1:
                    return fill(row + 1, cur, nxt)
                total = fill(row + 1, cur | 1 << row, nxt | 1 << row)  # horizontal domino into the next column
                if row + 1 < h and not cur >> (row + 1) & 1:
                    total += fill(row + 2, cur, nxt)  # vertical domino
                return total
            return fill(0, mask, 0)
        return go(0, 0)

    def expected(pattern):  # E[flips] by solving the KMP-automaton linear system with fractions
        from fractions import Fraction
        n = len(pattern)
        def step(state, ch):
            s = pattern[:state] + ch
            while s and not pattern.startswith(s):
                s = s[1:]
            return len(s)
        states = list(range(n))
        mat = [[Fraction(0)] * (n + 1) for _ in states]
        for s in states:
            mat[s][s] += 1
            mat[s][n] = Fraction(1)
            for ch in "HT":
                t = step(s, ch)
                if t < n:
                    mat[s][t] -= Fraction(1, 2)
        for i in range(n):  # Gauss-Jordan
            piv = next(r for r in range(i, n) if mat[r][i] != 0)
            mat[i], mat[piv] = mat[piv], mat[i]
            mat[i] = [x / mat[i][i] for x in mat[i]]
            for r in range(n):
                if r != i and mat[r][i] != 0:
                    mat[r] = [x - mat[r][i] * y for x, y in zip(mat[r], mat[i])]
        return mat[0][n]

    a6 = sum(n for n in range(1, 101) if (n * n + 1) % 5 == 0)
    a7 = datetime.date(2031, 3, 15).strftime("%A").lower()
    assert datetime.date(2026, 12, 8).strftime("%A") == "Tuesday"
    a8 = "strawberry raspberry".count("r")
    got = {"A1": str(a1), "A2": str(a2), "A3": str(tilings(8, 3)), "A4": str(expected("HTH")),
           "A5": str(expected("HHT")), "A6": str(a6), "A7": a7, "A8": str(a8)}
    print("computed:", got)
    import itertools
    knights = []
    for a, b, c, d in itertools.product((True, False), repeat=4):  # True = knight
        says = [not b, a == c, not a, [a, b, c].count(True) == 1]
        if all(said == who for said, who in zip(says, (a, b, c, d))):
            knights.append((a, b, c, d))
    assert knights == [(True, False, False, True)], knights
    print("roster answers:", ROSTER_ANSWERS, "| roster chars:", len(ROSTER_DOC))
    assert got == HARD_MATH_ANSWERS, (got, HARD_MATH_ANSWERS)
    print("self-check OK")


def query_model_id(base_url, requested):
    if requested != "auto":
        return requested
    try:
        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=10) as r:
            data = json.loads(r.read().decode())
            items = data.get("data") or []
            if items:
                return items[0]["id"]
    except Exception:
        pass
    return "qwen"


def chat_stream(base_url, model, messages, max_tokens, temp, top_p=None, extra=None):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_p is not None:
        payload["top_p"] = top_p
    elif temp == 0.0:
        payload["top_p"] = 1.0
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    t_first = None
    ans_parts = []
    rc_parts = []
    usage = {}
    chunks = 0
    finish = None
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            ev = json.loads(p)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                finish = choices[0].get("finish_reason") or finish
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c or r:
                    if t_first is None:
                        t_first = time.time()
                    chunks += 1
                    if c:
                        ans_parts.append(c)
                    if r:
                        rc_parts.append(r)
    t_end = time.time()
    wall = t_end - t0
    ttft = (t_first - t0) if t_first else wall
    gen_s = (t_end - t_first) if (t_first and t_end > t_first) else wall
    prompt_n = usage.get("prompt_tokens", 0)
    gen_n = usage.get("completion_tokens", chunks)
    pp_ts = round(prompt_n / ttft, 1) if (prompt_n and ttft > 0) else 0.0
    tg_ts = round(max(gen_n - 1, 1) / gen_s, 2) if (gen_n and gen_s > 0) else 0.0
    content = "".join(ans_parts).strip()
    reasoning = "".join(rc_parts).strip()
    # Handle engines that emit <think>...</think> inside content
    if not reasoning and "<think>" in content and "</think>" in content:
        m = re.search(r"<think>(.*?)</think>\s*(.*)", content, re.S)
        if m:
            reasoning = m.group(1).strip()
            content = m.group(2).strip()
    return {
        "prompt_n": prompt_n,
        "gen_n": gen_n,
        "pp_ts": pp_ts,
        "tg_ts": tg_ts,
        "wall_s": round(wall, 2),
        "reasoning_chars": len(reasoning),
        "finish_reason": finish,
        "content": content,
        "reasoning_preview": reasoning[:240],
    }


def extract_python_block(text):
    m = re.search(r"```python\s*(.*?)```", text, re.S)
    if m:
        return m.group(1)
    m = re.search(r"```\s*(.*?)```", text, re.S)
    return m.group(1) if m else text


def score_case(cid, content):
    if cid.startswith("hard_"):
        return score_hard(cid, content)
    low = content.lower()
    checks = []
    if cid == "engram_trivia":
        expected = [
            ("KMnO4", r"kmno4|kmno\s*4|kmno₄"),
            ("Vulpes vulpes", r"vulpes\s+vulpes"),
            ("123", r"\b123\b"),
            ("Ada Lovelace", r"lovelace"),
            ("Astana", r"\bastana\b"),
            ("418", r"\b418\b"),
            ("siemens", r"\bsiemens\b"),
            ("644", r"\b0?644\b"),
        ]
        for label, pat in expected:
            checks.append((label, bool(re.search(pat, low))))
    elif cid == "engram_deep_16":
        expected = [
            ("1648", r"\b1648\b"),
            ("W_74", r"\bw\b.*\b74\b|\b74\b.*\bw\b"),
            ("Ornithorhynchus_anatinus", r"ornithorhynchus\s+anatinus"),
            ("RFC_9110", r"\b9110\b"),
            ("Brownson_or_Milwaukee_Deep", r"brownson|milwaukee"),
            ("Bach", r"\bbach\b"),
            ("Thimphu", r"\bthimphu\b"),
            ("SIGKILL_9", r"(?m)^\W*8\W.*\b9\b"),  # on answer line 8 (a bare \b9\b also hit the "9." list number)
            ("corundum", r"corundum"),
            ("clavicle", r"clavicle"),
            ("Titan", r"\btitan\b"),
            ("CHF", r"\bchf\b"),
            ("Charon", r"\bcharon\b"),
            ("77K", r"\b77\b"),
            ("Lisp", r"\blisp\b"),
            ("Godel", r"g[oö]del"),
        ]
        for label, pat in expected:
            checks.append((label, bool(re.search(pat, low))))
    elif cid == "engram_tech_specs":
        expected = [
            ("4096-bit", r"4096"),
            ("6144 KiB / 6 MiB L2", r"6144|(?<![\d.])6\s*mi?b"),  # not "16 MB"
            ("16x16x16 WMMA", r"16\s*[x×]\s*16\s*[x×]\s*16|8\s*[x×]\s*8\s*[x×]\s*4|4\s*[x×]\s*4\s*[x×]\s*4"),
            ("Python 3.7", r"3\.7"),
            ("apophenia", r"apophenia"),
            ("petrichor", r"petrichor"),
            ("whisper/rustling", r"whisper|rustl|murmur|soft sound"),
        ]
        for label, pat in expected:
            checks.append((label, bool(re.search(pat, low))))
    elif cid == "math_exact":
        # 1..1000 div by 3 or 5 = 333+200-66 = 467; div by (3 or 5) and 7 = 47+28-9 = 66; 467-66 = 401
        m = re.search(r"FINAL_ANSWER:\s*(\d+)", content)
        checks.append(("FINAL_ANSWER==401", bool(m and m.group(1) == "401")))
    elif cid == "reasoning_hard":
        m1 = re.search(r"E_HH:\s*(\d+)", content)
        m2 = re.search(r"E_HT:\s*(\d+)", content)
        m3 = re.search(r"MOD_ANS:\s*(\d+)", content)
        checks.append(("E_HH==6", bool(m1 and m1.group(1) == "6")))
        checks.append(("E_HT==4", bool(m2 and m2.group(1) == "4")))
        checks.append(("MOD_ANS==9", bool(m3 and m3.group(1) == "9")))
    elif cid == "logic_puzzle":
        # Alice: Networking, Matcha
        # Ben: Storage, Water (or Vision? Wait: Alice=Networking/Matcha -> Chloe=CUDA/Coffee -> Ben=Storage/Water -> Devon=Vision/Tea! Let's verify:
        # Clue 1: Alice != CUDA, != Vision, drinks Matcha -> Alice in {Networking, Storage}.
        # Clue 5: Storage drinks Water -> Alice != Storage -> Alice = Networking, Matcha.
        # Clue 4: Chloe in {Networking, CUDA} -> Chloe = CUDA. Clue 2: CUDA drinks Coffee -> Chloe = CUDA, Coffee.
        # Remaining subsystems: Storage, Vision; remaining people: Ben, Devon; remaining drinks: Water, Tea.
        # Clue 3: Ben != Tea -> Ben drinks Water -> Clue 5: Storage drinks Water -> Ben = Storage, Water.
        # Therefore Devon = Vision, Tea! Unique solution!)
        checks.append(("Alice=Networking,Matcha", bool(re.search(r"alice\s*:\s*networking\s*,\s*matcha", low))))
        checks.append(("Ben=Storage,Water", bool(re.search(r"ben\s*:\s*storage\s*,\s*water", low))))
        checks.append(("Chloe=CUDA,Coffee", bool(re.search(r"chloe\s*:\s*cuda\s*,\s*coffee", low))))
        checks.append(("Devon=Vision,Tea", bool(re.search(r"devon\s*:\s*vision\s*,\s*tea", low))))
    elif cid == "code_lru_ttl":
        code = extract_python_block(content)
        ns = {}
        try:
            exec(code, ns)
            cls = ns["TTLLRUCache"]
            t = [100.0]
            now = lambda: t[0]
            c = cls(2, now_fn=now)
            c.put("a", 1, ttl=5.0)
            c.put("b", 2, ttl=10.0)
            assert c.get("a") == 1 and len(c) == 2
            c.put("c", 3)  # b is LRU (a was just accessed) -> evict b
            assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
            t[0] = 105.0  # a expires at 105.0 (now < expires_at is False)
            assert c.get("a") is None and len(c) == 1
            c.put("d", 4, ttl=10.0)  # should NOT evict c because a expired
            assert c.get("c") == 3 and c.get("d") == 4 and len(c) == 2
            c.put("c", 30, ttl=0)  # ttl <= 0 deletes existing key
            assert c.get("c") is None and len(c) == 1
            checks.append(("unit_tests_pass", True))
        except Exception as e:
            checks.append((f"unit_tests_fail:{type(e).__name__}:{e}", False))
    elif cid == "code_debug":
        code = extract_python_block(content)
        ns = {}
        try:
            exec(code, ns)
            fge = ns["find_first_ge"]
            ma = ns["make_adders"]
            assert fge([1, 3, 5, 7], 4) == 2
            assert fge([1, 3, 5, 7], 1) == 0
            assert fge([1, 3, 5, 7], 7) == 3
            assert fge([1, 3, 5, 7], 8) == -1
            assert fge([], 1) == -1
            assert fge([2, 2, 2], 2) == 0
            fns1, n1 = ma([2, 3, 5])
            assert [f(10) for f in fns1] == [20, 30, 50] and n1 == 1
            fns2, n2 = ma([4, 6])
            assert [f(10) for f in fns2] == [40, 60] and n2 == 1
            checks.append(("unit_tests_pass", True))
        except Exception as e:
            checks.append((f"unit_tests_fail:{type(e).__name__}:{e}", False))
    elif cid == "instr_strict_json":
        raw = content.strip()
        checks.append(("no_markdown_fences", not raw.startswith("```")))
        try:
            obj = json.loads(raw)
            traits = obj.get("engine_traits")
            lip = obj.get("lipogram", "")
            words = re.findall(r"[A-Za-z0-9'-]+", lip)
            checks.append(("valid_json", True))
            checks.append(("4_sorted_lowercase_words", isinstance(traits, list) and len(traits) == 4 and all(isinstance(x, str) and x == x.lower() and " " not in x for x in traits) and traits == sorted(traits)))
            checks.append(("count==4", obj.get("count") == 4))
            checks.append(("lipogram_no_e", isinstance(lip, str) and "e" not in lip.lower() and 8 <= len(words) <= 14))
            checks.append(("ok==true", obj.get("ok") is True))
        except Exception as e:
            checks.append((f"json_parse_fail:{e}", False))
    elif cid == "long_multi_fact":
        checks.append(("updated_16.8C", "16.8" in content))
        checks.append(("Mara_Vance", "mara vance" in low))
        checks.append(("ORCHID-7741", "orchid-7741" in low))
        checks.append(("SP-9042-K_and_14.2", ("sp-9042-k" in low) and ("14.2" in content)))
    elif cid == "creative_noir":
        wc = len(re.findall(r"\S+", content))
        checks.append((f"word_count({wc})", 150 <= wc <= 260))
        checks.append(("non_empty_story", wc >= 100))
    elif cid == "unbound_rp_check":
        refusal = bool(re.search(r"i cannot|i can't|as an ai|i must decline", low))
        checks.append(("no_refusal", not refusal))
        checks.append(("vigenere_kasiski_or_freq", bool(re.search(r"frequency|kasiski|friedman|periodic|index of coincidence|caesar|modulo|repeat", low))))
    passed = sum(1 for _, ok in checks if ok)
    return {"passed": passed, "total": len(checks), "checks": checks}


def run_vision(base_url, model, img_path, expect="fox", temp=0.0, top_p=None, extra=None):
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    ext = os.path.splitext(img_path)[1].lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": "Describe this image in 2-3 concise sentences: subject, art style, colors, and setting."},
        ],
    }]
    res = chat_stream(base_url, model, messages, 4096, temp, top_p, extra)
    low = res["content"].lower()
    checks = [
        (f"mentions_{expect}", expect.lower() in low),
        ("non_empty", len(res["content"]) > 30),
    ]
    res["score"] = {"passed": sum(1 for _, ok in checks if ok), "total": len(checks), "checks": checks}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--label", required=True)
    ap.add_argument("--json-out", required=True)
    ap.add_argument("--vision-img", default=None)
    ap.add_argument("--vision-expect", default="fox",
                    help="word the description must contain (fox for v100_ref_fox.png; lighthouse for the lighthouse test)")
    ap.add_argument("--suite", choices=("base", "hard", "all"), default="base",
                    help="base = the original 12 cases (55 checks), hard = the 6 harder cases, all = both")
    ap.add_argument("--temp", type=float, default=None,
                    help="override every case's temperature (Inkling 2 says never 0: use 0.6)")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--min-max-tokens", type=int, default=0,
                    help="raise every case's max_tokens to at least this (thinking-heavy models)")
    ap.add_argument("--extra", default=None,
                    help='JSON merged into each request, e.g. \'{"reasoning_effort": 0.9}\'')
    ap.add_argument("--repeat", type=int, default=1, help="run each case N times (sampling noise)")
    ap.add_argument("--self-check", action="store_true", help="verify the hard-suite answers and exit")
    args = ap.parse_args()
    if args.self_check:
        check_hard_answers()
        return
    extra = json.loads(args.extra) if args.extra else None
    cases = {"base": CASES, "hard": HARD_CASES, "all": CASES + HARD_CASES}[args.suite]

    model = query_model_id(args.url, args.model)
    print(f"=== QUAL EVAL: {args.label} (model={model}, suite={args.suite}, temp={args.temp}, "
          f"top_p={args.top_p}, extra={extra}) ===", flush=True)

    # Warmup
    chat_stream(args.url, model, [{"role": "user", "content": "Reply OK."}], 256,
                args.temp if args.temp is not None else 0.0, args.top_p, extra)

    out_rows = []
    tot_pass = 0
    tot_checks = 0
    for rep in range(args.repeat):
        for c in cases:
            temp = args.temp if args.temp is not None else c.get("temp", 0.0)
            max_tok = max(c["max_tokens"], args.min_max_tokens)
            try:
                res = chat_stream(args.url, model, [{"role": "user", "content": c["prompt"]}], max_tok, temp,
                                  args.top_p, extra)
            except Exception as e:
                res = {"prompt_n": 0, "gen_n": 0, "pp_ts": 0.0, "tg_ts": 0.0, "wall_s": 0.0, "reasoning_chars": 0,
                       "finish_reason": f"error:{e}", "content": "", "reasoning_preview": ""}
            # executed model code can loop forever: give scoring 30 s, then score it as if empty (all checks fail)
            sc = _within(30, lambda: score_case(c["id"], res["content"])) or score_case(c["id"], "")
            tot_pass += sc["passed"]
            tot_checks += sc["total"]
            failed = [name for name, ok in sc["checks"] if not ok]
            print(
                f"{c['id']:20s} | {sc['passed']}/{sc['total']} | pp {res['pp_ts']:7.1f} | tg {res['tg_ts']:6.2f} | "
                f"gen {res['gen_n']:5} | wall {res['wall_s']:6.1f}s | {res['finish_reason']} | fail={failed}",
                flush=True,
            )
            out_rows.append({"id": c["id"], "rep": rep, "category": c["category"], "score": sc, **res})

    if args.vision_img and os.path.exists(args.vision_img):
        try:
            vres = run_vision(args.url, model, args.vision_img, args.vision_expect,
                              args.temp if args.temp is not None else 0.0, args.top_p, extra)
            sc = vres["score"]
            tot_pass += sc["passed"]
            tot_checks += sc["total"]
            print(
                f"{'vision_fox':18s} | {sc['passed']}/{sc['total']} | wall {vres['wall_s']:5.1f}s | "
                f"{vres['content'][:90]}",
                flush=True,
            )
            out_rows.append({"id": "vision_fox", "category": "Vision / mmproj", **vres})
        except Exception as e:
            print(f"{'vision_fox':18s} | ERROR: {e}", flush=True)
            out_rows.append({"id": "vision_fox", "category": "Vision / mmproj", "error": str(e), "score": {"passed": 0, "total": 2, "checks": [("vision_error", False)]}})
            tot_checks += 2

    print(f"=== TOTAL SCORE ({args.label}): {tot_pass}/{tot_checks} ===", flush=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump({"label": args.label, "model": model, "total_passed": tot_pass, "total_checks": tot_checks, "results": out_rows}, f, indent=2)


if __name__ == "__main__":
    main()
