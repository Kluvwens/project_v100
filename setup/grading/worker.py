"""Image entry point only. Never invoke on the inference host."""
import contextlib
import json
import os
import re
import sys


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


def run(cid, code):
    checks = []
    if cid == "humaneval":
        try:
            exec(code, {})
            checks.append(("passed", True))
        except BaseException as e:
            checks.append((type(e).__name__, False))
    elif cid == "hard_code_minwindow":
        try:
            ns = {}
            exec(code, ns)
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
    elif cid == "code_lru_ttl":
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
    return checks


if __name__ == "__main__":
    if os.path.realpath(__file__) != "/worker.py" or os.geteuid() != 65534:
        raise SystemExit("run via grade_sandbox only")
    request = json.load(sys.stdin)
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        result = run(*request)
    print(json.dumps(result))
