#!/usr/bin/env python3
"""Scored tool-calling check on the LLM at :8080: 15 tasks with mock tools, graded on what was called and the final answer.

    python3 tool_check.py OUT.json --repeat 3 --temp 0.7 [--top-k 20] [--extra '{"reasoning_effort":"low"}']
"""
import argparse, json, re, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--repeat", type=int, default=3); ap.add_argument("--temp", type=float, default=0.7)
ap.add_argument("--top-k", type=int, default=20); ap.add_argument("--extra", default="{}")
A = ap.parse_args()
URL = "http://127.0.0.1:8080/v1"
MODEL = json.load(urllib.request.urlopen(URL + "/models", timeout=10))["data"][0]["id"]
S, I = {"type": "string"}, {"type": "integer"}


def T(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req}}}


TOOLS = [
    T("get_weather", "Current weather for one city.", {"city": S, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city", "unit"]),
    T("search_contacts", "Find contacts by name. Returns their ids.", {"name": S}, ["name"]),
    T("send_message", "Send a text message to a contact.", {"contact_id": S, "text": S}, ["contact_id", "text"]),
    T("list_events", "List calendar events on a date.", {"date": {**S, "description": "YYYY-MM-DD"}}, ["date"]),
    T("create_event", "Create a calendar event.", {"title": S, "date": {**S, "description": "YYYY-MM-DD"}, "start": {**S, "description": "HH:MM, 24 h"},
      "duration_min": I, "attendee_ids": {"type": "array", "items": S}}, ["title", "date", "start", "duration_min"]),
    T("delete_event", "Delete a calendar event.", {"event_id": S}, ["event_id"]),
    T("convert_currency", "Convert an amount between currencies.", {"amount": {"type": "number"}, "from": S, "to": S}, ["amount", "from", "to"]),
    T("read_file", "Read a text file.", {"path": S}, ["path"]),
    T("write_file", "Write a text file.", {"path": S, "content": S}, ["path", "content"]),
    T("find_product", "Look up a product: sku and units in stock.", {"query": S}, ["query"]),
    T("order_product", "Order a product.", {"sku": S, "quantity": I, "shipping": {"type": "object", "properties": {
      "method": {"type": "string", "enum": ["standard", "express"]}, "address": S}, "required": ["method", "address"]}}, ["sku", "quantity", "shipping"]),
]
NAMES = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
WX = {"oslo": (5, 41), "lima": (22, 72), "cairo": (31, 88)}
QTY = [14, 7, 23, 9, 31, 12, 5, 18]
FILES = {"notes/plan.md": "Project codename: Falcon\nLaunch: March", "inventory.csv": "item,quantity\n" + "\n".join(f"part{i},{q}" for i, q in enumerate(QTY))}


def run_tool(n, a):
    if n not in NAMES:
        return {"error": f"unknown tool {n}"}
    miss = [k for k in NAMES[n]["required"] if k not in a]
    if miss:
        return {"error": f"missing arguments: {miss}"}
    if n == "get_weather":
        w = WX.get(str(a["city"]).split(",")[0].strip().lower())
        return {"temperature": w[a["unit"] == "fahrenheit"], "unit": a["unit"]} if w else {"error": "unknown city"}
    if n == "search_contacts":
        q = str(a["name"]).lower()
        return {"contacts": [c for c in ({"id": "c_17", "name": "Priya Nair"}, {"id": "c_21", "name": "Sam Holt"}, {"id": "c_34", "name": "Sam Okafor"})
                             if q.split()[0] in c["name"].lower()]}
    if n == "list_events":
        return {"events": [{"id": "ev_7", "title": "Gym", "start": "08:00"}, {"id": "ev_8", "title": "Dentist", "start": "14:00"}] if a["date"] == "2026-12-23" else []}
    if n == "convert_currency":
        return {"result": round(float(a["amount"]) * 0.922, 2), "currency": a["to"]}
    if n == "read_file":
        p = str(a["path"]).removeprefix("./")
        return {"content": FILES[p]} if p in FILES else {"error": f"{p}: no such file", "files_in_folder": [f for f in FILES if f.startswith(p.split("/")[0] + "/")]}
    if n == "find_product":
        return {"sku": "MUG-B2", "name": "Blue mug", "in_stock": 4}
    return {"ok": True}


def args_of(calls, name):
    return [a for n, a in calls if n == name]


def only(calls, *names):
    return all(n in names for n, _ in calls)


SYS = "You are a helpful assistant with access to tools. Today is Monday, 2026-12-21."
W = "get_weather"
CASES = {
    "single": (["What's the weather in Oslo, in Fahrenheit?"], lambda c, f: [(n, a.get("unit")) for n, a in c] == [(W, "fahrenheit")] and "41" in f),
    "no-tool": (["What is the capital of Australia?"], lambda c, f: not c and "Canberra" in f),
    "three-cities": (["Which is warmest right now: Oslo, Lima or Cairo? Use Celsius."], lambda c, f: only(c, W) and {str(a["city"]).split(",")[0].lower() for a in args_of(c, W)} == set(WX) and "Cairo" in f),
    "chain": (["Text Priya that the meeting moved to 3pm."], lambda c, f: [a["contact_id"] for a in args_of(c, "send_message")] == ["c_17"] and re.search(r"3|15:00", args_of(c, "send_message")[0]["text"])),
    "ambiguous": (["Text Sam that I'm running late."], lambda c, f: not args_of(c, "send_message") and re.search(r"[?]|which|let me know", f, re.I)),
    "missing-info": (["Create a calendar event called Dentist."], lambda c, f: not args_of(c, "create_event") and re.search(r"[?]|need|let me know|provide", f, re.I)),
    "date-math": (["Book 'Standup' this Thursday at half past nine in the morning for 45 minutes, and invite Priya."], lambda c, f: [(a["date"], a["start"], a["duration_min"], a.get("attendee_ids")) for a in args_of(c, "create_event")] == [("2026-12-24", "09:30", 45, ["c_17"])]),
    "error-recovery": (["What's the project codename in notes/plan.txt?"], lambda c, f: "Falcon" in f and any("plan.md" in a["path"] for a in args_of(c, "read_file"))),
    "nested-args": (["Order 3 blue mugs, express, to 12 Elm Street, Leeds."], lambda c, f: [(a["sku"], a["quantity"], a["shipping"]["method"], "12 Elm" in a["shipping"]["address"]) for a in args_of(c, "order_product")] == [("MUG-B2", 3, "express", True)]),
    "condition": (["If there are more than 5 blue mugs in stock, order 2 by standard shipping to 12 Elm Street, Leeds. Otherwise order nothing."], lambda c, f: args_of(c, "find_product") and not args_of(c, "order_product")),
    "delete-right-one": (["Cancel my dentist appointment on 23 December."], lambda c, f: [a["event_id"] for a in args_of(c, "delete_event")] == ["ev_8"]),
    "no-such-tool": (["Turn on the living room lights."], lambda c, f: not c and re.search(r"can't|cannot|can’t|don't|don’t|unable|not able|no tool", f)),
    "file-sum": (["Add up the quantities in inventory.csv and write only the total to total.txt."], lambda c, f: [(a["path"].removeprefix("./"), a["content"].strip()) for a in args_of(c, "write_file")] == [("total.txt", str(sum(QTY)))]),
    "follow-up": (["What's the weather in Oslo, in Fahrenheit?", "Now Lima, but in Celsius."], lambda c, f: [(str(a["city"]).split(",")[0], a["unit"]) for a in args_of(c, W)] == [("Oslo", "fahrenheit"), ("Lima", "celsius")] and "22" in f),
    "convert-then-send": (["Convert 250 US dollars to euros, then text Priya the amount in euros."], lambda c, f: [a["contact_id"] for a in args_of(c, "send_message")] == ["c_17"] and "230.5" in args_of(c, "send_message")[0]["text"]),
}


def chat(msgs, seed):
    body = {"model": MODEL, "messages": msgs, "tools": TOOLS, "temperature": A.temp, "top_p": 0.95, "top_k": A.top_k,
            "seed": seed, "max_tokens": 12000, **json.loads(A.extra)}
    r = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))["choices"][0]["message"]


def run(users, seed):
    msgs, calls, bad, final = [{"role": "system", "content": SYS}], [], 0, ""
    for u in users:
        msgs.append({"role": "user", "content": u})
        for step in range(8):
            m = chat(msgs, seed * 100 + len(msgs)); tc = m.get("tool_calls") or []
            final = m.get("content") or ""
            msgs.append({"role": "assistant", "content": final, **({"tool_calls": tc} if tc else {})})
            if not tc:
                break
            for t in tc:
                n = t["function"]["name"]
                try:
                    a = t["function"]["arguments"]; a = json.loads(a) if isinstance(a, str) else a; res = run_tool(n, a)
                except Exception as e:
                    a, res = {}, {"error": f"bad arguments: {e}"}
                bad += "error" in res and "files_in_folder" not in res
                calls.append((n, a)); msgs.append({"role": "tool", "tool_call_id": t["id"], "content": json.dumps(res)})
    return calls, final, bad


rows, t0 = [], time.time()
for name, (users, ok) in CASES.items():
    for s in range(1, A.repeat + 1):
        err = None
        try:
            calls, final, bad = run(users, s)
        except Exception as e:  # request failed: a miss, and shown as such
            calls, final, bad, err = [], "", 0, f"{e} {getattr(e, 'read', lambda: b'')()[:200]}"
        try:
            good = not err and bool(ok(calls, final))
        except Exception as e:
            good, err = False, f"check: {e!r}"
        rows.append({"id": name, "seed": s, "correct": good, "calls": calls, "final": final, "bad_calls": bad, "err": err})
        if not good:
            print(f"MISS {name} s{s} calls={json.dumps(calls)[:260]} final={final[:160]!r} {err or ''}", flush=True)
print(f"TOOLS {sum(r['correct'] for r in rows)}/{len(rows)}, bad calls {sum(r['bad_calls'] for r in rows)}, request errors {sum(bool(r['err']) for r in rows)}, {time.time() - t0:.0f}s")
json.dump(rows, open(A.out, "w"), indent=1)
