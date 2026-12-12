#!/usr/bin/env python3
"""Fan controller helper (talks to the fancurve service through override.json / status.json).

  fanctl.py status                 temps, duty and rpm per card
  fanctl.py set DUTY [MIN] [PORTS] manual duty (all fan ports, or e.g. 1,2) for MIN minutes (default 30)
  fanctl.py auto                   back to the curve
  fanctl.py sweep [SECS]           step all fan ports through duties, print rpm (for picking the floor)
  fanctl.py failsafe               (cron) 100 % on every port if the service's status.json is stale
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arctic  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OVERRIDE = os.path.join(HERE, "override.json")
STATUS = os.path.join(HERE, "status.json")
STALE_S = 90


def status():
    try:
        with open(STATUS) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def fan_ports():
    with open(os.path.join(HERE, "fancurve.json")) as f:
        cfg = json.load(f)
    return sorted(ch for c in cfg["cards"].values() for ch in c["channels"])


def write_override(duty, minutes, why, ports=None):
    if not 0 <= duty <= 100 or not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("expected duty 0..100 and a positive finite duration")
    if ports and not all(1 <= p <= arctic.NUM for p in ports):  # any port: a new fan is tried out before it's configured
        raise ValueError("fan ports are 1..%d" % arctic.NUM)
    ov = {"duty": {str(p): duty for p in ports} if ports else {"all": duty},
          "until": time.time() + minutes * 60, "why": why}
    tmp = OVERRIDE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ov, f)
    os.replace(tmp, OVERRIDE)


def clear_override():
    try:
        os.remove(OVERRIDE)
    except FileNotFoundError:
        pass


def show():
    st = status()
    if not st:
        print("no status.json (service not running?)")
        return
    age = time.time() - st["time"]
    print("status %.0f s old%s" % (age, "  ** STALE **" if age > STALE_S else ""))
    for name, c in st["cards"].items():
        t = c["temp"] or {}
        rpm = st["rpm"]
        print("%-5s GPU %s C  HBM %s C  -> curve %s%%  duty %s%%  rpm %s" % (
            name, t.get("gpu"), t.get("hbm"), c["target"], "/".join(map(str, c.get("duties", [c["duty"]]))),
            " ".join("%d:%d" % (ch, rpm[ch - 1]) for ch in c["channels"]) if rpm else "?"))
    if st.get("override"):
        o = st["override"]
        print("override %s until %s (%s)" % (o["duty"], time.strftime("%H:%M", time.localtime(o["until"])),
                                             o.get("why", "")))


def wait_fresh(after):
    for _ in range(40):
        st = status()
        if st and st["time"] > after and st.get("rpm"):
            return st
        time.sleep(0.5)
    raise SystemExit("service is not updating status.json")


def sweep(settle):
    ports = fan_ports()
    steps = [100, 80, 60, 50, 40, 35, 30, 25, 20, 15, 10, 5, 0, 5, 10, 15, 20, 25, 30]
    print("duty  " + "  ".join("port%-2d" % p for p in ports), flush=True)
    try:
        for d in steps:
            write_override(d, 5, "sweep")
            time.sleep(settle)
            st = wait_fresh(time.time() - 1)
            if st.get("override") is None:
                raise SystemExit("override not applied (a card above override_max_temp?)")
            # average three status reports (~1 s apart)
            samples = []
            for _ in range(3):
                st = wait_fresh(st["time"])
                samples.append(st["rpm"])
            print("%3d%%  " % d + "  ".join("%6d" % (sum(s[p - 1] for s in samples) / 3) for p in ports),
                  flush=True)
    finally:
        clear_override()


def healthy(st):
    try:
        age = time.monotonic() - st["monotonic"]
        # no lower bound on the wall clock: NTP may set it back, and the monotonic age already covers a fresh write
        return (0 <= age < STALE_S and time.time() - st["time"] < STALE_S
                and 0 <= st["feedback_age"] < 10 and len(st["rpm"]) == arctic.NUM
                and all(type(v) is int and v >= 0 for v in st["rpm"]))
    except (KeyError, TypeError, ValueError):
        return False


def failsafe(force=False):
    if not force and healthy(status()):
        return
    ctl = arctic.Controller()
    try:
        ctl.set([100] * arctic.NUM)
    finally:
        ctl.close()
    print("%s fan failsafe: all fans set to 100%%" % time.strftime("%F %T"))


def main():
    a = sys.argv[1:]
    cmd = a[0] if a else "status"
    if cmd == "status":
        show()
    elif cmd == "set":
        duty = int(a[1])
        minutes = float(a[2]) if len(a) > 2 else 30
        ports = [int(x) for x in a[3].split(",")] if len(a) > 3 else None
        write_override(duty, minutes, "fanctl set", ports)
        print("duty %d%% on %s for %g min (ignored while a card is above the override limit)" % (
            duty, ports or "all fan ports", minutes))
    elif cmd == "auto":
        clear_override()
        print("back to the curve")
    elif cmd == "sweep":
        sweep(float(a[1]) if len(a) > 1 else 12)
    elif cmd == "stop-post":
        from fancurve import system_stopping
        if not system_stopping():
            failsafe(force=True)
    elif cmd == "failsafe":
        failsafe()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
