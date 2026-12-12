#!/usr/bin/env python3
"""Shroud fan curve for the two V100s on the ARCTIC fan controller (systemd service fancurve).

Every interval: read each card's GPU + HBM temperature, map max(GPU, HBM) through that card's curve,
and drive that card's controller ports. Up = at once; down = only after the target has stayed at
least down_margin % lower for down_hold_s, then down_step % per interval (no audible hunting).

Measured 2026-11-25 (San Ace 9GV0412P3K22): the fans never stop; at 30 % and below (0 % included)
they sit at their minimum ~3,900 rpm, 40 % ~6,000, 50 % ~9,500, 60 % ~12,200, 100 % ~18,000.
Both cards on 200 W GEMM at once settle ~69 C at ~55 % with this curve, no thermal slowdown.

Safety: missing temp / nvidia-smi error -> that card 100 %. A fan under stall_rpm for stall_s while
driven -> that card 100 % for 60 s. Any other error -> all fans 100 % and retry. Stopped outside a
system shutdown -> all fans 100 % (the controller holds the last duty forever). systemd watchdog
restarts a hung loop. templog.sh (cron) runs `fanctl.py failsafe`, which sets 100 % if status.json
goes stale.

Files in this directory: fancurve.json (config, re-read on change), override.json (written by
fanctl.py: manual duty until a time, ignored above override_max_temp), status.json (written each loop).
"""
import ctypes as C
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arctic  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "fancurve.json")
OVERRIDE = os.path.join(HERE, "override.json")
STATUS = os.path.join(HERE, "status.json")
RESEND_S = 30
KICK_S = 60


def log(msg):
    print(msg, flush=True)


def notify(msg):
    path = os.environ.get("NOTIFY_SOCKET")
    if not path:
        return
    if path.startswith("@"):
        path = "\0" + path[1:]
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        s.connect(path)
        s.sendall(msg.encode())
        s.close()
    except OSError:
        pass


def interp(curve, t):
    if t <= curve[0][0]:
        return curve[0][1]
    for (t0, d0), (t1, d1) in zip(curve, curve[1:]):
        if t <= t1:
            return d0 + (d1 - d0) * (t - t0) / (t1 - t0)
    return curve[-1][1]


class _NvmlField(C.Structure):
    _fields_ = [("fieldId", C.c_uint), ("scopeId", C.c_uint), ("timestamp", C.c_longlong),
                ("latencyUsec", C.c_longlong), ("valueType", C.c_uint), ("nvmlReturn", C.c_uint),
                ("value", C.c_ulonglong)]


_nvml = None
_nvml_retry = 0
_nvml_devs = {}


def _read_temps_nvml(uuids):
    """In-process NVML temperature poll (<0.2 ms, avoids 43,200 nvidia-smi subprocess forks/day)."""
    global _nvml, _nvml_retry
    if time.monotonic() < _nvml_retry:
        return None
    if _nvml is None:
        try:
            lib = C.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() != 0:
                _nvml_retry = time.monotonic() + 60
                return None
            _nvml = lib
        except OSError:
            _nvml_retry = time.monotonic() + 60
            return None
    temps = {}
    for uuid in uuids:
        dev = _nvml_devs.get(uuid)
        if dev is None:
            h = C.c_void_p()
            if _nvml.nvmlDeviceGetHandleByUUID(uuid.encode(), C.byref(h)) != 0:
                continue
            dev = _nvml_devs[uuid] = h
        g = C.c_uint()
        gpu = g.value if _nvml.nvmlDeviceGetTemperature(dev, 0, C.byref(g)) == 0 and 0 < g.value < 150 else None
        f = _NvmlField(fieldId=82)  # NVML_FI_DEV_MEMORY_TEMP
        hbm = None
        if _nvml.nvmlDeviceGetFieldValues(dev, 1, C.byref(f)) == 0 and f.nvmlReturn == 0:
            hv = f.value & 0xFFFFFFFF
            if 0 < hv < 150:
                hbm = int(hv)
        vals = [v for v in (gpu, hbm) if v is not None]
        if len(vals) == 2:
            temps[uuid] = {"gpu": gpu, "hbm": hbm, "max": max(vals)}
        else:
            _nvml_devs.pop(uuid, None)
    return temps if len(temps) == len(uuids) else None


def read_temps(uuids=()):
    """{uuid: {gpu, hbm, max}} for cards that answered with numbers (NVML first, nvidia-smi fallback)."""
    if uuids:
        nv = _read_temps_nvml(uuids)
        if nv is not None:
            return nv
    out = subprocess.run(
        ["/usr/bin/nvidia-smi", "--query-gpu=uuid,temperature.gpu,temperature.memory",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8, check=True).stdout
    temps = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        vals = [int(p) for p in parts[1:] if p.isdigit()]
        if len(vals) == 2 and all(0 < v < 150 for v in vals):
            temps[parts[0]] = {"gpu": int(parts[1]) if parts[1].isdigit() else None,
                               "hbm": int(parts[2]) if parts[2].isdigit() else None,
                               "max": max(vals)}
    return temps


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def write_status(st):
    tmp = STATUS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, STATUS)


def system_stopping():
    try:
        r = subprocess.run(["systemctl", "is-system-running"], capture_output=True, text=True, timeout=3)
        return r.stdout.strip() == "stopping"
    except Exception:
        return False


class Stop(Exception):
    pass


def on_signal(signum, frame):
    raise Stop()


def validate_config(config):
    ports = set()
    for key in ("interval_s", "down_hold_s", "down_step", "stall_rpm", "stall_s", "override_max_temp"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"invalid {key}")
    if not config["cards"]:
        raise ValueError("missing cards")
    for card in config["cards"].values():
        curve = card["curve"]
        if (not curve or any(t >= u or d > e for (t, d), (u, e) in zip(curve, curve[1:]))
                or not all(math.isfinite(t) and 0 <= d <= 100 for t, d in curve) or not card["channels"]):
            raise ValueError("invalid fan curve or channels")
        for port in card["channels"]:
            if type(port) is not int or not 1 <= port <= arctic.NUM or port in ports:
                raise ValueError("invalid or duplicate fan port")
            ports.add(port)
    return ports


def manual_override(now, ports):
    try:
        ov = load_json(OVERRIDE)
        if not ov or not math.isfinite(ov["until"]) or ov["until"] <= now:
            return None
        for key, d in ov["duty"].items():
            if (key != "all" and int(key) not in ports) or type(d) is not int or not 0 <= d <= 100:
                raise ValueError("invalid port or duty")
        return ov
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        log("ignoring bad override: %s" % exc)
        return None


def main():
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    cfg, cfg_mtime = None, None
    ctl = None
    cur = {}             # card -> current duty
    below_since = {}     # card -> time the target first dropped below cur
    stall_since = {}     # channel -> time rpm first < stall_rpm
    kick_until = {}      # card -> time
    sent, sent_time = None, 0.0
    last_summary = 0.0
    ready = False
    all_fan_channels = set()
    try:
        while True:
            now = time.monotonic()
            try:
                m = os.stat(CONFIG).st_mtime
                if m != cfg_mtime:
                    new = load_json(CONFIG)
                    ports = validate_config(new)
                    if cfg and ({k: (c["uuid"], c["channels"]) for k, c in new["cards"].items()} !=
                                {k: (c["uuid"], c["channels"]) for k, c in cfg["cards"].items()}):
                        raise ValueError("restart required for wiring changes")
                    cfg, cfg_mtime = new, m
                    all_fan_channels = ports
                    log("config loaded: " + ", ".join(
                        "%s ports %s curve %s" % (k, c["channels"], c["curve"]) for k, c in cfg["cards"].items()))
            except Exception as e:
                if cfg is None:
                    raise
                log("config error, keeping the old one: %r" % e)

            if ctl is None:
                ctl = arctic.Controller()
                sent = None
                log("controller opened at %s" % ctl.path)
                ctl.wait_status(timeout=2)
            ctl.poll(0)
            rpm = ctl.rpm if ctl.rpm and time.monotonic() - ctl.status_time < 10 else None

            try:
                temps = read_temps([c["uuid"] for c in cfg["cards"].values()])
            except Exception as e:
                log("nvidia-smi failed: %r" % e)
                temps = {}

            ov = manual_override(time.time(), all_fan_channels)
            hottest = max((temps.get(c["uuid"], {}).get("max") or 999 for c in cfg["cards"].values()), default=999)
            ov_active = bool(ov and rpm) and hottest <= cfg["override_max_temp"]

            duties = [0] * arctic.NUM
            cards_st = {}
            for name, c in cfg["cards"].items():
                t = temps.get(c["uuid"])
                target = 100.0 if t is None or not rpm else interp(c["curve"], t["max"])
                d = cur.get(name, target)   # fresh start: straight to the curve
                if target >= d:
                    d = target
                    below_since.pop(name, None)
                elif target > d - cfg.get("down_margin", 0) and target > c["curve"][0][1]:
                    below_since.pop(name, None)   # within the margin: hold (1 C wobble doesn't hum)
                else:
                    below_since.setdefault(name, now)
                    if now - below_since[name] >= cfg["down_hold_s"]:
                        d = max(target, d - cfg["down_step"])
                # stall check on driven fans (not while a manual override is on: sweeps go to 0)
                if rpm and not ov_active:
                    for ch in c["channels"]:
                        if sent and sent[ch - 1] >= 15 and rpm[ch - 1] < cfg["stall_rpm"]:
                            stall_since.setdefault(ch, now)
                            if now - stall_since[ch] >= cfg["stall_s"] and kick_until.get(name, 0) < now:
                                log("STALL: port %d at %d rpm with duty %d%%, %s fans 100%% for %d s"
                                    % (ch, rpm[ch - 1], sent[ch - 1], name, KICK_S))
                                kick_until[name] = now + KICK_S
                        else:
                            stall_since.pop(ch, None)
                if kick_until.get(name, 0) > now:
                    d = 100.0
                cur[name] = d
                for ch in c["channels"]:
                    duties[ch - 1] = int(round(d))
                cards_st[name] = {"temp": t, "target": round(target, 1), "duty": int(round(d)),
                                  "channels": c["channels"]}

            if ov_active:
                for ch, v in (ov.get("duty") or {}).items():
                    if ch == "all":
                        for x in all_fan_channels:
                            duties[x - 1] = int(v)
                    else:
                        duties[int(ch) - 1] = int(v)

            # The controller can reset independently. Allow a complete report interval after a write.
            drift = rpm and sent is not None and ctl.status_time > sent_time + 1 and ctl.duty != sent
            if drift:
                log("controller duty mismatch, reapplying target")
            if drift or duties != sent or now - sent_time >= RESEND_S:
                if duties != sent:
                    log("duty %s%s" % (" ".join("%d:%d" % (i + 1, d) for i, d in enumerate(duties) if d or
                                                 (sent and sent[i])),
                                       " (override: %s)" % ov.get("why", "") if ov_active else ""))
                ctl.set(duties)
                sent, sent_time = duties, time.monotonic()

            for card in cards_st.values():
                card["duties"] = [sent[ch - 1] for ch in card["channels"]]
                card["duty"] = max(card["duties"])  # legacy single-value summaries
            write_status({"time": time.time(), "monotonic": now,
                          "feedback_age": time.monotonic() - ctl.status_time if rpm else None,
                          "reported_duty": ctl.duty if rpm else None, "cards": cards_st, "duty": sent, "rpm": rpm,
                          "override": ov if ov_active else None})
            if not ready:
                notify("READY=1")
                ready = True
            notify("WATCHDOG=1")
            if now - last_summary >= 600:
                last_summary = now
                log("summary: " + "; ".join("%s %s C duty %d" % (k, (v["temp"] or {}).get("max"), v["duty"])
                                            for k, v in cards_st.items()) +
                    ("; rpm " + " ".join("%d:%d" % (ch, rpm[ch - 1]) for ch in sorted(all_fan_channels))
                     if rpm else "; no rpm"))
            time.sleep(cfg["interval_s"])
    except Stop:
        if system_stopping():
            log("system shutting down; leaving fans as they are")
            return
        log("stopped; setting all fans to 100%")
        full_and_exit(ctl, 0)
    except Exception as e:
        log("ERROR %r; setting all fans to 100%%" % e)
        full_and_exit(ctl, 1)


def full_and_exit(ctl, code):
    for attempt in range(3):
        try:
            if ctl is None:
                ctl = arctic.Controller()
            ctl.set([100] * arctic.NUM)
            break
        except Exception as e:
            log("could not set 100%%: %r" % e)
            if ctl:
                ctl.close()
            ctl = None
            time.sleep(1)
    sys.exit(code)


if __name__ == "__main__":
    main()
