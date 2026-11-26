#!/usr/bin/env python3
"""Daily summary of ~/templog/*.csv (written by templog.sh).
  python3 ~/templog-report.py [days]   (default 7)
"32 GB" columns are the main card (gpu_c ...), "16 GB" the second card (g16_*, logged since 2026-11-24).
Busy = GPU load over 50 %. Case air was the idle Radeon's temperature; it's only shown for days that have it
(the card left on 2026-11-10)."""
import csv
import glob
import os
import sys
from collections import defaultdict

days = int(sys.argv[1]) if len(sys.argv) > 1 else 7
rows = []
for path in sorted(glob.glob(os.path.expanduser("~/templog/*.csv"))):
    with open(path, newline="") as f:
        rows += list(csv.DictReader(f))
if not rows:
    sys.exit("no log yet")


def num(r, k):
    try:
        return float(r[k])
    except (ValueError, TypeError, KeyError):
        return None


def vals(rs, k):
    return [v for v in (num(r, k) for r in rs) if v is not None]


def fmt_max(rs, k, unit="C", width=6):
    v = vals(rs, k)
    return f"{max(v):>{width}.0f}{unit}" if v else f"{'-':>{width + len(unit)}}"


by_day = defaultdict(list)
for r in rows:
    by_day[r["time"][:10]].append(r)

# V100 HBM health per card: what each lifetime counter grew by during the day (c = corrected ECC errors,
# u = uncorrected, p = retired pages), "ok" if nothing, "-" if that card wasn't logged that day
CARDS = (("32GB", ""), ("16GB", "g16_"))
ECC = (("ecc_corrected", "c"), ("ecc_uncorrected", "u"), ("retired_pages", "p"))
ecc_day, last_seen = defaultdict(dict), {pre: {} for _, pre in CARDS}
for day in sorted(by_day):
    for _, pre in CARDS:
        change, logged = [], False
        for key, tag in ECC:
            v = vals(by_day[day], pre + key)
            if v:
                logged = True
                grew = v[-1] - last_seen[pre].get(key, v[0])
                if grew > 0:
                    change.append(f"+{grew:.0f}{tag}")
                last_seen[pre][key] = v[-1]
        if any(r.get(pre + "retire_pending") == "yes" for r in by_day[day]):
            change.append("pending")
        ecc_day[day][pre] = " ".join(change) or ("ok" if logged else "-")

shown = sorted(by_day)[-days:]
show_air = any(vals(by_day[d], "radeon_c") for d in shown)
print(f"{'':10}  {'----------------- 32 GB -----------------':41}  {'------ 16 GB ------':19}")
print(f"{'day':10}  {'GPU max':>7} {'busy avg':>8} {'HBM max':>7} {'W max':>5} {'busy':>6} "
      f"{'throttle':>8}  {'GPU max':>7} {'HBM max':>7} {'busy':>3}  {'CPU max':>7}"
      + (f" {'case air':>9}" if show_air else "") + f" {'wifi dBm':>9}  ECC 32/16")
for day in shown:
    rs = by_day[day]
    busy = [r for r in rs if (num(r, "gpu_util") or 0) > 50]
    busy_gpu = vals(busy, "gpu_c")
    busy16 = [r for r in rs if (num(r, "g16_util") or 0) > 50]
    has16 = bool(vals(rs, "g16_c"))
    air = vals(rs, "radeon_c")
    wifi = vals(rs, "wifi_dbm")
    throttled = [r for r in rs if r["throttle"] and r["throttle"] != "power-cap"]
    w = vals(rs, "gpu_w")
    print(f"{day:10}  {fmt_max(rs, 'gpu_c')} "
          f"{(f'{sum(busy_gpu) / len(busy_gpu):.0f}C' if busy_gpu else '-'):>8} "
          f"{fmt_max(rs, 'hbm_c')} {(f'{max(w):.0f}' if w else '-'):>5} "
          f"{len(busy) / 4:>5.0f}m {len(throttled) / 4:>7.1f}m  "
          f"{fmt_max(rs, 'g16_c')} {fmt_max(rs, 'g16_hbm_c')} "
          f"{(f'{len(busy16) / 4:.0f}m' if has16 else '-'):>4}  {fmt_max(rs, 'cpu_c')}"
          + (f" {(f'{min(air):.0f}-{max(air):.0f}C' if air else '-'):>9}" if show_air else "")
          + f" {(f'{min(wifi):.0f}/{sum(wifi) / len(wifi):.0f}' if wifi else '-'):>9}  "
          f"{ecc_day[day]['']} / {ecc_day[day]['g16_']}")

last = rows[-1]
line = (f"\nlatest {last['time']}: 32 GB {last['gpu_c']}C ({last['gpu_w']} W, {last['gpu_util']} %), "
        f"HBM {last['hbm_c']}C")
if last.get("f32_duty"):
    line += f", fans {last['f32_duty']}% ({last.get('f32_rpm_a', '?')}/{last.get('f32_rpm_b', '?')} rpm)"
if last.get("g16_c"):
    line += (f"; 16 GB {last['g16_c']}C ({last['g16_w']} W, {last['g16_util']} %), HBM {last['g16_hbm_c']}C"
             + (f", fans {last['f16_duty']}% ({last.get('f16_rpm_a', '?')}/{last.get('f16_rpm_b', '?')} rpm)"
                if last.get("f16_duty") else "")
             + (f", throttling: {last['g16_throttle']}" if last.get("g16_throttle") else ""))
line += f"; CPU {last['cpu_c']}C, Wi-Fi {last['wifi_dbm']} dBm"
if last["throttle"]:
    line += f"; 32 GB throttling: {last['throttle']}"
print(line)
for name, pre in CARDS:
    seen = last_seen[pre]
    if not seen:
        continue
    c, u, p = (int(seen.get(k, 0)) for k, _ in ECC)
    print(f"V100 {name} memory, lifetime: {c} corrected ECC errors, {u} uncorrected, {p} retired pages")
    if u or p or any(r.get(pre + "retire_pending") == "yes" for r in rows[-4:]):
        print("  WARNING: uncorrected errors or retired pages mean the HBM is degrading. "
              "Check: nvidia-smi -q -d ECC,PAGE_RETIREMENT, and journalctl -k | grep -i xid")
print("busy/throttle are minutes; throttle counts thermal slowdowns only (the power cap is expected); "
      "wifi is worst/average; ECC is what each card's error counters grew by that day (c corrected, "
      "u uncorrected, p retired pages)")
