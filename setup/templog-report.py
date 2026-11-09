#!/usr/bin/env python3
"""Daily summary of ~/templog/*.csv (written by templog.sh).
  python3 ~/templog-report.py [days]   (default 7)
Busy = GPU load over 50 %. Case air is the idle Radeon's temperature, a rough stand-in for the room."""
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


by_day = defaultdict(list)
for r in rows:
    by_day[r["time"][:10]].append(r)

# V100 HBM health: what each lifetime counter grew by during the day (c = corrected ECC errors, u = uncorrected,
# p = retired pages), "ok" if nothing, "-" before these columns were logged
ECC = (("ecc_corrected", "c"), ("ecc_uncorrected", "u"), ("retired_pages", "p"))
ecc_day, last_seen = {}, {}
for day in sorted(by_day):
    change, logged = [], False
    for key, tag in ECC:
        vals = [v for v in (num(r, key) for r in by_day[day]) if v is not None]
        if vals:
            logged = True
            grew = vals[-1] - last_seen.get(key, vals[0])
            if grew > 0:
                change.append(f"+{grew:.0f}{tag}")
            last_seen[key] = vals[-1]
    if any(r.get("retire_pending") == "yes" for r in by_day[day]):
        change.append("pending")
    ecc_day[day] = " ".join(change) or ("ok" if logged else "-")

print(f"{'day':10}  {'GPU max':>7} {'GPU busy avg':>12} {'HBM max':>7} {'CPU max':>7} {'case air':>12} "
      f"{'W max':>5} {'busy':>6} {'throttled':>9} {'wifi dBm':>9}  ECC")
for day in sorted(by_day)[-days:]:
    rs = by_day[day]
    vals = lambda k, rr=rs: [v for v in (num(r, k) for r in rr) if v is not None]
    busy = [r for r in rs if (num(r, "gpu_util") or 0) > 50]
    busy_gpu = vals("gpu_c", busy)
    air = vals("radeon_c")
    wifi = vals("wifi_dbm")
    throttled = [r for r in rs if r["throttle"] and r["throttle"] != "power-cap"]
    print(f"{day:10}  {max(vals('gpu_c')):>6.0f}C "
          f"{(f'{sum(busy_gpu) / len(busy_gpu):.0f}C' if busy_gpu else '-'):>12} "
          f"{max(vals('hbm_c')):>6.0f}C {max(vals('cpu_c')):>6.0f}C "
          f"{f'{min(air):.0f}-{max(air):.0f}C':>12} {max(vals('gpu_w')):>5.0f} "
          f"{len(busy) / 4:>5.0f}m {len(throttled) / 4:>8.1f}m "
          f"{(f'{min(wifi):.0f}/{sum(wifi) / len(wifi):.0f}' if wifi else '-'):>9}  {ecc_day[day]}")

last = rows[-1]
print(f"\nlatest {last['time']}: GPU {last['gpu_c']}C ({last['gpu_w']} W, {last['gpu_util']} %), "
      f"HBM {last['hbm_c']}C, CPU {last['cpu_c']}C, case air {last['radeon_c']}C, Wi-Fi {last['wifi_dbm']} dBm"
      + (f", throttling: {last['throttle']}" if last["throttle"] else ""))
if last_seen:
    c, u, p = (int(last_seen.get(k, 0)) for k, _ in ECC)
    print(f"V100 memory, lifetime: {c} corrected ECC errors, {u} uncorrected, {p} retired pages")
    if u or p or any(r.get("retire_pending") == "yes" for r in rows[-4:]):
        print("  WARNING: uncorrected errors or retired pages mean the HBM is degrading. "
              "Check: nvidia-smi -q -d ECC,PAGE_RETIREMENT, and journalctl -k | grep -i xid")
print("busy/throttled are minutes; throttled counts thermal slowdowns only (the 220 W power cap is expected); "
      "wifi is worst/average; ECC is what the GPU's error counters grew by that day (c corrected, u uncorrected, "
      "p retired pages)")
