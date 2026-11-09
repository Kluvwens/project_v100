# Does a warm H3 job re-read its models from the SSD? Runs edit-timing.py's jobs (same graphs, 1 MP) for each setup
# after POST /free, and per job counts what the physical disks read (/proc/diskstats), how much of that was swap-in
# (/proc/vmstat pswpin), RAM->VRAM traffic (nvidia-smi dmon), and after each job how much of the DiT and the text
# encoder files sit in the OS page cache (mincore). 2026-11-03, prompted by chroma's ~30 s "sampler setup" per warm job.
#   ~/ComfyUI/venv/bin/python diskwatch.py      [SETUPS=chroma]  -> ~/diskwatch/
import os
import re
import threading
import time

HOME = os.path.expanduser("~")
src = open(os.path.join(HOME, "edit-timing.py")).read()
et = {"__name__": "edit_timing"}
exec(compile(src[:src.rindex("\nmain()")], "edit-timing.py", "exec"), et)
et["OUT"] = os.path.join(HOME, "diskwatch")
DISK = re.compile(r"^(sd[a-z]+|nvme\d+n\d+|vd[a-z]+)$")  # whole disks, not partitions or LVM


def disk_read_bytes():
    total = 0
    for line in open("/proc/diskstats"):
        f = line.split()
        if DISK.match(f[2]):
            total += int(f[5]) * 512  # sectors read
    return total


def vm(key):
    for line in open("/proc/vmstat"):
        k, v = line.split()
        if k == key:
            return int(v) * 4096
    return 0


def mem(key):
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k == key:
            return int(v.split()[0]) * 1024
    return 0


def main():
    os.makedirs(et["OUT"], exist_ok=True)
    threading.Thread(target=et["pcie_reader"], daemon=True).start()
    rows = []
    for setup in os.environ.get("SETUPS", "chroma").split(","):
        et["wait_idle"]()
        et["free"]()
        files = et["model_files"](et["build"](setup, "outfit", False)[0])
        big = {k: v for k, v in files.items() if os.path.getsize(v) > 5e9}  # DiT + text encoder
        print(f"== {setup}: page cache {et['cached'](big)}  RAM available {mem('MemAvailable') / 2**30:.1f} GB", flush=True)
        for case, bust in [("outfit", False), ("sign_text", False), ("style_anime", False), ("outfit", True)]:
            d0, s0 = disk_read_bytes(), vm("pswpin")
            r = et["job"](setup, case, bust, f"{case}_{setup}" + ("_warm" if bust else ""))
            disk, swap = (disk_read_bytes() - d0) / 2**30, (vm("pswpin") - s0) / 2**30
            row = dict(r, disk_read_gb=disk, swap_in_gb=swap, file_read_gb=disk - swap,
                       page_cache_after=et["cached"](big), cached_gb=mem("Cached") / 2**30,
                       available_gb=mem("MemAvailable") / 2**30)
            rows.append(row)
            print(f"   disk read {disk:5.1f} GB (swap-in {swap:4.1f}, files {disk - swap:5.1f})  page cache after "
                  f"{row['page_cache_after']}  Cached {row['cached_gb']:.1f} GB  available {row['available_gb']:.1f} GB",
                  flush=True)
    et["stop"].set()
    import json
    json.dump(rows, open(os.path.join(et["OUT"], "results.json"), "w"), indent=1)


main()
