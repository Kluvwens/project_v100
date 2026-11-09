# Memory use per ComfyUI job: samples VRAM, RAM, swap and swap traffic twice a second while h3img-test.py runs
# each setup, then prints per-job peaks. Each setup starts after POST /free (models unloaded from VRAM and ComfyUI's
# RAM; the OS page cache still holds recently read files, so "first" = load from RAM cache or disk, not a cold boot).
#   ~/ComfyUI/venv/bin/python memwatch.py            -> ~/h3img/memwatch.csv + table
#   SETUPS=pika,p1 CASES="t2i_portrait outfit"       subsets
import csv
import json
import os
import subprocess
import threading
import time
import urllib.request

HOME = os.path.expanduser("~")
API = "http://127.0.0.1:8188"
SETUPS = {  # name: env for h3img-test.py
    "pika": {"LORA": "pika"},
    "pc": {"LORA": "pika+chroma"},
    "p1": {"LORA": "pruna"},
    "p2": {"LORA": "pruna", "TE": "pruna", "VAE": "pruna"},
    "p2sol": {"LORA": "pruna", "TE": "pruna", "VAE": "sol"},
}
# first t2i (loads), warm t2i, warm edit; all different, or ComfyUI's cache skips a repeated graph
RUNS = os.environ.get("CASES", "t2i_portrait t2i_fox outfit").split()
samples, pcie, marks, stop = [], [], [], threading.Event()


def meminfo():
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        m[k] = int(v.split()[0]) / 1024  # MiB
    vm = {}
    for line in open("/proc/vmstat"):
        k, v = line.split()
        if k in ("pswpin", "pswpout"):
            vm[k] = int(v) * 4 / 1024  # pages of 4 KiB -> MiB
    return m["MemTotal"] - m["MemAvailable"], m["SwapTotal"] - m["SwapFree"], vm["pswpin"], vm["pswpout"]


def sampler():
    while not stop.is_set():
        vram = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.strip())
        samples.append((time.time(), vram, *meminfo()))
        time.sleep(0.5)


def pcie_reader():
    # nvidia-smi dmon -s t: rxpci/txpci in MB/s, one line per second; rx = host RAM -> VRAM (model loads/swaps)
    p = subprocess.Popen(["nvidia-smi", "dmon", "-s", "t", "-d", "1"], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        if stop.is_set():
            break
        f = line.split()
        if f and f[0].isdigit():
            pcie.append((time.time(), float(f[1]), float(f[2])))
    p.terminate()


def free():
    req = urllib.request.Request(API + "/free", json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                 {"Content-Type": "application/json"})
    urllib.request.urlopen(req).read()
    time.sleep(5)


def main():
    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    threading.Thread(target=pcie_reader, daemon=True).start()
    setups = os.environ.get("SETUPS", ",".join(SETUPS)).split(",")
    for name in setups:
        free()
        for i, case in enumerate(RUNS):
            t0 = time.time()
            out = subprocess.run([f"{HOME}/ComfyUI/venv/bin/python", f"{HOME}/h3img-test.py", case],
                                 env={**os.environ, **SETUPS[name], "TAG": f"_mem{name}"},
                                 capture_output=True, text=True)
            label = f"{name} {case}" + (" (first)" if i == 0 else "")
            marks.append((label, t0, time.time(), out.stdout.strip() or out.stderr.strip()[-300:]))
            print(marks[-1][0], "|", marks[-1][3], flush=True)
    stop.set()
    t.join()
    with open(f"{HOME}/h3img/memwatch.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "vram_mib", "ram_used_mib", "swap_used_mib", "swapin_mib", "swapout_mib"])
        w.writerows(samples)
    print(f"\n{'job':30s} {'secs':>5s} {'VRAM min-max':>13s} {'RAM peak':>9s} {'swap peak':>10s} {'swap in':>8s} "
          f"{'swap out':>9s} {'RAM->VRAM':>10s}")
    for label, a, b, _ in marks:
        s = [x for x in samples if a <= x[0] <= b]
        if not s:
            continue
        rx = sum(x[1] for x in pcie if a <= x[0] <= b + 1) / 1024  # MB/s samples 1 s apart -> GB
        print(f"{label:30s} {b - a:5.0f} {min(x[1] for x in s) / 1024:5.1f}-{max(x[1] for x in s) / 1024:4.1f} G "
              f"{max(x[2] for x in s) / 1024:7.1f} G {max(x[3] for x in s) / 1024:8.1f} G "
              f"{(s[-1][4] - s[0][4]) / 1024:6.1f} G {(s[-1][5] - s[0][5]) / 1024:7.1f} G {rx:8.1f} G")


main()
