# Power-limit sweep: how much speed each GPU power limit costs, per kind of work, in ~8 minutes.
#
# Three workloads stand in for what the box really runs:
#   attn  H3's FlashAttention-V100 kernel at the 5 s 864x480 shape (S=15300, 56 heads, D128): ~70% of an H3 step
#   gemm  fp16 8192^3 matmuls: the GEMM half of H3 and most of the image models; the most power-hungry
#   mem   1 GiB device copies: memory-bound, like LLM token generation
# For each limit it warms 3 s (clocks settle), then measures for --secs: throughput, energy from the NVML
# energy counter, and 10 Hz samples of power, SM clock, GPU/HBM temperature and throttle reasons.
# Limits run in a mixed order with 220 W first AND last, so heat drift shows up as a 220-vs-220 difference.
# The original limit is restored at the end, also on Ctrl-C or error.
#
# Setting the limit needs root, so run it with sudo (pause the Discord bot with /pause first):
#   sudo ~/ComfyUI/venv/bin/python ~/plbench.py                    # 7 runs x 3 workloads x 23 s ~ 9 min
#   sudo ~/ComfyUI/venv/bin/python ~/plbench.py --secs 10          # quick, ~5 min
#   sudo ~/ComfyUI/venv/bin/python ~/plbench.py --limits 220,250,150,190,220 --only attn,gemm
# Results: ~/plbench/<time>.txt (summary) and .csv (all samples).
import argparse
import ctypes as C
import glob
import importlib.util
import json
import os
import pwd
import threading
import time
import urllib.request

GPU_UUIDS = {
    "32": "GPU-eb0d92ce-b536-f76e-73ee-5e6e744df7c3",
    "16": "GPU-17b166e3-ccc3-8371-2f2b-2e9185a98bee",
}

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", default="32", help="32 (default, H3 card), 16, a GPU-... UUID, or an NVML index")
ap.add_argument("--limits", default="220,250,160,200,140,180,220", help="watts, in run order")
ap.add_argument("--secs", type=float, default=20, help="measured seconds per workload per limit")
ap.add_argument("--only", default="attn,gemm,mem")
ap.add_argument("--soak", type=float, default=45, help="seconds of gemm at the first limit before measuring")
args = ap.parse_args()
LIMITS = [int(x) for x in args.limits.split(",")]
WORK = args.only.split(",")

user = os.environ.get("SUDO_USER") or pwd.getpwuid(os.getuid()).pw_name
home = pwd.getpwnam(user).pw_dir
outdir = os.path.join(home, "plbench")
os.makedirs(outdir, exist_ok=True)
stamp = time.strftime("%Y%m%d-%H%M%S")

# ---- NVML through ctypes (before importing torch so CUDA_VISIBLE_DEVICES locks both to the same physical card) ----
nv = C.CDLL("libnvidia-ml.so.1")
nv.nvmlInit_v2()


class _MemInfo(C.Structure):
    _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]


def _pick_gpu(spec):
    h = C.c_void_p()
    target = GPU_UUIDS.get(spec, spec)
    if target.startswith("GPU-") and nv.nvmlDeviceGetHandleByUUID(target.encode(), C.byref(h)) == 0:
        return h
    if spec.isdigit() and spec not in GPU_UUIDS:
        if nv.nvmlDeviceGetHandleByIndex_v2(int(spec), C.byref(h)) == 0:
            return h
        raise SystemExit(f"NVML GPU index {spec} not found")
    if spec not in GPU_UUIDS:
        raise SystemExit(f"GPU {spec!r} not found")
    # Fallback if UUIDs changed: pick largest VRAM for "32", smallest for "16"
    cnt = C.c_uint()
    nv.nvmlDeviceGetCount_v2(C.byref(cnt))
    cards = []
    for idx in range(cnt.value):
        hi = C.c_void_p()
        mi = _MemInfo()
        if nv.nvmlDeviceGetHandleByIndex_v2(idx, C.byref(hi)) == 0 and nv.nvmlDeviceGetMemoryInfo(hi, C.byref(mi)) == 0:
            cards.append((mi.total, hi))
    if not cards:
        raise SystemExit("no NVIDIA GPUs found")
    cards.sort(key=lambda x: x[0])
    return cards[-1][1] if spec == "32" else cards[0][1]


dev = _pick_gpu(args.gpu)
_uuid_buf, _name_buf, _mem_info = C.create_string_buffer(96), C.create_string_buffer(96), _MemInfo()
nv.nvmlDeviceGetUUID(dev, _uuid_buf, 96)
nv.nvmlDeviceGetName(dev, _name_buf, 96)
nv.nvmlDeviceGetMemoryInfo(dev, C.byref(_mem_info))
GPU_UUID = _uuid_buf.value.decode()
GPU_DESC = f"{_name_buf.value.decode()} ({_mem_info.total / 2**30:.0f} GiB, {GPU_UUID})"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
print(f"benchmarking {GPU_DESC}", flush=True)

import torch  # noqa: E402


def _u(fn, *a):
    v = C.c_uint()
    r = getattr(nv, fn)(dev, *a, C.byref(v))
    return v.value if r == 0 else None


def _ull(fn):
    v = C.c_ulonglong()
    r = getattr(nv, fn)(dev, C.byref(v))
    return v.value if r == 0 else None


class FieldValue(C.Structure):
    _fields_ = [("fieldId", C.c_uint), ("scopeId", C.c_uint), ("timestamp", C.c_longlong),
                ("latencyUsec", C.c_longlong), ("valueType", C.c_uint), ("nvmlReturn", C.c_uint),
                ("value", C.c_ulonglong)]


def hbm_temp():
    f = FieldValue(fieldId=82)  # NVML_FI_DEV_MEMORY_TEMP
    if nv.nvmlDeviceGetFieldValues(dev, 1, C.byref(f)) != 0 or f.nvmlReturn != 0:
        return None
    return f.value & 0xFFFFFFFF


def power_w(): return _u("nvmlDeviceGetPowerUsage") / 1000
def energy_j(): return _ull("nvmlDeviceGetTotalEnergyConsumption") / 1000
def limit_w(): return _u("nvmlDeviceGetPowerManagementLimit") / 1000


def set_limit(w):
    if os.geteuid() != 0 and round(limit_w()) == w:
        return
    r = nv.nvmlDeviceSetPowerManagementLimit(dev, C.c_uint(int(w * 1000)))
    if r != 0:
        raise SystemExit(f"setting {w} W failed (NVML error {r}); run with sudo")
    time.sleep(0.5)


REASONS = {0x4: "power", 0x8: "hw-slow", 0x20: "sw-thermal", 0x40: "hw-thermal", 0x80: "brake"}

# ---- sampler ----
samples = []  # (t, phase, power, sm_mhz, temp, hbm, reasons)
phase = "idle"
stop = threading.Event()


def sampler():
    while not stop.is_set():
        samples.append((time.time(), phase, power_w(), _u("nvmlDeviceGetClockInfo", 1),
                        _u("nvmlDeviceGetTemperature", 0), hbm_temp(),
                        _ull("nvmlDeviceGetCurrentClocksEventReasons") or 0))
        time.sleep(0.1)


# ---- safety: nothing else may use either GPU ----
COMFY_PORTS = (8188, 8189)


def comfy_busy():
    for port in COMFY_PORTS:
        try:
            q = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/queue", timeout=3))
            if q["queue_running"] or q["queue_pending"]:
                return True
        except Exception:
            pass  # ComfyUI on this port not running
    return False


def comfy_free():
    for port in COMFY_PORTS:
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/free",
                                         data=b'{"unload_models":true,"free_memory":true}',
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10)
        except Exception:
            pass


if comfy_busy():
    raise SystemExit("ComfyUI has a job running or queued; /pause the bot, wait for it to finish, then retry")
comfy_free()
time.sleep(2)
util = (C.c_uint * 2)()
nv.nvmlDeviceGetUtilizationRates(dev, util)
if util[0] > 5:
    raise SystemExit(f"GPU is {util[0]}% busy with something else; stopping")
if os.geteuid() != 0:
    print(f"not root: can't change the limit, measuring only the current {limit_w():.0f} W (use sudo for the sweep)")
    LIMITS = [round(limit_w())]

# ---- workloads: (setup -> step fn, work per step, unit) ----
path = glob.glob(os.path.join(home, "h3attn/build/h3_flash_v100*.so"))
fa = None
if path:
    spec = importlib.util.spec_from_file_location("h3_flash_v100", path[0])
    fa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fa)


def make(name):
    if name == "attn":
        if fa is None:
            raise SystemExit("h3attn build not found; drop attn with --only gemm,mem")
        S, H, D = 15300, 56, 128
        q, k, v = (torch.randn(1, S, H, D, device="cuda", dtype=torch.float16) for _ in range(3))
        # query_tile=128 matches v100_fp16's production call
        return (lambda: fa.forward(q, k, v, D ** -0.5, 0, 128)), 4 * S * S * D * H / 1e12, 1, "TFLOPS"
    if name == "gemm":
        n = 8192
        a, b = (torch.randn(n, n, device="cuda", dtype=torch.float16) for _ in range(2))
        c = torch.empty_like(a)
        return (lambda: torch.matmul(a, b, out=c)), 2 * n ** 3 / 1e12, 10, "TFLOPS"
    if name == "mem":
        src = torch.empty(512 * 2 ** 20, device="cuda", dtype=torch.float16)
        dst = torch.empty_like(src)
        return (lambda: dst.copy_(src)), 2 * src.numel() * 2 / 1e9, 50, "GB/s"
    raise SystemExit(f"unknown workload {name}")


wl = {w: make(w) for w in WORK}


def run(fn, batch, secs):
    n, t0 = 0, time.time()
    while time.time() - t0 < secs:
        for _ in range(batch):
            fn()
        torch.cuda.synchronize()
        n += batch
    return n, time.time() - t0


orig = limit_w()
results = []  # (run_idx, limit, work, perf, avg_w, joules_per_unit, sm, tmax, hbmmax, reasons)
th = threading.Thread(target=sampler, daemon=True)
th.start()
t_start = time.time()
try:
    set_limit(LIMITS[0])
    if args.soak > 0:
        print(f"heat soak {args.soak:.0f} s at {LIMITS[0]} W ...", flush=True)
        phase = "soak"
        run(wl.get("gemm", next(iter(wl.values())))[0], 10, args.soak)
    for i, lim in enumerate(LIMITS):
        set_limit(lim)
        for w in WORK:
            if comfy_busy():
                raise SystemExit("a ComfyUI job showed up mid-benchmark; stopped (results so far are saved)")
            fn, unit_work, batch, unit = wl[w]
            phase = f"warm {lim} {w}"
            run(fn, batch, 3)
            tag = f"{i}:{lim}:{w}"
            phase = tag
            e0 = energy_j()
            n, dt = run(fn, batch, args.secs)
            e = energy_j() - e0
            ss = [s for s in samples if s[1] == tag]
            perf = n * unit_work / dt
            rs = 0
            for s in ss:
                rs |= s[6]
            res = (i, lim, w, perf, e / dt, e / (n * unit_work), sum(s[3] for s in ss) / len(ss),
                   max(s[4] for s in ss), max((s[5] or 0) for s in ss),
                   ",".join(v for k, v in REASONS.items() if rs & k) or "-")
            results.append(res)
            print(f"  {lim:3d} W {w:4s}: {perf:7.1f} {unit:6s} {res[4]:5.0f} W avg  {res[6]:5.0f} MHz  "
                  f"GPU {res[7]}C HBM {res[8]}C  [{res[9]}]", flush=True)
finally:
    stop.set()
    set_limit(orig)
    print(f"limit restored to {limit_w():.0f} W")

    # ---- report ----
    lines = [f"power-limit sweep {stamp} on {GPU_DESC}, {args.secs:.0f} s per point, order {LIMITS}, "
             f"total {time.time() - t_start:.0f} s, restored {orig:.0f} W", ""]
    for w in WORK:
        rows = [r for r in results if r[2] == w]
        if not rows:
            continue
        unit = wl[w][3]
        ref = max((r for r in rows if r[1] == max(LIMITS)), key=lambda r: r[0], default=rows[0])
        lines.append(f"== {w} ({unit}); % vs {ref[1]} W")
        lines.append(f"{'limit':>6} {'perf':>8} {'speed':>7} {'avg W':>6} {'work/J':>7} {'SM MHz':>7} "
                     f"{'GPU C':>6} {'HBM C':>6}  throttle")
        for r in sorted(rows, key=lambda r: (-r[1], r[0])):
            lines.append(f"{r[1]:4d} W {r[3]:8.1f} {100 * r[3] / ref[3]:6.1f}% {r[4]:6.0f} "
                         f"{100 * ref[5] / r[5]:6.0f}% {r[6]:7.0f} {r[7]:6d} {r[8]:6d}  {r[9]}")
        same = [r for r in rows if r[1] == LIMITS[0]]
        if len(same) > 1:
            lines.append(f"drift: {LIMITS[0]} W first vs last run {100 * (same[-1][3] / same[0][3] - 1):+.1f}% "
                         f"(heat; bigger than this = noise)")
        best = max(r[3] for r in rows)
        ok = [r for r in rows if r[3] >= 0.97 * best]
        lines.append(f"lowest limit within 3% of the fastest: {min(r[1] for r in ok)} W")
        lines.append("")
    lines.append("work/J = energy efficiency vs the reference limit (higher = less energy per unit of work)")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(outdir, f"{stamp}.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(outdir, f"{stamp}.csv"), "w") as f:
        f.write("time,phase,power_w,sm_mhz,gpu_c,hbm_c,reasons\n")
        for s in samples:
            f.write(f"{s[0]:.1f},{s[1]},{s[2]:.1f},{s[3]},{s[4]},{s[5]},{s[6]:#x}\n")
    pw = pwd.getpwnam(user)
    for p in [outdir] + glob.glob(os.path.join(outdir, stamp + ".*")):
        os.chown(p, pw.pw_uid, pw.pw_gid)
    print(f"saved {outdir}/{stamp}.txt and .csv")
