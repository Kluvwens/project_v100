# Steady fp16 GEMM load on every GPU for --mins minutes (fan curve test). Ctrl-C stops.
import sys, threading, time, torch
mins = float(sys.argv[1]) if len(sys.argv) > 1 else 10
stop = time.time() + mins * 60
def run(i):
    torch.cuda.set_device(i)
    a = torch.randn(8192, 8192, device=i, dtype=torch.half); b = torch.randn_like(a)
    while time.time() < stop:
        for _ in range(20): c = a @ b
        torch.cuda.synchronize(i)
ts = [threading.Thread(target=run, args=(i,)) for i in range(torch.cuda.device_count())]
[t.start() for t in ts]; [t.join() for t in ts]
