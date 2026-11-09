# Quick sanity check that PyTorch can actually use the V100 (sm_70).
import time
import torch

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("arch list", torch.cuda.get_arch_list())
print("device", torch.cuda.get_device_name(0), "cc", torch.cuda.get_device_capability(0))

a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
for _ in range(3):
    a @ a
torch.cuda.synchronize()
n = 50
t = time.time()
for _ in range(n):
    a @ a
torch.cuda.synchronize()
print("fp16 matmul TFLOPS:", round(n * 2 * 8192**3 / (time.time() - t) / 1e12, 1))
print("bf16 supported:", torch.cuda.is_bf16_supported())
