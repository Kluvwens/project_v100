# Checks vram_probe.Probe with a fake torch and model list (no GPU, no ComfyUI): python3 test_probe.py
import importlib.util
import os
import sys
from types import SimpleNamespace

os.environ["V100_VRAM_PROBE"] = "0"  # import the class only, don't patch anything
spec = importlib.util.spec_from_file_location("vram_probe", os.path.join(os.path.dirname(__file__), "__init__.py"))
vp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vp)
GB = 1024 ** 3


class FakeCuda:
    def __init__(self):
        self.peak, self.free, self.resets = 0, 30 * GB, 0

    def max_memory_allocated(self):
        return self.peak

    def reset_peak_memory_stats(self):
        self.peak, self.resets = 0, self.resets + 1

    def mem_get_info(self):
        return self.free, 32 * GB


class Patcher:
    def __init__(self, cls, size, loaded):
        self.model = type(cls, (), {})()
        self.size, self.loaded = size, loaded

    def model_size(self):
        return self.size

    def loaded_size(self):
        return self.loaded


cuda = FakeCuda()
dit = SimpleNamespace(model=Patcher("MiniMaxH3", 21 * GB, 0), currently_used=False)
te = SimpleNamespace(model=Patcher("TEModel", 15 * GB, 15 * GB), currently_used=True)
mm = SimpleNamespace(current_loaded_models=[dit, te])
p = vp.Probe(SimpleNamespace(cuda=cuda), mm)
fails = 0


def ok(name, cond):
    global fails
    print(("ok   " if cond else "FAIL ") + name)
    fails += not cond


ok("other prompts and events are ignored", p.event("executing", {"node": "x", "prompt_id": "a"}) is None)
p.event("execution_start", {"prompt_id": "a"})
p.event("executing", {"node": "clip", "prompt_id": "a"})
cuda.peak, cuda.free = 2 * GB, 14 * GB
p.event("executing", {"node": "sampler", "prompt_id": "a"})  # clip ends: TE in use
te.currently_used, dit.currently_used, dit.model.loaded = False, True, 18 * GB
cuda.peak, cuda.free = 6 * GB, 1 * GB
p.event("progress", {"node": "sampler", "prompt_id": "a"})
out = p.event("execution_success", {"prompt_id": "a"})
ok("per node: work peak, models in use (full, in VRAM), free",
   out["nodes"] == {"clip": [2.0, 15.0, 15.0, 14.0], "sampler": [6.0, 21.0, 18.0, 1.0]})
ok("models: full size and most in VRAM", out["models"] == {"TEModel": [15.0, 15.0], "MiniMaxH3": [21.0, 18.0]})
ok("card size and lowest free", out["card"] == 32.0 and out["free_min"] == 1.0 and out["prompt_id"] == "a")
ok("peak counter reset at start and at every node change", cuda.resets == 4)
ok("nothing more after the end", p.event("executing", {"node": None, "prompt_id": "a"}) is None)
sys.exit(1 if fails else 0)
