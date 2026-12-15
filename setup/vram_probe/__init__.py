# ComfyUI startup patch: per-job VRAM numbers for the Discord bot's job log (added 2026-12-14).
#
# nvidia-smi's "used" says little here: ComfyUI's dynamic VRAM keeps every model it can in VRAM until something else
# needs the room, so a card looks full even when idle. This reads what a job actually needed, per node:
#   work    peak of PyTorch's allocator during the node (activations, latents, KV caches, cast buffers). Model
#           weights under dynamic VRAM live in comfy-aimdo's own mapping, not in this.
#   models  the models the node's loader marked in use: full size, and how much of it was in VRAM when the node ended
#   free    the card's free memory when the node ended (cudaMemGetInfo; everything counted, other processes too)
# Rough leeway of a node: card - work - full size of its models. Negative means weights stream from RAM during it.
#
# Cost: no thread, no polling, no GPU sync. At each node start/end it reads the allocator's counters (host-side),
# cudaMemGetInfo and the loaded-model list: well under a millisecond per node. Nothing is sent to the GPU.
# Output: one websocket message {"type": "v100.vram", "data": {"prompt_id", ...}} to the prompt's client, right
# before execution_success / execution_error / execution_interrupted. Not stored anywhere in ComfyUI.
#   V100_VRAM_PROBE=0   turn it off (the bot then just logs no "vram")
# Remove this folder to undo.
import logging
import os

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

GB = 1024 ** 3
END_EVENTS = ("execution_success", "execution_error", "execution_interrupted")


def _gb(n):
    return round(n / GB, 2)


class Probe:
    def __init__(self, torch, mm):
        self.torch, self.mm = torch, mm
        self.pid = None
        self.node = None
        self.nodes = {}   # node id -> [work GB, models full GB, models in VRAM GB, free GB]
        self.models = {}  # model class -> [full GB, most in VRAM GB]
        self.free_min = None

    def _used_models(self):
        full = loaded = 0
        for lm in list(self.mm.current_loaded_models):
            if not getattr(lm, "currently_used", False):
                continue
            m = lm.model
            if m is None:
                continue
            try:
                size, res = m.model_size(), m.loaded_size()
            except Exception:
                continue
            full += size
            loaded += res
            name = type(getattr(m, "model", m)).__name__
            entry = self.models.setdefault(name, [_gb(size), 0.0])
            entry[1] = max(entry[1], _gb(res))
        return full, loaded

    def _close_node(self):
        cuda = self.torch.cuda
        work = cuda.max_memory_allocated()
        cuda.reset_peak_memory_stats()
        free, _ = cuda.mem_get_info()
        self.free_min = free if self.free_min is None else min(self.free_min, free)
        if self.node is None:
            return
        full, loaded = self._used_models()
        prev = self.nodes.get(self.node)
        row = [_gb(work), _gb(full), _gb(loaded), _gb(free)]
        if prev:  # a node that runs twice (subgraph expansion): keep the bigger numbers
            row = [max(a, b) for a, b in zip(prev, row[:3])] + [min(prev[3], row[3])]
        self.nodes[self.node] = row

    def event(self, event, data):
        pid = data.get("prompt_id") if isinstance(data, dict) else None
        if event == "execution_start":
            self.pid, self.node, self.nodes, self.models, self.free_min = pid, None, {}, {}, None
            self.torch.cuda.reset_peak_memory_stats()
            return None
        if pid is None or pid != self.pid:
            return None
        if event == "executing":
            self._close_node()
            self.node = data.get("node")
            return None
        if event in END_EVENTS:
            self._close_node()
            self.node, self.pid = None, None
            _, total = self.torch.cuda.mem_get_info()
            return {"prompt_id": pid, "card": _gb(total), "free_min": _gb(self.free_min or 0),
                    "nodes": self.nodes, "models": self.models}
        return None


def _install():
    import torch
    if not torch.cuda.is_available():
        return
    import comfy.model_management as mm
    import server

    probe = Probe(torch, mm)
    original = server.PromptServer.send_sync

    def send_sync(self, event, data, sid=None):
        if event in ("execution_start", "executing") or event in END_EVENTS:
            try:
                out = probe.event(event, data)
            except Exception:  # never let the probe break a job
                logging.exception("vram_probe: skipped")
                out = None
            if out is not None:
                original(self, "v100.vram", out, sid)
        return original(self, event, data, sid)

    server.PromptServer.send_sync = send_sync
    logging.info("vram_probe: per-node VRAM peaks go to each job's client as 'v100.vram'")


if os.environ.get("V100_VRAM_PROBE", "1") != "0":
    try:
        _install()
    except Exception:
        logging.exception("vram_probe: not installed")
