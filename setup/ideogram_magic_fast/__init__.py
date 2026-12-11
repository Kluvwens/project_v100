"""Ideogram 4.6 Magic Prompt on llama.cpp (v100 project, IDEOGRAM-4.6.md "Magic Prompt").

ComfyUI's own Ideogram46MagicPrompt decodes Qwen3-VL-8B + the Magic Prompt LoRA at ~5.7 tokens/s on a V100 (fp8
weights are dequantized for every token), ~4 min per text-to-image job. This node runs the same model with the LoRA
merged in (setup/ideogram-magic-merge.py, Q4_K_M GGUF, ~97 tokens/s) on a llama-server it starts for the job, on the
card this ComfyUI uses (CUDA_VISIBLE_DEVICES is inherited), and stops afterwards so nothing stays in VRAM. ComfyUI's
models are unloaded first. Edits load the vision projector too (the LoRA also trained the vision tower).

Everything else (system prompts, user turns, JSON clean-up, key order) is the original node's code: it gets a
stand-in `clip` whose generate() goes to llama-server, so upstream fixes to the node carry over.

keep_words loads ausboss's Keep Words LoRA on top (setup/ideogram-keepwords-gguf.py), which stops the rewrite from
dropping details the user wrote (mostly bodies). Every run appends the prompt, the raw generations (T2I: the brief,
then the caption) and the final caption to IDEOGRAM_MAGIC_LOG (JSON lines; the bot's seed matches jobs.jsonl).

Paths: IDEOGRAM_MAGIC_GGUF, IDEOGRAM_MAGIC_MMPROJ, IDEOGRAM_MAGIC_KEEPWORDS, IDEOGRAM_MAGIC_SERVER,
IDEOGRAM_MAGIC_LOG override the defaults below.
"""
import base64
import json
import logging
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from io import BytesIO

import numpy as np
from PIL import Image
from typing_extensions import override

import comfy.model_management
from comfy_api.latest import ComfyExtension, io
from comfy_extras import nodes_ideogram4 as ideo

_DIR = os.path.expanduser("~/models/llm/ideogram46-magic")
GGUF = os.environ.get("IDEOGRAM_MAGIC_GGUF", os.path.join(_DIR, "magic-q4_k_m.gguf"))
MMPROJ = os.environ.get("IDEOGRAM_MAGIC_MMPROJ", os.path.join(_DIR, "magic-mmproj-f16.gguf"))
KEEPWORDS = os.environ.get("IDEOGRAM_MAGIC_KEEPWORDS", os.path.join(_DIR, "keepwords-lora-f32.gguf"))
SERVER = os.environ.get("IDEOGRAM_MAGIC_SERVER", os.path.expanduser("~/llm/llama-volta/build/bin/llama-server"))
LOG = os.environ.get("IDEOGRAM_MAGIC_LOG", os.path.expanduser("~/discord-bot/magic-captions.jsonl"))
log = logging.getLogger("ideogram_magic_fast")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(url, body, timeout=600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        raise RuntimeError("llama-server: %s" % e.read().decode(errors="replace")[:500])


class LlamaServer:
    """One llama-server for one node run."""

    def __init__(self, vision, ctx, keep_words=False):
        for path in (SERVER, GGUF) + ((MMPROJ,) if vision else ()) + ((KEEPWORDS,) if keep_words else ()):
            if not os.path.exists(path):
                raise FileNotFoundError("Ideogram Magic Prompt (fast): missing %s" % path)
        self.port = _free_port()
        self.url = "http://127.0.0.1:%d" % self.port
        self.log = tempfile.NamedTemporaryFile("w+", prefix="ideogram-magic-", suffix=".log", delete=False)
        cmd = [SERVER, "-m", GGUF, "-ngl", "99", "-c", str(ctx), "-np", "1", "-fa", "on", "--no-warmup",
               "--host", "127.0.0.1", "--port", str(self.port), "--no-webui"]
        if vision:
            cmd += ["--mmproj", MMPROJ]
        if keep_words:
            cmd += ["--lora", KEEPWORDS]
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)

    def wait(self, timeout=180):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited (%s): %s" % (self.proc.returncode, self.tail()))
            try:
                if json.load(urllib.request.urlopen(self.url + "/health", timeout=2)).get("status") == "ok":
                    return time.time() - t0
            except (OSError, ValueError):
                pass
            time.sleep(0.05)
        raise RuntimeError("llama-server did not come up in %d s: %s" % (timeout, self.tail()))

    def tail(self):
        self.log.flush()
        with open(self.log.name, errors="replace") as f:
            return f.read()[-1500:]

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()
        os.unlink(self.log.name)


def _data_url(image):
    # image: [1, H, W, 3] in 0..1 (already shrunk / re-encoded like training by magic_prompt_reference)
    arr = (image[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()).astype(np.uint8)
    buf = BytesIO()
    # PNG on purpose: magic_prompt_reference already did the training JPEG q90 round trip, so a second JPEG here
    # would compress it twice (tried 2026-12-10, shifted the edit Magic Prompt; reverted)
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class LlamaClip:
    """Stands in for the LoRA'd clip in Ideogram46MagicPrompt.execute: tokenize -> request, generate -> llama-server."""

    def __init__(self, server):
        self.server = server
        self.outputs = []  # raw text of every generation, for the caption log

    def tokenize(self, text, images=None, system_prompt="", **kwargs):
        return system_prompt, text, list(images or [])

    def generate(self, tokens, do_sample=True, max_length=2048, temperature=0.7, top_k=20, top_p=0.8, seed=0, **kwargs):
        system, text, images = tokens
        sampling = {"temperature": temperature if do_sample else 0.0, "top_k": top_k, "top_p": top_p, "min_p": 0.0,
                    "repeat_penalty": 1.0, "seed": seed % (2 ** 32)}
        t0 = time.time()
        if images:
            # chat API for pictures; Qwen3-VL's template puts them before the text, as ComfyUI's tokenizer does
            content = [{"type": "image_url", "image_url": {"url": _data_url(im)}} for im in images]
            content.append({"type": "text", "text": text})
            r = _post(self.server.url + "/v1/chat/completions", {
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
                "max_tokens": max_length, **sampling})
            out, n = r["choices"][0]["message"]["content"], r.get("usage", {}).get("completion_tokens", 0)
        else:
            # raw prompt, the exact string ComfyUI's Qwen3-VL tokenizer builds
            raw = "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % (system, text)
            r = _post(self.server.url + "/completion", {"prompt": raw, "n_predict": max_length, "cache_prompt": True, **sampling})
            out, n = r["content"], r.get("tokens_predicted", 0)
        log.info("Ideogram Magic Prompt (fast): %d tokens in %.1f s", n, time.time() - t0)
        self.outputs.append(out)
        return out

    def decode(self, out):
        return out


class Ideogram46MagicPromptFast(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Ideogram46MagicPromptFast",
            display_name="Ideogram 4.6 Magic Prompt (llama.cpp)",
            category="text",
            description="Ideogram 4.6 Magic Prompt on a llama-server with the LoRA merged into Qwen3-VL-8B (Q4_K_M): "
                        "~15 s instead of ~4 min on a V100. Unloads ComfyUI's models first; no clip or LoRA input.",
            inputs=[
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, default=""),
                io.Int.Input("width", min=16, max=16384, step=16, optional=True, force_input=True),
                io.Int.Input("height", min=16, max=16384, step=16, optional=True, force_input=True),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Int.Input("max_length", default=8192, min=1, max=32768, advanced=True),
                io.Float.Input("temperature", default=0.7, min=0.0, max=2.0, step=0.01, advanced=True),
                io.Int.Input("top_k", default=20, min=0, max=1000, advanced=True),
                io.Float.Input("top_p", default=0.8, min=0.0, max=1.0, step=0.01, advanced=True),
                io.Boolean.Input("keep_words", default=False, optional=True,
                                 tooltip="Keep Words LoRA on top: keeps details the prompt names (bodies, nudity)."),
                io.Autogrow.Input("images", optional=True, template=io.Autogrow.TemplateNames(
                    io.Image.Input("image"), names=[f"image{i}" for i in range(1, 51)], min=0),
                    tooltip="Reference images, the first is the image being edited."),
            ],
            outputs=[io.String.Output(display_name="caption")],
        )

    @classmethod
    def execute(cls, prompt, seed, width=None, height=None, max_length=8192, temperature=0.7, top_k=20, top_p=0.8,
                keep_words=False, images: io.Autogrow.Type = None) -> io.NodeOutput:
        n_images = sum(b.shape[0] for b in (images or {}).values() if b is not None)
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        # prompt + output (capped at 8192 for text), plus up to 1024 vision tokens per picture (<= 1024 px, 32 px/patch)
        ctx = min(2048 + max_length, 8192) + 1100 * n_images
        server = LlamaServer(vision=n_images > 0, ctx=ctx, keep_words=keep_words)
        clip, out, t0 = LlamaClip(server), None, time.time()
        try:
            log.info("Ideogram Magic Prompt (fast): llama-server up in %.1f s", server.wait())
            out = ideo.Ideogram46MagicPrompt.execute(clip, prompt, seed, width=width, height=height,
                                                     max_length=max_length, temperature=temperature, top_k=top_k,
                                                     top_p=top_p, images=images)
            return out
        finally:
            server.stop()
            _log_caption(prompt, seed, n_images, keep_words, clip.outputs, out.result[0] if out else None, time.time() - t0)


def _log_caption(prompt, seed, n_images, keep_words, raw, caption, seconds):
    if not LOG:
        return
    try:
        with open(LOG, "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), "seed": seed,
                                "prompt": prompt, "images": n_images, "keep_words": keep_words,
                                "seconds": round(seconds, 1), "raw": raw, "caption": caption},
                               ensure_ascii=False) + "\n")
    except OSError as e:
        log.warning("Ideogram Magic Prompt (fast): caption log %s: %s", LOG, e)


class IdeogramMagicFastExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [Ideogram46MagicPromptFast]


async def comfy_entrypoint() -> IdeogramMagicFastExtension:
    return IdeogramMagicFastExtension()
