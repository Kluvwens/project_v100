"""Ideogram 4.6 Magic Prompt on llama.cpp (v100 project, IDEOGRAM-4.6.md "Magic Prompt"), and H3MagicPrompt, the same
for MiniMax H3 video prompts (video_enhancer.py, VIDEO-ENHANCER.md).

backend "qwen3vl" (default since 2026-12-12): our own enhancer, prompt_enhancer.py, on an abliterated Qwen3-VL-8B
Instruct (prithivMLmods v2, Q4_K_M + mmproj f16): illustration unless the prompt cues a medium, explicit words kept,
clothed unless nudity is asked; ~10.5 s a T2I caption, ~5 s an edit. (2026-12-11 it ran on Gemma-4-E4B Uncensored,
dropped 2026-12-12: its vision misread edit references.)
backend "qwen-magic": the official Magic Prompt LoRA merged into Qwen3-VL-8B, as below; its GGUFs were archived to
/mnt/hdd/llm/ideogram46-magic on 2026-12-11 (slower first load from the HDD), kept in case the enhancer shows problems.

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

Paths: IDEOGRAM_MAGIC_GGUF, IDEOGRAM_MAGIC_MMPROJ, IDEOGRAM_MAGIC_KEEPWORDS, IDEOGRAM_ENHANCER_GGUF,
IDEOGRAM_ENHANCER_MMPROJ, IDEOGRAM_MAGIC_SERVER, IDEOGRAM_MAGIC_LOG override the defaults below; IDEOGRAM_MAGIC_BACKEND
overrides the backend for every run (qwen3vl / qwen-magic).
"""
import base64
import json
import logging
import os
import socket
import subprocess
import tempfile
import threading
from concurrent.futures import Future, wait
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

from . import prompt_enhancer, video_enhancer

_DIR = "/mnt/hdd/llm/ideogram46-magic"  # archived 2026-12-11; was ~/models/llm/ideogram46-magic
GGUF = os.environ.get("IDEOGRAM_MAGIC_GGUF", os.path.join(_DIR, "magic-q4_k_m.gguf"))
MMPROJ = os.environ.get("IDEOGRAM_MAGIC_MMPROJ", os.path.join(_DIR, "magic-mmproj-f16.gguf"))
KEEPWORDS = os.environ.get("IDEOGRAM_MAGIC_KEEPWORDS", os.path.join(_DIR, "keepwords-lora-f32.gguf"))
_EDIR = os.path.expanduser("~/models/llm/qwen3vl-8b-abliterated")
ENHANCER = os.environ.get("IDEOGRAM_ENHANCER_GGUF", os.path.join(_EDIR, "Qwen3-VL-8B-Instruct-abliterated-v2.Q4_K_M.gguf"))
ENHANCER_MMPROJ = os.environ.get("IDEOGRAM_ENHANCER_MMPROJ",
                                 os.path.join(_EDIR, "Qwen3-VL-8B-Instruct-abliterated-v2.mmproj-f16.gguf"))
BACKENDS = ["qwen3vl", "qwen-magic"]
SERVER = os.environ.get("IDEOGRAM_MAGIC_SERVER", os.path.expanduser("~/llm/llama-volta/build/bin/llama-server"))
LOG = os.environ.get("IDEOGRAM_MAGIC_LOG", os.path.expanduser("~/discord-bot/magic-captions.jsonl"))
log = logging.getLogger("ideogram_magic_fast")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(url, body, timeout=600):
    result = Future()

    def fetch():
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                result.set_result(json.load(response))
        except urllib.error.HTTPError as e:
            with e:
                result.set_exception(RuntimeError("llama-server HTTP %s" % e.code))
        except Exception as e:
            result.set_exception(e)

    # Killing the per-job server in execute's finally also releases a blocked read.
    deadline = time.monotonic() + timeout
    comfy.model_management.throw_exception_if_processing_interrupted()
    threading.Thread(target=fetch, daemon=True).start()
    while not result.done():
        comfy.model_management.throw_exception_if_processing_interrupted()
        if time.monotonic() >= deadline:
            raise TimeoutError("Caption request exceeded its deadline")
        wait([result], timeout=0.25)
    comfy.model_management.throw_exception_if_processing_interrupted()
    r = result.result()
    reason = r["choices"][0].get("finish_reason") if "choices" in r else r.get("stop_type")
    log.info("Caption finish reason %s", reason)
    if reason in ("length", "limit") or r.get("stopped_limit") or r.get("truncated"):
        # ValueError: prompt_enhancer.caption retries those on the next seed. A caption that runs on to the token
        # limit is usually a one-off of its seed (1 of 16 live on 2026-12-12, fine on the retry seed).
        raise ValueError("Incomplete caption. Shorten the prompt or raise the output limit.")
    return r


class LlamaServer:
    """One llama-server for one node run."""

    def __init__(self, vision, ctx, keep_words=False, backend="qwen-magic"):
        enhancer = backend == "qwen3vl"
        model, mmproj = (ENHANCER, ENHANCER_MMPROJ) if enhancer else (GGUF, MMPROJ)
        for path in (SERVER, model) + ((mmproj,) if vision else ()) + ((KEEPWORDS,) if keep_words and not enhancer else ()):
            if not os.path.exists(path):
                raise FileNotFoundError("Ideogram Magic Prompt (fast): missing %s" % path)
        self.port = _free_port()
        self.url = "http://127.0.0.1:%d" % self.port
        self.log = tempfile.NamedTemporaryFile("w+", prefix="ideogram-magic-", suffix=".log", delete=False)
        cmd = [SERVER, "-m", model, "-ngl", "99", "-c", str(ctx), "-np", "1", "-fa", "on", "--no-warmup",
               "--host", "127.0.0.1", "--port", str(self.port), "--no-webui"]
        if enhancer:  # chat template + JSON schema; budget 0 keeps any thinking off (Gemma ignored enable_thinking)
            cmd += ["--jinja", "--reasoning-budget", "0"]
        if vision:
            cmd += ["--mmproj", mmproj]
        if keep_words and not enhancer:
            cmd += ["--lora", KEEPWORDS]
        try:
            self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        except OSError:
            self.log.close()
            os.unlink(self.log.name)
            raise

    def wait(self, timeout=180):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            comfy.model_management.throw_exception_if_processing_interrupted()
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited (%s): %s" % (self.proc.returncode, self.tail()))
            try:
                if json.load(urllib.request.urlopen(self.url + "/health", timeout=2)).get("status") == "ok":
                    return time.monotonic() - t0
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
                self.proc.wait(5)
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


class EnhancerChat:
    """chat(system, content, schema, seed) for prompt_enhancer: one chat request with the caption's JSON schema.
    Only the last try (prompt_enhancer.caption sets last_try) gets the whole output budget: valid captions top out
    near 1,400 tokens (32 logged by 2026-12-15), so an earlier try cut at SHORT_LIMIT is a runaway and costs half
    as long; a genuinely long caption still gets the full budget on the last try."""
    SHORT_LIMIT = 2048

    def __init__(self, server, max_length, temperature, top_k, top_p):
        self.server, self.outputs, self.last_try = server, [], False
        self.max_tokens = min(max_length, 4096)
        self.sampling = {"temperature": temperature, "top_k": top_k, "top_p": top_p, "min_p": 0.0, "repeat_penalty": 1.0}

    def __call__(self, system, content, schema, seed):
        t0 = time.time()
        limit = self.max_tokens if self.last_try else min(self.max_tokens, self.SHORT_LIMIT)
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
                "seed": seed % (2 ** 32), "max_tokens": limit, **self.sampling}
        if schema is not None:  # None: free text (the edit's first look at the pictures)
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "caption", "schema": schema}}
        r = _post(self.server.url + "/v1/chat/completions", body)
        out = r["choices"][0]["message"]["content"]
        log.info("Ideogram Magic Prompt (Qwen3-VL): %d tokens in %.1f s",
                 r.get("usage", {}).get("completion_tokens", 0), time.time() - t0)
        self.outputs.append(out)
        return out


class Ideogram46MagicPromptFast(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Ideogram46MagicPromptFast",
            display_name="Ideogram 4.6 Magic Prompt (llama.cpp)",
            category="text",
            description="Ideogram 4.6 prompt rewrite on a per-job llama-server. qwen3vl (default): our enhancer on an "
                        "abliterated Qwen3-VL-8B, ~10.5 s. qwen-magic: the official Magic Prompt LoRA merged into "
                        "Qwen3-VL-8B (Q4_K_M), ~15 s. Unloads ComfyUI's models first; no clip or LoRA input.",
            inputs=[
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, default=""),
                io.Combo.Input("backend", options=BACKENDS, default="qwen3vl", optional=True,
                               tooltip="qwen3vl: own enhancer (illustration unless the prompt names a medium, keeps "
                                       "explicit words). qwen-magic: the official Magic Prompt (GGUF on the HDD)."),
                io.Int.Input("width", min=16, max=16384, step=16, optional=True, force_input=True),
                io.Int.Input("height", min=16, max=16384, step=16, optional=True, force_input=True),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Int.Input("max_length", default=8192, min=1, max=8192, advanced=True,
                             tooltip="Output budget, up to 4096 tokens for qwen3vl or 8192 for qwen-magic."),
                io.Float.Input("temperature", default=0.7, min=0.0, max=2.0, step=0.01, advanced=True),
                io.Int.Input("top_k", default=20, min=0, max=1000, advanced=True),
                io.Float.Input("top_p", default=0.8, min=0.0, max=1.0, step=0.01, advanced=True),
                io.Boolean.Input("keep_words", default=False, optional=True,
                                 tooltip="qwen-magic only: Keep Words LoRA on top, keeps details the prompt names."),
                io.Autogrow.Input("images", optional=True, template=io.Autogrow.TemplateNames(
                    io.Image.Input("image"), names=[f"image{i}" for i in range(1, 51)], min=0),
                    tooltip="Reference images, the first is the image being edited."),
            ],
            outputs=[io.String.Output(display_name="caption")],
        )

    @classmethod
    def execute(cls, prompt, seed, width=None, height=None, max_length=8192, temperature=0.7, top_k=20, top_p=0.8,
                keep_words=False, backend="qwen3vl", images: io.Autogrow.Type = None) -> io.NodeOutput:
        backend = os.environ.get("IDEOGRAM_MAGIC_BACKEND") or backend
        if backend not in BACKENDS:
            raise ValueError("Ideogram Magic Prompt: unknown backend %r" % backend)
        refs = [b[i:i + 1] for b in (images or {}).values() if b is not None for i in range(b.shape[0])]
        n_images = len(refs)
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        # Reserve room for the instructions and user input in addition to the output.
        max_length = min(max_length, 4096 if backend == "qwen3vl" else 8192)
        ctx = (12288 if backend == "qwen3vl" else 8192) + max_length + 1100 * n_images
        keep_words = keep_words and backend == "qwen-magic"
        server = LlamaServer(vision=n_images > 0, ctx=ctx, keep_words=keep_words, backend=backend)
        out, why, t0 = None, [], time.time()
        clip = (EnhancerChat(server, max_length, temperature, top_k, top_p) if backend == "qwen3vl" else LlamaClip(server))
        try:
            log.info("Ideogram Magic Prompt (%s): llama-server up in %.1f s", backend, server.wait())
            if backend == "qwen3vl":
                cap, why = prompt_enhancer.caption(clip, prompt, seed, width=width, height=height, images=refs)
                if why:
                    log.info("Ideogram Magic Prompt (Qwen3-VL): retried %d time(s): %s", len(why), why)
                out = io.NodeOutput(cap)
            else:
                out = ideo.Ideogram46MagicPrompt.execute(clip, prompt, seed, width=width, height=height,
                                                         max_length=max_length, temperature=temperature, top_k=top_k,
                                                         top_p=top_p, images=images)
            return out
        finally:
            server.stop()
            _log_caption(prompt, seed, n_images, keep_words, backend, clip.outputs, why,
                         out.result[0] if out else None, time.time() - t0)


class H3MagicPrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3MagicPrompt",
            display_name="MiniMax H3 Magic Prompt (llama.cpp)",
            category="text",
            description="Rewrites a short idea, with the start / end image or reference pictures, into MiniMax H3's structured video prompt "
                        "(Qwen3-VL-8B on a per-job llama-server). If it fails, the prompt goes through unchanged.",
            inputs=[
                io.String.Input("prompt", multiline=True, default=""),
                io.Int.Input("seconds", default=5, min=1, max=60),
                io.Int.Input("width", default=864, min=16, max=16384, step=16),
                io.Int.Input("height", default=480, min=16, max=16384, step=16),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.String.Input("align", default="", optional=True, advanced=True,
                                tooltip="First line for start / end images; [Shot LAST] becomes the final shot's number."),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
                *[io.Image.Input("picture_%d" % i, optional=True, tooltip="Reference <Picture %d>: switches to H3's "
                                 "reference format (start / end image and align are then ignored)." % i) for i in range(1, 6)],
                io.Int.Input("sounds", default=0, min=0, max=3, optional=True, tooltip="How many reference sounds H3 gets."),
            ],
            outputs=[io.String.Output(display_name="prompt")],
        )

    @classmethod
    def execute(cls, prompt, seconds, width, height, seed, align="", first_frame=None, last_frame=None, sounds=0,
                **pictures) -> io.NodeOutput:
        refs = [ideo.magic_prompt_reference(pictures[k][:1]) for k in sorted(pictures) if pictures[k] is not None]
        n_images = len(refs) or sum(f is not None for f in (first_frame, last_frame))
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        text, why, outputs, server, t0 = None, [], [], None, time.time()
        try:
            server = LlamaServer(vision=n_images > 0, ctx=8192 + 1100 * n_images, backend="qwen3vl")
            log.info("H3 Magic Prompt: llama-server up in %.1f s", server.wait())
            chat = EnhancerChat(server, 2048, 0.7, 20, 0.8)
            outputs = chat.outputs
            if refs:
                text, why, used = video_enhancer.enhance_ref(chat, prompt, seed, seconds, width, height, refs, sounds)
            else:
                text, why, used = video_enhancer.enhance(
                    chat, prompt, seed, seconds, width, height, align=align,
                    first=None if first_frame is None else first_frame[:1], last=None if last_frame is None else last_frame[:1])
            log.info("H3 Magic Prompt: %s in %.1f s%s", "done" if used else "no usable rewrite, prompt unchanged",
                     time.time() - t0, "; tries with problems: %s" % why if why else "")
        except Exception as e:  # a cancelled job raises a BaseException and passes through
            log.exception("H3 Magic Prompt failed, prompt unchanged")
            why = why + ["failed: %s" % str(e)[:200]]
            line = align.replace(video_enhancer.LAST_SHOT, "[Shot 1]")
            text = (line + "\n\n" if line else "") + prompt
        finally:
            if server:
                server.stop()
            _log_caption(prompt, seed, n_images, False, "h3-video", outputs, why, text, time.time() - t0)
        return io.NodeOutput(text)


def _log_caption(prompt, seed, n_images, keep_words, backend, raw, retries, caption, seconds):
    if not LOG:
        return
    try:
        with open(LOG, "a", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), "seed": seed,
                                "prompt": prompt, "images": n_images, "backend": backend, "keep_words": keep_words,
                                "seconds": round(seconds, 1), "retries": retries, "raw": raw, "caption": caption},
                               ensure_ascii=False) + "\n")
    except OSError as e:
        log.warning("Ideogram Magic Prompt (fast): caption log %s: %s", LOG, e)


class IdeogramMagicFastExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [Ideogram46MagicPromptFast, H3MagicPrompt]


async def comfy_entrypoint() -> IdeogramMagicFastExtension:
    return IdeogramMagicFastExtension()
