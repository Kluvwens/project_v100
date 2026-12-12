"""ComfyUI admission gate during a managed card handoff (install on both lanes)."""
import fcntl
import os
from pathlib import Path

from aiohttp import web
from server import PromptServer

LANE = os.environ.get("V100_LANE")
NODE_CLASS_MAPPINGS = {}


@web.middleware
async def admission(request, handler):
    if request.method == "POST" and request.path.rstrip("/").endswith("/prompt"):
        with (Path.home() / f".v100-{LANE}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise web.HTTPServiceUnavailable(text="GPU handoff in progress. Retry shortly.")
            return await handler(request)
    response = await handler(request)
    if request.method == "GET" and request.path == "/queue":
        response.headers["X-V100-Lane"] = LANE
    return response


if LANE in ("big", "small"):
    PromptServer.instance.app.middlewares.append(admission)
