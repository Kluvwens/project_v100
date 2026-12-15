# Small async ComfyUI client: queue an API graph, follow its progress over the websocket, fetch the outputs.
import asyncio
import json
import time
import uuid

import aiohttp


# ComfyUI keeps its queue and history in memory, so once its port refuses connections the job is gone. A short
# grace only covers a blip: waiting for the job's full timeout would hold the card's lane (and the bot's own
# restart of ComfyUI, which happens when the next job starts) for half an hour or more.
OFFLINE_GRACE = 30


class ComfyError(Exception):
    pass


class Interrupted(ComfyError):
    pass


def _prompt_error(j):
    """Readable text from a rejected /prompt (bad graph, missing model file, ...)."""
    err = (j or {}).get("error", {})
    parts = [err.get("message", "ComfyUI rejected the job")]
    for node, ne in (j or {}).get("node_errors", {}).items():
        for e in ne.get("errors", []):
            parts.append(f"{ne.get('class_type', node)}: {e.get('message')} {e.get('details', '')}".strip())
    return "; ".join(parts)


class Timing:
    """Where a job's time went inside ComfyUI, from its websocket messages. ComfyUI runs one node at a time, so a
    node's time is from its "executing" message to the next one. Nodes whose output ComfyUI kept from the previous
    job arrive in one "execution_cached" message and don't run: a cached "unet" means no model switch. The model
    weights go to the GPU inside the sampler node, so "first_step" (sampler start to its first progress message =
    load + 1 step) next to "seconds / steps" shows the load cost."""

    def __init__(self):
        self.prep = None          # /prompt accepted -> first node running
        self.nodes = {}           # node id -> seconds
        self.first_step = {}      # node id -> seconds to its first progress message
        self.steps = {}           # node id -> its progress max (sampler steps)
        self.cached = []
        self.vram = None          # the job's "v100.vram" message from custom node vram_probe (README "Job log")
        self._accepted = None
        self._node = None
        self._since = None

    def accepted(self, now=None):
        self._accepted = time.monotonic() if now is None else now

    def node(self, node, now=None):
        """A node starts running (node None: the job is done)."""
        now = time.monotonic() if now is None else now
        if self._node is not None:
            self.nodes[self._node] = round(self.nodes.get(self._node, 0) + now - self._since, 2)
        elif self.prep is None and self._accepted is not None and node is not None:
            self.prep = round(now - self._accepted, 2)
        self._node, self._since = node, now

    def progress(self, node, value, mx, now=None):
        now = time.monotonic() if now is None else now
        if node == self._node and node not in self.first_step:
            self.first_step[node] = round(now - self._since, 2)
        if mx:
            self.steps[node] = mx

    def done(self, now=None):
        self.node(None, now)

    def as_dict(self):
        d = {"prep": self.prep, "nodes": self.nodes, "first_step": self.first_step, "steps": self.steps,
             "cached": self.cached}
        return {k: v for k, v in d.items() if v not in (None, {}, [])}


class Comfy:
    def __init__(self, url):
        self.url = url.rstrip("/")
        self._session = None

    async def session(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300))
        return self._session

    async def close(self):
        if self._session:
            await self._session.close()

    async def up(self):
        try:
            s = await self.session()
            async with s.get(self.url + "/system_stats", timeout=aiohttp.ClientTimeout(total=3)) as r:
                return r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False

    async def upload(self, data, filename):
        """Put an image in ComfyUI's input/discord/ folder; returns the name LoadImage wants."""
        s = await self.session()
        form = aiohttp.FormData()
        form.add_field("image", data, filename=filename)
        form.add_field("subfolder", "discord")
        form.add_field("overwrite", "true")
        async with s.post(self.url + "/upload/image", data=form) as r:
            if r.status != 200:
                raise ComfyError(f"image upload failed (HTTP {r.status})")
            j = await r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    async def cancel(self, prompt_id):
        """Bound the entire cancellation attempt, including both requests."""
        s = await self.session()
        async with asyncio.timeout(5):
            for path, body in (("/queue", {"delete": [prompt_id]}), ("/interrupt", {"prompt_id": prompt_id})):
                async with s.post(self.url + path, json=body) as r:
                    if r.status != 200:
                        raise ComfyError(f"{path} answered HTTP {r.status}")

    async def _history(self, prompt_id):
        s = await self.session()
        async with s.get(f"{self.url}/history/{prompt_id}") as r:
            r.raise_for_status()
            return (await r.json()).get(prompt_id)

    async def _queued(self, prompt_id):
        """True if the prompt is waiting or running in ComfyUI's queue."""
        s = await self.session()
        async with s.get(self.url + "/queue") as r:
            r.raise_for_status()
            q = await r.json()
        return any(item[1] == prompt_id for item in q.get("queue_running", []) + q.get("queue_pending", []))

    async def stats(self):
        """ComfyUI's /system_stats (RAM, VRAM per device, version), or None if it doesn't answer."""
        try:
            s = await self.session()
            async with s.get(self.url + "/system_stats", timeout=aiohttp.ClientTimeout(total=3)) as r:
                return await r.json() if r.status == 200 else None
        except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError):
            return None

    async def free(self):
        """Ask ComfyUI to unload its models and free VRAM. It does this between jobs, so a running one finishes."""
        s = await self.session()
        async with s.post(self.url + "/free", json={"unload_models": True, "free_memory": True},
                          timeout=aiohttp.ClientTimeout(total=5)) as r:
            if r.status != 200:
                raise ComfyError(f"/free answered HTTP {r.status}")

    async def run(self, graph, on_queued=None, on_progress=None, timeout=1800, resume=None, timing=None,
                  on_submitting=None):
        """Queue `graph` and wait for it. on_queued(prompt_id, client_id) runs once it's accepted; on_progress(node,
        value, max) as nodes start (value None) and samplers step. Returns [(relative path, bytes or None)] for saved outputs. None means unavailable.
        resume=(prompt_id, client_id) follows a job queued earlier (before a bot restart) instead of queueing graph.
        on_submitting(pid, cid) persists the proposed UUID before any POST. Never replay a POST on a lost reply.
        timing: a Timing to fill in (a resumed job's only covers the part after the restart)."""
        timing = timing or Timing()
        s = await self.session()
        cid = resume[1] if resume else uuid.uuid4().hex
        pid = resume[0] if resume else None
        deadline = asyncio.timeout(timeout)
        absent = 0
        offline_since = None
        try:
            async with deadline:
                while True:
                    try:
                        # Query history even if a fresh WebSocket cannot be established.
                        if pid is not None:
                            entry = await self._history(pid)
                            offline_since = None
                            if entry:
                                break
                            if not await self._queued(pid):
                                # An interrupted POST can still be in server-side validation. Give
                                # it a bounded grace period, then fail without resubmitting.
                                absent += 1
                                if absent >= 6:
                                    entry = await self._history(pid)
                                    if entry:
                                        break
                                    raise ComfyError("couldn't confirm this job in the image server's queue or history")
                                await asyncio.sleep(2)
                                continue
                            absent = 0
                        async with s.ws_connect(f"{self.url}/ws?clientId={cid}", heartbeat=30, max_msg_size=0) as ws:
                            if pid is None:
                                proposed = str(uuid.uuid4())
                                if on_submitting:
                                    await on_submitting(proposed, cid)
                                pid = proposed
                                async with s.post(self.url + "/prompt", json={"prompt": graph, "client_id": cid,
                                                                           "prompt_id": pid}) as r:
                                    if r.status >= 400:  # 5xx too: ComfyUI failed before it queued the job
                                        try:
                                            error = _prompt_error(await r.json(content_type=None))
                                        except (ValueError, AttributeError):
                                            error = f"ComfyUI rejected the job (HTTP {r.status})"
                                        raise ComfyError(error)
                                    j = await r.json(content_type=None)
                                pid = j["prompt_id"]
                                timing.accepted()
                                if on_queued:
                                    await on_queued(pid, cid)
                            if await self._follow(ws, pid, timing, on_progress):
                                entry = await self._history(pid)
                                if entry:
                                    break
                    except aiohttp.ClientConnectorError as exc:
                        if pid is None:
                            raise
                        offline_since = offline_since or time.monotonic()
                        if time.monotonic() - offline_since >= OFFLINE_GRACE:
                            raise ComfyError("the image server stopped before the job finished") from exc
                    except (aiohttp.ClientError, TimeoutError, json.JSONDecodeError):
                        if pid is None:
                            raise
                    await asyncio.sleep(2)
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            if pid:
                try:
                    await self.cancel(pid)
                except (aiohttp.ClientError, TimeoutError, ComfyError):
                    raise ComfyError("timed out, cancellation could not be confirmed") from exc
            raise ComfyError(f"timed out after {max(1, round(timeout / 60))} min") from exc

        timing.done()
        if not entry:
            raise ComfyError("the image server stopped before the job finished")
        for kind, data in entry.get("status", {}).get("messages", []):
            if kind == "execution_error":
                raise ComfyError(f"{data.get('node_type')}: {str(data.get('exception_message', '')).strip()}")
            if kind == "execution_interrupted":
                raise Interrupted("cancelled")
        files = []
        for out in entry.get("outputs", {}).values():
            for items in out.values():
                for f in items if isinstance(items, list) else []:
                    if isinstance(f, dict) and f.get("filename") and f.get("type") == "output":
                        params = {"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": "output"}
                        data = await self._download(s, params)
                        folder = params["subfolder"].strip("/")
                        name = (folder + "/" if folder else "") + f["filename"]
                        files.append((name, data or None))
        if not files:
            raise ComfyError("the job finished but saved nothing")
        return files


    async def _download(self, session, params):
        # One broken stream should not discard other, successfully downloaded outputs.
        for delay in (0, 1, 3):
            if delay:
                await asyncio.sleep(delay)
            try:
                async with session.get(self.url + "/view", params=params,
                                       timeout=aiohttp.ClientTimeout(total=60)) as response:
                    if response.status == 200:
                        return await response.read()
                    if 400 <= response.status < 500 and response.status != 429:
                        return None
            except (aiohttp.ClientError, TimeoutError):
                pass
        return None

    async def _follow(self, ws, pid, timing, on_progress):
        """True on completion, False to reconnect. Caller owns the end-to-end deadline."""
        while True:
            try:
                msg = await ws.receive(timeout=15)
            except TimeoutError:
                if await self._queued(pid):
                    continue
                if await self._history(pid):
                    return True
                raise Interrupted("removed from the queue")
            if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                return False
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue  # binary = live previews
            m = json.loads(msg.data)
            t, d = m.get("type"), m.get("data", {})
            if d.get("prompt_id") != pid:
                continue
            if t == "executing":
                timing.node(d.get("node"))
                if d.get("node") is None:
                    break
                if on_progress:
                    await on_progress(d["node"], None, None)
            elif t == "execution_cached":
                timing.cached = [str(n) for n in d.get("nodes", [])]
            elif t == "v100.vram":  # sent just before the job's end message
                timing.vram = {k: v for k, v in d.items() if k != "prompt_id"}
            elif t == "progress":
                timing.progress(d.get("node"), d.get("value"), d.get("max"))
                if on_progress:
                    await on_progress(d.get("node"), d.get("value"), d.get("max"))
            elif t == "execution_success":
                timing.done()
                break
            elif t == "execution_interrupted":
                raise Interrupted("cancelled")
            elif t == "execution_error":
                raise ComfyError(f"{d.get('node_type')}: {str(d.get('exception_message', '')).strip()}")
        return True
