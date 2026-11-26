# Small async ComfyUI client: queue an API graph, follow its progress over the websocket, fetch the outputs.
import asyncio
import json
import time
import uuid

import aiohttp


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
        """Drop the job from ComfyUI's queue, or stop it if it's the one running (other jobs aren't touched)."""
        s = await self.session()
        try:
            async with s.post(self.url + "/queue", json={"delete": [prompt_id]}):
                pass
            async with s.post(self.url + "/interrupt", json={"prompt_id": prompt_id}):
                pass
        except aiohttp.ClientError:
            pass

    async def _history(self, prompt_id):
        try:
            s = await self.session()
            async with s.get(f"{self.url}/history/{prompt_id}") as r:
                return (await r.json()).get(prompt_id)
        except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError):
            return None

    async def _queued(self, prompt_id):
        """True if the prompt is waiting or running in ComfyUI's queue."""
        s = await self.session()
        async with s.get(self.url + "/queue") as r:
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

    async def run(self, graph, on_queued=None, on_progress=None, timeout=1800, resume=None, timing=None):
        """Queue `graph` and wait for it. on_queued(prompt_id, client_id) runs once it's accepted; on_progress(node,
        value, max) as nodes start (value None) and samplers step. Returns [(filename, bytes)] of its saved outputs.
        resume=(prompt_id, client_id) follows a job queued earlier (before a bot restart) instead of queueing graph.
        timing: a Timing to fill in (a resumed job's only covers the part after the restart)."""
        timing = timing or Timing()
        s = await self.session()
        cid = resume[1] if resume else uuid.uuid4().hex
        # connect first so no progress message is missed. ComfyUI sends progress to the client id that queued the
        # job, so reconnecting with the old id gets a resumed job's progress too.
        async with s.ws_connect(f"{self.url}/ws?clientId={cid}", heartbeat=30, max_msg_size=0) as ws:
            done = False
            if resume:
                pid = resume[0]
                done = bool(await self._history(pid))
                if not done and not await self._queued(pid) and not await self._history(pid):
                    raise ComfyError("the image server lost this job while the bot restarted")
            else:
                async with s.post(self.url + "/prompt", json={"prompt": graph, "client_id": cid}) as r:
                    j = await r.json(content_type=None)
                    if r.status != 200:
                        raise ComfyError(_prompt_error(j))
                pid = j["prompt_id"]
                timing.accepted()
                if on_queued:
                    await on_queued(pid, cid)
            deadline = time.monotonic() + timeout
            while not done:
                if time.monotonic() > deadline:
                    await self.cancel(pid)
                    raise ComfyError(f"timed out after {timeout // 60} min")
                try:
                    msg = await ws.receive(timeout=15)
                except asyncio.TimeoutError:
                    # queue first, then history: a job that finishes between the two checks is in one of them
                    if await self._queued(pid):
                        continue
                    if await self._history(pid):
                        break
                    # deleted from ComfyUI's queue before it ran (web UI, or /cancel while it was still waiting):
                    # ComfyUI sends no message for that, so without this the bot would wait until the timeout
                    raise Interrupted("removed from the queue")
                if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    # If the job is still running/queued in ComfyUI, reconnect; else wait up to a minute for history
                    if await self._history(pid):
                        break
                    if await self._queued(pid):
                        await asyncio.sleep(2)
                        return await self.run(graph, on_queued, on_progress,
                                              max(60, int(deadline - time.monotonic())), (pid, cid), timing)
                    for _ in range(6):
                        if await self._history(pid):
                            break
                        await asyncio.sleep(10)
                    break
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

        timing.done()  # closes the last node if the loop ended another way (history check, websocket closed)
        entry = await self._history(pid)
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
                        async with s.get(self.url + "/view", params=params) as r:
                            if r.status == 200:
                                files.append((f["filename"], await r.read()))
        if not files:
            raise ComfyError("the job finished but saved nothing")
        return files
