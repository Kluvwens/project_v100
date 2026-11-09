# Checks that Discord-side network errors (Wi-Fi / DNS drops) can't lose a job. No Discord login, no ComfyUI, no GPU:
# Discord and ComfyUI are faked. Run it in a COPY of the bot folder (it writes jobs.jsonl and state.json next to
# bot.py), one level below the folder that has make-workflows.py, with the bot's venv:
#   mkdir ~/bot-test && cp ~/discord-bot/{bot,graphs,comfy,media,test-network}.py ~/discord-bot/config.toml ~/bot-test/
#   cd ~/bot-test && ~/discord-bot/venv/bin/python test-network.py
import asyncio
import json
import os
import socket
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import discord

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(HERE, "token.txt")):
    sys.exit("this looks like the live bot folder; run the test in a copy (see the top of this file)")
for name in ("jobs.jsonl", "state.json"):
    if os.path.exists(os.path.join(HERE, name)):
        os.remove(os.path.join(HERE, name))

import bot  # noqa: E402  (after the live-folder check)

_sleep = asyncio.sleep
slept = []


async def fast_sleep(seconds, *a, **k):  # the retry waits, without waiting
    slept.append(seconds)
    await _sleep(0)


def dns_error():
    """What job #163 hit on 2026-10-31: aiohttp's DNS failure, which is not a discord.HTTPException."""
    os_error = socket.gaierror(-3, "Temporary failure in name resolution")
    try:
        from aiohttp.client_reqrep import ConnectionKey
        key = ConnectionKey("discord.com", 443, True, True, None, None, None)
        return aiohttp.ClientConnectorDNSError(key, os_error)
    except Exception:
        return aiohttp.ClientConnectionError("Temporary failure in name resolution")


def http_error(status):
    return discord.HTTPException(types.SimpleNamespace(status=status, reason="test"), "test")


def failing(n, error=None, result="sent"):
    """An async callable that raises `error` the first n times (n=None: always), then returns result."""
    calls = {"n": 0}

    async def call(*a, **k):
        calls["n"] += 1
        if n is None or calls["n"] <= n:
            raise error or dns_error()
        return result
    call.calls = calls
    return call


def make_job(job_id, kind="image", **params):
    user = MagicMock()
    user.id, user.mention = 94422724985753600, "<@1>"
    user.__str__.return_value = "tester"
    channel = MagicMock()
    channel.id, channel.send = 1, AsyncMock(return_value="sent")
    status = MagicMock()
    status.id, status.edit, status.delete = 2, AsyncMock(), AsyncMock()
    p = {"prompt": "a fox", "model": "animaika", "shape": "square", "quality": "fast", "negative": "",
         "rating": "safe", "seed": 1, "lora": None, **params}
    job = bot.Job(job_id, user, channel, kind, p, 10 * 2 ** 20, status=status)
    job.started = bot.time.time()
    return job


def log_of(job_id):
    with open(bot.JOB_LOG, encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r["job"] == job_id]


passed = []


def ok(name, cond):
    if not cond:
        sys.exit(f"FAIL: {name}")
    passed.append(name)
    print("ok  ", name)


async def main():
    bot.asyncio.sleep = fast_sleep  # bot.asyncio is the asyncio module, so this also covers this file

    # 1. a status edit that hits a DNS failure, a dropped connection, an OS error or a Discord error is swallowed
    for err in (dns_error(), aiohttp.ServerDisconnectedError(), OSError("network unreachable"), http_error(503),
                http_error(404), asyncio.TimeoutError()):
        job = make_job(1)
        job.status.edit = AsyncMock(side_effect=err)
        await bot.set_status(job, "drawing 3/8", force=True)
        ok(f"set_status swallows {type(err).__name__}", job.status_text == "")
    job = make_job(1)
    job.status.edit = AsyncMock(side_effect=dns_error())
    await bot.set_status(job, "a", force=True)
    await bot.set_status(job, "b")
    ok("after a failed status edit the next one waits (no stall on every step)", job.status.edit.call_count == 1)

    # 2. the result post fails twice with a DNS error, then goes through: the job is delivered and logged done
    job = make_job(2)
    job.channel.send = failing(2)
    await bot.deliver(job, [("img_00001_.png", b"x" * 100)], None)
    ok("deliver retries until the post goes through", job.channel.send.calls["n"] == 3)
    ok("...and logs it as done", [r["outcome"] for r in log_of(2)] == ["done"])
    ok("...and removes the status message", job.status is None)

    # 3. the network never comes back: no exception, logged as undelivered with the reason
    job = make_job(3)
    job.channel.send = failing(None)
    await bot.deliver(job, [("img_00002_.png", b"x" * 100)], None)
    rec = log_of(3)
    ok("deliver gives up without raising", len(rec) == 1 and rec[0]["outcome"] == "undelivered" and rec[0]["reason"])
    ok("...after the full set of tries", job.channel.send.calls["n"] >= len(bot.RETRY_DELAYS) + 1)

    # 4. Discord refuses the upload (413): no pointless retries, the user is told where the file is
    job = make_job(4)
    sent = []

    async def refuse_files(text, **kw):
        sent.append((text, bool(kw.get("files"))))
        if kw.get("files"):
            raise http_error(413)
        return "sent"
    job.channel.send = refuse_files
    await bot.deliver(job, [("result4.png", b"x" * 100)], None)
    ok("a refused upload isn't retried", sum(1 for _, files in sent if files) == 1)
    ok("...and the user gets a note naming the file", any("result4.png" in t for t, files in sent if not files))
    ok("...and it's logged undelivered", [r["outcome"] for r in log_of(4)] == ["undelivered"])

    # 5. fail() with the network down: no exception, and the failure is in the log (it wasn't for job #163)
    job = make_job(5)
    job.channel.send = failing(None)
    job.status.delete = failing(None)
    await bot.fail(job, "test failure")
    ok("fail() never raises and logs the failure", [r["outcome"] for r in log_of(5)] == ["failed"])

    # 6. the job #163 case end to end: Discord unreachable for every status edit while ComfyUI renders, back in time
    #    for the result. Before the fix this ended as "lost the connection to the image server" and no post.
    job = make_job(6)
    job.status.edit = AsyncMock(side_effect=dns_error())

    class FakeComfy:
        async def up(self):
            return True

        async def run(self, graph, on_queued, on_progress, timeout, resume):
            await on_queued("pid", "cid")
            for node, value in (("unet", None), ("sampler", 1), ("sampler", 7), ("decode", None), ("save", None)):
                await on_progress(node, value, 14 if value else None)
            return [("img_00004_.png", b"x" * 100)]

    real_comfy, real_busy = bot.comfy, bot.gpu_busy
    bot.comfy, bot.gpu_busy = FakeComfy(), AsyncMock(return_value=False)
    bot.queue.append(job)
    worker = asyncio.create_task(bot.worker())
    bot.wake.set()
    for _ in range(200):
        await _sleep(0.01)
        if log_of(6):
            break
    ok("a job whose status edits all fail is still delivered", [r["outcome"] for r in log_of(6)] == ["done"])
    ok("...with the result posted once", job.channel.send.call_count == 1)

    # 7. the worker survives a job that blows up in an unexpected way and runs the next one
    class BrokenComfy(FakeComfy):
        async def run(self, *a):
            raise RuntimeError("unexpected")
    bot.comfy = BrokenComfy()
    bad, good = make_job(7), make_job(8)
    bot.queue.append(bad)
    bot.wake.set()
    for _ in range(200):
        await _sleep(0.01)
        if log_of(7):
            break
    bot.comfy = FakeComfy()
    bot.queue.append(good)
    bot.wake.set()
    for _ in range(200):
        await _sleep(0.01)
        if log_of(8):
            break
    ok("a crashed job is logged failed", [r["outcome"] for r in log_of(7)] == ["failed"])
    ok("...and the worker runs the next job", [r["outcome"] for r in log_of(8)] == ["done"] and not worker.done())
    worker.cancel()
    bot.comfy, bot.gpu_busy = real_comfy, real_busy

    # 8. queueing while the status post fails with a network error: the job is still queued, saved and the worker woken
    bot.queue.clear()
    bot.wake.clear()
    interaction = MagicMock()
    interaction.user.id = next(iter(bot.ADMIN_IDS), 1)
    interaction.guild = None
    interaction.response.is_done = lambda: False
    interaction.response.send_message = AsyncMock()
    interaction.channel.id = 1
    interaction.channel.send = failing(None)
    await bot.submit(interaction, "image", {"prompt": "a fox", "model": "animaika", "shape": "square",
                                            "quality": "fast", "negative": "", "rating": "safe", "seed": None,
                                            "lora": None})
    with open(bot.STATE, encoding="utf-8") as f:
        saved = json.load(f)["jobs"]
    ok("submit() queues, saves and wakes the worker even if the status post fails",
       len(bot.queue) == 1 and bot.wake.is_set() and len(saved) == 1)

    print(f"\nall {len(passed)} checks passed")


asyncio.run(main())
