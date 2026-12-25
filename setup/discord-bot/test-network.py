# Checks that Discord-side network errors (Wi-Fi / DNS drops) can't lose a job. No Discord login, no ComfyUI, no GPU:
# Run with the bot venv. State and pending uploads always go to a temporary directory.
import runpy
import tempfile
import io
from pathlib import Path
import av
import asyncio
import json
import os
import socket
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import discord

import bot

sandbox = tempfile.TemporaryDirectory()
bot.STATE = os.path.join(sandbox.name, "state.json")
bot.JOB_LOG = os.path.join(sandbox.name, "jobs.jsonl")
bot.PENDING = os.path.join(sandbox.name, "pending")
bot.ADMIN_IDS = {43210}
bot.GUILD_IDS = set()
bot.CFG["require_nsfw_channel"] = False
bot.LIMITS.update(max_jobs_per_user=2, max_queue=15)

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

        async def run(self, graph, on_queued, on_progress, timeout, resume, timing=None, on_submitting=None):
            timing = timing or bot.Timing()
            timing.accepted()
            await on_queued("pid", "cid")
            timing.cached = ["clip", "vae"]
            for node, value in (("unet", None), ("sampler", None), ("sampler", 1), ("sampler", 7), ("decode", None), ("save", None)):
                if value is None:
                    timing.node(node)
                else:
                    timing.progress(node, value, 14)
                await on_progress(node, value, 14 if value else None)
            timing.done()
            timing.vram = {"card": 31.73, "free_min": 0.4, "nodes": {"sampler": [6.2, 21.0, 18.3, 0.4]},
                           "models": {"MiniMaxH3": [21.0, 18.3]}}
            return [("img_00004_.png", b"x" * 100)]

    real_comfies, real_busy = dict(bot.comfies), bot.gpu_busy
    bot.comfies.clear()
    bot.comfies["big"], bot.gpu_busy = FakeComfy(), AsyncMock(return_value=False)
    bot.queue.append(job)
    worker = asyncio.create_task(bot.worker("big"))
    bot.wake.set()
    for _ in range(200):
        await _sleep(0.01)
        if log_of(6):
            break
    ok("a job whose status edits all fail is still delivered", [r["outcome"] for r in log_of(6)] == ["done"])
    ok("...with the result posted once", job.channel.send.call_count == 1)
    rec = log_of(6)[0]
    t = rec.get("timing", {})
    ok("the log has queued_at, wait and ComfyUI's per-node timing",
       rec.get("queued_at") and rec.get("wait") is not None and set(t.get("nodes", {})) == {"unet", "sampler",
                                                                                           "decode", "save"})
    ok("...the sampler's steps, time to its first step, cached nodes and the deliver time",
       t.get("steps") == {"sampler": 14} and "sampler" in t.get("first_step", {})
       and t.get("cached") == ["clip", "vae"] and "deliver" in t and t.get("other_busy") is False)
    ok("...and the vram_probe numbers as their own field",
       rec.get("vram", {}).get("nodes") == {"sampler": [6.2, 21.0, 18.3, 0.4]} and "vram" not in t)

    # 7. the worker survives a job that blows up in an unexpected way and runs the next one
    class BrokenComfy(FakeComfy):
        async def run(self, *a, **k):
            raise RuntimeError("unexpected")
    bot.comfies["big"] = BrokenComfy()
    bad, good = make_job(7), make_job(8)
    bot.queue.append(bad)
    bot.wake.set()
    for _ in range(200):
        await _sleep(0.01)
        if log_of(7):
            break
    bot.comfies["big"] = FakeComfy()
    bot.queue.append(good)
    bot.wake.set()
    for _ in range(200):
        await _sleep(0.01)
        if log_of(8):
            break
    ok("a crashed job is logged failed", [r["outcome"] for r in log_of(7)] == ["failed"])
    ok("...and the worker runs the next job", [r["outcome"] for r in log_of(8)] == ["done"] and not worker.done())
    worker.cancel()
    bot.comfies.clear()
    bot.comfies.update(real_comfies)
    bot.gpu_busy = real_busy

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

    # 9. two cards (2026-11-24): each job goes to its card, a picture doesn't wait behind a video, and the 32 GB card
    #    stands in when the 16 GB card's ComfyUI won't start
    G = bot.graphs
    ok("video and the H3 models go to the 32 GB card, the rest to the 16 GB card",
       G.lane("video") == "big" and all(G.lane("image", m) == "big" for m in ("h3", "h3full", "h3chroma", "h3image"))
       and all(G.lane("image", m) == "small" for m in G.ALL_MODELS if G.ALL_MODELS[m][1] not in G.BIG_FAMILIES))
    bot.queue.clear()
    real_comfies, real_busy = dict(bot.comfies), bot.gpu_busy
    bot.gpu_busy = AsyncMock(return_value=False)
    video_go = asyncio.Event()

    class Card(FakeComfy):
        def __init__(self, name, gate=None, alive=True):
            self.name, self.gate, self.alive, self.ran = name, gate, alive, []

        async def up(self):
            return self.alive

        async def run(self, graph, on_queued, on_progress, timeout, resume, timing=None, on_submitting=None):
            if self.gate:
                await self.gate.wait()
            self.ran.append(graph is not None)
            return await super().run(graph, on_queued, on_progress, timeout, resume, timing)

    big, small = Card("big", gate=video_go), Card("small")
    bot.comfies.clear()
    bot.comfies.update(big=big, small=small)
    ok("with a small_url both lanes exist", bot.home_lane("image", "animaika") == "small"
       and bot.home_lane("image", "h3image") == "big" and bot.home_lane("video") == "big")
    workers = [asyncio.create_task(bot.worker(lane)) for lane in ("big", "small")]
    video = make_job(20, "video", seconds=5, shape="portrait", model=None)
    video.lane = "big"
    picture = make_job(21)
    picture.lane = "small"
    bot.queue.extend([video, picture])
    ok("a picture queued behind a video is next up on its card", "next up" in bot.queue_text(picture))
    bot.wake.set()
    for _ in range(200):
        await _sleep(0.01)
        if log_of(21):
            break
    ok("the picture finishes while the video still runs", [r["outcome"] for r in log_of(21)] == ["done"]
       and not log_of(20) and bot.running.get("big") is video)
    ok("...on the 16 GB card, logged as such", small.ran and log_of(21)[0]["lane"] == "small")
    ok("...with the video running on the other card noted", log_of(21)[0]["timing"]["other_busy"] is True)
    with open(bot.STATE, encoding="utf-8") as f:
        saved = json.load(f)["jobs"]
    ok("the running video is saved with its card", [(r["id"], r["lane"]) for r in saved] == [(20, "big")])
    video_go.set()
    for _ in range(200):
        await _sleep(0.01)
        if log_of(20):
            break
    ok("...and the video finishes on the 32 GB card", [r["outcome"] for r in log_of(20)] == ["done"]
       and log_of(20)[0]["lane"] == "big")
    ok("...logged as coming after the last job on that card (#8), with its idle time",
       log_of(20)[0]["timing"].get("after") == 8 and log_of(20)[0]["timing"].get("after_model") == "animaika"
       and log_of(20)[0]["timing"].get("idle") is not None)

    # the 16 GB card's ComfyUI is down and its start script fails: the job runs on the 32 GB card instead of failing
    small.alive = False
    real_start = bot.start_comfy
    bot.start_comfy = AsyncMock(return_value=False)
    orphan = make_job(22)
    orphan.lane = "small"
    bot.queue.append(orphan)
    bot.wake.set()
    for _ in range(300):
        await _sleep(0.01)
        if log_of(22):
            break
    ok("a picture whose card is down runs on the other card", [(r["outcome"], r["lane"]) for r in log_of(22)]
       == [("done", "big")])
    ok("...and the small card is skipped for a while", bot.small_down_until > bot.time.monotonic())
    probe = make_job(23)
    probe.lane = "small"
    ok("...so the next picture goes straight to the 32 GB card", bot.lane_of(probe) == "big")
    bot.small_down_until = 0.0
    ok("...until the time is up", bot.lane_of(probe) == "small")
    bot.start_comfy = real_start
    for w in workers:
        w.cancel()

    # the empty-model pick only offers the 16 GB card's models (H3 · Image would wait behind videos)
    bot.queue.clear()
    bot.running.clear()
    bot.last_image_model = "h3image"
    ok("an H3 · Image job isn't taken as 'the loaded model'", bot.loaded_model() != "h3image")
    bot.last_image_model = "kroma"
    ok("...a 16 GB card model is", bot.loaded_model() == "kroma")
    with open(bot.JOB_LOG, encoding="utf-8") as f:
        logged = f.read()
    for job_id, model, ran_on in ((24, "h3image", "big"), (25, "animaika", "big")):
        j = make_job(job_id, model=model)
        j.lane = ran_on
        bot.log_job(j, "done", 1.0)
        ok(f"...and stays it after a {model} job on the 32 GB card", bot.loaded_model() == "kroma")
    bot.last_image_model = None
    ok("...the same when read back from the job log", bot.loaded_model() != "h3image"
       and bot.logged_jobs()[-1]["lane"] == "big")
    j = make_job(26, model="animaika")
    j.lane = "small"
    bot.log_job(j, "done", 1.0)
    ok("...until the 16 GB card runs another model", bot.loaded_model() == j.params["model"])
    with open(bot.JOB_LOG, "w", encoding="utf-8") as f:  # the checks below read the log too
        f.write(logged)

    # state.json from before the lanes: a job already in ComfyUI was on the 32 GB card; a waiting one gets its card
    with open(bot.STATE, "w", encoding="utf-8") as f:
        json.dump({"next_id": 30, "jobs": [
            {"id": 30, "user_id": 1, "channel_id": 1, "kind": "image", "params": dict(make_job(30).params),
             "filesize_limit": 1, "status_id": None, "prompt_id": "p30", "client_id": "c30", "created": 0},
            {"id": 31, "user_id": 1, "channel_id": 1, "kind": "image", "params": dict(make_job(31).params),
             "filesize_limit": 1, "status_id": None, "prompt_id": None, "client_id": None, "created": 0}]}, f)
    client = MagicMock()
    client.fetch_channel = AsyncMock(return_value=MagicMock(id=1))
    client.fetch_user = AsyncMock(return_value=MagicMock(id=1))
    await bot.restore(client)
    ok("old saved jobs: a started one resumes on the 32 GB card, a waiting picture goes to the 16 GB card",
       [(j.id, j.lane) for j in bot.queue] == [(30, "big"), (31, "small")])
    bot.queue.clear()

    # no small_url: everything on the one card, as before
    bot.comfies.clear()
    bot.comfies["big"] = big
    ok("without a small_url every job stays on the 32 GB card", bot.home_lane("image", "animaika") == "big")
    bot.comfies.clear()
    bot.comfies.update(real_comfies)
    bot.gpu_busy = real_busy

    # 10. Timing on its own, with made-up clock times: ComfyUI's message order for a job with a cached loader
    tm = bot.Timing()
    tm.accepted(now=100.0)
    tm.cached = ["unet"]
    tm.node("pos", now=100.5)
    tm.node("sampler", now=102.0)
    tm.progress("sampler", 1, 8, now=110.0)   # GPU load + step 1
    tm.progress("sampler", 8, 8, now=124.0)
    tm.node("decode", now=124.5)
    tm.done(now=126.0)
    d = tm.as_dict()
    ok("Timing: prep, per-node seconds, first step, steps, cached",
       d == {"prep": 0.5, "nodes": {"pos": 1.5, "sampler": 22.5, "decode": 1.5}, "first_step": {"sampler": 8.0},
             "steps": {"sampler": 8}, "cached": ["unet"]})
    tm.done(now=200.0)
    ok("...and a second done() changes nothing", tm.as_dict() == d)

    # 11. restore() seeds "what ran last on each card" from the job log, so the first job after a restart has it
    bot.lane_last.clear()
    client = MagicMock()
    client.fetch_channel = AsyncMock(return_value=MagicMock(id=1))
    client.fetch_user = AsyncMock(return_value=MagicMock(id=1))
    with open(bot.STATE, "w", encoding="utf-8") as f:
        json.dump({"next_id": 40, "jobs": []}, f)
    await bot.restore(client)
    ok("restore() knows the last job of each card", bot.lane_last.get("big", {}).get("job") == 22
       and bot.lane_last.get("small", {}).get("job") == 21)

    # 12. /status: nvidia-smi rows, ComfyUI stats and the log, all faked
    row = lambda total, temp, reasons: dict(zip(bot.GPU_FIELDS.split(","), (
        str(total), "12000", str(temp), str(temp + 3), "180.5", "200.00", "97", reasons, "0")))
    ok("gpu_line shows temperature, power, VRAM and a thermal slowdown",
       all(s in bot.gpu_line(row(32768, 81, "0x0000000000000020")) for s in ("81 °C (HBM 84)", "180/200 W",
                                                                              "VRAM 11.7/32 GB", "thermal")))
    ok("...and no warning at the power cap alone", "⚠️" not in bot.gpu_line(row(16384, 60, "0x0000000000000004")))
    real_rows = bot.gpu_rows
    bot.gpu_rows = AsyncMock(return_value={"big": row(32768, 70, "0x0"), "small": row(16384, 50, "0x0")})

    class StatCard(FakeComfy):
        def __init__(self, alive):
            self.alive, self.freed = alive, 0

        async def stats(self):
            return {"system": {"comfyui_version": "0.45.0"}, "devices": []} if self.alive else None

        async def free(self):
            if not self.alive:
                raise aiohttp.ClientConnectionError("refused")
            self.freed += 1

    big, small = StatCard(True), StatCard(False)
    bot.comfies.clear()
    bot.comfies.update(big=big, small=small)
    bot.queue.clear()
    bot.running.clear()
    text = await bot.status_text()
    print(text.replace("\n", "\n      | "))
    ok("/status names both cards with their GPU line and ComfyUI state",
       "32 GB card" in text and "16 GB card" in text and "70 °C" in text and "0.45.0" in text
       and "not answering" in text)
    ok("...the last job per card and today's summary", "Last ran: #22" in text and "Today:" in text)
    ok("...the last failure from the log", "Last failure:" in text)
    ok("...and fits in one Discord message", len(text) <= 2000)

    # 13. /free: owner only; frees each card's ComfyUI and says which one didn't answer
    inter = MagicMock()
    inter.user.id = next(iter(bot.ADMIN_IDS), 1)
    inter.response.defer = AsyncMock()
    inter.followup.send = AsyncMock()
    await bot.free.callback(inter, "both")
    reply = inter.followup.send.call_args.args[0]
    ok("/free frees the card that answers and reports the one that doesn't",
       big.freed == 1 and "freed" in reply and "didn't take it" in reply)
    stranger = MagicMock()
    stranger.user.id = 12345
    stranger.response.send_message = AsyncMock()
    await bot.free.callback(stranger, "both")
    await bot.show_status.callback(stranger)
    ok("/free and /status refuse anyone but the owner", big.freed == 1
       and stranger.response.send_message.call_count == 2)
    bot.gpu_rows = real_rows
    bot.comfies.clear()
    bot.comfies.update(real_comfies)

    # 14. /edit resolution budgets, CFG=1 ConditioningZeroOut, pending/ path-backed uploads, and 32 GB work-stealing
    ok("edit_input_pixels keeps full detail for hi-res and H3 / H3-Image edits",
       G.edit_input_pixels("qwen21base", "fast") == 1024 * 1024
       and G.edit_input_pixels("qwen21base", "hires") == 1536 * 1536
       and G.edit_input_pixels("h3", "fast") == 2 * 1024 * 1024
       and G.edit_input_pixels("h3", "hires") == 3 * 1024 * 1024
       and G.edit_input_pixels("h3image", "hires") == 4 * 1024 * 1024
       and G.edit_input_pixels("h3image", "16mp") == 8 * 1024 * 1024)
    g_fast, _ = G.image({"model": "moss", "prompt": "hi", "shape": "square", "quality": "fast", "negative": "",
                         "seed": 1})
    g_full, _ = G.image({"model": "animaika", "prompt": "1girl", "shape": "square", "quality": "full",
                         "negative": "blurry", "rating": "safe", "seed": 1})
    ok("CFG=1 graphs skip negative CLIPTextEncode via ConditioningZeroOut; CFG>1 keeps CLIPTextEncode",
       g_fast["neg"]["class_type"] == "ConditioningZeroOut" and g_full["neg"]["class_type"] == "CLIPTextEncode")
    up_job = make_job(50)
    up_job.uploads = [("character", "oc.png", b"pngbytes")]
    bot.persist_uploads(up_job)
    ok("persist_uploads writes bytes to pending/ and replaces in-RAM bytes with a file path",
       isinstance(up_job.uploads[0][2], str) and os.path.exists(up_job.uploads[0][2]))
    fresh_path = up_job.uploads[0][2]
    bot.save_state()  # up_job isn't queued yet (submit() still writing it): a fresh file must survive
    ok("save_state keeps a just-written pending file of a job that isn't queued yet", os.path.exists(fresh_path))
    old = bot.time.time() - bot.PENDING_GRACE_SECONDS - 60
    os.utime(fresh_path, (old, old))
    bot.save_state()
    ok("save_state removes an unclaimed pending file once it is older than the grace time",
       not os.path.exists(fresh_path))

    bot.queue.clear()
    bot.running.clear()
    busy_small = make_job(51)
    waiting_fast = make_job(52)
    waiting_fast.lane = "small"
    waiting_fast.created = bot.time.time() - 10
    waiting_hires = make_job(53, quality="hires")
    waiting_hires.lane = "small"
    waiting_hires.created = bot.time.time() - 10
    bot.comfies.clear()
    bot.comfies.update(big=FakeComfy(), small=FakeComfy())
    bot.queue.extend([waiting_hires, waiting_fast])
    ok("idle small card -> big card does not steal", bot.steal_candidate() is None)
    bot.running["small"] = busy_small
    ok("busy small card -> big card steals aged fast job, skipping hi-res", bot.steal_candidate() is waiting_fast)
    bot.running.clear()
    bot.queue.clear()
    bot.comfies.clear()
    bot.comfies.update(real_comfies)

    # 15. H3-ImageSigmaFix default (T2I only, shift 1.75) and SnapRef v2s (char + style modes)
    g_h3t2i, _ = G.image({"model": "h3image", "prompt": "portrait", "shape": "portrait", "quality": "fast",
                          "negative": "", "seed": 1})
    g_h3edit, _ = G.image({"model": "h3image", "prompt": "snow", "shape": None, "quality": "fast", "negative": "",
                           "seed": 1, "refs": [{"file": "pic.png", "size": (1024, 1024)}]})
    ok("H3-Image T2I applies H3ImageSigmaFix shift=1.75 by default; edits keep native schedule",
       "sigmafix" in g_h3t2i and g_h3t2i["sigmafix"]["class_type"] == "H3ImageSigmaFix"
       and g_h3t2i["sigmafix"]["inputs"]["shift"] == 1.75 and g_h3t2i["sigmafix"]["inputs"]["lock_pdd_heads"] is True
       and g_h3t2i["guider"]["inputs"]["model"] == ["sigmafix", 0]
       and "sigmafix" not in g_h3edit)
    ok("all CHARACTER_FITS choice labels fit Discord's 100-char limit",
       all(len(v[0]) <= 100 for v in G.CHARACTER_FITS.values()))
    g_char, _ = G.image({"model": "animaika", "prompt": "cafe, watercolor", "shape": "portrait", "quality": "full",
                         "negative": "", "rating": "safe", "seed": 1, "character": "oc.png",
                         "char_adapter": "snapref2", "char_mode": "char"})
    ok("character_fit char mode wires SnapRef with mode='char' and v2a",
       g_char["snapref"]["class_type"] == "SnapRef" and g_char["snapref"]["inputs"]["mode"] == "char"
       and g_char["snapref"]["inputs"]["adapter"] == "snapref_v2a.safetensors")
    g_style, n_style = G.image({"model": "animaika", "prompt": "1girl, cafe", "shape": "portrait", "quality": "hires",
                                "negative": "", "rating": "safe", "seed": 1, "style": "fox.png"})
    ok("style picture wires SnapRef v2s mode='style' onto both base and hi-res samplers",
       n_style is None and g_style["snapref"]["inputs"]["adapter"] == "snapref_v2s_pre1.safetensors"
       and g_style["snapref"]["inputs"]["mode"] == "style"
       and g_style["sampler"]["inputs"]["model"] == ["snapref", 0]
       and g_style["sampler_hr"]["inputs"]["model"] == ["snapref", 0])
    _, n_skip = G.image({"model": "wulver", "prompt": "fox", "shape": "square", "quality": "fast",
                         "negative": "", "seed": 1, "style": "fox.png"})
    ok("style picture on non-Anima model is skipped with a note", n_skip and G.STYLE_SKIPPED in n_skip)
    _, n_both = G.image({"model": "animaika", "prompt": "1girl", "shape": "square", "quality": "fast",
                         "negative": "", "rating": "safe", "seed": 1, "character": "oc.png", "style": "fox.png"})
    ok("character + style together skips style with a note", n_both and G.CHAR_AND_STYLE_CONFLICT in n_both)
    j_style = make_job(60)
    j_style.params["style"] = "fox.png"
    j_char = make_job(61)
    j_char.params.update(character="oc.png", char_adapter="snapref2", char_mode="char")
    ok("describe() shows style picture and (strict, style from prompt) labels",
       "style from picture" in bot.describe(j_style)
       and "character from picture (strict, style from prompt)" in bot.describe(j_char))

    # 16. picture_2 / picture_3: more pictures of the same character or style (SnapRef image_2 / image_3)
    g_multi, n_multi = G.image({"model": "animaika", "prompt": "cafe", "shape": "portrait", "quality": "hires",
                                "negative": "", "rating": "safe", "seed": 1, "character": "a.png",
                                "picture_2": "b.png", "picture_3": "c.png"})
    si = g_multi["snapref"]["inputs"]
    ok("picture_2 / picture_3 become SnapRef image_2 / image_3 (separate layout)",
       n_multi is None and si["image"] == ["refimg", 0] and si["image_2"] == ["refimg2", 0]
       and si["image_3"] == ["refimg3", 0] and g_multi["refimg3"]["inputs"]["image"] == "c.png"
       and si["multi_layout"] == "separate" and g_multi["sampler_hr"]["inputs"]["model"] == ["snapref", 0])
    g_one, _ = G.image({"model": "animaika", "prompt": "cafe", "shape": "portrait", "quality": "fast",
                        "negative": "", "rating": "safe", "seed": 1, "style": "s.png", "picture_3": "c.png"})
    ok("a lone picture_3 still becomes image_2; style keeps the v2s adapter",
       g_one["snapref"]["inputs"]["image_2"] == ["refimg2", 0] and "image_3" not in g_one["snapref"]["inputs"]
       and g_one["snapref"]["inputs"]["adapter"] == G.SNAPREF_STYLE_ADAPTER)
    _, n_old = G.image({"model": "animaika", "prompt": "cafe", "shape": "portrait", "quality": "fast",
                        "negative": "", "rating": "safe", "seed": 1, "character": "a.png", "picture_2": "b.png",
                        "char_adapter": "refadapter"})
    ok("the old Ref Adapter skips extra pictures with a note", n_old and "extra pictures" in n_old)
    j_multi = make_job(62)
    j_multi.params.update(character="a.png", picture_2="b.png", picture_3="c.png")
    j_up = make_job(63)
    j_up.uploads = [("style", "s.png", b""), ("picture_2", "b.png", b"")]
    ok("describe() counts the pictures, before and after upload",
       "character from 3 pictures" in bot.describe(j_multi) and "style from 2 pictures" in bot.describe(j_up))
    cp = {"model": "animaika", "prompt": "1girl, 1boy", "shape": "portrait", "quality": "fast", "negative": "",
          "rating": "safe", "seed": 1, "character": "a.png", "picture_2": "b.png"}
    g_two, n_two = G.image({**cp, "ref_layout": G.PICTURE_LAYOUTS["group"][1], "char_adapter": "snapref3"})
    g_st, n_st = G.image({**cp, "ref_layout": G.PICTURE_LAYOUTS["stitch"][1], "char_adapter": "snapref2"})
    j_two = make_job(64)
    j_two.params.update(character="a.png", picture_2="b.png", ref_layout="two", char_adapter="snapref3")
    j_st = make_job(66)
    j_st.params.update(character="a.png", picture_2="b.png", ref_layout="stitch", char_adapter="snapref2")
    ok("pictures: 2 different characters = SnapRef v3 two_characters (separate); side by side = stitch v2a",
       n_two is None and g_two["snapref"]["inputs"]["two_characters"] is True
       and g_two["snapref"]["inputs"]["adapter"] == "snapref_v3.safetensors"
       and g_two["snapref"]["inputs"]["multi_layout"] == "separate"
       and g_two["snapref"]["inputs"]["image_2"] == ["refimg2", 0]
       and n_st is None and g_st["snapref"]["inputs"]["multi_layout"] == "stitch"
       and g_st["snapref"]["inputs"]["adapter"] == "snapref_v2a.safetensors"
       and "two_characters" not in g_st["snapref"]["inputs"])
    ok("describe(): 2 characters (v3) and 2 characters (side by side)",
       "2 characters from pictures ·" in bot.describe(j_two) and "(side by side" in bot.describe(j_st)
       and "strict" not in bot.describe(j_st))
    g_two1, n_two1 = G.image({**cp, "ref_layout": "two", "char_adapter": "snapref"})
    ok("2 different characters with a v1a character_fit uses v3 with a note",
       g_two1["snapref"]["inputs"]["adapter"] == "snapref_v3.safetensors" and n_two1 and G.TWO_NEEDS_V3 in n_two1)
    g_three, n_three = G.image({**cp, "picture_3": "c.png", "ref_layout": "two", "char_adapter": "snapref3"})
    j_three = make_job(67)
    j_three.params.update(character="a.png", picture_2="b.png", picture_3="c.png", ref_layout="two",
                          char_adapter="snapref3")
    ok("3 different characters fall back to side by side (v2a) with a note",
       g_three["snapref"]["inputs"]["multi_layout"] == "stitch"
       and g_three["snapref"]["inputs"]["adapter"] == "snapref_v2a.safetensors"
       and "two_characters" not in g_three["snapref"]["inputs"] and n_three and G.TWO_MAX in n_three
       and "3 characters from pictures (side by side" in bot.describe(j_three))
    g_def, _ = G.image({**cp, "picture_2": None})
    j_loose = make_job(68)
    j_loose.params.update(character="a.png", char_adapter="snapref")
    ok("SnapRef v3 is the default character adapter (no tag); v1a shows as loose",
       G.CHARACTER_ADAPTER == "snapref3" and bot.char_adapter in G.CHARACTER_ADAPTERS
       and g_def["snapref"]["inputs"]["adapter"] == "snapref_v3.safetensors"
       and "two_characters" not in g_def["snapref"]["inputs"]
       and "character from picture (loose)" in bot.describe(j_loose))
    ok("/imagine choice names fit Discord's 100-char limit",
       all(len(v[0]) <= 100 for d in (G.PICTURE_LAYOUTS, G.STYLE_FITS) for v in d.values()))
    sp = {"model": "animaika", "prompt": "1girl", "shape": "portrait", "negative": "", "rating": "safe", "seed": 1,
          "style": "s.png", "style_fit": "strong"}
    g_sf, _ = G.image({**sp, "quality": "fast"})
    g_sfull, _ = G.image({**sp, "quality": "full"})
    g_sub, _ = G.image({**sp, "quality": "full", "style_fit": None})
    g_chs, _ = G.image({**sp, "quality": "full", "style": None, "character": "c.png"})
    ok("style_fit strong turns on reference guidance per quality; subtle and characters don't",
       g_sf["snapref"]["inputs"]["ref_guidance_on"] is True
       and g_sf["snapref"]["inputs"]["ref_guidance"] == G.STYLE_GUIDANCE["fast"]
       and g_sfull["snapref"]["inputs"]["ref_guidance"] == G.STYLE_GUIDANCE["full"]
       and g_sub["snapref"]["inputs"]["ref_guidance_on"] is False
       and g_chs["snapref"]["inputs"]["ref_guidance_on"] is False)
    g_light, _ = G.image({**sp, "quality": "fast", "style_fit": "light"})
    ok("style_fit light = SnapRef v3 style mode without guidance; an old job (no style_fit) keeps v2s",
       g_light["snapref"]["inputs"]["adapter"] == "snapref_v3.safetensors"
       and g_light["snapref"]["inputs"]["mode"] == "style" and g_light["snapref"]["inputs"]["ref_guidance_on"] is False
       and g_sub["snapref"]["inputs"]["adapter"] == G.SNAPREF_STYLE_ADAPTER
       and g_sf["snapref"]["inputs"]["adapter"] == G.SNAPREF_STYLE_ADAPTER)
    j_sf = make_job(65)
    j_sf.params.update(style="s.png", style_fit="strong")
    j_sl = make_job(69)
    j_sl.params.update(style="s.png", style_fit="light")
    ok("describe() marks a stronger / lighter style", "style from picture (stronger)" in bot.describe(j_sf)
       and "style from picture (lighter)" in bot.describe(j_sl))
    ok("/imagine option descriptions fit Discord's 100-char limit",
       all(len(str(o.description)) <= 100 for o in bot.imagine.parameters))

    # 17. H3 Style Transfer (Ashmotv latetame2): /video, /video_ref, and 1-frame /imagine style on h3 / h3full
    g_vs6 = G.video({"prompt": "A horse gallops.", "seconds": 5, "shape": "landscape", "quality": "normal",
                     "seed": 42, "style": True, "refs": [{"kind": "image", "file": "ink.png", "slot": 0}]})
    g_vs12 = G.video({"prompt": "A horse gallops.", "seconds": 5, "shape": "landscape", "quality": "high",
                      "seed": 42, "style": True, "refs": [{"kind": "image", "file": "ink.png", "slot": 0}]})
    g_vv12 = G.video({"prompt": "A horse gallops.", "seconds": 5, "shape": "landscape", "quality": "high",
                      "seed": 42, "style": True, "refs": [{"kind": "video", "file": "clip.mp4", "slot": 0}]})
    ok("video style transfer uses ref2va + latetame2 + trigger; normal=6-step lcm, high=12-step res_multistep/beta",
       g_vs6["unet"]["inputs"]["unet_name"] == "minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
       and g_vs6["lora_style"]["inputs"]["lora_name"] == G.mw.H3_STYLE_LORA
       and g_vs6["sel"]["inputs"]["sampler_name"] == "lcm"
       and g_vs6["sched"]["class_type"] == "ManualSigmas"
       and "Styl3_transf3r, Use <Picture 1>" in g_vs6["cond"]["inputs"]["prompt"]
       and g_vs12["sel"]["inputs"]["sampler_name"] == "res_multistep"
       and g_vs12["sched"]["inputs"]["steps"] == 12 and g_vs12["sched"]["inputs"]["scheduler"] == "beta"
       and "Styl3_transf3r, Use <Video 1>" in g_vv12["cond"]["inputs"]["prompt"])
    g_vh = G.video({"prompt": "A dog runs.", "seconds": 5, "shape": "landscape", "quality": "high", "seed": 42})
    j_vh = make_job(72, "video", seconds=5, shape="landscape", model=None)
    j_vh.params["quality"] = "high"
    ok("plain video ignores quality='high' (12 steps is style-only): Pika 6-step lcm, no 'high' label",
       "lora_style" not in g_vh and g_vh["sel"]["inputs"]["sampler_name"] == "lcm"
       and g_vh["sched"]["class_type"] == "ManualSigmas" and "high" not in bot.describe(j_vh))
    g_is6, n_is6 = G.image({"model": "h3", "prompt": "A horse gallops.", "shape": "landscape", "quality": "fast",
                            "negative": "", "seed": 42, "style": "ink.png"})
    g_is12, n_is12 = G.image({"model": "h3", "prompt": "A horse gallops.", "shape": "landscape", "quality": "full",
                              "negative": "", "seed": 42, "style": "ink.png"})
    g_is12f, _ = G.image({"model": "h3full", "prompt": "A horse gallops.", "shape": "landscape", "quality": "fast",
                          "negative": "", "seed": 42, "style": "ink.png"})
    g_is12s, n_is12s = G.image({"model": "h3", "prompt": "A horse gallops.", "shape": "landscape", "quality": "fast",
                                "negative": "", "seed": 42, "style": "ink.png", "style_fit": "strong",
                                "picture_2": "extra.png"})
    g_ish, _ = G.image({"model": "h3", "prompt": "A horse gallops.", "shape": "landscape", "quality": "hires",
                        "negative": "", "seed": 42, "style": "ink.png"})
    size = G.mw.h3img_size(*G.SHAPES["landscape"], G.mw.H3IMG_PIXELS)
    ok("/imagine style on h3/h3full builds 1-frame ref2va style transfer at ~2 MP (fast=6 steps, "
       "full/hi-res/h3full/strong=12 steps, never 28)",
       n_is6 is None and n_is12 is None and g_is6["len"]["inputs"]["value"] == 1
       and g_is6["lora_style"]["inputs"]["lora_name"] == G.mw.H3_STYLE_LORA
       and g_is6["sel"]["inputs"]["sampler_name"] == "lcm"
       and g_is12["sched"]["inputs"]["steps"] == 12 and g_is12f["sched"]["inputs"]["steps"] == 12
       and g_ish["sched"]["inputs"]["steps"] == 12
       and g_is12s["sched"]["inputs"]["steps"] == 12 and n_is12s and "one style picture" in n_is12s
       and all((g["cond"]["inputs"]["width"], g["cond"]["inputs"]["height"]) == tuple(size)
               for g in (g_is6, g_is12, g_ish, g_is12f)) and size[0] * size[1] > 1.9e6)
    j_vs = make_job(70, "video", seconds=5, shape="landscape", model=None)
    j_vs.params.update(style=True, quality="high", refs=[{"kind": "image", "file": "ink.png", "slot": 0}])
    j_is = make_job(71, "image", model="h3", quality="fast")
    j_is.params["style"] = "ink.png"
    ok("describe() labels H3 style transfer on video and /imagine",
       "Style Transfer" in bot.describe(j_vs) and "high (12 steps)" in bot.describe(j_vs)
       and "style from image" in bot.describe(j_vs)
       and "style transfer (6 steps)" in bot.describe(j_is))
    ok("/video and /video_ref descriptions and choices fit Discord's 100-char limit",
       len(bot.video.description) <= 100 and len(bot.video_ref.description) <= 100
       and all(len(str(o.description)) <= 100 for o in (*bot.video.parameters, *bot.video_ref.parameters))
       and all(len(v) <= 100 for v in G.VIDEO_QUALITIES.values()))

    # 17b. 10Eros-Max (2026-12-12): a whole model in the lora list, instead of Pika
    pe = {"prompt": "A fox trots.", "seconds": 5, "shape": "landscape", "quality": "normal", "seed": 42, "lora": "eros"}
    g_e, g_er = G.video(pe), G.video({**pe, "refs": [{"kind": "image", "file": "fox.png", "slot": 1}]})
    g_es = G.video({**pe, "style": True, "refs": [{"kind": "image", "file": "ink.png", "slot": 0}]})
    g_e20 = G.video({**pe, "seconds": 20})
    ok("eros: own model, 8 steps lcm/simple, shift 12/3, no LoRA loader, also for references and 20 s; style stays Pika",
       all(g["unet"]["inputs"]["unet_name"] == G.mw.H3_EROS_UNET and g["sched"]["inputs"]["steps"] == 8
           and g["sel"]["inputs"]["sampler_name"] == "lcm" and g["shift"]["inputs"]["shift_audio"] == 3.0
           and not any("Lora" in n["class_type"] for n in g.values()) for g in (g_e, g_er, g_e20))
       and g_e["guider"]["inputs"]["model"] == ["shift", 0] and g_er["cond"]["class_type"] == "MiniMaxH3ReferenceToVideo"
       and g_e20["ctx"]["inputs"]["sequential_steps"] == 8 and g_e20["ctx"]["inputs"]["model"] == ["shift", 0]
       and G.LONG_CONTEXT["sequential_steps"] == 6
       and g_es["unet"]["inputs"]["unet_name"] != G.mw.H3_EROS_UNET)
    j_e = make_job(72, "video", seconds=5, shape="landscape", model=None)
    j_e.params.update(lora="eros")
    d_e = bot.describe(j_e)
    j_e.params.update(style=True, refs=[{"kind": "image", "file": "ink.png", "slot": 0}])
    ok("describe() names 10Eros-Max instead of Pika, and Pika when a style overrides it; choice names fit 100 chars",
       d_e.startswith("10Eros-Max video") and "Pika" not in d_e and bot.describe(j_e).startswith("Pika H3 Flex + Style")
       and "Eros" not in bot.describe(j_e) and all(len(v[0]) <= 100 for v in G.VIDEO_LORAS.values()))

    # 18. owner-only 20 s /video (2026-12-07): MiniMaxH3ContextWindows, all 6 steps sequential; others see 5/10 only
    g_v20 = G.video({"prompt": "A fox trots.", "seconds": 20, "shape": "landscape", "quality": "normal", "seed": 42,
                     "lora": "mystic"})
    g_v10 = G.video({"prompt": "A fox trots.", "seconds": 10, "shape": "landscape", "quality": "normal", "seed": 42})
    ok("20 s video: 481 frames, context windows (sequential 6 steps) between the LoRAs and the guider; 10 s has none",
       g_v20["cond"]["inputs"]["length"] == 481 and g_v20["ctx"]["class_type"] == "MiniMaxH3ContextWindows"
       and g_v20["ctx"]["inputs"]["sequential_steps"] == 6 and g_v20["ctx"]["inputs"]["model"] == ["mystic", 0]
       and g_v20["guider"]["inputs"]["model"] == ["ctx", 0] and "ctx" not in g_v10
       and bot.TIMEOUTS["video"][20] >= 30 * 60)
    owner, other = MagicMock(), MagicMock()
    owner.id, other.id = next(iter(bot.ADMIN_IDS), 1), 987654321
    ok("seconds autocomplete: owner gets 5/10/20, others 5/10; the 20 s choice name fits 100 chars",
       [c.value for c in bot.seconds_choices(owner)] == [5, 10, 20]
       and [c.value for c in bot.seconds_choices(other)] == [5, 10] and len(bot.LONG_CHOICE.name) <= 100)
    bot.queue.clear()
    inter20 = MagicMock()
    inter20.user = other
    inter20.guild = None
    inter20.response.is_done = lambda: False
    inter20.response.send_message = AsyncMock()
    inter20.channel.id = 1
    inter20.channel.send = failing(None)  # no status post, so nothing un-serializable lands in state.json
    real_refusal = bot.refusal
    bot.refusal = lambda *a, **k: None  # the daily-limit / DM checks aren't what's tested here
    try:
        p20 = {"prompt": "A fox trots.", "seconds": 20, "shape": "landscape", "quality": "normal", "seed": 1,
               "lora": None}
        await bot.submit(inter20, "video", p20)
    finally:
        bot.refusal = real_refusal
    ok("Again on an owner's 20 s video by someone else runs 10 s with a note",
       p20["seconds"] == 10 and len(bot.queue) == 1 and bot.queue[0].params["seconds"] == 10
       and "owner only" in str(inter20.response.send_message.call_args))
    bot.queue.clear()

    # Regressions from the December audit.
    def interaction_for(uid=123, channel=11):
        a = MagicMock()
        a.user.id, a.user.guild_permissions.administrator = uid, False
        a.channel.id, a.guild.filesize_limit = channel, 10**7
        a.channel.send = AsyncMock(return_value=MagicMock(id=77))
        a.response.send_message, a.followup.send = AsyncMock(), AsyncMock()
        a.response.is_done = lambda: False
        return a

    def pages(a):
        return [c.args[0] for c in a.response.send_message.call_args_list + a.followup.send.call_args_list]

    def fits(parts):
        return all(0 < len(p.encode("utf-16-le")) <= 4000 for p in parts)

    # /imagine handler (2026-12-16): what SnapRef v3 rollout stores in params for new jobs
    async def imagine_params(**kw):
        a = interaction_for()
        a.response.defer = AsyncMock()
        pic = MagicMock()
        with patch.object(bot, "submit", AsyncMock()) as sub, \
                patch.object(bot, "read_attachment", AsyncMock(return_value=("image", b"x"))), \
                patch.object(bot.media, "image", MagicMock(return_value=(b"png", (512, 512)))):
            kw = {k: (pic if v == "PIC" else v) for k, v in kw.items()}
            await bot.imagine.callback(a, "1girl, 1boy, park", **kw)
        return sub.call_args.args[2] if sub.call_args else {}

    p_char = await imagine_params(model="animaika", character="PIC")
    p_two = await imagine_params(model="animaika", character="PIC", picture_2="PIC", pictures="group")
    p_st = await imagine_params(model="animaika", character="PIC", picture_2="PIC", pictures="stitch")
    p_stl = await imagine_params(model="animaika", character="PIC", picture_2="PIC", pictures="stitch",
                                 character_fit="loose")
    p_sty = await imagine_params(model="animaika", style="PIC")
    p_styl = await imagine_params(model="animaika", style="PIC", style_fit="light")
    p_h3 = await imagine_params(model="h3", style="PIC")
    p_h3s = await imagine_params(model="h3", style="PIC", style_fit="strong")
    ok("/imagine: character defaults to the owner's adapter in cs mode (SnapRef v3 unless switched)",
       p_char.get("char_adapter") == bot.char_adapter and p_char.get("char_mode") == "cs")
    ok("/imagine pictures: 2 different characters -> ref_layout two; side by side -> stitch with v2a "
       "unless a character_fit was picked",
       p_two.get("ref_layout") == "two" and p_st.get("ref_layout") == "stitch"
       and p_st.get("char_adapter") == "snapref2" and p_stl.get("char_adapter") == "snapref")
    ok("/imagine style: Anima stores stronger by default, lighter when picked; H3 stays 6 steps unless stronger",
       p_sty.get("style_fit") == "strong" and p_styl.get("style_fit") == "light"
       and "style_fit" not in p_h3 and p_h3s.get("style_fit") == "strong"
       and G.h3_style_steps({**p_h3, "quality": "fast"}) == 6)

    # SnapRef Moss v4 (2026-12-24): character / style pictures on the MOSS models
    mp = {"model": "moss", "prompt": "a cafe", "shape": "portrait", "quality": "fast", "negative": "", "seed": 1}
    m_c, mn_c = G.image({**mp, "character": "a.png", "picture_2": "b.png"})
    mi = m_c["snapref"]["inputs"]
    ok("MOSS character: SnapRef Moss after the 4-step LoRA, picture_2 = more views of the same character",
       mn_c is None and m_c["snapref"]["class_type"] == "SnapRefMoss" and mi["mode"] == "Character"
       and mi["model"] == ["lora", 0] and m_c["sampler"]["inputs"]["model"] == ["snapref", 0]
       and (mi["reference_1"], mi["reference_2"]) == ("a.png", "b.png") and mi["multi_character"] is False)
    m_g, _ = G.image({**mp, "model": "pornmaster", "lora": "rdbt", "character": "a.png", "picture_2": "b.png",
                      "picture_3": "c.png", "picture_4": "d.png", "picture_5": "e.png", "picture_6": "f.png",
                      "ref_layout": "two"})
    ok("MOSS group: six different characters, style LoRA kept",
       m_g["snapref"]["inputs"]["multi_character"] is True and m_g["snapref"]["inputs"]["reference_6"] == "f.png"
       and "lora_x" in m_g)
    a_4, an_4 = G.image({**mp, "model": "animaika", "rating": "safe", "character": "a.png", "picture_2": "b.png",
                         "picture_3": "c.png", "picture_4": "d.png", "picture_6": "f.png"})
    ok("Anima takes three pictures: the rest are skipped with a note",
       "refimg3" in a_4 and "refimg4" not in a_4 and G.ANIMA_PICTURES_MAX in an_4)
    m_m, mn_m = G.image({**mp, "model": "mossbase", "character": "a.png", "picture_2": "b.png", "style": "s.png", "style_fit": "light"})
    mi = m_m["snapref"]["inputs"]
    ok("MOSS character + style = Mix; the style card comes after the character cards; lighter = 0.6",
       mn_m is None and mi["mode"] == "Mix" and mi["reference_3"] == "s.png"
       and mi["mix_roles"].split(",")[:3] == ["char", "char", "style"]
       and mi["style_strength"] == G.MOSS_STYLE_STRENGTH["light"])
    m_s, _ = G.image({**mp, "model": "mossbase", "style": "s.png", "picture_2": "t.png"})
    ok("MOSS Base style: Style mode, extra pictures are more style examples, 28 steps even at fast",
       m_s["snapref"]["inputs"]["mode"] == "Style"
       and m_s["snapref"]["inputs"]["strength"] == G.MOSS_STYLE_STRENGTH["strong"] == 1.5 and m_s["snapref"]["inputs"]["reference_2"] == "t.png"
       and m_s["sampler"]["inputs"]["steps"] == 28 and G.quality_text({**mp, "model": "mossbase", "style": "s.png"}) == "full")
    m_k, mn_k = G.image({**mp, "model": "kromoss", "style": "s.png", "picture_2": "t.png"})
    ok("style on the few-step MOSS models is skipped with a note", "snapref" not in m_k and G.STYLE_SKIPPED in mn_k)
    m_f, mn_f = G.image({**mp, "model": "mossbase", "quality": "full", "negative": "hat", "character": "a.png"})
    ok("MOSS Base full = 28 steps CFG 4 with the negative, SnapRef before skip-layer guidance",
       mn_f is None and m_f["sampler"]["inputs"]["steps"] == 28 and m_f["sampler"]["inputs"]["cfg"] == 4.0
       and m_f["neg"]["inputs"]["text"].startswith("hat, ") and m_f["slg"]["inputs"]["model"] == ["snapref", 0]
       and m_f["snapref"]["inputs"]["model"] == ["unet", 0] and m_f["sampler"]["inputs"]["model"] == ["slg", 0])
    ok("MOSS without pictures has no SnapRef node", "snapref" not in G.image(mp)[0])
    mj = make_job(69)
    mj.params.update(model="mossbase", character="a.png", picture_2="b.png", style="s.png", ref_layout="two")
    ok("describe(): MOSS shows the characters and the style picture",
       "2 characters from pictures + style picture" in bot.describe(mj))
    p_mb = await imagine_params(model="mossbase", character="PIC", style="PIC", picture_2="PIC", picture_4="PIC",
                                pictures="group")
    p_ms = await imagine_params(model="moss", character="PIC", style="PIC")
    p_none = await imagine_params(character="PIC", style="PIC")
    p_ab = await imagine_params(model="animaika", character="PIC", style="PIC")
    ok("/imagine character + style: fine on MOSS Base at full (also picked when no model is given), else refused",
       p_mb.get("model") == "mossbase" and G.quality_text(p_mb, ["style"]) == "full" and p_mb.get("ref_layout") == "two" and p_mb.get("style_fit") == "strong"
       and p_none.get("model") == "mossbase" and p_ab == {} and p_ms == {})
    # 2026-12-25: no model given and more pictures than Anima takes -> MOSS Base, whatever Anima model is loaded
    three = dict(character="PIC", picture_2="PIC", picture_3="PIC")
    with patch.object(bot, "loaded_model", lambda: "novafurry"):
        p_6 = await imagine_params(**three, picture_4="PIC", picture_5="PIC", picture_6="PIC")
        p_3g = await imagine_params(**three, pictures="group")
        p_3 = await imagine_params(**three)
        p_3st = await imagine_params(**three, pictures="stitch")
        p_2g = await imagine_params(character="PIC", picture_2="PIC", pictures="group")
        p_s4 = await imagine_params(style="PIC", picture_2="PIC", picture_3="PIC", picture_4="PIC")
        p_s3 = await imagine_params(style="PIC", picture_2="PIC", picture_3="PIC")
        p_own = await imagine_params(model="animaika", **three, picture_4="PIC")
    with patch.object(bot, "loaded_model", lambda: "moss"):
        p_sft = await imagine_params(**three, picture_4="PIC")
        p_sfts = await imagine_params(style="PIC", picture_2="PIC", picture_3="PIC", picture_4="PIC")
    ok("/imagine without a model: 4+ pictures or 3+ different characters go to MOSS Base",
       [p.get("model") for p in (p_6, p_3g, p_s4, p_sfts)] == ["mossbase"] * 4)
    ok("/imagine without a model: what the loaded model can take stays on it, a picked model is kept",
       [p.get("model") for p in (p_3, p_3st, p_2g, p_s3, p_own, p_sft)] == ["novafurry"] * 4 + ["animaika", "moss"])
    # a style picture on MOSS Base is a 28-step job, also while the picture still waits in job.uploads or after the menu
    p_st = await imagine_params(model="mossbase", style="PIC")
    ok("MOSS Base style: the picked quality is stored, so the menu's next model doesn't run at full",
       p_st.get("quality") == "fast")
    base = {"prompt": "a cafe", "shape": "square", "seed": 1, "quality": "fast"}
    def queued(model, pictures=(), **kw):
        j = make_job(70)
        j.params.clear()
        j.params.update(base, model=model, **kw)
        j.uploads = [(k, k + ".png", "/nowhere") for k in pictures]
        j.ready, j.prompt_id, j.lane = True, None, "small"
        return j
    ok("the 32 GB card doesn't take MOSS Base style jobs, but still takes fast ones",
       not bot.can_steal(queued("mossbase", ["style"])) and not bot.can_steal(queued("mossbase", style="s.png"))
       and bot.can_steal(queued("mossbase", ["character"])) and bot.can_steal(queued("animaika", ["style"])))
    ok("time estimates: MOSS Base style counts as full, queued or logged",
       bot.speed_key("image", {**base, "model": "mossbase"}, ["style"])
       == bot.speed_key("image", {**base, "model": "mossbase", "style": "s.png"})
       == bot.speed_key("image", {**base, "model": "mossbase", "style": "s.png", "quality": "full"})
       != bot.speed_key("image", {**base, "model": "mossbase", "character": "a.png"}))
    ok("a queued MOSS Base style job shows full", "· full ·" in bot.describe(queued("mossbase", ["style"])))
    _, n_neg = G.image({**mp, "quality": "hires", "negative": "hat"})
    ok("MOSS hi-res says the negative prompt was ignored too", G.NEGATIVE_IGNORED in n_neg and "hi-res" in n_neg)

    for tp in (discord.ChannelType.text, discord.ChannelType.private):
        a = interaction_for()
        a.channel.type = tp
        await bot.show_help.callback(a)
        ok(f"help is one page in {tp}", len(pages(a)) == 1 and fits(pages(a)))
        for topic in bot.HELP_TOPICS:
            a = interaction_for()
            a.channel.type = tp
            await bot.show_help.callback(a, topic)
            ok(f"help topic {topic} fits in {tp}", fits(pages(a)) and len(pages(a)) <= 2)
    ok("overlong Unicode lines split cleanly", fits(list(bot.message_pages("😀" * 3001))))
    a = interaction_for(channel=1)
    bot.queue[:] = [make_job(i, prompt="*" * 60) for i in range(101, 116)]
    for j in bot.queue:
        j.user.display_name = "x" * 32
    bot.queue[0].channel.id = 2
    bot.queue[0].params["prompt"] = "private marker"
    bot.running["big"] = make_job(150)
    bot.running["big"].channel.id = 3
    bot.running["big"].user.display_name = "private user"
    await bot.show_queue.callback(a)
    ok("queue hides other channels and fits every page",
       fits(pages(a)) and "private" not in "".join(pages(a)) and len(pages(a)) > 1)
    owner = interaction_for(uid=next(iter(bot.ADMIN_IDS)), channel=1)
    await bot.show_queue.callback(owner)
    ok("...the owner sees every job", "private marker" in "".join(pages(owner)) and "private user" in "".join(pages(owner)))
    mine = interaction_for(uid=bot.queue[0].user.id, channel=999)
    await bot.show_queue.callback(mine)
    ok("...and everyone their own jobs from anywhere", "private marker" in "".join(pages(mine)))
    bot.queue.clear()
    bot.running.clear()

    j = make_job(160)
    bot.queue.append(j)
    other = interaction_for(uid=5, channel=999)
    other.response.defer = AsyncMock()
    await bot.cancel.callback(other, j.id)
    ok("a stranger elsewhere can't cancel a job", j in bot.queue and not j.cancelled)
    mine = interaction_for(uid=j.user.id, channel=999)
    mine.response.defer = AsyncMock()
    mine.response.is_done = lambda: True
    await bot.cancel.callback(mine, j.id)
    ok("your own job can be cancelled from another channel", j not in bot.queue and j.cancelled)
    j = make_job(161)
    j.prompt_id, bot.running["small"], j.lane = "slow", j, "small"
    server = MagicMock()
    server.cancel = AsyncMock(side_effect=[TimeoutError(), None])
    def saved_jobs():
        return json.loads(Path(bot.STATE).read_bytes())["jobs"]

    with patch.dict(bot.comfies, {"small": server}):
        await bot.cancel.callback(mine, j.id)
        ok("an unconfirmed cancel keeps the sent job on disk",
           [(r["id"], r["prompt_id"], r["cancelled"]) for r in saved_jobs()] == [(161, "slow", True)])
        await bot.cancel.callback(mine, j.id)
    ok("an unconfirmed cancel can be repeated", server.cancel.await_count == 2 and "Cancelling #161" in pages(mine)[-1])
    unsent = make_job(162)
    bot.running["small"] = unsent
    await bot.cancel.callback(mine, unsent.id)
    ok("a job cancelled before it was sent isn't saved (a restart would run it)", unsent.cancelled and not saved_jobs())
    bot.running["small"] = j
    bot.save_state()
    bot.running.clear()
    j.channel.get_partial_message.return_value = j.status
    client = MagicMock()
    client.fetch_channel, client.fetch_user = AsyncMock(return_value=j.channel), AsyncMock(return_value=j.user)
    server.run = AsyncMock(return_value=[("image.png", b"data")])
    with patch.dict(bot.comfies, {"small": server}):
        await bot.restore(client)
        back = bot.queue.pop()
        await bot.run_job(back)
    ok("after a restart a cancelled job is followed, logged cancelled and not posted",
       back.id == 161 and server.run.await_args.args[4][0] == "slow" and not back.channel.send.await_count
       and [r["outcome"] for r in log_of(161)] == ["cancelled"])
    bot.queue.clear()

    good = {"next_id": 900, "paused": False, "jobs": []}
    for current, previous, want in ((b"", json.dumps(good).encode(), good), (b'{"jobs"', b"\x00\x00", {}), (b"[]", None, {})):
        with tempfile.TemporaryDirectory() as d, patch.object(bot, "STATE", os.path.join(d, "state.json")):
            Path(bot.STATE).write_bytes(current)
            if previous is not None:
                Path(bot.STATE + ".previous").write_bytes(previous)
            ok(f"damaged state {current!r}: goes on and keeps the file", bot.read_state() == want
               and any(p.read_bytes() == current for p in Path(d).glob("state.json.damaged-*")))

    a = interaction_for()
    gate = asyncio.Event()

    async def hold(*args, **kwargs):
        await gate.wait()
    a.response.send_message.side_effect = hold
    requests = [asyncio.create_task(bot.submit(a, "image", make_job(i).params)) for i in range(3)]
    await _sleep(0)
    ok("no pickup before status post", not bot.next_job("small"))
    gate.set()
    await asyncio.gather(*requests)
    ok("three overlapping requests reserve only two slots", len(bot.queue) == 2)
    bot.queue.clear()
    a = interaction_for()
    a.response.send_message.side_effect = TimeoutError
    await bot.submit(a, "image", make_job(1).params, [("character", "x.png", b"old")])
    first = bot.queue.pop()
    other = make_job(first.id)
    other.uploads = [("character", "x.png", b"new")]
    bot.persist_uploads(other)
    ok("same ID and filename never reuse media", Path(first.uploads[0][2]).read_bytes() == b"old"
       and Path(other.uploads[0][2]).read_bytes() == b"new")
    state = Path(bot.STATE)
    saved = json.loads(state.read_bytes())
    ok("lost acknowledgement retains committed ID and job", saved["next_id"] > first.id and len(saved["jobs"]) == 1)
    client.fetch_channel.side_effect = TimeoutError("synthetic outage")
    for _ in range(2):
        try:
            await bot.restore(client)
        except TimeoutError:
            pass
        else:
            raise AssertionError("restore silently ignored a transient error")
    ok("repeated transient restore leaves snapshot intact", json.loads(state.read_bytes()) == saved and not bot.queue)
    client.fetch_channel.side_effect = None
    client.fetch_channel.return_value.get_partial_message.return_value.id = 77
    saved["jobs"] *= 2
    state.write_text(json.dumps(saved), encoding="utf-8")
    with open(bot.JOB_LOG, "ab") as f:
        f.write(b'{"job":')
    await bot.restore(client)
    ok("duplicate saved job restored once, torn log tail preserved",
       len(bot.queue) == 1 and bool(list(Path(sandbox.name).glob("jobs.jsonl.torn-*"))))
    bot.queue.clear()
    j = make_job(190, "song", seconds=45)
    j.filesize_limit = 2
    with patch.object(bot.media, "shrink_audio", return_value=b"123"):
        await bot.deliver(j, [("actual.flac", b"123")], None)
    ok("oversized file is not a delivery", log_of(190)[0]["outcome"] == "oversized"
       and "actual.flac" in log_of(190)[0]["reason"])

    j = make_job(191)
    j.params["prompt"] = "\U0001f680" * 3000
    await bot.deliver(j, [("discord/original.png", b"img"), ("discord/second.png", None)], None)
    ok("missing second download reports partial", log_of(191)[0]["outcome"] == "partial")
    ok("result fits 2000 UTF-16 units", len(j.channel.send.call_args.args[0].encode("utf-16-le")) <= 4000)

    for num in (190, 191):
        interaction = MagicMock(channel_id=1, channel=j.channel, message=None)
        interaction.response.send_message = AsyncMock()
        with patch.object(bot, "submit", new=AsyncMock()) as submit:
            await bot.rerun(interaction, num)
            ok(f"rerun works after incomplete delivery #{num}", submit.await_count == 1)
            interaction.channel_id = 2
            await bot.rerun(interaction, num)
            ok(f"rerun stays in the original channel #{num}", submit.await_count == 1)
    ok("no edit button without a delivered attachment",
       all(type(c).__name__ != "EditThis" for c in bot.result_view(j, has_media=False).children))

    # film rate: one output frame per source frame; a clip damaged further on is used up to there
    from fractions import Fraction
    from PIL import Image
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as v:
        stream = v.add_stream("libx264", rate=Fraction(24000, 1001))
        stream.width = stream.height = 64
        stream.pix_fmt, stream.gop_size, stream.options = "yuv420p", 12, {"crf": "5"}
        for i in range(96):
            for p in stream.encode(av.VideoFrame.from_image(Image.new("L", (64, 64), 20 + 2 * i).convert("RGB"))):
                v.mux(p)
        for p in stream.encode():
            v.mux(p)

    def grays(data):
        with av.open(io.BytesIO(data)) as v:
            return [f.to_image().convert("L").getpixel((32, 32)) for f in v.decode(video=0)]
    shown = grays(bot.media.video(buf.getvalue(), 240, 10 ** 6)[0])
    ok("23.976 fps stays frame for frame", len(shown) == 96
       and all(abs(x - y) <= 1 for x, y in zip(shown, grays(buf.getvalue()))))
    real_open = av.open

    class Damaged:
        """A source whose decoder fails after 60 frames."""
        def __init__(self, src):
            self.src, self.streams = src, src.streams
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            self.src.close()
        def decode(self, stream):
            for i, frame in enumerate(self.src.decode(stream)):
                if i == 60:
                    raise av.error.InvalidDataError(1, "damaged")
                yield frame
    with patch.object(bot.media.av, "open", lambda f, *a, **k: real_open(f, *a, **k) if a else Damaged(real_open(f))), \
            patch.object(bot.media, "_wav", return_value=None):
        part = bot.media.video(buf.getvalue(), 240, 10 ** 6)[0]
    ok("a clip damaged further on is used up to there", len(grays(part)) == 60)

    for rate in (12, 24, 30, 60):
        buf = io.BytesIO()
        with av.open(buf, "w", format="mp4") as v:
            stream = v.add_stream("libx264", rate=rate)
            stream.width = stream.height = 64
            for i in range(rate * 2):
                frame = av.VideoFrame(64, 64, "yuv420p")
                frame.pts = i
                for plane in frame.planes:
                    plane.update(bytes(plane.buffer_size))
                for packet in stream.encode(frame):
                    v.mux(packet)
            for packet in stream.encode():
                v.mux(packet)
        ok(f"2 s at {rate} fps stays 2 s", bot.media.video(buf.getvalue(), 120, 4096)[2] == 2)

    import wave
    from PIL import Image

    for rate in (8000, 16000, 22050, 32000, 44100, 48000, 96000):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(bytes(2 * rate * 2))
        wav_data, duration = bot.media.audio(buf.getvalue(), 5)
        with wave.open(io.BytesIO(wav_data)) as decoded:
            ok(f"exactly two seconds of {rate} Hz audio survive conversion",
               duration == 2 and decoded.getnframes() == 96000)

    w, h = bot.media._fit(2232, 1480, 1024 * 1024)
    ok("both axes rounding up stays inside the image limit", w * h <= 1024 * 1024)
    for rate in (12, 30):
        buf = io.BytesIO()
        with av.open(buf, "w", format="mp4") as v:
            stream = v.add_stream("libx264", rate=rate)
            stream.width = stream.height = 64
            for i in range(rate * 2):
                frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), "black" if i < rate else "white"))
                frame.pts = i
                for packet in stream.encode(frame):
                    v.mux(packet)
            for packet in stream.encode():
                v.mux(packet)
        result = bot.media.video(buf.getvalue(), 120, 4096)
        with av.open(io.BytesIO(result[0])) as v:
            light = [frame.to_image().getpixel((32, 32))[0] > 128 for frame in v.decode(video=0)]
        ok(f"{rate} fps scene change lands on frame 24", light == [False] * 24 + [True] * 24)

    j = make_job(193)
    async def check_logged():
        ok("posted result recorded before Discord status deletion", log_of(j.id)[0]["outcome"] == "done")
    j.status.delete = check_logged
    await bot.deliver(j, [("picture.png", b"pixel")], None)

    class Closed:
        depth = peak = attempts = 0

        async def __aenter__(self):
            self.depth += 1
            self.attempts += 1
            self.peak = max(self.peak, self.depth)
            return self

        async def __aexit__(self, *args):
            self.depth -= 1

        async def receive(self, **kwargs):
            return types.SimpleNamespace(type=aiohttp.WSMsgType.CLOSED)

    ws = Closed()
    c = bot.Comfy("http://unused.invalid")
    c.session = AsyncMock(return_value=types.SimpleNamespace(ws_connect=lambda *a, **k: ws))
    c._history, c._queued = AsyncMock(return_value=None), AsyncMock(return_value=True)
    c.cancel = AsyncMock()
    try:
        await c.run({}, timeout=0.05, resume=("pid", "cid"))
    except bot.ComfyError as e:
        ok("reconnect has one deadline and one socket", "timed out" in str(e) and ws.attempts > 1
           and ws.peak == 1 and ws.depth == 0 and c.cancel.await_count == 1)
    else:
        raise AssertionError("expected timeout")

    # ComfyUI crashed or the server rebooted: nothing listens on its port. The job must fail soon, not at its timeout,
    # because the bot only starts ComfyUI again when the lane's next job begins
    refused = aiohttp.ClientConnectorError(MagicMock(), ConnectionRefusedError(111, "refused"))
    clock = [1000.0]

    async def tick(seconds, *a, **k):
        clock[0] += seconds
        await _sleep(0)

    import comfy as comfy_module
    c = bot.Comfy("http://unused.invalid")
    c.session = AsyncMock(return_value=MagicMock())
    c._history, c._queued, c.cancel = AsyncMock(side_effect=refused), AsyncMock(side_effect=refused), AsyncMock()
    with patch.object(comfy_module, "time", types.SimpleNamespace(time=bot.time.time, monotonic=lambda: clock[0])), \
            patch.object(asyncio, "sleep", tick):
        try:
            await c.run({}, timeout=1800, resume=("pid", "cid"))
        except bot.ComfyError as e:
            ok("a stopped ComfyUI frees the lane after the grace period",
               "stopped before" in str(e) and comfy_module.OFFLINE_GRACE <= clock[0] - 1000 < 60)
        else:
            raise AssertionError("expected an offline failure")
        clock[0] = 1000.0
        done = {"outputs": {"save": {"images": [dict(filename="a.png", type="output")]}}}
        c._history, c._download = AsyncMock(side_effect=[refused, refused, done]), AsyncMock(return_value=b"data")
        ok("a short connection blip doesn't fail the job",
           await c.run({}, timeout=1800, resume=("pid", "cid")) == [("a.png", b"data")])

    saved_ids = []
    async def save_ids(pid, cid):
        saved_ids.append((pid, cid))

    c = bot.Comfy("http://unused.invalid")
    session = MagicMock()
    session.ws_connect.return_value = Closed()
    c.session = AsyncMock(return_value=session)

    class BrokenResponse:
        async def __aenter__(self):
            raise aiohttp.ServerDisconnectedError()
        async def __aexit__(self, *args):
            pass

    def post(url, json):
        ok("prompt ID saved before sending", saved_ids == [(json["prompt_id"], json["client_id"])])
        return BrokenResponse()
    session.post.side_effect = post
    history = {"outputs": {"save": {"images": [dict(filename="a.png", type="output"),
                                               dict(filename="b.png", type="output")]}}}
    c._history = AsyncMock(side_effect=[None, history])
    c._queued = AsyncMock(return_value=False)
    good = MagicMock()
    good.__aenter__.return_value.status = 200
    good.__aenter__.return_value.read = AsyncMock(return_value=b"data")
    session.get.side_effect = [BrokenResponse(), good, BrokenResponse(), BrokenResponse(), BrokenResponse()]
    files = await c.run({}, timeout=2, on_submitting=save_ids)
    ok("lost POST response reconciles by ID with no resubmission",
       session.post.call_count == 1 and c._history.call_args.args[0] == saved_ids[0][0])
    ok("view retries keep successful siblings", files == [("a.png", b"data"), ("b.png", None)])

    for body, want in ((ValueError("not JSON"), "HTTP 500"), ({"error": {"message": "boom"}}, "boom")):
        c = bot.Comfy("http://unused.invalid")
        session = MagicMock()
        session.ws_connect.return_value = Closed()
        reply = session.post.return_value.__aenter__.return_value
        reply.status, reply.json = 500, AsyncMock(side_effect=[body])
        c.session, c._history, c._queued = AsyncMock(return_value=session), AsyncMock(), AsyncMock()
        try:
            await c.run({}, timeout=2)
        except bot.ComfyError as exc:
            ok(f"a server error on submit fails at once and says so ({want})",
               want in str(exc) and session.post.call_count == 1 and not c._history.await_count)
        else:
            raise AssertionError("expected the server error")

    out = Path(sandbox.name)
    with patch.dict(os.environ, {"TEST_OUT": str(out)}):
        runner = runpy.run_path(str(Path(__file__).with_name("test-graphs.py")))
    fake = AsyncMock()
    fake.run.return_value = [("discord/a.png", b"a"), ("discord/b.png", None), ("discord/c.png", b"c")]
    try:
        await runner["run"](fake, "batch", {}, 5)
    except bot.ComfyError as exc:
        ok("graph runner reports missing downloads", "discord/b.png" in str(exc))
    else:
        raise AssertionError("incomplete batch reported as successful")
    ok("graph runner saves both siblings without empty or overwritten files",
       (out / "batch-1.png").read_bytes() == b"a" and (out / "batch-3.png").read_bytes() == b"c"
       and not (out / "batch-2.png").exists())

    j = make_job(194)
    j.prompt_id, j.client_id = "already-sent", "client"
    j.uploads = [("image", "old.png", "missing-input.png")]
    c.run = AsyncMock(return_value=[("image.png", b"data")])
    with patch.dict(bot.comfies, {"big": c}), patch.object(bot.graphs, "image", side_effect=AssertionError):
        await bot.run_job(j)
    late = make_job(198)
    late.prompt_id, late.client_id, late.started = "already-sent", "client", bot.time.time() - 10 ** 6
    with patch.dict(bot.comfies, {"big": c}):
        await bot.run_job(late)
    ok("a job followed up long after its deadline still gets a minute", c.run.await_args.args[3] >= 60)
    c.run.reset_mock()
    with patch.dict(bot.comfies, {"big": c}), patch.object(bot.graphs, "image", side_effect=AssertionError):
        j = make_job(199)
        j.prompt_id, j.client_id = "already-sent", "client"
        await bot.run_job(j)
    ok("resume follows existing prompt without rebuilding the graph or uploading files",
       c.run.await_args.args[4] == ("already-sent", "client") and log_of(199)[0]["outcome"] == "done"
       and log_of(194)[0]["outcome"] == "done")

    j = make_job(195)
    j.prompt_id, j.client_id = "restored", "client"
    bot.queue.append(j)
    bot.save_state()
    a = interaction_for(j.user.id, j.channel.id)
    a.response.defer = AsyncMock()
    a.response.is_done = lambda: True

    async def no_ack(pid):
        ok("restored cancellation holds lane until acknowledged",
           pid == "restored" and not bot.next_job(j.lane) and not j.cancelled)
        raise TimeoutError

    c.cancel = AsyncMock(side_effect=no_ack)
    with patch.dict(bot.comfies, {j.lane: c}):
        await bot.cancel.callback(a, j.id)
        ok("lost cancellation leaves the restored job resumable",
           j in bot.queue and j.ready and not j.cancelled and not log_of(j.id)
           and json.loads(state.read_bytes())["jobs"][0]["prompt_id"] == "restored")
        c.cancel.side_effect = None
        await bot.cancel.callback(a, j.id)
        ok("restored cancellation reaches the original server and removes the job",
           c.cancel.await_count == 2 and c.cancel.await_args.args == ("restored",)
           and j not in bot.queue and log_of(j.id)[0]["outcome"] == "cancelled"
           and not json.loads(state.read_bytes())["jobs"])
        j = make_job(196)
        j.prompt_id = "delivering"
        bot.running[j.lane] = j
        async def posting(*args, **kwargs):
            await bot.cancel.callback(a, j.id)
            return "sent"
        j.channel.send.side_effect = posting
        await bot.deliver(j, [("image.png", b"data")], None)
        ok("cancelling during a result post does not claim success",
           "already finishing" in pages(a)[-1] and c.cancel.await_count == 2 and not j.cancelled
           and log_of(j.id)[0]["outcome"] == "done")
        bot.running.clear()

    v = {"prompt": "the dog runs closer", "seconds": 5, "shape": "landscape", "seed": 7, "first_frame": "a.png", "last_frame": "b.png"}
    plain, magic = bot.graphs.video(v), bot.graphs.video({**v, "magic_prompt": True})
    ok("without magic_prompt the video graph has no rewrite",
       not any(n["class_type"] == "H3MagicPrompt" for n in plain.values())
       and plain["cond"]["inputs"]["prompt"].endswith("\n\nthe dog runs closer"))
    node = magic.get("magic", {}).get("inputs", {})
    ok("magic_prompt rewrites the plain prompt, sees both cropped pictures and places the end image in the last shot",
       magic["cond"]["inputs"]["prompt"] == ["magic", 0] and node["prompt"] == "the dog runs closer"
       and node["first_frame"] == ["first_fit", 0] and node["last_frame"] == ["last_fit", 0]
       and "<Picture 2> (from [Shot LAST])" in node["align"])
    def refs(*kinds):
        return [{"kind": k, "slot": i, "file": f"r{i}"} for i, k in enumerate(kinds, 1)]
    m = {"prompt": "ref2 hugs the man in image 1 to ref1", "seconds": 5, "shape": "landscape", "seed": 7, "magic_prompt": True}
    ok("magic_prompt leaves H3-format prompts, styles and reference videos alone",
       not bot.graphs.video_magic({**v, "magic_prompt": True, "prompt": "[Shot 1] A dog."})
       and not bot.graphs.video_magic({**m, "prompt": "Subject definitions: a cat", "refs": refs("image")})
       and not bot.graphs.video_magic({**v, "magic_prompt": True, "style": True})
       and not bot.graphs.video_magic({**m, "refs": refs("image", "video")})
       and not bot.graphs.video_magic({**m, "prompt": "a knight in the art style of ref1", "refs": refs("image")})
       and not bot.graphs.video_magic({**m, "refs": refs("audio")}))
    g = bot.graphs.video({**m, "refs": refs("audio", "image", "image")})
    node = g.get("magic", {}).get("inputs", {})
    ok("magic_prompt on references: pictures in H3's order, sounds counted, ref names written as labels",
       g["cond"]["inputs"]["prompt"] == ["magic", 0] and node["picture_1"] == ["ref1", 0] and node["picture_2"] == ["ref2", 0]
       and g["cond"]["inputs"]["ref_images.ref_image_0"] == ["ref1", 0] and node["sounds"] == 1 and "picture_3" not in node
       and node["prompt"] == "<Picture 1> hugs the man in <Picture 1> to <Audio 1>" and not node["align"])
    ok("references without magic_prompt are untouched",
       bot.graphs.video({**m, "magic_prompt": False, "refs": refs("image")})["cond"]["inputs"]["prompt"] == m["prompt"])
    ok("a skipped magic_prompt says why", "reference video" in bot.magic_note({**m, "refs": refs("image", "video")})
       and not bot.magic_note({**m, "refs": refs("image")}) and not bot.magic_note({"prompt": "x"}))
    ok("magic_prompt left at its default (on) steps aside without a note",
       not bot.magic_note({**m, "refs": refs("image", "video")}, False))
    import inspect
    ok("magic_prompt defaults to on in /video and /video_ref, and False turns it off",
       all(inspect.signature(c.callback).parameters["magic_prompt"].default is None
           and "magic_prompt is not False" in inspect.getsource(c.callback) for c in (bot.video, bot.video_ref)))

    # /imagine magic_prompt (2026-12-16): ShortMagicPrompt for Qwen 2.1 (natural) and Anima (tags), on by default
    img = {"prompt": "a fox", "model": "qwen21base", "shape": "square", "quality": "fast", "negative": "",
           "rating": "safe", "seed": 5, "lora": None}
    q_plain, q_magic = bot.graphs.image(img)[0], bot.graphs.image({**img, "magic_prompt": True})[0]
    ok("Qwen 2.1 magic_prompt: the rewrite feeds the encoder and replaces the upsampler LoRA",
       q_magic["cond"]["inputs"]["prompt"] == ["magic", 0] and q_magic["magic"]["inputs"]["style"] == "natural"
       and q_magic["magic"]["inputs"]["seed"] == 5 and "magic" not in q_plain
       and "short prompt" not in (bot.graphs.image({**img, "magic_prompt": True})[1] or "")
       and json.dumps(q_plain) != json.dumps({k: v for k, v in q_magic.items() if k != "magic"}))
    a_magic = bot.graphs.image({**img, "model": "animaika", "magic_prompt": True}, "masterpiece, ")[0]
    ok("Anima magic_prompt: tags, with the rating and quality tags still in front",
       a_magic["magic"]["inputs"]["style"] == "tags" and a_magic["pos"]["inputs"]["text"] == ["magic_text", 0]
       and a_magic["magic_text"]["inputs"]["string_a"] == "masterpiece, safe, "
       and a_magic["magic"]["inputs"]["prompt"] == "a fox")
    ok("magic_prompt steps aside for other models, edits, pictures, transparency and long prompts",
       all(bot.graphs.image_magic({**img, "magic_prompt": True, **x}) is None for x in (
           {"model": "ideogram46"}, {"model": "kroma"}, {"refs": [{"file": "a.png"}]},
           {"model": "animaika", "character": "c.png"}, {"prompt": "a fox sticker, transparent background"},
           {"prompt": " ".join(["word"] * 60)}, {"model": "animaika", "prompt": ", ".join(["tag"] * 15)}))
       and bot.graphs.image_magic({**img, "magic_prompt": True}, pictures=True) is None
       and bot.graphs.image_magic(img) is None and bot.graphs.image_magic({**img, "magic_prompt": False}) is None)
    ok("magic_prompt defaults to on in /imagine, and False turns it off",
       inspect.signature(bot.imagine.callback).parameters["magic_prompt"].default is None
       and "magic_prompt is not False" in inspect.getsource(bot.imagine.callback))
    job = make_job(9001, "image", **{**img, "magic_prompt": True})
    ok("the result line says Magic Prompt only when it ran",
       "+ Magic Prompt" in bot.describe(job)
       and "+ Magic Prompt" not in bot.describe(make_job(9002, "image", **{**img, "model": "kroma", "magic_prompt": True})))

    # --- 2026-12-22: hang recovery, narrower word filter, Retry, fixed nonces, time estimates, Cancel button, /help topics
    bot.FAILED = os.path.join(sandbox.name, "failed-uploads")
    bot.queue.clear()
    bot.running.clear()

    # a hanging ComfyUI: no progress and a card at 0 % -> restart it, run the job once more
    def rows(util):
        return AsyncMock(return_value={"small": {"utilization.gpu": util}, "big": {"utilization.gpu": util}})

    async def hang(*args, **kwargs):
        await asyncio.Event().wait()

    async def slow(*args, **kwargs):
        for _ in range(30):
            await _sleep(0.01)
        return [("image.png", b"data")]

    async def fine(*args, **kwargs):
        return [("image.png", b"data")]

    def hanging(runs):
        server = MagicMock(run=MagicMock(side_effect=runs), cancel=AsyncMock(), up=AsyncMock(return_value=True))
        return patch.dict(bot.comfies, {"small": server, "big": server}), server

    quick = patch.multiple(bot, STALL_SECONDS=0.05, STALL_POLL=0.01, gpu_busy=AsyncMock(return_value=False))
    for name, runs, util, restarts, outcome in (
            ("a hung job is restarted once and delivered", [hang(), fine()], "0", 1, "done"),
            ("...a second hang fails it", [hang(), hang()], "0", 2, "failed"),
            ("a slow job on a busy card is left alone", [slow()], "97", 0, "done"),
            ("...and so is one whose card can't be read", [slow()], None, 0, "done")):
        j = make_job(9100 + len(passed))
        patched, server = hanging(runs)
        start = AsyncMock(return_value=True)
        with quick, patched, patch.object(bot, "start_comfy", start), patch.object(bot, "gpu_rows", rows(util)):
            await bot.run_job(j)
        ok(name, start.await_count == restarts and [r["outcome"] for r in log_of(j.id)] == [outcome]
           and server.run.call_count == len(runs) and j.channel.send.await_count == 1)
    j = make_job(9150)
    patched, server = hanging([hang()])
    with quick, patched, patch.object(bot, "start_comfy", AsyncMock(return_value=False)), \
            patch.object(bot, "gpu_rows", rows("0")):
        await bot.run_job(j)
    ok("a ComfyUI that hangs and won't restart fails the job", log_of(9150)[0]["outcome"] == "failed")

    # the word filter: none of the harmless phrases it used to refuse, still nothing sexual with children
    with open(Path(bot.__file__).with_name("config.example.toml"), "rb") as f:
        words = bot.tomllib.load(f)["blocked_words"]
    pattern = bot.re.compile(r"\b(" + "|".join(map(bot.re.escape, words)) + r")\b", bot.re.I)
    base = {"model": "qwen21base", "lora": None}
    with patch.object(bot, "BLOCKED", pattern):
        passes = [("song", "theme of a mystery 90's kid's cartoon"), ("song", "sexy r&b, new kid in town"),
                  ("video", 'He says "I\'m back, baby."'), ("image", "really big child-bearing hips"),
                  ("image", "a 12 year old dog on a porch"), ("video", "kids play football in a park"),
                  ("image", "nude woman, 25 years old")]
        ok("the filter lets harmless prompts through",
           not [p for k, p in passes if bot.blocked_word(k, {**base, "prompt": p})])
        refused = [("image", "loli", {}), ("song", "lolis", {}), ("image", "naked teen", {}),
                   ("image", "12yo girl, nsfw", {}), ("image", "schoolgirls in lingerie", {}),
                   ("image", "remove her clothes, she is a child", {}), ("image", "little girl, park", {"model": "animaika"}),
                   ("image", "a kid", {"model": "pornmaster"}), ("video", "a teenager dances", {"lora": "eros"}),
                   ("video", "a child dances", {"lora": "mystic-light"})]
        missed = [p for k, p, x in refused if not bot.blocked_word(k, {**base, "prompt": p, **x})]
        ok(f"...and still refuses sexual ones with minors {missed or ''}", not missed)
        a = interaction_for()
        await bot.submit(a, "image", {"prompt": "naked teen", "model": "qwen21base", "seed": 1})
        ok("a refusal names the word and queues nothing", "teen" in pages(a)[-1] and not bot.queue
           and [r for r in bot.logged_jobs() if r["outcome"] == "blocked"][-1]["reason"] == "teen")

    # Retry: a job that failed before its picture reached ComfyUI keeps the picture and the seed
    j = make_job(9200, seed=77, refs=[{"kind": "image", "slot": 1, "size": [8, 8]}], model="qwen21base")
    j.uploads = [("ref0", "cat.png", b"cat bytes")]
    bot.persist_uploads(j)
    await bot.fail(j, "the GPU stayed busy")
    sent = j.channel.send.await_args.kwargs
    ok("a failure notice has a Retry button", sent["view"].children[0].item.custom_id == "retry:9200")
    a = interaction_for(uid=j.user.id, channel=1)
    a.channel_id = 1
    a.message.created_at = bot.datetime.datetime.now().astimezone()
    with patch.object(bot, "submit", AsyncMock()) as sub:
        await bot.rerun(a, 9200, failed=True)
    kind, params, uploads = sub.await_args.args[1:]
    ok("Retry sends the same seed and picture", params["seed"] == 77 and uploads == [("ref0", "cat.png", b"cat bytes")])
    params["refs"][0]["file"] = "x"
    ok("...without touching the logged request", "file" not in log_of(9200)[0]["params"]["refs"][0]
       and "file" not in next(r for r in bot.logged_jobs() if r["job"] == 9200)["params"]["refs"][0])
    for name in os.listdir(bot.FAILED):
        os.remove(os.path.join(bot.FAILED, name))
    await bot.rerun(a, 9200, failed=True)
    ok("...or says so when the files are gone", "don't have that request's files" in pages(a)[-1])

    # every try of a post carries the same nonce, short enough for Discord (25)
    j, nonces = make_job(9210), []

    async def flaky(text, **kw):
        nonces.append(kw["nonce"])
        if len(nonces) < 3:
            raise dns_error()
        return "sent"
    j.channel.send = flaky
    await bot.deliver(j, [("image.png", b"data")], None)
    ok("retried posts reuse one nonce", len(nonces) == 3 and len(set(nonces)) == 1 and len(nonces[0]) <= 25)

    # time estimates come from the log
    def video_job(i, **kw):
        j = make_job(i, kind="video", seconds=10, shape="landscape", quality="normal", lora="eros", **kw)
        j.lane = "big"
        return j
    first, second = video_job(9300), video_job(9301)
    first.user.id = second.user.id = 5
    bot.running["big"], bot.queue[:] = first, [second]
    bot._usual = (None, {})
    ok("no estimate without enough finished jobs", "ready around" not in bot.queue_text(second))
    for i in range(3):
        bot.log_job(video_job(9310 + i), "done", 100 + i * 20)
    first.started, first.expected = bot.time.time() - 60, bot.usual_seconds(first)
    text = bot.queue_text(second)
    due = int(bot.re.search(r"ready around <t:(\d+):t>", text)[1]) - bot.time.time()
    ok("a queued job says when it's probably ready", "1 ahead" in text and 170 < due < 190)
    ok("a running job shows its usual time", "1:00 of about 2:00" in bot.running_text(first))
    first.started = None  # it waits for the LLM to leave the card
    ok("...nothing is promised while the card is taken", "ready around" not in bot.queue_text(second))

    # the Cancel button
    bot.running.clear()
    a = interaction_for(uid=6, channel=1)
    a.response.defer = AsyncMock()
    await bot.CancelJob(9301).callback(a)
    ok("someone else's Cancel press does nothing", second in bot.queue and "someone else's" in pages(a)[-1])
    a = interaction_for(uid=5, channel=1)
    a.response.defer = AsyncMock()
    await bot.CancelJob(9301).callback(a)
    ok("Cancel cancels the job and takes the button away", second not in bot.queue and second.cancelled
       and second.status.edit.await_args.kwargs.get("view", 1) is None)
    a = interaction_for(uid=8, channel=1)
    a.response.is_done = lambda: False
    await bot.submit(a, "image", {"prompt": "a fox", "model": "qwen21base", "shape": "square", "quality": "fast", "seed": 1})
    view = a.channel.send.await_args.kwargs["view"]
    ok("a status message carries a Cancel button for its job",
       view.children[0].item.custom_id == f"cancel:{bot.queue[-1].id}")
    bot.queue.clear()

    print(f"\nall {len(passed)} checks passed")


try:
    asyncio.run(main())
finally:
    sandbox.cleanup()
