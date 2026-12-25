# Discord bot for the V100 ComfyUI box. Since 2026-11-24 it has two lanes, one per GPU and ComfyUI (graphs.lane):
# "big" (32 GB, :8188) runs video and the H3 models, "small" (16 GB, :8189) every other image model. Jobs share one
# queue list, each lane's worker takes the oldest job for its card, so one job per card runs at a time.
# Setup, config and commands: README.md in this folder.
import asyncio
import copy
import datetime
import io
import json
import logging
import mimetypes
import os
import random
import re
import shutil
import socket
import statistics
import time
import uuid
import tomllib
import zoneinfo
from dataclasses import dataclass, field

import aiohttp
import av
import discord
from discord import app_commands
from PIL import Image

import graphs
import media
from comfy import Comfy, ComfyError, Interrupted, Timing

HERE = os.path.dirname(os.path.abspath(__file__))
log = logging.getLogger("v100bot")

with open(os.path.join(HERE, "config.toml"), "rb") as _f:
    CFG = tomllib.load(_f)
LIMITS = CFG.get("limits", {})
TZ = zoneinfo.ZoneInfo(LIMITS["timezone"]) if LIMITS.get("timezone") else None  # None = the server's
DEFAULTS = CFG.get("defaults", {})
COMFY_CFG = CFG.get("comfy", {})
GUILD_IDS = set(CFG.get("guild_ids", []))
ADMIN_IDS = set(CFG.get("admin_ids", []))
# people who may also use the bot in DMs (nothing else of the owner's); the owner always can
DM_IDS = set(CFG.get("dm_ids", []))
# top level of config.toml. Until 2026-11-24 the list sat below [comfy] there, which made it comfy.blocked_words,
# so the filter was off from the start; a list found there is still used, with a warning in main()
BLOCKED_WORDS = CFG.get("blocked_words") or COMFY_CFG.get("blocked_words") or []
BLOCKED = re.compile(r"\b(" + "|".join(re.escape(w) for w in BLOCKED_WORDS) + r")\b", re.I) \
    if BLOCKED_WORDS else None
# Everyday words for young people only count next to something sexual (blocked_word). Until 2026-12-22 they were always
# refused, and all 8 refusals were harmless ("90's kid's cartoon", "I'm back, baby", "child-bearing hips").
YOUNG = re.compile(r"\b(child(?!-?\s?bearing)|children|kids?|toddlers?|infants?|minors|(?:little|young) (?:girl|boy)s?|"
                   r"school ?(?:girl|boy)s?|(?:elementary|middle) school(?:er)?s?|teens?|teenagers?|teenaged?|"
                   r"(?:[1-9]|1[0-7])[ -]?(?:yo|y/o|years?[ -]old))\b", re.I)
SEXUAL = re.compile(r"\b(nsfw|explicit|nud(?:e|es|ity)|naked|topless|bottomless|undress\w*|stripp(?:ed|ing)|lingerie|"
                    r"sex|sexy|sexual\w*|porn\w*|hentai|erotic\w*|lewd|horny|aroused|seductive\w*|orgasm\w*|breasts?|"
                    r"boobs?|tits|nipples?|genitals?|penis|cock|dick|vagina|pussy|cum|cumming|blowjob|fuck\w*|"
                    r"(?:no|without|remove (?:the|her|his|their)) cloth(?:es|ing))\b", re.I)
# models and video LoRAs that turn sexual without being asked (the Anima finetunes do even with the rating tag "safe")
NSFW_MODELS = {"pornmaster"}
NSFW_VIDEO_LORAS = ("eros", "mystic", "nsfwanime", "hmrealism")
JOB_LOG = os.path.join(HERE, "jobs.jsonl")
STATE = os.path.join(HERE, "state.json")      # the queue and the running job, so a restart picks them up again
PENDING = os.path.join(HERE, "pending")       # /video attachments of saved jobs not yet sent to ComfyUI
PENDING_GRACE_SECONDS = 10 * 60               # unclaimed pending/ files younger than this may still be in submit()
FAILED = os.path.join(HERE, "failed-uploads")  # attachments of jobs that failed before ComfyUI got them, for Retry
FAILED_KEEP_SECONDS = 7 * 86400
# A job without any progress while its card sits at 0 % for this long: ComfyUI hangs (job #873, 2026-12-22: 13 min
# before the first step). The bot then restarts that ComfyUI and runs the job once more.
STALL_SECONDS = 5 * 60
STALL_POLL = 20
NO_PINGS = discord.AllowedMentions.none()
TIMEOUTS = {"image": 15 * 60, "video": {5: 25 * 60, 10: 45 * 60, 20: 60 * 60}, "song": 25 * 60}
# What a Discord call raises when the network is down. discord.py only wraps HTTP replies in HTTPException; a Wi-Fi
# or DNS drop comes out as a plain aiohttp/OS error (2026-10-31, job #163: one raised out of a status edit, the bot
# reported it as "lost the connection to the image server" and dropped a job ComfyUI was still rendering).
NET_ERRORS = (aiohttp.ClientError, asyncio.TimeoutError, OSError)
# seconds between tries of a Discord call that matters (a result, a failure notice). The Wi-Fi drops here last
# 1-4 min (the watchdog resets the adapter after ~2), so this covers ~5 min
RETRY_DELAYS = (5, 15, 30, 60, 90, 120)

# node id in the graphs -> what the status message says while it runs
PHASES = {"unet": "loading model", "ckpt": "loading model", "clip": "loading text encoder", "vae": "loading VAE",
          "avae": "loading VAE", "ae": "loading audio encoder", "ref_audio": "reading cover audio",
          "abc": "planning melody & chords", "music": "composing song",
          "lora": "loading LoRA", "lora_style": "loading LoRA", "pos": "reading prompt", "neg": "reading prompt",
          "cond": "reading prompt",
          "first": "reading start image", "first_fit": "reading start image", "last": "reading end image",
          "last_fit": "reading end image", **{f"img{i}": "reading pictures" for i in range(1, 7)},
          "sampler": "drawing", "snapref": "reading reference pictures",
          "sample": "generating", "upscale": "upscaling", "sampler_hr": "hi-res pass", "decode": "decoding",
          "adecode": "decoding audio", "video": "encoding video", "save": "saving"}


@dataclass
class Job:
    id: int
    user: discord.abc.User
    channel: discord.abc.Messageable
    kind: str                  # "image", "video" or "song"
    params: dict               # what was asked for; reused by the Again button and written to the log
    filesize_limit: int
    # (params key, filename, bytes) of /video attachments not yet sent to ComfyUI; the key is first_frame,
    # last_frame, ref<i> (file of params["refs"][i]) or sound<i> (its soundtrack)
    uploads: list = field(default_factory=list)
    status: discord.Message | discord.PartialMessage | None = None
    status_text: str = ""
    prompt_id: str | None = None
    client_id: str | None = None  # ComfyUI websocket id the job was queued with
    cancelled: bool = False
    finalizing: bool = False  # a result is being sent or a terminal outcome already recorded
    started: float | None = None  # time.time(), so it survives a restart
    phase: str = "starting"
    last_edit: float = 0.0
    created: float = field(default_factory=time.time)
    lane: str = "big"             # the card it runs on: its home card, or the one that took it (see lane_of)
    # for the job log: the bot's own timings (upload, deliver, ComfyUI start) and what ran before it on the card
    timing: dict = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ready: bool = True  # saved before acknowledgement, released after the initial status post
    comfy_timing: Timing | None = None  # filled in by Comfy.run from ComfyUI's websocket
    progress_at: float = 0.0  # time.monotonic() of ComfyUI's last sign of progress (watch_stall)
    expected: float | None = None  # usual seconds for a job like this (usual_seconds), set when it starts


queue: list[Job] = []
running: dict[str, Job | None] = {}  # lane -> the job its worker is running
paused = False
char_adapter = graphs.CHARACTER_ADAPTER  # /character_adapter (owner), saved in state.json
class LaneWake:
    def __init__(self):
        self.events = {lane: asyncio.Event() for lane in ("big", "small")}

    def set(self):
        for event in self.events.values():
            event.set()

    def clear(self):
        for event in self.events.values():
            event.clear()

    def is_set(self):
        return any(event.is_set() for event in self.events.values())


wake = LaneWake()
preparing: list[Job] = []  # count against admission limits while upload files are written

next_id = 1
# one ComfyUI per card. Without [comfy] small_url everything runs on the big one, as before the second card
comfies = {"big": Comfy(COMFY_CFG.get("url", "http://127.0.0.1:8188"))}
START_SCRIPTS = {"big": COMFY_CFG.get("start_script", "")}
if COMFY_CFG.get("small_url"):
    comfies["small"] = Comfy(COMFY_CFG["small_url"])
    START_SCRIPTS["small"] = COMFY_CFG.get("small_start_script", "")
LANE_NAMES = {"big": "32 GB card (video, H3)", "small": "16 GB card (images, songs)"}
# while the small card's ComfyUI is down and won't start, its jobs go to the big card until this time.monotonic()
small_down_until = 0.0
SMALL_DOWN_SECONDS = 10 * 60
STEAL_WAIT_SECONDS = 5.0
# lane -> the last job that ran on that card: {"job", "kind", "model", "ended" (time.time())}. Seeded from jobs.jsonl
# at start (restore), so the first job after a restart still logs what ran before it
lane_last: dict[str, dict] = {}
BOT_STARTED = time.time()
_job_records: list[dict] | None = None
_job_log_stat: tuple[int, int] | None = None


def home_lane(kind, model=None):
    return graphs.lane(kind, model) if "small" in comfies else "big"


def lane_of(job):
    """The card a queued job will run on: its own, or the big one while the small card is down."""
    if job.lane == "small" and not job.prompt_id and time.monotonic() < small_down_until:
        return "big"
    return job.lane


def active():
    """The jobs running right now, one per card at most."""
    return [j for j in running.values() if j]


def is_admin(user):
    return user.id in ADMIN_IDS or getattr(getattr(user, "guild_permissions", None), "administrator", False)


def models_for(channel):
    """The /imagine models offered in a channel: the server list, plus the DM-only ones in DMs (owner + config dm_ids)."""
    return graphs.ALL_MODELS if getattr(channel, "type", None) == discord.ChannelType.private else graphs.MODELS


def clip(text, n):
    return text if len(text) <= n else text[:n - 1] + "…"


def safe(text):
    return discord.utils.escape_markdown(discord.utils.escape_mentions(text))


def describe(job):
    p = job.params
    if job.kind == "image":
        label, family, _ = graphs.ALL_MODELS[p["model"]]
        il = graphs.IMAGE_LORAS.get(p.get("lora"))
        lora = f" + {il[0].split(' (')[0]}" if il and family == il[3] else ""
        if p.get("refs"):
            n = len(p["refs"])
            shape = f" · {p['shape']}" if p.get("shape") else ""
            return (f"{label.split(' (')[0]}{lora} · edit of {n} picture{'s' if n > 1 else ''}{shape} · {graphs.quality_text(p)} · "
                    f"seed {p['seed']}")
        rating = f" · {p['rating']}" if family == "anima" and p.get("rating") else ""
        # before the run the pictures are still in job.uploads, after it their ComfyUI names are in params
        have = {k for k, _, _ in job.uploads} | {k for k in ("character", "style", *graphs.EXTRA_PICTURES)
                                                 if p.get(k)}
        n = 1 + sum(k in have for k in graphs.EXTRA_PICTURES)
        n = min(n, 3) if family == "anima" else n
        pics = f"{n} pictures" if n > 1 else "picture"
        ref = ""
        if family in graphs.MOSS_FAMILIES and not graphs.supports_style(p["model"]):
            have -= {"style"}
        if family in graphs.MOSS_FAMILIES and have & {"character", "style"}:
            several = n > 1 and p.get("ref_layout") in ("two", "stitch")
            what = (f"{n} characters from pictures" if several else f"character from {pics}") if "character" in have \
                else f"style from {pics}"
            both = " + style picture" if {"character", "style"} <= have else ""
            ref = f" · {what}{both}{' (lighter style)' if 'style' in have and p.get('style_fit') == 'light' else ''}"
        elif family == "anima" and "character" in have:
            layout = p.get("ref_layout")
            two = layout == "two" and n == 2
            side = n > 1 and (layout == "stitch" or (layout == "two" and n > 2))
            adapter = graphs.SNAPREF_TWO_ADAPTER if two else (graphs.SNAPREF_STITCH_ADAPTER if layout == "two" and side
                                                               else p.get("char_adapter"))
            tags = [t for t, on in (("side by side", side),
                                    ("strict", adapter in ("snapref2", "snapref2s") and not side),
                                    ("loose", adapter == "snapref"),
                                    ("style from prompt", p.get("char_mode") == "char")) if on]
            ref = f" · character from {pics}{' (' + ', '.join(tags) + ')' if tags else ''}"
            if two or side:
                ref = f" · {n} characters from pictures{' (' + ', '.join(tags) + ')' if tags else ''}"
        elif family == "anima" and "style" in have:
            fit = {"strong": " (stronger)", "light": " (lighter)"}.get(p.get("style_fit"), "")
            ref = f" · style from {pics}{fit}"
        elif p["model"] in graphs.H3_STYLE_MODELS and "style" in have:
            ref = f" · style transfer ({graphs.h3_style_steps(p)} steps)"
        magic = " + Magic Prompt" if graphs.image_magic(p, pictures=bool(have & {"character", "style"})) else ""
        return f"{label}{lora}{magic} · {graphs.quality_text(p, have)} · {p['shape']}{rating}{ref} · seed {p['seed']}"
    if job.kind == "song":
        has_cover = bool(p.get("cover")) or any(k == "cover" for k, _, _ in job.uploads)
        plan = p.get("plan") or ("melody" if has_cover else "full")
        mode = f"{plan} plan" if plan != "off" else "direct"
        kind_lbl = "cover" if has_cover else "song"
        inst = " · instrumental" if not (p.get("lyrics") or "").strip() else ""
        return f"YuE2-3B {kind_lbl} · {mode} · max {p.get('seconds', 120)} s{inst} · seed {p['seed']}"
    has = {k for k, _, _ in job.uploads} | {k for k in ("first_frame", "last_frame") if p.get(k)}
    frames = " and ".join(n for k, n in (("first_frame", "start"), ("last_frame", "end")) if k in has)
    extra = f" · from {frames} image" if frames else ""
    if p.get("refs"):
        if p.get("style") and len(p["refs"]) == 1:
            extra = f" · style from {p['refs'][0]['kind']}"
        else:
            kinds = [r["kind"] for r in p["refs"]]
            extra = " · refs: " + ", ".join(f"{kinds.count(k)} {k}{'s' if kinds.count(k) > 1 else ''}"
                                             for k in ("image", "video", "audio") if k in kinds)
    style = " + Style Transfer" if p.get("style") else ""
    q = " · high (12 steps)" if p.get("quality") == "high" and p.get("style") else ""
    lora = f" + {graphs.VIDEO_LORAS[p['lora']][0].split(' (')[0]}" if p.get("lora") in graphs.VIDEO_LORAS else ""
    magic = " + Magic Prompt" if graphs.video_magic(p) else ""
    base = "Pika H3 Flex"
    if p.get("lora") == "eros":  # a whole model in the lora list: named instead of Pika, or not at all with a style
        base, lora = ("10Eros-Max" if graphs.video_eros(p) else base), ""
    return f"{base}{style}{lora}{magic} video · {p['seconds']} s · {p['shape']}{q}{extra} · seed {p['seed']}"


def job_timing(job):
    """The timing fields of a job's log record (see README "Job log"): when it was queued, how long it waited for
    its card, and where its run time went."""
    rec = {"queued_at": datetime.datetime.fromtimestamp(job.created).isoformat(timespec="seconds")}
    if job.started:
        rec["wait"] = round(max(0.0, job.started - job.created), 1)
    timing = {**job.timing, **(job.comfy_timing.as_dict() if job.comfy_timing else {})}
    if timing:
        rec["timing"] = timing
    if job.comfy_timing and job.comfy_timing.vram:
        rec["vram"] = job.comfy_timing.vram
    return rec


def log_job(job, outcome, seconds=None, reason=None, **extra):
    global last_image_model, _job_log_stat
    rec = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "job": job.id, "user_id": job.user.id,
           "user": str(job.user), "request_id": job.request_id, "channel_id": getattr(job.channel, "id", None), "kind": job.kind,
           "params": job.params, "outcome": outcome, "seconds": round(seconds, 1) if seconds else None,
           "reason": reason, "lane": job.lane, **job_timing(job), **extra}
    with open(JOB_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if _job_records is not None:
        _job_records.append(rec)
        try:
            st = os.stat(JOB_LOG)
            _job_log_stat = (st.st_mtime_ns, st.st_size)
        except OSError:
            _job_log_stat = None
    if job.kind == "image" and outcome == "done" and auto_model(job.params["model"], job.lane):
        last_image_model = job.params["model"]


last_image_model = None  # model of the last finished image job; read from jobs.jsonl on first use


def auto_model(model, lane):
    """Whether a job of this model leaves a model loaded that /imagine may pick by itself. Slow models (H3, the /edit
    default) are never picked. With two cards only the image card's models are (an H3 · Image job would wait behind the
    videos), and only when the job ran on that card, not when the big one took it over. lane None: logged before the lanes."""
    home = home_lane("image", "animaika")
    return model in graphs.ALL_MODELS and model not in graphs.NO_AUTO_MODELS and home_lane("image", model) == home \
        and lane in (None, home)


def loaded_model():
    """The image model the GPU will have loaded when a new job's turn comes: the newest queued or running image
    job's, else the last one that ran, else the config default. /imagine uses it when no model is picked."""
    global last_image_model
    for j in reversed(active() + queue):
        if j.kind == "image" and auto_model(j.params["model"], j.lane):
            return j.params["model"]
    if last_image_model is None:
        last_image_model = next((r["params"]["model"] for r in reversed(logged_jobs()) if r["kind"] == "image"
                                 and r["outcome"] == "done"
                                 and auto_model(r["params"].get("model"), r.get("lane"))), "")
    if auto_model(last_image_model, None):
        return last_image_model
    return DEFAULTS.get("model", "animaika")


def logged_jobs():
    global _job_records, _job_log_stat
    try:
        st = os.stat(JOB_LOG)
        sig = (st.st_mtime_ns, st.st_size)
    except FileNotFoundError:
        _job_records, _job_log_stat = [], None
        return []
    if _job_records is not None and _job_log_stat == sig:
        return list(_job_records)
    records = []
    with open(JOB_LOG, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except (ValueError, UnicodeError):
                if line.endswith(b"\n"):
                    raise  # never ignore damage inside the log
                log.error("incomplete final job record, preserving it on startup")
    _job_records = records
    _job_log_stat = sig
    return list(_job_records)


def speed_key(kind, p, pending=()):
    """What a job's run time mostly depends on. pending: keys of attachments that aren't in the params yet."""
    refs = p.get("refs") or []
    if kind == "video":
        return (kind, p.get("seconds"), bool(refs), any(r["kind"] == "video" for r in refs), bool(p.get("style")),
                p.get("quality") == "high", p.get("lora") == "eros")
    if kind == "song":
        return kind, p.get("seconds"), p.get("plan"), bool(p.get("cover")) or "cover" in pending
    return (kind, p.get("model"), "full" if graphs.moss_full(p, pending) else p.get("quality"), len(refs),
            any(p.get(k) or k in pending for k in ("character", "style")))


_usual = (None, {})  # (records counted, {speed_key: median seconds})


def usual_seconds(job):
    """Median run time of the last 20 finished jobs like this one, or None with fewer than 3 to go by."""
    global _usual
    try:
        records = logged_jobs()
        if _usual[0] != len(records):
            times = {}
            for r in reversed(records):
                if r["outcome"] == "done" and r.get("seconds"):
                    seen = times.setdefault(speed_key(r["kind"], r["params"]), [])
                    if len(seen) < 20:
                        seen.append(r["seconds"])
            _usual = (len(records), {k: statistics.median(v) for k, v in times.items() if len(v) >= 3})
        return _usual[1].get(speed_key(job.kind, job.params, [k for k, _, _ in job.uploads]))
    except (OSError, ValueError, KeyError, TypeError) as e:
        log.warning("no time estimate for #%s: %s", job.id, e)  # only cosmetic
        return None


def ready_in(job, ahead):
    """Seconds until a queued job is probably done, behind the jobs `ahead` (the running one first), or None."""
    total = usual_seconds(job)
    for j in ahead:
        usual = usual_seconds(j)
        if usual is None or total is None or (j in active() and not j.started):  # e.g. it waits for the LLM
            return None
        total += max(5, usual - (time.time() - j.started)) if j in active() else usual
    return total


def repair_log_tail():
    """Startup only, before writers start. Preserve a torn tail and delimit a complete last record."""
    if not os.path.isfile(JOB_LOG):
        return
    with open(JOB_LOG, "rb+") as f:
        data = f.read()
        if not data or data.endswith(b"\n"):
            return
        tail = data.rsplit(b"\n", 1)[-1]
        try:
            json.loads(tail)
        except ValueError:
            path = JOB_LOG + ".torn-" + uuid.uuid4().hex
            with open(path, "xb") as bad:
                bad.write(tail)
            log.error("preserved incomplete job log tail at %s", path)
            f.truncate(len(data) - len(tail))
        else:
            f.write(b"\n")


def persist_uploads(job):
    """Write any in-memory attachment bytes to pending/ and replace them with file paths so queued jobs don't hold
    multi-MB media in RAM or write them on the event loop."""
    if not any(not isinstance(data, str) for _, _, data in job.uploads):
        return
    os.makedirs(PENDING, exist_ok=True)
    for i, (key, name, data) in enumerate(job.uploads):
        if isinstance(data, str):
            continue
        path = os.path.join(PENDING, f"{job.request_id}-{i}-{key}-{name}")
        with open(path, "xb") as f:
            f.write(data)
        job.uploads[i] = (key, name, path)


def save_state():
    """Write the running job and the queue to state.json. Called on every change."""
    os.makedirs(PENDING, exist_ok=True)
    jobs, keep = [], set()
    for j in active() + queue:
        persist_uploads(j)
        if j.cancelled and not j.prompt_id:
            continue  # one already sent to ComfyUI stays until it has ended: the cancel may not have arrived
        rec = {"id": j.id, "request_id": j.request_id, "user_id": j.user.id, "channel_id": j.channel.id, "kind": j.kind, "params": j.params,
               "filesize_limit": j.filesize_limit, "status_id": j.status.id if j.status else None,
               "prompt_id": j.prompt_id, "client_id": j.client_id, "started": j.started, "created": j.created,
               "lane": j.lane, "cancelled": j.cancelled}
        rec["uploads"] = [{"key": key, "name": name, "path": path} for key, name, path in j.uploads]
        keep.update(os.path.basename(path) for _, _, path in j.uploads)
        jobs.append(rec)
    with open(STATE + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"next_id": next_id, "paused": paused, "char_adapter": char_adapter, "jobs": jobs}, f,
                  ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    if os.path.isfile(STATE):
        shutil.copyfile(STATE, STATE + ".previous.tmp")
        os.replace(STATE + ".previous.tmp", STATE + ".previous")
    os.replace(STATE + ".tmp", STATE)
    # Leave recent files alone: submit() writes a new job's attachments off the event loop before the job is
    # queued, so a save_state() from another job in that moment would otherwise delete them mid-write.
    now = time.time()
    try:
        unused = set(os.listdir(PENDING)) - keep
    except OSError:
        log.exception("could not list pending attachments")
        return
    for name in unused:
        path = os.path.join(PENDING, name)
        try:
            if now - os.path.getmtime(path) > PENDING_GRACE_SECONDS:
                os.remove(path)
        except OSError as exc:
            log.warning("pending cleanup: %s", exc)


def read_state():
    """The saved queue. A damaged state.json must not keep the bot offline (systemd would restart it forever): keep
    the file for a look and go on with the previous save, or with an empty queue if that one is damaged too."""
    for path in (STATE, STATE + ".previous"):
        try:
            with open(path, encoding="utf-8") as f:
                state = json.load(f)
            if not isinstance(state.get("jobs"), list):
                raise ValueError("no job list")
            return state
        except FileNotFoundError:
            if path == STATE:
                return {}  # first start
        except (ValueError, AttributeError) as exc:
            kept = f"{path}.damaged-{uuid.uuid4().hex}"
            os.replace(path, kept)
            log.error("%s is damaged (%s), kept as %s", path, exc, kept)
    return {}


async def restore(client):
    """Put the jobs saved by the previous bot process back in the queue. The one that was running goes first;
    if ComfyUI already has it, run_job waits for it instead of queueing it again."""
    global next_id, paused, char_adapter
    state = read_state()
    repair_log_tail()
    # job numbers keep counting across restarts, so the Again button can find a job in jobs.jsonl by number
    records = logged_jobs()
    next_id = max([state.get("next_id", 1)] + [r["job"] + 1 for r in records])
    for r in records:
        if r.get("lane") and r.get("seconds") is not None and r["outcome"] in ("done", "failed", "undelivered", "partial", "oversized"):
            lane_last[r["lane"]] = {"job": r["job"], "kind": r["kind"], "model": r["params"].get("model"),
                                    "ended": datetime.datetime.fromisoformat(r["time"]).timestamp()}
    paused = state.get("paused", False)
    if state.get("char_adapter") in graphs.CHARACTER_ADAPTERS:
        char_adapter = state["char_adapter"]
    completed = {r["request_id"] for r in records if r.get("request_id")}
    saved_jobs = {}
    for rec in state.get("jobs", []):
        next_id = max(next_id, rec["id"] + 1)
        if rec.get("request_id") in completed:
            continue
        # Legacy fallback snapshots may contain a running and a waiting copy. Prefer an accepted prompt.
        if rec["id"] not in saved_jobs or rec.get("prompt_id"):
            saved_jobs[rec["id"]] = rec
    restored = []
    for rec in saved_jobs.values():
        try:
            channel = await client.fetch_channel(rec["channel_id"])
            user = await client.fetch_user(rec["user_id"])
            saved = rec.get("uploads", [])
            if rec.get("upload"):  # state.json written before multiple uploads: a start image
                saved = [{"key": "first_frame", "name": os.path.basename(rec["upload"]).split("-", 1)[1],
                          "path": rec["upload"]}]
            uploads = []
            for u in ([] if rec.get("prompt_id") else saved):
                if not os.path.exists(u["path"]):
                    raise FileNotFoundError(u["path"])
                uploads.append((u["key"], u["name"], u["path"]))
        except (discord.NotFound, discord.Forbidden, FileNotFoundError) as exc:
            # Keep surviving attachments outside the pending-file garbage collector.
            path = STATE + ".quarantine-" + str(rec["id"]) + "-" + uuid.uuid4().hex
            for upload in rec.get("uploads", []):
                original = upload["path"]
                if os.path.isfile(original):
                    copy = path + "-" + os.path.basename(original)
                    shutil.copyfile(original, copy)
                    upload["path"] = copy
            with open(path, "x", encoding="utf-8") as f:
                json.dump({"job": rec, "reason": str(exc)}, f)
            log.error("quarantined saved job #%s in %s", rec["id"], path)
            continue
        except (discord.HTTPException, *NET_ERRORS):
            # Abort setup before starting workers or rewriting state. systemd retries the entire snapshot.
            log.exception("lookup failed restoring #%s, leaving saved queue intact", rec["id"])
            raise
        job = Job(rec["id"], user, channel, rec["kind"], rec["params"], rec["filesize_limit"], uploads,
                  status=channel.get_partial_message(rec["status_id"]) if rec.get("status_id") else None,
                  prompt_id=rec.get("prompt_id"), client_id=rec.get("client_id"), created=rec["created"])
        job.request_id = rec.get("request_id") or job.request_id
        job.cancelled = rec.get("cancelled", False)  # followed until ComfyUI is done with it, but not posted
        # a job already sent to ComfyUI must be followed on that card; state.json from before the lanes = the big one
        if rec.get("lane") in comfies:
            job.lane = rec["lane"]
        elif not job.prompt_id:
            job.lane = home_lane(job.kind, job.params.get("model"))
        if job.prompt_id:
            job.started = rec.get("started") or time.time()
        restored.append(job)
    queue.extend(restored)
    if queue:
        log.info("restored %d saved jobs: %s", len(queue), ", ".join(f"#{j.id}" for j in queue))
    save_state()


def videos_today(user_id):
    # the server clock is UTC; the day resets at midnight in limits.timezone (log times are server-local)
    today = datetime.datetime.now(TZ).date()
    n = sum(1 for j in queue + active() + preparing if j.kind == "video" and j.user.id == user_id)
    return n + sum(1 for r in logged_jobs() if r["kind"] == "video" and r["user_id"] == user_id
                   and r["outcome"] in ("done", "partial", "oversized")
                   and datetime.datetime.fromisoformat(r["time"]).astimezone(TZ).date() == today)


def blocked_word(kind, p):
    """The word that gets this request refused, or None. The config's blocked_words always count; words for children
    and teens only with a sexual prompt or a model that turns sexual on its own, and never in songs."""
    text = p["prompt"] + ("\n" + p["lyrics"] if p.get("lyrics") else "")
    hit = BLOCKED.search(text) if BLOCKED else None
    if not hit and kind != "song":
        lewd = SEXUAL.search(text) or (
            (p.get("lora") or "").startswith(NSFW_VIDEO_LORAS) if kind == "video" else
            p["model"] in NSFW_MODELS or graphs.ALL_MODELS[p["model"]][1] == "anima")
        hit = YOUNG.search(text) if lewd else None
    return hit.group(0) if hit else None


def refusal(interaction, kind):
    """Why this request can't be queued, or None."""
    user, channel = interaction.user, interaction.channel
    if interaction.guild is None:
        if user.id not in ADMIN_IDS | DM_IDS:  # DMs are for the owner and config dm_ids only
            return "I only work in servers, not DMs."
    elif GUILD_IDS and interaction.guild_id not in GUILD_IDS:
        return "I'm not enabled on this server."
    if CFG.get("require_nsfw_channel", False) and not getattr(channel, "is_nsfw", lambda: False)():
        return "I only work in age-restricted channels."
    if paused and user.id not in ADMIN_IDS:
        return "The owner has paused generation for now. Try again later."
    mine = sum(1 for j in queue + active() + preparing if j.user.id == user.id)
    if mine >= LIMITS.get("max_jobs_per_user", 2) and not is_admin(user):
        return f"You already have {mine} jobs waiting. Wait for one to finish, or `/cancel` one."
    if len(queue) + len(preparing) >= LIMITS.get("max_queue", 15):
        return "The queue is full right now. Try again in a bit."
    if kind == "video" and not is_admin(user):
        users, roles = set(LIMITS.get("video_user_ids", [])), set(LIMITS.get("video_role_ids", []))
        if (users or roles) and user.id not in users and not roles & {r.id for r in getattr(user, "roles", [])}:
            return "Video is limited to a few people on this server."
        cap = LIMITS.get("videos_per_day", 3)
        if videos_today(user.id) >= cap:
            return f"You've used your {cap} videos for today."
    return None


def queue_text(job):
    # only what waits for the same card counts: a video doesn't hold up a picture on the other card
    lane = lane_of(job)
    ahead = ([running[lane]] if running.get(lane) else []) + [j for j in queue[:queue.index(job)] if lane_of(j) == lane]
    when = f"{len(ahead)} ahead" if ahead else "next up"
    if paused:
        when += ", queue paused"
    elif ahead and (seconds := ready_in(job, ahead)):
        when += f", ready around <t:{int(time.time() + seconds)}:t>"  # Discord shows it in the reader's own time
    return f"⏳ **#{job.id}** {job.user.mention} · {safe(clip(job.params['prompt'], 120))}\n-# {describe(job)} · queued, {when}"


async def discord_call(what, call, delays=None):
    """await call() (a function that starts one Discord request), trying again while the network is down or Discord
    has a server error. -> (result, None), or (None, why) once it gives up. Never raises for a network or Discord
    error, so a drop can't take the job or the worker with it. A request Discord refuses (4xx) isn't retried."""
    delays = RETRY_DELAYS if delays is None else delays
    for i in range(len(delays) + 1):
        try:
            return await call(), None
        except discord.HTTPException as e:
            if e.status < 500 and e.status != 429:
                return None, f"Discord refused it ({e.status}: {e.text or e})"
            error = e
        except NET_ERRORS as e:
            error = e
        if i < len(delays):
            log.warning("couldn't %s (%s: %s); trying again in %d s", what, type(error).__name__, error, delays[i])
            await asyncio.sleep(delays[i])
    log.error("gave up trying to %s (%s: %s)", what, type(error).__name__, error)
    return None, f"{type(error).__name__}: {error}"


async def set_status(job, text, force=False, **changes):
    """Update the job's status message (changes: more fields to edit, like view). Cosmetic: it never raises, whatever
    Discord or the network does."""
    if text == job.status_text or not job.status:
        return
    now = time.monotonic()
    if not force and now - job.last_edit < 3:
        return  # Discord rate-limits edits; the next update brings it up to date
    job.status_text, job.last_edit = text, now
    try:
        # bounded: this runs inside ComfyUI's progress loop, and with the network down a try can hang on DNS
        await asyncio.wait_for(job.status.edit(content=text, allowed_mentions=NO_PINGS, **changes), 10)
    except (discord.HTTPException, *NET_ERRORS) as e:
        log.debug("status edit of #%s failed: %s", job.id, e)
        job.status_text = ""       # it isn't showing, so let a later update through,
        job.last_edit = now + 27   # but not for 30 s: don't stall the progress loop on every step


async def refresh_queue():
    for job in list(queue):
        if job not in queue or not job.ready:
            continue
        try:
            await set_status(job, queue_text(job), force=True)
        except Exception:
            # one bad job (e.g. a model removed since it was saved) mustn't stop the worker; run_job fails it
            log.exception("couldn't update the status of #%s", job.id)


_refresh_task = None
_refresh_pending = False


def request_refresh():
    global _refresh_task, _refresh_pending
    _refresh_pending = True

    async def refresh():
        global _refresh_pending
        while _refresh_pending:
            _refresh_pending = False
            await refresh_queue()

    if _refresh_task is None or _refresh_task.done():
        _refresh_task = asyncio.create_task(refresh())


def message_pages(text, limit=2000):
    """Prefer paragraphs, then lines, then a hard split. Count UTF-16 units conservatively."""
    while text:
        size = 0
        for i, char in enumerate(text):
            size += 1 + (ord(char) > 0xffff)
            if size > limit:
                break
        else:
            if text.strip():
                yield text
            return
        cut = text.rfind("\n\n", 0, i)
        if cut <= 0:
            cut = text.rfind("\n", 0, i)
        if cut <= 0:
            cut = i
        if text[:cut].strip():
            yield text[:cut]
        text = text[cut:].lstrip("\n")


async def private_pages(interaction, text):
    for i, page in enumerate(message_pages(text)):
        send = interaction.followup.send if i else interaction.response.send_message
        await send(page, ephemeral=True, allowed_mentions=NO_PINGS)


async def answer(interaction, text):
    """Private reply, also after the interaction was deferred (commands that read attachments)."""
    if interaction.response.is_done():
        await interaction.followup.send(text, ephemeral=True)
    else:
        await interaction.response.send_message(text, ephemeral=True)


async def submit(interaction, kind, params, uploads=(), ack=""):
    """Save the accepted job, acknowledge privately, then publish status and release it to the worker."""
    global next_id
    reason = refusal(interaction, kind)
    if reason:
        return await answer(interaction, reason)
    word = blocked_word(kind, params)
    if word:
        log_job(Job(0, interaction.user, interaction.channel, kind, params, 0), "blocked", reason=word)
        return await answer(interaction, f"I can't run that one because of \"{clip(word, 40)}\": nothing sexual with "
                                         "anyone underage, and some models turn sexual on their own. If that's not "
                                         "what you meant, reword it or pick another model.")
    if params.get("seed") is None:
        params["seed"] = random.randrange(2 ** 32)
    if params.get("quality") in graphs.OWNER_QUALITIES and interaction.user.id not in ADMIN_IDS:
        # Again / the menus under an owner's 8 or 16 MP result, pressed by someone else
        params["quality"] = "hires"
        ack += "\n-# 8 and 16 MP are for the owner only, so this one runs at hi-res (4 MP)."
    if kind == "video" and params.get("seconds") == graphs.LONG_SECONDS and interaction.user.id not in ADMIN_IDS:
        # Again under an owner's 20 s video, pressed by someone else
        params["seconds"] = 10
        ack += f"\n-# {graphs.LONG_SECONDS} s videos are for the owner only, so this one is 10 s."
    guild = interaction.guild
    job = Job(next_id, interaction.user, interaction.channel, kind, params,
              guild.filesize_limit if guild else 10 * 1024 * 1024, list(uploads),
              lane=home_lane(kind, params.get("model")))
    next_id += 1
    preparing.append(job)
    try:
        if job.uploads:
            await asyncio.to_thread(persist_uploads, job)
        job.ready = False
        queue.append(job)
        try:
            save_state()
        except Exception:
            queue.remove(job)
            raise
    finally:
        preparing.remove(job)

    # Admission is durable. A lost Discord response must not undo an accepted job.
    try:
        try:
            await asyncio.wait_for(answer(interaction, f"Queued as **#{job.id}**. I'll post the result here and ping you.{ack}"), 10)
        except (discord.HTTPException, *NET_ERRORS):
            log.warning("acknowledgement failed for saved job #%s", job.id)
        if job.cancelled:
            return
        job.status_text = queue_text(job)
        job.status = await asyncio.wait_for(interaction.channel.send(
            job.status_text, view=discord.ui.View(timeout=None).add_item(CancelJob(job.id)), allowed_mentions=NO_PINGS), 10)
        if job.cancelled:
            await delete_status(job)
    except (discord.HTTPException, *NET_ERRORS):
        log.warning("couldn't post a status message in channel %s", getattr(interaction.channel, "id", None))
    finally:
        job.ready = True
        wake.set()
        save_state()


# --- worker -----------------------------------------------------------------------------------------------------

async def gpu_busy(lane):
    """True while an LLM has the card: its tmux session exists (also while it is still loading) or a configured URL
    answers. gpu_busy_urls are for the big card (start-llm.sh runs there), small_gpu_busy_urls for the small one."""
    if os.name == "posix" and lane == "big":
        proc = await asyncio.create_subprocess_exec(
            "tmux", "list-sessions", "-F", "#{session_name}",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            sessions, _ = await asyncio.wait_for(proc.communicate(), 3)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return True
        if {b"llm", b"benchllm"}.intersection(sessions.splitlines()):
            return True
    s = await comfies[lane].session()
    for url in COMFY_CFG.get("gpu_busy_urls" if lane == "big" else "small_gpu_busy_urls", []):
        try:
            async with s.get(url, timeout=aiohttp.ClientTimeout(total=2)) as r:
                return True  # even 503 can mean the model is still loading
        except aiohttp.ClientConnectorError as exc:
            if not isinstance(exc.os_error, ConnectionRefusedError):
                return True
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return True
    return False


async def start_comfy(lane):
    script = os.path.expanduser(START_SCRIPTS.get(lane, ""))
    if not script or not os.path.exists(script):
        return False
    log.info("starting the %s ComfyUI with %s", lane, script)
    # the bot's private umask must not reach ComfyUI's files, nor the tmux server if this is what starts it
    proc = await asyncio.create_subprocess_exec("bash", script, umask=0o022, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), 240)
        log.info("start script: %s", out.decode(errors="replace").strip()[-500:])
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
    return await comfies[lane].up()


async def wait_for_gpu(job):
    """Hold the job until its card is free and its ComfyUI answers. False if it can't run here: failed, cancelled,
    or (small card down) handed back to the queue for the big card."""
    global small_down_until
    lane = job.lane
    c = comfies[lane]
    waiting_since = time.monotonic()
    while not job.cancelled:
        if not await gpu_busy(lane):
            if await c.up():
                return True
            await set_status(job, f"🔌 **#{job.id}** {job.user.mention} · starting the image server…", force=True)
            t = time.monotonic()
            started = await start_comfy(lane)
            job.timing["comfy_start"] = round(time.monotonic() - t, 1)
            if job.cancelled:
                return False
            if started:
                return True
            if await gpu_busy(lane):
                continue
            if lane == "small":
                # the big card ran everything before the second one went in: send this job and the next ones
                # there for a while instead of failing them
                log.error("the small card's ComfyUI is down and could not be started; using the big card for %d min",
                          SMALL_DOWN_SECONDS // 60)
                small_down_until = time.monotonic() + SMALL_DOWN_SECONDS
                running[lane] = None
                queue.insert(0, job)
                save_state()
                request_refresh()
                wake.set()
                return False
            await fail(job, "the image server is offline and didn't start. Try again later.")
            log.error("ComfyUI is down and could not be started")
            return False
        if time.monotonic() - waiting_since > LIMITS.get("max_gpu_wait_minutes", 60) * 60:
            await fail(job, "the GPU stayed busy with something else for too long")
            return False
        await set_status(job, f"⏸️ **#{job.id}** {job.user.mention} · {safe(clip(job.params['prompt'], 120))}\n"
                              f"-# {describe(job)} · waiting: the GPU is busy with something else", force=True)
        for _ in range(30):
            if job.cancelled:
                return False
            await asyncio.sleep(1)
    return False


def running_text(job, progress=""):
    elapsed = int(time.time() - job.started)
    usual = int(job.expected or 0)
    of = f" of about {usual // 60}:{usual % 60:02d}" if usual > elapsed else ""
    icon = "🎵" if job.kind == "song" else "🎨"
    return (f"{icon} **#{job.id}** {job.user.mention} · {safe(clip(job.params['prompt'], 120))}\n"
            f"-# {describe(job)} · {job.phase}{progress} · {elapsed // 60}:{elapsed % 60:02d}{of}")


class Stalled(Exception):
    pass


async def watch_stall(job, run):
    """await run (a Comfy.run call), but raise Stalled once the job made no progress for STALL_SECONDS while its card
    was at 0 % all that time. A card nvidia-smi can't read counts as busy, so this never acts on a guess."""
    task = asyncio.ensure_future(run)
    idle_since, job.progress_at = None, time.monotonic()
    try:
        while not (await asyncio.wait({task}, timeout=STALL_POLL))[0]:
            now = time.monotonic()
            if now - job.progress_at < 2 * STALL_POLL:
                idle_since = None
                continue
            util = (await gpu_rows()).get(job.lane, {}).get("utilization.gpu")
            if util != "0":
                idle_since = None
            elif idle_since is None:
                idle_since = now
            elif now - idle_since >= STALL_SECONDS and not task.done():
                raise Stalled
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def recover_stall(job):
    """ComfyUI hangs: restart it and run the job again, once."""
    again = "stalled" in job.timing
    log.error("#%s: ComfyUI on the %s card hangs (no progress, GPU at 0 %%); restarting it", job.id, job.lane)
    job.prompt_id = job.client_id = None  # gone with that ComfyUI; a bot restart now would simply queue the job again
    save_state()
    await set_status(job, f"🔌 **#{job.id}** {job.user.mention} · the image server hung, restarting it…", force=True)
    started = await start_comfy(job.lane)
    if job.cancelled:
        return await cancelled(job)
    if again or not started:
        return await fail(job, "the image server hung" + (" twice" if again else " and didn't restart"))
    job.timing["stalled"] = round(time.time() - job.started, 1)
    job.phase = "starting"
    await run_job(job)


async def run_job(job):
    comfy = comfies[job.lane]
    # a job restored with a prompt id was already sent to ComfyUI by the previous bot process: wait for that one
    resume = (job.prompt_id, job.client_id) if job.prompt_id else None
    if resume:
        job.phase = "picked up again after a bot restart"
    else:
        if not await wait_for_gpu(job):
            if job.cancelled and running.get(job.lane) is job:
                await cancelled(job)
            return
        job.started = time.time()
    job.expected = usual_seconds(job)
    await set_status(job, running_text(job), force=True)

    async def on_submitting(pid, cid):
        if job.cancelled:
            raise Interrupted("cancelled")
        job.prompt_id, job.client_id = pid, cid
        save_state()

    async def on_queued(pid, cid):
        job.prompt_id, job.client_id = pid, cid
        save_state()
        if job.cancelled:
            await comfy.cancel(pid)

    async def on_progress(node, value, mx):
        job.progress_at = time.monotonic()
        if job.kind == "song" and node == "sampler":
            job.phase = "rendering audio"
        elif job.kind == "song" and node == "decode":
            job.phase = "decoding audio"
        elif job.kind == "song" and node == "abc" and job.params.get("cover"):
            job.phase = "transcribing cover audio"
        else:
            job.phase = PHASES.get(node, "reading references" if str(node).startswith("ref") else job.phase)
        await set_status(job, running_text(job, f" {value}/{mx}" if value is not None else ""))

    note = None
    job.comfy_timing = Timing()
    if resume:
        job.timing["resumed"] = True  # ComfyUI's timings then only cover the part after the restart
    try:
        t = time.monotonic()
        for key, name, payload in ([] if resume else job.uploads):
            if job.cancelled:
                raise Interrupted("cancelled")
            # job number and slot in the name: Discord files are often all called image.png, names are cut to 60
            # characters, and Again reuses the file
            if isinstance(payload, str):
                data = await asyncio.to_thread(lambda p=payload: open(p, "rb").read())
            else:
                data = payload
            stored = await comfy.upload(data, f"{job.id}-{job.request_id}-{key}-{name}")
            m = re.fullmatch(r"(ref|sound)(\d+)", key)
            if m:
                job.params["refs"][int(m[2])]["file" if m[1] == "ref" else "sound"] = stored
            else:
                job.params[key] = stored
        if job.uploads and not resume:
            job.timing["upload"] = round(time.monotonic() - t, 2)
        job.uploads = []
        if job.cancelled and not resume:
            raise Interrupted("cancelled")
        graph = None
        if job.kind == "image":
            if not resume:
                graph, note = graphs.image(job.params, DEFAULTS.get("anima_prefix", ""))
            # every H3 edit picture beyond the third adds ~25 s/picture with Pika (6 pictures 187 s, tested
            # 2026-11-01), ~3x that at 20 steps, more at hi-res
            timeout = TIMEOUTS["image"] + 5 * 60 * max(0, len(job.params.get("refs") or []) - 3)
        elif job.kind == "song":
            if not resume:
                graph, note = graphs.song(job.params)
            timeout = TIMEOUTS["song"]
        else:
            if not resume:
                graph = graphs.video(job.params)
            # references add tokens (a reference video ~3.5x per step)
            timeout = TIMEOUTS["video"][job.params["seconds"]] * (2 if job.params.get("refs") else 1)
        if resume:
            # at least a minute: the bot may have been down past the deadline while ComfyUI worked on it
            timeout = max(60, timeout - max(0, time.time() - job.started))
        files = await watch_stall(job, comfy.run(graph, on_queued, on_progress, timeout, resume,
                                                 timing=job.comfy_timing, on_submitting=on_submitting))
    except Stalled:
        return await recover_stall(job)
    except Interrupted:
        await cancelled(job)
        return
    except ComfyError as e:
        await fail(job, str(e))
        return
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        await fail(job, f"lost the connection to the image server ({type(e).__name__})")
        return
    if job.cancelled:
        await cancelled(job)
        return
    await deliver(job, files, note)


def shrink(data, limit):
    """PNG over the upload limit -> JPEG that fits (hi-res PNGs can pass 10 MB). Transparency goes onto white:
    Qwen 2.1 hides arbitrary colors (often purple) under transparent pixels."""
    img = Image.open(io.BytesIO(data))
    if img.mode in ("RGBA", "LA", "PA"):
        rgba = img.convert("RGBA")
        img = Image.new("RGB", rgba.size, (255, 255, 255))
        img.paste(rgba, mask=rgba.getchannel("A"))
    img = img.convert("RGB")
    for q in (92, 85, 75):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        if buf.tell() <= limit:
            return buf.getvalue()
    return buf.getvalue()


async def deliver(job, files, note):
    seconds = time.time() - job.started
    t = time.monotonic()
    ready, too_big, unavailable = [], [], []  # ready: (file name, bytes) to attach
    for name, data in files:
        original = name
        if not data:
            unavailable.append(name)
            continue
        if len(data) > job.filesize_limit and job.kind == "image":
            # a thread: up to 3 JPEG encodes of a 16 MP picture would hold up the other card's job and Discord
            data = await asyncio.to_thread(shrink, data, job.filesize_limit)
            name = os.path.splitext(name)[0] + ".jpg"
        elif len(data) > job.filesize_limit and name.lower().endswith(".mp4"):
            before = len(data)
            try:
                data = await asyncio.to_thread(media.shrink_video, data, job.filesize_limit)
                log.info("#%s: re-encoded %s from %.1f to %.1f MB to fit Discord", job.id, name,
                         before / 2 ** 20, len(data) / 2 ** 20)
            except (av.FFmpegError, TypeError, ValueError, ZeroDivisionError) as e:
                log.error("#%s: couldn't shrink %s: %s", job.id, name, e)
        elif len(data) > job.filesize_limit and job.kind == "song":
            before = len(data)
            try:
                data = await asyncio.to_thread(media.shrink_audio, data, job.filesize_limit)
                name = os.path.splitext(name)[0] + ".mp3"
                log.info("#%s: re-encoded %s from %.1f to %.1f MB to fit Discord", job.id, name,
                         before / 2 ** 20, len(data) / 2 ** 20)
            except (av.FFmpegError, TypeError, ValueError, ZeroDivisionError) as e:
                log.error("#%s: couldn't shrink %s: %s", job.id, name, e)
        if len(data) > job.filesize_limit:
            too_big.append(original)
            continue
        ready.append((os.path.basename(name), data))
    head = f"{job.user.mention} · "
    tail = f"\n-# {describe(job)} · {seconds:.0f} s · #{job.id}"
    if note:
        tail += f"\n-# Note: {note}."
    if too_big:
        tail += f"\n-# Too big for Discord, kept on the server: {', '.join(too_big)}."
    if unavailable:
        tail += f"\n-# Couldn't retrieve from the image server: {', '.join(unavailable)}."
    prompt = safe(job.params["prompt"])
    def units(s):
        return len(s.encode("utf-16-le")) // 2

    def shorten(s, limit):
        if units(s) <= limit:
            return s
        if limit <= 0:
            return ""
        return s.encode("utf-16-le")[:2 * (limit - 1)].decode("utf-16-le", "ignore").rstrip("\\") + "…"

    tail = shorten(tail, 2000 - units(head))
    prompt = shorten(prompt, 2000 - units(head + tail))
    text = head + prompt + tail
    pings = discord.AllowedMentions(users=[job.user])

    def post():
        # new File objects on every try: discord.py closes them when a send fails. The same nonce on every try: if
        # Discord took the post but the reply got lost, it returns that message instead of posting it twice
        return job.channel.send(text, files=[discord.File(io.BytesIO(d), filename=n) for n, d in ready],
                                view=result_view(job, has_media=bool(ready)) if ready or too_big else None, allowed_mentions=pings,
                                nonce=job.request_id[:24] + "r")

    # the picture or clip is finished and on disk, so a Wi-Fi drop right now mustn't lose it: keep trying
    if job.cancelled:
        await cancelled(job)
        return
    job.finalizing = True
    posted, error = await discord_call(f"post the result of #{job.id}", post)
    if posted is None:
        log.error("couldn't post the result of #%s: %s", job.id, error)
        kept = ", ".join(n for n, data in files if data) or "the output"
        await discord_call(f"tell the user #{job.id} wasn't posted", lambda: job.channel.send(
            f"⚠️ {job.user.mention} · #{job.id} finished, but I couldn't post it ({safe(clip(error, 300))}). "
            f"It's kept on the server as {safe(kept)}.", allowed_mentions=pings, nonce=job.request_id[:24] + "u"),
            delays=(5, 15))
    job.timing["attachments"] = {"generated": len(files), "delivered": len(ready) if posted else 0,
                                  "oversized": len(too_big), "unavailable": len(unavailable)}
    job.timing["deliver"] = round(time.monotonic() - t, 1)  # shrinking + posting (+ retries while offline)
    outcome = "done" if posted is not None else "undelivered"
    if posted is not None and unavailable:
        outcome = "partial" if ready else "undelivered"
        error = "Could not retrieve: " + ", ".join(unavailable)
        if too_big:
            error += ". Too large for Discord: " + ", ".join(too_big)
    elif posted is not None and too_big:
        outcome = "partial" if ready else "oversized"
        error = "Too large for Discord: " + ", ".join(too_big)
    # Commit the outcome before cosmetic Discord cleanup, which can retry for many seconds.
    log_job(job, outcome, seconds, error)
    await delete_status(job)


async def delete_status(job):
    if job.status:
        await discord_call(f"delete the status message of #{job.id}", job.status.delete, delays=(5, 20))
        job.status = None


def keep_uploads(job):
    """Move the attachments ComfyUI never got to FAILED, so Retry still has them. -> their entries for the job log."""
    kept = []
    try:
        os.makedirs(FAILED, exist_ok=True)
        for name in os.listdir(FAILED):
            old = os.path.join(FAILED, name)
            if time.time() - os.path.getmtime(old) > FAILED_KEEP_SECONDS:
                os.remove(old)
        for key, name, path in job.uploads:
            new = os.path.join(FAILED, os.path.basename(path))
            os.replace(path, new)
            os.utime(new)
            kept.append({"key": key, "name": name, "path": new})
    except (OSError, TypeError) as e:
        log.warning("couldn't keep the attachments of #%s: %s", job.id, e)
        kept += [{"key": key, "name": name, "path": ""} for key, name, _ in job.uploads[len(kept):]]
    job.uploads = []
    return kept


async def fail(job, reason):
    job.finalizing = True
    log.warning("job #%s failed: %s", job.id, reason)
    # log first: telling Discord can fail too, and the failure used to go unrecorded then (job #163)
    log_job(job, "failed", time.time() - job.started if job.started else None, reason,
            **({"uploads": keep_uploads(job)} if job.uploads else {}))
    await discord_call(f"post the failure of #{job.id}", lambda: job.channel.send(
        f"❌ {job.user.mention} · #{job.id} failed: {safe(clip(reason, 1500))}",
        view=discord.ui.View(timeout=None).add_item(Retry(job.id)), nonce=job.request_id[:24] + "f",
        allowed_mentions=discord.AllowedMentions(users=[job.user])), delays=(5, 15, 30))
    await delete_status(job)


async def cancelled(job):
    job.finalizing = True
    log_job(job, "cancelled")
    await set_status(job, f"🚫 **#{job.id}** · {safe(clip(job.params['prompt'], 120))}\n-# cancelled", force=True, view=None)


def note_neighbours(job, lane):
    """For the job log: what ran on this card before (a model switch costs 20-40 s) and how long it sat idle, and
    whether the other card was busy at the start (both cards share the CPU, RAM and disk)."""
    prev = lane_last.get(lane)
    if prev:
        job.timing["after"] = prev["job"]
        job.timing["after_model"] = prev["model"] if prev["kind"] == "image" else prev["kind"]
        job.timing["idle"] = round(max(0.0, time.time() - prev["ended"]), 1)
    other = [j for other_lane, j in running.items() if j and other_lane != lane]
    job.timing["other_busy"] = bool(other)


def can_steal(job):
    """True if an idle 32 GB card may run this queued 16 GB-card job: only short fast jobs (<= 2 edit refs) so a
    newly-arrived video never waits behind a multi-minute hi-res edit."""
    return (job.ready and job.kind == "image" and not job.prompt_id and lane_of(job) == "small"
            and job.params.get("quality") == "fast"
            and not graphs.moss_full(job.params, [k for k, _, _ in job.uploads])  # 28 steps, ~1 min
            and len(job.params.get("refs") or []) <= 2
            and job.params.get("model") not in graphs.NO_AUTO_MODELS)


def steal_candidate(now=None):
    if paused or "small" not in comfies or not COMFY_CFG.get("steal_small_jobs", True):
        return None
    if running.get("big") or not running.get("small") or any(lane_of(j) == "big" for j in queue):
        return None
    now = time.time() if now is None else now
    return next((j for j in queue if can_steal(j) and now - j.created >= STEAL_WAIT_SECONDS), None)


def next_job(lane):
    job = next((j for j in queue if lane_of(j) == lane), None)
    return job if job and job.ready and (not paused or job.prompt_id) else None


async def worker(lane):
    """Run the queue's jobs for one card, oldest first. One of these per lane."""
    while True:
        # nothing in here may end the loop (2026-10-31: a Wi-Fi DNS drop raised out of it and killed the worker
        # silently; the bot stayed online but ran nothing). worker_done() is the backstop if something still does.
        # Each worker clears only its own event before checking the queue and probing the GPU.
        job = None
        try:
            while True:
                wake.events[lane].clear()
                job = next_job(lane)
                if job is not None:
                    break
                if lane == "big":
                    cand = steal_candidate()
                    if cand is not None and not await gpu_busy("big") and await comfies["big"].up():
                        # re-check after the async probes in case a video arrived or the small card finished
                        job = next_job("big") or steal_candidate()
                        if job is not None:
                            if lane_of(job) == "small":
                                job.timing["stolen"] = True
                            break
                # wake sooner when a burst of small jobs is ageing toward STEAL_WAIT_SECONDS
                wait_s = 60
                if lane == "big" and not paused and "small" in comfies and running.get("small") \
                        and COMFY_CFG.get("steal_small_jobs", True):
                    ages = [STEAL_WAIT_SECONDS - (time.time() - j.created) for j in queue if can_steal(j)]
                    if ages:
                        wait_s = max(0.5, min(60.0, max(0.0, min(ages)) + 0.1))
                try:
                    await asyncio.wait_for(wake.events[lane].wait(), wait_s)
                except asyncio.TimeoutError:
                    pass
            queue.remove(job)
            job.lane = lane  # the card it runs on, also when the big one stands in for the small one
            note_neighbours(job, lane)
            running[lane] = job
            save_state()
            request_refresh()
            await run_job(job)
        except Exception:
            log.exception("job #%s crashed", job.id if job else "?")
            if job:
                try:
                    await fail(job, "something went wrong in the bot")
                except Exception:
                    log.exception("couldn't report the crash of #%s", job.id)
            else:
                await asyncio.sleep(5)  # failed before taking a job: don't spin
        finally:
            owned = running.get(lane) is job
            running[lane] = None
            if owned and job and job.started:
                lane_last[lane] = {"job": job.id, "kind": job.kind, "model": job.params.get("model"),
                                   "ended": time.time()}
            try:
                save_state()
            except Exception:
                log.exception("couldn't save the queue")


def worker_done(task):
    """The worker only returns if something got past its own error handling. A bot that is online but runs nothing
    is worse than a restart, so exit: systemd starts the bot again (Restart=on-failure) and the queue is restored."""
    if task.cancelled():
        return  # normal shutdown
    log.critical("the worker stopped (%r); exiting so the service restarts", task.exception())
    os._exit(1)


# --- Discord ----------------------------------------------------------------------------------------------------

class Again(discord.ui.DynamicItem[discord.ui.Button], template=r"again:(?P<job>\d+)"):
    """Re-run the same request with a new seed. The button only carries the job number and the request is looked
    up in jobs.jsonl, so it keeps working after a restart."""

    def __init__(self, job_id):
        super().__init__(discord.ui.Button(label="Again", emoji="🔁", style=discord.ButtonStyle.secondary,
                                           custom_id=f"again:{job_id}"))
        self.job_id = job_id

    @classmethod
    async def from_custom_id(cls, interaction, item, match):
        return cls(int(match["job"]))

    async def callback(self, interaction):
        await rerun(interaction, self.job_id)


class Retry(discord.ui.DynamicItem[discord.ui.Button], template=r"retry:(?P<job>\d+)"):
    """Button under a failure notice: the same request with the same seed and pictures."""

    def __init__(self, job_id):
        super().__init__(discord.ui.Button(label="Retry", emoji="🔁", style=discord.ButtonStyle.secondary,
                                           custom_id=f"retry:{job_id}"))
        self.job_id = job_id

    @classmethod
    async def from_custom_id(cls, interaction, item, match):
        return cls(int(match["job"]))

    async def callback(self, interaction):
        await rerun(interaction, self.job_id, failed=True)


class CancelJob(discord.ui.DynamicItem[discord.ui.Button], template=r"cancel:(?P<job>\d+)"):
    """Button under a job's status message: /cancel for that job."""

    def __init__(self, job_id):
        super().__init__(discord.ui.Button(label="Cancel", style=discord.ButtonStyle.secondary,
                                           custom_id=f"cancel:{job_id}"))
        self.job_id = job_id

    @classmethod
    async def from_custom_id(cls, interaction, item, match):
        return cls(int(match["job"]))

    async def callback(self, interaction):
        await cancel_job(interaction, self.job_id)


class TryModel(discord.ui.DynamicItem[discord.ui.Select], template=r"model:(?P<job>\d+)"):
    """Dropdown under an image result: the same request on another model. Also shows people that /imagine has a
    model option, which Discord hides under "+N optional"."""

    def __init__(self, job_id, current=None, models=graphs.MODELS):
        label = graphs.ALL_MODELS[current][0] if current in graphs.ALL_MODELS else None
        super().__init__(discord.ui.Select(
            custom_id=f"model:{job_id}", row=1, placeholder=f"🎨 {label} · try another model" if label
            else "🎨 Try another model", options=[discord.SelectOption(label=lbl, value=k)
                                                 for k, (lbl, _, _) in models.items() if k != current]))
        self.job_id = job_id

    @classmethod
    async def from_custom_id(cls, interaction, item, match):
        return cls(int(match["job"]), models=models_for(interaction.channel))

    async def callback(self, interaction):
        await rerun(interaction, self.job_id, model=self.item.values[0])


class TryShape(discord.ui.DynamicItem[discord.ui.Select], template=r"shape:(?P<job>\d+)"):
    """Dropdown under an image result: the same request in another shape."""

    def __init__(self, job_id, current=None):
        super().__init__(discord.ui.Select(
            custom_id=f"shape:{job_id}", row=2,
            placeholder=f"📐 {current} · try another shape" if current else "📐 Try another shape",
            options=[discord.SelectOption(label=f"{k} ({w}x{h})", value=k)
                     for k, (w, h) in graphs.SHAPES.items() if k != current]))
        self.job_id = job_id

    @classmethod
    async def from_custom_id(cls, interaction, item, match):
        return cls(int(match["job"]))

    async def callback(self, interaction):
        await rerun(interaction, self.job_id, shape=self.item.values[0])


class EditThis(discord.ui.DynamicItem[discord.ui.Button], template=r"edit:(?P<job>\d+)"):
    """Button under an image result: asks for an edit prompt and (optionally) a model, then edits that picture (no
    model = the /edit default, base Qwen 2.1; so edits chain). The picture is read back from the result post itself,
    so this works after a restart too."""

    def __init__(self, job_id):
        super().__init__(discord.ui.Button(label="Edit this", emoji="✏️", style=discord.ButtonStyle.secondary,
                                           custom_id=f"edit:{job_id}"))
        self.job_id = job_id

    @classmethod
    async def from_custom_id(cls, interaction, item, match):
        return cls(int(match["job"]))

    async def callback(self, interaction):
        pic = next((a for a in interaction.message.attachments
                    if (a.content_type or mimetypes.guess_type(a.filename)[0] or "").startswith("image/")), None)
        if not pic:
            return await interaction.response.send_message("That post has no picture left to edit.", ephemeral=True)
        await interaction.response.send_modal(EditModal(pic))


def edit_model_option(key, text):
    """One /edit model as a dropdown entry: the name as the label, the bracketed hint as the description."""
    name, _, hint = text.partition(" (")
    return discord.SelectOption(label=name[:100], value=key, description=hint.rstrip(")")[:100] or None)


class EditModal(discord.ui.Modal, title="Edit this picture"):
    prompt = discord.ui.TextInput(label="What to change (and what to keep)", style=discord.TextStyle.paragraph,
                                  max_length=4000, placeholder="Make it a snowy night. Keep the people and the "
                                                               "camera angle.")
    # same list as /edit's model option; left empty = the /edit default (base Qwen, redqw21 for background removal)
    model = discord.ui.Label(
        text="Model (optional)", description="Empty = base Qwen 2.1 (redqw21 for \"remove the background\")",
        component=discord.ui.Select(placeholder="Automatic (base Qwen 2.1)", required=False, min_values=0,
                                    options=[edit_model_option(k, v) for k, v in graphs.EDIT_MODELS.items()]))

    def __init__(self, picture):
        super().__init__()
        self.picture = picture

    async def on_submit(self, interaction):
        picked = self.model.component.values
        await submit_edit(interaction, self.prompt.value, [self.picture], "fast", None, picked[0] if picked else None)


def result_view(job, *, has_media=True):
    view = discord.ui.View(timeout=None).add_item(Again(job.id))
    if job.kind == "image":
        if has_media:
            view.add_item(EditThis(job.id))
        if not job.params.get("refs"):  # an edit is tied to its pictures, so no model/shape menus
            view.add_item(TryModel(job.id, job.params["model"], models_for(job.channel)))
            view.add_item(TryShape(job.id, job.params["shape"]))
    return view


async def rerun(interaction, job_id, failed=False, **changes):
    """Queue a logged request again with a new seed and the given changes (Again and the dropdowns), or a failed one
    as it was (Retry)."""
    # job numbers restarted at 1 before state.json existed, so a number can be in the log twice: take the record
    # logged in this channel closest to when the result was posted
    posted = interaction.message.created_at if interaction.message else datetime.datetime.now().astimezone()
    recs = [r for r in logged_jobs() if r["job"] == job_id and r["outcome"] in (("failed",) if failed else ("done", "partial", "oversized"))
            and r.get("channel_id") in (None, interaction.channel_id)]
    rec = min(recs, default=None, key=lambda r: abs(
        (datetime.datetime.fromisoformat(r["time"]).astimezone() - posted).total_seconds()))
    if not rec:
        return await interaction.response.send_message("I can't find that request any more.", ephemeral=True)
    # a copy: running the job writes file names into params["refs"], and rec is the cached log record
    params = {**copy.deepcopy(rec["params"]), **({} if failed else {"seed": None}), **changes}
    if rec["kind"] == "image" and params.get("model") not in models_for(interaction.channel):
        return await interaction.response.send_message(
            "That model isn't in the bot any more. Pick another one with `/imagine`.", ephemeral=True)
    uploads = []
    try:
        for u in rec.get("uploads", []):  # pictures of a failed job that never reached ComfyUI
            with open(u["path"], "rb") as f:
                uploads.append((u["key"], u["name"], f.read()))
    except OSError:
        return await interaction.response.send_message(
            "I don't have that request's files any more. Send it again with the command.", ephemeral=True)
    await submit(interaction, rec["kind"], params, uploads)


class Tree(app_commands.CommandTree):
    async def interaction_check(self, interaction):
        """In DMs only the owner and dm_ids get anything (/queue, /help too); in servers each command checks itself."""
        if interaction.guild is None and interaction.user.id not in ADMIN_IDS | DM_IDS:
            if interaction.type == discord.InteractionType.application_command:
                await interaction.response.send_message("I only work in servers, not DMs.", ephemeral=True)
            return False
        return True


class Bot(discord.Client):
    def __init__(self):
        super().__init__(intents=discord.Intents.default(), allowed_mentions=NO_PINGS)
        self.tree = Tree(self)

    async def setup_hook(self):
        self.add_dynamic_items(Again, Retry, CancelJob, TryModel, TryShape, EditThis)
        await restore(self)
        if GUILD_IDS:
            for gid in GUILD_IDS:
                await self.sync_guild(gid)
            # the same commands globally, but only in DMs with the bot, so the owner (and dm_ids) can use it there
            # (others see them in DMs too but get refused); in servers the per-server copies above apply
            self.tree.allowed_contexts = app_commands.AppCommandContext(guild=False, dm_channel=True)
            await self.tree.sync()
        else:
            await self.tree.sync()
        # kept: asyncio only holds a weak reference to tasks
        self.worker_tasks = [asyncio.create_task(worker(lane)) for lane in comfies]
        for task in self.worker_tasks:
            task.add_done_callback(worker_done)
        log.info("workers: %s", ", ".join(f"{lane} ({c.url})" for lane, c in comfies.items()))

    async def sync_guild(self, gid):
        """Register the slash commands in one server. Fails until the bot has been invited there."""
        guild = discord.Object(gid)
        self.tree.copy_global_to(guild=guild)
        self.tree.allowed_contexts = app_commands.AppCommandContext()  # unset; the DM-only global sync sets it
        try:
            await self.tree.sync(guild=guild)
            log.info("commands registered in server %s", gid)
        except discord.Forbidden:
            log.error("can't register commands in server %s: the bot isn't in it yet. Invite it with "
                      "https://discord.com/oauth2/authorize?client_id=%s&scope=bot+applications.commands"
                      "&permissions=274878024704&guild_id=%s", gid, self.application_id, gid)

    async def on_guild_join(self, guild):
        log.info("added to server %s (%s)", guild.name, guild.id)
        if guild.id in GUILD_IDS:
            await self.sync_guild(guild.id)

    async def on_raw_reaction_add(self, payload):
        """A 🗑️ reaction on one of the bot's posts deletes it, if it's from the person the post was for or an admin.
        Who it was for is the first mention in the post (prompts are posted with mentions escaped)."""
        if str(payload.emoji).rstrip("️") != "🗑" or payload.user_id == self.user.id:
            return
        try:
            msg = await self.get_partial_messageable(payload.channel_id).fetch_message(payload.message_id)
        except discord.HTTPException:
            return
        if msg.author.id != self.user.id:
            return
        owner = msg.raw_mentions[0] if msg.raw_mentions else None
        if payload.user_id != owner and payload.user_id not in ADMIN_IDS \
                and not (payload.member and is_admin(payload.member)):
            return
        try:
            await msg.delete()
            log.info("message %s deleted by a 🗑️ from %s", msg.id, payload.user_id)
        except discord.HTTPException as e:
            log.warning("couldn't delete message %s: %s", msg.id, e)

    async def on_ready(self):
        log.info("logged in as %s in %d servers", self.user, len(self.guilds))


bot = Bot()
IMAGE_MAGIC_HELP = "Qwen 2.1 / Anima: fleshes out short prompts first, ~3-4 s (default: on; False = as written)"
SHAPE_CHOICES = [app_commands.Choice(name=f"{k} ({w}x{h})", value=k) for k, (w, h) in graphs.SHAPES.items()]
IMAGE_LORA_CHOICES = [app_commands.Choice(name=v[0], value=k) for k, v in graphs.IMAGINE_LORAS.items()]
EDIT_LORA_CHOICES = [app_commands.Choice(name=v[0], value=k) for k, v in graphs.EDIT_LORAS.items()]


@bot.tree.command(description="Make an image. Optional: model, shape, quality, character or style picture, lora, seed")
@app_commands.describe(prompt="What to draw. Anima models like danbooru tags; Krea 2 and MOSS like plain sentences.",
                       character="A character to draw (looks + outfit); prompt = the scene. 1-2: Anima. 3-6 or with style: "
                                 "MOSS Base",
                       character_fit="Anima only: how to follow the picture (default SnapRef v3: looks + exact outfit)",
                       style="Copy this picture's art style: Anima, H3 or MOSS Base (~1 min; also with character)",
                       style_fit="With style: stronger (default on Anima + MOSS) or lighter. H3: stronger = 12 steps",
                       picture_2="More of the same character (other angle, close-up) or the same style. Needs "
                                 "character/style",
                       picture_3="A third picture of the same character or style",
                       picture_4="A fourth picture (MOSS only)",
                       picture_5="A fifth picture (MOSS only; 5-6 different characters can be iffy)",
                       picture_6="A sixth picture (MOSS only; 5-6 different characters can be iffy)",
                       pictures="With picture_2-6: same character (default) or different ones (Anima 2, MOSS 6)",
                       model="Empty = the loaded one (no wait). Anima: anime/furry. Krea 2, Qwen 2.1: realistic. "
                             "MOSS: text",
                       shape="Image shape (default square)",
                       quality="fast (default), full or hi-res (H3 · Image: 2 MP, hi-res 4 MP)",
                       negative="Things to avoid. Only used at full quality by Anima models, NoctQ and MOSS Base.",
                       rating="Anima models only: how spicy (default safe; safe still often comes out NSFW)",
                       lora="Extra LoRA. Furry: Qwen 2.1. rdbt: MOSS SFT/PornMaster. Realism: Ideogram 4.6. Else skipped",
                       magic_prompt=IMAGE_MAGIC_HELP,
                       seed="Reuse a seed to get the same image again")
# quality is autocomplete (not choices) so the owner's list can carry H3 · Image's 8 / 16 MP
@app_commands.choices(shape=SHAPE_CHOICES,
                      rating=[app_commands.Choice(name=r, value=r) for r in graphs.RATINGS], lora=IMAGE_LORA_CHOICES,
                      character_fit=[app_commands.Choice(name=v[0], value=k) for k, v in graphs.CHARACTER_FITS.items()],
                      pictures=[app_commands.Choice(name=v[0], value=k) for k, v in graphs.PICTURE_LAYOUTS.items()],
                      style_fit=[app_commands.Choice(name=v[0], value=k) for k, v in graphs.STYLE_FITS.items()])
async def imagine(interaction: discord.Interaction, prompt: app_commands.Range[str, 1, 4000],
                  model: str | None = None, shape: str = "square", quality: str = "fast",
                  negative: app_commands.Range[str, 0, 500] = "", rating: str | None = None,
                  character: discord.Attachment | None = None, character_fit: str | None = None,
                  style: discord.Attachment | None = None, style_fit: str | None = None,
                  picture_2: discord.Attachment | None = None,
                  picture_3: discord.Attachment | None = None,
                  picture_4: discord.Attachment | None = None,
                  picture_5: discord.Attachment | None = None,
                  picture_6: discord.Attachment | None = None, pictures: str | None = None,
                  lora: str | None = None, magic_prompt: bool | None = None,
                  seed: app_commands.Range[int, 0, 2 ** 32 - 1] | None = None):
    # model is optional and defaults to whatever is loaded, so people who don't care don't trigger a reload
    # (switching models costs 15-35 s of disk reads, and 45% of jobs used to switch)
    ack = ""
    models = models_for(interaction.channel)
    picked_quality = quality
    quality = pick_quality(interaction.user, quality)
    if quality is None:
        return await answer(interaction, f"I don't know the quality \"{clip(picked_quality, 40)}\". Pick one from the "
                                         "`quality` list.")

    extras = [a for a in (picture_2, picture_3, picture_4, picture_5, picture_6) if a]
    # the Anima models take 3 pictures and 2 different characters at most
    many = len(extras) > 2 or bool(character and pictures == "group" and len(extras) > 1)

    def takes_pictures(m):
        """Can this model use all the attached character / style pictures?"""
        if m in models and many and models[m][1] == "anima":
            return False
        if character:
            return m in models and (graphs.supports_both(m) if style else graphs.supports_character(m))
        if many:
            return m == "mossbase"
        return m in models and models[m][1] == "anima"  # style alone: Anima is the quick one, the others on request

    if model is None and quality in graphs.OWNER_QUALITIES:
        model = "h3image"
        ack = f"\nModel: **{models[model][0]}**, the only one with {quality[:-2]} MP."
    elif model is None:
        model = loaded_model()
        loaded = model in models  # a DM-only model loaded by a DM job isn't offered in the server
        if not loaded:
            model = DEFAULTS.get("model", "animaika")
        if (character or style) and not takes_pictures(model):
            # a character picture needs an Anima or MOSS model: the default one if it fits, else animaika
            # (both pictures, or more than Anima takes: MOSS Base)
            default = DEFAULTS.get("model", "animaika")
            model = default if takes_pictures(default) else "mossbase" if many or (character and style) else "animaika"
            loaded = False
        # Discord hides optional options under "+N optional", so say what there is
        which = ", the one that's loaded" if loaded else ""
        if (character or style) and not loaded and takes_pictures(model):
            which = (" (character + style together needs it)" if character and style
                     else " (the Anima models take 3 pictures or 2 different characters at most)" if many
                     else " (a character picture needs an Anima or MOSS model)" if character
                     else " (fast default for style; pick H3 · Pika for full style transfer)")
        hint = f" ({graphs.IMAGINE_HINTS[model]})" if model in graphs.IMAGINE_HINTS else ""
        ack = (f"\nModel: **{models[model][0]}**{which}{hint}.\n-# Optional: `model`, `shape` "
               "(portrait, landscape, tall, wide), `quality` (full, hi-res), `negative`, `rating`, `character` "
               "(+ `character_fit`) or `style` (+ `picture_2` to `picture_6`), "
               "`lora`, `magic_prompt`, `seed`. The menus under the result switch model or shape too.")
    elif model not in models:
        # the list is autocomplete, so Discord lets people type anything: accept a model's name as well as its key
        model = next((k for k, (label, _, _) in models.items() if model.strip().lower() == label.lower()),
                     None)
        if model is None:
            return await answer(interaction, "I don't know that model. Pick one from the `model` list.")
    if character and style and not graphs.supports_both(model):
        return await answer(interaction, "A `character` picture and a `style` picture only go in the same image with "
                                         "**MOSS · Base**. Pick that model, or leave out one of the two. More pictures "
                                         "of the same character or style go in `picture_2` to `picture_6`.")
    rating = rating or DEFAULTS.get("anima_rating", "safe")
    params = {"prompt": prompt, "model": model, "shape": shape, "quality": quality, "negative": negative,
              "rating": rating, "seed": seed, "lora": lora}
    if magic_prompt is not False:  # on unless turned off (2026-12-16, the user's call); Qwen 2.1 + Anima only
        params["magic_prompt"] = True
    if magic_prompt:  # picked by hand: say so when it can't apply
        why = graphs.image_magic_skip(params, pictures=bool(character or style))
        ack += f"\n-# `magic_prompt` was skipped: {why}." if why else ""
    uploads = []
    main = "character" if character else "style"
    if character or style:
        skipped = graphs.CHARACTER_SKIPPED if character else graphs.STYLE_SKIPPED
        ok_model = graphs.supports_character(model) if character else graphs.supports_style(model)
        if not ok_model:
            ack += f"\n-# {skipped[0].upper()}{skipped[1:]}."
        elif not refusal(interaction, "image"):
            # reading and shrinking the pictures can take longer than the 3 s Discord gives for an answer
            await interaction.response.defer(ephemeral=True, thinking=True)
            h3_style = bool(style and model in graphs.H3_STYLE_MODELS)
            if h3_style and extras:
                ack += "\n-# H3 style transfer uses one style picture, so `picture_2` to `picture_6` were skipped."
                extras = []
            if len(extras) > 2 and models[model][1] == "anima":
                ack += f"\n-# {graphs.ANIMA_PICTURES_MAX[0].upper()}{graphs.ANIMA_PICTURES_MAX[1:]}."
                extras = extras[:2]
            if style and graphs.supports_both(model) and quality != "full":
                # not stored as "full": another model picked in the menu under the result would then run at full too
                ack += "\n-# A style picture on MOSS · Base always runs at `full` (28 steps, ~1 min); fewer steps barely show it."
            # extras fill picture_2 first, whichever of the two options they came in
            both = [("style", style)] if character and style else []
            for key, a in ((main, character or style), *zip(graphs.EXTRA_PICTURES, extras), *both):
                try:
                    _, data = await read_attachment(a, ("image",))
                    png, _ = await asyncio.to_thread(media.image, data)
                except media.MediaError as e:
                    return await answer(interaction, f"The {key} picture {e}" if key in (main, "style") else
                                        f"`{a.filename}` {e}")
                uploads.append((key, file_name(a, ".png"), png))
            if character:
                # an explicit character_fit picks the SnapRef version + mode; empty = the owner's /character_adapter
                if character_fit:
                    params["char_adapter"] = graphs.CHARACTER_FITS[character_fit][1]
                    params["char_mode"] = graphs.CHARACTER_FITS[character_fit][2]
                else:
                    params["char_adapter"] = char_adapter
                    params["char_mode"] = "cs"
                if pictures in ("group", "stitch") and extras:
                    params["ref_layout"] = graphs.PICTURE_LAYOUTS[pictures][1]
                    # side by side: v2a (the clean one in the 2026-12-16 test) unless a character_fit was picked
                    if pictures == "stitch" and not character_fit:
                        params["char_adapter"] = graphs.SNAPREF_STITCH_ADAPTER
                if style:  # MOSS Base only (checked above)
                    params["style_fit"] = graphs.STYLE_FITS[style_fit or "strong"][1]
                if character_fit and models[model][1] in graphs.MOSS_FAMILIES:
                    ack += "\n-# `character_fit` is for the Anima models; MOSS always keeps the looks and outfit."
            elif h3_style:  # H3: stronger = 12 steps, the default stays 6
                if style_fit == "strong":
                    params["style_fit"] = "strong"
            else:  # Anima: stronger by default since 2026-12-16 (stored, so Again keeps it); lighter = SnapRef v3
                params["style_fit"] = graphs.STYLE_FITS[style_fit or "strong"][1]
    elif extras:
        ack += "\n-# `picture_2` to `picture_6` add to a `character` or `style` picture, so they were ignored."
    if style_fit and not style:
        ack += "\n-# `style_fit` only matters with a `style` picture, so it was ignored."
    if pictures in ("group", "stitch") and not (character and extras):
        ack += "\n-# `pictures: different characters` needs a `character` picture plus `picture_2`, so it was ignored."
    if character_fit and not character:
        ack += "\n-# `character_fit` only matters with a `character` picture, so it was ignored."
    await submit(interaction, "image", params, uploads, ack=ack)


@imagine.autocomplete("model")
async def model_autocomplete(interaction: discord.Interaction, current: str):
    loaded, models = loaded_model(), models_for(interaction.channel)
    keys = sorted(models, key=lambda k: (k != loaded, k != DEFAULTS.get("model", "animaika")))
    return [app_commands.Choice(name=clip(" · ".join(filter(None, (models[k][0], graphs.IMAGINE_HINTS.get(k),
                                                                    "loaded, no wait" if k == loaded else ""))), 100),
                                value=k)
            for k in keys if current.lower() in f"{k} {models[k][0]}".lower()][:25]


def qualities_for(user, edit=False):
    """The quality list for this person: everyone's, plus H3 · Image's 8 / 16 MP for the owner (config admin_ids)."""
    q = dict(graphs.EDIT_QUALITIES if edit else graphs.QUALITIES)
    if user.id in ADMIN_IDS:
        q.update(graphs.OWNER_QUALITIES)
    return q


def pick_quality(user, quality, edit=False):
    """quality as typed or picked (the option is autocomplete, so it can be any text) -> a key, or None."""
    q = qualities_for(user, edit)
    if quality in q:
        return quality
    # typed without picking from the list: "8", "16", "8 MP", "16mp", "hi-res", "Hires"… all count
    typed = re.sub(r"[\s-]", "", quality.lower())
    if typed.isdigit():
        typed += "mp"
    return next((k for k, v in q.items()
                 if typed in (k, re.sub(r"[\s-]", "", v.split(" (")[0].lower())) or quality.strip().lower() == v.lower()),
                None)


async def quality_autocomplete(interaction: discord.Interaction, current: str, edit=False):
    q = qualities_for(interaction.user, edit)
    return [app_commands.Choice(name=v, value=k) for k, v in q.items() if current.lower() in f"{k} {v}".lower()]


@imagine.autocomplete("quality")
async def imagine_quality_autocomplete(interaction: discord.Interaction, current: str):
    return await quality_autocomplete(interaction, current)


SECONDS_CHOICES = [app_commands.Choice(name="5 seconds", value=5), app_commands.Choice(name="10 seconds", value=10)]
# /video's seconds is autocomplete so the owner (config admin_ids) also sees 20 s; /video_ref keeps the fixed 5/10
LONG_CHOICE = app_commands.Choice(name=f"{graphs.LONG_SECONDS} seconds (owner only, ~11 min; plain text-to-video, "
                                       "pace the prompt, events can end early)", value=graphs.LONG_SECONDS)
VIDEO_SHAPE_CHOICES = [app_commands.Choice(name=f"{k} ({w}x{h})", value=k) for k, (w, h) in graphs.VIDEO_SHAPES.items()]
VIDEO_QUALITY_CHOICES = [app_commands.Choice(name=v, value=k) for k, v in graphs.VIDEO_QUALITIES.items()]
VIDEO_QUALITY_HELP = "With `style` only: normal (6 steps, ~2-3 min) or high (12 steps, ~4 min, keeps brushwork)"
HIGH_NEEDS_STYLE = "\n-# `quality: high` only applies to `style` transfer, so this ran at the normal 6 steps."
VIDEO_LORA_CHOICES = [app_commands.Choice(name=v[0], value=k) for k, v in graphs.VIDEO_LORAS.items()]
MAGIC_HELP = "Rewrites your prompt in H3's own format first, sees your pictures (default: on; False = as written)"
MAGIC_REF_HELP = "Rewrites your prompt first, sees your pictures (default: on; False = as written; not with a video)"


def magic_note(params, asked=True):
    """The Queued line for a skipped magic_prompt; only when it was picked by hand (it's on by default since
    2026-12-12 evening, the user's call, and a default that quietly steps aside needs no note)."""
    why = graphs.magic_skip(params) if asked and params.get("magic_prompt") else None
    return f"\n-# `magic_prompt` was skipped: {why}." if why else ""


VIDEO_LORA_HELP = "Extra LoRA on top of Pika (default: none), or 10Eros-Max (model), a full model instead of Pika"
EROS_NO_STYLE = "\n-# 10Eros-Max doesn't work with `style`, so this runs on Pika."
MAX_MB = {"image": 20, "video": 100, "audio": 50}
REF_SECONDS = 15        # Pika's limit for all reference videos together, and for all reference audio together


async def read_attachment(a, kinds):
    """-> (kind, bytes) of a Discord attachment whose type is one of kinds. Raises media.MediaError."""
    kind = (a.content_type or mimetypes.guess_type(a.filename)[0] or "").split("/")[0]
    if kind not in kinds:
        names = {"image": "a picture", "video": "a video", "audio": "a sound"}
        raise media.MediaError("has to be " + " or ".join(names[k] for k in kinds) + ".")
    if a.size > MAX_MB[kind] * 2 ** 20:
        raise media.MediaError(f"is bigger than {MAX_MB[kind]} MB.")
    try:
        return kind, await asyncio.wait_for(a.read(), 60)
    except (discord.HTTPException, *NET_ERRORS):
        raise media.MediaError("couldn't be downloaded from Discord. Try again.")


def file_name(a, ext):
    return re.sub(r"[^\w.-]", "_", os.path.splitext(a.filename)[0])[:60] + ext


@bot.tree.command(description="Make a video with sound (a few min). Optional: seconds, shape, start/end, style, quality, lora")
@app_commands.describe(prompt="Describe the scene, the motion and the sound (\"Audio: waves, seagulls\")",
                       seconds="Length (5 s takes ~3 min, 10 s ~7 min)",
                       shape="landscape or portrait (default: landscape, or the start/end/style orientation)",
                       start_image="Optional image to use as the first frame",
                       end_image="Optional image to use as the last frame",
                       style="Style reference picture or short video (copies art style; not with start/end image)",
                       quality=VIDEO_QUALITY_HELP,
                       lora=VIDEO_LORA_HELP,
                       magic_prompt=MAGIC_HELP,
                       seed="Reuse a seed to get the same video again")
@app_commands.choices(shape=VIDEO_SHAPE_CHOICES, quality=VIDEO_QUALITY_CHOICES, lora=VIDEO_LORA_CHOICES)
async def video(interaction: discord.Interaction, prompt: app_commands.Range[str, 1, 4000], seconds: int = 5,
                shape: str | None = None, start_image: discord.Attachment | None = None,
                end_image: discord.Attachment | None = None, style: discord.Attachment | None = None,
                quality: str = "normal", lora: str | None = None, magic_prompt: bool | None = None,
                seed: app_commands.Range[int, 0, 2 ** 32 - 1] | None = None):
    allowed = [c.value for c in seconds_choices(interaction.user)]
    if seconds not in allowed:
        return await answer(interaction, f"`seconds` can be {', '.join(map(str, allowed))}.")
    if seconds == graphs.LONG_SECONDS and (style or start_image or end_image):
        return await answer(interaction, f"{graphs.LONG_SECONDS} s videos are text-to-video only for now: drop the "
                                         "start/end image or style, or pick 5 or 10 seconds.")
    if style and (start_image or end_image):
        return await answer(interaction, "A `style` reference uses Reference-to-Video mode and can't be combined "
                                         "with `start_image` / `end_image` — pick one.")
    params = {"prompt": prompt, "seconds": seconds, "shape": shape, "quality": quality, "lora": lora, "seed": seed}
    uploads, orientation, ack = [], None, ""
    if magic_prompt is not False:  # on unless turned off
        params["magic_prompt"] = True
    if style and not refusal(interaction, "video"):
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            kind, data = await read_attachment(style, ("image", "video"))
            if kind == "image":
                png, (w, h) = await asyncio.to_thread(media.image, data)
                uploads.append(("ref0", file_name(style, ".png"), png))
            else:
                mp4, _, secs, (w, h) = await asyncio.to_thread(
                    media.video, data, graphs.VIDEO_FRAMES[seconds], media.VIDEO_PIXELS)
                if secs > REF_SECONDS + 0.1:
                    return await answer(interaction, f"The style video is {secs:.0f} s; the limit is {REF_SECONDS} s.")
                uploads.append(("ref0", file_name(style, ".mp4"), mp4))
                ack = "\nWith a reference video this takes about 9 min for 5 s (more at high quality)."
        except media.MediaError as e:
            return await answer(interaction, f"The style reference {e}")
        orientation = "portrait" if h > w else "landscape"
        params["refs"] = [{"kind": kind, "slot": 0}]
        params["style"] = True
    elif (start_image or end_image) and not refusal(interaction, "video"):
        # reading and shrinking the images can take longer than the 3 s Discord gives for an answer
        await interaction.response.defer(ephemeral=True, thinking=True)
        for key, what, a in (("first_frame", "start", start_image), ("last_frame", "end", end_image)):
            if not a:
                continue
            try:
                _, data = await read_attachment(a, ("image",))
                png, (w, h) = await asyncio.to_thread(media.image, data)
            except media.MediaError as e:
                return await answer(interaction, f"The {what} image {e}")
            orientation = orientation or ("portrait" if h > w else "landscape")
            uploads.append((key, file_name(a, ".png"), png))
    if quality == "high" and not params.get("style"):
        params["quality"], ack = "normal", ack + HIGH_NEEDS_STYLE
    if lora == "eros" and params.get("style"):
        ack += EROS_NO_STYLE
    ack += magic_note(params, magic_prompt is True)
    params["shape"] = shape or orientation or "landscape"
    await submit(interaction, "video", params, uploads, ack)


def seconds_choices(user):
    return SECONDS_CHOICES + ([LONG_CHOICE] if user.id in ADMIN_IDS else [])


@video.autocomplete("seconds")
async def video_seconds_autocomplete(interaction: discord.Interaction, current: str):
    return [c for c in seconds_choices(interaction.user) if current.lower() in c.name.lower()]


@bot.tree.command(name="video_ref", description="Make a video from reference pictures, videos or sounds (plus optional style transfer)")
# the naming rules and the reference-video catch live in the option descriptions, which Discord shows while typing
@app_commands.describe(prompt="Use the tags, numbered per type in order: <Picture 1>, <Picture 2>…, <Video 1>, <Audio 1>…",
                       ref1="Picture, video or sound. Pictures are <Picture 1>, <Picture 2>… even if a sound comes first",
                       ref2="Another reference. A video is ~3x slower (5 s ≈ 9 min) and its subject can replace your "
                            "pictures",
                       ref3="Another reference. A video's own sound is an <Audio> too, numbered before your sound files",
                       ref4="Another reference. With a video, say what to take from it: \"runs like the dog in <Video 1>\"",
                       ref5="Another reference (up to 1 video and 3 sounds; at most 15 s of video and of sound)",
                       style="Optional style reference picture/video (becomes <Picture 1> or <Video 1>; copies art style)",
                       seconds="Length (references make it slower than /video)",
                       shape="landscape or portrait (default: the first picture or video's orientation)",
                       quality=VIDEO_QUALITY_HELP,
                       lora=VIDEO_LORA_HELP,
                       magic_prompt=MAGIC_REF_HELP,
                       seed="Reuse a seed to get the same video again")
@app_commands.choices(seconds=SECONDS_CHOICES, shape=VIDEO_SHAPE_CHOICES, quality=VIDEO_QUALITY_CHOICES,
                      lora=VIDEO_LORA_CHOICES)
async def video_ref(interaction: discord.Interaction, prompt: app_commands.Range[str, 1, 4000],
                    ref1: discord.Attachment, ref2: discord.Attachment | None = None,
                    ref3: discord.Attachment | None = None, ref4: discord.Attachment | None = None,
                    ref5: discord.Attachment | None = None, style: discord.Attachment | None = None,
                    seconds: int = 5, shape: str | None = None, quality: str = "normal",
                    lora: str | None = None, magic_prompt: bool | None = None,
                    seed: app_commands.Range[int, 0, 2 ** 32 - 1] | None = None):
    params = {"prompt": prompt, "seconds": seconds, "shape": shape, "quality": quality, "lora": lora, "seed": seed,
              "refs": []}
    if magic_prompt is not False:  # on unless turned off
        params["magic_prompt"] = True
    if refusal(interaction, "video"):
        return await submit(interaction, "video", params)
    await interaction.response.defer(ephemeral=True, thinking=True)
    refs, uploads, orientation, total = params["refs"], [], None, {"video": 0.0, "audio": 0.0}
    max_videos = LIMITS.get("max_ref_videos", 1)
    slots = ([(0, style)] if style else []) + list(enumerate((ref1, ref2, ref3, ref4, ref5), 1))
    for slot, a in slots:
        if not a:
            continue
        i = len(refs)
        is_style = slot == 0
        try:
            kind, data = await read_attachment(a, ("image", "video") if is_style else ("image", "video", "audio"))
            sound = None
            if kind == "image":
                png, (w, h) = await asyncio.to_thread(media.image, data)
                uploads.append((f"ref{i}", file_name(a, ".png"), png))
            elif kind == "video":
                if sum(r["kind"] == "video" for r in refs) >= max_videos:
                    raise media.MediaError(f"is one video too many: up to {max_videos} per request "
                                           "(videos are heavy on the GPU).")
                mp4, sound, secs, (w, h) = await asyncio.to_thread(
                    media.video, data, graphs.VIDEO_FRAMES[seconds], media.VIDEO_PIXELS)
                uploads.append((f"ref{i}", file_name(a, ".mp4"), mp4))
                if sound and not is_style:
                    uploads.append((f"sound{i}", file_name(a, ".wav"), sound[0]))
                else:
                    sound = None
            else:
                if sum(r["kind"] == "audio" for r in refs) >= 3:
                    raise media.MediaError("is one sound too many: up to 3 per request.")
                wav, secs = await asyncio.to_thread(media.audio, data, REF_SECONDS)
                uploads.append((f"ref{i}", file_name(a, ".wav"), wav))
        except media.MediaError as e:
            label = "**style**" if is_style else f"**ref{slot}**"
            return await answer(interaction, f"{label} {e}")
        if kind in total:
            total[kind] += secs
            if total[kind] > REF_SECONDS + 0.1:
                what = "videos" if kind == "video" else "sounds"
                return await answer(interaction, f"The reference {what} are {total[kind]:.0f} s together; "
                                                 f"the limit is {REF_SECONDS} s.")
        if kind != "audio":
            orientation = orientation or ("portrait" if h > w else "landscape")
        refs.append({"kind": kind, "slot": slot, **({"sound": True} if kind == "video" and sound else {})})
    if style:
        params["style"] = True
    params["shape"] = shape or orientation or "landscape"
    names = ", ".join(("style" if r["slot"] == 0 else f"ref{r['slot']}") + f" = {label}"
                      for r, label in zip(refs, graphs.ref_labels(refs)))
    ack = f"\nNames: {names}."
    if quality == "high" and not style:
        params["quality"] = "normal"  # the note goes last, after the reference-video line
    if any(r["kind"] == "video" for r in refs):
        # tested 2026-10-29: ~63 s/step instead of ~18 (the "say what to take from it" advice is in ref2/ref4's text)
        ack += " With a reference video this takes about 9 min for 5 s, 20+ min for 10 s."
    if quality == "high" and not style:
        ack += HIGH_NEEDS_STYLE
    if lora == "eros" and style:
        ack += EROS_NO_STYLE
    ack += magic_note(params, magic_prompt is True)
    await submit(interaction, "video", params, uploads, ack)


async def submit_edit(interaction, prompt, pictures, quality, seed, model=None, shape=None, lora=None):
    """Queue an H3 or Qwen 2.1 edit of 1-6 pictures (/edit and the Edit this button). No model =
    graphs.edit_model(), or H3 Pika when a shape is asked for (only H3 can change the shape)."""
    picked = model
    # an Ideogram LoRA (Realism, FUSION) with no model picked means Ideogram 4.6
    ideo_lora = lora in graphs.IMAGE_LORAS and graphs.IMAGE_LORAS[lora][3] == "ideogram"
    model = model or ("h3image" if quality in graphs.OWNER_QUALITIES else "h3" if shape else
                      "ideogram46" if ideo_lora else graphs.edit_model(prompt))
    h3 = graphs.ALL_MODELS[model][1] == "h3img"
    shape_note = ""
    if shape and not h3:
        # H3 · Image's reshaped edits aren't tested yet
        shape, shape_note = None, ("\n-# `shape` only works with the H3 Pika / 20-step models, so the result keeps "
                                   "the first picture's shape.")
    params = {"prompt": prompt, "model": model, "quality": quality, "shape": shape, "negative": "",
              "seed": seed, "refs": [], "lora": lora}
    if refusal(interaction, "image"):
        return await submit(interaction, "image", params)
    # downloading and shrinking the pictures can take longer than the 3 s Discord gives for an answer
    await interaction.response.defer(ephemeral=True, thinking=True)
    max_px = graphs.edit_input_pixels(model, quality)
    uploads = []
    for slot, a in enumerate(pictures, 1):
        try:
            _, data = await read_attachment(a, ("image",))
            png, size = await asyncio.to_thread(media.image, data, max_px)
        except media.MediaError as e:
            return await answer(interaction, f"Picture {slot} {e}")
        uploads.append((f"ref{len(params['refs'])}", file_name(a, ".png"), png))
        # size: H3 sets its canvas from the first picture's aspect
        params["refs"].append({"kind": "image", "slot": slot, "size": list(size)})
    # the general tips (naming pictures, each model's catch, shape) are in /edit's option descriptions, which Discord
    # shows while typing; this only says what the bot decided for this request
    ack = ""
    if model == "h3image" and quality in graphs.OWNER_QUALITIES and not picked:
        ack = f"\nModel: **H3 · Image**, the only one with {quality[:-2]} MP."
    elif h3 and shape and not picked:
        ack = "\nModel: **H3 · Pika**, the only one that can change the shape."
    elif model == graphs.EDIT_RGBA_MODEL and not picked:
        ack = "\nModel: **redqw21**, which cuts out backgrounds more reliably than the base model."
    await submit(interaction, "image", params, uploads, ack + shape_note)


# Discord shows these descriptions while the command is typed, so they carry the naming rule and each option's catch
@bot.tree.command(description="Edit pictures with words (Qwen 2.1/H3). Optional: more pictures, quality, model, shape, lora, seed")
@app_commands.describe(prompt="Say what to change and keep. Name pictures \"the first image\", \"the second image\"… "
                              "or <Picture 1>…",
                       image="\"the first image\" / <Picture 1>: the one to edit. The result keeps its shape unless "
                             "you pick one",
                       image2="\"the second image\" / <Picture 2>: a person, object or style to bring in",
                       image3="\"the third image\" / <Picture 3>. With 3+ pictures pick H3 (base Qwen drops some)",
                       image4="\"the fourth image\" / <Picture 4>. H3 or redqw21",
                       image5="\"the fifth image\" / <Picture 5>. H3 (~25 s more per picture)",
                       image6="\"the sixth image\" / <Picture 6>. H3; the more pictures, the likelier one is skipped",
                       quality="fast (default), full (more steps, more careful) or hi-res (H3 · Image: 4 MP)",
                       model="Empty = base Qwen 2.1 (redqw21 for \"remove the background\"). H3: best edits, 1-3 min",
                       shape="H3 only (picks H3 · Pika): redraws with more scene around it; text at new edges can "
                             "garble",
                       lora="Furry: Qwen 2.1. Realism/FUSION (paste an object in, it blends it): Ideogram 4.6. Else skipped",
                       seed="Reuse a seed to get the same result again")
@app_commands.choices(model=[app_commands.Choice(name=v, value=k) for k, v in graphs.EDIT_MODELS.items()],
                      shape=SHAPE_CHOICES, lora=EDIT_LORA_CHOICES)
async def edit(interaction: discord.Interaction, prompt: app_commands.Range[str, 1, 4000],
               image: discord.Attachment, image2: discord.Attachment | None = None,
               image3: discord.Attachment | None = None, image4: discord.Attachment | None = None,
               image5: discord.Attachment | None = None, image6: discord.Attachment | None = None,
               quality: str = "fast", model: str | None = None,
               shape: str | None = None, lora: str | None = None,
               seed: app_commands.Range[int, 0, 2 ** 32 - 1] | None = None):
    picked_quality, quality = quality, pick_quality(interaction.user, quality, edit=True)
    if quality is None:
        return await answer(interaction, f"I don't know the quality \"{clip(picked_quality, 40)}\". Pick one from the "
                                         "`quality` list.")
    await submit_edit(interaction, prompt, [a for a in (image, image2, image3, image4, image5, image6) if a],
                      quality, seed, model, shape, lora)


@edit.autocomplete("quality")
async def edit_quality_autocomplete(interaction: discord.Interaction, current: str):
    return await quality_autocomplete(interaction, current, edit=True)


SONG_PLAN_CHOICES = [app_commands.Choice(name=v, value=k) for k, v in graphs.SONG_PLANS.items()]
SONG_SECONDS_CHOICES = [app_commands.Choice(name=v, value=k) for k, v in graphs.SONG_SECONDS.items()]


@bot.tree.command(name="song", description="Make a song with vocals and music (YuE2-3B). Optional: lyrics, cover audio, seconds, plan, seed")
@app_commands.describe(
    style="Genre, vocals, language, tempo, instruments (e.g. \"English, indie pop, warm female vocal, guitar, 118 BPM\")",
    lyrics="Lyrics with [Verse], [Chorus], [Bridge] tags (use \\n for line breaks; leave empty for instrumental)",
    cover="Optional song/audio to cover (SheetSage2 transcribes its melody into the new style & lyrics)",
    seconds="Max length in seconds (default 120; song stops naturally when the lyrics finish)",
    plan="ABC planning: full (default, best structure), melody (default for covers), off (direct, ~2x faster)",
    seed="Reuse a seed to get the same song again",
)
@app_commands.choices(seconds=SONG_SECONDS_CHOICES, plan=SONG_PLAN_CHOICES)
async def song(interaction: discord.Interaction, style: app_commands.Range[str, 1, 1000],
               lyrics: app_commands.Range[str, 0, 3000] = "", cover: discord.Attachment | None = None,
               seconds: int = 120, plan: str | None = None,
               seed: app_commands.Range[int, 0, 2 ** 32 - 1] | None = None):
    eff_plan = plan or ("melody" if cover else "full")
    params = {"prompt": style, "lyrics": lyrics, "seconds": seconds, "plan": eff_plan, "seed": seed}
    uploads, ack = [], ""
    if cover and not refusal(interaction, "song"):
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            _, data = await read_attachment(cover, ("audio",))
            wav, secs = await asyncio.to_thread(media.audio, data, min(seconds, 240))
        except media.MediaError as e:
            return await answer(interaction, f"The cover audio {e}")
        uploads.append(("cover", file_name(cover, ".wav"), wav))
        ack += f"\nCover reference: `{cover.filename}` ({secs:.0f} s, transcribed via SheetSage2)."
    if not lyrics.strip():
        ack += "\n-# No lyrics given — generating an instrumental track."
    await submit(interaction, "song", params, uploads, ack=ack)


@bot.tree.command(name="queue", description="See what's running and waiting")
async def show_queue(interaction: discord.Interaction):
    def visible(j):  # only the caller sees the reply: show them this channel and their own jobs, the owner everything
        return j.channel.id == interaction.channel.id or j.user.id == interaction.user.id or owner_only(interaction)

    sections = []
    for lane in comfies:
        lines = []
        job = running.get(lane)
        if job and not visible(job):
            lines.append("▶️ Busy in another channel")
        elif job:
            elapsed = int(time.time() - job.started) if job.started else 0
            lines.append(f"▶️ **#{job.id}** {job.user.display_name} · {job.kind} · {job.phase} · "
                         f"{elapsed // 60}:{elapsed % 60:02d}")
        waiting = [j for j in queue if lane_of(j) == lane]
        hidden = sum(not visible(j) for j in waiting)
        if hidden:
            lines.append(f"{hidden} waiting elsewhere")
        for i, j in enumerate(waiting, 1):
            if not visible(j):
                continue
            lines.append(f"{i}. **#{j.id}** {j.user.display_name} · {j.kind} · {safe(clip(j.params['prompt'], 60))}")
        if len(comfies) > 1:
            sections.append(f"**{LANE_NAMES[lane]}**\n" + ("\n".join(lines) or "-# nothing running"))
        elif lines:
            sections.append("\n".join(lines))
    head = "Paused by the owner.\n" if paused else ""
    await private_pages(interaction, head + ("\n".join(sections) or "Nothing running."))


@bot.tree.command(description="Cancel your job (your latest one if you don't give a number)")
@app_commands.describe(job="Job number, like 12 for #12")
async def cancel(interaction: discord.Interaction, job: int | None = None):
    await cancel_job(interaction, job)


async def cancel_job(interaction, job=None):
    """/cancel and the Cancel button: job = its number, or None for the caller's latest."""
    mine = [j for j in sorted(active() + queue, key=lambda j: j.id)
            if (job is None and j.user.id == interaction.user.id)
            or (j.id == job and (interaction.user.id == j.user.id or j.channel.id == interaction.channel.id
                                 or owner_only(interaction)))]
    target = mine[-1] if mine else None
    if not target:
        return await interaction.response.send_message("No job of yours to cancel.", ephemeral=True)
    if target.user.id != interaction.user.id and not is_admin(interaction.user):
        return await interaction.response.send_message("That's someone else's job.", ephemeral=True)
    await interaction.response.defer(ephemeral=True, thinking=True)
    if target not in active() + queue:
        return await answer(interaction, "That job already finished.")
    if target.finalizing:
        return await answer(interaction, "That job is already finishing.")
    if target.cancelled and not target.prompt_id:
        return await answer(interaction, f"Already cancelling #{target.id}.")  # else ask ComfyUI again below
    if target in queue:
        if target.prompt_id:
            # A restored job can already be running remotely. Keep its state durable
            # and block worker pickup until ComfyUI answers the cancellation.
            if not target.ready:
                return await answer(interaction, f"Already cancelling #{target.id}.")
            target.ready = False
            try:
                await comfies[target.lane].cancel(target.prompt_id)
            except (ComfyError, *NET_ERRORS):
                return await answer(interaction, f"Couldn't confirm cancellation of #{target.id}. Still tracking it.")
            finally:
                target.ready = True
                wake.set()
        target.cancelled = True
        queue.remove(target)
        save_state()
        request_refresh()
        await cancelled(target)
        return await answer(interaction, f"Cancelled #{target.id}.")
    target.cancelled = True
    save_state()
    if target.prompt_id:
        try:
            await comfies[target.lane].cancel(target.prompt_id)
        except (ComfyError, *NET_ERRORS):
            return await answer(interaction, f"Couldn't confirm cancellation of #{target.id}. Try again in a moment.")
    await answer(interaction, f"Cancelling #{target.id}.")


@bot.tree.command(description="Owner: stop starting new jobs (the running one finishes)")
@app_commands.default_permissions(administrator=True)
async def pause(interaction: discord.Interaction):
    global paused
    if not owner_only(interaction):
        return await interaction.response.send_message("Only the owner can do that.", ephemeral=True)
    await interaction.response.defer(ephemeral=True, thinking=True)
    paused = True
    save_state()
    request_refresh()
    await answer(interaction, "Paused. Queued jobs wait until `/resume`.")


@bot.tree.command(description="Owner: start running jobs again")
@app_commands.default_permissions(administrator=True)
async def resume(interaction: discord.Interaction):
    global paused
    if not owner_only(interaction):
        return await interaction.response.send_message("Only the owner can do that.", ephemeral=True)
    await interaction.response.defer(ephemeral=True, thinking=True)
    paused = False
    save_state()
    wake.set()
    request_refresh()
    await answer(interaction, "Resumed.")


@bot.tree.command(name="character_adapter", description="Owner: which adapter /imagine character uses (default SnapRef)")
@app_commands.default_permissions(administrator=True)
@app_commands.describe(adapter="Empty = just show the current one")
@app_commands.choices(adapter=[app_commands.Choice(name=v, value=k) for k, v in graphs.CHARACTER_ADAPTERS.items()])
async def character_adapter(interaction: discord.Interaction, adapter: str | None = None):
    global char_adapter
    if not owner_only(interaction):
        return await interaction.response.send_message("Only the owner can do that.", ephemeral=True)
    if adapter:
        char_adapter = adapter
        save_state()
    await interaction.response.send_message(
        f"{'Now using' if adapter else 'Using'} **{graphs.CHARACTER_ADAPTERS[char_adapter]}** for `character` "
        "pictures (new jobs; Again keeps each job's own).", ephemeral=True)


# --- owner: /status, /free --------------------------------------------------------------------------------------

GPU_FIELDS = ("memory.total,memory.used,temperature.gpu,temperature.memory,power.draw,power.limit,"
              "utilization.gpu,clocks_event_reasons.active,ecc.errors.uncorrected.aggregate.total")
THERMAL_SLOWDOWN = 0x08 | 0x20 | 0x40  # hw slowdown, sw thermal, hw thermal (nvidia-smi clocks event reasons)


def ago(seconds):
    seconds = max(0, int(seconds))
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 90 * 60:
        return f"{seconds // 60} min"
    if seconds < 36 * 3600:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} d"


async def gpu_rows():
    """nvidia-smi per card -> {"big"/"small": dict of GPU_FIELDS}; the card's lane by its memory size. {} if
    nvidia-smi fails (the error is logged)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await asyncio.wait_for(proc.communicate(), 10)
    except (OSError, asyncio.TimeoutError) as e:
        log.warning("nvidia-smi failed: %s", e)
        return {}
    if proc.returncode:
        log.warning("nvidia-smi failed: %s", out.decode(errors="replace").strip()[:300])
        return {}
    rows = {}
    for line in out.decode().strip().splitlines():
        vals = dict(zip(GPU_FIELDS.split(","), (v.strip() for v in line.split(","))))
        try:
            rows["big" if float(vals["memory.total"]) > 24000 else "small"] = vals
        except ValueError:
            pass
    return rows


def gpu_line(g):
    def num(key):
        try:
            return float(g[key])
        except (KeyError, ValueError):
            return None
    used, total, temp, hbm = num("memory.used"), num("memory.total"), num("temperature.gpu"), num("temperature.memory")
    power, limit, util = num("power.draw"), num("power.limit"), num("utilization.gpu")
    parts = []
    if temp is not None:
        parts.append(f"{temp:.0f} °C" + (f" (HBM {hbm:.0f})" if hbm is not None else ""))
    if power is not None:
        parts.append(f"{power:.0f}/{limit:.0f} W" if limit else f"{power:.0f} W")
    if util is not None:
        parts.append(f"{util:.0f}% busy")
    if used is not None and total:
        parts.append(f"VRAM {used / 1024:.1f}/{total / 1024:.0f} GB")
    line = " · ".join(parts)
    try:
        if int(g.get("clocks_event_reasons.active", "0"), 16) & THERMAL_SLOWDOWN:
            line += " · ⚠️ thermal slowdown"
    except ValueError:
        pass
    if num("ecc.errors.uncorrected.aggregate.total"):
        line += f" · ⚠️ {g['ecc.errors.uncorrected.aggregate.total']} uncorrected ECC errors"
    return line


def host_lines():
    """RAM, swap, disks and Wi-Fi of the server, from /proc. Missing pieces are left out."""
    lines = []
    try:
        with open("/proc/meminfo") as f:
            mem = {k: int(v.split()[0]) / 2 ** 20 for k, v in (line.split(":", 1) for line in f)}
        ram = f"RAM {mem['MemTotal'] - mem['MemAvailable']:.0f}/{mem['MemTotal']:.0f} GB used"
        if mem.get("SwapTotal"):
            ram += f" · swap {mem['SwapTotal'] - mem['SwapFree']:.1f} GB"
        lines.append(ram)
    except (OSError, KeyError, ValueError):
        pass
    disks = []
    for label, path in (("models", HERE), ("input", os.path.expanduser("~/ComfyUI/input")),
                        ("outputs", os.path.expanduser("~/ComfyUI/output"))):
        try:
            disks.append(f"{label} {shutil.disk_usage(os.path.realpath(path)).free / 1e9:.0f} GB free")
        except OSError:
            pass
    if disks:
        lines.append(" · ".join(disks))
    try:
        with open("/proc/net/wireless") as f:
            for line in f.readlines()[2:]:
                name, rest = line.split(":", 1)
                lines.append(f"Wi-Fi {float(rest.split()[2]):.0f} dBm ({name.strip()})")
    except (OSError, ValueError, IndexError):
        pass
    try:
        with open("/proc/uptime") as f:
            lines.append(f"up {ago(float(f.read().split()[0]))} · bot up {ago(time.time() - BOT_STARTED)}")
    except (OSError, ValueError):
        pass
    return lines


def log_summary(records):
    """Today's jobs (limits.timezone) and the last failure, from jobs.jsonl records."""
    today = datetime.datetime.now(TZ).date()

    def day(r):
        return datetime.datetime.fromisoformat(r["time"]).astimezone(TZ).date()
    todays = [r for r in records if r.get("job") and day(r) == today]
    done = [r for r in todays if r["outcome"] == "done"]
    kinds = {k: sum(1 for r in done if r["kind"] == k) for k in ("image", "video", "song")}
    def n(count, word):
        return f"{count} {word}{'' if count == 1 else 's'}"
    parts = [n(kinds["image"], "image"), n(kinds["video"], "video")]
    if kinds["song"]:
        parts.append(n(kinds["song"], "song"))
    text = f"Today: {len(done)} done ({', '.join(parts)})"
    bad = sum(1 for r in todays if r["outcome"] in ("failed", "undelivered", "partial", "oversized"))
    if bad:
        text += f", {bad} failed or undelivered"
    waits = sorted(r["wait"] for r in done if r.get("wait") is not None)
    if waits:
        text += f" · median wait {waits[len(waits) // 2]:.0f} s, longest {waits[-1]:.0f} s"
    lines = [text]
    last_bad = next((r for r in reversed(records) if r["outcome"] in ("failed", "undelivered", "partial", "oversized")), None)
    if last_bad:
        when = time.time() - datetime.datetime.fromisoformat(last_bad["time"]).timestamp()
        lines.append(f"Last failure: #{last_bad['job']}, {ago(when)} ago: {clip(last_bad.get('reason') or '?', 200)}")
    return lines


def model_name(model, kind="image"):
    if kind != "image":
        return kind
    return graphs.ALL_MODELS[model][0].split(" (")[0] if model in graphs.ALL_MODELS else str(model)


def fan_lines():
    """Per-lane shroud fan summary from ~/fancurve/status.json, or {} when fancurve isn't installed."""
    path = os.path.expanduser("~/fancurve/status.json")
    try:
        with open(path, encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    if time.time() - st.get("time", 0) > 90:
        return {"big": "⚠️ fan curve status stale", "small": "⚠️ fan curve status stale"}
    rpm = st.get("rpm")
    out = {}
    for lane, key in (("big", "32GB"), ("small", "16GB")):
        c = (st.get("cards") or {}).get(key)
        if not c:
            continue
        rpms = "/".join(str(rpm[ch - 1]) for ch in c.get("channels", []) if rpm and ch <= len(rpm))
        out[lane] = f"fans {c['duty']}%" + (f" ({rpms} rpm)" if rpms else "")
    return out


async def status_text():
    gpus, stats = await gpu_rows(), {}
    for lane, c in comfies.items():
        stats[lane] = await c.stats()
    records = await asyncio.to_thread(logged_jobs)
    fans = await asyncio.to_thread(fan_lines)
    out = ["Paused by the owner." if paused else "", ""]
    for lane in ("big", "small"):
        if lane not in comfies and lane not in gpus:
            continue
        name = LANE_NAMES[lane] if lane in comfies else "16 GB card (not used: no small_url)"
        lines = [f"**{name}**"]
        if lane in gpus:
            gl = gpu_line(gpus[lane])
            if lane in fans:
                gl += f" · {fans[lane]}"
            lines.append(gl)
        if lane in comfies:
            st = stats.get(lane)
            comfy = f"ComfyUI {st['system'].get('comfyui_version', '')} up".replace("  ", " ") if st \
                else "ComfyUI **not answering** (the next job starts it)"
            if lane == "small" and time.monotonic() < small_down_until:
                comfy += f" · its jobs go to the 32 GB card for {ago(small_down_until - time.monotonic())}"
            lines.append(comfy)
            job = running.get(lane)
            if job:
                elapsed = time.time() - job.started if job.started else 0
                lines.append(f"▶️ #{job.id} {job.user.display_name} · {model_name(job.params.get('model'), job.kind)}"
                             f" · {job.phase} · {ago(elapsed)}")
            waiting = sum(1 for j in queue if lane_of(j) == lane)
            prev = lane_last.get(lane)
            if prev:
                lines.append(f"Last ran: #{prev['job']} {model_name(prev['model'], prev['kind'])}, "
                             f"{ago(time.time() - prev['ended'])} ago" + (f" · {waiting} waiting" if waiting else ""))
            elif waiting:
                lines.append(f"{waiting} waiting")
        out.append("\n".join(lines))
    out.append("\n".join((await asyncio.to_thread(host_lines)) + log_summary(records)))
    return clip("\n\n".join(p for p in out if p).strip(), 2000)


def owner_only(interaction):
    return interaction.user.id in ADMIN_IDS


@bot.tree.command(name="status", description="Owner: both GPUs, ComfyUIs, the server and today's jobs")
@app_commands.default_permissions(administrator=True)
async def show_status(interaction: discord.Interaction):
    if not owner_only(interaction):
        return await interaction.response.send_message("Only the owner can do that.", ephemeral=True)
    await interaction.response.defer(ephemeral=True, thinking=True)  # nvidia-smi can take a second or two
    await interaction.followup.send(await status_text(), ephemeral=True, allowed_mentions=NO_PINGS)


@bot.tree.command(name="free", description="Owner: unload the models from a card's ComfyUI (the next job reloads)")
@app_commands.default_permissions(administrator=True)
@app_commands.describe(card="Which card (default both)")
@app_commands.choices(card=[app_commands.Choice(name="both", value="both"),
                            app_commands.Choice(name="32 GB card (video, H3)", value="big"),
                            app_commands.Choice(name="16 GB card (images, songs)", value="small")])
async def free(interaction: discord.Interaction, card: str = "both"):
    if not owner_only(interaction):
        return await interaction.response.send_message("Only the owner can do that.", ephemeral=True)
    await interaction.response.defer(ephemeral=True, thinking=True)
    lines = []
    for lane in [card] if card != "both" else list(comfies):
        name = LANE_NAMES.get(lane, lane)
        if lane not in comfies:
            lines.append(f"{name}: not in use (no small_url in config.toml)")
            continue
        try:
            await comfies[lane].free()
            job = running.get(lane)
            lines.append(f"{name}: freed" + (f" once #{job.id} finishes" if job else ""))
            log.info("/free on the %s card", lane)
        except (ComfyError, aiohttp.ClientError, asyncio.TimeoutError) as e:
            lines.append(f"{name}: ComfyUI didn't take it ({type(e).__name__}: {e})")
    await interaction.followup.send("\n".join(lines), ephemeral=True)


HELP_TOPICS = {"models": "models, quality and prompts", "pictures": "character and style pictures",
               "edit": "/edit and Edit this", "video": "/video", "video_ref": "/video_ref", "song": "/song"}


def help_text(channel, topic=None):
    """One page about everything, or the details of one topic."""
    if topic == "models":
        models = "\n".join(f"- **{label}**" + (" (DMs only)" if k in graphs.DM_MODELS else "")
                           for k, (label, _, _) in models_for(channel).items())
        return (
            f"**/imagine models**\n{models}\n"
            "Leave `model` empty to use the one that's already loaded: switching models takes extra time. "
            "The `model` list marks it as \"loaded, no wait\".\n\n"
            "**Quality**: **fast** is the default. **full** gives Anima models their real finetune style and makes the "
            "negative prompt work (Qwen 2.1: 25 steps instead of 8; NoctQ: CFG 3, negative works too; Omni: always 8; MOSS · Base: "
            "28 steps, negative works too). "
            "**hi-res** renders at 1.5x size (Anima, Krea 2 and Qwen 2.1; H3 · Image: 4 MP instead of 2).\n\n"
            f"{graphs.REALISM_WARNING}\n"
            f"Qwen 2.1 also auto-enhances short prompts ({graphs.mw.QI21_SHORT_WORDS} words or less, no quotes); write "
            "more detail for full control. Ask for a **transparent background** (or a sticker, cutout, no background) "
            "and you get a real transparent PNG.\n\n"
            "Anima models get a **rating** tag: safe by default; pick sensitive, nsfw or explicit for more. "
            "A rating tag written in the prompt wins. ⚠️ **safe only nudges**: these finetunes lean NSFW, and short "
            "prompts still come out nude or explicit about half the time. Describe the outfit and scene to steer it.\n\n"
            "Anima prompts work best as danbooru-style tags (`1girl, fox ears, sunset`); Krea 2, Qwen 2.1, MOSS and H3 "
            "prefer plain sentences. MOSS and Ideogram 4.6 are good at writing text in images. **H3** (one frame of the "
            "video model) makes detailed ~2 MP pictures but takes 1-3 minutes; **H3 · Image** (the official stills "
            "model) takes ~15 s, writes text best, but is weaker at anthro characters.\n\n"
            "`magic_prompt` (on by default) fleshes out short Qwen 2.1 and Anima prompts; False = as written. "
            "`lora` adds an extra look to the model its name mentions.")
    if topic == "pictures":
        return (
            "**Character picture** (`/imagine character`, Anima or MOSS): add a picture of a character and write only the "
            "scene; looks and outfit come from the picture. More pictures: `picture_2` to `picture_6`.\n"
            "- **1-2 characters: Anima** (fast ~10 s, full ~35 s looks best). Tags: `1girl, solo, sitting, cafe`. "
            "`character_fit` **loose** lets the outfit change; the **art style from model/prompt** choices don't copy the "
            "picture's art style.\n"
            "- **3-6 characters, or a character + a style picture: MOSS · Base** (~10 s, full ~1 min; 5-6 can be iffy). "
            "Plain sentences: give the count, then each one's place *and outfit*, or clothes swap (`exactly three characters: "
            "on the left a woman in a navy coat, in the middle a fox man in a green cape, …`).\n"
            "- **Different characters**: one per picture, and set `pictures` to *different characters*. If two blend on "
            "Anima (`1girl, 1boy, walking`), try *side by side*.\n\n"
            "**Style picture** (`/imagine style`): copies a picture's art style while you write the subject and scene.\n"
            "- On **Anima** it's a nudge; `style_fit` **stronger** (default) may borrow bits of the picture's character.\n"
            "- **MOSS · Base** takes it **together with `character`**: `stronger` (default) shows clearly, ~1 min (always `full`).\n"
            "- For a full style transfer at about 2 MP pick **H3 · Pika** (~25 s), or **H3 · 20 steps** / "
            "`quality: full` / `style_fit: stronger` (~45 s, 12 steps). One picture.")
    if topic == "edit":
        return (
            "**/edit** changes a picture with words: relight it, swap clothes or backgrounds, remove or add things, fix "
            "or rewrite text, restyle it. Say what to change *and* what to keep. The result keeps the first picture's "
            "shape.\n"
            "- Add up to 5 more pictures to combine (\"put the cat from the second image on the sofa in the first "
            "image\"; H3 also takes <Picture 2>). For 3 or more, pick H3.\n"
            "- The default is **base Qwen 2.1** (~19 s). For the best edits pick **H3 · Pika** (about 2 MP, ~1 minute) "
            "or **H3 · 20 steps** (more careful, 2-3 minutes): it handles relighting and restyles that Qwen misses.\n"
            "- `shape` turns the picture into another shape with more of the scene around it (H3 only).\n"
            "- \"Remove the background\" uses redqw21, which makes real transparency.\n\n"
            "**✏️ Edit this** under any image result edits that image (pick a model in its box, e.g. Ideogram 4.6 or "
            "H3), so you can keep going step by step.")
    if topic == "video":
        return (
            "**/video** makes a 5 or 10 s clip with sound. Describe the motion and add \"Audio: …\" for sounds. "
            "5 s takes 2-3 minutes, 10 s about 6, and there's a daily limit.\n"
            "- `start_image` / `end_image`: the first and last frame.\n"
            "- `style`: a picture or video whose art style to copy (not with start/end images). `quality: high` then "
            "runs 12 steps instead of 6, which keeps painterly brushwork better.\n"
            "- `lora` adds a look on top of Pika; its **10Eros-Max (model)** entry is a full NSFW model that runs "
            "instead of Pika (a bit slower, not with `style`).\n"
            "- `magic_prompt` is on by default: it looks at your start/end image and writes the scene, camera and sound "
            "out in the format the video model likes (not with `style`). False = your prompt as written.")
    if topic == "video_ref":
        return (
            "**/video_ref** makes a clip from up to 5 references: pictures (characters, places, objects), "
            f"{LIMITS.get('max_ref_videos', 1)} video and up to 3 sounds (voice, music), plus an optional `style` "
            "picture or video.\n"
            "- They get names in order: all pictures are <Picture 1>, <Picture 2>…, then videos <Video 1>, then sounds "
            "<Audio 1>… (a video's own sound counts as an <Audio> too). A `style` comes first. The bot tells you the "
            "names when it queues the job; use them in the prompt, like \"<Picture 1> walks through <Picture 2> while "
            "<Audio 1> plays\".\n"
            "- A reference video makes the job several times slower, and its subject can take over from your pictures.\n"
            "- Big files are scaled down, and videos are cut to the clip's length.\n"
            "- `magic_prompt` is on here too: it looks at your pictures and writes out who is who (not with `style` or "
            "a reference video).")
    if topic == "song":
        return (
            "**/song** makes a full stereo song with vocals (YuE2-3B, posted as MP3).\n"
            "- `style`: genre, vocals, language, tempo, instruments.\n"
            "- `lyrics`: use `[Verse]` / `[Chorus]` / `[Bridge]` tags, and `\\n` for line breaks on mobile. Empty = "
            "instrumental.\n"
            "- `cover`: attach a song and its melody is re-sung in your new style.\n"
            "- `plan`: **full** (default, plans melody + chords first), **melody** (default for covers) or **off** "
            "(direct, ~2x faster).\n"
            "- Tip: use a generated song in `/video_ref` as a sound to make a music video.")
    return (
        "**/imagine** makes a picture (seconds to a minute). Only `prompt` is needed; empty `model` = the loaded one, "
        "so no wait.\n"
        "**/edit** changes or combines pictures with words.\n"
        "**/video** makes a 5 or 10 s clip with sound, also from a start or end image (2-6 minutes, daily limit).\n"
        "**/video_ref** makes a clip from reference pictures, a video or sounds.\n"
        "**/song** makes a song with vocals.\n"
        "**/queue** shows what's waiting, **/cancel** stops your job (or press **Cancel** under it).\n\n"
        "**Under a result:** **Again** = a new take with another seed, **✏️ Edit this** = change that picture, and the "
        "menus redo it with another model or shape. React with 🗑️ to one of your results to delete it. A failed job "
        "has a **Retry** button.\n\n"
        "**Good to know**\n"
        "- Anima models like tags (`1girl, fox ears, sunset`), all others plain sentences.\n"
        "- ⚠️ Anima models lean NSFW even with the rating `safe`. Describe the outfit and scene to steer them.\n"
        "- Qwen 2.1 makes photos unless you name a style.\n"
        + ("- Videos and the H3 models run on one GPU, all other pictures and songs on another, so a picture doesn't "
           "wait for a video. Each GPU runs one job at a time.\n" if len(comfies) > 1 else
           "- One job runs at a time.\n")
        + "\nMore: `/help topic` → " + ", ".join(HELP_TOPICS.values()) + ".")


@bot.tree.command(name="help", description="How to use this bot. Optional: topic, for the details")
@app_commands.describe(topic="Empty = the short version on one page")
@app_commands.choices(topic=[app_commands.Choice(name=v, value=k) for k, v in HELP_TOPICS.items()])
async def show_help(interaction: discord.Interaction, topic: str | None = None):
    await private_pages(interaction, help_text(interaction.channel, topic))


def wait_for_dns():
    """At boot the service can start before Wi-Fi is up (netplan skips wait-online), and the login then fails."""
    for _ in range(90):
        try:
            socket.getaddrinfo("discord.com", 443)
            return
        except OSError:
            time.sleep(2)
    log.warning("discord.com still doesn't resolve; trying anyway")


def main():
    # State, pending uploads, quarantine records and copied snapshots are private,
    # including newly created files after an atomic replace.
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not CFG.get("blocked_words") and COMFY_CFG.get("blocked_words"):
        log.warning("blocked_words is under [comfy] in config.toml; move it above the first [section]")
    log.info("%d blocked words", len(BLOCKED_WORDS))
    wait_for_dns()
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        with open(os.path.join(HERE, "token.txt")) as f:
            token = f.read().strip()
    bot.run(token, log_handler=None)


if __name__ == "__main__":
    main()
