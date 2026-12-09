# Shrink /video attachments before they go to ComfyUI. The H3 nodes decode every input to float32 first, and they
# scale reference videos to the 768p canvas whatever the clip size, so a phone video can take GBs of RAM and more
# tokens than the clip itself. Images: at most 1 MP (the nodes scale them to the clip's ~0.4 MP area anyway).
# Videos: the clip's pixel area (VIDEO_PIXELS), 24 fps, no longer than the clip; their sound goes to a separate WAV.
# All functions are blocking (run them with asyncio.to_thread) and raise MediaError with a message for the user.
import io
import math
import wave

import av
from PIL import Image, ImageOps

MAX_IMAGE_PIXELS = 1024 * 1024
# a reference video's tokens scale with its pixels: at 864x480 ~63 s/step, 640x360 41, 480x270 30 (no refs: 18).
# Smaller refs let the video's subject take over from the reference pictures (tested 2026-10-29), so keep the clip size.
VIDEO_PIXELS = 864 * 480
FPS = 24
MIN_SECONDS = 2  # Pika's limit for reference videos and audio
AUDIO_RATE = 48000


class MediaError(Exception):
    pass


def _fit(w, h, max_pixels, multiple=1):
    s = min(1.0, math.sqrt(max_pixels / (w * h)))
    return max(multiple, round(w * s / multiple) * multiple), max(multiple, round(h * s / multiple) * multiple)


def image(data, max_pixels=MAX_IMAGE_PIXELS):
    """-> (PNG bytes, (w, h)), at most max_pixels, EXIF rotation applied, transparency flattened onto white."""
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            # ComfyUI's LoadImage drops alpha, and Qwen 2.1 results hide arbitrary colors (often purple) under it,
            # so editing a transparent result showed that color as the background
            rgba = img.convert("RGBA")
            img = Image.new("RGB", rgba.size, (255, 255, 255))
            img.paste(rgba, mask=rgba.getchannel("A"))
        else:
            img = img.convert("RGB")
    except Exception:
        raise MediaError("couldn't be read as an image. Try a PNG or JPEG.")
    if img.width * img.height > max_pixels:
        img = img.resize(_fit(img.width, img.height, max_pixels), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue(), img.size


def _wav(data, max_seconds):
    """Decode the first audio track to 48 kHz stereo WAV. -> (bytes, seconds) or None if there's no audio."""
    with av.open(io.BytesIO(data)) as c:
        if not c.streams.audio:
            return None
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=AUDIO_RATE)
        pcm, limit = bytearray(), int(max_seconds * AUDIO_RATE) * 4
        for frame in c.decode(c.streams.audio[0]):
            for out in resampler.resample(frame):
                pcm += bytes(out.planes[0])[:out.samples * 4]
            if len(pcm) >= limit:
                break
        del pcm[limit:]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(AUDIO_RATE)
        w.writeframes(pcm)
    return buf.getvalue(), len(pcm) / 4 / AUDIO_RATE


def audio(data, max_seconds):
    """-> (WAV bytes, seconds), cut to max_seconds."""
    try:
        out = _wav(data, max_seconds)
    except av.FFmpegError:
        out = None
    if not out:
        raise MediaError("has no sound I can read. Try an MP3, WAV, OGG or M4A file.")
    if out[1] < MIN_SECONDS:
        raise MediaError(f"is shorter than {MIN_SECONDS} seconds.")
    return out


def video(data, max_frames, max_pixels):
    """-> (silent H.264 MP4 bytes, (WAV bytes, seconds) or None, seconds, (w, h)). Keeps the first max_frames at
    24 fps, scaled down to max_pixels, with phone rotation applied."""
    try:
        src = av.open(io.BytesIO(data))
    except av.FFmpegError:
        raise MediaError("couldn't be read as a video. Try an MP4 or WebM file.")
    buf = io.BytesIO()
    n = 0
    with src, av.open(buf, "w", format="mp4") as dst:
        if not src.streams.video:
            raise MediaError("has no video track.")
        out, start = None, None
        try:
            for frame in src.decode(src.streams.video[0]):
                t = frame.time if frame.time is not None else n / FPS
                start = t if start is None else start
                if out is not None and n / FPS > t - start + 1e-3:
                    continue  # faster than 24 fps: this frame isn't needed
                img = frame.to_image()
                if getattr(frame, "rotation", 0):
                    img = img.rotate(frame.rotation, expand=True)
                if out is None:
                    w, h = _fit(img.width, img.height, max_pixels, 2)
                    out = dst.add_stream("libx264", rate=FPS, options={"crf": "16", "preset": "fast"})
                    out.width, out.height, out.pix_fmt = w, h, "yuv420p"
                if img.size != (w, h):
                    img = img.resize((w, h), Image.LANCZOS)
                # resample to 24 fps: repeat or drop source frames by timestamp
                while n < max_frames and n / FPS <= t - start + 1e-3:
                    vf = av.VideoFrame.from_image(img)
                    vf.pts = n
                    for p in out.encode(vf):
                        dst.mux(p)
                    n += 1
                if n >= max_frames:
                    break
        except av.FFmpegError:
            if n == 0:
                raise MediaError("couldn't be decoded. Try an MP4 or WebM file.")
        if out is None:
            raise MediaError("has no frames.")
        for p in out.encode():
            dst.mux(p)
    seconds = n / FPS
    if seconds < MIN_SECONDS:
        raise MediaError(f"is shorter than {MIN_SECONDS} seconds.")
    try:
        sound = _wav(data, seconds)
    except av.FFmpegError:
        sound = None
    return buf.getvalue(), sound, seconds, (w, h)


def shrink_video(data, limit):
    """Finished clip over Discord's upload limit -> the same clip re-encoded to fit (sound copied as is).
    H3 output is ~10 Mbps, so a 10 s clip with sound can pass 10 MB. Returns data unchanged if it can't help."""
    with av.open(io.BytesIO(data)) as src:
        v = src.streams.video[0]
        seconds = float(src.duration / 1e6) if src.duration else float(v.duration * v.time_base)
        audio_bits = sum(s.bit_rate or 0 for s in src.streams.audio)
    # leave ~5% for the MP4 container; single-pass x264 can overshoot, so step down until it fits
    target = limit * 8 * 0.95 / seconds - audio_bits
    for factor in (1.0, 0.85, 0.7, 0.5):
        out = _reencode(data, int(target * factor))
        if len(out) <= limit:
            return out
    return out


def _reencode(data, video_bits):
    buf = io.BytesIO()
    with av.open(io.BytesIO(data)) as src, av.open(buf, "w", format="mp4") as dst:
        v = src.streams.video[0]
        ov = dst.add_stream("libx264", rate=v.average_rate,
                            options={"preset": "medium", "maxrate": str(int(video_bits * 1.2)),
                                     "bufsize": str(int(video_bits * 2))})
        ov.width, ov.height, ov.pix_fmt, ov.bit_rate = v.width, v.height, "yuv420p", video_bits
        audio = {s.index: dst.add_stream_from_template(s) for s in src.streams.audio}
        for packet in src.demux(v, *src.streams.audio):
            if packet.stream.type == "video":
                for frame in packet.decode():
                    for p in ov.encode(frame):
                        dst.mux(p)
            elif packet.dts is not None:
                packet.stream = audio[packet.stream.index]
                dst.mux(packet)
        for p in ov.encode():
            dst.mux(p)
    return buf.getvalue()


def shrink_audio(data, limit):
    """Finished song over Discord's upload limit -> re-encoded MP3 that fits."""
    for bitrate in (192_000, 128_000, 96_000, 64_000):
        buf = io.BytesIO()
        with av.open(io.BytesIO(data)) as src, av.open(buf, "w", format="mp3") as dst:
            s = src.streams.audio[0]
            out = dst.add_stream("libmp3lame", rate=s.rate)
            out.bit_rate = bitrate
            out.layout = "stereo" if s.channels >= 2 else "mono"
            for frame in src.decode(s):
                frame.pts = None
                for p in out.encode(frame):
                    dst.mux(p)
            for p in out.encode():
                dst.mux(p)
        if buf.tell() <= limit:
            return buf.getvalue()
    return buf.getvalue()
