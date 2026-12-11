"""Thin wrappers around the ffmpeg and ffprobe command line tools."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np


class MediaError(RuntimeError):
    """Raised when ffmpeg is missing, a file cannot be read, or a measurement fails."""


def _tool(name: str) -> str:
    env = os.environ.get(f"AV_SPEC_GATE_{name.upper()}")
    path = env or shutil.which(name)
    if not path:
        raise MediaError(f"{name} not found on PATH (set AV_SPEC_GATE_{name.upper()} to override)")
    return path


def ffmpeg_bin() -> str:
    return _tool("ffmpeg")


def ffprobe_bin() -> str:
    return _tool("ffprobe")


def run(cmd: Sequence[str], timeout: float = 600.0, input_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
    """Run a command and return the completed process. Raises MediaError on non-zero exit."""
    try:
        proc = subprocess.run(
            list(cmd),
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise MediaError(f"could not execute {cmd[0]}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"command timed out after {timeout:.0f}s: {' '.join(cmd[:4])} ...") from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-5:]
        raise MediaError(f"{os.path.basename(cmd[0])} failed (exit {proc.returncode}): " + " | ".join(tail))
    return proc


@dataclass
class StreamInfo:
    has_audio: bool
    has_video: bool
    duration_s: Optional[float]
    sample_rate: Optional[int]
    channels: Optional[int]
    width: Optional[int]
    height: Optional[int]
    fps: Optional[float]


def _parse_rate(rate: Optional[str]) -> Optional[float]:
    if not rate or rate in ("0/0", "N/A"):
        return None
    if "/" in rate:
        num, den = rate.split("/", 1)
        try:
            n, d = float(num), float(den)
        except ValueError:
            return None
        return n / d if d else None
    try:
        return float(rate)
    except ValueError:
        return None


def probe(path: str) -> StreamInfo:
    """Return basic stream facts for a media file."""
    if not os.path.isfile(path):
        raise MediaError(f"file not found: {path}")
    proc = run([
        ffprobe_bin(), "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", path,
    ])
    data = json.loads(proc.stdout.decode("utf-8", "replace") or "{}")
    streams = data.get("streams", [])
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    video = next(
        (s for s in streams
         if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    duration = data.get("format", {}).get("duration")
    return StreamInfo(
        has_audio=audio is not None,
        has_video=video is not None,
        duration_s=float(duration) if duration not in (None, "N/A") else None,
        sample_rate=int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
        channels=int(audio["channels"]) if audio and audio.get("channels") else None,
        width=int(video["width"]) if video and video.get("width") else None,
        height=int(video["height"]) if video and video.get("height") else None,
        fps=_parse_rate(video.get("avg_frame_rate") or video.get("r_frame_rate")) if video else None,
    )


def decode_audio(path: str, sample_rate: Optional[int] = None) -> tuple[np.ndarray, int]:
    """Decode the first audio stream to float32, shape (samples, channels).

    The native sample rate is kept unless ``sample_rate`` is given.
    """
    info = probe(path)
    if not info.has_audio:
        raise MediaError(f"no audio stream in {path}")
    sr = sample_rate or info.sample_rate or 48000
    channels = info.channels or 1
    proc = run([
        ffmpeg_bin(), "-v", "error", "-nostdin", "-i", path,
        "-map", "0:a:0", "-vn", "-ac", str(channels), "-ar", str(sr),
        "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ])
    samples = np.frombuffer(proc.stdout, dtype="<f4")
    if samples.size % channels:
        samples = samples[: samples.size - samples.size % channels]
    return samples.reshape(-1, channels).astype(np.float64), sr


@lru_cache(maxsize=1)
def available_filters() -> frozenset:
    proc = run([ffmpeg_bin(), "-hide_banner", "-filters"])
    names = set()
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        parts = line.split()
        if len(parts) >= 3 and len(parts[0]) <= 3 and "->" in line:
            names.add(parts[1])
    return frozenset(names)


def has_filter(name: str) -> bool:
    try:
        return name in available_filters()
    except MediaError:
        return False
