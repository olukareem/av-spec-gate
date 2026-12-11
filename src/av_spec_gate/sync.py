"""A/V sync on a flash and beep test pattern.

The pattern is a black picture with a one-frame white flash once per period, and a
1 kHz beep of the same length once per period. In a file with correct sync the beep
starts on the same instant as the flash.

Measurement: the picture's mean luma per frame and the audio's RMS envelope are both
resampled to a 1 ms grid, and the lag that maximises their cross-correlation is the
offset. Positive offset means the audio is late (sound after picture); negative means
the audio leads. Onsets of each flash and beep are also paired one by one, which shows
whether the offset drifts across the file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List

import numpy as np

from .ffmpeg import MediaError, ffmpeg_bin, ffprobe_bin, probe, run

GRID_HZ = 1000  # 1 ms resolution


# ---------------------------------------------------------------------------
# Test pattern generator
# ---------------------------------------------------------------------------

def make_sync_pattern(
    out_path: str,
    offset_ms: float = 0.0,
    duration_s: float = 10.0,
    fps: int = 25,
    period_s: float = 1.0,
    size: str = "320x240",
    sample_rate: int = 48000,
    tone_hz: float = 1000.0,
) -> str:
    """Write a flash and beep sync test pattern.

    ``offset_ms`` shifts the beeps relative to the flashes (positive = audio late), so a
    known error can be injected for testing. Output codec follows the extension: ``.mp4``
    gets H.264 and AAC, anything else (for example ``.mkv``, ``.mov``) gets H.264 and
    16-bit PCM.
    """
    period_frames = int(round(fps * period_s))
    if period_frames < 2:
        raise ValueError("period must be at least two frames")
    flash_s = 1.0 / fps
    period = period_frames / fps
    off = offset_ms / 1000.0
    video_src = (
        f"color=c=black:s={size}:r={fps}:d={duration_s},"
        f"drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='lt(mod(n,{period_frames}),1)'"
    )
    # 1000 periods are added before mod() so negative times stay positive.
    expr = (f"if(lt(mod(t-({off})+{period}*1000,{period}),{flash_s}),"
            f"0.5*sin(2*PI*{tone_hz}*t),0)")
    audio_src = f"aevalsrc=exprs='{expr}':s={sample_rate}:d={duration_s}"
    acodec = ["-c:a", "aac", "-b:a", "192k"] if out_path.lower().endswith(".mp4") else ["-c:a", "pcm_s16le"]
    run([
        ffmpeg_bin(), "-hide_banner", "-v", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", video_src,
        "-f", "lavfi", "-i", audio_src,
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-g", str(fps),
        *acodec, "-shortest", out_path,
    ])
    return out_path


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

@dataclass
class SyncResult:
    offset_ms: float
    confidence: float
    events: int
    event_offsets_ms: List[float] = field(default_factory=list)

    @property
    def drift_ms(self) -> float:
        if len(self.event_offsets_ms) < 2:
            return 0.0
        return float(max(self.event_offsets_ms) - min(self.event_offsets_ms))


def _video_luma(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame mean luma (0 to 1) and presentation times in seconds."""
    proc = run([
        ffprobe_bin(), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time,pts_time",
        "-print_format", "json", path,
    ])
    frames = json.loads(proc.stdout.decode("utf-8", "replace")).get("frames", [])
    times = []
    for fr in frames:
        t = fr.get("best_effort_timestamp_time", fr.get("pts_time"))
        times.append(float(t) if t not in (None, "N/A") else np.nan)
    side = 16
    raw = run([
        ffmpeg_bin(), "-v", "error", "-nostdin", "-i", path, "-map", "0:v:0",
        "-vf", f"scale={side}:{side},format=gray", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-",
    ]).stdout
    luma = np.frombuffer(raw, dtype=np.uint8).reshape(-1, side * side).mean(axis=1) / 255.0
    n = min(len(times), luma.size)
    times_arr = np.asarray(times[:n], dtype=np.float64)
    if n == 0 or np.isnan(times_arr).any():
        raise MediaError("could not read video frame timestamps")
    return luma[:n], times_arr


def _audio_envelope(path: str, sample_rate: int = 48000) -> np.ndarray:
    """RMS envelope on the 1 ms grid, with sample 0 placed at timestamp 0.

    ``aresample=async=1:first_pts=0`` pads or trims the start so the decoded audio lines
    up with the container timeline, which is what makes the audio and video grids share
    the same zero.
    """
    raw = run([
        ffmpeg_bin(), "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-vn",
        "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ]).stdout
    x = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    hop = sample_rate // GRID_HZ
    n = x.size // hop
    if n == 0:
        raise MediaError("audio stream is empty")
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))


def _video_grid(luma: np.ndarray, times: np.ndarray, length: int) -> np.ndarray:
    """Hold each frame's luma from its timestamp until the next frame's."""
    grid = np.zeros(length)
    idx = np.clip(np.round(times * GRID_HZ).astype(int), 0, length)
    step = int(round(float(np.median(np.diff(idx))))) if luma.size > 1 else 40
    for i in range(luma.size):
        start = idx[i]
        end = idx[i + 1] if i + 1 < luma.size else min(length, start + step)
        grid[start:end] = luma[i]
    return grid


def _onsets(sig: np.ndarray, min_gap: int) -> np.ndarray:
    """Indices where the signal rises through half its range, at least ``min_gap`` apart."""
    lo, hi = float(np.min(sig)), float(np.max(sig))
    if hi - lo <= 1e-9:
        return np.array([], dtype=int)
    above = sig > lo + 0.5 * (hi - lo)
    # A signal that is already high at sample 0 was cut off by the file start; its true
    # onset is unknown, so it is not counted.
    rising = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    kept: List[int] = []
    for r in rising:
        if not kept or r - kept[-1] >= min_gap:
            kept.append(int(r))
    return np.asarray(kept, dtype=int)


def measure_sync(path: str, max_offset_ms: float = 400.0, min_confidence: float = 0.5) -> SyncResult:
    """Measure the audio offset of a flash and beep pattern.

    ``max_offset_ms`` bounds the lag search; it must stay under half the flash period or
    a beep could be paired with the wrong flash. Raises MediaError when no pattern is
    found or the correlation peak is below ``min_confidence``.
    """
    info = probe(path)
    if not (info.has_audio and info.has_video):
        raise MediaError("sync measurement needs a file with both audio and video")
    luma, times = _video_luma(path)
    env = _audio_envelope(path)
    length = max(env.size, int(np.ceil(times[-1] * GRID_HZ)) + 1)
    vid = _video_grid(luma, times, length)
    aud = np.zeros(length)
    aud[: env.size] = env

    v = vid - vid.mean()
    a = aud - aud.mean()
    if not v.any() or not a.any():
        raise MediaError("no flash or no beep found (flat picture or silent audio)")
    nfft = 1 << int(np.ceil(np.log2(2 * length)))
    xc = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(v, nfft)), nfft)
    max_lag = int(max_offset_ms * GRID_HZ / 1000.0)
    lags = np.arange(-max_lag, max_lag + 1)
    values = xc[lags % nfft]
    best = int(lags[int(np.argmax(values))])
    confidence = float(values.max() / (np.sqrt((a * a).sum() * (v * v).sum()) or 1.0))

    gap = max(1, int(0.5 * GRID_HZ * np.median(np.diff(times)) * 2))
    v_on = _onsets(vid, gap)
    a_on = _onsets(aud, gap)
    pairs = []
    for t in v_on:
        if a_on.size == 0:
            break
        j = int(np.argmin(np.abs(a_on - t)))
        d = int(a_on[j] - t)
        if abs(d) <= max_lag:
            pairs.append(d * 1000.0 / GRID_HZ)

    result = SyncResult(
        offset_ms=best * 1000.0 / GRID_HZ,
        confidence=confidence,
        events=len(pairs),
        event_offsets_ms=pairs,
    )
    if result.events < 2 or confidence < min_confidence:
        raise MediaError(
            f"no usable flash and beep pattern found (events={result.events}, "
            f"correlation={confidence:.2f}); sync gates need a sync test pattern")
    return result
