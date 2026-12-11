"""Video measurements using ffmpeg's built-in filters.

No-reference: ``blackdetect`` and ``freezedetect``.
Full-reference: ``psnr``, ``ssim`` and, when ffmpeg was built with it, ``libvmaf``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from .ffmpeg import MediaError, ffmpeg_bin, has_filter, probe, run


@dataclass
class Segment:
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    def as_dict(self) -> dict:
        return {"start_s": round(self.start_s, 3), "end_s": round(self.end_s, 3),
                "duration_s": round(self.duration_s, 3)}


def _filter_log(path: str, vf: str) -> str:
    proc = run([
        ffmpeg_bin(), "-hide_banner", "-nostats", "-nostdin", "-i", path,
        "-map", "0:v:0", "-an", "-vf", vf, "-f", "null", "-",
    ])
    return proc.stderr.decode("utf-8", "replace")


def black_segments(path: str, min_duration_s: float = 0.04, picture_threshold: float = 0.98,
                   pixel_threshold: float = 0.10) -> List[Segment]:
    """Runs of (almost) black frames, via ``blackdetect``.

    ``picture_threshold`` is the fraction of pixels that must be dark; ``pixel_threshold``
    is the luma level (0 to 1 of the range) below which a pixel counts as dark.
    """
    log = _filter_log(
        path, f"blackdetect=d={min_duration_s}:pic_th={picture_threshold}:pix_th={pixel_threshold}")
    segs = []
    for m in re.finditer(r"black_start:\s*([\d.]+)\s+black_end:\s*([\d.]+)", log):
        segs.append(Segment(float(m.group(1)), float(m.group(2))))
    return segs


def freeze_segments(path: str, min_duration_s: float = 0.5, noise_db: float = -60.0) -> List[Segment]:
    """Runs of frozen (unchanging) frames, via ``freezedetect``.

    A freeze that lasts to the end of the file has no end marker in ffmpeg's log; its end
    is taken as the container duration.
    """
    log = _filter_log(path, f"freezedetect=n={noise_db}dB:d={min_duration_s}")
    starts = [float(x) for x in re.findall(r"freeze_start:\s*([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"freeze_end:\s*([\d.]+)", log)]
    segs = []
    for i, start in enumerate(starts):
        if i < len(ends):
            end = ends[i]
        else:
            duration = probe(path).duration_s
            end = duration if duration is not None else start
        segs.append(Segment(start, end))
    return segs


# ---------------------------------------------------------------------------
# Full reference
# ---------------------------------------------------------------------------

def _pair_graph(reference: str, metric: str) -> str:
    """Scale the distorted stream to the reference size, align timestamps, compare."""
    info = probe(reference)
    if not info.has_video or not info.width or not info.height:
        raise MediaError(f"reference has no video stream: {reference}")
    prep = "settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p"
    return (f"[0:v]scale={info.width}:{info.height}:flags=bicubic,{prep}[dist];"
            f"[1:v]{prep}[ref];[dist][ref]{metric}")


def _pair_log(distorted: str, reference: str, metric: str) -> str:
    proc = run([
        ffmpeg_bin(), "-hide_banner", "-nostats", "-nostdin",
        "-i", distorted, "-i", reference,
        "-lavfi", _pair_graph(reference, metric), "-f", "null", "-",
    ])
    return proc.stderr.decode("utf-8", "replace")


def psnr(distorted: str, reference: str) -> float:
    """Average PSNR in dB over all frames (Y, U and V combined). ``inf`` for identical input."""
    log = _pair_log(distorted, reference, "psnr")
    m = re.search(r"PSNR .*?average:\s*(inf|[\d.]+)", log)
    if not m:
        raise MediaError("could not parse PSNR from ffmpeg output")
    return float(m.group(1))


def ssim(distorted: str, reference: str) -> float:
    """Average SSIM over all frames, the ``All`` value (0 to 1)."""
    log = _pair_log(distorted, reference, "ssim")
    m = re.search(r"SSIM .*?All:\s*([\d.]+)", log)
    if not m:
        raise MediaError("could not parse SSIM from ffmpeg output")
    return float(m.group(1))


def vmaf_available() -> bool:
    return has_filter("libvmaf")


def vmaf(distorted: str, reference: str) -> Optional[float]:
    """Pooled mean VMAF (0 to 100), or None when ffmpeg has no libvmaf."""
    if not vmaf_available():
        return None
    log = _pair_log(distorted, reference, "libvmaf")
    m = re.search(r"VMAF score[:=]\s*([\d.]+)", log)
    if not m:
        raise MediaError("could not parse VMAF score from ffmpeg output")
    return float(m.group(1))
