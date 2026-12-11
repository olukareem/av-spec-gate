"""Audio measurements.

Loudness (integrated, range, true peak) comes from ffmpeg's ``ebur128`` filter, which
implements ITU-R BS.1770 / EBU R128 metering. Everything else is computed in numpy on
the decoded samples.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .ffmpeg import MediaError, ffmpeg_bin, run

SILENCE_DB = -120.0


def to_db(x: float, floor: float = SILENCE_DB) -> float:
    if x <= 0 or not math.isfinite(x):
        return floor
    return max(floor, 20.0 * math.log10(x))


# ---------------------------------------------------------------------------
# Loudness
# ---------------------------------------------------------------------------

@dataclass
class Loudness:
    integrated_lufs: float
    loudness_range_lu: float
    true_peak_dbtp: float


_NUM = r"(-?inf|[-+]?\d+(?:\.\d+)?)"


def measure_loudness(path: str) -> Loudness:
    """Integrated loudness, loudness range and true peak of the first audio stream.

    Uses ffmpeg's ``ebur128=peak=true``. ffmpeg labels the true peak "dBFS" in its
    summary; with ``peak=true`` it is the oversampled (true) peak, so it is reported here
    as dBTP. ffmpeg prints these values with 0.1 dB resolution.
    """
    proc = run([
        ffmpeg_bin(), "-hide_banner", "-nostats", "-nostdin", "-i", path,
        "-map", "0:a:0", "-vn",
        "-af", "ebur128=peak=true:framelog=quiet",
        "-f", "null", "-",
    ])
    err = proc.stderr.decode("utf-8", "replace")
    summary = err[err.rfind("Summary:"):] if "Summary:" in err else err
    m_i = re.search(r"I:\s*" + _NUM + r"\s*LUFS", summary)
    m_lra = re.search(r"LRA:\s*" + _NUM + r"\s*LU\b", summary)
    m_tp = re.search(r"True peak:\s*Peak:\s*" + _NUM, summary, re.S)
    if not (m_i and m_lra and m_tp):
        raise MediaError("could not parse ebur128 summary from ffmpeg output")
    return Loudness(
        integrated_lufs=float(m_i.group(1)),
        loudness_range_lu=float(m_lra.group(1)),
        true_peak_dbtp=float(m_tp.group(1)),
    )


# ---------------------------------------------------------------------------
# Sample level checks
# ---------------------------------------------------------------------------

@dataclass
class ClipStats:
    sample_peak_dbfs: float
    clipped_runs: int
    clipped_samples: int


def clipping(samples: np.ndarray, threshold: float = 0.999, min_run: int = 3) -> ClipStats:
    """Count runs of ``min_run`` or more consecutive samples at or above ``threshold``.

    A single full-scale sample can be legitimate; a flat run of several is the usual
    signature of hard clipping. Runs are counted per channel and summed.
    """
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    runs = 0
    clipped = 0
    for ch in range(samples.shape[1]):
        hot = np.abs(samples[:, ch]) >= threshold
        if not hot.any():
            continue
        padded = np.concatenate(([False], hot, [False]))
        edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
        starts, ends = edges[0::2], edges[1::2]
        lengths = ends - starts
        long_runs = lengths[lengths >= min_run]
        runs += int(long_runs.size)
        clipped += int(long_runs.sum())
    return ClipStats(sample_peak_dbfs=to_db(peak), clipped_runs=runs, clipped_samples=clipped)


def dc_offset_dbfs(samples: np.ndarray) -> float:
    """Largest per-channel mean, in dBFS. Digital silence and clean signals read very low."""
    if not samples.size:
        return SILENCE_DB
    return to_db(float(np.max(np.abs(samples.mean(axis=0)))))


@dataclass
class StereoStats:
    correlation: float
    mono_fold_loss_db: float
    balance_db: float


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return 0.0 if denom == 0 else float((a * b).sum() / denom)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def stereo(samples: np.ndarray) -> Optional[StereoStats]:
    """Pearson correlation of L and R, and how much level is lost when folded to mono.

    ``mono_fold_loss_db`` compares the RMS of (L+R)/2 with the louder channel: 0 dB for
    identical channels, about -3 dB for uncorrelated channels of equal level, and a large
    negative number when one channel is a polarity-inverted copy of the other.
    Returns None for non-stereo input.
    """
    if samples.ndim != 2 or samples.shape[1] != 2:
        return None
    left, right = samples[:, 0], samples[:, 1]
    mid = 0.5 * (left + right)
    loudest = max(_rms(left), _rms(right))
    return StereoStats(
        correlation=_corr(left, right),
        mono_fold_loss_db=to_db(_rms(mid)) - to_db(loudest),
        balance_db=to_db(_rms(left)) - to_db(_rms(right)),
    )


# ---------------------------------------------------------------------------
# THD+N
# ---------------------------------------------------------------------------

@dataclass
class ThdN:
    fundamental_hz: float
    thd_n_percent: float
    thd_n_db: float


def _blackman_harris(n: int) -> np.ndarray:
    k = np.arange(n) / (n - 1)
    a0, a1, a2, a3 = 0.35875, 0.48829, 0.14128, 0.01168
    return (a0 - a1 * np.cos(2 * np.pi * k) + a2 * np.cos(4 * np.pi * k)
            - a3 * np.cos(6 * np.pi * k))


def thd_n(
    samples: np.ndarray,
    sample_rate: int,
    fundamental_hz: Optional[float] = None,
    band_low_hz: float = 20.0,
    band_high_hz: float = 20000.0,
    notch_bins: int = 6,
) -> ThdN:
    """Total harmonic distortion plus noise of a single sine test tone.

    Method: take the first channel, trim 10 % from each end, apply a 4-term
    Blackman-Harris window, and compute the power spectrum. Inside the measurement band
    the fundamental (the strongest bin, or the bin nearest ``fundamental_hz``) is removed
    together with ``notch_bins`` bins on each side (the window main lobe). THD+N is the
    square root of residual power over total power in the band.

    Only meaningful on a sine test tone. On programme material the number has no meaning.
    """
    x = samples[:, 0] if samples.ndim == 2 else samples
    n = x.size
    trim = n // 10
    x = x[trim: n - trim]
    if x.size < 4096:
        raise MediaError("THD+N needs at least ~0.1 s of tone")
    x = x - x.mean()
    win = _blackman_harris(x.size)
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    freqs = np.fft.rfftfreq(x.size, 1.0 / sample_rate)
    hi = min(band_high_hz, sample_rate / 2.0)
    band = (freqs >= band_low_hz) & (freqs <= hi)
    if not band.any():
        raise MediaError("THD+N band is empty for this sample rate")
    if fundamental_hz is not None:
        lo_f, hi_f = fundamental_hz * 0.95, fundamental_hz * 1.05
        search = band & (freqs >= lo_f) & (freqs <= hi_f)
        if not search.any():
            raise MediaError(f"fundamental {fundamental_hz} Hz is outside the measurement band")
    else:
        search = band
    idx_candidates = np.flatnonzero(search)
    k0 = int(idx_candidates[np.argmax(spec[idx_candidates])])
    total = float(spec[band].sum())
    if total <= 0:
        raise MediaError("THD+N input is silent")
    notch = np.zeros_like(band)
    notch[max(0, k0 - notch_bins): k0 + notch_bins + 1] = True
    residual = float(spec[band & ~notch].sum())
    ratio = math.sqrt(residual / total)
    # parabolic interpolation on the log spectrum for a finer frequency estimate
    f0 = float(freqs[k0])
    if 0 < k0 < spec.size - 1:
        a, b, c = (math.log(max(spec[k0 + d], 1e-300)) for d in (-1, 0, 1))
        denom = a - 2 * b + c
        if denom != 0:
            f0 += 0.5 * (a - c) / denom * (freqs[1] - freqs[0])
    return ThdN(fundamental_hz=f0, thd_n_percent=100.0 * ratio, thd_n_db=to_db(ratio, floor=-200.0))
