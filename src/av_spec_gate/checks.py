"""Run the gates a spec asks for and turn measurements into PASS / FAIL verdicts."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from . import audio, sync, video
from .ffmpeg import MediaError, StreamInfo, decode_audio, probe
from .spec import GATES, Spec

PASS, FAIL, SKIP, ERROR = "PASS", "FAIL", "SKIP", "ERROR"


@dataclass
class GateResult:
    gate: str
    status: str
    measured: Optional[float] = None
    unit: str = ""
    limit: str = ""
    margin: Optional[float] = None  # how far past the limit; positive only on FAIL
    note: str = ""

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in ("measured", "margin"):
            v = d[k]
            if isinstance(v, float) and not math.isfinite(v):
                d[k] = str(v)
            elif isinstance(v, float):
                d[k] = round(v, 4)
        return d


@dataclass
class Report:
    file: str
    reference: Optional[str]
    specs: List[str]
    gates: List[GateResult] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def result(self) -> str:
        statuses = {g.status for g in self.gates}
        if ERROR in statuses:
            return ERROR
        if FAIL in statuses:
            return FAIL
        return PASS

    def exit_code(self, strict: bool = False) -> int:
        if self.result == ERROR:
            return 2
        if self.result == FAIL:
            return 1
        if strict and any(g.status == SKIP for g in self.gates):
            return 1
        return 0


def _limit_text(limit: dict) -> str:
    if "target" in limit:
        return f"{limit['target']:g} +/- {limit['tolerance']:g}"
    parts = []
    if "min" in limit:
        parts.append(f">= {limit['min']:g}")
    if "max" in limit:
        parts.append(f"<= {limit['max']:g}")
    return ", ".join(parts)


def judge(gate: str, measured: float, limit: dict, note: str = "") -> GateResult:
    """Compare one measurement with its limit. ``margin`` is how far it missed by."""
    unit = GATES[gate].unit
    misses = []
    if "target" in limit:
        misses.append(abs(measured - limit["target"]) - limit["tolerance"])
    if "max" in limit:
        misses.append(measured - limit["max"])
    if "min" in limit:
        misses.append(limit["min"] - measured)
    worst = max(misses)
    failed = worst > 1e-9 or math.isnan(measured)
    return GateResult(gate, FAIL if failed else PASS, measured, unit, _limit_text(limit),
                      worst if failed else None, note)


class _Lazy:
    """Runs each expensive measurement at most once, and remembers failures."""

    def __init__(self) -> None:
        self._cache: Dict[str, Any] = {}

    def get(self, key: str, fn: Callable[[], Any]) -> Any:
        if key not in self._cache:
            try:
                self._cache[key] = fn()
            except MediaError as exc:
                self._cache[key] = exc
        value = self._cache[key]
        if isinstance(value, MediaError):
            raise value
        return value


def run_checks(path: str, spec: Spec, reference: Optional[str] = None) -> Report:
    """Measure ``path`` and evaluate every gate in ``spec``.

    Raises MediaError only when the file cannot be probed at all. Problems with
    individual measurements become ERROR results on the affected gates.
    """
    info: StreamInfo = probe(path)
    report = Report(file=path, reference=reference, specs=list(spec.names))
    report.details["streams"] = asdict(info)
    lazy = _Lazy()

    def samples():
        return lazy.get("samples", lambda: decode_audio(path))

    for gate, limit in spec.gates.items():
        section = gate.split(".", 1)[0]
        unit = GATES[gate].unit
        try:
            if section == "audio" and not info.has_audio:
                report.gates.append(GateResult(gate, FAIL, None, unit, _limit_text(limit), None,
                                               "no audio stream"))
                continue
            if section in ("video", "sync") and not info.has_video:
                report.gates.append(GateResult(gate, FAIL, None, unit, _limit_text(limit), None,
                                               "no video stream"))
                continue
            report.gates.append(_evaluate(gate, limit, path, reference, info, lazy, samples, report))
        except MediaError as exc:
            report.gates.append(GateResult(gate, ERROR, None, unit, _limit_text(limit), None, str(exc)))
    return report


def _evaluate(gate, limit, path, reference, info, lazy, samples, report) -> GateResult:
    unit = GATES[gate].unit

    if gate in ("audio.integrated_lufs", "audio.true_peak_dbtp", "audio.loudness_range_lu"):
        loud = lazy.get("loudness", lambda: audio.measure_loudness(path))
        report.details["loudness"] = asdict(loud)
        value = {"audio.integrated_lufs": loud.integrated_lufs,
                 "audio.true_peak_dbtp": loud.true_peak_dbtp,
                 "audio.loudness_range_lu": loud.loudness_range_lu}[gate]
        return judge(gate, value, limit)

    if gate == "audio.clipped_runs":
        x, _ = samples()
        stats = audio.clipping(x, threshold=limit.get("threshold", 0.999),
                               min_run=int(limit.get("min_run", 3)))
        report.details["clipping"] = asdict(stats)
        return judge(gate, float(stats.clipped_runs), {"max": limit["max"]},
                     f"sample peak {stats.sample_peak_dbfs:.2f} dBFS")

    if gate == "audio.dc_offset_dbfs":
        x, _ = samples()
        return judge(gate, audio.dc_offset_dbfs(x), limit)

    if gate in ("audio.stereo_correlation", "audio.mono_fold_loss_db"):
        x, _ = samples()
        st = audio.stereo(x)
        if st is None:
            return GateResult(gate, SKIP, None, unit, _limit_text(limit), None,
                              f"not stereo ({x.shape[1]} channel(s))")
        report.details["stereo"] = asdict(st)
        value = st.correlation if gate == "audio.stereo_correlation" else st.mono_fold_loss_db
        return judge(gate, value, limit)

    if gate == "audio.thd_n_percent":
        x, sr = samples()
        res = audio.thd_n(x, sr, fundamental_hz=limit.get("fundamental_hz"))
        report.details["thd_n"] = asdict(res)
        return judge(gate, res.thd_n_percent, {"max": limit["max"]},
                     f"fundamental {res.fundamental_hz:.1f} Hz, {res.thd_n_db:.1f} dB")

    if gate == "video.black_segment_s":
        segs = lazy.get("black", lambda: video.black_segments(
            path, picture_threshold=limit.get("picture_threshold", 0.98),
            pixel_threshold=limit.get("pixel_threshold", 0.10)))
        report.details["black_segments"] = [s.as_dict() for s in segs]
        longest = max((s.duration_s for s in segs), default=0.0)
        note = f"{len(segs)} black run(s)" + (
            f", longest starts at {max(segs, key=lambda s: s.duration_s).start_s:.2f}s" if segs else "")
        return judge(gate, longest, limit, note)

    if gate == "video.freeze_segment_s":
        min_d = max(0.04, min(0.1, limit["max"]))
        segs = lazy.get("freeze", lambda: video.freeze_segments(
            path, min_duration_s=min_d, noise_db=limit.get("noise_db", -60.0)))
        report.details["freeze_segments"] = [s.as_dict() for s in segs]
        longest = max((s.duration_s for s in segs), default=0.0)
        note = f"{len(segs)} frozen run(s)" + (
            f", longest starts at {max(segs, key=lambda s: s.duration_s).start_s:.2f}s" if segs else "")
        return judge(gate, longest, limit, note)

    if gate in ("video.psnr_db", "video.ssim", "video.vmaf"):
        if not reference:
            return GateResult(gate, SKIP, None, unit, _limit_text(limit), None,
                              "needs --reference")
        if gate == "video.vmaf" and not video.vmaf_available():
            return GateResult(gate, SKIP, None, unit, _limit_text(limit), None,
                              "this ffmpeg was built without libvmaf")
        fn = {"video.psnr_db": video.psnr, "video.ssim": video.ssim, "video.vmaf": video.vmaf}[gate]
        value = lazy.get(gate, lambda: fn(path, reference))
        report.details[gate.split(".", 1)[1]] = value
        return judge(gate, value, limit)

    if gate.startswith("sync."):
        search = limit.get("max_search_ms", 400.0)
        res = lazy.get("sync", lambda: sync.measure_sync(path, max_offset_ms=search))
        report.details["sync"] = {"offset_ms": res.offset_ms, "confidence": round(res.confidence, 3),
                                  "events": res.events, "drift_ms": res.drift_ms,
                                  "event_offsets_ms": res.event_offsets_ms}
        direction = ("audio late" if res.offset_ms > 0 else
                     "audio early" if res.offset_ms < 0 else "in sync")
        note = f"offset {res.offset_ms:+.0f} ms ({direction}), {res.events} events"
        if gate == "sync.audio_lead_ms":
            return judge(gate, max(0.0, -res.offset_ms), {"max": limit["max"]}, note)
        if gate == "sync.audio_lag_ms":
            return judge(gate, max(0.0, res.offset_ms), {"max": limit["max"]}, note)
        return judge(gate, res.drift_ms, limit, note)

    raise MediaError(f"gate {gate} is not implemented")
