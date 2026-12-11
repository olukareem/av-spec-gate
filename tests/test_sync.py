"""A/V sync measurement on generated flash and beep patterns with injected offsets."""

from __future__ import annotations

import pytest

from av_spec_gate.ffmpeg import MediaError
from av_spec_gate.sync import make_sync_pattern, measure_sync
from conftest import ffmpeg

TOLERANCE_MS = 2.0  # the analysis grid is 1 ms


@pytest.mark.parametrize("offset_ms", [0, 45, -30, 120, -200])
def test_injected_offset_is_recovered_pcm(media, offset_ms):
    path = make_sync_pattern(str(media / f"sync_{offset_ms}.mkv"), offset_ms=offset_ms, duration_s=6)
    res = measure_sync(path)
    assert res.offset_ms == pytest.approx(offset_ms, abs=TOLERANCE_MS)
    assert res.events >= 4
    assert res.drift_ms <= TOLERANCE_MS


@pytest.mark.parametrize("offset_ms", [0, 70])
def test_injected_offset_is_recovered_through_aac(media, offset_ms):
    # AAC adds encoder delay; the mp4 edit list must cancel it for this to pass.
    path = make_sync_pattern(str(media / f"sync_{offset_ms}.mp4"), offset_ms=offset_ms, duration_s=6)
    res = measure_sync(path)
    assert res.offset_ms == pytest.approx(offset_ms, abs=TOLERANCE_MS)


def test_other_frame_rate(media):
    path = make_sync_pattern(str(media / "sync_30fps.mkv"), offset_ms=-17, duration_s=6, fps=30)
    assert measure_sync(path).offset_ms == pytest.approx(-17, abs=TOLERANCE_MS)


def test_file_without_pattern_is_an_error(media):
    path = media / "no_pattern.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=3",
           "-f", "lavfi", "-i", "anoisesrc=d=3:a=0.1:r=48000",
           "-c:v", "libx264", "-c:a", "pcm_s16le", "-shortest", str(path))
    with pytest.raises(MediaError):
        measure_sync(str(path))
