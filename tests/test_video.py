"""Video gates against generated clips with defects at known positions."""

from __future__ import annotations

import math

import pytest

from av_spec_gate import video
from conftest import ffmpeg

FRAME = 1 / 25


@pytest.fixture(scope="session")
def clean_clip(media):
    path = media / "clean.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=4",
           "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(path))
    return str(path)


@pytest.fixture(scope="session")
def black_clip(media):
    # Frames from t=1.00 up to (not including) t=2.00 are painted black.
    path = media / "black.mkv"
    ffmpeg("-f", "lavfi", "-i",
           "testsrc2=s=320x240:r=25:d=4,"
           "drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(t,1,1.99)'",
           "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(path))
    return str(path)


@pytest.fixture(scope="session")
def freeze_clip(media):
    # Frames 25 to 62 are replaced by frame 25: frozen from t=1.00 to t=2.52.
    path = media / "freeze.mkv"
    ffmpeg("-filter_complex",
           "testsrc2=s=320x240:r=25:d=4,split[a][b];[a][b]freezeframes=first=25:last=62:replace=25",
           "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(path))
    return str(path)


@pytest.fixture(scope="session")
def reference_clip(media):
    path = media / "reference.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=2",
           "-c:v", "ffv1", "-pix_fmt", "yuv420p", str(path))
    return str(path)


@pytest.fixture(scope="session")
def degraded_clip(media, reference_clip):
    path = media / "degraded.mp4"
    ffmpeg("-i", reference_clip, "-c:v", "libx264", "-crf", "51", "-pix_fmt", "yuv420p", str(path))
    return str(path)


def test_clean_clip_has_no_black_or_freeze(clean_clip):
    assert video.black_segments(clean_clip) == []
    assert video.freeze_segments(clean_clip, min_duration_s=0.1) == []


def test_black_segment_found_at_known_position(black_clip):
    segs = video.black_segments(black_clip)
    assert len(segs) == 1
    assert segs[0].start_s == pytest.approx(1.0, abs=FRAME)
    assert segs[0].duration_s == pytest.approx(1.0, abs=FRAME)


def test_freeze_found_at_known_position(freeze_clip):
    segs = video.freeze_segments(freeze_clip, min_duration_s=0.1)
    assert len(segs) == 1
    assert segs[0].start_s == pytest.approx(1.0, abs=FRAME)
    assert segs[0].duration_s == pytest.approx(1.52, abs=FRAME)


def test_freeze_running_to_end_of_file_uses_file_duration(media):
    path = media / "freeze_tail.mkv"
    ffmpeg("-filter_complex",
           "testsrc2=s=320x240:r=25:d=4,split[a][b];[a][b]freezeframes=first=50:last=99:replace=50",
           "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(path))
    segs = video.freeze_segments(str(path), min_duration_s=0.1)
    assert len(segs) == 1
    assert segs[0].start_s == pytest.approx(2.0, abs=FRAME)
    assert segs[0].duration_s == pytest.approx(2.0, abs=2 * FRAME)


def test_psnr_ssim_identical_and_degraded(reference_clip, degraded_clip):
    assert math.isinf(video.psnr(reference_clip, reference_clip))
    assert video.ssim(reference_clip, reference_clip) == pytest.approx(1.0, abs=1e-6)
    p = video.psnr(degraded_clip, reference_clip)
    s = video.ssim(degraded_clip, reference_clip)
    assert 10.0 < p < 35.0
    assert 0.3 < s < 0.95


def test_vmaf_reports_none_or_a_score(reference_clip, degraded_clip):
    score = video.vmaf(degraded_clip, reference_clip)
    if video.vmaf_available():
        assert 0.0 <= score <= 100.0
    else:
        assert score is None
