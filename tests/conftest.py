"""Shared helpers. All test media is generated here, from numpy or ffmpeg's lavfi sources."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

SR = 48000

if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
    pytest.exit("ffmpeg and ffprobe must be on PATH to run the tests", returncode=2)


def write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> Path:
    """Write float samples, shape (n,) or (n, channels), to a 32-bit float WAV."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(x.shape[1]),
         "-i", "-", "-c:a", "pcm_f32le", str(path)],
        input=x.tobytes(), check=True,
    )
    return path


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", *args], check=True)


def sine(freq: float, seconds: float, amp: float, sr: int = SR, phase: float = 0.0) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t + phase)


def db_to_amp(db: float) -> float:
    return 10.0 ** (db / 20.0)


@pytest.fixture(scope="session")
def media(tmp_path_factory):
    """A directory for generated media shared across the whole test session."""
    return tmp_path_factory.mktemp("media")
