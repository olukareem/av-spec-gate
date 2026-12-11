"""Audio gates against signals whose correct answer is known in advance."""

from __future__ import annotations

import math

import numpy as np
import pytest

from av_spec_gate import audio
from av_spec_gate.ffmpeg import decode_audio
from conftest import SR, db_to_amp, sine, write_wav


# --- loudness -------------------------------------------------------------

def test_stereo_1k_sine_at_minus_20_dbfs_reads_minus_20_lufs(media):
    # BS.1770 is calibrated so a 1 kHz sine at X dBFS peak in both channels of a stereo
    # file reads X LUFS (the -0.691 constant cancels the K-filter gain at 1 kHz).
    tone = sine(1000, 10.0, db_to_amp(-20.0))
    path = write_wav(media / "sine_m20_stereo.wav", np.column_stack([tone, tone]))
    loud = audio.measure_loudness(str(path))
    assert loud.integrated_lufs == pytest.approx(-20.0, abs=0.1)
    assert loud.true_peak_dbtp == pytest.approx(-20.0, abs=0.1)
    assert loud.loudness_range_lu == pytest.approx(0.0, abs=0.1)


def test_mono_sine_reads_3_lu_lower_than_stereo(media):
    # A mono file is one channel in BS.1770, so it carries half the power of the
    # stereo case above: 3.01 LU lower.
    tone = sine(1000, 10.0, db_to_amp(-20.0))
    path = write_wav(media / "sine_m20_mono.wav", tone)
    loud = audio.measure_loudness(str(path))
    assert loud.integrated_lufs == pytest.approx(-23.0, abs=0.1)


def test_integrated_loudness_matches_independent_meter(media):
    """Cross-check ffmpeg's meter against pyloudnorm on band-limited noise with level changes."""
    pyln = pytest.importorskip("pyloudnorm")
    from scipy.signal import butter, sosfilt

    rng = np.random.default_rng(1234)
    n = SR * 12
    noise = rng.standard_normal((n, 2))
    sos = butter(4, [100, 8000], btype="bandpass", fs=SR, output="sos")
    noise = sosfilt(sos, noise, axis=0)
    env = np.ones(n)
    env[SR * 4: SR * 8] = db_to_amp(-12.0)  # a quieter middle section
    x = 0.1 * noise * env[:, None]
    path = write_wav(media / "noise_varied.wav", x)
    ours = audio.measure_loudness(str(path)).integrated_lufs
    ref = pyln.Meter(SR).integrated_loudness(x.astype(np.float32).astype(np.float64))
    assert ours == pytest.approx(ref, abs=0.2)


def fade(x: np.ndarray, ms: float = 50.0, sr: int = SR) -> np.ndarray:
    """Raised-cosine fade in and out. A tone that starts or stops abruptly rings when it
    is reconstructed, and that overshoot is a real part of its true peak, so tests that
    want the steady-state peak fade the edges."""
    n = int(sr * ms / 1000)
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
    y = x.copy()
    y[:n] *= w
    y[-n:] *= w[::-1]
    return y


def test_true_peak_finds_intersample_peak(media):
    # A sine at a quarter of the sample rate with a 45 degree phase never lands a sample
    # on its crest: the samples sit at 0.7071 of the true amplitude. Scale so the sample
    # peak is exactly 0 dBFS; the true peak is then +3.01 dBTP.
    x = fade(sine(SR / 4, 5.0, 1.0, phase=math.pi / 4))
    x = x / np.max(np.abs(x))
    path = write_wav(media / "isp.wav", np.column_stack([x, x]))
    loud = audio.measure_loudness(str(path))
    assert loud.true_peak_dbtp == pytest.approx(3.01, abs=0.15)
    samples, _ = decode_audio(str(path))
    assert audio.clipping(samples).sample_peak_dbfs == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("freq, phase", [(997, 0.0), (5000, 0.3), (10000, 0.7), (15000, 0.2), (18000, 0.5)])
def test_true_peak_matches_32x_oversampled_reference(media, freq, phase):
    """ffmpeg's true peak agrees with a 32x scipy polyphase resample within 0.15 dB
    (ffmpeg prints 0.1 dB steps). The sample peak is lower than both at high frequencies."""
    from scipy.signal import resample_poly

    x = fade(sine(freq, 3.0, 0.5, phase=phase))
    ref = 20 * math.log10(float(np.max(np.abs(resample_poly(x, 32, 1)))))
    path = write_wav(media / f"tp_{freq}.wav", np.column_stack([x, x]))
    assert audio.measure_loudness(str(path)).true_peak_dbtp == pytest.approx(ref, abs=0.15)


# --- clipping, DC, stereo ---------------------------------------------------

def test_hard_clipped_sine_has_clipped_runs_clean_sine_has_none():
    clean = sine(997, 1.0, 0.5)[:, None]
    clipped = np.clip(sine(997, 1.0, 2.0), -1.0, 1.0)[:, None]
    assert audio.clipping(clean).clipped_runs == 0
    stats = audio.clipping(clipped)
    # one flat top and one flat bottom per cycle
    assert stats.clipped_runs == pytest.approx(2 * 997, rel=0.01)


def test_dc_offset_reads_known_level():
    x = (sine(1000, 1.0, 0.25) + 0.05)[:, None]
    assert audio.dc_offset_dbfs(x) == pytest.approx(20 * math.log10(0.05), abs=0.05)
    assert audio.dc_offset_dbfs(sine(1000, 1.0, 0.25)[:, None]) < -100


def test_stereo_correlation_identical_inverted_uncorrelated():
    rng = np.random.default_rng(7)
    a = rng.standard_normal(SR) * 0.1
    b = rng.standard_normal(SR) * 0.1

    same = audio.stereo(np.column_stack([a, a]))
    assert same.correlation == pytest.approx(1.0, abs=1e-6)
    assert same.mono_fold_loss_db == pytest.approx(0.0, abs=1e-6)

    inverted = audio.stereo(np.column_stack([a, -a]))
    assert inverted.correlation == pytest.approx(-1.0, abs=1e-6)
    assert inverted.mono_fold_loss_db < -90  # cancels completely in mono

    wide = audio.stereo(np.column_stack([a, b]))
    assert abs(wide.correlation) < 0.02
    assert wide.mono_fold_loss_db == pytest.approx(-3.0, abs=0.15)

    assert audio.stereo(a[:, None]) is None


# --- THD+N -------------------------------------------------------------------

def test_thd_n_of_clean_sine_is_tiny(media):
    path = write_wav(media / "tone_clean.wav", sine(1000, 2.0, 0.5))
    x, sr = decode_audio(str(path))
    res = audio.thd_n(x, sr)
    assert res.fundamental_hz == pytest.approx(1000.0, abs=0.5)
    assert res.thd_n_percent < 0.001


def test_thd_n_with_one_percent_second_harmonic():
    x = sine(1000, 2.0, 0.5) + sine(2000, 2.0, 0.005)
    res = audio.thd_n(x[:, None], SR, fundamental_hz=1000)
    # residual / total = 0.005 / sqrt(0.5^2 + 0.005^2), about 0.99995 %
    assert res.thd_n_percent == pytest.approx(1.0, abs=0.01)


def test_thd_n_with_known_white_noise():
    rng = np.random.default_rng(42)
    amp, sigma = 0.5, 0.002
    x = sine(1000, 4.0, amp) + rng.standard_normal(SR * 4) * sigma
    res = audio.thd_n(x[:, None], SR)
    # Only noise inside the 20 Hz to 20 kHz band counts, and white noise spreads its
    # power evenly up to Nyquist (24 kHz).
    noise_in_band = sigma ** 2 * (20000 - 20) / (SR / 2)
    expected = 100 * math.sqrt(noise_in_band / (amp ** 2 / 2 + noise_in_band))
    assert res.thd_n_percent == pytest.approx(expected, rel=0.05)


def test_thd_n_of_clipped_sine_is_large():
    x = np.clip(sine(1000, 2.0, 1.5), -1, 1)
    res = audio.thd_n(x[:, None], SR)
    assert res.thd_n_percent > 5.0
