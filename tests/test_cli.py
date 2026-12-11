"""End-to-end CLI behaviour: verdicts, exit codes and JSON output."""

from __future__ import annotations

import json

import numpy as np
import pytest

from av_spec_gate.cli import main
from av_spec_gate.spec import SpecError, list_presets, load_spec, load_specs
from av_spec_gate.sync import make_sync_pattern
from conftest import db_to_amp, ffmpeg, sine, write_wav


def run_cli(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture(scope="session")
def youtube_ok(media):
    tone = sine(1000, 10.0, db_to_amp(-14.0))
    return str(write_wav(media / "yt_ok.wav", np.column_stack([tone, tone])))


@pytest.fixture(scope="session")
def youtube_hot(media):
    # A sine driven 6 dB into a hard clip at full scale: too loud, clipped, and its
    # true peak is at or above 0 dBTP.
    tone = np.clip(sine(1000, 10.0, 2.0), -1.0, 1.0)
    return str(write_wav(media / "yt_hot.wav", np.column_stack([tone, tone])))


def test_passing_file_exits_0(capsys, youtube_ok):
    code, out, _ = run_cli(capsys, "check", youtube_ok, "--spec", "youtube")
    assert code == 0
    assert "RESULT: PASS" in out
    assert "FAIL" not in out


def test_failing_file_exits_1_and_says_by_how_much(capsys, youtube_hot):
    code, out, _ = run_cli(capsys, "check", youtube_hot, "--spec", "youtube")
    assert code == 1
    assert "RESULT: FAIL" in out
    assert "audio.true_peak_dbtp" in out and "over by" in out
    assert "audio.integrated_lufs" in out and "outside tolerance by" in out


def test_json_report_structure(capsys, youtube_hot):
    code, out, _ = run_cli(capsys, "check", youtube_hot, "--spec", "youtube", "--json")
    assert code == 1
    data = json.loads(out)
    assert data["result"] == "FAIL" and data["exit_code"] == 1
    gates = {g["gate"]: g for g in data["gates"]}
    tp = gates["audio.true_peak_dbtp"]
    assert tp["status"] == "FAIL"
    assert tp["margin"] == pytest.approx(tp["measured"] - (-1.0), abs=1e-3)
    assert gates["audio.clipped_runs"]["status"] == "FAIL"
    assert gates["audio.stereo_correlation"]["status"] == "PASS"


def test_missing_file_exits_2(capsys, tmp_path):
    code, _, err = run_cli(capsys, "check", str(tmp_path / "nope.wav"), "--spec", "youtube")
    assert code == 2
    assert "file not found" in err


def test_unknown_preset_exits_2(capsys, youtube_ok):
    code, _, err = run_cli(capsys, "check", youtube_ok, "--spec", "not-a-preset")
    assert code == 2
    assert "no preset or file" in err


def test_audio_spec_on_video_without_audio_fails(capsys, media):
    path = media / "silent_video.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x120:r=25:d=1", "-c:v", "libx264", str(path))
    code, out, _ = run_cli(capsys, "check", str(path), "--spec", "podcast")
    assert code == 1
    assert "no audio stream" in out


def test_reference_gates_skip_without_reference_and_strict_turns_skip_into_fail(capsys, media):
    path = media / "plain.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x120:r=25:d=2", "-c:v", "libx264", str(path))
    code, out, _ = run_cli(capsys, "check", str(path), "--spec", "video-qc")
    assert code == 0
    assert "needs --reference" in out
    code, _, _ = run_cli(capsys, "check", str(path), "--spec", "video-qc", "--strict")
    assert code == 1


def test_reference_comparison_fails_degraded_copy(capsys, media):
    ref = media / "cli_ref.mkv"
    bad = media / "cli_bad.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=2", "-c:v", "ffv1", str(ref))
    ffmpeg("-i", str(ref), "-c:v", "libx264", "-crf", "51", "-pix_fmt", "yuv420p", str(bad))
    code, out, _ = run_cli(capsys, "check", str(bad), "--spec", "video-qc",
                           "--reference", str(ref), "--json")
    data = json.loads(out)
    gates = {g["gate"]: g for g in data["gates"]}
    assert code == 1
    assert gates["video.psnr_db"]["status"] == "FAIL"
    assert gates["video.ssim"]["status"] == "FAIL"
    assert gates["video.vmaf"]["status"] in ("FAIL", "PASS", "SKIP")


def test_sync_gate_pass_and_fail(capsys, media):
    good = make_sync_pattern(str(media / "cli_sync_ok.mkv"), offset_ms=20, duration_s=5)
    late = make_sync_pattern(str(media / "cli_sync_late.mkv"), offset_ms=100, duration_s=5)
    early = make_sync_pattern(str(media / "cli_sync_early.mkv"), offset_ms=-50, duration_s=5)
    assert run_cli(capsys, "check", good, "--spec", "sync-r37")[0] == 0
    code, out, _ = run_cli(capsys, "check", late, "--spec", "sync-r37")
    assert code == 1 and "sync.audio_lag_ms" in out and "over by 40.00 ms" in out
    code, out, _ = run_cli(capsys, "check", early, "--spec", "sync-r37")
    assert code == 1 and "over by 10.00 ms" in out


def test_sync_gate_without_pattern_is_error_exit_2(capsys, media):
    path = media / "cli_nopattern.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x120:r=25:d=2",
           "-f", "lavfi", "-i", "anoisesrc=d=2:a=0.1:r=48000",
           "-c:v", "libx264", "-c:a", "pcm_s16le", "-shortest", str(path))
    code, out, _ = run_cli(capsys, "check", str(path), "--spec", "sync-r37")
    assert code == 2
    assert "ERROR" in out


def test_make_sync_pattern_command(capsys, media):
    out_path = media / "cli_made.mkv"
    code, out, _ = run_cli(capsys, "make-sync-pattern", str(out_path), "--offset-ms", "33",
                           "--duration", "4")
    assert code == 0 and out_path.exists()


# --- spec loading -------------------------------------------------------------

def test_all_presets_load():
    names = list_presets()
    assert {"youtube", "podcast", "ebu-r128", "atsc-a85", "video-qc", "sync-r37"} <= set(names)
    for name in names:
        assert load_spec(name).gates


def test_preset_values_match_cited_standards():
    assert load_spec("youtube").gates["audio.integrated_lufs"] == {"target": -14.0, "tolerance": 1.0}
    assert load_spec("youtube").gates["audio.true_peak_dbtp"] == {"max": -1.0}
    assert load_spec("podcast").gates["audio.integrated_lufs"] == {"target": -16.0, "tolerance": 1.0}
    assert load_spec("ebu-r128").gates["audio.integrated_lufs"]["target"] == -23.0
    assert load_spec("ebu-r128").gates["audio.true_peak_dbtp"] == {"max": -1.0}
    assert load_spec("atsc-a85").gates["audio.integrated_lufs"] == {"target": -24.0, "tolerance": 2.0}
    assert load_spec("atsc-a85").gates["audio.true_peak_dbtp"] == {"max": -2.0}
    assert load_spec("sync-r37").gates["sync.audio_lead_ms"] == {"max": 40.0}
    assert load_spec("sync-r37").gates["sync.audio_lag_ms"] == {"max": 60.0}


def test_combined_specs_later_wins(tmp_path):
    custom = tmp_path / "loose.yaml"
    custom.write_text("audio:\n  true_peak_dbtp: {max: 0.0}\n")
    spec = load_specs(["youtube", str(custom)])
    assert spec.gates["audio.true_peak_dbtp"] == {"max": 0.0}
    assert spec.gates["audio.integrated_lufs"]["target"] == -14.0


@pytest.mark.parametrize("body, message", [
    ("audio:\n  loudnes: {max: 1}\n", "unknown gate"),
    ("audio:\n  integrated_lufs: {target: -14}\n", "no tolerance"),
    ("audio:\n  true_peak_dbtp: {min: -1}\n", "unsupported keys"),
    ("audio:\n  true_peak_dbtp: {max: loud}\n", "must be a number"),
    ("speed: {}\n", "unknown top-level"),
])
def test_invalid_specs_are_rejected(tmp_path, body, message):
    bad = tmp_path / "bad.yaml"
    bad.write_text(body)
    with pytest.raises(SpecError, match=message):
        load_spec(str(bad))


def test_unexpected_crash_exits_2_not_1(capsys, monkeypatch, youtube_ok):
    import av_spec_gate.cli as cli

    def boom(*args, **kwargs):
        raise RuntimeError("simulated bug")

    monkeypatch.setattr(cli, "run_checks", boom)
    code, _, err = run_cli(capsys, "check", youtube_ok, "--spec", "youtube")
    assert code == 2
    assert "internal error" in err
