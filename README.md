# av-spec-gate

Check an audio or video file against a delivery spec and get a pass or fail per gate,
with the measured value, the limit, and how far it missed. The exit code is 0 for pass,
1 for fail and 2 for error, so it drops into CI as a gate on rendered media.

It measures:

- **Audio:** integrated loudness (LUFS), true peak (dBTP), loudness range, clipped
  sample runs, DC offset, stereo correlation and mono fold-down loss, and THD+N on a
  sine test tone.
- **Video:** runs of black frames, runs of frozen frames, and with a reference file:
  PSNR, SSIM, and VMAF when your ffmpeg has libvmaf.
- **A/V sync:** the audio offset on a flash and beep test pattern, measured by
  cross-correlation, plus a command that generates the pattern.

Every gate has a test that builds synthetic media with a known answer and checks the
tool recovers it. No outside audio or video is used anywhere in this repo.

## Install

Needs Python 3.10 or newer and `ffmpeg` / `ffprobe` on your PATH.

```bash
git clone <this repo>
cd av-spec-gate
python -m pip install --upgrade pip   # editable installs need pip 21.3 or newer
python -m pip install -e .            # or: pip install -e ".[test]" to run the tests
av-spec-gate presets
```

## One-minute example

```bash
bash demo/run_demo.sh
```

The demo builds a clean 10 second test deliverable, then a damaged copy: audio pushed
12 dB into a hard clip, one second of black at 4 s, a 1.5 second freeze at 6 s, and a
very low bitrate picture. It also makes a sync test pattern and a copy with the audio
shifted 80 ms late. Real output from a run on macOS with ffmpeg 8.1:

```
== 2. damaged deliverable ==

$ av-spec-gate check out/damaged.mp4 --spec youtube --spec video-qc --reference out/reference.mkv
av-spec-gate 0.1.0
file:      out/damaged.mp4
reference: out/reference.mkv
spec:      youtube + video-qc

  FAIL   audio.integrated_lufs         -3.40 LUFS   limit -14 +/- 1        outside tolerance by 9.60 LU
  FAIL   audio.true_peak_dbtp           0.00 dBTP   limit <= -1            over by 1.00 dB
  FAIL   audio.clipped_runs               14 runs   limit <= 0             over by 14; sample peak 0.01 dBFS
  PASS   audio.dc_offset_dbfs        -109.17 dBFS   limit <= -50
  PASS   audio.stereo_correlation          1.0000   limit >= 0
  FAIL   video.black_segment_s             1.00 s   limit <= 0.5           over by 0.50 s; 1 black run(s), longest starts at 4.00s
  FAIL   video.freeze_segment_s            1.52 s   limit <= 1             over by 0.52 s; 2 frozen run(s), longest starts at 6.00s
  FAIL   video.psnr_db                   16.71 dB   limit >= 35            under by 18.29 dB
  FAIL   video.ssim                        0.8771   limit >= 0.95          under by 0.07
  SKIP   video.vmaf                             -   limit >= 80            this ffmpeg was built without libvmaf

RESULT: FAIL  (2 passed, 7 failed, 1 skipped, 0 errors)
(exit code 1)

== 4. sync pattern, audio 80 ms late ==

$ av-spec-gate check out/sync_late.mp4 --spec sync-r37
av-spec-gate 0.1.0
file:      out/sync_late.mp4
spec:      sync-r37

  PASS   sync.audio_lead_ms         0.00 ms   limit <= 40            offset +79 ms (audio late), 9 events
  FAIL   sync.audio_lag_ms         79.00 ms   limit <= 60            over by 19.00 ms; offset +79 ms (audio late), 9 events
  PASS   sync.drift_ms              0.00 ms   limit <= 20            offset +79 ms (audio late), 9 events

RESULT: FAIL  (2 passed, 1 failed, 0 skipped, 0 errors)
(exit code 1)
```

VMAF shows SKIP because the ffmpeg used for that run was built without libvmaf. With
`--strict`, any SKIP counts as a failure.

`--json` prints the same verdicts plus the raw measurements (all black and freeze
segments, per-event sync offsets, loudness range) for scripts.

## Usage

```
av-spec-gate check FILE --spec PRESET_OR_YAML [--spec ...] [--reference REF] [--json] [--strict]
av-spec-gate presets                   # list built-in presets
av-spec-gate gates                     # list every gate a spec can use
av-spec-gate make-sync-pattern OUT.mp4 [--offset-ms N] [--duration S] [--fps N]
```

`--spec` can be repeated; later specs override earlier ones gate by gate. A spec file
looks like this:

```yaml
name: my-delivery
audio:
  integrated_lufs: {target: -16.0, tolerance: 1.0}
  true_peak_dbtp: {max: -1.0}
  stereo_correlation: {min: 0.0}
video:
  black_segment_s: {max: 0.5}
  ssim: {min: 0.97}
sync:
  audio_lead_ms: {max: 40}
  audio_lag_ms: {max: 60}
```

Unknown gates, missing tolerances and non-numeric limits are rejected with exit code 2.

Exit codes: 0 when every gate passes or is skipped, 1 when any gate fails, 2 when the
file cannot be read, the spec is invalid, or a measurement could not be made. If a run
has both a failure and an error, the error wins (exit 2).

## Presets

| Preset | Integrated loudness | True peak | Other gates | Source |
|---|---|---|---|---|
| `youtube` | -14 LUFS, +/- 1 | -1 dBTP | clipping, DC, stereo correlation | YouTube publishes no figure; -14 LUFS is its measured playback reference. -1 dBTP from AES TD1008 |
| `podcast` | -16 LKFS, +/- 1 | -1 dBTP | clipping, DC | Apple Podcasts audio requirements |
| `ebu-r128` | -23.0 LUFS, +/- 0.2 | -1 dBTP | clipping, DC | EBU R 128 (v5, 2023); +/- 0.2 LU is its QC measurement allowance, use 1.0 for live |
| `atsc-a85` | -24 LKFS, +/- 2 | -2 dBTP | clipping, DC | ATSC A/85 as tabulated in ITU-R BS.2434-2018 |
| `video-qc` | | | black <= 0.5 s, freeze <= 1 s, PSNR >= 35 dB, SSIM >= 0.95, VMAF >= 80 | Tool defaults, not a standard |
| `sync-r37` | | | audio early <= 40 ms, late <= 60 ms, drift <= 20 ms | EBU R37-2007 Table 1 (drift is a tool default) |
| `tone-1k` | | | THD+N <= 0.1 % on a 1 kHz tone | Tool default |

Clipping, DC offset and stereo correlation limits in the loudness presets are tool
defaults (no clipped runs, DC below -50 dBFS, correlation at or above 0). Each preset
file in `src/av_spec_gate/presets/` lists its sources. Check them against your actual
delivery contract: broadcasters and platforms often set their own numbers.

## How each gate measures

| Gate | Method |
|---|---|
| `audio.integrated_lufs`, `audio.loudness_range_lu` | ffmpeg `ebur128` filter (ITU-R BS.1770 K-weighting and gating, EBU Tech 3342 range). |
| `audio.true_peak_dbtp` | ffmpeg `ebur128=peak=true` (oversampled peak, printed in 0.1 dB steps). The tests check it against a 32x oversampled scipy reference. |
| `audio.clipped_runs` | Runs of 3 or more consecutive samples at or above 0.999 of full scale, per channel. Both numbers can be set in the spec. |
| `audio.dc_offset_dbfs` | Largest per-channel mean, in dBFS. |
| `audio.stereo_correlation` | Pearson correlation of left and right over the whole file. 1 is mono, 0 is uncorrelated, negative means out of phase. Skipped for non-stereo files. |
| `audio.mono_fold_loss_db` | RMS of (L+R)/2 compared with the louder channel: 0 dB for identical channels, about -3 dB for uncorrelated ones, very negative when a channel is inverted. |
| `audio.thd_n_percent` | First channel, 10 % trimmed from each end, 4-term Blackman-Harris window, FFT. The fundamental and 6 bins either side are removed; THD+N is the square root of what remains over the total, within 20 Hz to 20 kHz. Only meaningful on a sine test tone. |
| `video.black_segment_s` | ffmpeg `blackdetect` (98 % of pixels below 10 % luma), longest run. |
| `video.freeze_segment_s` | ffmpeg `freezedetect` at -60 dB noise tolerance, longest run. A freeze that lasts to the end of the file ends at the container duration. |
| `video.psnr_db`, `video.ssim`, `video.vmaf` | ffmpeg `psnr`, `ssim` and `libvmaf` filters. The file under test is scaled to the reference size and both start at timestamp 0. PSNR is the YUV average; SSIM is the `All` value; VMAF is the pooled mean. |
| `sync.*` | Mean luma per frame (on each frame's real timestamp) and the audio RMS envelope are put on a 1 ms grid; the lag with the highest cross-correlation within +/- 400 ms is the offset. Positive means audio is late. Each flash is also paired with its nearest beep; the spread of those offsets is the drift. If fewer than two events are found or the correlation is below 0.5, the gate reports ERROR rather than guess. |

### A note on true peak at file edges

A tone that starts or stops at full level with no fade rings when it is reconstructed,
the same way a DAC output would, and that overshoot is part of its true peak. In
testing, an abrupt 15 kHz sine read 0.8 dB above its steady-state peak for this reason.
That is correct behaviour, but it means test tones meant to measure a steady-state peak
need short fades, which is what the tests do.

## Making a sync test pattern

```bash
av-spec-gate make-sync-pattern pattern.mp4              # in sync
av-spec-gate make-sync-pattern late.mp4 --offset-ms 80   # inject 80 ms audio delay
```

The pattern follows the flash and blip idea in EBU R37: a black picture with one frame
of white once a second, and a 1 kHz beep of the same length. `.mp4` output uses H.264
and AAC; other extensions use H.264 and PCM. Run it through the system you want to
test (encoder, transcoder, player capture, streaming chain), then check the result
with `--spec sync-r37`.

## Running the tests

```bash
pip install -e ".[test]"
pytest
```

The tests generate everything they use with numpy and ffmpeg's lavfi sources. Some
known answers they check:

- A stereo 1 kHz sine at -20 dBFS reads -20.0 LUFS (+/- 0.1), and the mono version
  reads 3 LU lower.
- Integrated loudness agrees with pyloudnorm, an independent BS.1770 implementation,
  within 0.2 LU on band-limited noise with a quiet middle section.
- A sine at a quarter of the sample rate, 45 degrees off the sample grid and scaled to
  a 0 dBFS sample peak, reads +3.0 dBTP (+/- 0.15), and true peak on sines from 1 kHz
  to 18 kHz agrees with a 32x oversampled scipy reference within 0.15 dB.
- A 1 % second harmonic reads 1.0 % THD+N; white noise of known power reads within 5 %
  of the value computed from that power.
- A one second black run and a 1.52 second freeze inserted at known times are found
  within one frame.
- Sync offsets injected at -200, -30, 0, 45 and 120 ms (PCM) and 0 and 70 ms (AAC in
  MP4) are recovered within 2 ms.

The GitHub Actions workflow in `.github/workflows/test.yml` installs ffmpeg on Ubuntu
and runs the tests and the demo.

## Limits and known gaps

- Loudness presets measure the full mix. ATSC A/85 prefers measuring the anchor
  element (usually dialogue); there is no dialogue gating here.
- The sync gate only works on the flash and beep pattern. It does not estimate lip
  sync on normal programme material. It assumes the offset is under 400 ms; with the
  default one second period, larger offsets would pair a beep with the wrong flash.
- Black and freeze detection cannot tell intended content (a fade, a title card) from
  a defect. Tune the limits or skip those gates for such material.
- PSNR and SSIM compare frames in order from the start of each file. A reference with
  a different frame rate or an offset start will give low scores; align them first.
- VMAF needs an ffmpeg built with libvmaf. Without it the gate reports SKIP. The VMAF
  path has not been exercised on a libvmaf build in this repo's tests.
- Only the first audio stream and the first video stream are checked.
- THD+N assumes a single steady sine. It is not a programme-material metric.
- No banding, colour range or caption checks yet.

## License

MIT. See `LICENSE`.
