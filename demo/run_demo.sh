#!/usr/bin/env bash
# Builds a clean test deliverable, damages a copy of it in known ways, and runs
# av-spec-gate on both so you can see the PASS and the FAIL report side by side.
# Everything is generated with ffmpeg; no outside media is used.
set -u

cd "$(dirname "$0")"
OUT=out
mkdir -p "$OUT"
if command -v av-spec-gate >/dev/null 2>&1; then GATE=av-spec-gate; else GATE="python3 -m av_spec_gate"; fi
ERRORS=0
FF="ffmpeg -hide_banner -v error -y -nostdin"

echo "== building test media in demo/$OUT =="

# Lossless reference picture: 10 s of the testsrc2 pattern.
$FF -f lavfi -i "testsrc2=s=640x360:r=25:d=10" -c:v ffv1 -pix_fmt yuv420p "$OUT/reference.mkv"

# Clean deliverable: the reference encoded at good quality, with a three-tone chord
# set to about -14 LUFS.
CHORD="aevalsrc=exprs='0.12*(sin(2*PI*220*t)+sin(2*PI*277*t)+sin(2*PI*330*t))':s=48000:c=stereo:d=10"
$FF -i "$OUT/reference.mkv" -f lavfi -i "$CHORD" \
    -map 0:v -map 1:a -c:v libx264 -crf 16 -pix_fmt yuv420p -c:a aac -b:a 256k -shortest \
    "$OUT/clean.mp4"

# Damaged copy: audio pushed 12 dB into a hard clip, 1 s of black at 4 s, a 1.5 s
# freeze at 6 s, and a very low bitrate picture.
$FF -i "$OUT/clean.mp4" \
    -filter_complex "[0:v]drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(t,4,4.99)',split[a][b];[a][b]freezeframes=first=150:last=187:replace=150[v]" \
    -map "[v]" -map 0:a -c:v libx264 -crf 42 -pix_fmt yuv420p \
    -af "volume=12dB,asoftclip=type=hard" -c:a aac -b:a 256k \
    "$OUT/damaged.mp4"

# A/V sync test pattern, then a copy whose audio is shifted 80 ms late.
$GATE make-sync-pattern "$OUT/sync_ok.mp4" --duration 10 >/dev/null
$FF -i "$OUT/sync_ok.mp4" -itsoffset 0.080 -i "$OUT/sync_ok.mp4" \
    -map 0:v -map 1:a -c copy "$OUT/sync_late.mp4"

run() {
    echo
    echo "\$ av-spec-gate $*"
    $GATE "$@"
    local code=$?
    echo "(exit code $code)"
    if [ "$code" -ge 2 ]; then ERRORS=$((ERRORS + 1)); fi
}

echo
echo "== 1. clean deliverable =="
run check "$OUT/clean.mp4" --spec youtube --spec video-qc --reference "$OUT/reference.mkv"

echo
echo "== 2. damaged deliverable =="
run check "$OUT/damaged.mp4" --spec youtube --spec video-qc --reference "$OUT/reference.mkv"

echo
echo "== 3. sync pattern, in sync =="
run check "$OUT/sync_ok.mp4" --spec sync-r37

echo
echo "== 4. sync pattern, audio 80 ms late =="
run check "$OUT/sync_late.mp4" --spec sync-r37

# The demo is expected to show failures; it only fails itself if a check errored.
[ "$ERRORS" -eq 0 ]
