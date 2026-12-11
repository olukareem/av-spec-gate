"""Command line entry point: ``av-spec-gate``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import List, Optional

from . import __version__
from .checks import ERROR, FAIL, PASS, SKIP, Report, run_checks
from .ffmpeg import MediaError
from .spec import GATES, SpecError, list_presets, load_specs
from .sync import make_sync_pattern


def _fmt(value: Optional[float], unit: str) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and math.isinf(value):
        text = "inf" if value > 0 else "-inf"
    elif unit in ("runs",):
        text = f"{value:.0f}"
    elif unit == "" and abs(value) <= 1.0:
        text = f"{value:.4f}"
    else:
        text = f"{value:.2f}"
    return f"{text} {unit}".strip()


def _miss_text(g) -> str:
    if g.status != FAIL or g.margin is None:
        return g.note
    # a difference between two levels is in LU or dB, not LUFS or dBFS
    unit = {"LUFS": "LU", "dBTP": "dB", "dBFS": "dB", "runs": "", "": ""}.get(g.unit, g.unit)
    amount = f"{g.margin:.0f}" if g.unit == "runs" else f"{g.margin:.2f}"
    word = "missed by"
    if g.limit.startswith("<="):
        word = "over by"
    elif g.limit.startswith(">="):
        word = "under by"
    elif "+/-" in g.limit:
        word = "outside tolerance by"
    miss = f"{word} {amount}{(' ' + unit) if unit else ''}"
    return f"{miss}; {g.note}" if g.note else miss


def format_text(report: Report, strict: bool = False) -> str:
    lines = [f"av-spec-gate {__version__}",
             f"file:      {report.file}"]
    if report.reference:
        lines.append(f"reference: {report.reference}")
    lines.append(f"spec:      {' + '.join(report.specs)}")
    lines.append("")
    width = max(len(g.gate) for g in report.gates) if report.gates else 10
    for g in report.gates:
        lines.append(
            f"  {g.status:<5}  {g.gate:<{width}}  {_fmt(g.measured, g.unit):>14}   "
            f"limit {g.limit:<16} {_miss_text(g) if g.status in (FAIL, PASS) else g.note}".rstrip())
    counts = {s: sum(1 for g in report.gates if g.status == s) for s in (PASS, FAIL, SKIP, ERROR)}
    code = report.exit_code(strict)
    verdict = {0: "PASS", 1: "FAIL", 2: "ERROR"}[code]
    lines.append("")
    lines.append(f"RESULT: {verdict}  ({counts[PASS]} passed, {counts[FAIL]} failed, "
                 f"{counts[SKIP]} skipped, {counts[ERROR]} errors)")
    return "\n".join(lines)


def _cmd_check(args) -> int:
    try:
        spec = load_specs(args.spec)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        report = run_checks(args.file, spec, reference=args.reference)
    except MediaError as exc:
        if args.json:
            print(json.dumps({"tool": "av-spec-gate", "version": __version__, "file": args.file,
                              "result": "ERROR", "exit_code": 2, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    code = report.exit_code(args.strict)
    if args.json:
        print(json.dumps({
            "tool": "av-spec-gate",
            "version": __version__,
            "file": report.file,
            "reference": report.reference,
            "specs": report.specs,
            "result": {0: "PASS", 1: "FAIL", 2: "ERROR"}[code],
            "exit_code": code,
            "gates": [g.as_dict() for g in report.gates],
            "details": report.details,
        }, indent=2, default=str))
    else:
        print(format_text(report, args.strict))
    return code


def _cmd_presets(args) -> int:
    for name, desc in list_presets().items():
        print(f"{name:<12} {desc}")
    return 0


def _cmd_gates(args) -> int:
    for key, gdef in GATES.items():
        kinds = "/".join(gdef.kinds)
        print(f"{key:<26} {gdef.unit:<5} {kinds:<16} {gdef.help}")
    return 0


def _cmd_make_sync(args) -> int:
    try:
        make_sync_pattern(args.output, offset_ms=args.offset_ms, duration_s=args.duration,
                          fps=args.fps, period_s=args.period)
    except (MediaError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.output} (audio offset {args.offset_ms:+g} ms, {args.fps} fps, "
          f"{args.duration:g} s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="av-spec-gate",
        description="Check an audio or video file against a delivery spec. "
                    "Exit code 0 = pass, 1 = fail, 2 = error.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="measure a file and gate it against a spec")
    c.add_argument("file")
    c.add_argument("--spec", action="append", required=True,
                   help="preset name or YAML path; repeat to combine (later values win)")
    c.add_argument("--reference", help="reference file for PSNR, SSIM and VMAF")
    c.add_argument("--json", action="store_true", help="print a JSON report")
    c.add_argument("--strict", action="store_true", help="treat skipped gates as failures")
    c.set_defaults(func=_cmd_check)

    sp = sub.add_parser("presets", help="list built-in presets")
    sp.set_defaults(func=_cmd_presets)

    sg = sub.add_parser("gates", help="list every gate a spec can use")
    sg.set_defaults(func=_cmd_gates)

    ms = sub.add_parser("make-sync-pattern", help="write a flash and beep A/V sync test file")
    ms.add_argument("output", help="output path (.mp4 = H.264 + AAC, otherwise H.264 + PCM)")
    ms.add_argument("--offset-ms", type=float, default=0.0,
                    help="inject an audio offset; positive = audio late")
    ms.add_argument("--duration", type=float, default=10.0, help="seconds (default 10)")
    ms.add_argument("--fps", type=int, default=25, help="frame rate (default 25)")
    ms.add_argument("--period", type=float, default=1.0, help="seconds between flashes (default 1)")
    ms.set_defaults(func=_cmd_make_sync)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 2
    except Exception as exc:  # an unexpected crash must not look like a plain FAIL (exit 1)
        print(f"error: internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
